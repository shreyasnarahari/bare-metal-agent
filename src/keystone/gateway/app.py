from __future__ import annotations

import contextlib
import secrets
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError as FastAPIValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..service.lifecycle import ServiceLifecycle
from ..service.retention import AdmissionRefused
from ..service.resume import ResumeManager
from ..service.runner import Backpressure, ServiceRunner
from ..service.store import ApprovalConflict, IdempotencyConflict, TaskStoreError
from ..types import KeystoneError
from .approvals import ApprovalService
from .auth import TLSAccessPolicy
from .quotas import QuotaExceeded
from .tasks import RequestValidationError, event_stream, parse_task_request
from .tenants import Tenant, TenantDirectory


class APIError(KeystoneError):
    def __init__(self, status: int, code: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message, code=code)
        self.status = status
        self.retry_after = retry_after


def error_response(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


async def read_json(request: Request, maximum: int) -> Any:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        raise APIError(422, "content_type_required", "application/json is required")
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError:
            raise APIError(400, "invalid_content_length", "Content-Length is invalid") from None
        if size > maximum:
            raise APIError(413, "request_too_large", "request body exceeds its byte bound")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > maximum:
            raise APIError(413, "request_too_large", "request body exceeds its byte bound")
    try:
        return strict_json_loads(body.decode("utf-8"))
    except (UnicodeError, StrictJSONError) as exc:
        raise APIError(400, "invalid_json", "request body must be strict UTF-8 JSON") from exc


def _idempotency_key(request: Request, *, required: bool) -> str:
    value = request.headers.get("idempotency-key")
    if value is None:
        if required:
            raise APIError(400, "idempotency_key_required", "Idempotency-Key is required")
        return "sync_" + secrets.token_hex(16)
    if not 8 <= len(value) <= 128:
        raise APIError(400, "invalid_idempotency_key", "Idempotency-Key length is invalid")
    return value


def create_app(
    directory: TenantDirectory,
    runner: ServiceRunner,
    lifecycle: ServiceLifecycle,
    *,
    tls: TLSAccessPolicy | None = None,
    body_limit: int = 512 * 1024,
    sync_timeout: float = 30.0,
    reconciler: Callable[[Mapping[str, Any]], Any] | None = None,
) -> FastAPI:
    if not 1024 <= body_limit <= 4 * 1024 * 1024 or not 0.1 <= sync_timeout <= 300:
        raise ValueError("invalid gateway body or wait bound")
    access = tls or TLSAccessPolicy(production=False)
    approvals = ApprovalService(runner)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await ResumeManager(runner.store).recover(reconciler or (lambda effect: None))
        runner.start()
        await runner.recover_accepted()
        try:
            yield
        finally:
            await lifecycle.drain()

    app = FastAPI(title="Keystone tenant gateway", version="2", lifespan=lifespan)

    @app.middleware("http")
    async def transport_policy(request: Request, call_next: Callable[[Request], Awaitable[Any]]) -> Any:
        server_host = request.url.hostname or ""
        client_host = request.client.host if request.client else None
        if not access.allows(
            scheme=request.url.scheme,
            server_host=server_host,
            client_host=client_host,
            health=request.url.path in ("/healthz", "/readyz"),
        ):
            return error_response(403, "transport_policy_denied", "declared TLS or loopback transport is required")
        return await call_next(request)

    @app.exception_handler(APIError)
    async def api_error(_: Request, exc: APIError) -> JSONResponse:
        return error_response(exc.status, exc.code, exc.detail, exc.retry_after)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = f"http_{exc.status_code}"
        return error_response(exc.status_code, code, "request failed", 1 if exc.status_code == 503 else None)

    @app.exception_handler(FastAPIValidationError)
    async def validation_error(_: Request, exc: FastAPIValidationError) -> JSONResponse:
        return error_response(422, "validation_error", "request parameters are invalid")

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception) -> JSONResponse:
        return error_response(503, "internal_error", "the service could not complete the request", 1)

    @app.exception_handler(RequestValidationError)
    async def request_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(400, exc.code, exc.detail)

    @app.exception_handler(IdempotencyConflict)
    async def idempotency_error(_: Request, exc: IdempotencyConflict) -> JSONResponse:
        return error_response(409, exc.code, exc.detail)

    @app.exception_handler(ApprovalConflict)
    async def approval_error(_: Request, exc: ApprovalConflict) -> JSONResponse:
        return error_response(409, exc.code, exc.detail)

    @app.exception_handler(QuotaExceeded)
    async def quota_error(_: Request, exc: QuotaExceeded) -> JSONResponse:
        return error_response(429, exc.code, exc.detail, exc.retry_after)

    @app.exception_handler(Backpressure)
    async def backpressure_error(_: Request, exc: Backpressure) -> JSONResponse:
        return error_response(429, exc.code, exc.detail, exc.retry_after)

    @app.exception_handler(AdmissionRefused)
    async def admission_error(_: Request, exc: AdmissionRefused) -> JSONResponse:
        return error_response(503, exc.code, exc.detail, exc.retry_after)

    @app.exception_handler(TaskStoreError)
    async def store_error(_: Request, exc: TaskStoreError) -> JSONResponse:
        status = 404 if exc.code == "task_not_found" else 409 if "transition" in exc.code else 422
        return error_response(status, exc.code, exc.detail)

    async def authenticated(request: Request) -> Tenant:
        header = request.headers.get("authorization", "")
        if not header.startswith("Bearer ") or header.count(" ") != 1:
            raise APIError(401, "authentication_required", "a valid bearer API key is required")
        tenant = directory.authenticate(header[7:])
        if tenant is None:
            raise APIError(401, "authentication_required", "a valid bearer API key is required")
        return tenant

    async def submit_request(request: Request, route: str) -> tuple[Tenant, dict[str, Any], bool]:
        tenant = await authenticated(request)
        with directory.quotas.acquire(tenant.tenant_id):
            parsed = parse_task_request(tenant, await read_json(request, body_limit))
            task, created = await runner.submit(
                tenant.tenant_id,
                route,
                _idempotency_key(request, required=route == "/v1/tasks"),
                parsed.internal_request,
            )
        return tenant, task, created

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return lifecycle.liveness()

    @app.get("/readyz")
    async def ready() -> JSONResponse:
        report = lifecycle.readiness()
        return JSONResponse(report, status_code=200 if report["status"] == "ready" else 503, headers=None if report["status"] == "ready" else {"Retry-After": "1"})

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        tenant, task, _ = await submit_request(request, "/v1/chat/completions")
        task = await runner.wait(tenant.tenant_id, task["task_id"], timeout=sync_timeout) or task
        state = task["state"]
        if state == "done":
            result = dict(task["result"] or {})
            result.setdefault("id", task["task_id"])
            result.setdefault("object", "chat.completion")
            result.setdefault("model", "keystone-itops")
            return JSONResponse(result)
        if state in ("accepted", "running", "awaiting_approval"):
            return JSONResponse(task, status_code=202)
        if state == "infrastructure_retries_exhausted":
            raise APIError(503, state, "task infrastructure retries are exhausted", retry_after=1)
        raise APIError(409, state, "task did not complete successfully")

    @app.post("/v1/tasks", status_code=202)
    async def create_task(request: Request) -> dict[str, Any]:
        _, task, _ = await submit_request(request, "/v1/tasks")
        return task

    @app.get("/v1/tasks/{task_id}")
    async def get_task(request: Request, task_id: str) -> dict[str, Any]:
        tenant = await authenticated(request)
        task = runner.store.get_task(tenant.tenant_id, task_id)
        if task is None:
            raise APIError(404, "task_not_found", "task was not found")
        return task

    @app.get("/v1/tasks/{task_id}/events")
    async def task_events(request: Request, task_id: str) -> StreamingResponse:
        tenant = await authenticated(request)
        if runner.store.get_task(tenant.tenant_id, task_id) is None:
            raise APIError(404, "task_not_found", "task was not found")
        raw_after = request.headers.get("last-event-id", "0")
        try:
            after = int(raw_after)
            if after < 0:
                raise ValueError
        except ValueError:
            raise APIError(422, "invalid_last_event_id", "Last-Event-ID must be a non-negative integer") from None
        return StreamingResponse(
            event_stream(runner.store, tenant.tenant_id, task_id, after=after),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/tasks/{task_id}/approvals/{ask_id}")
    async def decide(request: Request, task_id: str, ask_id: str) -> JSONResponse:
        tenant = await authenticated(request)
        with directory.quotas.acquire(tenant.tenant_id):
            body = await read_json(request, body_limit)
            result = await approvals.decide(
                tenant.tenant_id,
                task_id,
                ask_id,
                body,
                _idempotency_key(request, required=True),
            )
        return JSONResponse(result, status_code=202 if result["decision"] == "approve" else 200)

    return app


__all__ = ["APIError", "create_app", "error_response", "read_json"]
