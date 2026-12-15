from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from typing import Any, Mapping

from ..types import KeystoneError

KDF_ALGORITHM = "pbkdf2_hmac_sha256"
KDF_ITERATIONS = 310_000
KEY_PATTERN = re.compile(r"ks2_([0-9a-f]{16})_([A-Za-z0-9_-]{43})")


class AuthenticationError(KeystoneError):
    pass


def _b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _unb64(value: Any, size: int, field: str) -> bytes:
    if not isinstance(value, str):
        raise AuthenticationError("KDF byte fields must be base64 strings", pointer=field)
    try:
        decoded = base64.b64decode(value.encode("ascii"), validate=True)
    except (ValueError, UnicodeError) as exc:
        raise AuthenticationError("invalid base64 in KDF record", pointer=field) from exc
    if len(decoded) != size:
        raise AuthenticationError("incorrect KDF byte-field length", pointer=field)
    return decoded


@dataclass(frozen=True)
class APIKeyRecord:
    key_id: str
    algorithm: str
    iterations: int
    salt_b64: str
    hash_b64: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{16}", self.key_id):
            raise AuthenticationError("key_id must be 16 lowercase hex characters", pointer="key_id")
        if self.algorithm != KDF_ALGORITHM or not 100_000 <= self.iterations <= 2_000_000:
            raise AuthenticationError("unsupported KDF algorithm or work factor", pointer="algorithm")
        _unb64(self.salt_b64, 16, "salt")
        _unb64(self.hash_b64, 32, "hash")

    def as_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "algorithm": self.algorithm,
            "iterations": self.iterations,
            "salt": self.salt_b64,
            "hash": self.hash_b64,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> APIKeyRecord:
        if not isinstance(value, Mapping) or set(value) != {"key_id", "algorithm", "iterations", "salt", "hash"}:
            raise AuthenticationError("API key record has unknown or missing fields", pointer="api_key_hash")
        return cls(
            key_id=value["key_id"],
            algorithm=value["algorithm"],
            iterations=value["iterations"],
            salt_b64=value["salt"],
            hash_b64=value["hash"],
        )


def derive_key(secret: str, salt: bytes, iterations: int) -> bytes:
    if not isinstance(secret, str) or not 32 <= len(secret) <= 256:
        raise AuthenticationError("API key secret has invalid length", code="invalid_api_key")
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, iterations, dklen=32)


def new_api_key(*, iterations: int = KDF_ITERATIONS) -> tuple[str, APIKeyRecord]:
    key_id = secrets.token_hex(8)
    secret = secrets.token_urlsafe(32)
    raw_key = f"ks2_{key_id}_{secret}"
    salt = secrets.token_bytes(16)
    record = APIKeyRecord(key_id, KDF_ALGORITHM, iterations, _b64(salt), _b64(derive_key(secret, salt, iterations)))
    return raw_key, record


def verify_api_key(raw_key: str, record: APIKeyRecord) -> bool:
    match = KEY_PATTERN.fullmatch(raw_key) if isinstance(raw_key, str) else None
    if match is None or not hmac.compare_digest(match.group(1), record.key_id):
        derive_key("x" * 43, base64.b64decode(record.salt_b64), record.iterations)
        return False
    actual = derive_key(match.group(2), base64.b64decode(record.salt_b64), record.iterations)
    expected = base64.b64decode(record.hash_b64)
    return hmac.compare_digest(actual, expected)


class TLSAccessPolicy:
    def __init__(self, *, production: bool, management_hosts: tuple[str, ...] = ()) -> None:
        self.production = production
        self.management_hosts = management_hosts
        if production and not management_hosts:
            raise ValueError("production TLS requires declared management addresses")

    def allows(self, *, scheme: str, server_host: str, client_host: str | None, health: bool = False) -> bool:
        if self.production:
            if health and scheme == "https" and client_host in ("127.0.0.1", "::1"):
                return True
            return scheme == "https" and server_host in self.management_hosts
        return client_host in ("127.0.0.1", "::1", "testclient") and server_host in (
            "127.0.0.1",
            "localhost",
            "::1",
            "testserver",
        )


__all__ = [
    "APIKeyRecord",
    "AuthenticationError",
    "KDF_ALGORITHM",
    "KDF_ITERATIONS",
    "TLSAccessPolicy",
    "derive_key",
    "new_api_key",
    "verify_api_key",
]
