"""Run BFCL cases through the shim, checkpointed, and hand the results to BFCL's checker.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

from ..protocols import ToolProtocol
from .bfcl_adapter import constraint_support, decoded_calls, result_entry
from .models import AttemptRecord, CaseResult, Mode, RunConfig
from .own_runner import infrastructure_error
from .policies import (
    calls_match_schema,
    exception_error_code,
    is_infrastructure_error,
    repair_eligible,
    reuse_grammar_result,
)
from .runner import EVAL_WORKERS, CheckpointRunner


class BFCLRunner:
    """One BFCL category in one mode: ``execute`` runs a case, ``run`` runs them all resumably."""

    def __init__(
        self,
        client: Any,
        config: RunConfig,
        *,
        protocol: ToolProtocol = ToolProtocol.QWEN3,
        tools_converter: Any,
    ) -> None:
        self.client = client
        self.config = config
        self.protocol = protocol
        self.tools_converter = tools_converter

    def execute(self, entry: dict[str, Any]) -> CaseResult:
        """Run one BFCL entry. Grammar modes first check the tools can be constrained at all."""
        case_id = entry["id"]
        category = case_id.rsplit("_", 1)[0]
        tools = self.tools_converter(entry["function"])
        constrained = self.config.mode in {Mode.GRAMMAR, Mode.REPAIR}
        support = constraint_support(tools, self.protocol) if constrained else None
        if support is not None and not support.eligible:
            return CaseResult(
                case_id,
                category,
                self.config.model,
                self.config.mode.value,
                "constraint_unsupported",
                error=support.error,
            )
        thinking = self.config.mode is Mode.THINKING
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=entry["question"][0],
                tools=tools,
                tool_choice="auto",
                temperature=self.config.temperature,
                seed=self.config.seed,
                max_tokens=self.config.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
            ).model_dump()
            elapsed = time.perf_counter() - started
            serialized = result_entry(case_id, response, latency=elapsed)
            calls = decoded_calls(response)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            code = exception_error_code(exc)
            result = CaseResult(
                case_id,
                category,
                self.config.model,
                self.config.mode.value,
                "error",
                attempts=(
                    AttemptRecord(0, None, elapsed, error={"code": code, "message": str(exc)}),
                ),
                error={"code": code, "message": str(exc)},
                grammar_sha256=support.grammar_sha256 if support else None,
            )
            if is_infrastructure_error(exc):
                raise infrastructure_error(case_id, exc, result) from exc
            return result
        # The BFCL-format result is kept in metadata; BFCL's checker decides semantic correctness later.
        details = response.get("toolsmith", {})
        repairs = details.get("repair_attempts", 0)
        return CaseResult(
            case_id,
            category,
            self.config.model,
            self.config.mode.value,
            "repaired" if repairs else "success",
            attempts=(AttemptRecord(0, response, elapsed),),
            parsed_calls=calls,
            content=response["choices"][0]["message"].get("content"),
            reasoning_content=response["choices"][0]["message"].get("reasoning_content"),
            parse_valid=True,
            schema_valid=calls_match_schema(tools, calls, allow_empty=True),
            repair_attempts=repairs,
            grammar_sha256=support.grammar_sha256 if support else None,
            metadata={
                "bfcl_result": serialized,
                "validation": "toolsmith" if constrained else "bfcl_ast",
            },
        )

    def run(
        self,
        entries: list[dict[str, Any]],
        checkpoint: str | Path,
        manifest_sha256: str,
        *,
        manifest: dict[str, Any] | None = None,
        workers: int = EVAL_WORKERS,
    ) -> list[CaseResult]:
        """``workers`` should equal the llama-server slots so every slot stays busy."""
        return CheckpointRunner(checkpoint, manifest_sha256, manifest=manifest).run(entries, self.execute, workers=workers)


def score_entries(results: list[Any], *, full: bool) -> list[dict[str, Any]]:
    """Build one BFCL result record per scored case.

    Full prompt and thinking runs must contain every id. A generation that
    failed still occupies its id so the official checker counts it as wrong
    instead of rejecting the file for being short. Grammar and repair stay on
    the eligible subset.
    """
    selected = results if full else [
        result for result in results if result.status != "constraint_unsupported"
    ]
    entries = []
    for result in selected:
        recorded = result.metadata.get("bfcl_result") if result.metadata else None
        if isinstance(recorded, dict) and recorded.get("id"):
            entries.append(recorded)
            continue
        entries.append(
            {
                "id": result.case_id,
                "result": "[toolsmith generation failed]",
                "latency": 0,
                "input_token_count": 0,
                "output_token_count": 0,
            }
        )
    return entries


def _model_name_for_registry(registry_name: str, default: str) -> str:
    """The Hugging Face id for a Toolsmith score directory; ``default`` when it is not one of ours."""
    from ..protocols import QWEN3_PROFILE, QWEN35_PROFILE

    # qwen35 shares a prefix with qwen3, so it has to be tested first.
    if registry_name.startswith(("toolsmith-qwen35", "toolsmith/qwen35")):
        return QWEN35_PROFILE.model
    if registry_name.startswith(("toolsmith-qwen3", "toolsmith/qwen3")):
        return QWEN3_PROFILE.model
    return default


def register_handlers_for_score_dir(
    score_dir: str,
    *,
    current_registry: str,
    current_model: str,
) -> None:
    """Register the model being scored and every model directory already in ``score_dir``.

    BFCL's leaderboard writer lists every directory under the score root and looks
    each one up in ``MODEL_CONFIG_MAPPING``. A directory left by an earlier kernel
    is not registered merely because this process is scoring a different mode.
    """
    from .bfcl_handler import register_handler

    register_handler(current_registry, model_name=current_model)
    root = Path(score_dir)
    if not root.is_dir():
        return
    for child in root.iterdir():
        if not child.is_dir():
            continue
        # BFCL turns underscores back into slashes before the lookup.
        registry_name = child.name.replace("_", "/")
        register_handler(
            registry_name,
            model_name=_model_name_for_registry(registry_name, current_model),
        )


# Run BFCL's official scorer over the result files Toolsmith wrote.
def evaluate_bfcl(
    *,
    registry_name: str,
    model_name: str,
    categories: list[str],
    result_dir: str,
    score_dir: str,
    partial: bool,
) -> None:
    from bfcl_eval.eval_checker.eval_runner import main

    register_handlers_for_score_dir(
        score_dir, current_registry=registry_name, current_model=model_name,
    )
    main([registry_name], categories, result_dir, score_dir, partial_eval=partial)


# Repair mode reuses grammar-mode results that were already right, and runs a repair only for
# cases that could benefit (see repair_eligible), so it costs one extra pass at most.
def run_bfcl_repair_with_reuse(
    grammar_results,
    entries,
    runner,
    checkpoint,
    manifest_sha256,
    *,
    manifest=None,
    workers=EVAL_WORKERS,
):
    entry_by_id = {entry["id"]: entry for entry in entries}
    checkpoint_runner = CheckpointRunner(checkpoint, manifest_sha256, manifest=manifest)
    remaining = []
    for result in grammar_results:
        if not reuse_grammar_result(result) and repair_eligible(result):
            remaining.append(entry_by_id[result.case_id])
            continue
        reused = dataclasses.replace(
            result,
            mode=Mode.REPAIR.value,
            attempts=tuple(
                dataclasses.replace(attempt, reused=True) for attempt in result.attempts
            ),
            metadata={**result.metadata, "repair_reused": True},
        )
        if result.case_id not in checkpoint_runner.completed:
            checkpoint_runner.append(reused)
    checkpoint_runner.run(remaining, runner.execute, workers=workers)
    return [checkpoint_runner.completed[entry["id"]] for entry in entries]


__all__ = ["BFCLRunner", "evaluate_bfcl", "run_bfcl_repair_with_reuse", "score_entries"]
