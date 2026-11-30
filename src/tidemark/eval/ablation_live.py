"""The live pieces of the seven-mode ablation (the notebook's ``tidemark-ablations`` cell wires them to the server).

``live_parts`` builds the rows' live parts: the parity-checked tokenizer, the
Toolsmith span renderer, the episode client's own prompt render for the naive
and sliding rows, a Toolsmith compactor and judge that lease ``compactor`` and
``judge`` slots from the run's frozen scheduler, the pinned CPU embedder, and
one content-addressed blob store for the run. ``live_client`` wraps each
episode's live client as part 1 does: a forced prefix (identical histories in
every row until the step that needs the fact), a slot lease (at most the fitted
number of model calls), and, when the run declares ``initial_cache_state="erase"``,
a slot erase before the episode's first request. ``unit_mirror`` copies a
finished unit (result, journal, manifest, and a whole-line snapshot of
``results.jsonl``) to Drive, which makes it eligible for durable resume.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .datasets import SuiteTask


def live_parts(root: str | Path, tasks: Sequence[SuiteTask], *, tokenizer: Any, span_renderer: Callable[[], Any],
               structured_service: Callable[[], Any], scheduler: Any, embedder: Any, corpus: Sequence[Any],
               inits: Mapping[str, Any], secrets: Sequence[str] = (), call_pool: Any = None, judge_config: Any = None) -> Any:
    from ..blobs import BlobStore
    from ..compaction import CandidateCache, JudgeConfig, ToolsmithCompactor, ToolsmithJudge
    from .runner import RowParts

    root = Path(root)
    slots = scheduler.slots
    return RowParts(
        tokenizer=tokenizer, span_renderer=span_renderer,
        prompt_render=lambda client: (lambda messages, tools, choice: client.render_prompt(messages, tools, tool_choice=choice)),
        blob_store=BlobStore(root / "blobs"), corpus=corpus, memory_dir=root / "memory",
        compactor=lambda task, owner: ToolsmithCompactor(structured_service(), slots=slots),
        judge=lambda: ToolsmithJudge(structured_service, judge_config or JudgeConfig(), slots=slots),
        embedder=embedder, memory_inits=dict(inits), candidate_cache=CandidateCache(), call_pool=call_pool,
        cpu_submit=scheduler.submit_cpu, secrets=tuple(secret for secret in secrets if secret),
    )


def live_client(make_live: Callable[[SuiteTask], Any], scheduler: Any, *, erase: Callable[[int], Any] | None = None
                ) -> Callable[[SuiteTask, str, Any], Any]:
    """``client_factory(task, owner, unit)``: forced prefix -> slot lease -> (cold start) -> live client."""
    from ..scheduler import SlotLeasedClient
    from .baseline import ForcedPrefixClient
    from .runner import ColdStartClient

    def factory(task: SuiteTask, owner: str, unit: Any) -> Any:
        live = make_live(task)
        if erase is not None:
            live = ColdStartClient(live, erase)
        return ForcedPrefixClient(SlotLeasedClient(live, scheduler.slots, owner), task)

    return factory


def pinned_tokens(registry: Any, render: Callable[..., str], count: Callable[[str], int]) -> Callable[[SuiteTask], int]:
    """The tokens of a task's opening request with every tool of ``registry`` (the largest row's), for eligibility."""
    schemas = registry.schemas()

    def tokens(task: SuiteTask) -> int:
        return count(render(task.messages(), schemas, "auto"))

    return tokens


def unit_mirror(local_run: str | Path, drive_run: str | Path) -> Callable[[Path, Path], None]:
    """``mirror(result_path, journal_path)`` for ``run_ablation``: unit result, journal, manifest, results snapshot."""
    from toolsmith.artifacts import copy_file_atomic, copy_snapshot

    local_run, drive_run = Path(local_run), Path(drive_run)

    def mirror(result: Path, journal: Path) -> None:
        copy_snapshot(journal, drive_run / "journals" / journal.name)
        manifest = journal.with_name(journal.name.replace(".jsonl", ".manifest.json"))
        if manifest.exists():
            copy_file_atomic(manifest, drive_run / "journals" / manifest.name)
        copy_file_atomic(result, drive_run / "units" / result.name)
        if (local_run / "results.jsonl").exists():
            copy_snapshot(local_run / "results.jsonl", drive_run / "results.jsonl")
        for spec in local_run.glob("*.json"):
            if not (drive_run / spec.name).exists():
                copy_file_atomic(spec, drive_run / spec.name)

    return mirror


__all__ = ["live_client", "live_parts", "pinned_tokens", "unit_mirror"]
