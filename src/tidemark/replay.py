"""Compaction replay: the recorded compactor and judge streams, artifact verification, and read-only source-check replay.

``RecordedCompactor`` serves the candidate of one recorded ``compaction`` event
(read back from its blob artifact and hash-verified) and ``RecordedJudge``
serves that event's recorded judge answers by entry path. Neither calls
Toolsmith or a model. The real source checker, epoch transition, assembler, and
PrefixLint run again; the journal in verify mode then compares the produced
``compaction`` event (every field but ``timings``), the epoch transition, the
next render, and the next request-message hash with the recording.

This stream is separate from ``steadyhand.replay.ReplayClient``'s agent turns:
a compaction row can never be served as an agent turn or the reverse. During a
resume the recorded compactions are served first; a compaction past the
recording calls the live compactor only when the journal is unfinished. Replay
opens the blob store read-only and writes nothing (no summary, blob, SQLite,
checkpoint, or Drive artifact).

``replay_source_checks`` re-runs the source checker over every recorded
compaction of a finished journal without re-running the episode: a fast,
read-only audit (``serial=True`` also proves the verdicts do not depend on
fan-out or worker order).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from steadyhand.journal import ReplayMismatch, read_journal

from .blobs import BlobError, BlobStore, parse_handle, sha256_hex
from .compaction import (
    CompactionConfig,
    CompactionResult,
    CompactorRequest,
    CompactorResponse,
    RecordedAttempt,
)
from .epochs import Lineage
from .source_check import JudgeAnswer, JudgeRequest, SourceChecker, SourceContext, catalog_handles
from .summary_schema import CandidateError, parse_candidate


class RecordedCompactor:
    """Serves one recorded attempt's candidate, after checking that the request reproduces."""

    def __init__(self, attempt: RecordedAttempt) -> None:
        self.attempt = attempt

    def generate(self, request: CompactorRequest) -> CompactorResponse:
        if request.sha256 != self.attempt.request_sha256:
            raise ReplayMismatch("The compactor request differs from the recording", seq=self.attempt.seq,
                                 field="request_sha256")
        usage = self.attempt.usage
        outcome = str(usage.get("outcome", "ok"))
        return CompactorResponse(
            self.attempt.text, None if outcome == "ok" else outcome, None, int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)), int(usage.get("repair_attempts", 0)), int(usage.get("attempts", 0)),
            origin=str(usage.get("origin", "model")),
        )


class RecordedJudge:
    """Serves one recorded attempt's judge answers; a question the recording never asked is a mismatch."""

    def __init__(self, attempt: RecordedAttempt) -> None:
        self.attempt = attempt

    def judge(self, request: JudgeRequest) -> JudgeAnswer:
        recorded = self.attempt.judge.get(request.entry_path)
        if recorded is None:
            raise ReplayMismatch(f"The checker asked the judge about {request.entry_path}, which the recording did not",
                                 seq=self.attempt.seq, field="entry_results")
        return JudgeAnswer(recorded.get("answer"), str(recorded.get("status")), int(recorded.get("prompt_tokens", 0)),
                           int(recorded.get("completion_tokens", 0)))


def read_candidate(store: BlobStore | None, namespace: str, record: Mapping[str, Any]) -> str | None:
    """The recorded candidate text, read-only and hash-verified (None when the attempt produced none)."""
    handle = record.get("candidate_artifact_handle")
    digest = record.get("candidate_sha256")
    if handle is None:
        if digest is not None:
            raise ReplayMismatch("A candidate hash without its artifact cannot be replayed", seq=record.get("seq"),
                                 field="candidate_artifact_handle")
        return None
    if store is None:
        raise ReplayMismatch("Replaying a compaction needs its artifact store", seq=record.get("seq"),
                             field="candidate_artifact_handle")
    try:
        payload = store.read_bytes(namespace, handle)
    except BlobError as exc:
        raise ReplayMismatch(f"The candidate artifact cannot be read: {exc}", seq=record.get("seq"),
                             field="candidate_artifact_handle") from exc
    if sha256_hex(payload) != digest or parse_handle(handle) != digest or len(payload) != record.get("candidate_bytes"):
        raise ReplayMismatch("The candidate artifact does not match its recorded hash", seq=record.get("seq"),
                             field="candidate_sha256")
    return payload.decode("utf-8")


def recorded_attempts(records: Sequence[Mapping[str, Any]], store: BlobStore | None, namespace: str) -> list[RecordedAttempt]:
    """Every recorded compaction attempt in order, with its candidate verified against the artifact store."""
    attempts = []
    for record in records:
        if record.get("event") != "compaction":
            continue
        judge = {result["entry_path"]: result["judge"] for result in record["entry_results"] if result.get("judge")}
        attempts.append(RecordedAttempt(int(record["seq"]), str(record["request_sha256"]),
                                        read_candidate(store, namespace, record), record["failure"],
                                        dict(record["usage"]), judge))
    return attempts


def verify_artifacts(records: Sequence[Mapping[str, Any]], store: BlobStore | None, namespace: str) -> dict[str, int]:
    """Refuse (``ReplayMismatch``) unless every recorded candidate artifact is present and intact."""
    attempts = recorded_attempts(records, store, namespace)
    return {"compactions": len(attempts), "artifacts": sum(1 for attempt in attempts if attempt.text is not None)}


def replay_source_checks(
    path: str | Path,
    config: CompactionConfig,
    store: BlobStore | None,
    *,
    serial: bool = True,
    judge_submit: Callable[..., Future[Any]] | None = None,
    cpu_submit: Callable[..., Future[Any]] | None = None,
) -> dict[str, Any]:
    """Re-run the source checker over every recorded compaction (recorded candidates and judge answers).

    Compares every entry verdict, reason, citation, and literal list with the recording and returns the
    result; never calls a model and never writes. ``serial=False`` fans recorded judge answers out through
    ``judge_submit`` and lexical checks through ``cpu_submit`` (the verdicts must not change).
    """
    records = read_journal(path)
    episode_id = records[0]["episode_id"]
    by_seq = {int(record["seq"]): record for record in records}
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for record in records:
        if record.get("event") != "compaction" or record["candidate_artifact_handle"] is None:
            continue
        text = read_candidate(store, config.artifact_namespace, record)
        assert text is not None
        try:
            value = parse_candidate(text)
        except CandidateError:
            continue  # recorded as candidate_invalid: there is nothing to check
        prior = [r for r in records if int(r["seq"]) < int(record["seq"])]
        lineage = Lineage.from_records(prior, episode_id)
        attempt = recorded_attempts([record], store, config.artifact_namespace)[0]
        context = SourceContext(
            episode_id, by_seq, int(record["source_start_seq"]), int(record["compacted_through_seq"]), lineage, config.limits,
            store.namespace(config.artifact_namespace) if store is not None else None,
            catalog_handles(records, int(record["compacted_through_seq"])),
        )
        judge = RecordedJudge(attempt) if config.check_mode == "full" else None
        checker = SourceChecker(config.check_mode, judge, judge_submit=None if serial else judge_submit,
                                cpu_submit=None if serial else cpu_submit, min_overlap=config.min_overlap,
                                excerpt_chars=config.judge.excerpt_chars if config.judge is not None else 1200)
        report = checker.check(value, context, candidate_sha256=str(record["candidate_sha256"]))
        produced = [result.record() for result in report.results]
        recorded = list(record["entry_results"])
        checked += 1
        for index, (want, got) in enumerate(zip(recorded, produced)):
            if want["verdict"] == "budget_dropped" and got["verdict"] in ("supported", "unchecked"):
                got = {**got, "verdict": "budget_dropped", "reason": "summary_budget"}
            if want != got:
                field = next(key for key in want if want.get(key) != got.get(key))
                mismatches.append({"seq": record["seq"], "entry": index, "field": field})
                break
    return {"journal": str(path), "compactions_checked": checked, "mismatches": mismatches, "passed": not mismatches}


def result_summary(result: CompactionResult) -> dict[str, Any]:
    """A compact view of one attempt for notebooks and reports (no candidate text)."""
    event = result.event
    return {
        "outcome": event["outcome"], "failure": event["failure"], "trigger": event["trigger"],
        "epoch_after": event["epoch_after"], "entries": len(event["entry_results"]),
        "verdicts": {verdict: sum(1 for r in event["entry_results"] if r["verdict"] == verdict)
                     for verdict in sorted({r["verdict"] for r in event["entry_results"]})},
        "unsupported_before": event["unsupported_before"], "unsupported_after": event["unsupported_after"],
    }


__all__ = [
    "RecordedCompactor", "RecordedJudge", "read_candidate", "recorded_attempts", "replay_source_checks", "result_summary",
    "verify_artifacts",
]
