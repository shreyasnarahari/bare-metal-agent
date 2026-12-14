"""Telltale columns beside Plumbline's rows, and the commit-time evidence hook.

``episode_rows`` wraps ``plumbline.eval.metrics.episode_rows`` unchanged and adds only Telltale columns
(``TELLTALE_COLUMNS``) read from each record's own linked ``telltale-summary.json``: the link's byte count and SHA-256
must match before any value is used. Correctness stays Plumbline's (``success``/``exclusion``); timing has its own
``timing_exclusion``: a missing or torn summary is ``insufficient_evidence``, degraded telemetry is
``telemetry_incomplete``, and the first completed tasks of a phase are ``warmup`` (recomputed from the recorded
completion times, never relabelled). Raw per-step samples stay in ``samples`` for pooled percentiles. Legacy Plumbline
reports never see these columns.

``TelltaleEvidenceHook`` wraps an existing ``EpisodeRunner`` evidence hook: before the commit it requires the declared
link kinds, re-verifies every returned link on disk, and adds a redacted ``telltale-evidence.json`` naming the status
and every problem. A missing or torn required artifact becomes ``insufficient_evidence`` for timing; no hash is
changed after commit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from plumbline.eval.metrics import episode_rows as plumbline_rows
from plumbline.manifest import link_file
from plumbline.runner import attempt_relative, write_json_durably
from toolsmith.evaluation.metrics import percentile

from ..recording import check_redaction
from ..slo import meets_slo
from .timing_stats import observation

SUMMARY = "telltale-summary.json"
SPANS = "telltale-spans.jsonl"
EVIDENCE = "telltale-evidence.json"
TELLTALE_COLUMNS = ("task_wall_s", "step_p50_s", "step_p95_s", "client_ttft_s", "server_ttft_s", "request_tpot_s",
                    "itl_s", "queue_s", "prefill_s", "decode_s", "guard_added_s", "goodput_eligible", "goodput_passed",
                    "guard_tp", "guard_fp", "guard_tn", "guard_fn", "trace_id", "analysis_sha256", "slo_id",
                    "timing_exclusion", "timing_reason")
TELEMETRY_OK = ("ok", "untraced")


def _verify(root: Path, link: Any) -> str | None:
    path = root / link.path
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file() or path.is_symlink():
        return f"missing:{link.path}"
    data = path.read_bytes()
    if link.kind == "jsonl_prefix":
        data = data[:link.bytes]
    elif len(data) != link.bytes:
        return f"torn:{link.path}"
    return None if len(data) == link.bytes and hashlib.sha256(data).hexdigest() == link.sha256 else f"torn:{link.path}"


def _linked(root: Path, record: Any, name: str) -> tuple[Path | None, str | None]:
    found = [link for link in record.links if link.path == name or link.path.endswith("/" + name)]
    if not found:
        return None, f"missing:{name}"
    problem = _verify(root, found[0])
    return (None, problem) if problem else (root / found[0].path, None)


def _seconds(values: Sequence[Any] | None) -> list[float]:
    return [float(value) / 1000 for value in values or () if isinstance(value, (int, float)) and value >= 0]


def _p(values: Sequence[float], q: float) -> float | None:
    return percentile(list(values), q) if values else None


def telltale_columns(summary: Mapping[str, Any]) -> dict[str, Any]:
    steps = summary.get("steps") or []
    backend = [step.get("backend") or {} for step in steps]
    arrival = summary.get("arrival") or {}
    samples = {"step_s": _seconds(summary.get("steps_ms")),
               "ttft_s": _seconds([step.get("ttft_ms") for step in steps if step.get("ttft_ms") is not None]),
               "tpot_s": _seconds([step.get("tpot_ms") for step in steps if step.get("tpot_ms") is not None]),
               "itl_s": _seconds([v for item in backend for v in item.get("itl_ms") or ()]),
               "guard_added_s": _seconds(summary.get("guard_added_ms"))}

    def total(key):
        values = [item.get(key) for item in backend]
        return sum(values) / 1000 if values and all(isinstance(v, (int, float)) for v in values) else None

    server = [item["server_ttft_ms"] for item in backend if isinstance(item.get("server_ttft_ms"), (int, float))]
    confusion = summary.get("guard_confusion") or {}
    return {"task_wall_s": arrival.get("e2el_including_client_queue"),
            "step_p50_s": _p(samples["step_s"], 0.5), "step_p95_s": _p(samples["step_s"], 0.95),
            "client_ttft_s": _p(samples["ttft_s"], 0.95), "server_ttft_s": _p(_seconds(server), 0.95),
            "request_tpot_s": _p(samples["tpot_s"], 0.95), "itl_s": _p(samples["itl_s"], 0.95),
            "queue_s": arrival.get("client_queue"), "prefill_s": total("prompt_ms"), "decode_s": total("predicted_ms"),
            "guard_added_s": sum(samples["guard_added_s"]) if summary.get("guards_enabled") else None,
            "guards_enabled": bool(summary.get("guards_enabled")),
            **{f"guard_{name}": confusion.get(name) for name in ("tp", "fp", "tn", "fn")},
            "samples": samples, "completion": arrival.get("completion")}


def episode_rows(run: Any, suite: Any, *, slo: Any = None, load: str | None = None, warmup: int = 0) \
        -> list[dict[str, Any]]:
    """Plumbline rows plus the Telltale columns (module docstring); every value is read from verified links."""
    rows = plumbline_rows(run, suite)
    records = {record.episode_id: record for record in run.records}
    root = Path(run.root)
    for row in rows:
        record = records[row["episode_id"]]
        row.update({name: None for name in TELLTALE_COLUMNS}, samples={}, load=load, guards_enabled=False,
                   slo_id=slo.slo_id if slo is not None else None)
        path, problem = _linked(root, record, SUMMARY)
        if problem:
            row.update(timing_exclusion="insufficient_evidence", timing_reason=problem)
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("episode_id") != row["episode_id"]:
            row.update(timing_exclusion="insufficient_evidence", timing_reason="summary_episode_mismatch")
            continue
        row.update(telltale_columns(summary))
        evidence, missing = _linked(root, record, EVIDENCE)
        if evidence is not None:
            checked = json.loads(evidence.read_text(encoding="utf-8"))
            if checked.get("status") != "ok":
                row.update(timing_exclusion="insufficient_evidence", timing_reason=";".join(checked["problems"]))
        spans, _ = _linked(root, record, SPANS)
        if spans is not None:
            first = spans.read_text(encoding="utf-8").split("\n", 1)[0]
            row["trace_id"] = json.loads(first).get("trace_id") if first.strip() else None
        analysis = [link for link in record.links if link.path.endswith("/analysis.json")]
        row["analysis_sha256"] = analysis[0].sha256 if analysis else None
        if not row["timing_exclusion"] and summary.get("status") not in TELEMETRY_OK:
            row.update(timing_exclusion="telemetry_incomplete", timing_reason=str(summary.get("status")))
        if row["task_wall_s"] is None and not row["timing_exclusion"]:
            row.update(timing_exclusion="insufficient_evidence", timing_reason="missing:arrival")
    timed = sorted((row for row in rows if row.get("completion") is not None), key=lambda row: row["completion"])
    for row in timed[:warmup]:
        row.update(timing_exclusion="warmup", timing_reason="first_completed_tasks_of_phase")
    if slo is not None and slo.approved:
        for row in rows:
            usable = not row["timing_exclusion"] and not row["exclusion"]
            meets = meets_slo(observation(row), slo)[0] if usable else None
            row["goodput_eligible"] = meets is not None
            row["goodput_passed"] = bool(meets and row["success"] is True and row["status"] == "passed")
    return rows


def csv_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The flat CSV view (raw sample lists stay in JSON)."""
    keep = ("run_id", "episode_id", "task_id", "cluster", "mode", "condition_id", "trial", "seed", "load", "status",
            "success", "exclusion", "first_failing")
    return {**{name: row.get(name) for name in keep}, **{name: row.get(name) for name in TELLTALE_COLUMNS}}


class TelltaleEvidenceHook:
    """Wrap an ``EpisodeRunner`` evidence hook with required-link verification before the commit (module docstring)."""

    def __init__(self, inner: Callable[..., Sequence[Any]], *, required: Sequence[str] = (SUMMARY,),
                 secrets: Sequence[str] = ()) -> None:
        self.inner, self.required, self.secrets = inner, tuple(required), tuple(secrets)

    def __call__(self, root: Any, spec: Any, attempt: int, agent: Any) -> list[Any]:
        root = Path(root)
        links = list(self.inner(root, spec, attempt, agent))
        problems = [f"missing:{name}" for name in self.required
                    if not any(link.path == name or link.path.endswith("/" + name) for link in links)]
        problems += [problem for link in links if (problem := _verify(root, link))]
        summary = {"version": 1, "episode_id": spec.episode_id, "attempt": attempt,
                   "status": "ok" if not problems else "insufficient_evidence", "problems": problems,
                   "required": list(self.required),
                   "links": [{"path": link.path, "sha256": link.sha256, "bytes": link.bytes} for link in links]}
        check_redaction(summary, self.secrets)
        path = root / attempt_relative(spec.episode_id, attempt) / EVIDENCE
        write_json_durably(path, summary)
        return [*links, link_file(root, path)]


__all__ = ["EVIDENCE", "SPANS", "SUMMARY", "TELLTALE_COLUMNS", "TelltaleEvidenceHook", "csv_row", "episode_rows",
           "telltale_columns"]
