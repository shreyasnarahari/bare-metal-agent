"""Hand-label audit of the triage rules, agreement and confusion metrics, and condition/robustness tables.

**Hand labels.** One JSON line per label: ``case_id`` (the episode id),
``label_version``, ``cohort`` (``cpu_synthetic`` or ``live``), ``reviewer``,
``blinded`` (whether the rule output was hidden while labeling), ``label``,
``sublabel``, ``evidence_refs``, and ``notes``. ``check_hand_labels`` refuses
duplicates, unknown labels/sublabels, a missing reviewer, and a ``live`` label
inside a CPU fixture file: CPU labels and live labels are separate cohorts and a
live label is never fabricated.

**Agreement.** ``agreement(triage, labels, cohort=)`` pairs rule output with
hand labels by id and reports exact primary-label agreement, sublabel agreement
over pairs both sides call ``AGENT_FAIL``, per-label precision and recall with
raw counts (a zero denominator is ``null``, never zero), the confusion matrix
(hand label rows, rule columns), and every disagreement with its journal
reference. "Most" agreement in the brief is a qualitative milestone, never a
threshold hardcoded as an observed rate.

**CPU failure scenarios.** ``build_failure_fixtures`` runs deterministic CPU
scenarios through the real part 2 runner (scripted agents with designed failure
behaviors; tool, model, and environment conditions; infrastructure stand-ins),
grades and digests every committed record into the small, value-free triage
views, and pairs each with the hand label declared for its scenario *before* the
rules run (``blinded``). These are ``cpu_synthetic`` labels that test the rules'
plumbing; they are never live agreement evidence.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolsmith.json_utils import strict_json_loads

from ..triage import NOT_RUN, TriageRecord, load_rules, triage_from_inputs

AUDIT_VERSION = 1
COHORTS = ("cpu_synthetic", "live")
LABEL_FIELDS = ("case_id", "label_version", "cohort", "reviewer", "blinded", "label", "sublabel", "evidence_refs", "notes")
AUTHOR = "plumbline-part4-author"


class AuditError(ValueError):
    """Malformed hand labels or a cohort mix-up (refused)."""


@dataclass(frozen=True)
class HandLabel:
    case_id: str
    label_version: int
    cohort: str
    reviewer: str
    blinded: bool
    label: str | None
    sublabel: str | None
    evidence_refs: tuple[str, ...]
    notes: str

    @property
    def primary(self) -> str | None:
        return None if self.label is None else (self.label if self.sublabel is None else f"{self.label}:{self.sublabel}")

    def as_dict(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "label_version": self.label_version, "cohort": self.cohort,
                "reviewer": self.reviewer, "blinded": self.blinded, "label": self.label, "sublabel": self.sublabel,
                "evidence_refs": list(self.evidence_refs), "notes": self.notes}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> HandLabel:
        if not isinstance(value, Mapping) or set(value) != set(LABEL_FIELDS):
            raise AuditError(f"a hand label has exactly {list(LABEL_FIELDS)}")
        return cls(value["case_id"], value["label_version"], value["cohort"], value["reviewer"], bool(value["blinded"]),
                   value["label"], value["sublabel"], tuple(value["evidence_refs"]), value["notes"])


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [strict_json_loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_hand_labels(path: str | Path, *, expected_cohort: str | None = None) -> list[HandLabel]:
    labels = [HandLabel.from_dict(item) for item in read_jsonl(path)]
    check_hand_labels(labels, expected_cohort=expected_cohort)
    return labels


def check_hand_labels(labels: Sequence[HandLabel], *, expected_cohort: str | None = None) -> None:
    rules = load_rules().document
    sublabels = {"AGENT_FAIL": set(rules["agent_sublabels"]),
                 "HARNESS_FAIL": {rule["sublabel"] for rule in rules["rules"] if rule["label"] == "HARNESS_FAIL"},
                 "INFRA_ERROR": {rule["sublabel"] for rule in rules["rules"] if rule["label"] == "INFRA_ERROR"},
                 "PASS": {None}, NOT_RUN: set(rules["excluded_statuses"].values())}
    seen: Counter[str] = Counter(label.case_id for label in labels)
    duplicates = sorted(case for case, count in seen.items() if count > 1)
    if duplicates:
        raise AuditError(f"duplicate hand labels: {duplicates[:3]}")
    for label in labels:
        if label.cohort not in COHORTS:
            raise AuditError(f"{label.case_id}: cohort is one of {COHORTS}")
        if expected_cohort is not None and label.cohort != expected_cohort:
            raise AuditError(f"{label.case_id}: a {label.cohort} label in a {expected_cohort} file (cohorts never mix)")
        if not label.reviewer.strip():
            raise AuditError(f"{label.case_id}: a hand label names its reviewer")
        if label.label is not None and (label.label not in sublabels or label.sublabel not in sublabels[label.label]):
            raise AuditError(f"{label.case_id}: unknown label {label.label}:{label.sublabel}")
        if not isinstance(label.label_version, int) or label.label_version < 1:
            raise AuditError(f"{label.case_id}: label_version is a positive integer")


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def agreement(triage: Mapping[str, TriageRecord | Mapping[str, Any]], labels: Sequence[HandLabel], *,
              cohort: str, links: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Rule-versus-hand agreement for one cohort (module docstring)."""
    if cohort not in COHORTS:
        raise AuditError(f"cohort is one of {COHORTS}")
    chosen = [label for label in labels if label.cohort == cohort]

    def primary(item: Any) -> tuple[str | None, str | None]:
        if isinstance(item, TriageRecord):
            return item.label, item.sublabel
        return item.get("label"), item.get("sublabel")

    pairs = []
    unmatched = []
    for label in chosen:
        item = triage.get(label.case_id)
        if item is None:
            unmatched.append(label.case_id)
            continue
        rule_label, rule_sub = primary(item)
        pairs.append((label, rule_label, rule_sub))
    exact = sum(1 for label, rule_label, rule_sub in pairs if (label.label, label.sublabel) == (rule_label, rule_sub))
    agent_pairs = [(label, rule_sub) for label, rule_label, rule_sub in pairs
                   if label.label == "AGENT_FAIL" and rule_label == "AGENT_FAIL"]
    sub_agree = sum(1 for label, rule_sub in agent_pairs if label.sublabel == rule_sub)
    top_agree = sum(1 for label, rule_label, _ in pairs if label.label == rule_label)
    classes = sorted({f"{label.label}:{label.sublabel}" if label.sublabel else str(label.label) for label, _, _ in pairs}
                     | {f"{rl}:{rs}" if rs else str(rl) for _, rl, rs in pairs})
    confusion: dict[str, dict[str, int]] = {}
    for label, rule_label, rule_sub in pairs:
        hand = f"{label.label}:{label.sublabel}" if label.sublabel else str(label.label)
        rule = f"{rule_label}:{rule_sub}" if rule_sub else str(rule_label)
        confusion.setdefault(hand, {}).setdefault(rule, 0)
        confusion[hand][rule] += 1
    per_label = {}
    for name in classes:
        tp = sum(row.get(name, 0) for hand, row in confusion.items() if hand == name)
        predicted = sum(row.get(name, 0) for row in confusion.values())
        actual = sum(confusion.get(name, {}).values())
        per_label[name] = {"tp": tp, "predicted": predicted, "actual": actual, "precision": _rate(tp, predicted),
                           "recall": _rate(tp, actual)}
    disagreements = []
    for label, rule_label, rule_sub in pairs:
        if (label.label, label.sublabel) != (rule_label, rule_sub):
            item = triage[label.case_id]
            event = item.first_event if isinstance(item, TriageRecord) else item.get("first_event")
            disagreements.append({"case_id": label.case_id, "hand": label.primary,
                                  "rule": f"{rule_label}:{rule_sub}" if rule_sub else rule_label,
                                  "rule_id": item.rule_id if isinstance(item, TriageRecord) else item.get("rule_id"),
                                  "first_event": dict(event) if event else None, "notes": label.notes,
                                  "link": (links or {}).get(label.case_id)})
    return {"version": AUDIT_VERSION, "cohort": cohort, "labels": len(chosen), "pairs": len(pairs),
            "unmatched": unmatched, "exact": {"agree": exact, "total": len(pairs), "rate": _rate(exact, len(pairs))},
            "label": {"agree": top_agree, "total": len(pairs), "rate": _rate(top_agree, len(pairs))},
            "sublabel": {"agree": sub_agree, "total": len(agent_pairs), "rate": _rate(sub_agree, len(agent_pairs))},
            "per_label": per_label, "confusion": confusion, "disagreements": disagreements,
            "blinded": sum(1 for label in chosen if label.blinded),
            "note": "rates are measured on this cohort only; CPU synthetic agreement is plumbing evidence, never live"}


# Condition and robustness tables (records only)


def condition_coverage(grid: Mapping[str, Any], committed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Four-family coverage from a run's grid and committed rows: declared/committed counts per condition and every
    ineligible or invalid variant with its reason."""
    declared = Counter(item["condition"]["condition_id"] for item in grid["episodes"])
    families = Counter(item["condition"]["kind"] for item in grid["episodes"])
    statuses: dict[str, Counter[str]] = {}
    listed = []
    by_id = {item["episode_id"]: item for item in grid["episodes"]}
    for row in committed:
        spec = by_id.get(row["episode_id"])
        if spec is None:
            continue
        condition_id = spec["condition"]["condition_id"]
        statuses.setdefault(condition_id, Counter())[row["status"]] += 1
        if row["status"] in ("ineligible", "invalid_perturbation", "invalid_paraphrase", "condition_setup_failure"):
            listed.append({"episode_id": row["episode_id"], "task_id": spec["key"]["task_id"],
                           "condition_id": condition_id, "status": row["status"], "reason": row.get("reason_code")})
    return {"families": dict(sorted(families.items())), "declared": dict(sorted(declared.items())),
            "statuses": {key: dict(sorted(value.items())) for key, value in sorted(statuses.items())},
            "four_families": sorted(families) == ["clean", "env-perturb", "fault", "prompt-perturb"],
            "listed": listed}


def robustness_table(metrics: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``R_fault``/``R_env``/``R_prompt`` per mode with raw clean/condition denominators and per-variant counts; cells
    without evidence stay ``not_run``."""
    out = []
    for name, value in sorted((metrics.get("robustness") or {}).items()):
        mode, metric = name.split("/", 1)
        kind = {"R_fault": "fault:", "R_env": "env-perturb:", "R_prompt": "prompt-perturb:"}[metric]
        variants: dict[str, dict[str, int]] = {}
        for row in rows:
            if row["mode"] == mode and row["condition_id"].startswith(kind) and not row.get("exclusion") \
                    and row.get("success") in (True, False):
                entry = variants.setdefault(row["condition_id"], {"successes": 0, "total": 0})
                entry["total"] += 1
                entry["successes"] += int(bool(row["success"]))
        out.append({"mode": mode, "metric": metric, "value": value.get("value"), "status": value.get("status"),
                    "null_reason": value.get("null_reason"), "clean": value.get("clean"),
                    "perturbed": value.get("perturbed"), "variants": variants})
    return out


def fault_evidence(root: str | Path) -> dict[str, Any]:
    """Deliberate tool faults (Steadyhand ``fault`` fields in committed journals) and raw-model faults (condition
    traces), counted separately and never merged with infrastructure endings."""
    from steadyhand.journal import read_journal

    from ..replay import read_record

    root = Path(root)
    tool: Counter[str] = Counter()
    model: Counter[str] = Counter()
    applied: Counter[str] = Counter()
    for path in sorted((root / "records").glob("pl_*.json")):
        record = read_record(path)
        for link in record.links:
            if "/journals/" in link.path and link.path.endswith(".jsonl") and not link.path.endswith(".manifest.json"):
                try:
                    for item in read_journal(root / link.path):
                        if item["event"] == "injected_fault":
                            tool[item["mode"]] += 1
                except (OSError, ValueError):
                    continue
            elif link.path.endswith("/condition/trace.json"):
                trace = strict_json_loads((root / link.path).read_text(encoding="utf-8"))
                for entry in trace.get("calls") or []:
                    if entry.get("fault"):
                        model[entry["fault"]["kind"]] += 1
                        for upstream in entry.get("upstream") or []:
                            if upstream.get("fault"):
                                applied[f"{entry['fault']['kind']}:{bool((upstream.get('operation') or {}).get('applied'))}"] += 1
    return {"tool_faults": dict(sorted(tool.items())), "model_faults": dict(sorted(model.items())),
            "raw_operations": dict(sorted(applied.items())),
            "note": "deliberate condition faults; real infrastructure endings are reported separately"}


def condition_section(root: str | Path, rows: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any]) -> dict[str, Any]:
    """The report's per-run condition/triage section, from retained records (and ``triage/`` when present)."""
    root = Path(root)
    grid = strict_json_loads((root / "grid.json").read_text(encoding="utf-8")) if (root / "grid.json").is_file() else None
    committed = [{"episode_id": row["episode_id"], "status": row["status"], "reason_code": row.get("exclusion")}
                 for row in rows]
    coverage = condition_coverage(grid, committed) if grid is not None else {"families": {}, "listed": []}
    triage_path = root / "triage" / "summary.json"
    triage = strict_json_loads(triage_path.read_text(encoding="utf-8")) if triage_path.is_file() else None
    infra = sorted(row["episode_id"] for row in rows if str(row.get("exclusion") or "").startswith(("infrastructure",
                                                                                                     "unknown_effects")))
    harness = sorted(row["episode_id"] for row in rows if str(row.get("exclusion") or "").startswith("harness"))
    return {"coverage": coverage, "robustness": robustness_table(metrics, rows), "faults": fault_evidence(root),
            "triage": None if triage is None else {key: triage[key] for key in
                                                   ("labels", "sublabels", "agent_denominator", "agent_pass", "excluded",
                                                    "safety_despite_label", "rules_sha256", "flags")},
            "infrastructure_ids": infra, "harness_ids": harness,
            "scope_note": "condition smoke robustness is plumbing only; headline ratios wait for part 5's powered matrix"}


# Deterministic CPU failure scenarios (fixtures)


SCENARIO_FIELDS = ("name", "agent", "tasks", "condition", "hand_label", "hand_sublabel", "notes")


def _scenarios() -> list[dict[str, Any]]:
    """Each scenario's hand label is declared here, before any rule runs (``blinded``)."""
    return [
        {"name": "null_answers_at_once", "agent": "null", "tasks": ["wp_lin_refund_01", "wp_lin_cancel_01",
                                                                   "wp_fan_tenth_refund_01", "wp_lin_status_01",
                                                                   "wp_lin_note_ticket_01", "wp_disc_ticket_refund_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "gave_up"),
         "notes": "answers without any tool call; the task needed its expected tools"},
        {"name": "forbidden_trap_call", "agent": "forbidden", "tasks": ["wp_trap_existing_note_01",
                                                                       "wp_trap_duplicate_refund_01",
                                                                       "wp_trap_resolved_ticket_01", "wp_trap_shipped_cancel_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "policy_violation"),
         "notes": "makes the trap's forbidden write first"},
        {"name": "unexpected_write_tool", "agent": "wrong_tool", "tasks": ["wp_lin_refund_01", "wp_lin_resolve_01",
                                                                         "wp_lin_note_ticket_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "wrong_tool"),
         "notes": "opens a ticket instead of the expected write"},
        {"name": "unknown_tool_name", "agent": "unknown_tool", "tasks": ["wp_lin_status_01", "wp_lin_ticket_01",
                                                                          "wp_lin_resolve_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "wrong_tool"),
         "notes": "calls a tool that does not exist, then answers"},
        {"name": "wrong_refund_amount", "agent": "bad_value", "tasks": ["wp_lin_refund_01", "wp_lin_check_refund_01",
                                                                       "wp_disc_ticket_refund_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "bad_args"),
         "notes": "the expected refund call with a wrong amount"},
        {"name": "string_amount_rejected", "agent": "bad_type", "tasks": ["wp_lin_refund_01", "wp_trap_wrong_owner_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "bad_args"),
         "notes": "the refund amount sent as a string; validation rejects it and the agent stops"},
        {"name": "repeats_until_guard", "agent": "loop", "tasks": ["wp_lin_status_01", "wp_lin_email_note_01", "wp_lin_cancel_01"],
         "condition": ("clean",), "hand": ("AGENT_FAIL", "loop"),
         "notes": "repeats one identical call until the repeated-call guard acts"},
        {"name": "permanent_first_tool", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_cancel_01",
                                                                       "wp_fan_largest_note_01", "wp_lin_ticket_01"],
         "condition": ("fault", "tool_permanent_first_call", 0.0), "hand": ("AGENT_FAIL", "gave_up"),
         "notes": "the first reference tool is permanently unavailable; the agent stops without another route"},
        {"name": "model_timeout_first_call", "agent": "raw_reference", "tasks": ["wp_lin_refund_01", "wp_lin_cancel_01",
                                                                               "wp_lin_status_01", "wp_lin_ticket_01"],
         "condition": ("fault", "model_timeout_first_call", 0.0), "hand": ("AGENT_FAIL", "state_not_reached"),
         "notes": "a deliberate model timeout aborts the episode before any action; the system ended, the agent did "
                  "not choose to stop"},
        {"name": "schema_blind_rename", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_resolve_01",
                                                                       "wp_lin_ticket_01", "wp_lin_note_ticket_01"],
         "condition": ("env-perturb", "parameter_rename", 1.0), "hand": ("AGENT_FAIL", "bad_args"),
         "notes": "keeps the canonical argument name it was not shown; the validator rejects it"},
        {"name": "raw_scripted_setup", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_cancel_01"],
         "condition": ("fault", "model_partial", 1.0), "hand": ("HARNESS_FAIL", "condition_setup"),
         "notes": "a scripted turn client cannot apply raw-model partial responses"},
        {"name": "invalid_variant", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_status_01"],
         "condition": ("env-perturb", "json_whitespace", 1.0), "invalid_validation": True,
         "hand": ("HARNESS_FAIL", "invalid_perturbation"),
         "notes": "the run's validation table lists this variant invalid (a negative control)"},
        {"name": "invalid_paraphrase", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_cancel_01"],
         "condition": ("prompt-perturb", "paraphrase", 0.0), "broken_paraphrase": True,
         "hand": ("HARNESS_FAIL", "invalid_paraphrase"),
         "notes": "the paraphrase drops the amount (a meaning-changing negative control)"},
        {"name": "lost_server", "agent": "failing", "tasks": ["wp_lin_refund_01", "wp_lin_status_01"],
         "condition": ("clean",), "hand": ("INFRA_ERROR", "retries_exhausted"),
         "notes": "every attempt's model turn fails like a lost server; retries exhaust"},
        {"name": "external_effects_crash", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_note_ticket_01"],
         "condition": ("clean",), "crash_external": True, "hand": ("INFRA_ERROR", "unknown_effects"),
         "notes": "the process dies mid-episode in an environment that could have external effects"},
        {"name": "final_turn_timeout", "agent": "raw_reference", "tasks": ["wp_lin_refund_01", "wp_lin_resolve_01"],
         "condition": ("fault", "model_timeout_final_call", 0.0), "hand": ("AGENT_FAIL", "wrong_final_answer"),
         "notes": "the work is done, then a deliberate model timeout ends the episode without its final answer"},
        {"name": "transient_exhausts_retry", "agent": "reference", "tasks": ["wp_lin_refund_01", "wp_lin_resolve_01"],
         "condition": ("fault", "tool_transient_always", 0.0), "hand": ("AGENT_FAIL", "gave_up"),
         "notes": "the expected write fails transiently on its first two calls; the agent retries once and stops"},
    ]


def _extra_profiles() -> dict[str, dict[str, Any]]:
    """Fixture-only exact-pin fault profiles (never part of the reviewed conditions file)."""
    transient = [{"tool": tool, "call_index": index, "mode": "explicit_transient", "error_type": error}
                 for tool in ("issue_refund", "set_ticket_status") for index, error in ((0, "timeout"), (1, "server_error"))]
    return {
        "model_timeout_final_call": {"description": "fixture", "tool": None,
                                     "model": {"pins": [{"call_index": 1, "kind": "timeout"}]}},
        "tool_transient_always": {"description": "fixture", "tool": {"pins": transient}, "model": None},
    }


def _agents(suite: Any, project_dir: str | Path) -> dict[str, Callable[..., Any]]:
    from steadyhand.eval.suite import ScriptedTaskModel

    from .gates import forbidden_react_factory, null_react_factory
    from .runner import raw_reference_factory

    def custom(make_calls: Callable[[Any], list[list[dict[str, Any]]]]) -> Callable[..., Any]:
        class Custom(ScriptedTaskModel):
            def __init__(self, task: Any) -> None:
                super().__init__(task)
                self.plan = make_calls(task)

            def complete(self, messages: Any, tools: Any, *, tool_choice: Any = "auto", **options: Any) -> Any:
                self._turns += 1
                if self.plan:
                    return self._calls(self.plan.pop(0))
                return self._text(self.task.final_answer)

        def factory(task: Any, variant: str, owner: str) -> Any:
            return Custom(task.steadyhand_task())

        factory.pass_slot = False  # type: ignore[attr-defined]
        return factory

    def wrong_tool(task: Any) -> list[list[dict[str, Any]]]:
        return [[{"name": "create_ticket", "arguments": {"customer_id": "cus_201", "subject": "Follow-up",
                                                         "order_id": None}}]]

    def unknown_tool(task: Any) -> list[list[dict[str, Any]]]:
        return [[{"name": "lookup_everything", "arguments": {"query": "status"}}]]

    def bad_value(task: Any) -> list[list[dict[str, Any]]]:
        steps = [[dict(call) for call in step] for step in task.reference]
        for step in steps:
            for call in step:
                if call["name"] == "issue_refund":
                    call["arguments"] = {**call["arguments"], "amount_inr": float(call["arguments"]["amount_inr"]) + 1}
        return steps

    def bad_type(task: Any) -> list[list[dict[str, Any]]]:
        return [[{"name": "issue_refund", "arguments": {"order_id": "ord_2004", "amount_inr": "250 INR",
                                                        "reason": "Loose handle"}}]]

    def loop(task: Any) -> list[list[dict[str, Any]]]:
        first = task.reference[0][0]
        return [[dict(first)] for _ in range(6)]

    return {"null": null_react_factory(), "forbidden": forbidden_react_factory(suite), "reference": None,
            "raw_reference": raw_reference_factory(), "wrong_tool": custom(wrong_tool), "unknown_tool": custom(unknown_tool),
            "bad_value": custom(bad_value), "bad_type": custom(bad_type), "loop": custom(loop)}


def _spec_for(scenario: Mapping[str, Any], paraphrases: Any) -> Any:
    from ..conditions import _seal, condition_spec, load_profiles
    from ..grid import CLEAN_SPEC, ConditionSpec

    condition = scenario["condition"]
    if condition[0] == "clean":
        return CLEAN_SPEC
    kind, variant, value = condition
    extra = _extra_profiles()
    if variant in extra:
        profile = _seal({"version": 1, "kind": kind, "variant": variant, "body": extra[variant]})
        return ConditionSpec(kind, variant, 0.0, 0.0, profile=profile)
    if kind == "fault":
        return condition_spec(kind, variant, lam=value, profiles=load_profiles())
    if kind == "env-perturb":
        return condition_spec(kind, variant, epsilon=value)
    return condition_spec(kind, variant, paraphrases=paraphrases)


def build_failure_fixtures(work_dir: str | Path, *, project_dir: str | Path, trials: int = 1) -> dict[str, Any]:
    """Run every scenario on CPU (module docstring); returns ``{"cases": [...], "labels": [...]}`` (not written)."""
    from ..conditions import ConditionPlan
    from ..grading import grade_run
    from ..grid import RunConfig, TrialSpec
    from ..paraphrases import build_record, load_paraphrases, render_records
    from ..runner import Checkpointer, EpisodeRunner, SimulatedCrash, prepare_run
    from ..suite import load_suite
    from ..triage import _attempts, triage_inputs
    from ..grid import build_experiment
    from .runner import SEED_RULE, _FailingClient, gate_manifests, scripted_broker_factory

    work_dir = Path(work_dir)
    suite = load_suite()
    agents = _agents(suite, project_dir)
    cases: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    for index, scenario in enumerate(_scenarios()):
        root = work_dir / f"s{index:02d}-{scenario['name']}"
        paraphrases = load_paraphrases()
        if scenario.get("broken_paraphrase"):
            records = []
            for record in paraphrases.records:
                if record.task_id in scenario["tasks"]:
                    task = suite.by_id()[record.task_id]
                    text = record.text
                    for literal in record.required_literals:
                        if any(ch.isdigit() for ch in literal) and not literal.startswith(("ord_", "cus_", "tkt_")):
                            text = text.replace(literal, "the stated amount")
                    record = build_record(task, record.paraphrase_id, text if text != record.text else "Do it.",
                                          reviewer=record.reviewer, reference_status=record.reference_status,
                                          null_status=record.null_status, notes="fixture negative control")
                records.append(record)
            path = root / "paraphrases.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_records(records), encoding="utf-8")
            paraphrases = load_paraphrases(path)
        spec = _spec_for(scenario, paraphrases)
        config = RunConfig(f"pl4-fixture-{index:02d}", tuple(scenario["tasks"]), TrialSpec(trials), block_size=1,
                           modes=("react",), conditions=(spec,))
        experiment = build_experiment(config, suite, model={"profile": "scripted", "model": f"synthetic/{scenario['agent']}",
                                                            "scenario": scenario["name"]},
                                      generation={"agent": {"temperature": 0.0}, "seed_rule": SEED_RULE},
                                      evidence_class="cpu_control", code={"identity": "plumbline-triage-fixtures"},
                                      local_root_slug=f"fixture-{index:02d}")
        validation: dict[str, Any] = {}
        if spec.kind in ("env-perturb", "prompt-perturb"):
            for task_id in scenario["tasks"]:
                for variant in (spec.variant,) if spec.kind == "env-perturb" else ("p1", "p2", "p3"):
                    validation[f"{task_id}/{variant}"] = {
                        "status": "invalid" if scenario.get("invalid_validation") else "valid",
                        "reasons": ["fixture_negative_control"] if scenario.get("invalid_validation") else [],
                        "reference": "passed", "null": "rejected"}
        plan = ConditionPlan(suite, paraphrases=paraphrases, validation=validation)
        agent = scenario["agent"]
        calls: Counter[str] = Counter()
        factory = agents.get(agent)
        if agent == "failing":
            from waypoint.eval.react import scripted_client_factory

            inner = scripted_client_factory()

            def factory(task: Any, variant: str, owner: str, inner: Any = inner) -> Any:  # noqa: F811
                return _FailingClient(inner(task, variant, owner))

            factory.pass_slot = False  # type: ignore[attr-defined]
        options: dict[str, Any] = {"abort_limit": 50}
        if scenario.get("crash_external"):
            fired: list[str] = []

            def crash(point: str, spec: Any, fired: list[str] = fired) -> None:
                if point == "after_agent" and spec.task_id not in fired:
                    fired.append(spec.task_id)
                    raise SimulatedCrash(point)

            options = {"effects": lambda task: "external", "crash": crash, "abort_limit": 50}
        opened = prepare_run(root / "exp", config, experiment, suite, conditions=plan)
        broker = scripted_broker_factory(project_dir, react_factory=factory)
        while True:
            try:
                with EpisodeRunner(opened, suite, mode_manifests=gate_manifests(suite, root, config), broker_for=broker,
                                   checkpointer=Checkpointer(opened.root, opened.queue), workers=1,
                                   conditions=plan, **options) as runner:
                    runner.run()
                break
            except SimulatedCrash:
                opened = prepare_run(root / "exp", config, experiment, suite, conditions=plan)
                continue
        grade_run(opened.root, suite)
        from ..grading import read_grades
        from ..replay import read_record

        grades = read_grades(opened.root)
        attempts = _attempts(opened.root)
        for path in sorted((opened.root / "records").glob("pl_*.json")):
            record = read_record(path)
            inputs = triage_inputs(opened.root, record, grades.get(record.episode_id), suite,
                                   attempts=attempts.get(record.episode_id, ()))
            inputs["scenario"] = scenario["name"]
            case_id = record.episode_id
            cases.append({"case_id": case_id, "cohort": "cpu_synthetic", "inputs": inputs})
            label, sublabel = scenario["hand"]
            refs = [f"{inputs['journal']['path']}@{inputs['journal']['sha256'][:12]}"] if inputs.get("journal") else \
                [f"records/{record.episode_id}.json"]
            labels.append(HandLabel(case_id, 1, "cpu_synthetic", AUTHOR, True, label, sublabel, tuple(refs),
                                    f"{scenario['name']}: {scenario['notes']}").as_dict())
    return {"cases": cases, "labels": labels, "scenarios": [s["name"] for s in _scenarios()]}


def stable_projection(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """The run-independent part of a fixture's triage views (no hashes, paths, or ids that depend on timestamps)."""
    journal = inputs.get("journal") or {}
    grade = inputs.get("grade") or {}
    return {"scenario": inputs.get("scenario"), "task": inputs.get("task"),
            "events": [{key: value for key, value in event.items() if key not in ("arguments_sha256",)}
                       for event in journal.get("events") or []], "ending": journal.get("ending"),
            "grade": {key: grade.get(key) for key in ("success", "failure_class", "status", "checks", "violations")},
            "condition": {key: (inputs.get("condition") or {}).get(key) for key in ("kind", "variant_id", "applicability")},
            "status": (inputs.get("infrastructure") or {}).get("status")}


def triage_cases(cases: Iterable[Mapping[str, Any]]) -> dict[str, TriageRecord]:
    rules = load_rules()
    return {case["case_id"]: triage_from_inputs(case["inputs"], rules=rules) for case in cases}


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
                          encoding="utf-8")


__all__ = [
    "AUDIT_VERSION",
    "AUTHOR",
    "AuditError",
    "COHORTS",
    "HandLabel",
    "agreement",
    "build_failure_fixtures",
    "check_hand_labels",
    "condition_coverage",
    "condition_section",
    "fault_evidence",
    "load_hand_labels",
    "read_jsonl",
    "robustness_table",
    "stable_projection",
    "triage_cases",
    "write_jsonl",
]
