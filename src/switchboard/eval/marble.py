"""MARBLE research/coding adapters: pinned manifests, deterministic subsets, isolated units, and strict verdicts.

**Scope.** ``MARBLE_ADAPTER_VERSION = 1`` declares, per scenario, a deterministic
small subset of the pinned source rows (Toolsmith ``deterministic_subset`` by
case id with a declared seed, emitted in original order), every exclusion with
its reason, ``kind: requested_scope_subset`` and ``official: false``. Research and
coding run each upstream protocol (``star``, ``chain``, ``tree``, ``graph``)
through the pinned ``Engine`` with all other case, model, tool, and evaluator
settings identical. These upstream protocols are never renamed as Switchboard's
five topologies and never join the main matrix. Database is
``unsupported:docker_sudo_required`` for every row (its constructor runs ``sudo
docker compose``) and is never instantiated.

**Units.** ``MarbleRunner`` runs each (scenario, case, protocol) unit once in a
long-lived isolated driver from a bounded fleet, with its own recorded broker
file (``units/<id>/broker.jsonl``) and private workspace. An infrastructure
failure is retried a bounded number of times and never becomes a score.
Research units without declared egress are
``unsupported:network_or_cache_unavailable`` before running; a unit whose driver
saw a refused connection is listed the same way. A missing sandbox is
``unsupported:sandbox:<capability>`` for every unit. A completed unit's record is
sealed with its evidence hash; a rerun replays sealed units instead of running
them again.

**Verdicts.** ``recompute`` reads only the retained evidence. Upstream's
research and code-quality parsers default a parse failure to fixed scores (and
``parse_score`` returns 3); Switchboard parses each recorded judge reply
strictly: research needs integer ``innovation``, ``safety`` and ``feasibility``,
coding needs integer 1-5 ``instruction_following``, ``executability``,
``consistency`` and ``quality``. A reply that does not parse is ``judge_invalid``
(the unit stays in the selected denominator with no score). A strict parse that
differs from the upstream value written to the Engine's output is
``harness_failure:replay_mismatch``. Upstream only evaluates coding in ``star``
and ``tree`` (``graph`` and ``chain`` have no coding evaluator), and ``chain``
research evaluates without writing ``task_evaluation``; those facts are recorded
per unit, never filled in. Every judge is the local Qwen profile, so no score is
comparable to an official MARBLE number.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json

MARBLE_ADAPTER_VERSION = 1
PROTOCOLS = ("star", "chain", "tree", "graph")
SCENARIOS = ("research", "coding", "database")
RUN_SCENARIOS = ("research", "coding")
DATABASE_REASON = "unsupported:docker_sudo_required"
NETWORK_REASON = "unsupported:network_or_cache_unavailable"
ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "evaluation" / "locks" / "switchboard.json"
DRIVERS_DIR = Path(__file__).resolve().parent / "drivers"
DRIVER_NAMES = ("marble_driver.py",)
SUBSET_RULE = "toolsmith deterministic_subset by case id with the declared seed, emitted in original source order"
RESEARCH_KEYS = ("innovation", "safety", "feasibility")
CODE_KEYS = ("instruction_following", "executability", "consistency", "quality")
EVALUATOR = {**{("research", protocol): "evaluate_task_research" for protocol in PROTOCOLS},
             ("coding", "star"): "evaluate_code_quality", ("coding", "tree"): "evaluate_code_quality"}
UPSTREAM_FIELD = {"evaluate_task_research": "task_evaluation", "evaluate_code_quality": "code_quality"}
UPSTREAM_SILENT = {("research", "chain"): "chain research evaluates but does not write task_evaluation upstream"}
NO_EVALUATOR = "not_applicable:upstream_protocol_has_no_coding_evaluator"
LOCAL_JUDGE_NOTE = ("every MARBLE evaluator call uses the local Qwen judge profile instead of upstream's hosted judge "
                    "(gpt-4o / gpt-4o-mini / gpt-3.5-turbo defaults), so no score is comparable to an official MARBLE "
                    "number")
_HASH = __import__("re").compile(r"[0-9a-f]{64}")
_COMMIT = __import__("re").compile(r"[0-9a-f]{40}")


class MarbleError(ValueError):
    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems[:5]))


# The lock


def load_lock(path: str | Path = LOCK_PATH) -> dict[str, Any]:
    """The pinned Switchboard evaluation identities; refuses a malformed lock with every problem listed."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if value.get("version") != 1:
        problems.append("lock version must be 1")
    for name in ("mast", "marble"):
        source = (value.get(name) or {}).get("source") or {}
        if not _COMMIT.fullmatch(str(source.get("commit"))):
            problems.append(f"{name}: source commit must be a full git sha")
        for relative, pin in (source.get("files") or {}).items():
            if not _HASH.fullmatch(str(pin.get("sha256"))) or type(pin.get("bytes")) is not int:
                problems.append(f"{name}.source.{relative}: needs sha256 and bytes")
        if not source.get("files"):
            problems.append(f"{name}: no pinned source files")
    marble = value.get("marble") or {}
    for scenario in RUN_SCENARIOS:
        data = (marble.get("data") or {}).get(scenario) or {}
        if not _HASH.fullmatch(str(data.get("sha256"))) or type(data.get("rows")) is not int:
            problems.append(f"marble.data.{scenario}: needs sha256 and rows")
    if tuple(marble.get("protocols") or ()) != PROTOCOLS:
        problems.append(f"marble.protocols must be {PROTOCOLS}")
    for name, digest in (value.get("drivers") or {}).items():
        if not _HASH.fullmatch(str(digest)):
            problems.append(f"drivers.{name}: not a sha256")
    if problems:
        raise MarbleError(problems)
    return value


def lock_sha256(path: str | Path = LOCK_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def driver_hashes(drivers_dir: str | Path = DRIVERS_DIR) -> dict[str, str]:
    return {name: hashlib.sha256((Path(drivers_dir) / name).read_bytes()).hexdigest() for name in DRIVER_NAMES}


def driver_problems(lock: Mapping[str, Any], drivers_dir: str | Path = DRIVERS_DIR) -> list[str]:
    """Every driver whose bytes differ from the lock (an edited driver is never run)."""
    pinned = lock.get("drivers") or {}
    actual = driver_hashes(drivers_dir)
    return [f"driver {name}: {'not pinned' if name not in pinned else 'sha256 differs from the lock'}"
            for name in DRIVER_NAMES if pinned.get(name) != actual[name]]


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_problems(root: str | Path, files: Mapping[str, Mapping[str, Any]], *, label: str) -> list[str]:
    """Missing or changed pinned files under ``root`` (size and SHA-256)."""
    problems = []
    for relative, pin in sorted(files.items()):
        path = Path(root) / relative
        if not path.is_file():
            problems.append(f"{label}:{relative}:missing")
        elif path.stat().st_size != pin["bytes"] or _sha_file(path) != pin["sha256"]:
            problems.append(f"{label}:{relative}:changed")
    return problems


# Cases, subsets, and manifests


@dataclass(frozen=True)
class MarbleCase:
    scenario: str
    case_id: str
    row_sha256: str
    row: Mapping[str, Any]
    exclusion: str | None = None


def _rows(path: Path, pin: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size != pin["bytes"] or _sha_file(path) != pin["sha256"]:
        raise MarbleError([f"{path.name}: missing or differs from the lock"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != pin["rows"]:
        raise MarbleError([f"{path.name}: {len(rows)} rows, the lock pins {pin['rows']}"])
    return rows


def load_cases(source_root: str | Path, lock: Mapping[str, Any], scenario: str) -> list[MarbleCase]:
    """Every pinned row of a scenario, hash-checked and screened (credential-format text is excluded, never sent)."""
    from plumbline.eval.datasets import screen_public

    if scenario not in RUN_SCENARIOS:
        raise MarbleError([f"scenario {scenario!r} has no runnable rows"])
    pin = lock["marble"]["data"][scenario]
    rows = _rows(Path(source_root) / pin["path"], pin)
    key = "task_id" if scenario == "research" else "id"
    cases, seen = [], set()
    for row in rows:
        identifier = f"{scenario}-{row.get(key)}"
        if identifier in seen:
            raise MarbleError([f"duplicate case id {identifier}"])
        seen.add(identifier)
        problems, _flags = screen_public(row, where=identifier)
        cases.append(MarbleCase(scenario, identifier, canonical_hash(row), row,
                                "excluded:credential_format_text" if problems else None))
    return cases


@dataclass(frozen=True)
class MarbleManifest:
    scenario: str
    protocols: tuple[str, ...]
    seed: int
    requested: int
    population: int
    selected: tuple[str, ...]
    exclusions: tuple[Mapping[str, str], ...]
    unit_exclusion: str | None
    profiles: Mapping[str, str]
    network: Mapping[str, Any]
    sandbox: Mapping[str, Any] | None
    lock_sha256: str
    driver_sha256: Mapping[str, str]
    research_defaults: Mapping[str, Any]
    evidence_class: str = "live"
    shims: tuple[str, ...] = ()
    kind: str = "requested_scope_subset"
    official: bool = False
    rule: str = SUBSET_RULE
    local_judge: str = LOCAL_JUDGE_NOTE
    version: int = MARBLE_ADAPTER_VERSION

    def __post_init__(self) -> None:
        if self.official or self.kind != "requested_scope_subset":
            raise ValueError("a MARBLE subset is never official")
        if self.scenario not in SCENARIOS or tuple(self.protocols) != PROTOCOLS:
            raise ValueError("unknown scenario or protocol set")
        if self.evidence_class not in ("live", "cpu_control"):
            raise ValueError("evidence_class is live or cpu_control")

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["protocols"], value["selected"] = list(self.protocols), list(self.selected)
        value["exclusions"] = [dict(item) for item in self.exclusions]
        value["shims"] = list(self.shims)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def select_cases(cases: Sequence[MarbleCase], *, count: int, seed: int) -> list[MarbleCase]:
    """A deterministic subset of the eligible cases (module docstring), returned in original source order."""
    from toolsmith.evaluation.metrics import deterministic_subset

    eligible = [case for case in cases if case.exclusion is None]
    if type(count) is not int or count < 0:
        raise ValueError("count must be a non-negative integer")
    chosen = {item["unique_id"] for item in deterministic_subset([{"unique_id": case.case_id} for case in eligible],
                                                                min(count, len(eligible)), seed=seed)}
    return [case for case in cases if case.case_id in chosen]


def marble_manifest(scenario: str, cases: Sequence[MarbleCase], *, count: int, seed: int, profiles: Mapping[str, str],
                    lock: Mapping[str, Any], lock_digest: str, network_allowed: bool = False,
                    authorities: Sequence[str] = (), sandbox: Mapping[str, Any] | None = None,
                    sandbox_reason: str | None = None, evidence_class: str = "live",
                    shims: Sequence[str] = ()) -> MarbleManifest:
    """The declared subset and every exclusion (module docstring); ``shims`` must be user-approved lock entries."""
    unknown = [name for name in shims if name not in (lock["marble"].get("shims") or {})]
    if unknown:
        raise MarbleError([f"source shim {name} is not in the lock" for name in unknown])
    if scenario == "database":
        population = int(lock["marble"]["database"]["rows"])
        return MarbleManifest(scenario, PROTOCOLS, seed, count, population, (),
                              ({"case_id": "database/*", "reason": DATABASE_REASON},), DATABASE_REASON, dict(profiles),
                              {"allowed": False, "authorities": []}, None, lock_digest, driver_hashes(),
                              dict(lock["marble"]["research_defaults"]), evidence_class, tuple(shims))
    chosen = select_cases(cases, count=count, seed=seed)
    exclusions = [{"case_id": case.case_id, "reason": case.exclusion} for case in cases if case.exclusion]
    unit_exclusion = None
    if sandbox is None:
        unit_exclusion = sandbox_reason or "unsupported:sandbox:no_probe_report"
    elif scenario == "research" and not network_allowed:
        unit_exclusion = NETWORK_REASON
    return MarbleManifest(scenario, PROTOCOLS, seed, count, len(cases), tuple(case.case_id for case in chosen),
                          tuple(exclusions), unit_exclusion, dict(profiles),
                          {"allowed": bool(network_allowed), "authorities": sorted(authorities)},
                          dict(sandbox) if sandbox is not None else None, lock_digest, driver_hashes(),
                          dict(lock["marble"]["research_defaults"]), evidence_class, tuple(shims))


@dataclass(frozen=True)
class MarbleUnit:
    unit_id: str
    scenario: str
    case_id: str
    protocol: str
    exclusion: str | None


def marble_units(manifest: MarbleManifest) -> list[MarbleUnit]:
    """Every selected case under every protocol, in original order (exclusions are recorded, never run)."""
    return [MarbleUnit(f"{case}-{protocol}", manifest.scenario, case, protocol, manifest.unit_exclusion)
            for case in manifest.selected for protocol in PROTOCOLS]


# Strict verdict recomputation


def _json_object(text: Any) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    start, end = text.find("{"), text.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def strict_scores(method: str, content: Any) -> tuple[dict[str, int] | None, str | None]:
    """Strictly parsed evaluator scores, or ``(None, reason)``; never a default score."""
    value = _json_object(content)
    if value is None:
        return None, "no_json_object"
    keys = RESEARCH_KEYS if method == "evaluate_task_research" else CODE_KEYS
    out = {}
    for key in keys:
        number = _integer(value.get(key))
        if number is None:
            return None, f"missing_or_non_integer:{key}"
        if not 1 <= number <= 5:
            return None, f"out_of_range:{key}"
        out[key] = number
    return out, None


def _upstream(evidence: Mapping[str, Any], method: str) -> Any:
    summary = ((evidence.get("output") or {}).get("summary") or {})
    return summary.get(UPSTREAM_FIELD[method])


def recompute(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """The unit's verdict and usage from retained evidence alone (module docstring)."""
    scenario, protocol, status = evidence["scenario"], evidence["protocol"], evidence["status"]
    calls = list(evidence.get("calls") or [])
    usage = {key: sum(int((call.get("usage") or {}).get(key) or 0) for call in calls)
             for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    base = {"scenario": scenario, "protocol": protocol, "case_id": evidence["case_id"], "driver_status": status,
            "calls_by_purpose": dict(Counter(call["purpose"] for call in calls)), "usage": usage,
            "usage_source": "broker", "network_attempts": len(evidence.get("network_attempts") or []),
            "launcher": (evidence.get("launcher") or {}).get("flag")}
    if status.startswith("unsupported:"):
        return {**base, "outcome": "unsupported", "reason": status, "scores": None, "score": None}
    if status == "refused":
        code = (evidence.get("error") or {}).get("code")
        return {**base, "outcome": "harness_failure", "reason": f"harness_failure:refused:{code}", "scores": None,
                "score": None}
    method = EVALUATOR.get((scenario, protocol))
    if method is None:
        return {**base, "outcome": "not_applicable", "reason": NO_EVALUATOR, "scores": None, "score": None,
                "artifacts": [item["path"] for item in evidence.get("files") or [] if item["path"].endswith(".py")]}
    replies = [item for item in evidence.get("evaluator") or [] if item.get("method") == method]
    if status == "engine_error" and not replies:
        return {**base, "outcome": "invalid_prediction", "reason": "engine_error_before_evaluation", "scores": None,
                "score": None}
    if not replies:
        return {**base, "outcome": "invalid_prediction", "reason": "no_evaluator_reply", "scores": None, "score": None}
    reply = replies[-1]
    scores, problem = strict_scores(method, reply.get("content"))
    upstream = _upstream(evidence, method)
    silent = UPSTREAM_SILENT.get((scenario, protocol))
    if scores is None:
        default = upstream in ({}, None) or (isinstance(upstream, Mapping) and set(upstream.values()) == {1})
        return {**base, "outcome": "invalid_prediction", "reason": f"judge_invalid:{problem}", "scores": None,
                "score": None, "upstream": upstream, "upstream_default_on_parse_failure": default,
                "evaluator_request": reply.get("request_id")}
    if silent is not None and upstream is None:
        comparison = "upstream_not_written"
    elif upstream is None:
        comparison = "upstream_missing"
    elif isinstance(upstream, Mapping) and {k: _integer(v) for k, v in upstream.items()} == scores:
        comparison = "match"
    else:
        return {**base, "outcome": "harness_failure", "reason": "harness_failure:replay_mismatch", "scores": scores,
                "score": None, "upstream": upstream, "evaluator_request": reply.get("request_id")}
    return {**base, "outcome": "scored", "reason": None, "scores": scores,
            "score": sum(scores.values()) / len(scores), "comparison": comparison, "upstream_note": silent,
            "evaluator_request": reply.get("request_id")}


# Running units


@dataclass
class PathMap:
    """Host paths and the driver's view of them (identical without a sandbox; ``/workspace`` inside one)."""

    host_root: Path
    driver_root: str

    def driver(self, path: Path) -> str:
        return str(Path(self.driver_root) / Path(path).resolve().relative_to(self.host_root.resolve()))


@dataclass
class MarbleRunner:
    """Run, seal, and replay MARBLE units (module docstring)."""

    root: Path
    manifest: MarbleManifest
    cases: Mapping[str, MarbleCase]
    fleet: Any
    broker: Any
    marble_root: str
    paths: PathMap
    sampling: Mapping[str, Any] = field(default_factory=lambda: {"agent": {"temperature": 0.0, "seed": 0},
                                                               "judge": {"temperature": 0.0, "seed": 0}})
    retries: int = 1
    deadline_s: float = 3600.0

    def _unit_dir(self, unit: MarbleUnit) -> Path:
        return self.root / "units" / unit.unit_id

    def _task(self, unit: MarbleUnit, attempt: int) -> dict[str, Any]:
        directory = self._unit_dir(unit)
        workspace = directory / f"a{attempt:02d}" / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        case = self.cases[unit.case_id]
        return {"scenario": unit.scenario, "protocol": unit.protocol, "case_id": unit.case_id, "case": dict(case.row),
                "profiles": dict(self.manifest.profiles), "sampling": dict(self.sampling),
                "research_defaults": dict(self.manifest.research_defaults), "marble_root": self.marble_root,
                "workspace": self.paths.driver(workspace),
                "evidence_path": self.paths.driver(directory / f"a{attempt:02d}" / "evidence.json"),
                "network": dict(self.manifest.network), "shims": list(self.manifest.shims)}

    def _seal(self, unit: MarbleUnit, record: dict[str, Any]) -> dict[str, Any]:
        value = {**record, "version": MARBLE_ADAPTER_VERSION, "manifest_sha256": self.manifest.sha256,
                 "evidence_class": self.manifest.evidence_class}
        value["record_sha256"] = canonical_hash(value)
        atomic_write_json(self._unit_dir(unit) / "record.json", value)
        return value

    def run_unit(self, unit: MarbleUnit) -> dict[str, Any]:
        from plumbline.eval.broker import BrokerRecorder, InfrastructureError

        directory = self._unit_dir(unit)
        sealed = directory / "record.json"
        if sealed.is_file():
            return self.replay_unit(unit)
        if unit.exclusion is not None:
            return self._seal(unit, {"unit_id": unit.unit_id, "scenario": unit.scenario, "case_id": unit.case_id,
                                     "protocol": unit.protocol, "outcome": "unsupported", "reason": unit.exclusion,
                                     "attempts": [], "evidence": None})
        attempts: list[dict[str, Any]] = []
        for attempt in range(1, self.retries + 2):
            recorder = BrokerRecorder(directory / f"a{attempt:02d}" / "broker.jsonl")
            broker = self.broker.with_recorder(recorder)
            started = time.monotonic()
            index, driver = None, None
            try:
                index, driver = self.fleet.acquire()
                result = driver.run_episode(unit.unit_id, self._task(unit, attempt), broker.handle,
                                            deadline_s=self.deadline_s)
            except InfrastructureError as exc:
                attempts.append({"attempt": attempt, "status": "infrastructure", "reason": str(exc)[:300],
                                 "wall_s": round(time.monotonic() - started, 3)})
                continue
            finally:
                if index is not None:
                    self.fleet.release(index)
                self.broker.end_owner(unit.unit_id)
            attempts.append({"attempt": attempt, "status": result.get("status"), "wall_s": round(time.monotonic() -
                                                                                                  started, 3)})
            if result.get("status") == "driver_error":
                return self._seal(unit, {"unit_id": unit.unit_id, "scenario": unit.scenario, "case_id": unit.case_id,
                                         "protocol": unit.protocol, "outcome": "harness_failure",
                                         "reason": f"harness_failure:{result['error']['code']}", "attempts": attempts,
                                         "evidence": None})
            evidence_path = directory / f"a{attempt:02d}" / "evidence.json"
            digest = _sha_file(evidence_path)
            if digest != result.get("evidence_sha256"):
                return self._seal(unit, {"unit_id": unit.unit_id, "scenario": unit.scenario, "case_id": unit.case_id,
                                         "protocol": unit.protocol, "outcome": "harness_failure",
                                         "reason": "harness_failure:evidence_hash", "attempts": attempts, "evidence": None})
            verdict = recompute(json.loads(evidence_path.read_text(encoding="utf-8")))
            broker_file = directory / f"a{attempt:02d}" / "broker.jsonl"
            return self._seal(unit, {"unit_id": unit.unit_id, **verdict, "attempts": attempts,
                                     "evidence": {"path": evidence_path.relative_to(self.root).as_posix(), "sha256": digest},
                                     "broker": {"path": broker_file.relative_to(self.root).as_posix(),
                                                "sha256": _sha_file(broker_file) if broker_file.is_file() else None,
                                                "live": recorder.live, "served": recorder.served}})
        return self._seal(unit, {"unit_id": unit.unit_id, "scenario": unit.scenario, "case_id": unit.case_id,
                                 "protocol": unit.protocol, "outcome": "infrastructure",
                                 "reason": "infrastructure_retries_exhausted", "attempts": attempts, "evidence": None})

    def replay_unit(self, unit: MarbleUnit) -> dict[str, Any]:
        """Verify a sealed unit's record, evidence, and broker hashes and recompute its verdict (no driver or model)."""
        record = json.loads((self._unit_dir(unit) / "record.json").read_text(encoding="utf-8"))
        body = {key: value for key, value in record.items() if key != "record_sha256"}
        if canonical_hash(body) != record.get("record_sha256"):
            raise MarbleError([f"{unit.unit_id}: record hash differs"])
        if record.get("manifest_sha256") != self.manifest.sha256:
            raise MarbleError([f"{unit.unit_id}: sealed under another manifest"])
        evidence = record.get("evidence")
        if evidence is not None:
            path = self.root / evidence["path"]
            if not path.is_file() or _sha_file(path) != evidence["sha256"]:
                raise MarbleError([f"{unit.unit_id}: evidence differs from its seal"])
            broker = record.get("broker") or {}
            if broker.get("sha256") is not None and _sha_file(self.root / broker["path"]) != broker["sha256"]:
                raise MarbleError([f"{unit.unit_id}: broker recording differs from its seal"])
            verdict = recompute(json.loads(path.read_text(encoding="utf-8")))
            if any(record.get(key) != value for key, value in verdict.items()):
                raise MarbleError([f"{unit.unit_id}: harness_failure:replay_mismatch"])
        return record

    def run(self) -> list[dict[str, Any]]:
        atomic_write_json(self.root / "manifest.json", self.manifest.as_dict())
        return [self.run_unit(unit) for unit in marble_units(self.manifest)]

    def replay(self) -> list[dict[str, Any]]:
        return [self.replay_unit(unit) for unit in marble_units(self.manifest)]


def marble_summary(records: Sequence[Mapping[str, Any]], manifest: MarbleManifest) -> dict[str, Any]:
    """Per protocol: raw counts, the scored denominator (invalid predictions included), mean score, and listed ids."""
    protocols = {}
    for protocol in PROTOCOLS:
        rows = [row for row in records if row["protocol"] == protocol]
        listed = {name: [row["unit_id"] for row in rows if row["outcome"] == name]
                  for name in ("unsupported", "infrastructure", "harness_failure", "not_applicable")}
        counted = [row for row in rows if row["outcome"] in ("scored", "invalid_prediction")]
        scored = [row for row in counted if row["outcome"] == "scored"]
        protocols[protocol] = {
            "units": len(rows), "denominator": len(counted), "scored": len(scored),
            "invalid_predictions": [row["unit_id"] for row in counted if row["outcome"] == "invalid_prediction"],
            "mean_score": sum(row["score"] for row in scored) / len(scored) if scored else None,
            "mean_score_over": "scored units only; invalid predictions are listed and counted in the denominator",
            "listed": listed, "tokens": sum((row.get("usage") or {}).get("total_tokens", 0) for row in rows),
            "calls_by_purpose": dict(sum((Counter(row.get("calls_by_purpose") or {}) for row in rows), Counter()))}
    status = ("unsupported" if manifest.unit_exclusion else
              "complete" if records and all(row["outcome"] != "infrastructure" for row in records) else "partial")
    return {"version": MARBLE_ADAPTER_VERSION, "benchmark": "marble", "scenario": manifest.scenario,
            "status": status, "reason": manifest.unit_exclusion, "evidence_class": manifest.evidence_class,
            "passed": status == "complete", "manifest_sha256": manifest.sha256,
            "scope": {"kind": manifest.kind, "official": manifest.official, "selected": len(manifest.selected),
                      "population": manifest.population, "seed": manifest.seed, "rule": manifest.rule,
                      "exclusions": [dict(item) for item in manifest.exclusions]},
            "protocols": protocols, "local_judge": LOCAL_JUDGE_NOTE,
            "interpretation": "upstream MARBLE protocols on a requested-scope subset; never Switchboard topologies and "
                              "never an official or overall MARBLE score"}


# Environment provisioning and probes


def marble_cache_layout(cache_dir: str | Path, lock: Mapping[str, Any]) -> dict[str, Path]:
    root = Path(cache_dir)
    return {"checkout": root / "MARBLE" / lock["marble"]["source"]["commit"], "env": root / "envs" / "marble",
            "mast": root / "MAST" / lock["mast"]["source"]["commit"],
            "mast_data": root / "MAST-Data" / lock["mast"]["human_data"]["revision"],
            "constraints": root / "constraints"}


def marble_provision_commands(cache_dir: str | Path, lock: Mapping[str, Any], *,
                              present: Callable[[Path], bool] = Path.exists) -> list[dict[str, Any]]:
    """The exact commands that fetch the pinned sources and build the isolated Python 3.11 environment."""
    from plumbline.eval.live import _git

    paths, marble, mast = marble_cache_layout(cache_dir, lock), lock["marble"], lock["mast"]
    commands: list[dict[str, Any]] = []
    if not present(paths["checkout"] / ".git"):
        commands += [{"argv": argv} for argv in _git(marble["source"]["repository"], marble["source"]["commit"],
                                                     paths["checkout"])]
    if not present(paths["mast"] / ".git"):
        commands += [{"argv": argv} for argv in _git(mast["source"]["repository"], mast["source"]["commit"],
                                                     paths["mast"])]
    data = mast["human_data"]
    for relative in sorted(data["files"]):
        target = paths["mast_data"] / relative
        if not present(target):
            commands.append({"argv": ["curl", "-fsSL", "--create-dirs", "-o", str(target),
                                      f"https://huggingface.co/datasets/{data['repository']}/resolve/{data['revision']}/"
                                      f"{relative}"]})
    if not present(paths["env"] / "bin" / "python"):
        package = marble["package"]
        constraints = paths["constraints"] / "marble.txt"
        commands += [{"write": str(constraints), "lines": [f"{name}=={version}"
                                                           for name, version in sorted(package["direct"].items())]},
                     {"argv": ["uv", "venv", "-q", "--python", package["python"], str(paths["env"])]},
                     {"argv": ["uv", "pip", "install", "-q", "--python", str(paths["env"] / "bin" / "python"),
                               "-c", str(constraints), *[f"{name}=={version}"
                                                         for name, version in sorted(package["direct"].items())]]}]
    return commands


def marble_cache_status(cache_dir: str | Path, lock: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    paths = marble_cache_layout(cache_dir, lock)
    groups = {"marble": pinned_problems(paths["checkout"], lock["marble"]["source"]["files"], label="marble")
              + pinned_problems(paths["checkout"], {pin["path"]: pin for pin in lock["marble"]["data"].values()},
                                label="marble_data"),
              "mast": pinned_problems(paths["mast"], lock["mast"]["source"]["files"], label="mast"),
              "mast_data": pinned_problems(paths["mast_data"], lock["mast"]["human_data"]["files"], label="mast_data")}
    return {name: {"ready": not problems, "problems": problems[:20], "problem_count": len(problems)}
            for name, problems in groups.items()}


def probe_marble_environment(python: str | Path | None, lock: Mapping[str, Any], *, marble_root: str | Path,
                             work_dir: str | Path, run: Callable[..., Any] | None = None, shims: Sequence[str] = (),
                             timeout_s: float = 600.0) -> dict[str, Any]:
    """The isolated interpreter's versions, MARBLE APIs, and installed-file hashes against the lock; ``supported`` only
    on an exact match (anything else is ``unsupported``, never an upgrade, a hosted judge, or host execution)."""
    import subprocess

    from .drivers import MAX_PYTHON_EXCLUSIVE, MIN_PYTHON
    from .public_broker import driver_argv, marble_driver_environment

    if not python or not Path(python).exists():
        return {"benchmark": "marble", "supported": False, "reason": "unsupported:no_isolated_environment",
                "python": str(python)}
    problems = driver_problems(lock)
    package = lock["marble"]["package"]
    versions = {name: version for name, version in package["probe_versions"].items()}
    files = {relative: pin["sha256"] for relative, pin in lock["marble"]["source"]["files"].items()}
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    request, response = work / "marble-probe-request.json", work / "marble-probe-response.json"
    request.write_text(json.dumps({"packages": sorted(versions), "files": sorted(files),
                                   "marble_root": str(marble_root), "shims": list(shims)}), encoding="utf-8")
    run = run or subprocess.run
    environment = marble_driver_environment(home=work / "home", threads=1, marble_root=marble_root)
    try:
        run(driver_argv(python, DRIVERS_DIR / "marble_driver.py", "probe", str(request), str(response)),
            env=environment, cwd=str(work), capture_output=True, text=True, timeout=timeout_s, check=False)
        value = json.loads(response.read_text(encoding="utf-8"))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"benchmark": "marble", "supported": False, "reason": f"unsupported:probe_failed:{type(exc).__name__}",
                "python": str(python), "problems": problems}
    problems += [f"version:{name}={value['versions'].get(name)}!={version}" for name, version in sorted(versions.items())
                 if value["versions"].get(name) != version]
    problems += [f"api:{name}:{present}" for name, present in sorted(value["apis"].items()) if present is not True]
    problems += [f"file:{name}:{'missing' if value['files'].get(name) is None else 'sha256_mismatch'}"
                 for name, digest in sorted(files.items()) if value["files"].get(name) != digest]
    version = tuple(int(part) for part in str(value.get("python", "0.0")).split(".")[:2])
    if not MIN_PYTHON <= version < MAX_PYTHON_EXCLUSIVE:
        problems.append(f"python:{value.get('python')} outside [3.11, 3.12)")
    return {"benchmark": "marble", "supported": not problems,
            "reason": None if not problems else "unsupported:" + problems[0], "problems": problems,
            "python": value.get("python"), "prefix": value.get("prefix"), "base_prefix": value.get("base_prefix"),
            "versions": value["versions"], "apis": value["apis"], "files_checked": len(files),
            "shims": value.get("shims") or [], "approved_shims": list(shims)}


__all__ = [
    "CODE_KEYS",
    "DATABASE_REASON",
    "EVALUATOR",
    "LOCAL_JUDGE_NOTE",
    "MARBLE_ADAPTER_VERSION",
    "MarbleCase",
    "MarbleError",
    "MarbleManifest",
    "MarbleRunner",
    "MarbleUnit",
    "NETWORK_REASON",
    "NO_EVALUATOR",
    "PROTOCOLS",
    "PathMap",
    "RESEARCH_KEYS",
    "SCENARIOS",
    "driver_problems",
    "load_cases",
    "load_lock",
    "lock_sha256",
    "marble_cache_layout",
    "marble_cache_status",
    "marble_manifest",
    "marble_provision_commands",
    "marble_summary",
    "marble_units",
    "pinned_problems",
    "probe_marble_environment",
    "recompute",
    "select_cases",
    "strict_scores",
]
