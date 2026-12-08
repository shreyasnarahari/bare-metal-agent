"""Versioned, lead-owned decisions. Commit events are the publication boundary."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .briefs import Brief, BriefError, decode_json
from .messages import canonical_bytes
from .types import CODE, Trust, check_agent_id, check_run_id, check_sha256

LEDGER_VERSION = 1
_KEY = re.compile(r"[a-z][a-z0-9_.-]{0,63}")


@dataclass(frozen=True)
class Decision:
    decision_id: str
    key: str
    value_json: str
    status: str
    version: int
    parent_version: int
    actor_id: str
    rationale_code: str
    evidence_refs: tuple[str, ...]
    trust: Trust

    def __post_init__(self) -> None:
        check_run_id(self.decision_id)
        check_agent_id(self.actor_id)
        if not _KEY.fullmatch(self.key) or not CODE.fullmatch(self.rationale_code):
            raise ValueError("invalid decision key or rationale")
        if self.status not in {"proposed", "committed", "superseded", "rejected"}:
            raise ValueError("invalid decision status")
        if any(type(n) is not int or n < 0 for n in (self.version, self.parent_version)):
            raise ValueError("invalid decision version")
        value = decode_json(self.value_json, "/value_json")
        object.__setattr__(self, "value_json", canonical_bytes(value).decode())
        object.__setattr__(self, "trust", Trust(self.trust))
        refs = tuple(self.evidence_refs)
        if len(refs) > 32:
            raise ValueError("too many decision evidence references")
        for digest in refs:
            check_sha256(digest, "/evidence_refs")
        object.__setattr__(self, "evidence_refs", refs)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "evidence_refs": list(self.evidence_refs), "trust": self.trust.value}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


@dataclass(frozen=True)
class LedgerSnapshot:
    version: int
    decisions: tuple[Decision, ...]

    @property
    def sha256(self) -> str:
        return canonical_hash({"format": LEDGER_VERSION, "version": self.version,
                               "decisions": [d.sha256 for d in self.decisions]})

    def bindings(self, keys: Iterable[str] | None = None) -> list[dict[str, str]]:
        selected = None if keys is None else set(keys)
        return [{"decision_id": d.decision_id, "sha256": self.sha256}
                for d in self.decisions if selected is None or d.key in selected]


@dataclass(frozen=True)
class StaleDecision:
    key: str
    old_version: int
    new_version: int


class DecisionLedger:
    def __init__(self, lead: str, *, publish: Callable[..., Any] | None = None) -> None:
        check_agent_id(lead)
        self.lead = lead
        self._publish = publish
        self._lock = threading.RLock()
        self._versions = [LedgerSnapshot(0, ())]
        self._proposals: dict[str, Decision] = {}
        self._used: set[str] = set()

    @property
    def pending(self) -> tuple[Decision, ...]:
        with self._lock:
            return tuple(self._proposals[key] for key in sorted(self._proposals))

    def snapshot(self, version: int | None = None) -> LedgerSnapshot:
        with self._lock:
            if version is None:
                return self._versions[-1]
            if type(version) is not int or not 0 <= version < len(self._versions):
                raise BriefError("invalid_ledger", "/ledger_version", "unknown ledger version")
            return self._versions[version]

    def propose(self, actor: str, decision_id: str, key: str, value_json: str, *, rationale_code: str,
                evidence_refs: Iterable[str] = (), trust: Trust = Trust.UNTRUSTED) -> Decision:
        with self._lock:
            if decision_id in self._used:
                raise ValueError("decision id already exists")
            version = self.snapshot().version
            item = Decision(decision_id, key, value_json, "proposed", version, version, actor,
                            rationale_code, tuple(evidence_refs), trust)
            if self._publish is not None:
                self._publish("decision_proposed", actor_id=actor, decision_id=decision_id, version=version,
                              decision_sha256=item.sha256)
            self._used.add(decision_id)
            self._proposals[decision_id] = item
            return item

    def commit(self, actor: str, decision_id: str, *, supersession: str | None = None,
               expected_version: int | None = None) -> Decision:
        if actor != self.lead:
            raise PermissionError("only the lead commits decisions")
        with self._lock:
            old = self.snapshot()
            if expected_version is not None and old.version != expected_version:
                raise ValueError("ledger version changed")
            proposal = self._proposals[decision_id]
            visible = {d.key: d for d in old.decisions}
            previous = visible.get(proposal.key)
            if previous is not None and (not supersession or not CODE.fullmatch(supersession)):
                raise ValueError("existing decision requires an explicit supersession rationale")
            if previous is None and supersession is not None:
                raise ValueError("supersession requires an existing decision")
            item = replace(proposal, status="committed", actor_id=actor, version=old.version + 1,
                           parent_version=old.version, rationale_code=supersession or proposal.rationale_code)
            visible[item.key] = item
            snapshot = LedgerSnapshot(item.version, tuple(visible[key] for key in sorted(visible)))
            if self._publish is not None:
                self._publish("decision_superseded" if previous else "decision_committed", actor_id=actor,
                              decision_id=decision_id, version=item.version, decision_sha256=item.sha256,
                              snapshot_sha256=snapshot.sha256,
                              **({"previous_decision_id": previous.decision_id} if previous else {}))
            del self._proposals[decision_id]
            self._versions.append(snapshot)
            return item

    def check(self, brief: Brief, version: int) -> tuple[StaleDecision, ...]:
        with self._lock:
            used = self.snapshot(version)
            current = self.snapshot()
            by_id = {d.decision_id: d for d in used.decisions}
            by_key = {d.key: d for d in current.decisions}
            stale = []
            for index, binding in enumerate(brief.as_dict()["respect_decisions"]):
                decision = by_id.get(binding["decision_id"])
                if decision is None or binding["sha256"] != used.sha256:
                    raise BriefError("invalid_ledger", f"/respect_decisions/{index}", "decision binding mismatch")
                if by_key[decision.key].value_json != decision.value_json:
                    stale.append(StaleDecision(decision.key, used.version, current.version))
            return tuple(stale)

    def export(self) -> dict[str, Any]:
        with self._lock:
            return {"version": LEDGER_VERSION, "sha256": self.snapshot().sha256,
                    "history": [[d.as_dict() for d in snap.decisions if d.version == snap.version]
                                for snap in self._versions[1:]],
                    "pending": [d.as_dict() for d in self.pending]}

    @classmethod
    def restore(cls, lead: str, value: Mapping[str, Any], *, publish: Callable[..., Any] | None = None) -> DecisionLedger:
        ledger = cls(lead)
        visible: dict[str, Decision] = {}
        for index, (row,) in enumerate(value["history"], start=1):
            decision = Decision(**row)
            if (decision.version, decision.parent_version, decision.actor_id, decision.status) != (
                    index, index - 1, lead, "committed") or decision.decision_id in ledger._used:
                raise ValueError("invalid checkpoint decision history")
            visible[decision.key] = decision
            ledger._used.add(decision.decision_id)
            ledger._versions.append(LedgerSnapshot(index, tuple(visible[key] for key in sorted(visible))))
        for row in value["pending"]:
            decision = Decision(**row)
            if (decision.status != "proposed" or decision.decision_id in ledger._used
                    or decision.version != decision.parent_version or decision.version >= len(ledger._versions)):
                raise ValueError("invalid checkpoint proposal")
            ledger._used.add(decision.decision_id)
            ledger._proposals[decision.decision_id] = decision
        if ledger.export() != value:
            raise ValueError("checkpoint ledger hash mismatch")
        ledger._publish = publish
        return ledger
