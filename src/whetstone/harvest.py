"""Read-only local source discovery. The approved input tree is separate from all outputs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from steadyhand.journal import manifest_path_for
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.tasks import find_secrets

from .normalize import Rejected, check

MAX_BYTES = 8 << 20


def read_bytes(path: Path):
    check(not path.is_symlink() and path.is_file(), "source_unavailable", "file")
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    check(len(data) <= MAX_BYTES, "source_oversized", "bytes")
    return data


def document(path):
    value = strict_json_loads(read_bytes(path).decode())
    check(isinstance(value, dict), "source_unavailable", "document")
    return value


def sha(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


def safe_id(value):
    return isinstance(value, str) and re.fullmatch(r"[\w.:-]{1,128}", value) and not find_secrets(value)


@dataclass(frozen=True)
class SourceEpisode:
    episode_id: str
    source_kind: str
    task_id: str
    suite_sha256: str
    journal_path: Path
    record_path: Path | None
    journal_sha256: str
    journal_bytes: int
    manifest_sha256: str
    record_sha256: str | None
    registry_sha256: str
    policy_sha256: str | None
    blob_root: Path | None = None
    catalog_revision: int | None = None
    issue: str | None = None

    def identity(self):
        return {k: v for k, v in asdict(self).items() if k not in ("journal_path", "record_path", "blob_root")}

    def recheck(self):
        paths = [(self.journal_path, self.journal_sha256, "journal_sha256"),
                 (manifest_path_for(self.journal_path), self.manifest_sha256, "manifest_sha256")]
        if self.record_path:
            paths.append((self.record_path, self.record_sha256, "record_sha256"))
        for path, expected, field in paths:
            check(sha(path) == expected, "source_mismatch", field)


def source_episode(journal: Path, *, record=None, blob_root=None):
    manifest_path = manifest_path_for(journal)
    manifest = document(manifest_path)
    review = journal.with_suffix(".review.json")
    if record is None and review.exists():
        record = review
    data = document(record) if record else {}
    if record and record != review:
        kind, task = "plumbline", data["key"]["task_id"]
        suite = data["key"]["suite_sha256"]
    else:
        kind, task, suite = data.get("source_kind", "steadyhand"), data.get("task_id", "unknown"), data.get("suite_sha256", "")
    episode = manifest["episode_id"]
    check(all(safe_id(v) for v in (kind, task, episode)) and (kind in ("steadyhand", "plumbline", "switchboard")
          or re.fullmatch(r"public:[a-z0-9_]+", kind)), "source_unavailable", "identity")
    check(not suite or re.fullmatch("[0-9a-f]{64}", suite), "source_unavailable", "suite_sha256")
    check(re.fullmatch(r"ep_[a-f0-9]{16}", episode) and
          all(re.fullmatch("[0-9a-f]{64}", value) for value in
              [manifest["schema_sha256"], manifest["policy_sha256"], manifest.get("task_policy_sha256", "0"*64)]),
          "source_unavailable", "manifest")
    if manifest.get("context_config", {}).get("observations"):
        blob_root = blob_root or journal.parent / "blobs"
        check(not blob_root.is_symlink(), "unavailable:shaped_observation", "blob_root")
    else:
        blob_root = None
    revisions = []
    for line in read_bytes(journal).splitlines():
        event = strict_json_loads(line.decode())
        if event.get("event") == "observation_shaped" and type(event.get("catalog_revision")) is int:
            revisions.append(event["catalog_revision"])
    return SourceEpisode(episode, kind, task, suite, journal, record, sha(journal), journal.stat().st_size,
                         sha(manifest_path), sha(record) if record else None, manifest["schema_sha256"],
                         manifest.get("task_policy_sha256"), blob_root, max(revisions, default=None))


def discover(root: Path):
    """Join committed Plumbline ReAct records before considering adjacent reviewed verdicts."""
    root = root.resolve(strict=True)
    linked = {}
    for path in sorted(root.rglob("records/pl_*.json")):
        agent = document(path).get("agent") or {}
        journal = (agent.get("unit") or {}).get("journal")
        if journal:
            target = (path.parent.parent / agent["run_dir"] / journal).resolve()
            check(target.is_relative_to(root) and target not in linked, "source_mismatch", "agent.unit.journal")
            linked[target] = path
    journals = set(root.rglob("ep_*.jsonl")) | set(linked)
    for journal in sorted(journals):
        try:
            yield source_episode(journal, record=linked.get(journal),
                                 blob_root=root / "blobs" if (root / "blobs").is_dir() else None)
        except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
            # Even a malformed input gets a stable non-payload identifier and a ledger entry.
            name = canonical_hash(str(journal.relative_to(root)))
            code = exc.code if isinstance(exc, Rejected) else "source_unavailable"
            size = journal.stat().st_size if journal.is_file() else 0
            fingerprint = sha(journal) if 0 < size <= MAX_BYTES and not journal.is_symlink() else name
            yield SourceEpisode(name, "steadyhand", "unknown", "", journal, None, fingerprint, size, "", None, "", None,
                                issue=code)
