"""Versioned, resumable local JSONL. The checkpoint commits only fsynced prefixes."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path

from plumbline.runner import write_json_durably
from tidemark.scheduler import PREFETCH, REQUIRED
from toolsmith.evaluation.models import canonical_hash

from .harvest import MAX_BYTES, document
from .holdouts import load_holdout
from .normalize import RULES, Rejected, check, compact, normalize
from .replay import on_replay_thread
from .verify import verify

LEDGERS = ("sources.jsonl", "samples.jsonl", "rejects.jsonl")
BLOCKING = {"masked_empty", "mask_mapping_unavailable", "template_mismatch", "render_mismatch"}


def manifest(sources, identity, limit, holdout):
    code = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in ("normalize", "verify", "harvest", "masks", "rendering", "corpus")}
    return {"version": 1, "rules": RULES, "code": code, "template": identity.record(), "limit": limit,
            "holdout": holdout.identity(), "sources_sha256": canonical_hash([s.identity() for s in sources])}


def _verify(source, holdout, tokenizer, suite):
    try:
        return verify(source, holdout=holdout, tokenizer=tokenizer, suite=suite)
    except Rejected as exc:
        return exc.record(source.episode_id)


def verified(sources, tokenizer, holdout, runtime=None, suite=None):
    """Bound both queued items and worst-case prepared bytes. HF tokenizers stay in the parent."""
    if runtime is None:
        for source in sources:
            yield source, _verify(source, holdout, tokenizer, suite)
        return
    depth = min(runtime.prefetcher.depth + 1, max(1, runtime.prefetcher.bytes_limit // (3 * MAX_BYTES)))
    pending = deque()
    for source in sources:
        priority = PREFETCH if pending else REQUIRED
        if source.blob_root or source.source_kind == "plumbline":
            future = runtime.submit_io(_verify, source, holdout, tokenizer, suite, priority=priority)
        else:
            future = runtime.submit_cpu(_verify, source, holdout, None, None, priority=priority)
        pending.append((source, future))
        if len(pending) >= depth:
            first, ready = pending.popleft()
            yield first, ready.result()
    for source, future in pending:
        yield source, future.result()


def _outcome(source, result, tokenizer, identity, limit):
    if isinstance(result, dict):
        return result
    try:
        check(not identity.live or result.evidence_class == "live", "verdict_unavailable", "evidence_class")
        return normalize(result, tokenizer, identity, limit=limit).as_dict()
    except Rejected as exc:
        return exc.record(source.episode_id)


class Prefix:
    def __init__(self, handles):
        self.handles = handles
        self.hashes = {name: hashlib.sha256() for name in handles}
        self.rejected = Counter()
        self.count = 0
        self.catalogs = {}

    def line(self, name, value, *, compare):
        # Tool field order is part of the Jinja prompt. Keep it through JSONL round trips.
        data = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
        handle = self.handles[name]
        if compare:
            check(handle.read(len(data)) == data, "source_mismatch", name, self.count)
        else:
            handle.write(data)
        self.hashes[name].update(data)

    def append(self, source, row, *, compare):
        rejection = row["reject_code"]
        target = "rejects.jsonl" if rejection else "samples.jsonl"
        if rejection:
            self.rejected[rejection] += 1
        if source.catalog_revision is not None:
            self.catalogs[source.episode_id] = source.catalog_revision
        self.line(target, row, compare=compare)
        self.line("sources.jsonl", dict(source.identity(), ledger=target, row_sha256=canonical_hash(row)),
                  compare=compare)
        self.count += 1

    def state(self, contract):
        return {"version": 1, "manifest_sha256": canonical_hash(contract), "prefix": self.count,
                "accepted": self.count - sum(self.rejected.values()), "rejects": dict(self.rejected),
                "blocked": bool(BLOCKING.intersection(self.rejected)), "catalog_revisions": self.catalogs,
                "files": {name: {"bytes": handle.tell(), "sha256": self.hashes[name].hexdigest()}
                          for name, handle in self.handles.items()}}

    def commit(self, root, contract):
        for handle in self.handles.values():
            handle.flush()
            os.fsync(handle.fileno())
        write_json_durably(root / "checkpoint.json", self.state(contract))


def _run(root, sources, tokenizer, identity, limit, holdout, runtime, suite, replay):
    holdout = holdout or load_holdout()
    contract = manifest(sources, identity, limit, holdout)
    manifest_path, checkpoint = root / "manifest.json", root / "checkpoint.json"
    if replay or manifest_path.exists():
        check(compact(document(manifest_path)) == compact(contract), "source_mismatch", "manifest")
    else:
        check(not checkpoint.exists() and not any((root / name).exists() for name in LEDGERS),
              "source_mismatch", "manifest")
        write_json_durably(manifest_path, contract)
    saved = document(checkpoint) if replay or checkpoint.exists() else None
    previous = saved["prefix"] if saved else 0
    check(type(previous) is int and 0 <= previous <= len(sources) and (not replay or previous == len(sources)),
          "source_mismatch", "prefix")
    with ExitStack() as stack:
        handles = {}
        for name in LEDGERS:
            path = root / name
            check(not path.is_symlink(), "source_mismatch", name)
            handles[name] = stack.enter_context(path.open("rb" if replay else "r+b" if path.exists() else "x+b"))
        prefix = Prefix(handles)
        for source, verified_row in verified(sources[:previous], tokenizer, holdout, suite=suite):
            if not source.issue:
                source.recheck()
            prefix.append(source, _outcome(source, verified_row, tokenizer, identity, limit), compare=True)
        if saved:
            check(compact(saved) == compact(prefix.state(contract)), "source_mismatch", "checkpoint")
        for name, handle in handles.items():
            if previous == len(sources):
                check(not handle.read(1), "source_mismatch", name)
            elif not replay:
                # Only an interrupted append beyond the last verified safe point is discarded.
                handle.truncate()
        if not replay:
            if not saved:
                prefix.commit(root, contract)
            for source, result in verified(sources[previous:], tokenizer, holdout, runtime, suite):
                prefix.append(source, _outcome(source, result, tokenizer, identity, limit), compare=False)
                if prefix.count % 32 == 0 or prefix.count == len(sources):
                    prefix.commit(root, contract)
        return prefix.state(contract)


def build_corpus(root, sources, tokenizer, identity, *, runtime, limit=8192, holdout=None, suite=None, drive=None):
    started = time.monotonic()
    root = Path(root)
    state = _run(root, list(sources), tokenizer, identity, limit, holdout, runtime, suite, False)
    if drive:
        copies = [runtime.drive_copy(root / name, Path(drive) / name) for name in (*LEDGERS, "manifest.json")]
        for copy in copies:
            copy.result()
        runtime.drive_copy(root / "checkpoint.json", Path(drive) / "checkpoint.json").result()
    return {"accepted": state["accepted"], "rejects": state["rejects"], "blocked": state["blocked"],
            "sources": state["prefix"], "checkpoint_sha256": canonical_hash(state),
            "wall_s": time.monotonic() - started, "mirrored": bool(drive)}


def replay_corpus(root, sources, tokenizer, identity, *, limit=8192, holdout=None, suite=None):
    state, effects = on_replay_thread(_run, Path(root), list(sources), tokenizer, identity, limit, holdout,
                                      None, suite, True, timeout=None)
    check(state is not None and not any(effects.values()), "source_mismatch", "effects")
    return {"checkpoint_sha256": canonical_hash(state), "effects": effects, "replayed": state["prefix"]}
