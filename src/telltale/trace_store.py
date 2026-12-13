"""One immutable SQLite snapshot per task. Replay opens the snapshot read-only."""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .critical_path import graph
from .parquet import HEADER, LIMIT, TABLES
from .processes import digest
from .recording import check_redaction, read_spans
from .types import canonical_json, chain_sha256


class TraceStore:
    def __init__(self, path):
        self.path = Path(path)

    def ingest(self, source, *, run_id, manifest_sha256, source_sha256, windows=(), join=None):
        if not re.fullmatch("[0-9a-f]{64}", manifest_sha256):
            raise ValueError("/manifest_sha256")
        if Path(source).stat().st_size > LIMIT or digest(source) != source_sha256:
            raise ValueError("/source_sha256")
        records = read_spans(source)
        if not records or digest(source) != source_sha256:
            raise ValueError("/spans")
        graph(records)
        roots = [r for r in records if r["parent_span_id"] is None]
        if len(roots) != 1:
            raise ValueError("/spans/root")
        root = roots[0]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for table in TABLES:
                db.execute(f"CREATE TABLE {table} ({HEADER}, PRIMARY KEY(trace_id,span_id,ordinal)) STRICT")
            db.execute("CREATE UNIQUE INDEX unique_span ON spans(trace_id,span_id)")

            def insert(table, r, i, payload):
                check_redaction(payload, ())
                db.execute(
                    f"INSERT INTO {table} VALUES(?,?,?,?,?,?,?,?)",
                    (
                        1,
                        run_id,
                        manifest_sha256,
                        source_sha256,
                        r["trace_id"],
                        r["span_id"],
                        i,
                        canonical_json(payload),
                    ),
                )

            for i, r in enumerate(records):
                if r["source"]["run_id"] != run_id:
                    raise ValueError(f"/spans/{i}/source/run_id")
                insert("spans", r, i, {k: v for k, v in r.items() if k not in ("links", "events", "resource")})
                insert("resources", r, 0, r["resource"])
                for table in ("links", "events"):
                    for j, item in enumerate(r[table]):
                        insert(table, r, j, item)
            windows = list(windows)
            for i, w in enumerate(windows):
                if not root["start_wall_ns"] <= w["start_ns"] <= w["end_ns"] <= root["end_wall_ns"]:
                    raise ValueError(f"/metric_windows/{i}/interval")
                insert("metric_windows", root, i, w)
            evidence = join or {}
            checksum = hashlib.sha256(canonical_json([source_sha256, windows, evidence]).encode()).hexdigest()
            insert("run_joins", root, 0, dict(evidence=evidence, checksum=checksum))

    def read(self, manifest_sha256):
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            data = {}
            identity = None
            for table in TABLES:
                data[table] = []
                for version, run, manifest, source, trace, span, i, payload in db.execute(
                    f"SELECT * FROM {table} ORDER BY ordinal"
                ):
                    identity = identity or (run, source)
                    if version != 1 or manifest != manifest_sha256 or identity != (run, source):
                        raise ValueError(f"/{table}/{i}/identity")
                    data[table].append(((trace, span), json.loads(payload)))
        records = dict(data["spans"])
        for r in records.values():
            r.update(events=[], links=[])
        if not records or len(data["run_joins"]) != 1 or len(data["resources"]) != len(records):
            raise ValueError("/spans/count")
        for key, value in data["resources"]:
            if key not in records:
                raise ValueError("/resources/span_id")
            records[key]["resource"] = value
        for table in ("events", "links"):
            for key, value in data[table]:
                if key not in records:
                    raise ValueError(f"/{table}/span_id")
                records[key][table].append(value)
        previous = "0" * 64
        for key, r in records.items():
            if key != (r["trace_id"], r["span_id"]) or chain_sha256(previous, r) != r["recording_sha256"]:
                raise ValueError(f"/spans/{key[1]}/recording_sha256")
            previous = r["recording_sha256"]
        graph(list(records.values()))
        raw = "".join(canonical_json(r) + "\n" for r in records.values())
        if hashlib.sha256(raw.encode()).hexdigest() != identity[1]:
            raise ValueError("/source_sha256")
        root, entry = data["run_joins"][0]
        windows = [w for _, w in data["metric_windows"]]
        if (
            root not in records
            or records[root]["parent_span_id"]
            or any(k != root for k, _ in data["metric_windows"])
        ):
            raise ValueError("/run_joins/span_id")
        evidence = entry["evidence"]
        if (
            hashlib.sha256(canonical_json([identity[1], windows, evidence]).encode()).hexdigest()
            != entry["checksum"]
        ):
            raise ValueError("/run_joins/checksum")
        return list(records.values()), windows, evidence

    def export(self, destination, limit=LIMIT, python=None):
        from . import parquet

        if python is None:
            return parquet.export(self.path, destination, limit)
        import subprocess

        return json.loads(
            subprocess.check_output(
                [str(python), "-I", parquet.__file__, str(self.path), str(destination), str(limit)],
                timeout=180,
                env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        )
