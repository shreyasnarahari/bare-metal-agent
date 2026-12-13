"""Isolated PyArrow worker. Only the standard library and locked Arrow environment are needed."""

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

TABLES = ("spans", "links", "events", "resources", "metric_windows", "run_joins")
HEADER = "schema_version INTEGER,run_id TEXT,manifest_sha256 TEXT,source_sha256 TEXT,trace_id TEXT,span_id TEXT,ordinal INTEGER,payload TEXT"
LIMIT = 64 * 1024**2


def canonical_json(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(path):
    with path.open("rb") as src:
        sha = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024**2), b""):
            sha.update(chunk)
        return sha.hexdigest()


def export(path, destination, limit=LIMIT):
    """A single long-form Parquet file with table name and normalized join columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    destination = Path(destination)
    temp = destination.with_suffix(".partial")
    schema = pa.schema(
        [("relation", pa.string())]
        + [(part.split()[0], pa.int64() if "INTEGER" in part else pa.string()) for part in HEADER.split(",")]
    )
    expected = hashlib.sha256()
    count = 0
    with (
        closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db,
        pq.ParquetWriter(temp, schema) as out,
    ):
        for table in TABLES:
            cursor = db.execute(f"SELECT * FROM {table} ORDER BY ordinal")
            while rows := cursor.fetchmany(256):
                batch = [dict(zip(schema.names, (table, *row))) for row in rows]
                for row in batch:
                    expected.update(canonical_json(row).encode())
                out.write_table(pa.Table.from_pylist(batch, schema=schema))
                count += len(batch)
                if temp.stat().st_size > limit:
                    raise ValueError("/parquet/bytes")
    actual = hashlib.sha256()
    file = pq.ParquetFile(temp)
    for batch in file.iter_batches(batch_size=256):
        for row in batch.to_pylist():
            actual.update(canonical_json(row).encode())
    if file.metadata.num_rows != count or expected.digest() != actual.digest() or temp.stat().st_size > limit:
        raise ValueError("/parquet/readback")
    temp.replace(destination)
    return dict(
        rows=count, sha256=digest(destination), content_sha256=actual.hexdigest(), bytes=destination.stat().st_size
    )


if __name__ == "__main__":
    print(json.dumps(export(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
