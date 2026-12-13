import os
import sqlite3

import pytest

from telltale.eval.trace_gate import network_refused, run_five_step
from telltale.processes import digest
from telltale.recording import read_spans
from telltale.trace_store import TraceStore


@pytest.fixture
def stored(tmp_path):
    source = run_five_step(tmp_path)["spans_path"]
    store = TraceStore(tmp_path / "db")
    args = dict(run_id="tt1-trace-gate", manifest_sha256="1" * 64)
    with pytest.raises(ValueError, match="source_sha256"):
        store.ingest(source, source_sha256="0" * 64, **args)
    store.ingest(source, source_sha256=digest(source), **args)
    return store, source


def test_readonly_normalization(stored):
    store, source = stored
    before = digest(store.path)
    with network_refused() as attempts:
        assert store.read("1" * 64)[0] == read_spans(source)
    assert not attempts and before == digest(store.path)
    with sqlite3.connect(store.path) as db:
        db.execute("DELETE FROM spans WHERE ordinal=0")
    with pytest.raises((ValueError, KeyError)):
        store.read("1" * 64)


def test_parquet(stored, tmp_path):
    python = os.getenv("TELLTALE_OBSERVABILITY_PYTHON")
    if not python:
        pytest.skip("TELLTALE_OBSERVABILITY_PYTHON unset")
    store, source = stored
    out = tmp_path / "trace.parquet"
    result = store.export(out, python=python)
    assert result["rows"] > len(read_spans(source)) * 2 and digest(out) == result["sha256"]
