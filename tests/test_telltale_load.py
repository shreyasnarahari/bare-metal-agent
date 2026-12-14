import hashlib
import json
import time

import httpx
import pytest

from steadyhand.journal import manifest_path_for, read_journal
from telltale.eval.trace_gate import run_five_step
from telltale.load import ArrivalSpec, OpenLoopScheduler, TranscriptTrafficDriver
from telltale.load.arrivals import levels, schedule
from telltale.load.journals import JournalWorkload, WorkloadEligibility
from telltale.load.spec import local
from telltale.processes import digest


@pytest.mark.parametrize(
    "url", ["https://example.com", "http://localhost:1", "http://127.0.0.1:1@other", "http://127.0.0.1:65536"]
)
def test_no_external(url):
    with pytest.raises(ValueError):
        local(url)


def test_schedules_and_late_backpressure():
    assert schedule(ArrivalSpec(2, 4, 2, "constant")) == (0, 0.5, 1, 1.5)
    for process in ("gamma", "poisson"):
        spec = ArrivalSpec(10, 3, 2, process, seed=7)
        assert schedule(spec) == schedule(spec)
    report = OpenLoopScheduler(ArrivalSpec(1000, 3, 1, "constant")).run(lambda i, first: time.sleep(0.01))
    assert report["load_not_reached"] and len(report["rows"]) == 3
    assert report["rows"][-1]["client_queue"] >= 0.01
    assert report["rows"][-1]["e2el_including_client_queue"] > report["rows"][-1]["e2el"]


def test_measured_saturation():
    sweep = [dict(rate=i, over_saturation=i == 5, errors=0) for i in range(1, 6)]
    assert levels(sweep, requests_per_task=2) == dict(low=0.5, medium=1.4, high=1.9)
    with pytest.raises(ValueError):
        levels(sweep[:-1], requests_per_task=1)


def test_journal_transcript_privacy(tmp_path):
    path = run_five_step(tmp_path, traced=False)["journal_path"]
    rendered = []
    for row in read_journal(path):
        if row["event"] == "model_turn":
            text = "private synthetic " + str(row["step"])
            rendered.append(
                dict(
                    messages_sha256=row["messages_sha256"],
                    prompt=text,
                    prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
            )
    source = dict(
        path=path,
        approved_root=tmp_path,
        journal_sha256=digest(path),
        manifest_sha256=digest(manifest_path_for(path)),
        rendered=rendered,
    )
    work = JournalWorkload.read(**source)
    evidence = WorkloadEligibility.extract(
        {"valid": source, "bad": dict(source, rendered=[])}, expected=["valid", "bad", "missing"]
    )
    assert (
        evidence.workloads == (work,) and evidence.scope == "declared_subset" and len(evidence.omitted) == 2
    )
    assert evidence.profiles()[0].delay(10) >= 0
    sent = []

    def serve(request):
        sent.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, text='data: {"choices":[{"text":"private output"}]}\n\ndata: [DONE]\n')

    driver = TranscriptTrafficDriver(
        "http://127.0.0.1:1",
        phase="transcript",
        model="local",
        key="key",
        transport=httpx.MockTransport(serve),
    )
    report = driver.run([work], ArrivalSpec(1, 1, 1), limits_ms={"ttft": 1000, "e2el": 2000})
    assert sent == list(work.prompts) and "private" not in json.dumps(report) and "private" not in repr(work)
    assert report["server_goodput"] > 0 and "goodput" not in report
    with pytest.raises(ValueError, match="source_sha256"):
        JournalWorkload.read(**dict(source, journal_sha256="f" * 64))
