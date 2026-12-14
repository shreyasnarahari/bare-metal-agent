import pytest

from telltale.metrics import METRICS, compare_ttft, llama_timings
from telltale.nvml import Sampler, sample
from telltale.prometheus import counter_segments, parse, prefix_ratio, quantile_bounds


def test_metrics_keep_their_scope():
    keys = ["vllm:inter_token_latency_seconds", "vllm:request_time_per_output_token_seconds"]
    rows = list(parse("\n".join(k + '_bucket{le="0.2",engine="0"} 7' for k in keys)))
    assert len(rows) == 2 and all(METRICS[k].unit == "seconds" for k in keys)
    assert llama_timings({"timings": {"cache_n": 5, "prompt_ms": 1, "text": "private"}}) == {
        "cache_n": 5,
        "prompt_ms": 1,
    }
    assert compare_ttft(80, None)["relative_error"] is None
    assert compare_ttft(110, 100)["relative_error"] == 0.1
    assert quantile_bounds({".1": 94, ".2": 97, "+Inf": 100}) == (0.1, 0.2)
    assert quantile_bounds({".1": 94, "+Inf": 100}) == (0.1, None)


@pytest.mark.parametrize(
    "line",
    [
        'vllm:num_requests_waiting{task_id="x"} 2',
        "vllm:num_requests_waiting NaN",
        "vllm:num_requests_waiting -2",
        "vllm:num_requests_running{a} 1",
    ],
)
def test_bad_samples(line):
    with pytest.raises(ValueError):
        list(parse(line))


def test_resets_and_gaps():
    assert counter_segments([10, 15, 1, 4]) == [[5], [3]]
    assert prefix_ratio([1, 1], [1, 1]) is None
    assert prefix_ratio([2, 3], [3, 5]) == 0.5
    assert prefix_ratio([2, 1], [3, 5]) is None
    assert sample(None, None)["power_mw"] is None
    with pytest.raises(ValueError):
        Sampler(None, None, hz=30)


def test_matrix_resolution_stays_inside_the_requested_window():
    import httpx

    from telltale.prometheus import query_range

    def respond(request):
        assert request.url.params["start"] == "10.001"
        assert request.url.params["end"] == "11.999"
        return httpx.Response(200, json={"status": "success", "data": {"resultType": "matrix", "result": []}})

    assert (
        query_range(
            "http://127.0.0.1:9090",
            "telltale_gpu_sm_percent",
            10.0008,
            11.9997,
            transport=httpx.MockTransport(respond),
        )
        == []
    )


# Part 5: Telltale columns beside Plumbline rows and the commit-time evidence hook.


def _control(tmp_path, **kwargs):
    import json

    from plumbline.eval.metrics import load_run
    from plumbline.suite import load_suite
    from telltale.eval.gate_runner import FIXTURES, control_run

    tasks = json.loads((FIXTURES / "hand.json").read_text(encoding="utf-8"))["tasks"][:2]
    walls = {(task, trial): 10.0 + i + trial for i, task in enumerate(tasks) for trial in range(2)}
    root = control_run(tmp_path / "run", load_suite(), run_id="metrics-control", task_ids=tasks, seeds=[7, 8],
                       walls=walls, **kwargs)
    return load_run(root), load_suite(), tasks


def test_telltale_rows_add_verified_columns_and_leave_plumbline_rows_unchanged(tmp_path):
    from plumbline.eval.metrics import episode_rows as plumbline_rows
    from telltale.eval.gate_runner import control_slo
    from telltale.eval.metrics import TELLTALE_COLUMNS, csv_row, episode_rows

    run, suite, tasks = _control(tmp_path)
    legacy = plumbline_rows(run, suite)
    assert not set(TELLTALE_COLUMNS) & set(legacy[0])
    rows = episode_rows(run, suite, slo=control_slo(), load="medium", warmup=1)
    by_wall = sorted(rows, key=lambda row: row["completion"])
    assert [row["timing_exclusion"] for row in by_wall] == ["warmup", None, None, None]
    first = next(row for row in rows if row["task_id"] == tasks[0] and row["trial"] == 1)
    assert first["task_wall_s"] == 11.0 and first["step_p95_s"] == 6.6 and first["client_ttft_s"] == 0.2
    assert first["request_tpot_s"] == 0.02 and first["server_ttft_s"] is None and first["itl_s"] is None
    assert first["samples"]["step_s"] == [4.4, 6.6] and first["prefill_s"] == 0.2
    assert first["goodput_eligible"] is True and first["goodput_passed"] is True and first["slo_id"] == "telltale_slo_v1"
    assert first["success"] is True and first["load"] == "medium"
    assert set(csv_row(first)) >= set(TELLTALE_COLUMNS) and "samples" not in csv_row(first)


def test_a_torn_or_missing_summary_is_timing_ineligible_but_never_changes_correctness(tmp_path):
    from telltale.eval.metrics import episode_rows

    torn_run, suite, _ = _control(tmp_path, torn=[("wp_disc_cancel_placed_01", 0)])
    rows = {(row["task_id"], row["trial"]): row for row in episode_rows(torn_run, suite)}
    torn = rows[("wp_disc_cancel_placed_01", 0)]
    assert torn["timing_exclusion"] == "insufficient_evidence" and torn["timing_reason"].startswith("torn:")
    assert torn["success"] is True and torn["exclusion"] is None and torn["task_wall_s"] is None
    assert all(row["timing_exclusion"] is None for key, row in rows.items() if key != ("wp_disc_cancel_placed_01", 0))


def test_the_evidence_hook_requires_and_reverifies_links_before_commit(tmp_path):
    import json
    from types import SimpleNamespace

    from plumbline.manifest import link_file
    from telltale.eval.metrics import EVIDENCE, TelltaleEvidenceHook
    from telltale.recording import RedactionError

    root = tmp_path / "root"
    directory = root / "episodes" / "pl_x" / "a01"
    directory.mkdir(parents=True)
    summary = directory / "telltale-summary.json"
    summary.write_text("{}")

    def inner(root_, spec, attempt, agent):
        return [link_file(root_, summary)]

    spec = SimpleNamespace(episode_id="pl_x")
    links = TelltaleEvidenceHook(inner, required=("telltale-summary.json", "telltale-spans.jsonl"))(root, spec, 1, None)
    checked = json.loads((directory / EVIDENCE).read_text())
    assert checked["status"] == "insufficient_evidence" and checked["problems"] == ["missing:telltale-spans.jsonl"]
    assert links[-1].path.endswith(EVIDENCE) and len(links) == 2

    def torn(root_, spec, attempt, agent):
        link = link_file(root_, summary)
        summary.write_text('{"changed": true}')
        return [link]

    TelltaleEvidenceHook(torn)(root, spec, 1, None)
    assert json.loads((directory / EVIDENCE).read_text())["problems"] == [
        "torn:episodes/pl_x/a01/telltale-summary.json"]
    summary.write_text("{}")
    ok = TelltaleEvidenceHook(inner)(root, spec, 1, None)
    assert json.loads((directory / EVIDENCE).read_text())["status"] == "ok" and len(ok) == 2
    with pytest.raises(RedactionError):
        TelltaleEvidenceHook(inner, secrets=("episodes",))(root, spec, 1, None)
