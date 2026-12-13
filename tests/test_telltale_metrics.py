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
