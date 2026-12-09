from switchboard.eval.metrics import amplification, costs, redundancy
from switchboard.eval.grid import PAIR_FIELDS
from switchboard.eval.plumbline import paired, power_plan
from plumbline.stats import pass_k_curve, task_counts


def row(id, tokens, success, *, trial=0, wrong=False, compatibility=None):
    key = dict(zip(PAIR_FIELDS, ("suite", "test", "clean", "hash", trial, trial)))
    return {**key, "key": key, "episode_id": id, "tokens_total": tokens, "calls_total": 1, "wall_s": 1,
            "success": success, "exclusion": None, "substep_wrong": wrong, "family": "parallel", "cluster": "one",
            "compatibility": compatibility or {"cap": 4000}}


def test_costs_and_pair_checks_use_raw_record_values():
    a = row("a", 1000, True)
    b = row("b", 1500, False, wrong=True)
    unmatched = row("c", 500, True, trial=1)
    found = paired([a], [b, unmatched])
    measure = costs([b, unmatched], found["pairs"])
    assert measure["overhead_pct"] == 50 and measure["efficiency"] == .5
    assert found["unpaired_b"] == ["c"]
    assert amplification([b, unmatched])["rate"] == 1
    assert amplification([a])["rate"] is None
    drift = paired([a], [row("d", 1000, True, compatibility={"cap": 8000})])
    assert not drift["pairs"] and drift["incompatible"][0]["b"] == "d"
    assert pass_k_curve(task_counts([b, unmatched]), (1, 2))
    assert power_plan(tasks=[10], trials=[1], drop=.1, discordance=.2)


def test_redundancy_counts_cross_worker_successful_identical_reads_and_preserves_writes():
    read = {"agent": "a", "tool": "get_order", "effect": "read", "arguments_sha256": "args",
            "result_sha256": "result", "purpose": "worker", "ok": True}
    report = redundancy([{"episode_id": "one", "worker_actions": [
        read, read, {**read, "agent": "b"}, {**read, "agent": "b", "purpose": "verify"},
        {**read, "agent": "b", "effect": "write"}]}])
    assert report["duplicates"] == 1 and report["reads"] == 3 and len(report["effects"]) == 1
