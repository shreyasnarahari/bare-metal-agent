"""Rank complete, identical work by pooled counts and elapsed time."""

import itertools

from ..load.spec import number
from ..slo import TaskObservation, meets_slo
from ..tuning import GRID, factorial, one_factor

FAILURES = frozenset(
    """invalid_workload ineligible unsupported did_not_fit slo_not_approved load_not_reached
over_saturation coordinated_omission upstream_output_invalid infrastructure infrastructure_retries_exhausted
unknown_effects telemetry_incomplete guard_invalid replay_mismatch insufficient_evidence configuration_changed
untuned failed_start""".split()
)
UNITS = tuple(itertools.product(GRID["loads"], GRID["seeds"]))


def observation(row):
    summary = row["summary"]
    arrival = summary["arrival"]
    steps = summary["steps"]
    return TaskObservation(
        row["task"],
        row["status"],
        row["correct"],
        tuple(s["ttft_ms"] for s in steps),
        tuple(s["tpot_ms"] for s in steps),
        arrival["e2el_including_client_queue"],
        tuple(summary.get("guard_added_ms", ())),
        summary.get("guards_enabled", False),
        arrival["warmup"],
    )


def score(candidate, units, slo, expected):
    counts = clean = 0
    resources = None
    wall = 0.0

    def failure(reason):
        return dict(config_sha256=candidate.sha256, status=reason, eligible=False)

    if len(units) != len(UNITS) or {(u["load"], u["seed"]) for u in units} != set(UNITS):
        return failure("insufficient_evidence")
    for unit in units:
        if unit["config_sha256"] != candidate.sha256:
            return failure("configuration_changed")
        if unit["status"] != "ok":
            return failure(unit["status"] if unit["status"] in FAILURES else "infrastructure")
        if unit["evidence_class"] != "live" or not unit["complete"] or unit.get("resumed"):
            return failure("insufficient_evidence")
        if resources is None:
            resources = unit.get("resources")
        if resources != unit.get("resources"):
            return failure("configuration_changed")
        if unit.get("load_not_reached"):
            return failure("load_not_reached")
        if sorted((r["task"], r["mode"], r["trial"], r["seed"]) for r in unit["rows"]) != sorted(
            expected[unit["seed"]]
        ):
            return failure("invalid_workload")
        wall += number(unit["wall_s"], positive=True)
        for row in unit["rows"]:
            if row["status"] in FAILURES:
                return failure(row["status"])
            if not row["replay_clean"]:
                return failure("replay_mismatch")
            if row["status"] != "passed" or row["correct"] is not True:
                return failure("ineligible")
            if row["summary"].get("guard_valid") is False:
                return failure("guard_invalid")
            if row["summary"].get("status") != "ok":
                return failure("telemetry_incomplete")
            obs = observation(row)
            if obs.warmup:
                continue
            if slo.approved and (
                not obs.ttft_ms
                or None in obs.ttft_ms + obs.tpot_ms
                or obs.guards_enabled
                and not obs.guard_added_ms
            ):
                return failure("telemetry_incomplete")
            for n in (*obs.ttft_ms, *obs.tpot_ms, *obs.guard_added_ms, obs.wall_s):
                if n is not None:
                    number(n)
            clean += 1
            if slo.approved:
                counts += int(meets_slo(obs, slo)[0])
    if not clean:
        return failure("insufficient_evidence")
    return dict(
        config_sha256=candidate.sha256,
        status="eligible",
        eligible=True,
        wall_s=wall,
        correct=clean,
        numerator=counts if slo.approved else None,
        rate=60 * (counts if slo.approved else clean) / wall,
    )


def rank(rows):
    return sorted(
        (r for r in rows if r["eligible"]), key=lambda r: (-r["rate"], r["wall_s"], r["config_sha256"])
    )


def campaign(default, measure, slo, expected):
    candidates = one_factor(default)
    results = {}

    def evaluate(c):
        units = []
        for load, seed in UNITS:
            try:
                record = measure(c, load, seed)
            except (TimeoutError, ConnectionError, MemoryError) as exc:
                record = dict(status="did_not_fit" if isinstance(exc, MemoryError) else "infrastructure")
            units.append(
                dict(record, load=load, seed=seed, config_sha256=record.get("config_sha256", c.sha256))
            )
        results[c.sha256] = dict(
            stage=c.stage,
            settings=dict(c.settings),
            units=units,
            score=score(c, units, slo, expected(c) if callable(expected) else expected),
        )

    for c in candidates:
        evaluate(c)

    def ranked():
        return rank(r["score"] for r in results.values())

    top = {}
    for row in ranked():
        for key, value in results[row["config_sha256"]]["settings"].items():
            if default[key] != value:
                top.setdefault(key, value)
        if len(top) == GRID["factorial_axes"]:
            break
    if len(top) >= 2:
        for c in factorial(default, top):
            evaluate(c)
    winner = ranked()[0]["config_sha256"] if ranked() else None
    return dict(
        version=1,
        stage="unscored",
        candidates=results,
        factorial=top,
        selected=winner,
        goodput_winner=winner if slo.approved else "not_run:slo_not_approved",
        metric="slo_tasks_per_minute" if slo.approved else "correct_replay_clean_per_minute",
    )
