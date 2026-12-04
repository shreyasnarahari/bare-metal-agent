"""Runtime: detected fake T4/L4/other envelopes, model-derived KV arithmetic, total context, constant-context slot shrink,
did_not_fit, one admission path capping every purpose, leased user-simulator calls, bounded prefetch, no nested pools,
required-before-prefetch, and starvation (overtake/aging) counters."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from plumbline.eval.runner import runner_fixture
from plumbline.runtime import (
    USER_SIMULATOR,
    LeaseOrderError,
    PlumblineRuntime,
    Prefetcher,
    lease_purpose,
    purpose_name,
)
from tidemark.eval.serving import KV_ELEMENT_BYTES, QWEN3_8B, plan_capacity
from tidemark.runtime import HardwareEnvelope, LlamaCapabilities, ResourceBudget
from tidemark.scheduler import PREFETCH, REQUIRED, SchedulerPlan
from toolsmith.hardware import Hardware
from waypoint.runtime import (
    NestedPoolError,
    capacity_decisions,
    capacity_gate,
    fit_waypoint_server,
    model_spec_for,
    serving_record,
)
from waypoint.types import Purpose

from plumbline_support import ROOT

FAKES = runner_fixture(ROOT, "fake_servers.json")
HELP = FAKES["server"]["help"]


def envelope(name):
    item = FAKES["envelopes"][name]
    hardware = Hardware(item["gpu"], item["compute_cap"], item["vram_mib"], item["cpus"], item["ram_mib"], item["disk_mib"])
    return HardwareEnvelope.from_hardware(hardware, vram_free=item["vram_free_mib"], ram_free=item["ram_free_mib"],
                                          llama=LlamaCapabilities.from_help(HELP, build="b5401"))


def runtime(slots=2, workers=3, **options):
    plan = SchedulerPlan(agent_slots=slots, cpu_workers=1, io_threads=2, episode_workers=workers, prefetch_depth=2)
    return PlumblineRuntime(plan, cpu_executor=lambda: ThreadPoolExecutor(2), **options)


@pytest.mark.parametrize("name, slots", [("t4", 2), ("l4", 4), ("other_24g", 4)])
def test_detected_envelopes_give_model_derived_capacity_with_total_context(name, slots):
    env = envelope(name)
    spec = model_spec_for("qwen3", gguf_size=5027783488)
    assert spec.kv_bytes_per_token("q8_0") == int(2 * QWEN3_8B.n_layer * QWEN3_8B.n_kv_head * QWEN3_8B.head_dim
                                                  * KV_ELEMENT_BYTES["q8_0"])
    decisions = capacity_decisions(env, spec, shape="wide", help_text=HELP, budget=ResourceBudget.from_envelope(env))
    gate, plan = capacity_gate(decisions, shape="wide", envelope=env)
    assert gate.fits and plan.per_slot_context == 16384 and plan.agent_slots == slots
    assert plan.total_context == plan.per_slot_context * plan.total_slots
    record = serving_record(plan)
    assert record["total_context"] == record["per_slot_context"] * record["total_slots"]
    assert plan.kv_mib == -(-plan.kv_bytes_per_token * plan.total_context // (1024 * 1024))
    tall = capacity_gate(capacity_decisions(env, spec, shape="tall", help_text=HELP), shape="tall", envelope=env)[1]
    assert tall.per_slot_context == 32768 and tall.total_slots <= plan.total_slots


def test_slots_shrink_at_constant_context_and_an_impossible_envelope_is_did_not_fit():
    env = envelope("l4")
    plan = plan_capacity(env, QWEN3_8B, shape="wide").plan
    smaller = plan.shrink()
    assert smaller.per_slot_context == plan.per_slot_context and smaller.agent_slots == plan.agent_slots - 1
    starts = []

    class Server:
        def __init__(self, preset):
            self.preset = preset

        def stop(self, timeout=30):
            return None

    def start(preset, extra_args):
        starts.append((preset.parallel, preset.context_size))
        if preset.parallel > FAKES["server"]["max_parallel_before_oom"]:
            raise RuntimeError("CUDA error: out of memory")
        return Server(preset)

    fitted, fitted_plan, gate = fit_waypoint_server(
        plan, help_text=HELP, start=start, query_gpu=lambda: {"memory_total_mib": 23034, "memory_used_mib": 9000},
        probe=lambda server: 40.0, log=lambda message: None)
    assert gate.fits and fitted_plan.per_slot_context == 16384 and fitted_plan.agent_slots == 1
    assert all(context // parallel == 16384 for parallel, context in starts)  # slots are shed, context never is
    impossible = envelope("no_vram")
    decisions = capacity_decisions(impossible, QWEN3_8B, shape="wide", help_text=HELP)
    gate, plan = capacity_gate(decisions, shape="wide", envelope=impossible)
    assert gate.fits is False and gate.reason == "did_not_fit" and plan is None
    assert gate.evidence["required_per_slot_context"] == 16384 and gate.evidence["decisions"]


def test_purpose_names_map_user_simulator_onto_agent_leases():
    assert purpose_name(USER_SIMULATOR) == USER_SIMULATOR and lease_purpose(USER_SIMULATOR) is Purpose.AGENT
    assert purpose_name(Purpose.PLANNER) == "planner" and lease_purpose("judge") is Purpose.JUDGE
    with pytest.raises(ValueError):
        purpose_name("weather")
    assert "user_simulator" not in {purpose.value for purpose in Purpose}  # no legacy enum value is added


class Recorder:
    """A fake model whose calls overlap for a moment, recording peak concurrency and the slot ids passed."""

    def __init__(self, delay=0.02):
        self.delay = delay
        self.active = 0
        self.peak = 0
        self.slots = []
        self.lock = threading.Lock()

    def settings(self):
        return {}

    def complete(self, messages, tools, **options):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.slots.append(options.get("id_slot"))
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return {"content": "ok"}


def test_every_purpose_goes_through_one_capped_admission_path():
    model = Recorder()
    purposes = ["agent", "planner", "solver", "node_agent", "monitor", "judge", USER_SIMULATOR]
    with runtime(slots=2) as phase:
        def call(index):
            purpose = purposes[index % len(purposes)]
            client = phase.client(model, f"owner-{index}", purpose=purpose)
            client.complete([{"role": "user", "content": "x"}], [])
            phase.scheduler.slots.end_owner(f"owner-{index}")

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(call, range(28)))
        stats = phase.stats()
    assert model.peak <= 2 and all(slot in (0, 1) for slot in model.slots)  # never more than the usable slots
    assert sum(stats["admission"]["calls_by_purpose"].values()) == 28 == stats["slots"]["leases"]
    assert stats["admission"]["calls_by_purpose"][USER_SIMULATOR] == 4
    assert stats["slots"]["kind_leases"]["agent"] == 24 and stats["slots"]["kind_leases"]["judge"] == 4


def test_user_simulator_calls_happen_after_the_agent_lease_ends():
    model = Recorder(delay=0.0)
    with runtime(slots=2) as phase:
        with phase.leased("episode-1", Purpose.AGENT):
            with pytest.raises(LeaseOrderError, match="holding a generation lease"):
                phase.client(model, "episode-1", purpose=USER_SIMULATOR).complete([], [])
            phase.client(model, "episode-2", purpose=USER_SIMULATOR).complete([], [])  # another episode may ask
        phase.client(model, "episode-1", purpose=USER_SIMULATOR).complete([], [])
        assert phase.stats()["admission"]["calls_by_purpose"][USER_SIMULATOR] == 2


def test_purpose_limits_are_bounded_by_usable_slots_and_enforced():
    with pytest.raises(ValueError, match="usable slots"):
        runtime(slots=2, purpose_limits={USER_SIMULATOR: 3})
    with pytest.raises(ValueError):
        runtime(slots=2, purpose_limits={"weather": 1})
    model = Recorder(delay=0.03)
    with runtime(slots=3, workers=6, purpose_limits={USER_SIMULATOR: 1, "planner": 2}) as phase:
        def call(index):
            phase.client(model, f"episode-{index}", purpose=USER_SIMULATOR).complete([], [])
            phase.scheduler.slots.end_owner(f"episode-{index}")  # the episode ends (as the runner does)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(call, range(4)))
        assert model.peak == 1 and phase.record()["purpose_limits"] == {"planner": 2, USER_SIMULATOR: 1}
        assert phase.waypoint.purpose_limits == {"planner": 2}


def test_model_call_caps_cover_every_purpose():
    with runtime(slots=1) as phase:
        model = Recorder(delay=0.0)
        client = phase.client(model, "capped", purpose="planner", cap=1)
        client.complete([], [])
        turn = client.complete([], [])
        assert getattr(turn, "error_code", None) == "model_call_cap"


def test_overtakes_and_aging_are_counted_in_arrival_order():
    with runtime(slots=1, aging_s=0.01) as phase:
        with phase.leased("pinned-owner"):
            pass  # pinned affinity: the slot stays pinned to this owner between its calls
        granted = threading.Event()

        def other():
            with phase.leased("waiting-owner"):
                granted.set()

        thread = threading.Thread(target=other)
        thread.start()
        time.sleep(0.05)
        with phase.leased("pinned-owner"):  # the pinned owner overtakes the earlier waiter
            pass
        assert not granted.is_set()
        phase.scheduler.slots.end_owner("pinned-owner")
        thread.join(timeout=5)
        stats = phase.stats()["admission"]
    assert granted.is_set() and stats["overtakes"] == 1 and stats["aged_calls"] >= 1
    assert stats["wait_max_s"]["agent"] >= 0.05 and stats["max_waiting"] >= 1


def test_prefetch_is_bounded_by_depth_and_bytes_and_never_blocks_a_ready_worker():
    priorities = []
    pending = []

    def submit(fn, priority=REQUIRED):
        priorities.append(priority)
        pending.append(fn)

    prefetch = Prefetcher(submit, depth=2, bytes_limit=100)
    assert prefetch.offer("a", lambda: b"x" * 60, len) and prefetch.offer("b", lambda: b"y" * 60, len)
    assert not prefetch.offer("c", lambda: b"z", len)  # depth reached
    assert priorities == [PREFETCH, PREFETCH]  # look-ahead never competes as required work
    assert prefetch.take("a") is None  # not prepared yet: the worker prepares inline instead of waiting
    pending.pop(0)()  # "a" finishes after the worker moved on: discarded, never held
    pending.pop(0)()
    assert prefetch.take("b") == b"y" * 60 and prefetch.bytes == 0
    assert prefetch.offer("big", lambda: b"q" * 500, len)
    pending.pop(0)()
    assert prefetch.take("big") is None  # oversized: never held, runs alone inline
    assert prefetch.offer("c", lambda: b"c" * 80, len) and prefetch.offer("d", lambda: b"d" * 80, len)
    pending.pop(0)()
    pending.pop(0)()
    assert prefetch.bytes <= 100  # the second would exceed the byte ceiling and is dropped
    stats = prefetch.stats()
    assert stats["oversized"] == 1 and stats["dropped"] >= 2 and stats["peak_bytes"] <= 100 and stats["hits"] == 1


def test_no_nested_or_per_episode_pools():
    with runtime() as phase:
        inner = phase.submit_cpu(lambda: phase.submit_cpu(sum, [1, 2]))
        with pytest.raises(NestedPoolError):
            inner.result()

        def build():
            return PlumblineRuntime(SchedulerPlan(agent_slots=1))

        with pytest.raises(NestedPoolError):
            phase.submit_cpu(build).result()


def test_from_capacity_derives_the_prepared_byte_ceiling_and_records_the_runtime():
    plan = plan_capacity(envelope("t4"), QWEN3_8B, shape="wide").plan
    phase = PlumblineRuntime.from_capacity(plan, cpu_executor=lambda: ThreadPoolExecutor(1))
    try:
        record = phase.record(plan)
        assert record["prepared_bytes_limit"] == min(256 * 1024 * 1024, max(16 * 1024 * 1024, plan.ram_ceiling_mib
                                                                              * 1024 * 1024 // 8))
        assert record["usable_slots"] == plan.total_slots and record["episode_workers"] == plan.episode_workers
        assert record["embedding"] is None and record["user_simulator"].startswith("agent_slot_lease")
        assert record["scheduler_sha256"] == plan.scheduler_plan().sha256()
        assert phase.usable_slots == plan.total_slots
    finally:
        phase.close()
