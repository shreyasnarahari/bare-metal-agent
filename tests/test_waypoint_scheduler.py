"""The ready-set GraphScheduler: dependencies, overlap, locks, tool limits, aging, deadlines, pools, critical path."""

import threading
import time

import pytest

from waypoint.planir import Plan
from waypoint.scheduler import (
    EXCLUSIVE,
    SHARED,
    GraphScheduler,
    InstanceOutcome,
    LockRequest,
    NodePool,
    NodeState,
    Prepared,
    ResourceTable,
    SchedulerConfig,
    ToolLimits,
    WorkItem,
    combine,
    critical_path,
    static_critical_path,
)

from waypoint_support import run_mode, run_records


def node(node_id, deps=(), effect="read", tool="get_order", resource=None, many=False):
    args = [{"name": "order_id", "literal_json": '"ord_1"', "ref": None}]
    if many:
        args = [{"name": "order_id", "literal_json": None, "ref": {"node": deps[0], "pointer": "/x", "many": True}}]
    return {"id": node_id, "goal": f"goal {node_id}", "kind": "tool", "tool": tool, "args": args, "deps": list(deps),
            "effect": effect, "resource": resource, "checks": [], "outputs": [], "post": None, "alternatives": []}


def plan(*nodes):
    return Plan.from_dict({"plan_version": 1, "goal": "g", "nodes": list(nodes),
                           "budget": {"max_llm_calls": 4, "max_tool_calls": 64, "max_wall_s": 60, "max_replans": 0}})


class FakeExecutor:
    """Records starts, finishes, and concurrency; each node's behavior comes from ``spec``."""

    def __init__(self, graph, spec=None, *, delay=0.02):
        self.plan = graph
        self.spec = spec or {}
        self.delay = delay
        self.lock = threading.Lock()
        self.events = []
        self.running = set()
        self.max_running = 0
        self.max_by_resource = {}
        self.active_resources = {}
        self.ended = {}

    def _lock(self, node_id):
        node = next(n for n in self.plan.nodes if n.id == node_id)
        if node.effect == "read":
            return LockRequest(SHARED, (), node.tool)
        return LockRequest(EXCLUSIVE, (node.resource,), node.tool)

    def prepare(self, node_id, statuses):
        behavior = self.spec.get(node_id, {})
        if "terminal" in behavior:
            return Prepared(terminal=behavior["terminal"], reason=behavior.get("reason"))
        count = behavior.get("instances", 1)
        return Prepared(items=[WorkItem(node_id, node_id if count == 1 else f"{node_id}.{i}", None if count == 1 else i, 0,
                                        behavior.get("lock", self._lock(node_id))) for i in range(count)])

    def ready(self, node_id, ready_seq, prepared):
        self.events.append(("ready", node_id, ready_seq))

    def started(self, item, statuses):
        with self.lock:
            self.events.append(("start", item.instance_id, dict(statuses)))

    def lock_event(self, event, item, resource, mode):
        self.events.append((event, item.instance_id, resource, mode))

    def run(self, item):
        with self.lock:
            self.running.add(item.instance_id)
            self.max_running = max(self.max_running, len(self.running))
            for resource, mode in item.lock.entries():
                held = self.active_resources.setdefault((resource, mode), set())
                held.add(item.instance_id)
                self.max_by_resource[(resource, mode)] = max(self.max_by_resource.get((resource, mode), 0), len(held))
        time.sleep(self.spec.get(item.node_id, {}).get("delay", self.delay))
        with self.lock:
            self.running.discard(item.instance_id)
            for resource, mode in item.lock.entries():
                self.active_resources[(resource, mode)].discard(item.instance_id)
            self.events.append(("finish", item.instance_id))
        state = self.spec.get(item.node_id, {}).get("state", NodeState.DONE)
        if self.spec.get(item.node_id, {}).get("raise"):
            raise RuntimeError("boom")
        return InstanceOutcome(item.instance_id, state, None if state is NodeState.DONE else "bad")

    def finish(self, node_id, outcomes, prepared):
        state = combine([o.state for o in outcomes])
        self.ended[node_id] = (state, len(outcomes))
        return state

    def end(self, node_id, state, reason, prepared):
        self.ended[node_id] = (state, reason)

    def order(self, kind):
        return [event[1] for event in self.events if event[0] == kind]


def schedule(graph, executor, *, workers=8, **options):
    pool = NodePool(workers)
    try:
        return GraphScheduler(graph, executor, pool=pool, **options).run()
    finally:
        pool.close()


def test_dependencies_never_start_early_and_independent_reads_overlap():
    graph = plan(node("a"), node("b"), node("c"), node("d", deps=("a", "b", "c")))
    executor = FakeExecutor(graph, {"a": {"delay": 0.1}, "b": {"delay": 0.1}, "c": {"delay": 0.1}})
    report = schedule(graph, executor)
    assert report.states == {name: NodeState.DONE for name in "abcd"}
    assert executor.max_running == 3 and report.max_running == 3
    events = [event[:2] for event in executor.events if event[0] in ("start", "finish")]
    assert events.index(("start", "d")) > max(events.index(("finish", name)) for name in "abc")
    start_d = next(event for event in executor.events if event[:2] == ("start", "d"))
    assert all(start_d[2][name] is NodeState.DONE for name in "abc")


def test_writers_never_share_a_resource_and_hold_the_environment_exclusively():
    graph = plan(node("r1"), node("w1", effect="write", tool="add_order_note", resource="order:ord_1"),
                 node("w2", effect="write", tool="add_order_note", resource="order:ord_1"),
                 node("w3", effect="write", tool="set_ticket_status", resource="ticket:t"), node("r2"))
    executor = FakeExecutor(graph, delay=0.03)
    schedule(graph, executor)
    assert executor.max_by_resource.get(("order:ord_1", EXCLUSIVE)) == 1
    assert executor.max_by_resource.get(("environment", EXCLUSIVE)) == 1
    # a writer never runs alongside anything: its environment lock is exclusive
    for event in executor.events:
        if event[0] == "start" and event[1].startswith("w"):
            assert sum(1 for state in event[2].values() if state is NodeState.RUNNING) == 1


def test_max_parallel_one_is_strictly_sequential_in_fifo_order():
    graph = plan(node("a"), node("b"), node("c"), node("d", deps=("a",)))
    executor = FakeExecutor(graph)
    report = schedule(graph, executor, config=SchedulerConfig(max_parallel=1))
    assert executor.max_running == 1 and report.dispatch_order == ["a", "b", "c", "d"]


def test_per_tool_concurrency_and_rate_ceilings_apply_to_reads_too():
    graph = plan(*[node(f"n{i}", tool="run_python" if i < 3 else "get_order") for i in range(5)])
    executor = FakeExecutor(graph, delay=0.05)
    limits = ToolLimits({"run_python": (1, None)})
    schedule(graph, executor, limits=limits)
    starts = executor.order("start")
    finishes = executor.order("finish")
    python = [name for name in starts if name in ("n0", "n1", "n2")]
    for first, second in zip(python, python[1:]):
        assert finishes.index(first) < starts.index(second) or executor.events.index(("finish", first)) < [
            i for i, event in enumerate(executor.events) if event[:2] == ("start", second)][0]
    clock = [0.0]
    rated = ToolLimits({"get_order": (None, 2.0)}, clock=lambda: clock[0])
    assert rated.try_acquire("get_order") == 0.0 and rated.try_acquire("get_order") == pytest.approx(0.5)
    clock[0] = 0.6
    assert rated.try_acquire("get_order") == 0.0


def test_a_failed_node_skips_its_dependents_and_nothing_else():
    graph = plan(node("a"), node("b", deps=("a",)), node("c", deps=("b",)), node("x"), node("y", deps=("x",)))
    executor = FakeExecutor(graph, {"a": {"state": NodeState.FAILED}})
    report = schedule(graph, executor)
    assert report.states["a"] is NodeState.FAILED
    assert report.states["b"] is NodeState.SKIPPED and report.states["c"] is NodeState.SKIPPED
    assert report.states["x"] is NodeState.DONE and report.states["y"] is NodeState.DONE
    assert "b" not in executor.order("start") and report.reasons["b"] == "dependency_not_done"


def test_preparation_can_end_a_node_without_running_it_and_a_worker_error_is_infrastructure():
    graph = plan(node("a"), node("b"), node("c", deps=("b",)))
    executor = FakeExecutor(graph, {"a": {"terminal": NodeState.ESCALATED, "reason": "permission_required"},
                                    "b": {"raise": True}})
    report = schedule(graph, executor)
    assert report.states["a"] is NodeState.ESCALATED and "a" not in executor.order("start")
    assert report.states["b"] is NodeState.INFRASTRUCTURE and report.states["c"] is NodeState.SKIPPED


def test_an_old_waiting_instance_is_overtaken_at_most_max_overtakes_times():
    graph = plan(node("w", effect="write", tool="add_order_note", resource="order:ord_1"),
                 *[node(f"r{i}") for i in range(6)])
    held = LockRequest(SHARED, ("order:ord_1",), None)  # the reads also hold the order key: w waits for them
    spec = {f"r{i}": {"lock": LockRequest(SHARED, (), "get_order"), "delay": 0.05} for i in range(6)}
    spec["w"] = {"delay": 0.01}
    executor = FakeExecutor(graph, spec)
    table_blocker = {"first": True}
    original = executor.prepare

    def prepare(node_id, statuses):
        prepared = original(node_id, statuses)
        if node_id == "r0" and table_blocker.pop("first", False):
            prepared.items[0].lock = held
        return prepared

    executor.prepare = prepare
    report = schedule(graph, executor, config=SchedulerConfig(max_parallel=8, max_overtakes=2))
    starts = executor.order("start")
    assert starts.index("w") <= 1 + 2 + 1  # r0 holds the key; at most two younger reads overtake w
    assert report.overtakes <= 2 * 6 and report.states["w"] is NodeState.DONE


def test_the_shared_pool_bounds_every_graph_together():
    pool = NodePool(2)
    graphs = [plan(*[node(f"n{i}") for i in range(4)]) for _ in range(2)]
    executors = [FakeExecutor(graph, delay=0.05) for graph in graphs]
    threads = [threading.Thread(target=GraphScheduler(graph, executor, pool=pool).run)
               for graph, executor in zip(graphs, executors)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert pool.stats()["peak"] <= 2 and pool.stats()["submitted"] == 8
    pool.close()


def test_past_the_deadline_nothing_new_starts_and_unfinished_nodes_are_skipped():
    graph = plan(node("a"), node("b", deps=("a",)), node("c", deps=("b",)))
    clock = [0.0]
    executor = FakeExecutor(graph, delay=0.0)
    original_run = executor.run

    def run(item):
        clock[0] = 10.0  # the first node runs past the deadline
        return original_run(item)

    executor.run = run
    pool = NodePool(2)
    report = GraphScheduler(graph, executor, pool=pool, deadline=5.0, clock=lambda: clock[0]).run()
    pool.close()
    assert report.states["a"] is NodeState.DONE and report.wall_stopped
    assert report.states["b"] is NodeState.SKIPPED and report.reasons["b"] == "wall_budget_exhausted"
    assert executor.order("start") == ["a"]


def test_fan_out_instances_combine_into_one_node_state():
    graph = plan(node("a"), node("b", deps=("a",), many=True))
    executor = FakeExecutor(graph, {"b": {"instances": 3}})
    report = schedule(graph, executor)
    assert sorted(name for name in executor.order("start") if name.startswith("b")) == ["b.0", "b.1", "b.2"]
    assert executor.ended["b"] == (NodeState.DONE, 3) and report.states["b"] is NodeState.DONE
    assert combine([NodeState.DONE, NodeState.FAILED, NodeState.ESCALATED]) is NodeState.ESCALATED
    assert combine([NodeState.FAILED, NodeState.INFRASTRUCTURE]) is NodeState.INFRASTRUCTURE


def test_the_resource_table_is_exact():
    table = ResourceTable()
    read, write = LockRequest(SHARED), LockRequest(EXCLUSIVE, ("order:1",))
    table.acquire(read, "r1")
    assert table.free(read) and not table.free(write)
    table.release(read, "r1")
    assert table.free(write)
    table.acquire(write, "w1")
    assert not table.free(read) and not table.free(LockRequest(None, ("order:1",)))
    with pytest.raises(RuntimeError):
        table.release(write, "w2")
    assert LockRequest(SHARED, ("b", "a", "a")).entries() == [("environment", SHARED), ("a", EXCLUSIVE), ("b", EXCLUSIVE)]


def test_critical_path_arithmetic():
    graph = plan(node("a"), node("b"), node("c", deps=("a", "b")), node("d", deps=("c",)), node("e"))
    seconds, path = critical_path(graph, {"a": 1.0, "b": 3.0, "c": 0.5, "d": 2.0, "e": 4.0})
    assert path == ("b", "c", "d") and seconds == pytest.approx(5.5)
    assert static_critical_path(graph) == (3, ("a", "c", "d"))


def test_a_live_dag_run_records_overlapping_reads_and_never_overlapping_writes(tmp_path):
    from waypoint_support import thread_runtime

    with thread_runtime(slots=2, workers=2, node_workers=4) as runtime:
        run = run_mode(tmp_path, "dag", ["gold_ticket_subtask", "note_ticket_parallel", "status_read"], runtime=runtime)
        stats = runtime.stats()
    assert [result.outcome for result in run.results] == ["success", "success", "success"]
    records = run_records(run)
    held = {}
    for record in records:
        if record["event"] == "resource_acquired":
            key = (record["execution_id"], record["resource"])
            mode, holders = held.get(key, (record["mode"], set()))
            assert record["mode"] == "shared" or not holders  # an exclusive lock is never shared
            assert mode == "shared" or not holders
            holders.add(record["instance_id"])
            held[key] = (record["mode"], holders)
        elif record["event"] == "resource_released":
            held[(record["execution_id"], record["resource"])][1].discard(record["instance_id"])
    assert stats["node_pool"]["peak"] <= 4 and stats["slots"]["leases"] == sum(stats["model_calls_by_purpose"].values())
    assert set(stats["model_calls_by_purpose"]) == {"planner", "node_agent", "solver"}
