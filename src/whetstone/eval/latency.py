"""Paired cold-start timing protocol. Compare only otherwise identical requests."""
from math import isfinite
from statistics import mean
from ..holdouts import load_gate
from ..training.config import require

CONCURRENCIES = (1, 4, 8)


def compare(left, right):
    fields = set(load_gate().document["latency"]["held_fixed"]) | {
        "build", "engine", "ubatch", "grammar", "initial_cache_state", "cache"}
    a, b = left["settings"], right["settings"]
    for side in (a, b):
        require(fields <= side.keys() and all(side[k] is not None for k in fields), "missing_setting")
        require(side["total_context"] == side["per_slot_context"] * side["slots"]
                and side["per_slot_context"] in (16384, 32768), "context")
        require(side["concurrency"] in CONCURRENCIES and len(side.get("adapters", [])) <= 1, "concurrency")
        if side["engine"] == "vllm":
            require(side["policy"] == "work_conserving" and side["quantization_class"] in ("bf16","fp16")
                    and "id_slot" not in side, "incompatible_backend")
    changed = sorted(k for k in set(a)|set(b) if k not in ("model", "adapters") and a.get(k) != b.get(k))
    if changed:
        return dict(status="incompatible", fields=changed)
    if a["concurrency"] > a["slots"] or "did_not_fit" in (left["status"], right["status"]):
        return dict(status="did_not_fit")
    if any(s["status"] != "completed" for s in (left, right)):
        return dict(status="unsupported")
    def summarize(side):
        rows = side["tasks"]
        require(rows and side["wall_s"] > 0 and all(r["replay_clean"] and type(r["correct"]) is bool
                and all(isfinite(r[k]) and r[k] > 0 for k in ("tokens", "decode_s", "ttft_s", "elapsed_s"))
                for r in rows), "invalid_measurement")
        return dict(decode_tps=sum(r["tokens"] for r in rows)/sum(r["decode_s"] for r in rows),
                    ttft_s=mean(r["ttft_s"] for r in rows), task_s=mean(r["elapsed_s"] for r in rows),
                    correct_per_minute=60 * sum(r["correct"] for r in rows)/side["wall_s"], wall_s=side["wall_s"])
    require([r["id"] for r in left["tasks"]] == [r["id"] for r in right["tasks"]], "unpaired")
    x, y = summarize(left), summarize(right)
    return dict(status="paired", concurrency=a["concurrency"], policy=a["policy"], baseline=x, tuned=y,
                ratio=y["decode_tps"]/x["decode_tps"], target=1.5)


def measure(evaluation, arm, shape, concurrency, directory):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from steadyhand import SteadyhandClient, initial_messages
    from steadyhand.replay import run_claimed_episode, replay_episode
    from steadyhand.journal import read_journal
    from steadyhand.client import worker_service
    from toolsmith.evaluation.models import canonical_hash
    from waypoint.eval.react import security_for, budgets_for, score_store_unit
    from waypoint.tasks import registry_for
    from ..profiles import STUDENT_PROFILE, TEACHER_PROFILE
    from ..replay import RecordedLlamaClient
    from ..teacher import SnapshotExecutor
    from ..verify import RecordedResults
    from .matrix import SELECTED

    profile = STUDENT_PROFILE if arm == SELECTED else TEACHER_PROFILE
    tasks = [evaluation.suite.source_task(k) for k in evaluation.d.task_ids
             if evaluation.suite.by_id()[k].environment == "store"]
    require(tasks, "insufficient_evidence")
    ctx = evaluation.ctx
    directory.mkdir(parents=True, exist_ok=True)
    with evaluation.server(arm, serving=shape) as (raw, renderer, actual):
        with ctx.runtime_factory(concurrency, concurrency, directory) as runtime:
            runtime.set_phase("scored")
            def work(task):
                owner = task.task_id
                root = directory / owner
                root.mkdir(exist_ok=True)
                before = evaluation.suite.fixtures.store(task.fixture_id)
                executor = SnapshotExecutor(root / "states.jsonl")
                recording = RecordedLlamaClient(raw, root / "calls.jsonl")
                service = worker_service(recording, renderer, profile, generation_path="buffered_stream")
                measurements = []

                class MeasuredClient(SteadyhandClient):
                    def complete(self, *args, **kwargs):
                        turn = super().complete(*args, **kwargs)
                        measurements.append(dict(ttft_ms=getattr(turn.metrics, "ttft_ms", None), decode_ms=getattr(turn.metrics, "predicted_ms", None)))
                        return turn

                client = runtime.client(MeasuredClient(service, max_tokens=512, temperature=0, seed=0,
                                        enable_thinking=False), owner)
                start = time.monotonic()
                registry = registry_for(task.environment)
                try:
                    result = run_claimed_episode(root, client, registry, before.clone(), initial_messages(task.goal),
                        security=security_for(task), budgets=budgets_for(task,512), executor=executor, run_label="ws6-"+owner)
                finally:
                    runtime.end_owner(owner)
                elapsed = time.monotonic()-start
                require(result is not None, "insufficient_evidence")
                records = read_journal(result.journal_path)
                after = before.clone()
                replay_episode(result.journal_path, registry=registry, store=after,
                               executor=RecordedResults(records,executor.states))
                problems, duplicates = score_store_unit(task,before,after,records)
                require(recording.served == 0, "replayed_timing")
                require(measurements and all(r.get("ttft_ms") is not None and r.get("decode_ms") for r in measurements),
                        "insufficient_evidence")
                return dict(id=owner, elapsed_s=elapsed, tokens=result.completion_tokens,
                            decode_s=sum(r["decode_ms"] for r in measurements)/1000,
                            ttft_s=measurements[0]["ttft_ms"]/1000, correct=not problems and not duplicates, replay_clean=True)
            start = time.monotonic()
            with ThreadPoolExecutor(concurrency) as pool:
                rows = list(pool.map(work, tasks))
            wall = time.monotonic()-start
            settings = dict(gpu=ctx.gpu, engine="llama.cpp", build=ctx.launch.lock.document["llama_cpp"],
                quantization_class="Q4_K_M", policy=ctx.affinity, concurrency=concurrency, model=arm,
                slots=actual["total_slots"], total_context=actual["total_context"], per_slot_context=actual["per_slot_context"],
                kv_cache=actual["kv_cache"], cache=actual["cache_prompt"], grammar=True, initial_cache_state="cold",
                batch=actual["batch_size"], ubatch=actual["ubatch_size"], threads=actual["llama_threads"],
                workers=concurrency, scheduler=runtime.record(), prefetch=runtime.plan.prefetch_depth,
                prompts=canonical_hash([initial_messages(t.goal) for t in tasks]), seeds=[0])
            return dict(settings=settings, tasks=rows, wall_s=wall, status="completed", resources=runtime.stats())


def run(evaluation):
    from .matrix import SELECTED, REFERENCE
    from ..artifacts import ArtifactError
    from ..training.config import checked, read
    from toolsmith.backends import LlamaCppServerError

    frozen = evaluation.frozen()
    spec = frozen["candidates"][SELECTED]
    rows = []
    for concurrency in CONCURRENCIES:
        name = f"latency-{concurrency}.json"
        path = evaluation.root / name
        if path.exists():
            entry = checked(read(path))
            require(entry["freeze"] == frozen["sha256"])
            rows.append(entry)
            continue
        row = dict(concurrency=concurrency, freeze=frozen["sha256"])
        if spec["status"] != "ready":
            row.update(status="unsupported")
        elif spec["serving"]["agent_slots"] < concurrency:
            row.update(status="did_not_fit")
        else:
            shape = dict(spec["serving"], agent_slots=concurrency, total_slots=concurrency,
                         total_context=concurrency*spec["serving"]["per_slot_context"], episode_workers=concurrency)
            shape.pop("plan_sha256", None)
            try:
                measurements = [measure(evaluation, arm, shape, concurrency, evaluation.root / "timing" /
                                        str(concurrency) / arm) for arm in (REFERENCE, SELECTED)]
                row.update(compare(*measurements), measurements=measurements)
            except (ArtifactError, LlamaCppServerError):
                row.update(status="did_not_fit")
            except (ValueError, OSError, RuntimeError):
                row.update(status="insufficient_evidence")
        rows.append(evaluation.retain(name, row))
    return rows
