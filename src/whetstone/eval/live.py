"""M8 orchestration. Approval, candidate selection and resource freeze precede any scoring."""
from contextlib import contextmanager
from dataclasses import asdict
from ..manifest import load_manifest

from plumbline.eval.metrics import episode_rows, load_run
from plumbline.runner import copy_verified
from toolsmith.evaluation.models import canonical_hash

from ..artifacts import ArtifactError, training_source
from ..profiles import load_lock
from ..holdouts import load_holdout, load_gate
from ..replay import replay_run, verify_evidence
from ..training.config import checked, read, require
from .artifact_smoke import exported, freeze_serving
from .baselines import build_cohort_run, cohort_broker_factory, restore_cohort, run_m0_cohort
from .matrix import M8Declaration, Frozen, SELECTED, REFERENCE, BASE, arms, immutable, require_approved


def discover(ctx, approval, artifact_report):
    """Revalidate the Part 5 unscored candidate measurements before freezing M8."""
    catalog = exported(ctx.local, ctx.gpu)
    results = {}
    for arm in arms():
        if not arm.training:
            continue
        matches = [m for m in catalog if m["semantic"]["row"] == arm.artifact
                   and m["semantic"]["source"]["arm"] == arm.training
                   and m["semantic"]["source"]["phase"] == "main"
                   and m["label"].endswith("-wc") == bool(ctx.suffix)]
        if not matches:
            results[arm.name] = dict(status="unsupported", reason="artifact_missing")
            continue
        require(len(matches) == 1, "ambiguous_artifact")
        m, = matches
        source = m["semantic"]["source"]
        require(m["evidence_class"] != "cpu_control" and source["profile"] == ("base8b" if arm.training=="upper8b" else "base4b"))
        receipt = training_source(ctx.local / source["run_id"])
        require(receipt["evidence_class"] == "live" and all(receipt[k] == v for k,v in source.items() if k!="adapter"))
        item = artifact_report["artifacts"][m["label"] + "/" + arm.artifact]
        path = ctx.local / f"ws5-frozen-{m['label']}-{arm.artifact}-{ctx.gpu}-{ctx.shape}{ctx.suffix}.json"
        if item["probe"] != "loaded" or item["replay"] != "ok" or not path.exists():
            results[arm.name] = dict(status="did_not_fit" if item["probe"]=="did_not_fit" else "unsupported",
                                     reason="unverified_smoke_or_fit")
            continue
        frozen = checked(read(path))
        require(freeze_serving(frozen["candidates"]) == frozen and frozen["artifact_id"] == m["artifact_id"]
                and item["sha256"] == m["sha256"] and item["smoke"]["loaded"], "frozen_shape_changed")
        shape = frozen["serving"]
        require(shape["total_context"] == shape["per_slot_context"] * shape["total_slots"]
                and shape["affinity"] == ctx.affinity and not shape["mixed_adapter_batches"], "did_not_fit")
        results[arm.name] = dict(status="ready", artifact=m["sha256"], serving=shape, tuning=frozen["sha256"],
                                 source=source, approval=approval)
    return results


class Evaluation:
    def __init__(self, ctx, suite, declaration, plan, *, capabilities, modes, activate, stop):
        self.ctx, self.suite, self.d, self.plan = ctx, suite, declaration, plan
        self.capabilities, self.modes = capabilities, modes
        self.mode_hash = canonical_hash({k: {m:v.as_dict() for m,v in group.items()} for k,group in modes.items()})
        self.activate, self.stop = activate, stop
        self.name = f"ws6-matrix-{ctx.gpu}-{ctx.shape}{ctx.suffix}"
        self.root, self.drive = ctx.local / self.name, ctx.records / self.name

    def retain(self, name, body):
        path = self.root / name
        data = immutable(path, body)
        copy_verified(path, self.drive / name)
        return data

    def freeze(self, report):
        approval = require_approved(self.root, self.plan)
        catalog = discover(self.ctx, approval, report)
        return self.retain("frozen.json", dict(power=approval, candidates=catalog, cpus=self.ctx.cpus,
                            capabilities=canonical_hash(self.capabilities), modes=self.mode_hash))

    def frozen(self):
        freeze = checked(read(self.root / "frozen.json"))
        require(freeze["power"] == require_approved(self.root, self.plan) and freeze["cpus"] == self.ctx.cpus
                and freeze["capabilities"] == canonical_hash(self.capabilities)
                and freeze["modes"] == self.mode_hash, "frozen_shape_changed")
        return freeze

    @contextmanager
    def server(self, name, *, serving=None):
        ctx = self.ctx
        self.stop()
        if name in (BASE, REFERENCE):
            try:
                client, renderer, shape = self.activate("base4b" if name == BASE else "base8b", serving)
                yield client, renderer, shape
            finally:
                self.stop()
            return
        spec = self.frozen()["candidates"][name]
        require(spec["status"] == "ready", "artifact_missing")
        manifest, = [m for m in exported(ctx.local, ctx.gpu) if m["sha256"] == spec["artifact"]]
        shape = serving or spec["serving"]
        server = ctx.launch(manifest, serving=shape)
        try:
            require(all(server.serving().get(k) == v for k,v in shape.items()), "frozen_shape_changed")
            yield server.client(), ctx.renderer, shape
        finally:
            server.stop()

    def score(self, arm, spec):
        ctx = self.ctx
        key = "base8b" if arm.training == "upper8b" else "base4b"
        declaration = M8Declaration(**asdict(self.d), arm=arm.name)
        name = declaration.run_id(arm.cohort)
        root, drive = self.root / name, self.drive / name
        restore_cohort(drive, root)
        manifest, = [m for m in exported(ctx.local, ctx.gpu) if m["sha256"] == spec["artifact"]]
        with self.server(arm.name) as (client, renderer, serving):
            with ctx.runtime_factory(serving["agent_slots"], serving["episode_workers"], root) as runtime:
                shape = dict(spec=spec, runtime=runtime.record(), matrix=self.frozen()["sha256"], arm=asdict(arm))
                frozen = Frozen(canonical_hash(shape), ctx.affinity)
                run = build_cohort_run(declaration, arm.cohort, suite=self.suite, lock=load_lock(),
                                       holdout=load_holdout(),
                                       gate=load_gate(),
                                       root=root, block_size=runtime.plan.workers, serving=serving,
                                       scheduler=dict(runtime.record(), frozen_sha256=frozen.sha256), evidence_class="live",
                                       llama_cpp=self.capabilities[key], mode_configs=self.modes[key], artifact=manifest)
                broker = cohort_broker_factory(run.cohort, client, renderer, runtime=runtime, secrets=ctx.secrets,
                                               max_tokens=run.max_tokens, slot_context=serving["per_slot_context"],
                                               record_root=root / "model_calls")
                result = run_m0_cohort(run, suite=self.suite, broker_for=broker, runtime=runtime,
                                       plan=shape, frozen=frozen, drive_dir=drive, secrets=ctx.secrets)
        if (root / "samples.jsonl").exists():
            copy_verified(root / "samples.jsonl", drive / "samples.jsonl")
        require(result["passed"] and result["replay"]["ok"], "invalid_evidence")
        return dict(status="completed", directory=name, frozen=frozen.sha256, artifact=manifest["sha256"],
                    throughput=result["throughput"], utilization=result.get("utilization"), runtime=result.get("runtime"))

    def matrix(self, ablation=False):
        frozen = self.frozen()
        group = "ablations" if ablation else "primary"
        path = self.root / (group+".json")
        if path.exists():
            result = checked(read(path))
            require(result["freeze"] == frozen["sha256"])
            return result
        coverage = {}
        for arm in arms():
            if (arm.training is not None and arm.name != SELECTED) != ablation:
                continue
            if arm.training is None:
                if arm.name in self.d.cohorts:
                    directory = self.d.run_id(arm.name)
                    root = self.ctx.local / "m0" / directory
                    if not (root / "evidence.json").is_file():
                        coverage[arm.name] = dict(status="not_run", reason="missing_m0")
                    else:
                        require(verify_evidence(root)["ok"], "invalid_evidence")
                        coverage[arm.name] = dict(status="completed", directory=directory, phase="m0")
                else:
                    coverage[arm.name] = dict(status="unsupported", reason="not_declared")
                continue
            spec = frozen["candidates"][arm.name]
            if spec["status"] != "ready":
                coverage[arm.name] = spec
                continue
            try:
                coverage[arm.name] = self.score(arm, spec)
            except ArtifactError as exc:
                coverage[arm.name] = dict(status=exc.code)
        return self.retain(path.name, dict(version=1, freeze=frozen["sha256"], coverage=coverage))

    def evidence(self):
        frozen = self.frozen()
        roots, groups, coverage = {}, {}, {}
        for name in ("primary", "ablations"):
            record = checked(read(self.root / (name+".json")))
            require(record["freeze"] == frozen["sha256"])
            coverage.update(record["coverage"])
        require(set(coverage) == {a.name for a in arms()})
        for arm, info in coverage.items():
            if info["status"] != "completed":
                continue
            base = info.get("phase") == "m0"
            root = (self.ctx.local / "m0" if base else self.root) / info["directory"]
            require(root.resolve().parent == (self.ctx.local / "m0" if base else self.root).resolve())
            require(verify_evidence(root)["ok"] and replay_run(root, self.suite)["ok"], "invalid_evidence")
            manifest = load_manifest(root / "whetstone.json")
            intended = next(item for item in arms() if item.name == arm)
            require(manifest.cohort["cohort_id"] == intended.cohort and manifest.lock["sha256"] == self.plan["lock"]
                    and manifest.phase == ("m0" if base else "m8") and base == (intended.training is None)
                    and manifest.gate["sha256"] == self.plan["gate"] and manifest.holdout["sha256"] == self.plan["holdout"])
            run = load_run(root)
            require(not run.synthetic and run.evidence_class == "live" and run.grades, "invalid_evidence")
            require(run.experiment.suite_sha256 == self.suite.sha256 and run.experiment.trials == 5 and run.experiment.run_id == info["directory"])
            if not base:
                require(run.experiment.model["artifact"]["adapter_sha256"] == frozen["candidates"][arm]["artifact"]
                        and run.experiment.scheduler["frozen_sha256"] == info["frozen"])
            rows = episode_rows(run, self.suite)
            expected = {(t,m,i,seed) for t in self.d.task_ids for m in self.d.modes
                        for i,seed in enumerate(self.plan["declaration"]["seeds"])}
            require(len(rows) == len(expected) and {(r["task_id"],r["mode"],r["trial"],r["seed"]) for r in rows}
                    == expected and all(r["condition_id"] == "clean" for r in rows), "invalid_evidence")
            roots[arm], groups[arm] = root, rows
        return roots, groups, coverage
