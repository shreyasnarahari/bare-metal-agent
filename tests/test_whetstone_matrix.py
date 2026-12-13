import pytest
from toolsmith.evaluation.models import canonical_hash
from plumbline.suite import load_suite
from whetstone.eval.matrix import BASE, M0Declaration, M8Declaration, Frozen, approve, arms, pairing, power_plan, require_approved
from whetstone.eval.gate_runner import controls
from whetstone.eval.contract_gate import cpu_runtime, gate_broker, CountingReference
from whetstone.eval.baselines import build_cohort_run, run_m0_cohort
from whetstone.holdouts import load_gate, load_holdout
from whetstone.profiles import load_lock, ROOT
from whetstone.replay import replay_run


def test_scope_pairing_and_immutable_approval(tmp_path):
    suite = load_suite()
    d = M0Declaration("t4","wide","pinned",tuple(suite.by_id()))
    plan = power_plan(suite,d,iterations=20)
    assert plan["scope"] == "full" and len(arms()) == len({a.name for a in arms()})
    proposal = approve(tmp_path,plan,None)["proposal"]
    with pytest.raises(OSError):
        require_approved(tmp_path,plan)
    approve(tmp_path,plan,proposal["sha256"])
    assert require_approved(tmp_path,plan) == proposal["sha256"]
    with pytest.raises(ValueError):
        approve(tmp_path,dict(plan,scope="other"),None)
    with pytest.raises(ValueError):
        Frozen("0"*64).require({})
    rows = controls()
    assert pairing(rows,rows+rows)["duplicates"]
    changed = [dict(r,key=dict(r["key"],mode="dag"),mode="dag") for r in rows]
    assert len(pairing(rows,changed)["unpaired_a"]) == 5


def test_scripted_m8_runs_replays_and_resumes(tmp_path):
    suite = load_suite()
    d = M8Declaration("t4","wide","pinned",("wp_lin_status_01",),modes=("react",),cohorts=(BASE,))
    artifact = dict(artifact_id="wa-test",sha256="1"*64,semantic=dict(family="gguf_lora",base_quantization="Q4_K_M",
                    source=dict(run_id="ws4-main",method="qlora")))
    with cpu_runtime() as runtime:
        shape = {"workers":runtime.plan.workers}
        frozen = Frozen(canonical_hash(shape))
        run = build_cohort_run(d,BASE,suite=suite,lock=load_lock(),holdout=load_holdout(),gate=load_gate(),
                root=tmp_path/"local",block_size=runtime.plan.workers,serving={},scheduler={"frozen_sha256": frozen.sha256},
                evidence_class="cpu_control",artifact=artifact)
        assert run.manifest.phase=="m8" and run.manifest.artifact["adapter_sha256"] == artifact["sha256"]
        counter = CountingReference(suite,False)
        broker = gate_broker(BASE,ROOT,suite=suite,run=run,runtime=runtime,counter=counter)
        def execute():
            return run_m0_cohort(run,suite=suite,broker_for=broker,runtime=runtime,plan=shape,frozen=frozen,drive_dir=tmp_path/"drive")
        assert execute()["statuses"] == {"passed":5}
        before = counter.calls.copy()
        assert execute()["passed"] and counter.calls == before
    assert replay_run(run.root,suite)["ok"]
