# Keystone architecture

Keystone composes the nine earlier layers into one offline IT-Ops appliance. Each diagram below maps to implemented
paths; nothing here is a measured result. The plan is in [`Keystone/`](../Keystone/) and the operational state in
[`Keystone/Handoff.md`](../Keystone/Handoff.md).

## Request path

```text
client --TLS--> nginx edge (deployment/images/edge.Dockerfile)
  -> tenant gateway   src/keystone/gateway/{app,auth,tenants,quotas,tasks,approvals}.py
  -> task store       src/keystone/service/store.py (SQLite WAL, synchronous=FULL)
  -> service runner   src/keystone/service/{runner,lifecycle,resume,retention}.py
  -> composed graph   src/keystone/composer.py + src/keystone/runtime.py (one Switchboard/Plumbline runtime)
       triage -> investigator -> scribe   src/keystone/eval/runner.py (Steadyhand episodes)
       Bulkhead policy + approvals        src/keystone/toolhost/policy.py
       12 governed IT-Ops tools           src/keystone/toolhost/registry.py -> src/keystone/lab/
  -> model server     llama.cpp b5401 (process mode: src/keystone/process.py)
```

## Evidence path (part 3)

```text
sealed declarations   evaluation/data/keystone_release_gate_v1.json, keystone_drills_v1.json, keystone_slo_alerts_v1.json
  -> approvals         src/keystone/release/declaration.py + power.py (user edits; code never approves)
  -> baselines         src/keystone/eval/baseline.py (same-harness toolsmith-only, previous release)
  -> paired matrix     src/keystone/eval/matrix.py (seeded A/B rounds through KeystoneRunner)
  -> quality/safety    src/keystone/release/quality.py (Plumbline compare_metric, Holm, decision rule)
  -> public/security   src/keystone/eval/public.py (BFCL, tau2 telecom), security.py (AgentDojo vs Day 9)
  -> performance       src/keystone/release/performance.py (Telltale timing stats, SLO predicate, goodput)
  -> drills            src/keystone/drills/{types,runner,scenarios,replay}.py
  -> barriers          src/keystone/release/supply_chain.py, cleanroom.py
  -> decision          src/keystone/release/gate.py (resumable step records, verdict precedence)
  -> signing barrier   src/keystone/release/sign.py
  -> scorecard/report  src/keystone/release/scorecard.py, report.py
  -> replay            src/keystone/eval/replay.py: replay_release (effect-free re-derivation)
```

## Authorities

| Concern | Authority | Keystone role |
|---|---|---|
| Quality statistics | Plumbline (`plumbline.compare`, `plumbline.stats`) | pairs Keystone unit rows and calls them unchanged |
| SLO, timing, tracing | Telltale (`telltale.slo`, `telltale.eval.timing_stats`) | timing rows, phases, non-inferiority label |
| Policy, sandbox, egress | Bulkhead and `keystone.egress` | hard safety counts, capture barrier |
| Recovery and repair | Steadyhand / Waypoint | D3 faults through the existing fault schedule |
| Scheduling | Switchboard via `KeystoneRuntime` | one model-slot semaphore for every purpose |
| Artifact identity | Whetstone and the bundle manifest | candidate and previous-release identities |

## Process ownership

`ProcessSupervisor` owns every process it spawns in its own process group. Drills signal only an owned group
(`signal_owned`), restart through the declared spec (`restart`) and never accept a PID from a caller. Destructive live
drills need `KEYSTONE_DRILL_OPT_IN=owned-fixture-only`.
