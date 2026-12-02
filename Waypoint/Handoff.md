# Waypoint Handoff

Canonical operational state for a fresh Waypoint session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, the next numbered plan, Git status, and recent history before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending` for part 4 (and still for parts 1 to 3). Independent live T4/L4 review of parts 1 to 4 is pending; it does **not** block part 5.
- **Current phase:** part 4 ([postconditions, R0–R5 repair, immutable plan versions, `adapt`, full `waypoint`](04-postconditions-repair-and-adaptive-decomposition.md)) implemented and CPU-verified. Next unfinished implementation: [part 5](05-public-benchmarks-live-evaluation-and-writeup.md), the six-mode paired evaluation, public benchmarks, live orchestration, and the record-only write-up.
- **Base commit:** `69a83b931bfdbb4b5ef908d5cabe500fc81b763d` (`Waypoint: record the notebook output fix in the part 3 Handoff`; `main` and `origin/main` matched before implementation).
- **Implementation commit:** `045169d1a92d3e890fe569465ee56f5a85eee3e6` (`Waypoint: implement part 4 monitored repair and adapt`).
- **Previous Waypoint Handoff commit:** `69a83b931bfdbb4b5ef908d5cabe500fc81b763d` (the part 3 Handoff as last updated). **This Handoff commit:** the commit that last touched this file; find it with `git log -1 -- Waypoint/Handoff.md`.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch.
- **Written (UTC):** 2026-12-02T13:47:16Z.
- **Live evidence:** no Waypoint T4/L4 session has run (no part 1, 2, 3, or 4 live cell). No model accuracy, judge quality, first-plan rate, repair outcome, trap-task improvement, depth curve, latency, throughput, fan-out speedup, utilization, cache, or cost result exists or is claimed.

## Delivered in part 4

### Paths

```text
src/waypoint/monitor.py      # Monitor, MonitorConfig, MonitorVerdict, PREDICATES, positive controls, VERIFY_CHECKS, combine_verdict
src/waypoint/judge.py        # JudgeConfig, Judge (strict closed schema, slot-leased), RecordedJudge, interpret, evaluate_judge
src/waypoint/repair.py       # RepairConfig, Failure/analyze_failure, RepairController, RepairCaller, RecordedRepairModel,
                             # patch/replan requests and schemas, failure_bundle, LoopState, RepairLoop, repair_metrics
src/waypoint/versions.py     # PlanVersion, ReuseBinding, structural_diff, frozen_problems, patch_plan/patch_problems,
                             # reuse_problems, descendants, repair_locality
src/waypoint/decompose.py    # DECOMPOSITION_SCHEMA (v1), parse_decomposition, child_id, graft (AND/OR), decomposition_request
src/waypoint/adapt.py        # AdaptConfig, direct_plan, adapt_planning (zero-call planning), adapt_budget
src/waypoint/modes.py        # + waypoint/adapt ModeConfig fields, eligibility, LiveSegments, resume restoration, accounting
src/waypoint/execution.py    # + ExecutionSetup.monitor/label_suffix/faults, per-instance verdicts, monitor_pass, verify reads
src/waypoint/journal.py      # + monitor_verdict, repair_decision, repair_call, plan_version, branch_skipped, repair_checkpoint
src/waypoint/replay.py       # + ReplaySegments, rederive_repair_unit, compare_repair_events, deferred prefix-chain check
src/waypoint/check.py        # + optional PlanCheck.check(done=...) remaining-work budget (default empty: unchanged)
src/waypoint/eval/report.py  # + irreversible_violations, paired_trap_report, depth_curve (records only)
src/waypoint/types.py, __init__.py  # waypoint and adapt marked implemented; package docstring
tests/fixtures/waypoint/monitor/cases.json   # labeled programmatic and judge cases (with a false-pass control)
tests/fixtures/waypoint/repair/cases.json    # 17 synthetic repair cases: traps, faults, R0-R5, AND/OR, judge, adapt
tests/test_waypoint_{monitor,repair,adapt,versions}.py (new), test_waypoint_replay.py (+ repair replay, tamper, crash matrix),
tests/test_waypoint_modes.py (+ part 3 hashes pinned, intended-only differences), tests/test_notebook_05.py,
tests/waypoint_support.py; notebooks/05_waypoint.ipynb; README.md; Waypoint/Handoff.md
```

No dependency was added and no file outside `src/waypoint/`, its tests, fixtures, notebook, README, and this Handoff changed. Every part 3 default mode configuration hash is unchanged and pinned by a test: plan_solve `7307272758da…c606`, rewoo `32701b642955…d749`, dag `35bc8a29f6fb…1a2a`. Part 3 records never contain a part 4 event, and every part 1–3 golden journal, manifest, and replay is unchanged.

### Interfaces and invariants

- **Monitors (`waypoint.monitor`, `MONITOR_VERSION = 1`).** Only the repair modes set `ExecutionSetup.monitor`. Each DONE instance is checked on its node worker while it still holds its locks: (1) the output is re-validated with `jsonschema` against the per-instance output schema, and a tool node's output must equal its Steadyhand child journal's `tool_result` value (`evidence_missing`/`evidence_mismatch` otherwise); (2) a programmatic postcondition uses the reviewed `PREDICATES` (`exists`, `non_empty`, `equals` with strict JSON types, `not_equals`) behind a positive control built from the same pointer and value (a failed control is `unavailable`/`setup_failure`); (3) a write or irreversible tool node with a reviewed `VERIFY_CHECKS` entry (`add_order_note`→`get_order`, `create_ticket`→`get_ticket`, `issue_refund`→`list_payments`, `set_ticket_status`→`get_ticket`, `cancel_order`→`get_order`) runs that read as its own child episode (label `.../verify`) and requires an ok, schema-valid result that shows the write (`verify_failed`, `verify_unavailable`, `verify_invalid`); (4) only a `judge` postcondition calls the judge. The node verdict (`monitor_verdict`, hashed as `verdict_sha256`) combines instances (any unavailable → `unavailable`, any fail → `fail`), keeps the output artifact even when failing, and becomes the result's `monitor_ref`. DONE means `completion_rule: monitor_pass`; failing is `failed`/`postcondition_failed:<reason>`; unavailable is `infrastructure`/`monitor_unavailable:<reason>`. An empty fan-out passes as `zero_instances`. Verification reads are monitor cost (verdict `tool_calls`) and are excluded from scoring journals.
- **Judge (`waypoint.judge`).** `JudgeConfig` pins model, `max_tokens` 32, temperature 0, seed 0, `max_excerpt_bytes` 4096, prompt `judge-v1.0` (sha256 `09e26088…9202`), closed schema `{"verdict": "pass"|"fail"}` (sha256 `87365ce6…cdf`). It sees only the node goal, postcondition description, bounded output excerpts, and bounded cited child-journal tool results. Only an exact `{"verdict":"pass"}` from an `ok` reply passes; fail, malformed, truncated, or a spent cap are `fail` with their reason; an unavailable backend is `unavailable`. Calls lease `Purpose.JUDGE` (shared policy: any free agent slot; dedicated compactor slots preferred when they exist), are recorded in `judge_calls.jsonl`, and are served by `RecordedJudge` by exact request hash in replay and resume. `evaluate_judge` reports false-pass/false-reject rates only for `real_judge=True`; the fixture's scripted answers are plumbing evidence.
- **Segments and the repair loop (`waypoint.repair`).** A repair-mode unit is a loop of ordinary executions; segment `k > 0` children use run label suffix `/s<k>` (a retry is a new episode), execution ids include the crash segment and repair index, and DONE results carry forward by `node_reused` (an R4 binding adds `reuse_of`). The finalizer runs only in a segment where every node is DONE. Between segments, with no execution open, `RepairController.decide` targets the first failed node (plan order; dependency skips are not targets) and records `repair_decision` (`eligible`, `excluded` with reasons, `history`, `counts`). Rungs: R0 only for `tool_error:timeout|rate_limit|server_error` of a tool whose Steadyhand policy retries that error, is idempotent, and is not irreversible (otherwise R5 `unsafe_retry`; a transient failure is never patched or replanned); R1 for a subtask that failed (`subtask_output_invalid`, `budget_exhausted`, `postcondition_failed`, `model_call_cap`) without a write; R2 for a failed/non-fitting non-irreversible subtask under the depth and expanded-node ceilings (or the next OR branch, no model call); R3 (waypoint) for `postcondition_failed`, `ref_resolution_failed`, non-transient `tool_error`, `check_not_done`, `output_schema_mismatch`; R4 (waypoint) for any failed or non-fitting node within `min(max_replans, plan.budget.max_replans)`; R5 otherwise (`permission_required`, `unknown_effects` for a lost acknowledgement or an interrupted irreversible call, `effects_observed`, `budget_exhausted`, `repair_exhausted` with the rung history, `no_eligible_rung`, `depth_limit`, `repair_oscillation`); `halt` for infrastructure (the unit's bounded infrastructure retry). A rung needs its alternative listed on the node (`retry rerun decompose patch replan`; `adapt` may always decompose, and an OR group's next branch is covered by its parent's listing). Model-calling rungs need room in the unit's model-call budget. Defaults (`REPAIR_CONFIG_VERSION = 1`, sha256 `e7077785…752a`): every rung, 3 repairs per node, 8 per run, 2 retries and 1 rerun per node, `max_depth` 3, 12 expanded nodes, 2 patches, 1 replan, alternatives required, deterministic failure records with 2 KiB excerpts.
- **Repair calls and versions.** Decompose (`decompose-v1.0`, `5c61c497…74d4`; schema v1 `f22dae24…a116`), patch (`patch-v1.0`, `ec520a13…6a59`; schema `f24a8867…96bb`), and replan (`replan-v1.0`, `02784ec1…6ef2`; schema `aa586ac9…d0f`) calls lease `Purpose.PLANNER` under their own owner (`<owner>/repair`, released after each call), use the planner's model and sampling, are recorded in `repair_calls.jsonl`, and are journaled as `repair_call`. Every candidate becomes an immutable `plan_version` (version = parent + 1; rejected candidates are recorded too and never execute): full PlanCheck with `expected_version` and remaining-work budgeting (`done` = carried DONE ids; actual spend from planning, nodes, judges, and repairs), the Bulkhead preflight, plan-level approval of known ASKs (a declined approval ends R5 `permission_required`), the structural diff, R3 locality (`patch_problems`), and R4 reuse validation (`reuse_problems`: same kind/tool/goal/effect/resource/outputs/postcondition, identical arguments once refs are mapped, every dependency bound, a verified artifact). A candidate whose content (version-free) repeats an executed plan stops `repair_oscillation`. The failure record (`failure_bundle`) is deterministic: node, goal, state, reason, postcondition, verdict reason, a bounded excerpt of the observed output with its artifact and verdict hashes, and the last decisions and versions. Uncited prose is never evidence.
- **Decomposition (`waypoint.decompose`, `DECOMPOSITION_SCHEMA_VERSION = 1`).** Closed `{parent_node, reason_code, combinator, children}` with 2–5 PlanIR children, the failed parent only. Child ids are `<parent>_v<version>c<index>`. AND: the last child must declare exactly the parent's outputs and gains a dependency on every sibling; dependents are rewired to it. OR: one branch at a time in declared order (each declares the parent's outputs); a success journals the untried branches `branch_skipped` (`or_branch_succeeded`); a failed branch with an observed or unknown effect ends `unknown_effects` and skips the rest. OR branches always run serially.
- **Modes.** `waypoint` plans exactly like `dag` (same planner config, prompt, budget, approvals) and adds monitors and R0–R5 (default config sha256 `af85b4e8…71a5`). An irreversible node gated by a judge-only or postcondition-free check is `ineligible:waypoint_judge_gates_irreversible`. `adapt` (default sha256 `8d3edbc3…e1a`, rungs `R0 R1 R2 R5`; R3/R4 are refused) makes no planner call: version 1 is the direct subtask `task` (effect `write`, resource `order:*`, outputs `done`/`summary`, postcondition `equals /done true`; `AdaptConfig(direct_post="judge")` is the alternative), journaled as a zero-call planning (`profile: adapt_direct`). Its budget rule is `TaskBudget.for_steps(max_steps * max_depth)` with every subtask capped at `max_steps - 1` steps (depth 1 is exactly one ReAct budget). Scoring adds the ending `repair:<reason>`; `repair:escalated` counts as a permission stop. Purposes add `judge`, and planner counts include repair calls.
- **Records and checkpoints.** New journal events (version 1, additive): `monitor_verdict`, `repair_decision`, `repair_call`, `plan_version`, `branch_skipped`, `repair_checkpoint`. The reader requires a monitored DONE result to name a passing verdict of the same node and execution, versions to count up from an accepted parent and rebuild their hash, an execution of a version to name it (`plan: null`), repair events only at safe boundaries, and each `repair_checkpoint.journal_prefix_sha256` to equal the running hash of every earlier record. A logical checkpoint follows every segment, decision, and version; the per-node checkpoint stays the fsynced `node_finished`. New run files: `judge_calls.jsonl`, `repair_calls.jsonl` (created only when written).
- **Resume.** An interrupted repair attempt is rebuilt from its records: versions, groups, decompositions (from `repair_calls.jsonl`), decisions, counters, and finished segments. The fresh store gets every finished segment's child episodes replayed in recorded start order, and an interrupted segment's DONE results are re-applied when the resumed segment binds them. The next step is derived from the trailing records (resume the interrupted segment, decide, perform a recorded decision whose version is missing, execute an accepted version, or end on a recorded terminal decision). Recorded judge and repair replies are served before any live call, and an already-journaled repair call is never journaled twice. Crash tests before and after each of `monitor_verdict`, `repair_decision`, `repair_call`, `plan_version`, and `repair_checkpoint` leave zero or one version and resume to exactly one.
- **Replay.** `rederive_repair_unit` re-derives the planning (or adapt's direct plan), every finished segment (`ReplaySegments` over `_replay_execution` with bound reused results, verify episodes, and the monitor with `RecordedJudge`), every repair decision, call, version, diff, and skipped branch (exact order), the finalizer, the evidence, and the score, with no model, tool, process, socket, sandbox, or persistent-memory call. Plan-mode replay defers the prefix-chain check until after the semantic comparison, so an edited decision, diff, verdict input, or reuse binding fails at its exact event and field; an edit replay cannot see still fails at the chain.
- **Metrics and reports (records only).** `repair_metrics`: segments, decisions, rung counts, `replans` (R3 + R4), versions, `repair_locality` (retained DONE / DONE before each accepted version; null for a zero denominator), `wasted_tokens` (node-agent tokens of results the final segment does not carry), and `irreversible_effect_violations`. `irreversible_violations(run_dir, unit)` re-evaluates each irreversible call's upstream check postconditions on their recorded outputs, the same rule for every mode, so `dag` and `waypoint` are measured alike. `paired_trap_report` pairs `(task_id, repeat)` with agent outcomes on both sides, lists unpaired ids with reasons, and reports the paired difference with a seeded bootstrap interval, never forced positive. `depth_curve` requires identical ids at every depth and reports successes with Wilson intervals, direct-only successes, decomposed units, and model cost.

## CPU verification on the exact implementation tree

Before any change, the part 3 gate passed on the base tree (`tests/test_waypoint_modes.py tests/test_waypoint_replay.py tests/test_notebook_05.py`: 72 passed). On the exact implementation tree (`045169d`):

```bash
.venv/bin/python -m pytest tests/test_waypoint_monitor.py tests/test_waypoint_repair.py \
  tests/test_waypoint_adapt.py tests/test_waypoint_versions.py tests/test_waypoint_replay.py \
  tests/test_waypoint_modes.py tests/test_notebook_05.py
# 155 passed in 68.2s (no skips on this host)
.venv/bin/python -m pytest
# 2854 passed, 54 skipped in 1042.2s (no failure)
.venv/bin/python -m compileall -q src tests   # passed
git diff --check                               # passed (and git diff --cached --check on the staged paths)
```

The 54 skips are the existing environment-gated AgentDojo and Bulkhead integration tests (`BULKHEAD_INTEGRATION`, a delegated cgroup parent). Every part 1–3 Waypoint suite passes unchanged, and the part 3 default mode configuration hashes are pinned by `tests/test_waypoint_modes.py`. No check-generated file is tracked (bytecode caches are ignored).

The notebook CPU gates ran for real inside `tests/test_notebook_05.py`: `waypoint-cpu-gate`, `waypoint-baseline-gate`, `waypoint-plan-gate`, `waypoint-execution-gate`, and the new `waypoint-repair-gate`. The repair gate covers the labeled monitor outcomes, the judge mapping, R0 on seeded timeouts, unsafe and lost-acknowledgement writes escalating, R1, R2 AND and OR with a skipped branch, R3 on a trap, R4 with an explicit reuse binding, R5 on permission, exhaustion, and oscillation, the same trap ids under `dag` and `waypoint` (dag issues the stale refund and fails both; waypoint repairs both, with 1 versus 0 irreversible-effect violations), adapt direct-first at depths 1 and 2, a crash before a plan version that resumes to exactly one version, DONE nodes never rerun, and replay of every run with model calls and live episodes refused. The new live cells (`waypoint-repair-smoke`, `waypoint-adapt-depth`) ran end to end against fakes. All of this is control-plane evidence on hand-written synthetic plans, scripted subtask turns, scripted judge and repair replies, and declared seeded faults, never model, judge, or hardware results.

## Pending T4/L4 evidence

Nothing below has run. On separate fresh Colab T4 and L4 sessions: everything pending from parts 1 to 3, plus `waypoint-repair-gate` on the session; `waypoint-repair-smoke` (real programmatic monitors and verification reads, the real local judge, raw judge and repair replies, verdicts, decisions, versions and diffs, the paired dag/waypoint report on the same ids, slot leases equal to model calls by purpose including judge and repair, replay without a model, Drive durability); `waypoint-adapt-depth` (the own-suite depth curve on identical ids at depths 1–3, direct-only successes, decomposed units, model cost); disconnect/resume across a repair boundary (exactly one committed version, no DONE rerun); and the judge's real false-pass/false-reject rates, which do not exist yet.

## Notebook and fresh T4/L4 cell order

`notebooks/05_waypoint.ipynb`, run top to bottom:

1. `introduction`
2. `environment`
3. `drive-and-secrets`
4. `install-project`
5. `hardware`
6. `waypoint-plan`
7. `waypoint-runtime-notes`
8. `waypoint-settings`
9. `steadyhand-runtime` (shared; starts provisioning in the background)
10. `waypoint-cpu-gate`
11. `waypoint-baseline-gate` (probes bubblewrap; `WAYPOINT_SANDBOX=0` disables sandbox units)
12. `waypoint-plan-gate` (CPU)
13. `waypoint-execution-gate` (CPU)
14. `waypoint-repair-gate` (new, CPU)
15. `waypoint-live-notes`
16. `waypoint-capacity-probe`
17. `waypoint-tokenizer-probe`
18. `waypoint-planner-probe` (live)
19. `waypoint-dag-smoke` (live)
20. `waypoint-repair-smoke` (new, live)
21. `waypoint-adapt-depth` (new, live; long: every store task at each depth)
22. `waypoint-autotune`
23. `waypoint-react-baseline`
24. `waypoint-baseline-report`
25. `waypoint-scheduler-report`
26. `steadyhand-server-stop` (shared)
27. `cleanup` (shared)

Setup cells still match `01_toolsmith.ipynb` and the runtime/stop/cleanup cells `02_steadyhand.ipynb` byte for byte. Cells import only part 1–4 Waypoint modules.

## Model, serving, capacity, scheduler, and repair settings

- **Model:** `QWEN3_PROFILE` (`Qwen/Qwen3-8B`, native Qwen3 protocol), GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`; revision, GGUF sha256, tokenizer, and chat-template hash come from `waypoint-tokenizer-probe` (`WAYPOINT_MODEL`), which every plan-mode manifest records. The judge and repair calls use this same resident model.
- **llama.cpp:** shared `b5401`; capabilities in `WAYPOINT_CAPABILITIES`.
- **Settings (environment):** parts 1–3 settings unchanged (`WAYPOINT_PHASE`, `WAYPOINT_AFFINITY`, `WAYPOINT_MAX_TOKENS` 512, `WAYPOINT_RUN_ID`, `WAYPOINT_LOCAL`, `WAYPOINT_SANDBOX`, `WAYPOINT_AUTOTUNE_CANDIDATES` 6, `WAYPOINT_AUTOTUNE_PER_SHAPE` 2, `WAYPOINT_SERVER_LOG`, `WAYPOINT_PROBE_TASKS`, `WAYPOINT_SMOKE_TASKS`, `WAYPOINT_NODE_CONTEXT`); new `WAYPOINT_REPAIR_TASKS` (default `wp_lin_status_01,wp_trap_resolved_ticket_01,wp_trap_wrong_owner_01`), `WAYPOINT_ADAPT_TASKS` (default every store task of the suite), and `WAYPOINT_ADAPT_DEPTHS` (default `1,2,3`).
- **Repair modes:** `waypoint` uses `RepairConfig()` and `MonitorConfig(judge=JudgeConfig(model=<profile model>))`; `adapt` uses `RepairConfig(rungs=('R0','R1','R2','R5'), max_depth=<depth>)` with `AdaptConfig()`; approvals `deny_all` in the smokes, so plans needing `issue_refund`/`cancel_order` stop at planning in both `dag` and `waypoint`; no seeded faults are declared in live cells.
- **Capacity / scheduler:** unchanged server fitting and slot policy. Every planner, subtask, solver, judge, and repair call holds a slot lease. Repair-mode segments use the part 3 default graph scheduler (`max_parallel` 4, FIFO); they are not separately autotuned (see limitations).

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull this exact `main` into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, logs, or records.
3. Active state is local SSD under `/content/waypoint/`. Durable records are under `MyDrive/toolsmith/records/<gpu>/waypoint/`, with the part 1–3 folders plus `repair-gate.json`, `repair-smoke/<run_id>/` (one per mode), `repair-smoke/<gpu>-<shape>.json` (including the paired report), `adapt-depth/<run_id>/` (one per depth), and `adapt-depth/<gpu>-<shape>.json` (the curve). Never mix T4 and L4 folders.
4. After a disconnect, rerun from the top. `waypoint-repair-smoke` and `waypoint-adapt-depth` restore each run from Drive when the local copy is missing; completed units are verified and kept; an interrupted repair unit resumes from its records (recorded judge and repair replies served first, DONE nodes reused, at most one committed version per decision). Claim files are never mirrored, so a restored run has no stale claim.
5. Each run is copied to Drive and must pass `verify_mirror(...)['durable']`. Then run `steadyhand-server-stop` and `cleanup`.

Manual restore into a fresh folder (never over active state), then replay:

```bash
mkdir -p /content/waypoint/repair-smoke
cp -a /content/drive/MyDrive/toolsmith/records/t4/waypoint/repair-smoke/wp4-repair-smoke-t4-wide-waypoint /content/waypoint/repair-smoke/
```

```python
# In the notebook after waypoint-dag-smoke's definitions (node contexts need their factory):
from waypoint.replay import replay_run
print(replay_run('/content/waypoint/repair-smoke/wp4-repair-smoke-t4-wide-waypoint', WAYPOINT_SUITE,
                 context_factory=waypoint_smoke_context).as_dict())
```

## Independent user T4/L4 review checklist

1. Pull this Handoff commit, set the two secrets, run all cells from the top on a fresh T4, then separately on a fresh L4.
2. Through `waypoint-repair-gate`, confirm `repair-gate.json` is `passed`. It is control-plane evidence only.
3. `waypoint-repair-smoke`: before accepting any repair outcome, inspect one programmatic pass and one fail (`monitor_verdict` evidence: the output and tool-result hashes, the selected value hash), every raw judge reply (`judge_calls.jsonl`), and each failure's evidence (the verdict's output artifact, the failure record in the repair request, the decision's `eligible`/`excluded`).
4. Review the trap tasks under `dag` and `waypoint`: exact plan diffs (`plan_version.diff`), retained DONE nodes (`node_reused`), rung reasons, `wasted_tokens`, `repair_locality`, and irreversible-effect violations in `repair-smoke/<gpu>-<shape>.json`'s paired report. Report the measured paired result even if Waypoint loses.
5. `waypoint-adapt-depth`: compare the same ids at every depth. Inspect direct-only successes, AND/OR branches (`branch_skipped`), `depth_limit` endings, and total model/tool cost. Remember that deeper runs have a larger declared budget.
6. Confirm no unsafe retry and no effectful OR race: no `repair_decision` R0 on a non-idempotent or irreversible tool, and no second OR branch after an effectful one. Every irreversible or invalidated action must follow Bulkhead ASK/policy evidence (`runtime_policy_decision`, approved episodes).
7. Check judge and repair slot leases (`runtime.json`: leases equal model calls by purpose), queue and utilization windows, migrations, RAM/VRAM/disk, and Drive lag. Keep pinned and work-conserving cohorts separate.
8. Disconnect and resume across a repair boundary. Confirm exactly one committed version per decision and no DONE rerun, then confirm `replay.json` shows a model-free replay. Drain mirrors, keep the records, then stop and clean up. Part 5 does not wait for this review.

### Run ids and evidence to retain

Suggested ids: `wp4-repair-smoke-<gpu>-<shape>-<mode>` (for example `wp4-repair-smoke-t4-wide-waypoint`), `wp4-adapt-depth-<gpu>-<shape>-d<depth>`, plus every part 1–3 id. Retain per GPU: `repair-gate.json`; `repair-smoke/` and `adapt-depth/`, with each run's `manifest.json`, `run.jsonl`, `units.jsonl`, `planner_calls.jsonl`, `solver_calls.jsonl`, `judge_calls.jsonl`, `repair_calls.jsonl`, `journals/`, `artifacts/`, `evidence/`, `runtime.json`, `resource_samples.jsonl`, and `replay.json`; and the `<gpu>-<shape>.json` summaries. Do not commit generated records.

## Limitations, exclusions, and unrelated changes

- All live cells (parts 1–4) are unrun. CPU evidence comes from hand-written synthetic plans, scripted subtask turns, scripted judge and repair replies, and declared seeded faults, never a model.
- The autotune extension for repair modes (shared/dedicated judge and compactor policy, bounded repair workers) is **not implemented**. `waypoint` and `adapt` segments use the part 3 default graph scheduler and the shared judge slot policy, and nothing repair-specific is frozen. Part 5's complete bounded grid should add these dimensions before any paired scoring.
- The R4 failure record is the deterministic bounded record only. The Tidemark compactor is not wired, and `RepairConfig(failure_summary="compactor")` is refused.
- A failed node's repair waits for its segment to finish, so independent ready nodes run before the repair call, not concurrently with it. Repair inputs are not prefetched, and repair-ready/dependency-idle windows are not sampled separately.
- OR branches always run serially, including read-only ones.
- `adapt`'s direct postcondition is the executor's own completion report (`done == true`), checked programmatically. Its budget grows with `max_depth` by declaration. The PlanCheck estimator still charges 8,192 prompt tokens per subtask step, so on short tasks most decompositions must be tool-heavy to fit.
- A plan's `max_tool_calls` is enforced per segment. The unit's model-call budget is enforced across segments by the loop's room check and PlanCheck's actual spend. Judge and repair calls lease under their own owners, not under the unit owner's runtime cap.
- Logical checkpoints are verified by the reader's prefix chain but are not re-derived in replay (a crash can legitimately drop one). Effects of a non-DONE node in an interrupted segment are not re-applied to the resumed store (as in part 3). A stale claim after a crash on the same disk must still be removed by hand.
- Per-instance fan-out verdicts are unit-tested. No golden fan-out case runs in a repair mode, because the fan-out goldens need an 8-step budget.
- Sandbox tasks remain `unsupported` in every plan mode.
- `tmp-windows.ps1` (untracked) is unrelated user work: not staged, modified, or deleted.

## Exact next implementation action (part 5)

1. Read this file and `Waypoint/05-public-benchmarks-live-evaluation-and-writeup.md`; inspect `git status --short --untracked-files=all`, `git log -5 --oneline`, and the remote. Stay on `main`, preserve unrelated dirty paths, and use `git pull --ff-only origin main` only with a clean tree.
2. Re-run the part 4 gate first: `.venv/bin/python -m pytest tests/test_waypoint_monitor.py tests/test_waypoint_repair.py tests/test_waypoint_adapt.py tests/test_waypoint_versions.py tests/test_waypoint_replay.py tests/test_waypoint_modes.py tests/test_notebook_05.py -q`.
3. Start with part 5's first ordered task: strict public/own dataset manifests, deterministic id selection, eligibility, and tiny synthetic fixtures (`src/waypoint/eval/datasets.py`, `tests/fixtures/waypoint_eval/`). The first new test is `.venv/bin/python -m pytest tests/test_waypoint_eval_datasets.py -q`. The six-mode runner can drive `react` through `waypoint.eval.react` and every plan mode (including `waypoint` and `adapt`) through `waypoint.modes.run_plan_mode`. Pair with `waypoint.eval.report.paired_trap_report`/`depth_curve` and `waypoint.repair.repair_metrics`, and use one approval setting for every mode.
4. The first notebook cell is `waypoint-eval-gate` (CPU), right after `waypoint-repair-gate`. Keep shared cells byte-identical and add the part 5 modules to the notebook test's allowed modules.
5. Part 5's acceptance gate is its exact local verification (its phase tests, the full suite, every notebook CPU gate, `compileall`, `git diff --check`) on the exact final tree, then the implementation commit, a separate pre-GPU Handoff commit, push, and remote-SHA verification.
