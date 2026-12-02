# Waypoint Handoff

Canonical operational state for a fresh Waypoint session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, the next numbered plan, Git status, and recent history before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending` for part 3 (and still for parts 1 and 2). Independent live T4/L4 review of parts 1 to 3 is pending; it does **not** block part 4.
- **Current phase:** part 3 ([execution modes, streaming intake, node contexts, DAG scheduling](03-execution-modes-and-dag-scheduler.md)) implemented and CPU-verified. Next unfinished implementation: [part 4](04-postconditions-repair-and-adaptive-decomposition.md), postconditions, the R0–R5 repair ladder, immutable plan versions, `adapt`, and full `waypoint`.
- **Base commit:** `5ae65c600397c25773dac01384b24810dbd91edb` (`Record Steadyhand Colab T4 run outputs and normalize Bulkhead notebook metadata.`; `main` and `origin/main` matched before implementation).
- **Implementation commit:** `a15c56a6cd9fac59c4e4acaada7a7810e0ee9e44` (`Waypoint: implement part 3 DAG execution modes`).
- **Follow-up fix commit:** `09d126acf49b4cac95cec7e7c4c9cc78097590fd` (`Clear stale saved outputs from the Toolsmith and Steadyhand notebooks`), requested after the part 3 publication; it changes only saved notebook outputs.
- **Previous Waypoint Handoff commit:** `15b4065d1c53e555f7dd97aa0bef2783caa0eba6` (`Waypoint: hand off part 2 for GPU acceptance`). **This Handoff commit:** the commit that last touched this file; find it with `git log -1 -- Waypoint/Handoff.md`.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch.
- **Written (UTC):** 2026-12-02T06:40:46Z.
- **Updated (UTC):** 2026-12-02T10:21:38Z (records the follow-up fix; the part 3 implementation and its verification are unchanged).
- **Live evidence:** no Waypoint T4/L4 session has run (no part 1, 2, or 3 live cell). No model accuracy, first-plan rate, latency, throughput, fan-out speedup, utilization, cache, or cost result exists or is claimed.

## Delivered in part 3

### Paths

```text
src/waypoint/artifacts.py       # content-addressed run artifacts (ArtifactStore/ArtifactView/ArtifactHandle), redaction, verified reads
src/waypoint/refs.py            # RFC 6901 runtime selection, source/target schema validation, fan-out instances, byte bounds
src/waypoint/security.py        # NodeTrust propagation, reauthorize() (PolicyEngine with substituted args), plan-level approve_plan()
src/waypoint/streaming.py       # NodeStreamExtractor, StreamingIntake (provisional only), StreamingPlannerModel
src/waypoint/context.py         # node charter, InputsTooLarge, PlanSnapshot, PlanRecitation hook, NodeContextFactory
src/waypoint/scheduler.py       # GraphScheduler state machine, ResourceTable, ToolLimits, NodePool, critical_path
src/waypoint/execution.py       # GraphExecution, ToolCallClient, EpisodeRunner, NodeResult, Finalizer, RecordedSolver, ScriptedNodeAgent
src/waypoint/modes.py           # ModeConfig/mode_config, eligibility, build_plan_run_manifest, run_plan_mode, scoring, resume
src/waypoint/journal.py         # + node_parsed, execution_started ... execution_finished (version stays 1)
src/waypoint/replay.py          # + rederive_plan_unit, replay_plan_run, ReplayEpisodeRunner; replay_run dispatches plan modes
src/waypoint/runtime.py         # + phase-shared node_pool, tool_limits, note_graph, graph_counts via ResourceSampler.add_counts
src/waypoint/planner.py         # + optional PlannerConfig.style (dag default, linear, tool_only); dag hashes unchanged
src/waypoint/eval/tuning.py     # + execution_dimension, evaluate_execution_candidate, tune_execution, ExecutionFrozen
src/waypoint/eval/report.py     # + execution_rows, scheduler_report, write_scheduler_report
src/waypoint/types.py, __init__.py  # plan modes marked implemented; package docstring
src/steadyhand/security.py      # optional SecurityConfig.initial_taint (serialized only when untrusted)
src/tidemark/assembler.py       # optional PrefixStableSession(recitation_hook=...), never part of identity
tests/fixtures/waypoint/execution/cases.json  # 9 golden synthetic plans + scripted subtask turns + solver answers
tests/test_waypoint_{security,streaming,scheduler,context,modes}.py (new), test_waypoint_replay.py (+ execution replay),
tests/test_tidemark_assembler.py, tests/test_steadyhand_security.py (+ default compatibility), tests/test_notebook_05.py,
tests/waypoint_support.py; notebooks/05_waypoint.ipynb; README.md; Waypoint/Handoff.md
```

No dependency was added. Outside `src/waypoint/`, the only source changes are the two optional hooks above; with their defaults every legacy episode id, security hash, golden journal, render, and PrefixLint result is byte-identical (tested). Golden child journals and node artifacts are generated deterministically by the tests from the committed plans and replayed; generated artifacts never enter Git.

### Interfaces and invariants

- **One execution route.** Every node instance is an ordinary claimed Steadyhand child episode under Bulkhead in `<run>/journals/`. A tool-only node uses `ToolCallClient` (profile `waypoint-tool-node`, never a model, never a slot lease): one turn with the resolved call, then one text turn, so the call goes through validate → guard → authorize → fault → handler with `typed_hint` recovery and journals. A subtask runs the real loop with a `Purpose.NODE_AGENT` lease (owner `<unit>/<instance>`, released at instance end), a registry holding only reviewed reads (writes added for a `write` subtask; never `issue_refund`/`cancel_order`), and the node charter. Children share the unit's store; run labels are `waypoint/<unit>/a<attempt>/<plan sha16>/<instance>`.
- **Refs (`waypoint.refs`).** Resolved at dispatch from immutable DONE artifacts read back with hash checks. Reasons: `not_done missing out_of_range wrong_type source_schema target_schema fanout_exceeded too_large bad_literal unsupported_type` (journaled as node `failed` with `ref_resolution_failed:<reason>`, before any handler). Fan-out instances are `<node>.<index>`; zero items is an explicit DONE with `completion_rule: zero_instances` and empty output arrays. `arguments_sha256 = canonical_hash(arguments)` equals the child gate's `decode_for_policy` hash. Defaults: 1 MiB resolved bytes, `TaskBudget.max_fanout` (8).
- **Runtime authorization and trust (`waypoint.security`).** Every tool instance is decided again (`via="policy"`, `episode_id="waypoint-runtime"`) with complete arguments and actual input trust; `changed` is true for a deferred/different preflight. DENY → node `failed` (`policy_denied`) before any child; ASK under `deny_all` → `escalated` (`permission_required`) before any child; ASK under `scripted` → the child asks, `resolve_approvals` decides that exact request, and `run_approved_episode` runs one single-use grant (grant lifetime starts at the parent's last record, so a resume rebuilds the same approved episode id). Trust: inputs untrusted if the run starts so or any consumed ref source is; outputs untrusted for untrusted inputs, an untrusted/missing `output_trust`, every subtask, or child evidence. Untrusted children start with `SecurityConfig.initial_taint = UNTRUSTED` (source `initial_taint` at seq 0; `episode_started.bulkhead.initial_taint`).
- **Plan-level approval.** Part 2 ends a plan with a known ASK as `permission_required`. In a plan mode, `approve_plan` asks the declared approver about every known ASK (exact preflight request; an ASK over deferred arguments is `deferred_to_runtime`). All approved/deferred → the checked plan executes with `execution_started.approval` and its canonical `plan`; `deny_all` declines everything (the unit ends `permission_required`, nothing runs). Approvals are declared in the manifest (`task_policy.approvals`, `approval_mode: scripted`); nothing is auto-approved.
- **Streaming (`waypoint.streaming`).** Node extraction is boundary-independent (every split tested) with ceilings 16 KiB per node and 64 KiB total; errors `stream_syntax stream_truncated stream_too_large stream_missing_terminal` are separate from Toolsmith's final validation. Provisional nodes are journaled as `node_parsed` (always `provisional: true`) inside the open planning and are promoted only after `plan_committed` (identical nodes only) or discarded; replay re-extracts them from the recorded candidate.
- **Scheduler (`waypoint.scheduler`).** States `blocked provisional ready running done failed did_not_fit infrastructure escalated skipped`; FIFO by ready sequence then instance index; reads share the `environment` gate, writes/irreversible calls (and writing subtasks) hold it exclusively plus the reviewed key computed from real arguments (the model label is only checked); per-tool ceilings from `TOOL_CONTRACTS` (`run_python`/`run_shell` concurrency 1); aging stops younger dispatch after `max_overtakes` (8); past the wall deadline nothing starts and unfinished nodes end `skipped`/`wall_budget_exhausted`; a failed dispatch returns its locks and worker. One `NodePool` per phase (`WaypointRuntime.node_pool`, size `node_workers`, default the scheduler's workers). Critical path is reported, never used for ordering.
- **Results and the finalizer.** `NodeResult` (`NODE_RESULT_VERSION = 1`): `completion_rule` is `execution_completion` (weaker than a monitor pass; `monitor_ref` null until part 4). The finalizer (`solver-v1.0`, prompt sha256 `9ad624fa…b8d5`) is one tool-free, slot-leased (`Purpose.SOLVER`) grammar call over DONE outputs (24 KiB inline, else handles) answering `{answer, citations}` with citations restricted to node ids; statuses `answered solver_evidence_missing solver_citation_invalid solver_output_invalid solver_unavailable solver_budget_exhausted`; it is not called when any node is not DONE.
- **Modes (`waypoint.modes`).** `plan_solve` (planner style `linear`, prompt `68a97dab…5458`; chain required → else `ineligible:plan_solve_not_linear`; `max_parallel = 1`), `rewoo` (style `tool_only`, prompt `0fc90006…2037`; any subtask → `ineligible:rewoo_subtask`), `dag` (style `dag`, part 2 prompt `c45ec415…035` unchanged). `EXECUTION_CONFIG_VERSION = 1`; default mode config hashes: plan_solve `73072727…c606`, rewoo `32701b64…d749`, dag `35bc8a29…2a`. Variants are `clean` only; sandbox tasks are `unsupported` (`plan_mode_sandbox_workspace_pending`). Scoring mirrors ReAct (store gold, expected tools from child journals, an allowed ending; impossible tasks also accept a permission/policy stop).
- **Records.** Run dir: `manifest.json`, `run.jsonl`, `units.jsonl`, `checkpoint.json`, `planner_calls.jsonl`, `solver_calls.jsonl`, `journals/`, `artifacts/<sha[:2]>/<sha>.json`, `evidence/<unit>.json`, `claims/`. The fsynced `node_finished` record (with its embedded semantic result) plus its artifact is the per-node checkpoint. Journal events are listed in `waypoint/journal.py`; the reader enforces dependency order, never-overlapping exclusive locks, released locks before `node_finished`, and closed executions before `unit_finished`.
- **Resume and replay.** A unit interrupted mid-execution reuses its committed (or recorded approved) plan and its DONE nodes (`node_reused`; their children are replayed onto a fresh store, never re-run); an unfinished child follows Steadyhand claim/resume; an unfinished irreversible child is `unknown_effect` (never repeated). `replay_run` on a plan-mode run re-derives every unit with `RecordedPlanner`/`RecordedSolver` and Steadyhand `replay_episode` per child (approval decisions re-asked of the declared approver), comparing every execution event per node/instance; it starts no model, episode, process, socket, or sandbox. Node-context runs need `replay_run(..., context_factory=...)`.

## CPU verification on the exact implementation tree

```bash
.venv/bin/python -m pytest tests/test_waypoint_modes.py tests/test_waypoint_scheduler.py \
  tests/test_waypoint_streaming.py tests/test_waypoint_context.py tests/test_waypoint_security.py \
  tests/test_waypoint_replay.py tests/test_tidemark_assembler.py tests/test_steadyhand_security.py \
  tests/test_notebook_05.py
# 174 passed in 77.8s (no skips on this host)
.venv/bin/python -m pytest
# 2769 passed, 54 skipped, 2 failed in 1012.2s: tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs
#   and tests/test_notebook_02.py::test_the_cells_are_valid_ordered_and_have_no_outputs (both pre-existing; see below)
.venv/bin/python -m compileall -q src tests   # passed
git diff --check                               # passed (new files checked with intent-to-add)
```

Both failures were pre-existing and unrelated to part 3: both reproduced identically on an untouched worktree of the base commit `5ae65c6`, and part 3 touched neither notebook nor its test. `notebooks/01_toolsmith.ipynb` held a saved error output (the `day10-maskbench` cell's failed run, `CommandFailed ... exit -14`; the failure recorded by the part 1 and part 2 Handoffs), and `notebooks/02_steadyhand.ipynb` held the Colab T4 run outputs recorded in `5ae65c6` (including a failed `steadyhand-sweep` cell), which its structural test requires to be empty.

**Resolved after publication (at the user's request) by `09d126a`:** the `day10-maskbench` output was cleared from notebook 01 (its other, non-error outputs remain, as its test allows) and every output and execution count was cleared from notebook 02. Cell sources, ids, and metadata are byte-identical (checked against the previous commit), and the cleared outputs remain in Git history (`git show 7b4c748:notebooks/01_toolsmith.ipynb`, `git show 5ae65c6:notebooks/02_steadyhand.ipynb`). On that tree:

```bash
.venv/bin/python -m pytest tests/test_notebook_01.py tests/test_notebook_02.py tests/test_notebook_03.py \
  tests/test_notebook_04.py tests/test_notebook_05.py
# 99 passed in 344.5s
```

Those five files are the only readers of the two notebooks, and nothing else changed since the full-suite run above, so the full suite has no known failure. The 54 skips are the existing environment-gated AgentDojo and Bulkhead integration tests. Every part 1 and part 2 Waypoint suite (`test_waypoint_planir`, `_planner`, `_check`, `_preflight`, `_tasks`, `_react`, `_runtime`, `_replay`) and `test_api.py` pass unchanged.

The notebook CPU gates ran for real inside `tests/test_notebook_05.py`: `waypoint-cpu-gate`, `waypoint-baseline-gate`, `waypoint-plan-gate`, and the new `waypoint-execution-gate` (every two-chunk split of a golden plan, separate stream errors, ordered/empty/bounded fan-out, all three modes on golden plans with streaming intake and a node-scoped Tidemark session in `dag`, the exact approval path for a refund and a cancel, `deny_all` running nothing, `plan_solve` chain/ineligible, `rewoo` tool workers/`ineligible:rewoo_subtask`, never-overlapping exclusive locks, untrusted dependency trust, a simulated crash whose resume reuses DONE nodes, citing answers, and replay of every run with model calls and live episodes refused). The live cells (`waypoint-dag-smoke`, the autotune execution pass, `waypoint-scheduler-report`) ran end to end against fakes. All of this is control-plane evidence on hand-written synthetic plans, not model or hardware results.

## Pending T4/L4 evidence

Nothing below has run. On separate fresh Colab T4 and L4 sessions: everything pending from parts 1 and 2, plus `waypoint-dag-smoke` (streamed candidates, final validation, PlanCheck/preflight, zero node starts before `plan_committed`/approval, the same tiny ids in all three modes, outputs and citations, node-scoped contexts), the per-mode execution autotune records, read overlap and write/irreversible serialization on fan-out tasks, measured wall time versus the measured critical path within one frozen cohort, slot/queue/RAM/VRAM/disk/Drive-lag evidence, and Drive resume plus model-free replay of the smoke runs.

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
13. `waypoint-execution-gate` (new, CPU)
14. `waypoint-live-notes`
15. `waypoint-capacity-probe`
16. `waypoint-tokenizer-probe`
17. `waypoint-planner-probe` (live)
18. `waypoint-dag-smoke` (new, live)
19. `waypoint-autotune` (now ends with the per-mode graph-execution pass)
20. `waypoint-react-baseline`
21. `waypoint-baseline-report`
22. `waypoint-scheduler-report` (new)
23. `steadyhand-server-stop` (shared)
24. `cleanup` (shared)

Setup cells still match `01_toolsmith.ipynb` and the runtime/stop/cleanup cells `02_steadyhand.ipynb` byte for byte. Cells import only part 1–3 Waypoint modules.

## Model, serving, capacity, and scheduler settings

- **Model:** `QWEN3_PROFILE` (`Qwen/Qwen3-8B`, native Qwen3 protocol), GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`; revision, GGUF sha256, tokenizer, and chat-template hash come from `waypoint-tokenizer-probe` (`WAYPOINT_MODEL`), which the plan-mode manifests record.
- **llama.cpp:** shared `b5401`; capabilities in `WAYPOINT_CAPABILITIES`.
- **Settings (environment):** parts 1–2 settings unchanged (`WAYPOINT_PHASE`, `WAYPOINT_AFFINITY`, `WAYPOINT_MAX_TOKENS` 512, `WAYPOINT_RUN_ID`, `WAYPOINT_LOCAL`, `WAYPOINT_SANDBOX`, `WAYPOINT_AUTOTUNE_CANDIDATES` 6, `WAYPOINT_AUTOTUNE_PER_SHAPE` 2 (also the execution pass's per-shape count), `WAYPOINT_SERVER_LOG`, `WAYPOINT_PROBE_TASKS`); new `WAYPOINT_SMOKE_TASKS` (default `wp_lin_status_01,wp_fan_open_tickets_01,wp_trap_shipped_cancel_01`) and `WAYPOINT_NODE_CONTEXT` (default `1`: subtasks get a fresh prefix-stable session on the parity-checked tokenizer and real template).
- **Plan modes:** planner `PlannerConfig` defaults with the mode's style (dag smoke streams); finalizer `FinalizerConfig(max_tokens=512, temperature=0, seed=0, max_evidence_bytes=24576)`; approvals `deny_all` (no scripted approvals in the smoke, so plans needing `issue_refund`/`cancel_order` end `permission_required` with nothing run); task budget `TaskBudget.for_steps(task.max_steps, max_tokens=WAYPOINT_MAX_TOKENS)`; node input budget 16 KiB; resolved bytes 1 MiB.
- **Capacity / scheduler:** unchanged server fitting (T4 wide 2×16,384 / L4 wide 4×16,384 starting estimates; slots shrink before context; `did_not_fit` otherwise). Every planner, subtask, and solver call holds an agent slot; tool-only nodes hold none. The node pool and per-graph parallelism are frozen per scored mode in `autotune/<shape>-<affinity>-<mode>-execution-frozen.json` (candidates `(workers, 4)`, `(workers, 2)`, `(agent_slots, 2)`; `plan_solve` always `(workers, 1)`), measured without node contexts.

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull this exact `main` into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, logs, or records.
3. Active state is local SSD under `/content/waypoint/`; durable records are `MyDrive/toolsmith/records/<gpu>/waypoint/` with the part 1–2 folders plus `execution-gate.json`, `dag-smoke/<run_id>/` (one per mode), `dag-smoke/<gpu>-<shape>.json`, `autotune/<shape>-<affinity>-<mode>-execution-frozen.json`, and `report/<shape>/scheduler/scheduler.{md,json}`. Never mix T4 and L4 folders.
4. After a disconnect, rerun from the top. `waypoint-dag-smoke` restores each mode's run from Drive when the local copy is missing; completed units are verified and kept (never re-planned or re-executed); an interrupted unit resumes from its committed plan and DONE nodes. `waypoint-autotune` reuses every frozen record whose base and planner hashes match. Claim files are never mirrored, so a restored run has no stale claim.
5. The smoke copies each run to Drive and requires `verify_mirror(...)['durable']`. Then run `steadyhand-server-stop` and `cleanup`.

Manual restore into a fresh folder (never over active state), then replay:

```bash
mkdir -p /content/waypoint/dag-smoke
cp -a /content/drive/MyDrive/toolsmith/records/t4/waypoint/dag-smoke/wp3-dag-smoke-t4-wide-dag /content/waypoint/dag-smoke/
```

```python
# In the notebook after waypoint-tokenizer-probe and waypoint-dag-smoke definitions (node contexts need their factory):
from waypoint.replay import replay_run
print(replay_run('/content/waypoint/dag-smoke/wp3-dag-smoke-t4-wide-dag', WAYPOINT_SUITE,
                 context_factory=waypoint_smoke_context).as_dict())
```

## Independent user T4/L4 review checklist

1. Pull this Handoff commit, set the two secrets, run all cells from the top on a fresh T4, then separately on a fresh L4.
2. Through `waypoint-execution-gate`: confirm `execution-gate.json` is `passed` (control-plane only).
3. `waypoint-dag-smoke`: for each mode's `dag-smoke/<run_id>/`, read `planner_calls.jsonl` (raw candidates), the `node_parsed` records (dag only; provisional), `plan_checked`/`policy_preflight`, and confirm `barrier_ok` (no `node_started` before its `execution_started`, which the journal reader only allows after `plan_committed` or a recorded approval) and zero tool calls before that point. Check `execution_started.approval` is null unless a plan-level approval was declared.
4. Compare the same tiny ids across `plan_solve`, `rewoo`, and `dag`: task inputs, tools (child journals), call purposes (`units.jsonl` `purposes`; tool-only nodes add none), outputs (`artifacts/`), solver citations (`solver_calls.jsonl`), and the intended manifest differences (`mode`, `plan_ir`, `prompt`, `scheduler` only).
5. On fan-out units, confirm reads overlap (`node_started` before other reads' `node_finished`; `resource_acquired` `environment`/`shared`) and writes/irreversible calls never overlap (exclusive keys). Inspect `runtime_policy_decision` (`changed`, `taint_before`) and rate-limited tools.
6. In `waypoint-scheduler-report`, compare wall time with the measured critical path only within one frozen GPU/shape/scheduler cohort; never use the brief's external speedups as local results.
7. Check slot leases equal model calls by purpose (`runtime.json`), queues/utilization (`resource_samples.jsonl`: `nodes_ready`, `nodes_running`, `node_workers_busy`), migrations, RAM/VRAM/disk, and Drive lag. Keep pinned and work-conserving runs separate.
8. Disconnect, rerun from the top, and confirm DONE artifacts are reused and `replay.json` shows a model-free replay. Drain mirrors, keep the records, then stop and clean up. Part 4 does not wait for this review.

### Run ids and evidence to retain

Suggested ids: `wp3-dag-smoke-<gpu>-<shape>-<mode>` (for example `wp3-dag-smoke-t4-wide-dag`), the execution autotune folders `autotune/<shape>-<affinity>/execution-<mode>-<index>-w<workers>-p<parallel>/`, plus every part 1–2 id. Retain per GPU: `execution-gate.json`, `dag-smoke/` (manifests, `run.jsonl`, `units.jsonl`, `planner_calls.jsonl`, `solver_calls.jsonl`, `journals/`, `artifacts/`, `evidence/`, `runtime.json`, `resource_samples.jsonl`, `replay.json`), `dag-smoke/<gpu>-<shape>.json`, all `autotune/*-frozen.json`, and `report/<shape>/scheduler/`. Do not commit generated records.

## Limitations, exclusions, and unrelated changes

- All live cells (parts 1–3) are unrun. CPU evidence comes from hand-written synthetic plans, scripted subtask turns, and scripted solver answers, never a model.
- Part 2's budget estimator charges a subtask `subtask_max_steps × 8192` prompt tokens plus its tool calls, so on a 5-step task a plan with any subtask (or a subtask plus a fan-out) exceeds `TaskBudget.for_steps(5)` once the planner has spent tokens; the golden subtask cases use a 6-step task, and the fan-out golden case is resolved directly with an 8-step budget. A live planner will mostly produce tool-only plans on short tasks; part 4/5 should revisit the estimator or the budgets.
- Irreversible store tools always ASK in plan modes (`ask_tools`), while part 1's ReAct policy runs them freely; under the smoke's `deny_all`, refund/cancel tasks end `permission_required` in every plan mode. A paired comparison (part 5) must use one approval setting for every mode.
- Sandbox tasks are `unsupported` in plan modes (each child episode would get its own disposable workspace); fault variants are not scheduled in plan modes (`clean` only).
- Large dependency inputs are inlined up to the 16 KiB node input budget and otherwise end `did_not_fit`; materializing them into a consumer's Tidemark blob namespace is not implemented. Subtask escalations are not retried through an approval (only tool-only nodes take the approval path). `dag` declares no end replan; critical-path-first dispatch is not implemented (stretch).
- An exception inside a node worker thread (including a `KeyboardInterrupt` there) is recorded as an `infrastructure` instance; only a crash of the scheduler/unit thread or the process leaves a resumable partial execution. A stale unit claim after a crash on the same disk must be removed by hand before resuming (as in part 1); Drive restores carry no claims.
- The per-node checkpoint is the fsynced `node_finished` record plus its artifact on local SSD; Drive copies are made per mode run (the smoke mirrors each run after it finishes and requires `verify_mirror(...)['durable']`), not after every node.
- The execution autotune measures graph controls without node contexts (replay stays on the CPU pool); the smoke exercises node contexts.
- `tmp-windows.ps1` (untracked) is unrelated user work: not staged, modified, or deleted.
- No known test failure remains: the two pre-existing notebook failures were fixed by `09d126a` (see *CPU verification*). Committing Colab run outputs breaks them again: `tests/test_notebook_02.py` (like `test_notebook_05.py`) allows no saved outputs and `tests/test_notebook_01.py` allows no saved errors, so keep run evidence in the Drive records instead of committed notebooks.

## Exact next implementation action (part 4)

1. Read this file and `Waypoint/04-postconditions-repair-and-adaptive-decomposition.md`; inspect `git status --short --untracked-files=all`, `git log -5 --oneline`, and the remote. Stay on `main`; preserve unrelated dirty paths; `git pull --ff-only origin main` only with a clean tree.
2. Re-run the part 3 gate first: `.venv/bin/python -m pytest tests/test_waypoint_modes.py tests/test_waypoint_replay.py tests/test_notebook_05.py -q`.
3. Start with part 4's first ordered task: programmatic monitors, strict verdict/evidence formats, the structured judge, and labeled monitor fixtures (`src/waypoint/monitor.py`, `judge.py`). Monitors evaluate a node's declared `Postcondition` on its DONE output artifact (`GraphExecution.finish`/`NodeResult`; set `monitor_ref`, and keep `completion_rule: execution_completion` only where no postcondition applies); the irreversible gate then also waits for upstream postconditions. The first new test is `.venv/bin/python -m pytest tests/test_waypoint_monitor.py -q`. Plan versions extend `plan_committed.parent_sha256`; DONE reuse can build on `node_reused`/`collect_done`.
4. Keep `react`, `plan_solve`, `rewoo`, and `dag` unchanged; `adapt` and `waypoint` are new modes with their own manifests (no silent monitor/repair in part 3 modes). The first notebook cell is `waypoint-repair-gate` (CPU) right after `waypoint-execution-gate`; keep shared cells byte-identical.
5. Part 4's acceptance gate: its exact local verification (its phase tests, full suite, every notebook CPU gate, `compileall`, `git diff --check`) on the exact final tree, then the implementation commit, a separate pre-GPU Handoff commit, push, and remote-SHA verification.
