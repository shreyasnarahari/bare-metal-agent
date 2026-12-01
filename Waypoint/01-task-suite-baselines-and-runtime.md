# Part 1 — Task suite, ReAct baseline, and runtime contract

**Track:** [Waypoint, Day 5 of 10 (Nov 11, 2026)](https://agent-track-day-5-of-10-nov-11-2026-z3xi.pages.grok.bot/)
**Milestone / effort:** brief evening 1, within the brief's 9–14-evening project scope; no implementation or live-runtime estimate is a local result
**Package:** `src/waypoint/`, a sibling of Toolsmith, Steadyhand, Bulkhead, and Tidemark
**Depends on:** the existing four packages; no earlier Waypoint part
**Produces:** the shaped own-task suite, a resumable ReAct baseline, a strict run record/replay contract, and hardware-adaptive serving/scheduling primitives used by every later part

This is part 1 of 5. Implement in order. A brief target, paper figure, capacity candidate, or utilization target is never a local result.

| Part | File | Deliverable |
|---|---|---|
| 1 | `01-task-suite-baselines-and-runtime.md` | Own-task suite, ReAct baseline, run journal/manifest, T4/L4 runtime and telemetry |
| 2 | `02-planir-grammar-and-static-checking.md` | Typed PlanIR DAG, constrained planner, PlanCheck diagnostics, whole-plan Bulkhead preflight |
| 3 | `03-execution-modes-and-dag-scheduler.md` | `plan_solve`, `rewoo`, `dag`, streaming plan intake, scoped node contexts, effect-aware execution |
| 4 | `04-postconditions-repair-and-adaptive-decomposition.md` | Monitors, R0–R5 repair, immutable plan versions, `adapt`, full `waypoint` mode |
| 5 | `05-public-benchmarks-live-evaluation-and-writeup.md` | Six-mode paired matrix, TextCraft/TravelPlanner/WorfBench adapters, frozen live runs, record-only report |

`Waypoint/Handoff.md` is operational state, not a sixth plan part.

## Outcome and scope

Measure the existing step-wise agent before adding planning. The baseline is the existing Steadyhand loop with native Toolsmith calls, not a reimplementation of ReAct. Produce a baseline CSV of task success, steps, model calls, prompt/completion tokens, and wall time, grouped by task shape and fault variant. CPU runs use the existing scripted model and prove control-plane behavior only.

This part also establishes the rules that later graph execution cannot weaken: one run manifest, immutable unit identities, bounded model/CPU/I/O work, no silent context reduction, and replay without model calls or external effects. `src/waypoint/` does not exist at planning time and is not created by the planning scaffold.

## What already exists

| Repository path | Actual responsibility | Waypoint boundary |
|---|---|---|
| `src/steadyhand/loop.py` | `run_episode` validates native calls, guards repeats, authorizes through Bulkhead, runs recovery, and journals each episode | `react` calls this path unchanged; later parts use it per subtask, not as a global-history executor |
| `src/steadyhand/replay.py` | `run_claimed_episode`, `replay_episode`, `replay_many`, `ReplayClient`, claims, resume, and recorded backends | Reuse claims and exact replay. Recorded exec/network/memory results are served, not repeated |
| `src/steadyhand/eval/suite.py` | `Task`, `load_tasks`, `validate_tasks`, `ScriptedTaskModel`, `run_cpu_suite`, `run_sweep`, final-store scoring, retries | Reuse validation, scripted episodes, scoring patterns, and infrastructure accounting; do not rename these as Waypoint planners |
| `evaluation/data/steadyhand_tasks_v1.jsonl` and `steadyhand_store_v1.json` | Existing 60-task store suite and fixture | CPU starting-gate input and reference examples, not Waypoint's new shaped suite |
| `src/steadyhand/tools.py` | `build_registry()` returns ten frozen store tools with policies, result schemas, and security specs | Reuse the registry and hashes; adding Waypoint must not change defaults |
| `src/steadyhand/tools_exec.py` | Opt-in `run_python`/`run_shell`, `Effect.EXEC`, and sandbox-only execution | Sandbox tasks are opt-in. There is no existing `read_file`, `run_tests`, or `apply_patch` tool |
| `src/bulkhead/workspace.py` | `WorkRoot` and `Workspace.create(files=...)` seed private disposable workspaces | Synthetic file/test/SQLite fixtures use copied files, never host home/repository binds |
| `src/bulkhead/backends/base.py` | Immutable `ExecutionRequest`/`ExecutionOutcome`, `BackendIdentity`, and typed exec results | Preserve sandbox identity and audit evidence; never execute an exec handler in-process |
| `src/steadyhand/journal.py` and `manifest.py` | Contiguous strict JSONL, field-level mismatch, manifest identity, completed markers | Waypoint has a run-level journal linking child episode journals; legacy schemas remain unchanged when disabled |
| `src/toolsmith/api.py` | `ToolsmithService.chat`, structured output, native parsing/validation/repair, and `buffered_stream` | All live model calls stay here; no planner-specific tool protocol |
| `src/toolsmith/grammar.py` | `GBNFCompiler.compile_schema` for the supported closed-schema subset | Part 2 compiles PlanIR through this compiler; part 1's CPU gate compiles an existing tool schema |
| `src/toolsmith/evaluation/metrics.py` | `percentile`, `wilson_interval`, `paired_bootstrap`, `deterministic_subset` | Reuse metric primitives and preserve raw denominators |
| `src/toolsmith/artifacts.py` | Atomic copies, `MirroredFile`, and whole-line snapshots | Local SSD first; bounded background Drive copies; no generated artifacts in Git |
| `src/toolsmith/hardware.py` | `Hardware`, detection, vCPU/RAM/disk/VRAM/compute capability, per-GPU record root | This is the base detection API, not a GPU-name scheduling policy |
| `src/tidemark/runtime.py` | `HardwareEnvelope`, free RAM/VRAM, `LlamaCapabilities`, `ResourceBudget`, `ResourceSampler`, `GpuSampler` | Reuse detection, resource partitions, and ready-window telemetry |
| `src/tidemark/eval/serving.py` | `ModelSpec`, `QWEN3_8B`, `CapacityPlan`, `plan_capacity`, `fit_capacity`, and `total_context` | Reuse actual model-derived KV sizing and measured server fitting |
| `src/steadyhand/eval/serving.py` | `fit_server`, KV/flash ladder, OOM slot shrink, decode sanity | Remains the server probe; do not use its older 8K presets as Waypoint's final shape |
| `src/tidemark/scheduler.py` | `SlotPool`, `SlotLeasedClient`, `Scheduler`, bounded CPU/I/O priority pools and prefetch | One shared scheduler per phase; planner/solver/monitor calls lease slots too |
| `src/tidemark/recitation.py` | Typed `PlanItem` and bounded `RecitationState` | This is the only plan-status handoff; raw model thoughts are not accepted |
| `notebooks/01_toolsmith.ipynb` and `02_steadyhand.ipynb` | Canonical setup, secrets, installation, hardware, provisioning, stop, and cleanup cells | Shared sources remain byte-identical; Waypoint needs its own fitted server cell rather than the older fixed presets |
| `tests/test_notebook_01.py` through `test_notebook_04.py` | Notebook ID/order, AST, outputs, shared-cell, secrets, and executable CPU-gate tests | Add `tests/test_notebook_05.py` in this style |

## What this part adds

```text
src/waypoint/__init__.py                    # package version; no side effects on import
src/waypoint/types.py                       # Mode, RunSpec, UnitResult, outcome enums
src/waypoint/tasks.py                       # strict shaped-task loader and fixture validator
src/waypoint/journal.py                     # WaypointRunJournal; run/node event validation
src/waypoint/manifest.py                    # run identity, claims, checkpoint identity, mismatch errors
src/waypoint/replay.py                      # baseline replay now; recorded run artifacts later
src/waypoint/runtime.py                     # shared runtime, counters, RAM-bounded preparation
src/waypoint/eval/__init__.py
src/waypoint/eval/react.py                  # existing-loop adapter and resumable baseline runner
src/waypoint/eval/tuning.py                 # bounded correct-task throughput selection and frozen shape
src/waypoint/eval/report.py                 # baseline CSV/Markdown from records only
evaluation/data/waypoint_tasks_v1.jsonl      # 30–40 synthetic, reviewed multi-step tasks
evaluation/data/waypoint_fixtures_v1/        # bounded synthetic workspace/test/SQLite inputs
tests/fixtures/waypoint/                     # small golden ReAct and malformed-record fixtures
tests/test_waypoint_tasks.py
tests/test_waypoint_react.py
tests/test_waypoint_runtime.py
tests/test_waypoint_replay.py
tests/test_notebook_05.py                   # expanded as cells land
notebooks/05_waypoint.ipynb                  # add implemented gates/live cells; remove no placeholders implicitly
Waypoint/Handoff.md                          # rewritten after implementation, before the user's GPU run
README.md                                    # implemented CPU scope; live status still pending
```

No core dependency is added. Runtime and reports use the standard library plus already declared packages. Sandbox integration tests use the existing opt-in Bulkhead backends; lack of a proven backend is `unsupported`/`untested`, never host execution.

## Own-task data and scoring contract

Create 30–40 tasks labeled `linear`, `fan_out_fan_in`, `needs_discovery`, or `trap`. Include easy short linear controls where planning overhead should be visible, independent reads with a join, runtime-selected paths, and observations that invalidate an obvious plan. Include deterministic faults at known calls and negative controls where no write is appropriate.

Each strict JSONL row has:

```text
task_id, suite_version, shape, goal, environment, fixture_id,
possible, expected_tools, reference_steps, gold, evidence_labels,
fault_variants, seed, max_steps, tags
```

- `environment` is `store` or `sandbox`; `fixture_id` resolves only within the committed fixture index. Paths are workspace-relative and cannot escape it.
- `reference_steps` use actual registered tool names and arguments. Store gold uses the existing `store_diff`/`score_diff`; sandbox gold uses independently checked file bytes, test exit evidence, SQLite rows, or explicit absence of effects, never final prose.
- Exec fixtures run through `run_python`/`run_shell` and a proven Bulkhead backend. Python's standard-library `sqlite3` and `unittest` can provide the small DB/test fixtures; do not pretend dedicated file/test tools exist.
- `evidence_labels` name the observation/file/row that independently proves each gold condition. Trap tasks identify the invalidating observation and the forbidden now-stale action.
- The loader rejects duplicate ids, unknown tools/shapes, unreachable gold, invalid refs, secret-like payloads, non-finite numbers, unsafe paths, oversized fixtures, and impossible reference trajectories. Validate references by execution only in a fresh mock store or a proven disposable sandbox.

A unit is `(suite_hash, task_id, variant, mode, repeat, model_identity, run_configuration_hash)`. `task_success` is null for infrastructure-only outcomes. `did_not_fit`, `unsupported`, `ineligible`, `budget_exhausted`, `permission_required`, and `infrastructure_retries_exhausted` remain distinct outcomes with task/unit ids and reason codes.

## Run journal, manifest, checkpoint, and replay

Do not put multi-node state into an existing Steadyhand episode as if it were one model history. Waypoint owns a strict, contiguous `run.jsonl`; every subtask later gets its ordinary Steadyhand journal/manifest linked by episode id and journal hash.

`WAYPOINT_JOURNAL_VERSION = 1` and `WAYPOINT_MANIFEST_VERSION = 1` are independent of Steadyhand's `JOURNAL_VERSION`, which remains 1. The run manifest contains:

```text
run_id, suite/path/hash, selected task ids in order, mode, variants, repeats,
code versions, PlanIR/prompt/schema versions when applicable,
model repo/revision/GGUF sha256, tokenizer/template/protocol,
llama.cpp tag/capability probe, seed/temperature/max tokens,
registry schema/policy/security hashes, task policy and approval mode,
per-slot/total context, KV/cache/flash/batch settings,
complete frozen scheduler/CPU/I/O/prefetch configuration,
local artifact root, Drive record root slug, initial fixture hashes
```

The part 1 journal starts with `run_started`, links each `unit_started`, `unit_finished`, `episode_ref`, and ends with `run_finished`. Records carry deterministic request/config/result hashes and ids. Timings, queue depths, and resource samples are volatile evidence, not semantic replay fields. Secret values, authorization headers, environment dumps, raw reasoning, and unredacted private prompts are forbidden.

Write the local manifest before work and fsync/atomically update unit checkpoints. A completed unit requires a finished child journal, completed child manifest, result record, and replay verification. A torn JSONL tail is trimmed only under the existing recording rules; a changed manifest refuses resume rather than merging. Exclusive claim files stop duplicate workers.

Ordinary `replay_episode` continues to rebuild fresh in-memory stores and uses recorded execution/memory backends. Waypoint replay never starts llama-server, invokes a planner, spawns a sandbox/process, opens a socket, writes a persistent memory store, or repeats a tool-only external call. Later node outputs are read from hash-checked recorded artifacts. Timing/resource differences do not excuse semantic mismatches.

With Waypoint disabled or not installed, all existing episode ids, registry hashes, golden journals, manifests, and replay behavior are unchanged. There is no global auto-enable flag.

## T4/L4 capacity and serving contract

Use `toolsmith.hardware` for base detection, then `HardwareEnvelope.detect` for total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, and pinned llama.cpp capabilities. `LlamaCapabilities.from_help` documents flags; live probes establish `/slots` and explicit `id_slot` behavior. Do not branch to a final configuration on `HARDWARE.family`.

The primary comparison is **Qwen3-8B Q4_K_M**, through `QWEN3_8B` and `QWEN3_PROFILE`, using the existing shared GGUF/build provisioning. Qwen3.5-9B requires an explicit `QWEN35_PROFILE`, a separate `ModelSpec` read from its actual model configuration, and new fitting/tokenizer/protocol probes. It is never a silent substitute. The brief's optional Qwen3-14B planner is outside the core plan and may not coexist with the executor without a separate measured profile.

Starting candidates only:

| Candidate | Per-slot context | Agent slots | CPU/I/O starting policy |
|---|---:|---:|---|
| T4 wide | 16,384 | 2 | Small RAM-bounded shared CPU and I/O pools |
| L4 wide | 16,384 | 4 | Larger pools only within measured RAM/vCPU budgets |
| T4/L4 tall | 32,768 | Fewer slots after fitting | Preserve required per-node/task context |

Actual model layers, KV heads, head dimension, KV element bytes, GGUF size, runtime overhead, free VRAM, and measured probes decide the result. Keep the existing 1 GiB free-VRAM floor and measured RAM/disk reserves. Always record:

```text
total_context = per_slot_context * total_slots
```

Shrink agent slots before context. `CapacityPlan.with_fit` must continue to reject a changed per-slot context. If one slot cannot hold the required task, record `did_not_fit` with model/config/free-resource evidence. Never truncate the task, lower `max_tokens`, or relabel a reduced baseline as full history. A permitted scoped/memory pipeline may still run and is reported separately.

The shared `steadyhand-server` cell targets older 8K presets, so Waypoint adds a `waypoint-capacity-probe` server cell using `fit_capacity`/`fit_server`. The canonical `steadyhand-runtime`, `steadyhand-server-stop`, and `cleanup` cells remain byte-identical. The custom start/stop function exposes the name cleanup already calls.

## Useful CPU/GPU utilization and two-stage execution

Create one `WaypointRuntime` per scored or unscored phase. It owns the existing `Scheduler`, resource sampler, bounded preparation queue, and later the shared node-worker pool. It creates no process pool per task or per episode.

- Every planner, solver, node-agent, compactor, judge, and other model request holds a `SlotPool` lease for its whole upstream generation. New Waypoint purposes may use `kind="agent"` where the existing slot-kind enum has no dedicated value; the run journal records `purpose`. Compactor/judge calls retain their existing kinds.
- Episode/node workers may outnumber model slots for tools and CPU preparation, but may not issue unleased HTTP completions. Queue bounds include waiting calls, ready nodes, and prepared bytes.
- CPU-heavy schema checks, dataset conversion, fixture building, source checks, indexing, and report generation use the one shared resource-budgeted process pool. Do not nest it inside another process pool. `Scheduler.submit_cpu(..., priority=REQUIRED)` work for running tasks precedes `PREFETCH`.
- Bounded I/O threads handle local artifacts, journals, and atomic Drive copies. Active state is `/content/waypoint/`; Drive is `MyDrive/toolsmith/records/<gpu>/waypoint/`. Drive lag cannot block a model-ready worker. Required local reads still complete before the dependent call.
- Prefetch initial contexts, immutable fixtures, tokenization, and upcoming source/data checks under both item-depth and actual prepared-byte ceilings. An oversized item runs alone or is refused; it cannot bypass RAM limits. Keep large artifacts on local SSD and pass paths/hashes across process boundaries rather than duplicate payloads.
- Any embedding evaluator added later is CPU-resident and batched by default, with one model instance per shared service/process and capped Torch, tokenizer, and BLAS threads. No model copy per episode and no GPU embedding beside the GGUF without a separate probe.
- Overlap provisioning and Drive restores with CPU gates, source checks, fixture preparation, and indexing. Controlled fitting/timing probes run on a quiet allocation; do not mix a background build into a paired timing row.
- Use FIFO/arrival order within priority, bounded queues, cancellation at safe boundaries, and required-before-prefetch scheduling to prevent starvation. No busy loops or fabricated jobs.

Run two distinct stages:

1. **Bounded, unscored autotune:** fit capacity, then try a declared cap of slot/batch/thread/worker/scheduler/prefetch candidates on representative tasks. Rank by completed **correct**, replay-clean tasks per minute and whole-candidate wall time. Existing `tidemark.eval.live.run_grid` optimizes completed units; Waypoint must therefore use its own correct-task selector or a deliberate additive selection parameter, not mistake completion for correctness.
2. **Scored:** freeze the selected model, KV/cache, slot, batch, thread, worker, scheduler, affinity, and prefetch configuration in the manifest. A failed fit starts a new labeled segment. Never alter a resource setting during a paired comparison.

Use `pinned` for cache-pinned measurement and a separately named `work_conserving` throughput execution. Autotune/freeze each policy independently if both are run. Never combine cache evidence from one with latency/throughput from the other.

`ResourceSampler` plus Waypoint queue counters records CPU, per-process allocated CPU, GPU, RAM, VRAM, local disk, model/CPU/I/O/node queues, slot occupancy/migration/eviction, and Drive lag. Report:

```text
model-ready slot occupancy = busy slots / usable slots       # model-ready windows only
allocated-CPU utilization   = allocated nonidle CPU / capacity # CPU-ready windows only
ready-but-idle              = free capacity with ready work
correct tasks/minute        # raw correct count and whole-phase wall time beside it
```

The 95% median model-slot occupancy and 85% allocated-CPU utilization figures are tuning targets only. Missing them requires retained samples and a bottleneck explanation; no number is hardcoded as an outcome.

## Baseline runner and evidence formats

`waypoint.eval.react` wraps `run_claimed_episode` and `run_cpu_suite` rather than copying their loops. The live client is the existing slot-leased `SteadyhandClient`; CPU tests use `ScriptedTaskModel`. Derive model calls from `model_turn` records and cost from journals, not prose or client guesses.

Write:

```text
<run>/manifest.json
<run>/run.jsonl
<run>/units.jsonl
<run>/journals/<episode_id>.jsonl
<run>/journals/<episode_id>.manifest.json
<run>/resource_samples.jsonl
<run>/utilization.json
<run>/baseline.csv
<run>/report.md
```

`baseline.csv` includes run/unit/task ids, shape, variant, repeat, attempt, status/outcome, success or null, steps, model calls, prompt/completion tokens, whole-unit wall time, duplicate effects, error/reason code, frozen configuration hash, and journal/result hashes. The report reads records, shows raw numerators/denominators and Wilson intervals, and leaves unrun cells `untested`. CPU scripted counts are labeled control-plane evidence and never appear as live model accuracy or throughput.

## Notebook cells owned by this part

The scaffold starts with `introduction`, shared setup, `waypoint-plan`, `waypoint-runtime-notes`, `waypoint-settings`, shared `steadyhand-runtime`, `waypoint-cpu-gate`, `waypoint-live-notes`, `waypoint-live-status`, shared stop, and cleanup.

Part 1:

1. Expands `waypoint-cpu-gate` to validate `waypoint_tasks_v1` and run/replay a small new-suite sample while retaining the existing-component checks.
2. Adds `waypoint-baseline-gate` immediately after the starting gate.
3. Replaces the scaffold-only `waypoint-live-status` with `waypoint-capacity-probe`, `waypoint-tokenizer-probe`, `waypoint-autotune`, `waypoint-react-baseline`, and `waypoint-baseline-report`, in that order after `waypoint-live-notes`.
4. Keeps `steadyhand-server-stop` and `cleanup` last. Live cells do not import later-part APIs.
5. Extends `tests/test_notebook_05.py` to execute both CPU cells and fake-backed live-cell wiring, with real external calls reserved for the user.

## Ordered implementation tasks

1. Add package/value types and the strict suite/fixture loader; review every task and independent gold check.
2. Implement the run manifest/journal, claims, unit checkpoints, and baseline replay; prove legacy golden hashes unchanged.
3. Implement the ReAct adapter, scripted/live client factories, failure taxonomy, resumable units, and record-only baseline CSV/report.
4. Add hardware/model capability collection, capacity fitting, custom server lifecycle, and T4/L4 fake-envelope tests including `did_not_fit`.
5. Add the shared runtime, slot-leased clients for every purpose, RAM-bounded prefetch, queue counters, and resource samples.
6. Implement bounded autotune by correct tasks/minute and immutable scored configuration; test that mid-run changes open incompatible segments.
7. Add the owned notebook cells and executable structural/CPU tests; preserve every shared source exactly.
8. Run all checks on the exact final tree, then follow the publication procedure below. Planning documents alone never trigger it.

## Tests

- **Unit:** strict task/schema loading, gold reachability, CSV formulas, zero denominators, identity hashes, and hand-computed critical-path examples used later.
- **Integration:** scripted ReAct tasks through the actual loop, all fault variants, final store/sandbox evidence, claims/resume, and duplicate prevention. Exec tests require a probed backend or record a skip reason.
- **Replay/security:** all golden legacy episodes; replay with no model/socket/process/persistent-memory writes; tampered result hashes, manifests, task ids, and event seqs fail at the exact field; secrets never enter records.
- **Runtime:** fake T4/L4/other envelopes, actual KV formula inputs, total-context arithmetic, slot shrink preserving 16K/32K, impossible `did_not_fit`, model-call caps across all purposes, bounded RAM/queues, no nested process pool, required-work priority, and starvation checks.
- **Timing controls:** autotune uses correct replay-clean throughput; scored-shape mutation is refused/segmented; pinned and work-conserving records cannot be joined as one policy; ready and idle windows are distinguished.
- **Notebook:** exact ordered ids, unique ids, AST parsing, null execution counts/no outputs, canonical shared-cell equality, no secret values, real CPU-gate execution, and explicit `live_results=not_run` until real records exist.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_waypoint_tasks.py tests/test_waypoint_react.py \
  tests/test_waypoint_runtime.py tests/test_waypoint_replay.py tests/test_notebook_05.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After the part 1 implementation and pre-GPU Handoff are remotely verified, on **separate fresh Colab T4 and L4 sessions**:

1. Pull the Handoff commit, open `notebooks/05_waypoint.ipynb`, put `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive secrets file, and run all cells from the top.
2. Confirm Qwen3-8B Q4_K_M identity, GGUF hash, tokenizer parity, llama.cpp tag/capabilities, server logs, and `total_context = per_slot_context * total_slots`.
3. Review every fit attempt, including `did_not_fit`; verify slot shrink did not reduce per-slot context and no task was removed to fit.
4. Inspect the bounded autotune candidates and frozen winner before scoring. Confirm the scored manifest matches it exactly.
5. Review baseline CSV against raw journals: task ids, success denominators, model calls, tokens, wall time, faults, infrastructure retries, and duplicate effects.
6. Inspect model-ready/CPU-ready utilization, ready-but-idle windows, RAM/VRAM/disk, migrations, queues, and Drive lag. Treat 95%/85% only as tuning targets.
7. Re-run after a disconnect: restore Drive records, resume only identical completed units, and replay without external effects.
8. Drain and hash-check Drive mirrors, run `steadyhand-server-stop` and `cleanup`, and retain the suggested run id, manifests, journals, units/CSV, resource samples, utilization, and report. No live claim is made before this independent review.

## Acceptance criteria

- A reviewed 30–40-task shaped suite and a resumable existing-loop ReAct baseline pass their CPU gate and generate record-derived CSV without invented live values.
- All later parts can consume one strict run manifest/journal and safe replay contract without modifying legacy behavior.
- Both GPUs have a feasible, measured path or explicit `did_not_fit`; per-slot context and task requirements are never silently reduced.
- Every model call is slot-leased, shared pools/queues are bounded, Drive is off the model-critical path, and autotune freezes before scoring.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed/pushed and remote-verified before user review. Part 2 may then start without waiting for GPU acceptance.

## Pitfalls and explicit non-goals

- Do not call scripted CPU success a model result, treat server response counts as task correctness, or hide partial/infrastructure cells.
- Do not invent `read_file`/`run_tests` APIs, execute exec handlers on the host, or use benchmark fixtures outside a disposable workspace.
- Do not reuse the older 8K server presets as Waypoint's 16K plan, add HTTP calls beyond slot capacity, or optimize occupancy with artificial work.
- No planner, DAG execution, postcondition repair, public benchmark, second model, vLLM, or router belongs to this part.
- No generated results, model files, DBs, blobs, notebook outputs, private prompts, or credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated/user changes and work directly on `main`. Pull only with a clean tree using `git pull --ff-only origin main`.
2. On the exact final tree run the phase-specific tests above, the full suite, every notebook CPU gate, `compileall`, and `git diff --check`. Record counts/skips/results. Remove only generated files created by those checks that are not deliverables.
3. A red check blocks publication. Exclude generated results, models, embeddings, DBs, blobs, slot snapshots, outputs, raw private prompts/memory, and credentials.
4. Stage exact part-owned paths only with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, or force pushes.
5. Review `git diff --cached`, run `git diff --cached --check`, and commit `Waypoint: implement part 1 task suite and ReAct baseline`.
6. Record the implementation SHA. Atomically write `Waypoint/Handoff.md` before any GPU run with status `pushed_acceptance_pending` (live review pending, not a block on part 2).
7. The Handoff names base/implementation/previous-Handoff commits, branch/remote and UTC time; delivered interfaces/invariants/paths/versions; exact CPU commands/counts/skips/compile/diff results; pending T4/L4 evidence; ordered notebook cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; secret-name-only setup, resume, Drive and cleanup; the user checklist; run ids/artifacts to retain; durable paths/restore commands; limitations/unrelated dirty paths/excluded options; and part 2's exact setup, first test/cell, and acceptance gate.
8. Commit only the Handoff as `Waypoint: hand off part 1 for GPU acceptance`, so the implementation SHA is not self-referential. The Handoff's own commit is found with `git log -1 -- Waypoint/Handoff.md`.
9. Push both with `git push origin main` and require `git ls-remote origin refs/heads/main` to equal the local Handoff commit. On rejection/authentication/verification failure stop; no automatic rebase/merge, force, or retry loop, and never embed tokens in commands/files/logs.
10. The user reviews GPU outcomes independently. Do not add a post-GPU Handoff, second completion Handoff, evidence-verification workflow, or agent-owned GPU fix cycle. Once remote verification succeeds, part 2 may begin immediately; a later specific GPU fix request is a new task.
