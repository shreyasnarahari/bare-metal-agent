# Part 2 — Durable grid runner, parallel execution, and adaptive runtime

**Track and source:** [Plumbline, Agent Track Day 6 of 10 (Nov 12, 2026)](https://agent-track-day-6-of-10-nov-12-2026-wfq4.pages.grok.bot/)
**Milestone / effort:** brief evenings 2–3: grid expansion, a SQLite episode queue, workers bounded by usable server slots, fresh state, journal capture, and kill/restart with no duplicate or missing committed episodes.
**Package / component:** `src/plumbline/queue.py`, `runner.py`, `runtime.py`, `grid.py`, and `eval/runner.py`.
**Depends on:** [part 1](01-suite-format-oracles-and-run-contract.md), especially `ExperimentManifest`, `EpisodeKey`, fresh environments, state oracles, and whole-agent adapters.
**Concrete outputs:** deterministic task × condition × trial episodes, transactional local queue, resumable parallel runner, detected T4/L4 serving plan, bounded autotune/frozen scored configuration, no-effect replay, and verified Drive restore.

## Outcome and scope

Execute every declared episode once in the experiment's accounting, while allowing bounded retries of infrastructure attempts. Exactly-once accounting does not claim exactly-once external effects: an interrupted call with unknown effects is surfaced and follows existing policy, never blindly repeated. A fresh store/workspace is required per episode, and completed exact records survive a fresh kernel.

The brief suggests keeping the SQLite queue on Drive and committing every episode. This plan deliberately makes **local SSD authoritative** because Drive must not stall model-ready workers. Every episode commits in a full local transaction and produces an asynchronous, consistent, hash-verified Drive checkpoint. A checkpoint is durable only when all required copies finish; an unfinished mirror is visible as lag, not silently called durable.

Only the `clean` condition is scored in this part. Part 4 adds the other three condition families. Public benchmark drivers arrive in part 5 through the same queue/runner contracts.

## What already exists

- Part 1's suite, snapshots, oracle/control evidence, `OwnSuiteAdapter`, experiment/episode identities, and replay boundary.
- `src/waypoint/eval/react.py`: `run_react_baseline`, `live_client_factory`, `CapacityGate`, `RunInterrupted`, and exact completed-unit verification.
- `src/waypoint/modes.py`: `run_plan_mode(..., only=...)`, per-mode frozen configuration, existing child recovery, and replay-clean results.
- `src/waypoint/eval/runner.py`: `balanced_blocks`, `williams_rows`, `MatrixKey`/`pair_key`, `MatrixLog`, and timing-comparability rules. Reuse balancing helpers; do not put Plumbline's extra condition/seed dimensions into `MatrixKey`.
- `src/waypoint/manifest.py`: exclusive `unit_claim`, `CheckpointStore`, `file_sha256`, atomic manifests, and exact resume checks. Plumbline's queue is multi-cell and persistent, so it uses SQLite transactions rather than renaming `CheckpointStore`.
- `src/waypoint/runtime.py`: one `WaypointRuntime` per phase, `PurposeLeasedClient`, `leased`, shared CPU process/I/O pools, bounded prepared bytes, `node_pool`, counters, and background mirrors.
- `src/waypoint/eval/tuning.py`: `run_autotune`, `autotune_dimensions`, `measure_candidate`, `freeze`, `ScoredShapeGuard`, and separate affinity policies. Its correct replay-clean tasks/minute selector is the right semantic target; Tidemark's completed-unit selector is not a substitute.
- `src/tidemark/eval/serving.py`: `CapacityPlan`, `plan_capacity`, `fit_capacity`, `total_context`, model-derived KV sizing, and slot-only shrinking.
- `src/tidemark/runtime.py`: `HardwareEnvelope`, `LlamaCapabilities`, `ResourceBudget`, `ResourceSampler`, `GpuSampler`, ready-window classification, and utilization summaries.
- `src/tidemark/eval/live.py`: `GridDimension`, `declared_grid`, `apply_dimension`, `needs_restart`, `verify_mirror`, and `Phase`; `src/tidemark/memory_backup.py` demonstrates SQLite online backup/integrity checks without making Plumbline a memory store.
- `src/steadyhand/replay.py`: claimed live episodes, recorded-prefix resume, and no-effect recorded exec/network/memory backends.
- `src/toolsmith/artifacts.py`, `background.py`, `hardware.py`, and `provision.py`: local-first atomic artifacts, bounded background provisioning, hardware detection, and the shared llama.cpp/GGUF caches.
- `notebooks/06_plumbline.ipynb`: canonical provisioning starts before CPU gates; shared setup/runtime/stop/cleanup sources must remain byte-identical.

## What this part adds

```text
src/plumbline/grid.py                         # ConditionSpec, TrialSpec, deterministic balanced expansion
src/plumbline/queue.py                        # SQLiteQueue, schema v1, claims, attempts, commits, recovery
src/plumbline/runner.py                       # EpisodeRunner, worker lifecycle, infrastructure retry policy
src/plumbline/runtime.py                      # PlumblineRuntime around one WaypointRuntime; broker and counters
src/plumbline/replay.py                       # queue/result/evidence verification and model-free replay
src/plumbline/eval/runner.py                  # resumable scored clean baseline over six modes
src/plumbline/eval/tuning.py                  # bounded candidate orchestration and complete frozen record
src/plumbline/eval/live.py                    # phase map, capacity/parity evidence, mirror/restore helpers
tests/fixtures/plumbline/runner/               # deterministic crash points, fake servers, golden queue records
tests/test_plumbline_grid.py
tests/test_plumbline_queue.py
tests/test_plumbline_runner.py
tests/test_plumbline_runtime.py
tests/test_plumbline_replay.py
tests/test_plumbline_live.py
tests/test_notebook_06.py
notebooks/06_plumbline.ipynb
Plumbline/Handoff.md
README.md
```

No dependency is added: SQLite, multiprocessing, threading, hashing, and JSON use the standard library; existing declared packages cover model/service calls. Never create an ORM or introduce a second job framework.

## Deterministic grid and ordering

`RunConfig` declares suite/tasks, six modes, conditions, `K`, seed rule, repeats, model/server identity, and frozen runtime shape. `expand_grid` produces immutable `EpisodeSpec` values with `EpisodeKey` from part 1. At this part's boundary `ConditionSpec(kind="clean", variant="clean", lambda=0, epsilon=0)` is the only executable condition; unknown kinds are rejected rather than treated as clean.

Order episodes in seeded blocks of the frozen episode-worker count. Within each block use `williams_rows` over modes so each mode occupies each position and follows every other mode equally where the arithmetic permits. The exact ordered episode ids, seed assignments, initial cache state, and shape are in the manifest. A declared `only` filter can select exact ids for smoke/resume without changing the identities of other cells.

`K=8` is the brief's full-matrix starting target, not a result or a requirement to waste compute. Part 3's power analysis may select a smaller declared task/trial scope before the long run. A smoke's small scope is never called the full matrix. Every omitted, ineligible, unsupported, and `did_not_fit` id remains listed with a reason.

## SQLite queue and evidence schema

Use `PLUMBLINE_QUEUE_VERSION = 1`. Open with `PRAGMA foreign_keys=ON`, WAL on local SSD, `synchronous=FULL`, bounded busy timeout, and a short transaction. Never enable WAL directly on Drive. Tables:

```text
schema_meta(version, experiment_sha256)
episodes(episode_id PK, task_id, mode, condition_id, trial, seed,
         episode_json, state, committed_attempt, result_sha256, created_seq)
attempts(attempt_id PK, episode_id FK, attempt, claim_token_hash, state,
         started_at, finished_at, outcome, reason_code, evidence_json,
         journal_sha256, child_manifest_sha256, replay_sha256,
         UNIQUE(episode_id, attempt))
artifacts(attempt_id FK, logical_name, relative_path, sha256, bytes,
          required, durable, PRIMARY KEY(attempt_id, logical_name))
run_events(seq PK, event, attempt_id, payload_json, record_sha256)
checkpoints(revision PK, local_manifest_sha256, drive_manifest_sha256,
            queue_backup_sha256, created_at)
```

Semantic payload JSON is canonical and secret-redacted. Absolute local/Drive paths, claim tokens, and timestamps are operational fields, not semantic comparison fields. `run_events` is contiguous and strict; events are `run_started`, `episode_claimed`, `attempt_started`, `environment_ready`, `agent_finished`, `oracle_finished`, `replay_verified`, `attempt_finished`, `episode_committed`, `mirror_verified`, `run_resumed`, and `run_finished`.

The writer follows this order:

1. Claim one PENDING episode in `BEGIN IMMEDIATE`, increment its attempt, and commit the claim before work. A unique claim token lives only in process memory and its hash in the row.
2. Build fresh state and run the adapter outside the SQLite transaction. No store/resource lock is held across a model or sandbox call.
3. Fsync child journal/manifest and final-state evidence; replay them read-only; then in one `BEGIN IMMEDIATE` append the result/events/artifact index, set the episode COMMITTED, and release the claim. A unique committed result per episode prevents duplicate accounting.
4. Atomically write a local summary checkpoint. Queue a consistent SQLite online backup plus required artifacts to bounded I/O; write the Drive manifest last. Verify byte counts and SHA-256 before marking that checkpoint durable.

Failure behavior:

- A torn JSONL, missing artifact, changed hash, incomplete child, or failed replay is not complete. A torn queue backup fails `integrity_check` and is refused rather than repaired into invented state.
- Connection/timeout/5xx/OOM/server loss uses bounded attempts under new attempt ids. Exhaustion is `infrastructure_retries_exhausted`, excluded from agent-success denominators and retained in reports.
- Deliberately injected part 4 faults are conditions, not infrastructure. A genuine server crash during an injected fault remains infrastructure with both pieces of evidence.
- After a process kill, an exact COMMITTED record is reused. An uncommitted fresh in-memory/disposable-sandbox attempt may be repeated under a new attempt id after its environment is discarded. An unknown external effect, lost acknowledgement, or non-idempotent call is `unknown_effects` and stops automatic retry/escalates under existing policy; never call it clean.
- A stale claim is recovered only after proving its process is gone and the attempt is not committing. Two runners cannot share an active local queue unless claims are proven exclusive; Drive restore never restores live claim ownership.
- A changed experiment, model, task, condition, driver, or frozen configuration refuses resume. Use a new run id/segment, not a migration that changes old scores.

Ordinary replay reads a validated snapshot into a temporary local DB, recomputes every committed result from hash-checked records, and compares semantic fields. It never opens the live queue for writing, invokes a model/user/judge, repeats tool/sandbox/network execution, or opens a persistent memory store. CPU control records are labeled `cpu_control`; they cannot become live evidence by being copied to Drive.

## Parallel runner and backpressure

`EpisodeRunner` owns a bounded thread pool for episodes. Episode workers may exceed usable model slots because they prepare state, run tools, and wait, but every model call is admitted through the shared model-slot semaphore. No episode creates a process pool. The queue's ready depth, running/grading counts, oldest waiting age, prepared bytes, and claims are sampled.

`PlumblineRuntime` composes one `WaypointRuntime` per autotune candidate or scored phase:

- Agent/planner/solver/node-agent/monitor calls retain their existing Waypoint purposes and leases. Compactor and judge use their existing kinds. User-simulator calls use `Purpose.AGENT` for the actual slot lease and a Plumbline `purpose="user_simulator"` counter; do not add a legacy enum value or allow unleased LiteLLM calls. Public model brokers in part 5 use the same admission path.
- Per-purpose gates may reserve concurrency for user/judge work, but physical capacity never exceeds `SlotPool.usable`. A user call is made after the agent's generation lease ends, so no episode holds an agent lease while waiting for its own user. FIFO/arrival order, bounded aging/overtake counters, and cancellation at safe boundaries prevent starvation.
- One shared spawn-context CPU process pool handles snapshots, source/static checks, fixture building, tokenization, normalized grading, statistics, and reports. Nested submission and per-episode pools raise the existing `NestedPoolError` behavior. Required work uses `REQUIRED`; prefetch uses `PREFETCH` and cannot starve current episodes.
- Bounded I/O threads handle local journals/artifacts and atomic Drive copies. Active state is `/content/plumbline/`; durable records are `MyDrive/toolsmith/records/<gpu>/plumbline/`. Local required reads never wait on Drive. Drain/hash-verify only at declared checkpoint/phase boundaries.
- RAM-bounded prefetch covers initial contexts, immutable snapshots, task/source bundles, and upcoming validation. Both item depth and actual prepared bytes are capped; oversized items run alone or are refused. Large payloads stay on SSD and cross process boundaries as paths/hashes.
- Any embedding evaluator is CPU-resident and batched by default, with one shared model instance and capped Torch/tokenizer/BLAS threads. No duplicate model per episode/process and no GPU embedding beside the GGUF without a separate fit probe.
- Overlap shared provisioning/Drive restore with CPU gates, source checks, indexing, and snapshot preparation. Stop background builds and unrelated pools for controlled fit and quiet paired timing windows. No busy loop or fabricated task is allowed.

## Detected T4/L4 serving and two runtime stages

Use `HardwareEnvelope.detect` for total/free VRAM, vCPU, total/free RAM, local disk, compute capability, and pinned llama.cpp flags; measured probes establish `/slots`, explicit `id_slot`, cache semantics, and timing fields. Use actual model architecture, GGUF bytes, KV heads/layers/head dimension/KV element size, runtime overhead, and measured start/decode behavior. Never branch to a final shape on `HARDWARE.family`.

Qwen3-8B Q4_K_M through `QWEN3_8B` and `QWEN3_PROFILE` is the primary comparison. The inspected GGUF identity is `Qwen/Qwen3-8B-GGUF` revision `7c41481f57cb95916b40956ab2f0b139b296d974`, file `Qwen3-8B-Q4_K_M.gguf`, size 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`; record the actual provisioned identity and fail on mismatch rather than treating these inspected pins as a local serving result. Other models/quantizations are separate explicit profiles with their own model spec, template/tokenizer parity, and fit probes.

Starting candidates only:

| Candidate | Per-slot context | Agent slots | CPU/I/O policy |
|---|---:|---:|---|
| T4 wide | 16,384 | 2 | Small RAM-bounded shared pools |
| L4 wide | 16,384 | 4 | Larger pools only within measured RAM/vCPU budgets |
| T4/L4 tall | 32,768 | Fewer after measured fitting | Preserve each task's required context |

Record `total_context = per_slot_context * total_slots`. `fit_capacity` and the KV/flash ladder may shed agent slots but never per-slot context. Reserve any compactor/judge/user slots explicitly in the same arithmetic. If one required slot cannot fit, write `did_not_fit` with model/config/free-resource evidence; do not truncate a task, silently lower context/max tokens, or compare a reduced-context row as full history. A Tidemark scoped/memory pipeline, where the task permits it, remains separately labeled.

Two stages are mandatory per GPU and per affinity policy:

1. **Bounded, unscored autotune:** start from the fitted plan and run a capped coordinate grid over batch/ubatch, llama.cpp threads, slots at unchanged context, user/judge slot policy, episode/node workers, shared CPU workers, I/O depth, and prefetch depth/bytes. Reuse `run_autotune` mechanics and correct-task selection. Each candidate runs the same representative tasks, must complete without infrastructure, and must replay. Rank by completed correct replay-clean tasks per minute and whole-candidate wall time. Save every candidate, ineligible/did-not-fit reason, fixed/untuned dimensions, and restart evidence.
2. **Scored:** freeze model, GGUF, tokenizer/template, llama.cpp, KV/cache, context, slots, batch, threads, workers, scheduler, affinity, prefetch, packages/data, and initial cache state. `ScoredShapeGuard` rejects a different shape. A forced resource change opens a new incompatible segment. Never change a resource setting during a paired timing comparison.

`pinned` is cache-pinned measurement; `work_conserving` is a separately tuned/frozen throughput execution. Do not join their latency/cache claims. Cache plans by hardware/build/model/workload/config hash, with a short measured confirmation on resume instead of blind reuse.

Record CPU and per-process allocated CPU, GPU, RAM, VRAM, local disk, model/CPU/I/O/episode/node queues, slot occupancy/migration/eviction, prepared bytes, and Drive lag. Report model-ready slot occupancy only over model-ready windows, allocated-CPU utilization only over CPU-ready windows, ready-but-idle intervals, correct tasks/minute with raw correct count, and whole-phase wall time. The 95% median slot-occupancy and 85% allocated-CPU figures are tuning targets only. A miss needs retained samples and a bottleneck explanation; never hardcode a target as a measurement or create artificial work to reach it.

## Notebook cells owned by this part

1. After `plumbline-suite-gate`, add `plumbline-runner-gate` (CPU): grid order, six adapter paths, queue claims/transactions, every crash boundary, bounded retries, fresh state, replay, and Drive restore with a fake model/backend.
2. After `plumbline-agent-smoke`, add `plumbline-autotune` (live, unscored): actual server features and the bounded candidate/freeze records before any scored cell.
3. Add `plumbline-clean-baseline` (live, scored): a declared clean subset through all eligible modes, exact frozen-shape guard, claims/resume, replay, verified mirror, utilization, and raw record summary.
4. Extend `tests/test_notebook_06.py` to execute the real runner gate and fake-backed live-cell wiring, including a simulated disconnect. Preserve all canonical sources and stop/cleanup order.
5. Later parts may insert their gates after this gate and their reports after the baseline, but cannot weaken the frozen-shape or live-evidence barrier.

## Ordered implementation tasks

1. Implement deterministic grid expansion/order and exact `EpisodeSpec`/seed records, including explicit unsupported/ineligible cells.
2. Implement SQLite schema, transactional claims/commits, strict run events, checkpoints, and crash/stale-claim recovery.
3. Implement episode workers and six-mode adapter execution with fresh state, bounded infrastructure retries, and oracle/replay barriers.
4. Implement `PlumblineRuntime`, all-purpose model admission, bounded pools/queues/prefetch, counters, and local-first mirrors/restores.
5. Implement detected capacity/server probes, the bounded correct-task autotune, frozen shapes/segments, and per-GPU live evidence.
6. Add the notebook runner/autotune/baseline cells and structural/CPU/fake-backed tests without importing later condition/public APIs.
7. Run exact final-tree checks and publish the implementation plus pre-GPU Handoff below. Planning alone does not publish.

## Tests

- **Grid/unit:** deterministic exact ids/seeds/order, balanced mode positions, filters, invalid/duplicate cells, K/task bounds, and no omitted unsupported cell.
- **Queue:** concurrent claims, one committed result per episode, torn lines/backups, changed manifests, stale claims, unknown effects, disk-full/sqlite errors, and kill/restart before/after every commit point.
- **Runner integration:** every mode uses its existing runner, fresh snapshots cannot leak, tool/model faults stay distinct, infrastructure retries are bounded, and resumed committed attempts make no call.
- **Replay/security:** hash/evidence tampering fails exactly; replay has no model/user/judge/network/process/sandbox/persistent-memory/external-tool side effects; no credentials enter SQLite or logs.
- **Runtime:** fake T4/L4/other envelopes, actual KV arithmetic, total context, constant-context slot shrink, `did_not_fit`, every model purpose capped, bounded RAM/queues, no nested pools, required-before-prefetch, and starvation/aging checks.
- **Timing:** correct replay-clean autotune selection, frozen scored identity, no mid-pair changes, no pinned/work-conserving join, ready-window utilization, and whole-phase rather than summed-worker wall time.
- **Notebook:** exact ids/order/AST/no outputs/shared sources/secrets and a real executable runner gate; fake live cells resume without rerunning complete work.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_plumbline_grid.py tests/test_plumbline_queue.py \
  tests/test_plumbline_runner.py tests/test_plumbline_runtime.py tests/test_plumbline_replay.py \
  tests/test_plumbline_live.py tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After remote verification of the pre-GPU Handoff, use separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit, set only `HF_TOKEN` and `LOCAL_KEY` in approved secret storage, and run the notebook from the top. Check the actual resource panel; no price or unit rate is assumed.
2. Verify model/GGUF/tokenizer/template/llama.cpp identities, measured `/slots`/`id_slot`/cache behavior, and `total_context = per_slot_context * total_slots`.
3. Review all fit/autotune attempts, including ineligible and `did_not_fit`. Confirm slot loss preserves context, tasks are not shortened, and the scored baseline's frozen hash exactly matches the selected record.
4. Inspect `plumbline-clean-baseline` raw queue, run/child journals, oracle evidence, mode eligibility, outcomes, and replay before interpreting any rate.
5. Kill/restart during a run and after a completed local commit. Confirm no duplicate/missing committed episodes, exact resume, and no automatic repetition of unknown external effects.
6. Inspect model-ready and CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time, RAM/VRAM/disk, queues, migrations, and Drive lag. Treat 95%/85% only as targets and explain misses.
7. Keep cache-pinned and work-conserving runs separate. Drain/hash-check Drive state, restore into a fresh local directory, replay without effects, then run stop/cleanup and retain all suggested records.

## Acceptance criteria

- A deterministic six-mode clean grid runs through one transactional queue with fresh episode state and exact resume; crash tests show no duplicate/missing committed result.
- Unknown effects are never relabeled clean or blindly retried; infrastructure, semantic, unsupported, ineligible, and did-not-fit outcomes remain distinct.
- Every model purpose is slot-leased, shared pools and RAM are bounded, local SSD is authoritative, and Drive durability is verified off the model-critical path.
- Autotune is bounded/unscored and selects correct replay-clean throughput; scored comparisons are frozen and policy-separated.
- CPU tests and implementation/pre-GPU Handoff publication pass. Part 3 may begin immediately after remote verification, without independent GPU acceptance.

## Pitfalls and explicit non-goals

- Do not equate exactly-once accounting with exactly-once side effects, use SQLite WAL on Drive, or hide a stale/unknown attempt.
- Do not use completed episodes as correct episodes, let LiteLLM bypass leases, create per-episode/nested pools, or let prefetch/Drive starve ready work.
- Do not mix cache and throughput cohorts, hardcode T4/L4 outcomes, invent utilization, or publish a smoke/subset as the full matrix.
- No perturbations, reliability formulas, triage taxonomy, public adapter, vLLM, or external hosted model belongs to this part.

## Phase delivery and pre-GPU Handoff

Only a completed, CPU-tested implementation triggers this procedure; planning-only edits do not.

1. Inspect `git status --short --untracked-files=all`; stay on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree. Record counts/skips/results and remove only generated non-deliverables from those checks. Any red check blocks publication.
3. Stage exact part-owned paths only with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, or tokens in commands/files/logs. Exclude results/models/embeddings/SQLite DBs/blobs/slots/notebook outputs/private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Plumbline: implement part 2 durable evaluation runner`; record its SHA.
5. Before any GPU run, write `Plumbline/Handoff.md` with status `pushed_acceptance_pending`, base/implementation/previous-Handoff SHAs, branch/remote/UTC time, delivered scope/interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; setup, secret-name-only authentication, resume, Drive mirroring, and cleanup; the user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths/restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 3's exact setup, first test/cell, and acceptance gate.
7. Commit only the Handoff as `Plumbline: hand off part 2 for GPU acceptance`, separate from the implementation commit.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff SHA using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or retry loop.
9. `pushed_acceptance_pending` means independent live review is pending, not that part 3 is blocked. The next part may start as soon as remote verification succeeds.
10. The user owns GPU review and any fixes. Add no post-GPU Handoff, second completion Handoff, evidence-verification workflow, agent-owned GPU fix cycle, or separate post-GPU completion status. A later specific issue is a new task.
