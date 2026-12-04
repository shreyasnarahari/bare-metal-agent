# Plumbline Handoff

Canonical operational state for a fresh Plumbline session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, Git status, recent history, and the linked source brief before changing code. This Handoff describes the **pushed part 2 implementation** awaiting independent live review (part 1's live review is also still pending).

## Status and commits

- **Current status:** `pushed_acceptance_pending`. Parts 1 ([suite format, state oracles, adapters, run contract](01-suite-format-oracles-and-run-contract.md)) and 2 ([durable grid runner and runtime](02-durable-grid-runner-and-runtime.md)) are implemented, CPU-verified, committed, and pushed; their live T4/L4 review is pending with the user and **does not block part 3**. Parts 3–5 are pending. There is no part 6.
- **Current phase:** part 3 ([graders, statistics, reliability, regression gate](03-statistics-reliability-and-regression-gate.md)) is the next unfinished implementation part and may start now.
- **Base commit:** `5bf1e8d0c22a3166949056ea50c88c70d7fd30e3` (`Plumbline: hand off part 1 for GPU acceptance`; local `main` and `git ls-remote origin refs/heads/main` both matched it before this work, so no pull was needed; the tree was not clean only because of the unrelated paths listed below).
- **Implementation commit:** `0fb0bc8426a98fe5ef4336432a5a9dde1edea694` (`Plumbline: implement part 2 durable evaluation runner`).
- **Previous Plumbline Handoff commit:** `5bf1e8d0c22a3166949056ea50c88c70d7fd30e3` (part 1). **This Handoff commit:** `Plumbline: hand off part 2 for GPU acceptance`; find its SHA with `git log -1 -- Plumbline/Handoff.md` (it is not written here, so the file is not self-referential).
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`.
- **Written (UTC):** 2026-12-04T04:19:05Z.
- **Publication:** both commits are pushed with `git push origin main`; success requires `git ls-remote origin refs/heads/main` to equal the local Handoff commit.
- **Live evidence:** no Plumbline T4/L4 session has run. No task success, pass^k, robustness, triage/judge agreement, BFCL, τ²-bench, determinism, throughput, latency, utilization, autotune, clean-baseline, runtime, or cost result exists or is claimed. Reference/null controls and runner-gate counts are harness evidence from scripted fakes, never model scores.

The canonical Waypoint operational state remains in `Waypoint/Handoff.md`; it is not Plumbline state and was not modified.

## Delivered part 2 scope

### Paths (added or changed by part 2)

```text
src/plumbline/grid.py                  # ConditionSpec, TrialSpec, RunConfig, EpisodeSpec, GridPlan, expand_grid, open_grid, mode_balance
src/plumbline/queue.py                 # SQLiteQueue (schema v1), Claim, ArtifactRef, claims/commits/events/recovery/backups, verify_backup
src/plumbline/runner.py                # prepare_run, EpisodeRunner, Checkpointer, crash points, retry/unknown-effects policy, copy_verified
src/plumbline/runtime.py               # PlumblineRuntime (one instrumented WaypointRuntime), UserSimulatorClient, Prefetcher, admission counters
src/plumbline/replay.py                # + verify_record_file (CPU-pool barrier), replay_queue, check_events; unknown_effects is a no-oracle status
src/plumbline/eval/runner.py           # build_mode_manifests, live/scripted broker factories, live_mode_configs, run_clean_baseline, run_runner_gate
src/plumbline/eval/tuning.py           # plumbline_dimensions, evaluate_plumbline_candidate, run_plumbline_autotune, PlumblineFrozen, confirm_frozen
src/plumbline/eval/live.py             # PLUMBLINE_PHASES, phase_coverage, live_evidence, capacity/parity evidence, restore_checkpoint
src/plumbline/__init__.py, eval/__init__.py   # docstrings only (importing still starts nothing)
tests/fixtures/plumbline/runner/       # crash_points.json, fake_servers.json (fault schedules, fake envelopes), golden_events.json
tests/test_plumbline_grid.py           # ids/seeds/order, Williams balance, filters, invalid cells, listed omissions, full-matrix rule
tests/test_plumbline_queue.py          # concurrent claims, single commit, events, stale claims/adopt, disk-full rollback, backups, redaction
tests/test_plumbline_runner.py         # six modes, fresh state, every crash point, real SIGKILL of a parallel run, retries, golden events
tests/test_plumbline_runtime.py        # fake T4/L4/other capacity, KV arithmetic, slot shrink, did_not_fit, admission caps, prefetch, pools
tests/test_plumbline_replay.py         # + queue replay: recompute, no side effects, never the live queue, exact tamper fields, no secrets
tests/test_plumbline_live.py           # phase map, evidence, restore, autotune selection/freeze/confirm, guards, policies, clean baseline
tests/test_notebook_06.py              # 20 cells, real runner gate, fake-backed autotune/baseline with a simulated disconnect and restore
notebooks/06_plumbline.ipynb           # + plumbline-runner-gate, plumbline-autotune, plumbline-clean-baseline; status text
README.md                              # Plumbline section: parts 1–2 implemented on CPU, live status pending
```

No dependency was added (SQLite, threading, hashing, JSON, `fcntl` are standard library). No ORM or second job framework. No generated result, SQLite database, model, blob, notebook output, or credential is committed.

### Interfaces and invariants

- **Grid (`GRID_VERSION = 1`).** `RunConfig(run_id, task_ids, TrialSpec(K, seed_rule, base_seed), block_size, modes=six, conditions=(CLEAN_SPEC,), order_seed, initial_cache_state)`. `ConditionSpec(kind, variant, lam, epsilon)` maps onto part 1's `Condition`; only `clean/clean/λ=0/ε=0` executes; an unknown kind raises `ValueError` (never clean), a declared later kind raises `ConditionNotExecutable`. Seeds: `trial_offset` (`base + trial`, default) or `fixed`; the seed is part of each `EpisodeKey`. `build_experiment(config, suite, **identity)` builds the part 1 `ExperimentManifest`; `expand_grid(config, experiment, suite, frozen_sha256=)` refuses a mismatched experiment (`GridMismatch`), shuffles cells `(task, condition, trial)` with the order seed into blocks of `block_size` (the frozen episode workers) via Waypoint's `balanced_blocks`, gives block *i* Williams row *i mod rows*, and orders episodes mode by mode inside a block. `grid.json` (`open_grid`) pins the exact order, blocks, seeds, scope, frozen hash, ineligible cells (kept in the grid, committed `unsupported` with the declared reason), omitted tasks/modes; `scope.full_matrix` is true only for every suite task × six modes × `K ≥ 8`. `GridPlan.select(only)` selects exact ids without changing others.
- **Queue (`PLUMBLINE_QUEUE_VERSION = 1`).** Tables `schema_meta(version, experiment_sha256, grid_sha256)`, `episodes`, `attempts` (+ operational `owner_json`), `artifacts`, `run_events`, `checkpoints`, exactly as the plan lists; partial unique indexes allow one `running` and one `committed` attempt per episode. WAL on local SSD only (`QueueError` on a Drive path), `foreign_keys=ON`, `synchronous=FULL`, busy timeout 5 s, one short `BEGIN IMMEDIATE` per write. `claim` stores only `sha256(token)` and commits before work; every later write checks the token (`ClaimLost`); `commit` writes artifacts + `attempt_finished` + `episode_committed`, sets the episode committed, releases the claim, in one transaction; `retry` returns the episode to `pending` (new attempt id next time). `lock()` is an exclusive `flock` on `queue.sqlite.lock` (`QueueLocked` for a second runner in any process); holding it proves every other runner's `running` attempt is stale (`stale_attempts` records the proof and the owner's pid/boot liveness); `abandon` and `adopt` resolve them; `release_restored_claims` abandons every running attempt after a restore. `run_events` is contiguous from 1 and hash-chained (`event_hash(seq, event, attempt_id, payload, previous)`); payloads and evidence are canonical, length-bounded, and secret-redacted (given secrets plus Steadyhand's environment secrets); tokens, paths, pids, and timestamps never enter payloads. `backup` uses SQLite's online backup API (journal mode DELETE) and `integrity_check`; `verify_backup` refuses torn, foreign, or changed copies (`BackupRefused`).
- **Runner.** `prepare_run(root, config, experiment, suite, frozen_sha256=, secrets=)` opens `experiment.json`, `grid.json`, and `queue/queue.sqlite` exactly and enqueues every declared episode. `EpisodeRunner(open_run, suite, mode_manifests=, broker_for=, runtime=, workers=, backend=, max_attempts=3, abort_limit=, effects=own_suite_effects, checkpointer=, crash=)`. Each attempt: claim → fresh environment (prefetched or inline) → `environment_ready` → `OwnSuiteAdapter` in `episodes/<id>/aNN/` with `retries=0` → `agent_finished` → state oracle (`oracle_finished`) → links → fsync of the attempt tree → `record.json` (durable write) → `verify_record_file` on the shared CPU pool (`replay_verified`) → one commit transaction → publish `records/<id>.json` → checkpoint request. Infrastructure (Waypoint infrastructure endings; `InfrastructureFault`, `ConnectionError`, `TimeoutError`, `MemoryError`, `RunInterrupted`, httpx transport/5xx) retries under new attempt ids until `max_attempts` infrastructure/process-loss attempts, then commits `infrastructure_retries_exhausted`; a harness error marks its attempt `harness_error` (not counted against that budget) and raises `HarnessError`; `abort_limit` consecutive infrastructure attempts raise `RunnerInterrupted` with committed work kept. On start: republish committed records, then stale attempts with `in_memory`/`disposable_sandbox` effects are abandoned and repeated, `external` ones are adopted and committed `unknown_effects` (never repeated). `CRASH_POINTS = after_claim, after_environment, after_agent, after_oracle, after_record, after_replay, after_commit, after_publish`; `SimulatedCrash` is a `BaseException` used only by tests and the CPU gate.
- **Checkpoints.** `Checkpointer(root, queue, drive_dir=, submit=runtime.submit_io)`: per revision an online backup `checkpoints/queue-rNNNNNN.sqlite` and `checkpoints/checkpoint.json` (experiment/grid files, every committed artifact with size and SHA-256, the backup) are written locally; with Drive, every file not already verified is copied atomically and verified, then the manifest last; only then are the revision and its artifacts marked durable (`mirror_verified`). Coalesced and off the worker threads; `lag()` is visible in samples; `drain()` is called only at phase boundaries. `restore_checkpoint(drive_dir, fresh_local_dir)` verifies every file and the backup before copying, refuses an existing experiment directory, releases restored claims, and republishes records.
- **Runtime.** `PlumblineRuntime(plan, purpose_limits=, aging_s=60, prefetch_depth=, **WaypointRuntime options)` / `.from_capacity(capacity_plan)` composes one `WaypointRuntime` whose `leased` path is instrumented: every purpose (Waypoint's seven and `user_simulator`, which leases an agent slot under its own counter and under the episode's owner) is admitted, slot-leased, counted, and ticketed in arrival order (overtakes, waits, aged calls); a user call while the owner holds a generation lease raises `LeaseOrderError`; purpose limits are ≤ `SlotPool.usable`. `Prefetcher` (I/O pool, `PREFETCH`) caps item depth and actual prepared bytes, never holds an oversized item, and never makes a ready worker wait. Nested/per-episode pools raise `NestedPoolError`. `record(plan)` is the runtime identity frozen for scored phases.
- **Replay.** `replay_queue(root, suite, backup=None)` reads the latest local checkpoint backup (or a given one) into a temporary copy, checks schema/experiment, the event chain and every attempt's lifecycle, one committed attempt per committed episode, artifacts, the record hash against `result_sha256`, the published record, and recomputes `replay_record` and `replay_sha256`; no model, process, socket, or write.
- **Autotune / freeze.** `plumbline_dimensions` = Waypoint's `autotune_dimensions` plus fixed user/judge slot policy, node workers, and prepared bytes (with reasons). `evaluate_plumbline_candidate` runs the workload as a fresh unscored Plumbline run under its own runtime; `measure_run` counts correct = oracle `passed` and replay-clean, eligibility = every episode committed with an agent outcome, none infrastructure/unsupported/did-not-fit, replay clean. `run_plumbline_autotune` is Waypoint's `run_autotune`. `PlumblineFrozen` (`TUNING_VERSION = 1`) holds the Waypoint `FrozenShape`, the runtime record, model, llama.cpp, packages, data, initial cache state, workload, and cache key; `sha256` excludes selection/confirmation evidence; `require(plan)` is `ScoredShapeGuard`; `scheduler_identity()` is what a scored experiment pins; `reusable(frozen, plan=..., ...)` (cache key: hardware, build, model, workload, packages, data, policy, shape, per-slot context) plus `confirm_frozen` (restart into the frozen shape and a one-episode measured run that must complete without infrastructure and replay) gate reuse.
- **Clean baseline (`BASELINE_VERSION = 1`).** `run_clean_baseline` refuses a plan other than the frozen one, an experiment that does not pin `frozen_sha256`, and blocks other than the frozen episode workers; runs/resumes, drains, replays, and returns `baseline_summary`: raw counts per mode and status, raw correct and agent denominators (excluding `unsupported`, `ineligible`, `did_not_fit`, `infrastructure_retries_exhausted`, `unknown_effects`, which are listed with reasons), attempts (retried, abandoned), whole-phase wall time and segment correct/minute with the raw count, utilization and `utilization_gate` (95%/85% as tuning targets only), runtime stats, replay, mirror. No estimator or rate claim (part 3).

### Schema versions delivered

`PLUMBLINE_QUEUE_VERSION = 1`, `GRID_VERSION = 1`, `RUNNER_VERSION = 1`, `TUNING_VERSION = 1`, `BASELINE_VERSION = 1`, live phase map `LIVE_VERSION = 1`, checkpoint manifest version 1. Part 1's `PLUMBLINE_MANIFEST_VERSION = 1`, `PLUMBLINE_EPISODE_VERSION = 1`, `ORACLE_RESULT_VERSION = 1` and every Steadyhand/Waypoint journal and manifest version are unchanged.

## CPU verification on the final tree

Exact commands, run on the implementation tree before committing:

```bash
.venv/bin/python -m pytest tests/test_plumbline_grid.py tests/test_plumbline_queue.py \
  tests/test_plumbline_runner.py tests/test_plumbline_runtime.py tests/test_plumbline_replay.py \
  tests/test_plumbline_live.py tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Observed results (this development host: WSL2 Linux, Python 3.13, SQLite 3.53.1, bubblewrap 0.9.0 proving the namespace phase at tier T2):

- **Phase tests** (the seven files above): **120 passed, 0 failed, 0 skipped** (77.4 s): grid 20, queue 20, runner 23, runtime 13, replay 13 (8 part 1 + 5 queue replay), live 14, notebook 17.
- **Full suite** (`.venv/bin/python -m pytest`): **3174 passed, 57 skipped, 1 failed** (1159.3 s). Every skip is environment-gated (unchanged from part 1): 13 need the pinned AgentDojo, 27 need `BULKHEAD_INTEGRATION=1`, 14 also need a delegated cgroup parent, and 3 need `WAYPOINT_EVAL_PYTHON`/`WAYPOINT_EVAL_CACHE`. The single failure is `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused only by the unrelated, preserved working-tree `notebooks/03_bulkhead.ipynb` (its saved execution counts and outputs). On a clean detached worktree of the implementation commit the same test passes (1 passed). Plumbline did not create, modify, stage, or revert that notebook.
- **`compileall -q src tests`:** passed. **`git diff --check`** and **`git diff --cached --check`:** passed.
- **`plumbline-runner-gate` on CPU** (`run_runner_gate`, scripted fakes, 8.5 s): **17/17 checks passed** — deterministic grid ids/seeds/order; every mode in every within-block position exactly once and following every other mode exactly once over six Williams blocks; unknown/unexecutable/duplicate/bad-`K` refused; exact `only=` selection; 10 ineligible cells listed; the six modes reached `run_react_baseline`/`run_plan_mode` and passed the oracle on `wp_lin_status_01` (12 passed) while the sandbox task committed `unsupported` in all six modes (12; no proven backend in the gate); fresh state (one initial-state hash, 24 distinct attempt directories); one committed attempt per episode; a second runner refused (`QueueLocked`) and a forged claim rejected (`ClaimLost`); queue replay of 24 committed (12 replayed, 12 no-oracle skipped); a tampered record failed at `artifacts:<path>` and a torn backup was refused; the Drive checkpoint was durable, restored into a fresh directory, replayed, and resumed with 0 claims and 0 model calls, and a second restore over it was refused; every crash point resumed with exactly one committed result (`after_claim` … `after_replay`: attempts `abandoned, committed` and 1 call after resume; `after_commit`: `committed`, 0 calls, 1 record republished; `after_publish`: `committed`, 0 calls); bounded retries (`wp_lin_status_01` passed on attempt 3 after two raised connection faults; `wp_lin_refund_01` committed `infrastructure_retries_exhausted` after three Waypoint infrastructure endings; 6 attempts); no fake secret in any queue, record, or attempt file; an `external`-effects attempt killed after its agent finished was committed `unknown_effects` with no repeated call.
- **Real kill** (`tests/test_plumbline_runner.py::test_a_killed_parallel_run_resumes_without_duplicate_or_missing_commits`): a subprocess running 8 episodes on 2 workers was `SIGKILL`ed after ≥2 commits with attempts in flight; the resume committed all 8 exactly once, reused every pre-kill commit unchanged, made model calls only for uncommitted episodes, repeated every stale attempt under a new attempt id, and replayed clean.
- **Fake-backed live cells** (`tests/test_notebook_06.py`): capacity → tokenizer → agent smoke → `plumbline-autotune` (2 candidates on `wp_lin_status_01` × react/dag, frozen record written, server restarted into the frozen plan) → `plumbline-clean-baseline` with a simulated disconnect after 3 react client creations (`SimulatedCrash`), a rerun that recovered the stale attempt and finished 24/24 (12 passed, 12 unsupported) without rerunning committed work, every react call carrying an `id_slot`, no fake secret in any record; a second `plumbline-autotune` reused the frozen record after a measured confirmation; deleting the local baseline and rerunning restored the Drive checkpoint (24 committed) with 0 claims and 0 model calls.
- **Capacity on fake envelopes** (`tests/test_plumbline_runtime.py`): T4 2×16,384, L4 4×16,384, a 24 GB A10G-class envelope 4×16,384 (borrowing the L4 starting row by VRAM, then estimated); tall 32,768 with no more slots than wide; KV bytes per token = 2 × 36 layers × 8 KV heads × 128 × q8_0 element size; a fake OOM above one slot shed slots at constant 16,384 per slot; a zero-free-VRAM envelope is `did_not_fit` with every decision recorded.

These are control-plane counts from scripted clients, scripted plan cases, fake envelopes, and a fake llama-server lifecycle. None is a model result.

## Pending T4/L4 evidence (user-run, independent of part 3)

Everything live is pending for both parts: part 1's capacity/fit, parity and GGUF identity, and agent smoke; part 2's measured server features (`/slots`, `id_slot`), every autotune candidate (including `did_not_fit` restarts and ineligible ones) and the frozen record, the clean baseline's raw queue, run/child journals, oracle evidence, replay, verified Drive checkpoints, utilization over model-ready/CPU-ready windows, a kill/restart during a run and after a completed commit, and a Drive restore into a fresh runtime.

## Notebook and fresh-session cell order

`notebooks/06_plumbline.ipynb`, top to bottom:

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `plumbline-plan`
7. `plumbline-runtime-notes`
8. `plumbline-settings` (`PLUMBLINE_PHASE` qwen3/wide or qwen3/tall, `PLUMBLINE_AFFINITY`, `PLUMBLINE_TRIALS`, local/Drive roots)
9. `steadyhand-runtime` (shared; starts background provisioning, which overlaps the CPU gates)
10. `plumbline-cpu-gate` (existing components)
11. `plumbline-suite-gate` (part 1 suite, controls, replay; `PLUMBLINE_SANDBOX=0` disables the bubblewrap probe)
12. `plumbline-runner-gate` (part 2, CPU: 17 checks on scripted fakes; writes `runner-gate.json`)
13. `plumbline-live-notes`
14. `plumbline-capacity-probe` (live; defines `start_plumbline_server` and `stop_steadyhand_runtime`)
15. `plumbline-tokenizer-probe` (live)
16. `plumbline-agent-smoke` (live; unranked plumbing evidence; defines `PLUMBLINE_SUITE`, `PLUMBLINE_MAX_TOKENS`)
17. `plumbline-autotune` (live, unscored; defines `plumbline_restart`, `PLUMBLINE_FROZEN`, `PLUMBLINE_GENERATION`, `PLUMBLINE_MODE_CONFIGS`)
18. `plumbline-clean-baseline` (live, scored on the frozen shape)
19. `steadyhand-server-stop` (shared)
20. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. A fresh session needs only the committed repository, this Handoff, and a new runtime.

## Model, serving, capacity, scheduler, and external settings

- **Primary model:** `QWEN3_PROFILE`, `Qwen/Qwen3-8B` native protocol; GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`, inspected revision `7c41481f57cb95916b40956ab2f0b139b296d974`, size 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`; `plumbline-tokenizer-probe` stops on a GGUF size/SHA-256 mismatch. Other models need their own profile, `ModelSpec`, parity, and fit probes.
- **llama.cpp:** shared `b5401` provisioning; `--help`, `/slots`, and `id_slot` are probed and recorded.
- **Capacity:** `plumbline-capacity-probe` (part 1) detects the envelope and fits at 16,384 per slot (wide) or 32,768 (tall); an OOM sheds one slot at the same per-slot context; nothing fitting is `capacity/<shape>-did-not-fit.json`. Starting candidates (T4 2×16K, L4 4×16K, tall with fewer slots) are not measurements. `total_context = per_slot_context * total_slots` is enforced in every manifest, frozen record, and summary.
- **Autotune (`plumbline-autotune`):** representative workload = the first store task of each shape × all six modes (24 unscored episodes per candidate; `PLUMBLINE_AUTOTUNE_PER_SHAPE`, `PLUMBLINE_AUTOTUNE_MODES`, or exact `PLUMBLINE_AUTOTUNE_TASKS` change it), at most `PLUMBLINE_AUTOTUNE_CANDIDATES=4` candidates (base first), `min_gain` 3% (ties keep the fitted plan). Server-shape candidates restart llama-server on the same port (`plumbline_restart`); a failed restart is a `did_not_fit` candidate. Records: `autotune/<shape>-<policy>-frozen.json` (the `PlumblineFrozen`) and `autotune/<shape>-<policy>-autotune.json` (every candidate, fixed/untuned dimensions, confirmation); candidate runs stay under `/content/plumbline/autotune/<shape>-<policy>/run-<id>/candidate-NN/` (every invocation measures fresh candidates; an existing candidate directory is refused, because a resumed candidate would cost almost no time).
- **Scheduler / runtime:** one `PlumblineRuntime.from_capacity(plan)` per candidate and per scored phase (shared slot pool, one spawn-context CPU process pool, bounded I/O threads, sampler with llama-server pid group, prefetch bounded by depth and RAM ceiling/8 ≤ 256 MiB). Episode workers = the frozen plan's `episode_workers`; the grid's block size equals it. Plan modes use `live_mode_configs(profile.model)` (pinned planner; `waypoint`/`adapt` add the pinned judge and repair controls, as Waypoint's scored matrix does). React and subtask clients take the episode's trial seed; planner/solver seeds come from the mode configuration.
- **Clean baseline (`plumbline-clean-baseline`):** run id `pl2-clean-<gpu>-<shape>[-wc]`; default scope = the first two tasks of each shape (8 tasks, store and sandbox) × six modes × `PLUMBLINE_BASELINE_TRIALS` (default `min(PLUMBLINE_TRIALS, 2)` = 2) → 96 episodes, a declared subset that is never the full matrix (`PLUMBLINE_BASELINE_TASKS`, `PLUMBLINE_BASELINE_PER_SHAPE` override). Sandbox cells run in `react` only behind a proven bubblewrap backend (otherwise `unsupported` `no_proven_sandbox_backend`) and stay listed `plan_mode_sandbox_workspace_pending` in the five plan modes. `max_attempts=3`.
- **Policies:** `pinned` and `work_conserving` (`PLUMBLINE_AFFINITY`) are tuned, frozen, and recorded separately (`-wc` suffix); never join them.
- **External benchmarks / vLLM:** untouched (part 5).

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull `main` at this Handoff commit into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, records, or logs; queue payloads, journals, and records are redacted, and only token hashes are stored.
3. Local active state (authoritative): `/content/plumbline/` — `runner-gate/gate-*/`, `autotune/<shape>-<policy>/`, `clean-baseline/<run_id>/` (`experiment.json`, `grid.json`, `queue/queue.sqlite` + WAL, `episodes/<episode_id>/aNN/`, `records/`, `checkpoints/`, `resource_samples.jsonl`). Durable per-GPU records: `MyDrive/toolsmith/records/<gpu>/plumbline/` — `cpu-gate.json`, `suite-gate.json`, `runner-gate.json`, `capacity/`, `parity/`, `agent-smoke/`, `autotune/`, `clean-baseline/<run_id>/` (the verified checkpoint mirror: experiment, grid, every committed attempt's files, `checkpoints/queue-rNNNNNN.sqlite`, `checkpoints/checkpoint.json` last) and `clean-baseline/<run_id>-summary.json`. Keep T4 and L4 folders separate. SQLite WAL is never used on Drive.
4. Resume: rerun the notebook from the top. With local state present, the baseline reopens its queue (a changed experiment, grid, model, task, condition, driver, or frozen shape is refused; use a new run id), recovers stale attempts, and runs only uncommitted episodes. In a fresh runtime with no local state, the cell restores the last durable Drive checkpoint first (episodes committed after it rerun; they are in-memory/disposable). The frozen autotune record is reused only if hardware/build/model/workload/configuration match and a one-episode confirmation passes.
5. Inspect retained evidence in a fresh runtime without touching active state:

   ```bash
   cd /content/bare-metal-agent && python - <<'EOF'
   from plumbline.eval.live import restore_checkpoint
   from plumbline.replay import replay_queue
   from plumbline.suite import load_suite
   drive = '/content/drive/MyDrive/toolsmith/records/t4/plumbline/clean-baseline/pl2-clean-t4-wide'
   print(restore_checkpoint(drive, '/content/plumbline/restored/pl2-clean-t4-wide'))
   print(replay_queue('/content/plumbline/restored/pl2-clean-t4-wide', load_suite()).as_dict())
   EOF
   ```

6. Run `steadyhand-server-stop` and the shared `cleanup` cell (drains background copies and flushes Drive), then disconnect/delete the runtime.

## Independent user T4/L4 review checklist

After this Handoff is remote-verified, on separate fresh Colab T4 and L4 sessions:

1. Pull this Handoff commit, set only `HF_TOKEN` and `LOCAL_KEY`, and run the notebook from the top. Check the actual resource panel; no price or unit rate is assumed.
2. Verify model/GGUF/tokenizer/template/llama.cpp identities (`plumbline-tokenizer-probe`), measured `/slots`/`id_slot` (`capabilities` in the capacity record), and `total_context = per_slot_context * total_slots` in the capacity record, server log, frozen record, and baseline summary.
3. Review every autotune candidate in `autotune/<shape>-<policy>-autotune.json`, including ineligible and `did_not_fit` ones; confirm slot loss preserved per-slot context, tasks were not shortened, and the baseline summary's `frozen_sha256` equals the frozen record's `sha256`.
4. Inspect `plumbline-clean-baseline`'s raw queue (`queue.sqlite` or the Drive backup), run/child journals under `episodes/`, oracle evidence in `records/`, mode eligibility and listed cells, outcomes, and the replay report before interpreting any rate.
5. Kill/restart during the baseline (Runtime → Restart session mid-run) and again after a completed local commit; rerun from the top. Confirm no duplicate or missing committed episodes (`summary.episodes`, one committed attempt per episode in `attempts`), exact resume (`run.recovered`, `throughput.resumed`), and that no `unknown_effects` attempt was repeated.
6. Inspect `utilization` and `utilization_targets` (model-ready slot occupancy, CPU-ready utilization, ready-but-idle windows), `throughput` (raw correct, whole-phase wall time), RAM/VRAM/disk and queue counts in `resource_samples.jsonl`, slot migrations/evictions in `runtime.slots`, and `plumbline_drive_lag_s`. Treat 95%/85% only as targets and explain misses from the retained samples.
7. Keep `pinned` and `work_conserving` runs separate. Drain and hash-check Drive state (`summary.mirror.durable`), restore into a fresh local directory (step 5 above), replay without effects, then run stop/cleanup and retain everything below.

### Suggested run ids and evidence to retain

Run ids: runner gate `runner-gate/gate-*` (local), autotune candidates `pl2-autotune-cNN-<plan>` under `autotune/<shape>-<policy>/`, clean baseline `pl2-clean-<gpu>-<shape>[-wc]` (for example `pl2-clean-t4-wide`, `pl2-clean-l4-wide-wc`). Retain per GPU: `cpu-gate.json`, `suite-gate.json`, `runner-gate.json`, `capacity/<shape>-*.json`, `parity/<run_id>.json`, `agent-smoke/`, `autotune/<shape>-<policy>-frozen.json` and `-autotune.json`, `clean-baseline/<run_id>/` (verified checkpoint mirror) and `clean-baseline/<run_id>-summary.json`, `resource_samples.jsonl`, and the server log (`/content/plumbline-server.log`). Do not commit generated records, models, SQLite DBs, blobs, slot snapshots, notebook outputs, private prompts/memory, or credentials.

## Limitations, exclusions, and unrelated changes

- Part 2 executes only the `clean` condition and the own suite; perturbations, statistics, graders, triage, public adapters, vLLM, and hosted models belong to parts 3–5. The baseline summary reports raw counts only.
- Infrastructure retries are Plumbline's: each attempt runs the existing runner with `retries=0` in a fresh attempt directory, so a killed attempt is repeated from its start (Waypoint's recorded-prefix resume is not used across attempts). Abandoned attempt directories stay on disk as unreferenced evidence.
- A Drive restore keeps only what the last durable checkpoint covered; later local commits lost with a recycled VM rerun (safe for the own suite's in-memory stores and disposable sandboxes). Restore happens in the baseline cell, not overlapped with the CPU gates.
- Per-purpose concurrency is capped, not reserved: no user/judge reservation is configured because the clean baseline makes no such call. User-simulator calls run under the episode's owner (its pinned slot under `pinned` affinity).
- A forced resource change during scoring raises `FrozenShapeViolation` (or a refused manifest); the user starts a new labeled run id. `ScoredShapeGuard.segment_for` is available, but no automatic segment continuation is wired into the cell.
- Prefetch prepares the runner's fresh environment snapshot ahead (the existing runners still build their own per-unit stores); each existing-runner call creates a short-lived thread pool for its single unit (threads, never processes; the CPU process pool stays shared).
- Planner/solver sampling seeds come from each plan mode's configuration (fixed), not the trial seed; react and subtask clients use the trial seed.
- Background provisioning jobs are collected before the live cells; no extra quiet-window controller stops other jobs during timing.
- Sandbox episodes require a proven bubblewrap backend; without one they are `unsupported`, never host-run.
- Excluded stretch work (unchanged): sequential testing, kernel MMD/U-statistic tests, logprob calibration, reliability surfaces, Day 8 training export, Inspect comparison, unmeasured C++/NumPy acceleration, second simulator models, alternate serving stacks, Kaggle/RunPod/second-GPU runs.
- Unrelated dirty paths, preserved and never staged/modified/reverted by Plumbline: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (with its independently saved outputs, which fail `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`), and `tmp-windows.ps1` (untracked).

## Exact next action: part 3

Implement **part 3** ([graders, statistics, reliability, regression gate](03-statistics-reliability-and-regression-gate.md)) directly on `main`, after reading the brief, the part 3 plan, this Handoff, and Git status/history. Preserve unrelated changes and do not implement later parts.

1. Setup: `.venv/bin/python -m pytest tests/test_plumbline_grid.py tests/test_plumbline_queue.py tests/test_plumbline_runner.py tests/test_plumbline_runtime.py tests/test_plumbline_replay.py tests/test_plumbline_live.py tests/test_notebook_06.py -q` must pass first.
2. Build on: committed records via `SQLiteQueue.committed()` / `replay_queue` (raw record rows: task, mode, condition, trial, seed, status, oracle evidence), `baseline_summary` (raw counts and listed exclusions), `GridPlan.scope` (declared subset vs full matrix), suite clusters (part 1) for clustered uncertainty, `PlumblineFrozen`/`join_policy_records` (never join policies or segments), and `coin_flip_control` for estimator checks.
3. First new test: `tests/test_plumbline_stats.py` (hand-computed pass@1/pass^k and clustered fixtures under `tests/fixtures/plumbline/stats/`). First notebook cells: `plumbline-grader-gate` and `plumbline-stats-gate` after `plumbline-runner-gate`; `plumbline-baseline-report` after `plumbline-clean-baseline`.
4. Part 3 acceptance gate: its phase tests (`tests/test_plumbline_graders.py tests/test_plumbline_stats.py tests/test_plumbline_reliability.py tests/test_plumbline_compare.py tests/test_plumbline_report.py tests/test_notebook_06.py`), the full suite, every notebook CPU gate, `compileall`, and `git diff --check` pass; then the same implementation-only publication procedure (exact-path staging, implementation commit, separate pre-GPU Handoff commit, push, remote SHA check).
5. The user reviews part 1–2 GPU outcomes independently. Add no post-GPU Handoff, completion Handoff, evidence-verification workflow, or agent-owned GPU fix cycle; a later specific issue is a new task.
