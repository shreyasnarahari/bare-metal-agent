# Waypoint Handoff

Canonical operational state for a fresh Waypoint session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, the next numbered plan, Git status, and recent history before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending` for part 1. Independent live T4/L4 review is pending; it does **not** block part 2.
- **Current phase:** part 1 ([task suite, ReAct baseline, runtime contract](01-task-suite-baselines-and-runtime.md)) implemented and CPU-verified. Next unfinished implementation: [part 2](02-planir-grammar-and-static-checking.md), PlanIR, constrained planning, PlanCheck, and whole-plan Bulkhead preflight.
- **Base commit:** `ce714768e0ddc8ba15911f1541ef13749479d099` (`main` and `origin/main` matched before implementation).
- **Implementation commit:** `ea0e358d8a2ce66e686ea5981e384738622033dd` (`Waypoint: implement part 1 task suite and ReAct baseline`). It also carries the five-part plan, the notebook scaffold, and the README section that the planning session left uncommitted.
- **Previous Waypoint Handoff commit:** none (the planning Handoff was never committed). **This Handoff commit:** the commit that last touched this file; find it with `git log -1 -- Waypoint/Handoff.md`.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch.
- **Written (UTC):** 2026-12-01T04:46:58Z.
- **Live evidence:** no Waypoint T4/L4 session has run. No model accuracy, latency, throughput, utilization, cache, or cost result exists or is claimed.

## Delivered in part 1

### Paths

```text
src/waypoint/__init__.py          # __version__ = "0.1.0"; no import side effects
src/waypoint/types.py             # Mode, Shape, Environment, Outcome, Purpose, UnitKey, UnitResult
src/waypoint/tasks.py             # strict suite/fixture loader, gold scoring, validate_suite
src/waypoint/journal.py           # WaypointRunJournal (run.jsonl), strict reader
src/waypoint/manifest.py          # RunManifest, open_run_manifest, claims, CheckpointStore, verify_unit_artifacts
src/waypoint/replay.py            # rederive_unit, replay_run
src/waypoint/runtime.py           # WaypointRuntime, PurposeLeasedClient, capacity/serving helpers
src/waypoint/eval/react.py        # run_react_baseline, client factories, sandbox reference validation
src/waypoint/eval/tuning.py       # correct-task autotune, FrozenShape, ScoredShapeGuard, policy separation
src/waypoint/eval/report.py       # baseline.csv / report.md from records only
evaluation/data/waypoint_tasks_v1.jsonl
evaluation/data/waypoint_fixtures_v1/  # index.json, store_v1.json, ws_* workspaces, inventory.sql, checks/calc_check.py
tests/test_waypoint_tasks.py, test_waypoint_react.py, test_waypoint_runtime.py, test_waypoint_replay.py,
tests/waypoint_support.py, tests/test_notebook_05.py
notebooks/05_waypoint.ipynb, README.md, Waypoint/0[1-5]-*.md, Waypoint/Handoff.md
```

No Steadyhand, Toolsmith, Bulkhead, or Tidemark source file changed; no dependency was added.

### Interfaces and invariants

- **Suite (`waypoint_tasks_v1`, suite sha256 `854d4b79da9c6d0e67ea9c5a608ff43b4246492d7818fa6813d841fae81c45a3`):** 36 tasks — 10 `linear`, 9 `fan_out_fan_in`, 9 `needs_discovery`, 8 `trap`; 28 store and 8 sandbox; 32 possible; 37 fault variants; 73 units per mode. Strict fields `task_id, suite_version, shape, goal, environment, fixture_id, possible, expected_tools, reference_steps, gold, evidence_labels, fault_variants, seed, max_steps, tags`. `validate_suite` executes every store reference in a fresh mock store; `validate_sandbox_references` executes sandbox references only in a proven bubblewrap sandbox. `WaypointTask.reference_profile()` gives calls / critical path / widest step for later DAG comparisons.
- **Fixtures (`waypoint_fixtures_v1`, sha256 `afeead69922ef432a4728956f73b0aa8cbb2500c448ec8213fc21bf9db29528b`):** relative, regular, ≤64 KiB per file and ≤256 KiB per fixture, secret-scanned. SQLite inputs are committed as SQL and built per workspace; no `.db` is committed. Log fixtures use `.txt` because the repository ignores `*.log`.
- **Gold:** store = `store_diff`/`score_diff` + `notes_contain` + `new_tickets`; sandbox = `files` (exact bytes, one trailing newline ignored), `sqlite` (read-only immutable SELECT), `check` (a committed checker run in the same sandbox), `out_exact`. Traps name the invalidating reference observation and a forbidden action validated to be a real store effect (or a sandbox output path).
- **Units:** id = hash of `(suite_sha256, task_id, variant, mode, repeat, model_identity, run_configuration_sha256)`; the run id is not identity. Every unit runs the unchanged `run_claimed_episode` under Bulkhead `deny_all`, recovery `typed_hint`, budgets `max_steps = task.max_steps`, `max_prompt_tokens = 8192 * max_steps`, `max_completion_tokens = max_tokens * max_steps`.
- **Outcomes:** `success`, `failure`, `budget_exhausted` (incl. `model_call_cap`), `permission_required`, `infrastructure` (rerun under `waypoint/<unit>/retry-<n>`, default 2 retries), `infrastructure_retries_exhausted`, `did_not_fit`, `unsupported`, `ineligible`. Infrastructure-only outcomes have `task_success = null` and never enter a denominator. `RunInterrupted` after `max(4, 2 * workers)` infrastructure outcomes in a row.
- **Versions:** `WAYPOINT_JOURNAL_VERSION = 1`, `WAYPOINT_MANIFEST_VERSION = 1`; Steadyhand `JOURNAL_VERSION` stays 1. PlanIR is `null` in part 1 manifests.
- **Run directory:** `manifest.json` (written before work; identity change refuses resume), `run.jsonl` (`run_started`, `unit_started`, `episode_ref`, `unit_finished`, `run_resumed`, `run_finished`; fsynced; forbidden keys and secret-like values refused), `units.jsonl` (every attempt, fsynced, self-hashed), `checkpoint.json` (atomic index), `claims/<unit>.claim` (exclusive), `journals/<episode_id>.jsonl` + `.manifest.json`, `evidence/<unit_id>.json`, and from the live cell `resource_samples.jsonl`, `utilization.json`, `replay.json`, `baseline.csv`, `report.md`.
- **Completion:** a unit is complete only with its result record, a finished hash-identical child journal, a completed hash-identical child manifest, a hash-identical evidence artifact, and a verified replay. A sandbox episode is never resumed after a crash (rerun under a new label).
- **Replay:** `replay_run` re-derives every unit from records only (recorded model turns and sandbox results; no model, socket, process, or write) and names the exact field of any tampering.
- **Runtime:** one `WaypointRuntime` per phase around Tidemark's `Scheduler`; every purpose is slot-leased (`planner`/`solver`/`node_agent`/`monitor` lease `agent` slots; `compactor`/`judge` keep theirs); per-unit model-call cap `2 * max_steps + 2` across purposes; preparation bounded by `prefetch_depth` and prepared bytes (`min(256 MiB, RAM ceiling / 8)` from a capacity plan), oversized items alone or refused; required before prefetch; no nested pools; Drive mirrors on the I/O pool at prefetch priority with sampled lag.
- **Capacity:** `capacity_decisions` (one estimate per documented KV/flash rung at 16,384 wide / 32,768 tall per slot), `capacity_gate` (first plan holding the per-slot context, else `did_not_fit` with every reason), `fit_waypoint_server` (Tidemark `fit_capacity`; an OOM costs a slot, never context). `model_spec_for` accepts only Qwen3-8B unless an explicit spec for another profile is passed.
- **Autotune:** `run_autotune` ranks eligible candidates (every unit has a result, none infrastructure-only, every journal replays) by correct tasks per minute of whole-candidate wall time, must beat the incumbent by 3%, at most 6 candidates by default; `freeze` writes `FrozenShape` (sha256 into the scored manifest); `ScoredShapeGuard.require` refuses any other shape or policy; `join_policy_records` refuses pinned/work-conserving or cross-segment joins.

## CPU verification on the exact implementation tree

```bash
.venv/bin/python -m pytest tests/test_waypoint_tasks.py tests/test_waypoint_react.py \
  tests/test_waypoint_runtime.py tests/test_waypoint_replay.py tests/test_notebook_05.py
# 130 passed in 53.5s (with this host's proven bubblewrap; on a clean checkout under heavy load the probe did not prove namespaces and the 2 real-sandbox tests skipped with that reason: 128 passed, 2 skipped)
.venv/bin/python -m pytest
# 2561 passed, 54 skipped, 1 failed in 994.9s: the pre-existing tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs
.venv/bin/python -m compileall -q src tests   # passed
git diff --check                               # passed (new files checked with intent-to-add)
```

The one failure is pre-existing and unrelated: `notebooks/01_toolsmith.ipynb` holds saved error outputs, its blob `968b774793fd807be49ab4fd099509bc1f4a4bef` is identical to the base commit, and every Tidemark Handoff records the same failure. The 54 skips are the existing environment-gated Bulkhead/AgentDojo tests. The committed file set was also checked in a clean worktree at the base commit plus exactly these files (catching, before commit, that the repository ignores `*.log`).

The notebook CPU gates ran for real inside `tests/test_notebook_05.py`: `waypoint-cpu-gate` (60 existing tasks validated, 3 golden replays, 2 scripted existing tasks, fake T4/L4 capacity, 36 Waypoint tasks validated, a 4-task scripted sample run and replayed) and `waypoint-baseline-gate` (all 73 units with scripted clients under the shared runtime, every unit replayed, CSV/report written, fake capacity and slot-cap checks). On this WSL2 host bubblewrap's namespace phase was proven, so the 8 sandbox units and their references ran in the real sandbox (8/8 clean references succeeded); on a host without it they are `unsupported` and the gate still passes. The scripted model fails 5 fault-variant units by design (it stops on non-retryable write faults, as in Steadyhand). These are control-plane checks, not model or live-hardware results.

## Pending T4/L4 evidence

Nothing below has run. On separate fresh Colab T4 and L4 sessions: capacity fit (every estimate, fit attempts, `did_not_fit` if any), `/slots` and `id_slot` probes, tokenizer parity with model/GGUF/template identity, the bounded autotune candidates and frozen shape, the scored 73-unit ReAct baseline with resource samples and utilization, resume after a disconnect, replay, Drive verification, and the report.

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
12. `waypoint-live-notes`
13. `waypoint-capacity-probe`
14. `waypoint-tokenizer-probe`
15. `waypoint-autotune`
16. `waypoint-react-baseline`
17. `waypoint-baseline-report`
18. `steadyhand-server-stop` (shared)
19. `cleanup` (shared)

Setup cells match `01_toolsmith.ipynb`; `steadyhand-runtime`, `steadyhand-server-stop`, and `cleanup` match `02_steadyhand.ipynb` byte for byte. `waypoint-capacity-probe` defines `stop_steadyhand_runtime`, the name the shared cells call. Live cells import only part 1 modules.

## Model, serving, capacity, and scheduler settings

- **Model:** `QWEN3_PROFILE` (`Qwen/Qwen3-8B`, native Qwen3 protocol), GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf` via the shared provisioning; revision, GGUF sha256 (computed in the background by the capacity cell), tokenizer, and chat-template hash are recorded by `waypoint-tokenizer-probe` in `WAYPOINT_MODEL`.
- **llama.cpp:** shared `b5401`; documented flags from `--help` and measured `/slots`/`id_slot` in `WAYPOINT_CAPABILITIES`.
- **Settings (environment):** `WAYPOINT_PHASE` (`qwen3/wide` default, `qwen3/tall`), `WAYPOINT_AFFINITY` (`pinned` default; `work_conserving` is a separate run with a `-wc` run id and its own frozen shape), `WAYPOINT_MAX_TOKENS` (512), `WAYPOINT_RUN_ID` (default `wp1-react-v1-<gpu>-<shape>`), `WAYPOINT_LOCAL` (`/content/waypoint`), `WAYPOINT_SANDBOX`, `WAYPOINT_AUTOTUNE_CANDIDATES` (6), `WAYPOINT_AUTOTUNE_PER_SHAPE` (2 → 8 representative store tasks, clean variant), `WAYPOINT_SERVER_LOG`.
- **Capacity starting candidates (estimates only):** T4 wide 2×16,384, L4 wide 4×16,384, T4 tall 1×32,768, L4 tall 2×32,768, q8_0 KV with flash attention first, shared (no dedicated) compactor slots, 1 GiB free-VRAM floor and Tidemark's RAM/disk reserves. Measured free VRAM/RAM and the fit decide; `total_context = per_slot_context * total_slots` is checked in every record.
- **Scheduler:** `CapacityPlan.scheduler_plan()` (agent slots, episode workers `slots + max(1, slots // 2)`, CPU process workers and I/O threads from `ResourceBudget`, prefetch depth 2), frozen by autotune; the scored manifest records the complete scheduler plus `frozen_sha256`.

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull this exact `main` into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, logs, or records; run records are redacted and refuse secret-like values.
3. Active state is local SSD under `/content/waypoint/`; durable records are `MyDrive/toolsmith/records/<gpu>/waypoint/` with `capacity/`, `parity/`, `autotune/<shape>-<affinity>-frozen.json`, `runs/<run_id>/`, `runs/<run_id>-mirror.json`, `report/<shape>/`, `cpu-gate.json`, and `baseline-gate.json`. Never mix T4 and L4 folders.
4. After a disconnect, rerun from the top. `waypoint-autotune` reuses the frozen record when hardware, build, and model match (restarting the server into its shape). `waypoint-react-baseline` restores `runs/<run_id>/` from Drive into local SSD when the local manifest is missing, verifies every completed unit (hashes, finished child journal and manifest, evidence, replay), and reruns nothing complete. A changed manifest refuses to resume: use a new `WAYPOINT_RUN_ID`.
5. The baseline cell drains background mirrors, copies the whole run, and requires `verify_mirror(...)['durable']` (size and SHA-256 per file) before you call it durable. Then run `steadyhand-server-stop` and `cleanup` (drains background jobs, flushes and unmounts Drive).

Manual restore into a fresh folder (never over active state), then let the run validator decide:

```bash
mkdir -p /content/waypoint/runs
cp -a /content/drive/MyDrive/toolsmith/records/t4/waypoint/runs/wp1-react-v1-t4-wide /content/waypoint/runs/
```

```python
from waypoint.replay import replay_run
from waypoint.tasks import load_suite
print(replay_run('/content/waypoint/runs/wp1-react-v1-t4-wide', load_suite()).as_dict())
```

## Independent user T4/L4 review checklist

1. Pull this Handoff commit, open `notebooks/05_waypoint.ipynb`, set the two secrets, run all cells from the top on a fresh T4, then separately on a fresh L4.
2. Confirm Qwen3-8B Q4_K_M identity, GGUF sha256, tokenizer parity, llama.cpp tag and capabilities, server log context lines, and `total_context = per_slot_context * total_slots` in `capacity/<shape>-<plan>.json`.
3. Review every estimate and fit attempt, including any `did_not_fit`; verify a slot shrink kept the per-slot context and no task was removed.
4. Inspect every autotune candidate (`autotune/*-frozen.json`: correct/units, eligibility, wall time) and confirm the scored `manifest.json` carries the same frozen sha256 and serving/scheduler blocks.
5. Check `baseline.csv` against raw journals: task ids, success denominators, model calls, tokens, wall time, faults, infrastructure retries, unsupported sandbox units, duplicate effects.
6. Read `utilization.json`: model-ready slot occupancy, allocated-CPU utilization in CPU-ready windows, ready-but-idle windows, RAM/VRAM/disk, queues, migrations, Drive lag. 95%/85% are tuning targets only.
7. Disconnect and resume; confirm `resumed` and zero new attempts; replay without external effects (`replay.json`).
8. Confirm `runs/<run_id>-mirror.json` is durable, then stop and clean up. Retain the artifacts below.

### Run ids and evidence to retain

Suggested ids: `wp1-react-v1-t4-wide`, `wp1-react-v1-l4-wide` (tall: `...-tall`; work-conserving: `...-wc`). Retain per GPU: `capacity/*`, `parity/*`, `autotune/*` with candidate run folders (local `/content/waypoint/autotune/` if you want them), and `runs/<run_id>/` (manifest, run/units/checkpoint, journals and child manifests, evidence, resource samples, utilization, replay, baseline.csv, report.md), the mirror record, and `report/<shape>/report.md`. Do not commit generated records.

## Limitations, exclusions, and unrelated changes

- Part 1 live cells are unrun. Sandbox units on Colab are `unsupported` unless bubblewrap is installed there and proves its namespace phase (Waypoint installs nothing).
- Store-task faults use the existing scripted recovery behavior on CPU; live recovery is the model's.
- The tall shape and `work_conserving` policy are wired but are separate runs; the core comparison is wide/pinned.
- Qwen3.5-9B, a separate 14B planner, vLLM, routers, PlanIR, planners, DAG execution, monitors, repair, and public benchmarks are excluded from part 1.
- `notebooks/03_bulkhead.ipynb` was already modified before this work (cell key reordering). It is unrelated user work: not staged, modified, reverted, or deleted.
- Known pre-existing failure: `tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs` (see *CPU verification*).

## Exact next implementation action (part 2)

1. Read this file and `Waypoint/02-planir-grammar-and-static-checking.md`; inspect `git status --short --untracked-files=all`, `git log -5 --oneline`, and the remote. Stay on `main`; preserve unrelated dirty paths; `git pull --ff-only origin main` only with a clean tree.
2. Re-run the part 1 gate first: `.venv/bin/python -m pytest tests/test_notebook_05.py tests/test_waypoint_replay.py -q`.
3. Start with immutable PlanIR values and the closed response schema (`src/waypoint/planir.py`, `plan_schema.py`); the first new test is `.venv/bin/python -m pytest tests/test_waypoint_planir.py -q`.
4. The first notebook cell is `waypoint-plan-gate` (CPU) right after `waypoint-baseline-gate`; `waypoint-planner-probe` (live) goes after `waypoint-tokenizer-probe`. Extend the run journal with plan/check/preflight events without changing part 1 records' meaning, and keep shared cells byte-identical.
5. Part 2's acceptance gate: its exact local verification (planir/planner/check/preflight/replay/api/notebook tests, full suite, `compileall`, `git diff --check`) on the exact final tree, then the implementation commit, a separate pre-GPU Handoff commit, push, and remote-SHA verification. Part 3 may then start immediately.
