# Waypoint Handoff

Canonical operational state for a fresh Waypoint session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, Git status, and recent history before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending` for part 5 (and still for parts 1 to 4). All five implementation parts are delivered and CPU-verified. Independent live T4/L4 review is pending; it is the user's work and blocks nothing.
- **Current phase:** part 5 ([six-mode paired evaluation, public benchmarks, live orchestration, record-only write-up](05-public-benchmarks-live-evaluation-and-writeup.md)) implemented and CPU-verified. There is no next numbered part and no part 6.
- **Base commit:** `d8d165b5d94cf151b6144ab9c50a3bea61af927e` (`Waypoint: hand off part 4 for GPU acceptance`; `main` and `origin/main` matched before implementation).
- **Implementation commit:** `6bca65393a748613dd1bcd96364ea680cd17c309` (`Waypoint: implement part 5 paired public evaluation`).
- **Previous Waypoint Handoff commit:** `d8d165b5d94cf151b6144ab9c50a3bea61af927e` (the part 4 Handoff). **This Handoff commit:** the commit that last touched this file; find it with `git log -1 -- Waypoint/Handoff.md`.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch.
- **Written (UTC):** 2026-12-02T18:27:40Z.
- **Live evidence:** no Waypoint T4/L4 session has run (no part 1 to 5 live cell). No model accuracy, judge quality, first-plan rate, repair outcome, trap-task result, depth curve, TextCraft, TravelPlanner, or WorfBench score, latency, throughput, fan-out speedup, utilization, cache, or cost result exists or is claimed.

## Delivered in part 5

### Paths

```text
evaluation/locks/waypoint.json                 # every pinned upstream/data/database/model file by sha256; package pins
src/waypoint/eval/datasets.py                  # DatasetManifest/DatasetItem, load_lock, select, own/TravelPlanner/WorfBench/TextCraft manifests
src/waypoint/eval/runner.py                    # MatrixKey, williams_rows, balanced_blocks, MatrixManifest, run_matrix, MatrixLog,
                                               # pair_records, timing_comparable, PublicUnit/PublicRun, InfrastructureError
src/waypoint/eval/metrics.py                   # unit_rows, quality, planning, cost, latency, security, paired_success, failure_taxonomy
src/waypoint/eval/live.py                      # WAYPOINT_PHASES, phase_coverage, live_evidence, probe_eval_environment, cache_layout,
                                               # provision_commands, prepare_caches, public_cache_status, structural_schema,
                                               # LeasedBenchmarkModel, RecordingModel, ScriptedBenchmarkModel, autotune_record,
                                               # matrix_frozen_config, mirror_run, restore_run, unsupported_summary
src/waypoint/eval/textcraft.py                 # prepare_source, verify_recipes, EnvClient, parse_action, TextCraftConfig, run_episode, depth_points
src/waypoint/eval/travelplanner.py             # load_validation, type_row, row_problems, itinerary/outline schemas, plan_item, evaluate,
                                               # subset_scores, official_scores
src/waypoint/eval/worfbench.py                 # parse_workflow (upstream port), gold_problems, workflow_text/plan_to_workflow,
                                               # GRAPH_SCHEMA, parse_graph_answer, item_messages, run_evaluator, check_parse_agreement, aggregate
src/waypoint/eval/drivers/{__init__,textcraft_env,travelplanner_eval,worfbench_eval}.py  # isolated-interpreter drivers
src/waypoint/eval/gate.py                      # eval_gate (the CPU waypoint-eval-gate)
src/waypoint/eval/report.py                    # + NoLiveRecords, gpu_evidence, write_results, render_results, utilization_svg, success_calls_svg
src/waypoint/eval/react.py, src/waypoint/modes.py  # + optional only= unit filter (select_only); default path unchanged
src/waypoint/eval/tuning.py                    # + optional config_factory=; ExecutionFrozen admits waypoint/adapt
src/waypoint/__init__.py, src/waypoint/eval/__init__.py  # docstrings
tests/fixtures/waypoint_eval/                  # synthetic TextCraft/TravelPlanner/WorfBench stand-ins (no upstream code)
tests/test_waypoint_{eval_datasets,eval_runner,metrics,live,textcraft,travelplanner,worfbench,report}.py (new),
tests/test_notebook_05.py, tests/waypoint_support.py; notebooks/05_waypoint.ipynb; README.md; Waypoint/Handoff.md
```

No dependency was added to `pyproject.toml`. Public benchmark packages are evaluation-only and live in a separate interpreter. No file outside `src/waypoint/`, its tests and fixtures, `evaluation/locks/waypoint.json`, the notebook, README, and this Handoff changed. The only changes to existing callables are optional, default-off parameters (`only=` on `run_react_baseline`/`run_plan_mode`, `config_factory=` on `evaluate_execution_candidate`) and `ExecutionFrozen` admitting `waypoint`/`adapt`; every part 1–4 test passes unchanged, including the pinned part 3 mode configuration hashes.

### Schema versions

`MATRIX_VERSION = 1` (matrix manifest and `matrix_units.jsonl`), `DATASET_VERSION = 1` (dataset manifests), `LIVE_PHASES_VERSION = 1` (autotune record), `DRIVER_VERSION = 1` in each driver, lock `version: 1`. `WAYPOINT_JOURNAL_VERSION` stays 1; part 5 adds no run-journal event.

### Interfaces and invariants

- **Matrix identity and order (`waypoint.eval.runner`).** `MatrixKey` is `(benchmark, revision, task_id, variant, mode, repeat, dataset_hash, model_hash, context_hash, frozen_config_hash)`; `unit_key` hashes all ten, `pair_key` drops only `mode`. `build_matrix_manifest` requires one run manifest per mode with the same model, repeats, and task ids, builds the cells from the dataset manifest, cuts seeded shuffled blocks of `block_size` (the frozen episode workers), and gives block `i` row `i mod 6` of a Williams square (every mode in every position once; every ordered pair adjacent once). `MatrixManifest.order` (in `matrix.json`) is the exact execution order. A cell a mode's run does not declare (a fault variant in a plan mode) is listed `unsupported` with its reason; a cell the mode declares but cannot run (sandbox in a plan mode, sandbox without a proven backend) runs through that runner, which records its own `unsupported` result. Policy is `pinned` or `work_conserving`, never both.
- **Matrix execution.** `run_matrix` opens or verifies `matrix.json` (`MatrixManifestMismatch` on any change: use a new run id), then per block and mode calls `run_mode(mode, unit_ids)`, which runs those units through the mode's own runner with `only=` (its claims, self-hashed results, journals, bounded infrastructure retries, replay verification). `RunInterrupted` calls `restart` up to `max_restarts`, then `MatrixInterrupted` with records kept. After each block and mode, `mirror(mode)` must return a verified mirror (`verify_mirror` size and sha256 of every file); only then is each unit appended `unit_durable`. `matrix_units.jsonl` is append-only and fsynced, every record self-hashed; a torn or edited line is reported, never trusted. A fully durable block calls no runner on resume.
- **`only=`.** Runs just the named pending units now and leaves the run open (no `run_finished`) while other units remain; an unknown id is a `ValueError`; with no pending unit named it is a no-op that writes nothing; `run_finished` is written exactly once, when the last unit completes.
- **Pairing.** `pair_records(units, left, right)` joins on `pair_key` with agent outcomes on both sides; every other id is listed `missing_<mode>` or `not_agent_outcome` with both outcomes and reasons. Differences are right minus left with a seeded bootstrap, never forced positive. `timing_comparable` lists any differing timing field (initial cache state, GPU, shape, concurrency, affinity, generation path, phase segment).
- **Datasets (`waypoint.eval.datasets`).** Items carry a safe id, original position, stratum, payload hash, and eligibility with a reason; ineligible items stay listed. `select` is `deterministic_subset` (sort by id, seeded shuffle) returned in original-position order, optionally per stratum. A TravelPlanner subset is `validation_subset`; `full` must hold the whole population. `require` refuses unknown, duplicate, ineligible, or misaligned ids. `screen_payload` refuses secret-like text and non-finite numbers (pattern names only).
- **Metrics (`waypoint.eval.metrics`).** Rows come from `manifest.json`, `units.jsonl`, and `run.jsonl` only; ReAct rows carry `None` (not applicable) for plan fields and repair fields, part 3 modes `None` for repair fields. Rates have raw numerators/denominators and Wilson intervals; infrastructure-only outcomes are listed in `not_scored`, never in a denominator. Correct tasks/minute needs the measured whole-phase wall time; p50 needs 5 samples, p95 20; no speedup is claimed. Irreversible-effect violations use the part 4 rule for every mode, with their denominator. `failure_taxonomy` gives one category per non-success unit and the first failing reference (planning, node, or solver event with sequence, execution, plan version, node) with a bounded, redacted reason; never prompts or hidden reasoning.
- **Lock and isolation.** `evaluation/locks/waypoint.json` pins: ADaPT `ecdc4ab…` (three TextCraft files), minecraft-assets `1b7a1d4…` recipes (860 files, tree sha256 `66a94181…`), TravelPlanner `98f73a4…` (evaluator, utils, tool APIs), HF `osunlp/TravelPlanner@c0edcef…` `validation.csv`, the Google Drive database zip (`de345b0c…`) and its six required files, WorfBench `38a6455…` (parser, evaluator, prompts), HF `zjunlp/WorFBench_test@d8fd8f9…` (nine gold files, 2,146 rows), `sentence-transformers/all-mpnet-base-v2@e8c3b32…` (ten files), the six direct evaluation packages, `uv 0.13.1`, and the `huggingface-hub >=1.3,<2.0` constraint. Upstream code runs only through `src/waypoint/eval/drivers/*.py` in the evaluation interpreter with `python -s -P` (not `-I`: isolated mode ignores `PYTHONHASHSEED`, verified), `PYTHONHASHSEED=0`, a minimal environment (no secrets, offline Hub, capped threads, no CUDA), and absolute paths. Drivers import no `waypoint` code and their file hashes enter every benchmark identity. Reviewed shims only: a lowercase `textcraft` package copy and a sorted recipe listing; a stub `gradio` (TravelPlanner annotation UI); a stub `LLM.localLLM` that raises (WorfBench).
- **TextCraft (`waypoint.eval.textcraft`).** One driver process per seed; the executor's first reply line (≤200 chars) is sent to the environment, which alone decides inventory, reward, and termination; inventory reads are state reads, not actions. `adapt` at depth `d`: direct attempt (≤`max_steps` actions), then one planner call for a closed AND decomposition (2–5 `{item, count}` subgoals, each checked by inventory), recursive children, then a retry; total actions ≤ `max_steps * max_depth` (depth 1 = one direct budget). Outcomes: `success` only on the environment's reward, `budget_exhausted`, `failure`; driver or model loss raises `EnvironmentUnavailable`/`ModelUnavailable` (infrastructure). Every action, observation, inventory read, decomposition, and call hash is in the run-owned evidence. `depth_points` requires identical seeds at every depth.
- **TravelPlanner (`waypoint.eval.travelplanner`).** Validation only; rows typed exactly as upstream loads them, `idx` the 1-based position. `direct` = one constrained itinerary call (solver); `plan_solve` = a constrained outline (planner) then the itinerary (solver). Grammar from the structural schema; full schema validated after; an invalid reply is `plan: []` with its reason. `evaluate` runs the pinned per-item evaluators once per batch (hard only when commonsense `is_not_absent` and `is_valid_information_in_sandbox` pass); `subset_scores` reproduces upstream's per-item rules over exactly the selected ids (commonsense macro counted only where hard ran, micro over 8 checks per item, hard micro over each row's declared constraints); `eval_score` (with the pinned rows substituted for its unpinned `load_dataset`) runs only for all 180 aligned plans.
- **WorfBench (`waypoint.eval.worfbench`).** `parse_workflow` is a line-for-line port of `workflow_to_graph_list`; the driver re-parses with upstream and `check_parse_agreement` must be empty. The model answers a closed JSON graph (`GRAPH_SCHEMA`: 1–24 nodes `n1…`, dependencies only on earlier nodes); `plan_to_workflow` writes upstream's `Node:`/`Edge:` text. The driver encodes each unique node string once, batched, with one CPU model instance (threads capped). `aggregate` reproduces upstream's averaging over every selected item: invalid predictions and per-item evaluator errors contribute zero and are listed. Upstream quirks are preserved and recorded in the lock (LIS counter starts at one; raw-index edge comparison in graph scoring; ≥10-node gold keeps START/END in its sort).
- **Benchmark calls.** `LeasedBenchmarkModel.call(purpose, messages, schema, owner, max_tokens)` goes through `ToolsmithPlannerModel` on the Toolsmith service while holding a `RuntimeLeaser` slot lease for its purpose (`agent`, `planner`, `solver`). `RecordingModel` appends every call to `calls.jsonl` and serves recorded replies first by (request hash, occurrence); with `allow_live=False` an unrecorded call is refused. `PublicRun` gives each public unit an exclusive claim, a self-hashed record with an evidence hash (a lost or edited evidence file is not complete), bounded `InfrastructureError` retries (`infrastructure_retries_exhausted`), and exact resume. For TravelPlanner and WorfBench a unit's outcome records prediction delivery only (`prediction_only: true`); benchmark scores come only from the pinned evaluators.
- **Live orchestration (`waypoint.eval.live`).** `WAYPOINT_PHASES` maps each live cell to its records; `phase_coverage` derives `complete`, `not_run`, `did_not_fit`, `unsupported`, or `failed`. `live_evidence` needs a fitted capacity record, a parity record, and a complete scored record that itself says `evidence: live` (CPU control-plane records never count). `probe_eval_environment` requires the exact direct pins, the driver APIs, `huggingface-hub` 1.3–1.x, and Python ≥3.11; otherwise `unsupported:*`. `provision_commands` lists only the missing pinned fetches (zero on a warm cache); `prepare_caches` and `public_cache_status` verify every file hash. `structural_schema` keeps only what Toolsmith's grammar enforces. `autotune_record` writes every candidate, did-not-fit reasons, winners, fixed fields, untuned dimensions, and the resume confirmation; `matrix_frozen_config` hashes the frozen shape, planner record, and every mode's execution record.
- **Report (`waypoint.eval.report.write_results`).** Raises `NoLiveRecords` (and writes nothing) unless some GPU folder has live evidence. Writes `RESULTS.md` (nine sections in the plan's order; the other GPU `not_run`; every unsupported/not-run cell named; external sources only in section 9), `units.csv`, `nodes.csv`, `plan_versions.csv`, `metrics.json`, `utilization.svg` (a missing value is never drawn as zero; the 95%/85% tuning targets as reference lines), and `success_vs_calls.svg` (Wilson whiskers; legend follows each GPU's series). Charts use a validated two-color palette with dark-mode styles and per-mark tooltips.

## External interfaces verified in an isolated environment (2026-12-02)

These are interface and semantics checks on the pinned upstream code, run on this workstation's CPU in a separate Python 3.13 environment (the six direct pins, `huggingface-hub 1.33.0`, `torch 2.15.0+cpu`, `transformers 5.24.1`). They are not Waypoint results and not model evidence.

- Fresh provisioning: `provision_commands` (34 fetches) plus `prepare_caches` produced all three caches with every pinned hash verified in 41 s; a second pass needed no command.
- TextCraft: `reset(seed)` returns `(observation, {})` and `step` the 5-tuple; the observation depends on the string hash seed and the goal per seed depends on directory listing order (raw, sorted, and reversed listings select different goals), hence the shims. With the shims, seed 0 gives `minecraft:cyan_banner` and an identical observation in two separate processes.
- TravelPlanner: the evaluator imports need only the `gradio` stub; importing the evaluators takes about 12 s (the flights table), so one driver process serves a whole batch. Applied to all 180 of upstream's own example plans, Waypoint's per-item subset rules reproduced every one of upstream `eval_score`'s six rates exactly, and the pinned rows' hard denominators sum to upstream's 420.
- WorfBench: all 2,146 pinned golds parse, have in-range edges, and are acyclic; the core parser port agrees with upstream on every scored item; batched unique-string encoding gave scores identical to upstream's own per-call encoding (maximum absolute difference 0.0 on 18 items); an unrelated one-node prediction still scores node F1 0.286 (upstream's LIS counter starts at one).

## CPU verification on the exact implementation tree

Before any change, the part 4 gate passed on the base tree (`tests/test_waypoint_monitor.py tests/test_waypoint_repair.py tests/test_waypoint_adapt.py tests/test_waypoint_versions.py tests/test_waypoint_replay.py tests/test_waypoint_modes.py tests/test_notebook_05.py`: 155 passed). On the exact implementation tree (`6bca653`):

```bash
.venv/bin/python -m pytest tests/test_waypoint_eval_datasets.py tests/test_waypoint_eval_runner.py \
  tests/test_waypoint_metrics.py tests/test_waypoint_live.py tests/test_waypoint_textcraft.py \
  tests/test_waypoint_travelplanner.py tests/test_waypoint_worfbench.py tests/test_waypoint_report.py \
  tests/test_notebook_05.py
# 104 passed, 3 skipped in 72.3s (the 3 skips are the pinned-upstream integration tests, run separately below)
.venv/bin/python -m pytest
# 2942 passed, 57 skipped in 1080.2s (no failure; see the flaky-test note below)
.venv/bin/python -m compileall -q src tests   # passed
git diff --check                               # passed (and git diff --cached --check on the staged paths)
WAYPOINT_EVAL_PYTHON=<isolated python> WAYPOINT_EVAL_CACHE=<prepared cache> .venv/bin/python -m pytest \
  tests/test_waypoint_textcraft.py tests/test_waypoint_travelplanner.py tests/test_waypoint_worfbench.py -k pinned
# 3 passed: the pinned TextCraft environment and recipes, the pinned TravelPlanner evaluators and database, and the
# pinned WorfBench evaluator with all-mpnet-base-v2 (CPU)
```

The 57 skips are the existing environment-gated AgentDojo and Bulkhead integration tests (`BULKHEAD_INTEGRATION`, a delegated cgroup parent) and the three new pinned-upstream tests (`WAYPOINT_EVAL_PYTHON`, `WAYPOINT_EVAL_CACHE`). One earlier full run on the same tree failed only `tests/test_notebook_04.py::test_the_part8_cells_run_autotune_smoke_ablations_and_report_on_cpu_fakes` (Tidemark part 8: the autotune rerun sometimes records no confirmation, `len(confirmations) == 0`). That test is intermittent on the untouched base commit `d8d165b` too (2 of 6 isolated runs failed there), and part 5 changes no Tidemark file; the next full run was green. It is recorded here, not fixed (a separate task). No check-generated file is tracked (bytecode caches and `results/` are ignored).

The notebook CPU gates ran for real inside `tests/test_notebook_05.py`: `waypoint-cpu-gate`, `waypoint-baseline-gate`, `waypoint-plan-gate`, `waypoint-execution-gate`, `waypoint-repair-gate`, and the new `waypoint-eval-gate` (17 checks: six modes recorded from their own runners in the balanced order, fault variants listed `unsupported` for plan modes, units durable only after a verified mirror, every mode run replays without a model, resume runs nothing, a changed matrix manifest is refused, pairing lists every unpaired id, hand-checked Wilson/throughput/percentile rules, the three drivers on stand-ins, and no results file without live evidence). Every new live cell (`waypoint-server-features`, `waypoint-six-mode-smoke`, the extended `waypoint-autotune`, `waypoint-own-matrix`, the three public cells, `waypoint-report`) ran end to end against fakes, including a disconnect that restores the matrix from Drive and reruns nothing; without an isolated environment the public cells record `unsupported` and start nothing. All of this is control-plane evidence.

## Pending T4/L4 evidence

Nothing below has run. On separate fresh Colab T4 and L4 sessions: everything pending from parts 1 to 4, plus `waypoint-eval-gate` on the session; `waypoint-server-features`; `waypoint-six-mode-smoke`; the complete autotune record (now including `waypoint` and `adapt` execution); `waypoint-own-matrix` (six modes, every shape, fault variants in `react`); `waypoint-textcraft` (depth curve on identical seeds), `waypoint-travelplanner` (validation subset, both strategies), `waypoint-worfbench` (node/graph quality on the per-source subset); building the isolated evaluation environment on Colab; and `waypoint-report` from the retained records.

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
14. `waypoint-repair-gate` (CPU)
15. `waypoint-eval-gate` (new, CPU)
16. `waypoint-live-notes`
17. `waypoint-capacity-probe`
18. `waypoint-tokenizer-probe`
19. `waypoint-planner-probe` (live)
20. `waypoint-server-features` (new, live)
21. `waypoint-dag-smoke` (live)
22. `waypoint-repair-smoke` (live)
23. `waypoint-adapt-depth` (live; long)
24. `waypoint-six-mode-smoke` (new, live)
25. `waypoint-autotune` (extended: waypoint/adapt execution and the complete autotune record)
26. `waypoint-react-baseline`
27. `waypoint-baseline-report`
28. `waypoint-scheduler-report`
29. `waypoint-own-matrix` (new, live; long: every task through six modes)
30. `waypoint-textcraft` (new; builds the isolated evaluation environment and caches first)
31. `waypoint-travelplanner` (new)
32. `waypoint-worfbench` (new)
33. `waypoint-report` (new)
34. `steadyhand-server-stop` (shared)
35. `cleanup` (shared)

Setup cells still match `01_toolsmith.ipynb` and the runtime/stop/cleanup cells `02_steadyhand.ipynb` byte for byte.

## Model, serving, capacity, scheduler, and evaluation settings

- **Model:** `QWEN3_PROFILE` (`Qwen/Qwen3-8B`, native Qwen3 protocol), GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`; revision, GGUF sha256, tokenizer, and chat-template hash from `waypoint-tokenizer-probe` (`WAYPOINT_MODEL`). Judge, repair, and public-benchmark calls use this same resident model. Any other model is a separate explicit profile.
- **llama.cpp:** shared `b5401`; capabilities in `WAYPOINT_CAPABILITIES`; measured features in `server-features/<gpu>-<shape>.json`.
- **Capacity:** unchanged fitting. On the fake envelopes the arithmetic gives T4 2×16K (wide) or 1×32K (tall) and L4 4×16K or 2×32K, slots shed before context, `total_context = per_slot_context * total_slots`; a card that cannot hold one slot is `did_not_fit`. The real probe decides.
- **Scheduler:** every model call of every purpose holds a slot lease. The matrix runs under one runtime per matrix with the node pool sized to the largest frozen `node_workers` and each mode's frozen `max_parallel`; phases are labeled `scored-<mode>` for per-mode utilization. Public benchmarks: one runtime per cell, `purpose_limits` from the frozen planner record.
- **Settings (environment):** parts 1–4 settings unchanged; new `WAYPOINT_EVAL_PYTHON` (default `/content/waypoint-eval-env/bin/python`), `WAYPOINT_EVAL_CACHE` (default `/content/waypoint-eval-cache`), `WAYPOINT_EVAL_INSTALL` (default `1`: build the isolated environment with `uv 0.13.1`, CPU torch, and the direct pins when missing), `WAYPOINT_SIX_MODE_TASKS` (default `wp_lin_status_01,wp_trap_wrong_owner_01`), `WAYPOINT_MATRIX_TASKS` (default every suite task), `WAYPOINT_TEXTCRAFT_SEEDS` (default `0..19`), `WAYPOINT_TEXTCRAFT_DEPTHS` (default `1,2,3`), `WAYPOINT_TRAVELPLANNER_COUNT` (default `50`; `180` = full validation), `WAYPOINT_TRAVELPLANNER_STRATEGIES` (default `direct,plan_solve`), `WAYPOINT_WORFBENCH_PER_SOURCE` (default `10`), `WAYPOINT_REPORT_DIR` (default `results/waypoint/`, gitignored).

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull this exact `main` into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, logs, or records. The evaluation drivers receive no secret.
3. Active state is local SSD under `/content/waypoint/`; the evaluation environment and caches live under `/content/` and are rebuilt per runtime (`provision_commands` fetches only what is missing). Durable records are under `MyDrive/toolsmith/records/<gpu>/waypoint/`: the part 1–4 folders plus `eval-gate.json`, `server-features/`, `six-mode-smoke/`, `autotune/<shape>-<policy>-autotune.json`, `matrix/<run_id>/` (with `matrix.json`, `matrix_units.jsonl`, one folder per mode) and `matrix/<gpu>-<shape>-<policy>.json`, `textcraft/`, `travelplanner/`, `worfbench/` (one folder per run and one `<gpu>-<shape>.json` summary each), and `report/`. Never mix T4 and L4 folders.
4. After a disconnect, rerun from the top. The matrix and each public run restore from Drive when the local copy is missing; durable blocks call no runner; completed units are verified and kept; recorded benchmark replies are served before any live call. Claim files are never mirrored.
5. `waypoint-report` reads both GPU folders from Drive; the GPU without records is `not_run`. Then run `steadyhand-server-stop` and `cleanup`.

Manual restore of a matrix into a fresh folder (never over active state), then replay one mode run:

```bash
mkdir -p /content/waypoint/matrix
cp -a /content/drive/MyDrive/toolsmith/records/t4/waypoint/matrix/wp5-matrix-t4-wide /content/waypoint/matrix/
```

```python
# In the notebook after waypoint-dag-smoke's definitions (node contexts need their factory):
from waypoint.replay import replay_run
print(replay_run('/content/waypoint/matrix/wp5-matrix-t4-wide/dag', WAYPOINT_SUITE,
                 context_factory=waypoint_smoke_context).as_dict())
```

## Independent user T4/L4 review checklist

1. Pull this Handoff commit, set the two secrets, run every cell from the top on a fresh T4, then separately on a fresh L4. Check the live Colab resource panel; no price is assumed.
2. Verify Qwen3-8B Q4_K_M, the GGUF/model revision and hash, tokenizer/template parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk, and `total_context = per_slot_context * total_slots`.
3. Review `server-features` and every autotune attempt in `autotune/<shape>-<policy>-autotune.json`: slot reduction preserved context, impossible cells are `did_not_fit`, no task was shortened, and the scored matrix's `frozen_config_hash` equals the record's `matrix_frozen_config`.
4. Inspect `waypoint-six-mode-smoke`: exact ids, each mode's `configuration_sha256` (intended differences only), native calls by purpose, PlanCheck, monitor verdicts, repair evidence, and replay, before the long cells.
5. Review the own matrix by shape and all six modes: negative results, planning overhead, first-plan validity, repair locality and discarded work, duplicate and irreversible effects, raw denominators, intervals, and every unpaired, unsupported, and infrastructure id.
6. Review TextCraft, TravelPlanner, and WorfBench only after `eval-gate.json`'s `eval_environment` and each cell's probe and cache checks pass. Keep subsets and local evaluator semantics explicit; a TravelPlanner subset is never full validation, and WorfBench scores are graph quality, not execution success.
7. Inspect CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive-lag samples, model-ready and CPU-ready utilization, ready-but-idle windows, correct tasks/minute, and whole-phase wall time per mode. Treat 95%/85% as targets and explain misses.
8. Keep `pinned` and `work_conserving` runs separate (`WAYPOINT_AFFINITY`); compare timings only within identical frozen shapes and concurrency (`timing_comparable`).
9. Disconnect and resume from Drive on a fresh kernel; confirm exact unit reuse and model-free replay. Generate `waypoint-report`, check every claimed value against raw manifests, and retain run ids, plans/diffs, journals, units/nodes CSVs, metrics, resource samples, utilization, public evidence, and reports.
10. Drain copies, verify local/Drive hashes, run `steadyhand-server-stop` and `cleanup`, then disconnect or delete the runtime. Independent review starts no new Handoff workflow.

### Run ids and evidence to retain

Suggested ids: `wp5-six-mode-smoke-<gpu>-<shape>`, `wp5-matrix-<gpu>-<shape>[-wc]` (mode runs `<id>-<mode>`), `wp5-textcraft-<gpu>-<shape>-d<depth>`, `wp5-travelplanner-<gpu>-<shape>-<strategy>`, `wp5-worfbench-<gpu>-<shape>-graph_planner`, plus every part 1–4 id. Retain per GPU: `eval-gate.json`, `server-features/`, `six-mode-smoke/`, `autotune/`, `matrix/` (each mode run's `manifest.json`, `run.jsonl`, `units.jsonl`, call logs, `journals/`, `artifacts/`, `evidence/`; the matrix's `matrix.json`, `matrix_units.jsonl`, `runtime.json`, `resource_samples.jsonl`), `textcraft/`, `travelplanner/`, `worfbench/` (`manifest.json`, `units.jsonl`, `calls.jsonl`, `evidence/`, `evaluation.json`), and `report/`. Do not commit generated records.

## Limitations, exclusions, and unrelated changes

- All live cells (parts 1–5) are unrun. CPU evidence comes from scripted clients, synthetic plans and turns, and synthetic benchmark stand-ins, never a model.
- Plan modes run the `clean` variant only; fault variants are `react`-only and listed `unsupported` for plan modes. Sandbox tasks are `unsupported` in every plan mode.
- The matrix mirrors and verifies each mode run after each block synchronously (between blocks, never during one), so Drive latency adds between-block time. One shared node pool per matrix is sized to the largest frozen `node_workers`; per-mode node-worker values are not applied separately inside the matrix (per-mode `max_parallel` is).
- Still untuned and recorded as such: judge slot policy, compactor (unused), repair workers, public-benchmark episode workers (TextCraft runs one seed at a time), WorfBench evaluator threads (fixed to the frozen CPU workers).
- TextCraft runs `adapt` depths only (depth 1 is the direct, ReAct-budget control), with AND decomposition and inventory-checked subgoals (no OR branches); goals follow the sorted recipe listing, so per-seed goals are not comparable with upstream's published runs.
- TravelPlanner runs two strategies (`direct`, `plan_solve`) and WorfBench one (`graph_planner`), each with its own closed output schema; these benchmarks are not run through all six own-suite modes. Their unit outcomes record prediction delivery only; scores come only from the pinned evaluators. The TravelPlanner database is upstream's Google Drive zip, pinned by hash; if upstream changes or removes it, the cell records `unsupported`.
- WorfBench per-item evaluator exceptions are recorded (`evaluator_error`, zero contribution) instead of aborting the whole evaluation as upstream would.
- A public unit that ends `infrastructure_retries_exhausted` is listed (`infrastructure_ids`) and never sent to an evaluator, so it can never score as an empty plan or an invalid prediction; the official TravelPlanner aggregate also requires none.
- The isolated environment's transitive packages are resolved at build time; only the direct pins (and the hub constraint) are enforced, and the probe records what resolved. Drivers need Python ≥3.11 (`-P`).
- Excluded stretch work: the plan-or-act router, vLLM/second planner/other models, LLMCompiler adapter, PDDL planner, critical-path-first scheduler, plan library, replay simulator, and training export.
- `tests/test_notebook_04.py::test_the_part8_cells_run_autotune_smoke_ablations_and_report_on_cpu_fakes` (Tidemark) is intermittent on CPU, before and after part 5 (see the CPU verification section).
- Unrelated dirty paths, not staged, modified, or reverted: `tmp-windows.ps1` (untracked) and `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py` (a working-tree edit made during this session by someone else; it is not part of either part 5 commit).

## Exact next action

The five-part implementation is delivered. The next action is the user's independent run of `notebooks/05_waypoint.ipynb` on a fresh T4 and a separate fresh L4 (checklist above). No further implementation part exists. A later request about a specific issue is a new task: bootstrap by reading this file and `git log -5 --oneline`, then run `.venv/bin/python -m pytest tests/test_notebook_05.py tests/test_waypoint_eval_runner.py -q` as the first check before touching the affected module, and accept on the part 5 exact local verification above.
