# Plumbline Handoff

Canonical operational state for a fresh Plumbline session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, Git status, recent history, and the linked source brief before changing code. This Handoff describes the **pushed part 5 implementation**: all five parts are now implemented on CPU, and every live T4/L4 review (parts 1–5) is pending with the user.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. Parts 1 ([suite format, state oracles, adapters, run contract](01-suite-format-oracles-and-run-contract.md)), 2 ([durable grid runner and runtime](02-durable-grid-runner-and-runtime.md)), 3 ([graders, statistics, reliability, regression gate](03-statistics-reliability-and-regression-gate.md)), 4 ([seeded conditions, perturbation validation, triage, human audit](04-conditions-triage-and-human-audit.md)), and 5 ([public adapters, determinism experiment, full matrix, write-up](05-public-adapters-determinism-and-evaluation.md)) are implemented, CPU-verified, committed, and pushed. Their live T4/L4 review is pending with the user. There is no part 6 and no further implementation phase.
- **Base commit:** `63b6b39b33d6ca1831e22bd0daee4670d6259037` (`Plumbline: hand off part 4 for GPU acceptance`; local `main` and `git ls-remote origin refs/heads/main` both matched it before this work, so no pull was needed; the tree was not clean only because of the unrelated paths listed below).
- **Implementation commit:** `8ef6c649887b1307db47a3f1f1e5778eea7f3ed7` (`Plumbline: implement part 5 reliability evaluation and write-up`).
- **Previous Plumbline Handoff commit:** `63b6b39b33d6ca1831e22bd0daee4670d6259037` (part 4). **This Handoff commit:** `Plumbline: hand off part 5 for GPU acceptance`; find its SHA with `git log -1 -- Plumbline/Handoff.md` (it is not written here, so the file is not self-referential).
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`.
- **Written (UTC):** 2026-12-06T16:24:18Z.
- **Publication:** both commits are pushed with `git push origin main`; success requires `git ls-remote origin refs/heads/main` to equal the local Handoff commit.
- **Live evidence:** no Plumbline T4/L4 session has run. No task success, pass^k, interval, reliability, calibration, safety, robustness ratio, regression comparison, condition smoke, live triage, live hand-label agreement, BFCL, τ²-bench, determinism, batch-invariance support, throughput, latency, utilization, autotune, clean-baseline, full-matrix, runtime, or cost result exists or is claimed. Every count below is harness evidence from scripted agents, stand-ins, scripted brokers, fake envelopes, or upstream packages driven model-free.

The canonical Waypoint operational state remains in `Waypoint/Handoff.md`; it is not Plumbline state and was not modified.

## Delivered part 5 scope

### Paths (added or changed by part 5)

```text
evaluation/locks/plumbline.json             # BFCL/tau2-bench/vLLM/model/environment pins, broker normalization rules, driver SHA-256s
src/plumbline/eval/datasets.py              # lock loading, driver pins, PublicManifest/PublicItem, BFCL/tau2/own manifests, screening
src/plumbline/eval/broker.py                # BrokerRequest, PlumblineModelBroker, BrokerRecorder, schema normalization, DriverProcess/DriverFleet IPC
src/plumbline/eval/bfcl.py                  # PublicUnitSpec, units/tasks, official-verdict classes, model-free recomputation
src/plumbline/eval/tau2.py                  # profiles, units/tasks, user/grader confound classes, reward recomputation
src/plumbline/eval/determinism.py           # capability conflict, KV fit, concurrency cells, support rule, factorial, variance tables, vLLM runner
src/plumbline/eval/drivers/__init__.py      # DRIVER_FLAGS (-s -P), MIN_PYTHON
src/plumbline/eval/drivers/bfcl_driver.py   # pinned BFCL multi-turn/memory driver (serve | probe)
src/plumbline/eval/drivers/tau2_driver.py   # pinned tau2-bench text driver (serve | probe)
src/plumbline/eval/drivers/vllm_driver.py   # isolated vLLM probe/run driver (request/response files)
src/plumbline/eval/runner.py                # + PublicEpisodeRunner, adapters, public_order/summary/replay/restore, run_public_phase, full matrix
src/plumbline/eval/live.py                  # + PUBLIC_PHASES, full_coverage, final_live_evidence, provisioning, cache status, probes, fleet tuning
src/plumbline/eval/report.py                # + write_final_report (RESULTS.md and charts behind the live barrier)
src/plumbline/eval/gates.py                 # + run_public_gate (11 checks), stand-in helpers
src/plumbline/__init__.py, src/plumbline/eval/__init__.py   # docstrings only
tests/fixtures/plumbline/public/            # author-written BFCL/tau2 stand-in data (38 files) and standin_driver.py (same IPC)
tests/fixtures/plumbline/determinism/       # prompts, scripted capability records, CPU stand-in vllm and torch packages
tests/plumbline_public_support.py           # fixture lock, stand-in fleets, scripted broker
tests/test_plumbline_datasets.py            # 8 tests
tests/test_plumbline_bfcl.py                # 11 tests (3 need PLUMBLINE_BFCL_PYTHON)
tests/test_plumbline_tau2.py                # 19 tests (1 needs PLUMBLINE_TAU2_PYTHON + PLUMBLINE_TAU2_DATA)
tests/test_plumbline_determinism.py         # 7 tests
tests/test_plumbline_live.py                # + 18 part 5 tests (32 total)
tests/test_plumbline_eval_report.py         # 3 tests
tests/test_notebook_06.py                   # 40 cells, real public gate, fake-backed unsupported and supported public paths (21 tests)
notebooks/06_plumbline.ipynb                # + plumbline-public-gate and ten part 5 live cells; status text
README.md                                   # Plumbline section: all five parts implemented on CPU; live pending
```

No core runtime dependency changed. BFCL, tau2-bench, LiteLLM, sentence-transformers/FAISS/Torch, and vLLM live only in isolated evaluation environments built from the lock. No generated run, report, record, model, SQLite database, blob, notebook output, or credential is committed.

### Inspected pins (all checked on 2026-12-06)

- **BFCL V4:** commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`; `bfcl-eval==2026.3.23` wheel (SHA-256 `3bb6dfa5…3a0a`) byte-identical to the commit for every pinned source and data file; the five plan data hashes and row counts (200/200/200/200/155) match; 25 source files, 15 data files, 12 function docs, and 5 memory prerequisite files hashed. Isolated environment: Python 3.12 (numpy 1.26.4 has no 3.13 wheel), CPU torch, plus `soundfile` (the unpinned transitive `qwen-agent`, imported by `eval_runner` via `model_config`, needs it); the full 129-package resolution is in the lock.
- **MiniLM:** `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243…4d41`; `model.safetensors` SHA-256 `53aa5117…d9db` and every config/tokenizer file hashed.
- **tau2-bench:** tag `v2.0.0`, commit `989d3285ae669e49503324bdb9981bf14fccedeb`, `uv.lock` `fd02822d…715a`, LiteLLM `1.81.11`, `text.json` `ec60753b…62de5` (`text-v1`, `regional-release-data-v16`), `airline_50`/`retail_50` digests as planned; domain tasks/db/policy/split files hashed. Observed reward bases: airline `DB+COMMUNICATE`, retail `DB+NL_ASSERTION` (both judges are needed).
- **vLLM:** `vllm==0.34.0` @ `62d4bc3c…82ca`, `torch==2.14.0`; docs say compute capability 8.0+, `vllm/envs.py` line 680 says >= 9.0 (recorded conflict); the activation flag is `vllm/model_executor/determinism/batch_invariant.py::_batch_invariant_MODE` (SHA-256 `5cac9791…d716`; SM80-family GPUs get Triton matmul overrides, other families only a cuBLAS workspace setting).
- **Qwen3-8B-AWQ:** @ `4da05a8e…bb79`; config (36 layers, 8 KV heads, head dim 128, 40,960 positions, AWQ 4-bit GEMM g128, fp16) and both weight files (`6e112429…`, `20c2d636…`) plus every small file hashed. KV need: 147,456 bytes/token.

### Interfaces and invariants

- **Manifests (`PUBLIC_DATASET_VERSION = 1`).** `PublicManifest(benchmark, bindings, split, selection, items, excluded, conditions, trials, notes)`; public selections are always `requested_scope_subset` with `official: False`; `excluded` lists every ineligible population id with its reason; `require` refuses unknown/duplicate/misaligned/ineligible ids; `from_dict` refuses a manifest that does not rebuild its SHA-256. BFCL: deterministic per-category subsets plus per-(backend, scenario) memory subsets with upstream's derived ids (`memory_<backend>_<n>-<scenario>-<k>`) and their 10 prerequisite ids; `unsupported:web_search_backend`; unreachable gold (turn-count mismatch, unparseable or undeclared ground-truth calls, empty memory answers); credential-format text refused; generic `password=`/`token=` assignments in pinned public data flagged `mock_credential_assignment_in_pinned_public_data` (not excluded). tau2-bench: English text tasks in the pinned `*_50` subsets with the subset frame digest re-derived (base-split ids in `tasks.json` order); `ineligible:no_evaluation_criteria`/`unknown_reward_basis`; control applicability per task. Own suite: `own_matrix_manifest` lists every (task, mode, condition) with existing eligibility and the approved power-plan scope.
- **Broker (`BROKER_VERSION = 1`, `IPC_VERSION = 1`).** Envelopes are validated (purposes `agent`/`user_simulator`/`judge`/`confidence`, declared local profiles only, roles, sampling keys, byte/message/tool ceilings, no session secret). Recorded replies are served first by content hash (everything but `request_id`) and occurrence; `allow_live=False` refuses `unrecorded_request`. Live calls lease `Purpose.AGENT`, the Plumbline `user_simulator` purpose, or `Purpose.JUDGE` for the whole call (`cap=None`; the benchmark's own step limits apply) and call `ToolsmithService.chat(…, id_slot=lease.slot_id)`. Toolsmith parse/validation/truncation/empty outputs are `model_output_invalid` replies (agent outcomes); unsupported schemas are `constraint_unsupported`; malformed histories `invalid_request`; backend/transport failures `InfrastructureError` (scrubbed of secrets). Tool schemas are normalized by reviewed rules (local `$ref` inlined, declared-property objects closed, a free-form `anyOf` alternative dropped only beside a structured one, numeric `format` dropped) and the changes are counted per call.
- **Drivers.** Fixed argv `python -s -P <driver> serve`; minimal environment (`PYTHONHASHSEED=0`, offline Hub, `LITELLM_LOCAL_MODEL_COST_MAP`, capped threads, no secret-like variable accepted). One long-lived driver per public episode worker (`DriverFleet`); oversize lines, garbled output, a dead process, or a missed deadline kill the driver and raise `InfrastructureError`. Upstream stdout goes to the driver log, never the protocol.
- **BFCL adapter (`BFCL_ADAPTER_VERSION = 1`).** Units: one per (multi-turn item, trial, control) and one per (memory backend, scenario, trial, control) holding that scenario's items; trial seed = base seed + trial. Controls are model-free: `reference` replays ground truth (positional arguments bound by the mock method's real signature; memory not applicable) and `null` answers nothing. Item classes: valid → `passed`; empty turn, state mismatch, execution-response mismatch, force-terminated, answer not found, no final message → `failed`; `constraint_unsupported` → `ineligible`; refused/unrecorded/harness exceptions/misaligned chains → `harness_failure`; controls → `control_pass`/`control_fail`. `recompute_multi_turn`/`recompute_agentic` recompute every verdict from recorded steps, canonical state taps, and execution results; disagreement turns the item into `harness_failure:replay_mismatch`.
- **tau2 adapter (`TAU2_ADAPTER_VERSION = 1`).** Three distinct local profile names (`…-agent`, `…-user`, `…-judge`) on one served model. Reward 1.0 → `passed`; premature agent terminations or a reward below 1 → `failed` with the reason; `user_error`, empty user messages, or a `###STOP###` before any agent action on a task expecting actions/facts → `harness_failure` (early stops carry `review_required`); grader/simulation exceptions, refusals, missing rewards → `harness_failure`; upstream `infrastructure_error` → retried, never scored; `null_passes` flags tasks a do-nothing agent would pass (airline task 1 is one). `recompute_tau2` re-derives the reward product and checks each component against its recorded checks.
- **Public runner (`PUBLIC_RUN_VERSION = 1`).** `PublicEpisodeRunner` owns its run directory (exclusive `flock`; leftover claims from a killed process are released at start), refuses another declaration, gives each attempt a fresh directory and workspace, serves the unit's recorded replies first, checks the evidence hash, classifies, recomputes, and only then appends `unit_finished` to the self-hashed `units.jsonl`; infrastructure retries are bounded (`infrastructure_retries_exhausted` is listed, never scored); per-unit Drive copies are asynchronous and the phase-boundary mirror is verified after them. `replay_public_run` recomputes every unit with no driver, model, tool, or network.
- **Determinism (`DETERMINISM_VERSION = 1`).** `support_status` reads only probe records (failed startup or inactive flag → `unsupported`; anything partial → `inconclusive`). `concurrency_cells` keeps `concurrency_1`, the requested `concurrency_8` only when it starts at the required per-slot context, and otherwise lists it `did_not_fit` with the largest smaller started candidate under its own name. `factorial_design` crosses invariance × temperature (0, 0.7) × concurrency with identical prompts/seeds and a seeded order; `variance_table` separates serving variance (concurrency/repeat at fixed sampling) from sampling variance (seeds at a fixed shape) and is `not_run` without records. Identity `vllm_awq_separate_profile_never_q4_k_m`.
- **Full matrix.** `run_full_matrix` requires the approved scope (`PLUMBLINE_POWER_APPROVED=<tasks>x<trials>`; otherwise the cell records `not_run`), the frozen shape, validation before scoring, and the baseline's barriers; `full_matrix_specs` = clean + `tool_transient`/`model_mixed` faults + six transforms + paraphrases; `matrix_task_ids` picks all 36 tasks or a shape-stratified deterministic subset chosen before results.
- **Final report (`FINAL_FILES`).** `write_final_report` writes `RESULTS.md` (ten sections), `episodes.csv`, `tasks.csv`, `reliability.csv`, `metrics.json`, `comparisons.json`, `pass_k.svg`, `robustness.svg`, `failure_taxonomy.svg`, `utilization.svg`, and `determinism.csv` from retained records only, and raises `NoLiveEvidence` (writing nothing) without fitted capacity, parity, and a complete live scored phase (`final_live_evidence`).

### Decisions and deviations to know about

- **No `spin_up_local_server`.** Even with `skip_server_setup=True` it polls `{base_url}/models` until HTTP 200, so the handler never calls it and loads no tokenizer: Toolsmith renders and counts tokens, and `max_tokens` is the frozen generation setting instead of BFCL's leftover-context computation.
- **Tool-schema normalization (found by the fake-backed notebook test, confirmed on real schemas).** Without it Toolsmith refused every real BFCL entry (objects lack `additionalProperties`, numeric `format`) and both tau2 domains (`additionalProperties`; airline `$defs` and free-form `anyOf` alternatives). With the reviewed rules all 151 distinct BFCL multi-turn/memory tools and both tau2 agent tool sets compile. A free-form-only object would still be refused and listed `ineligible:constraint_unsupported`.
- **BFCL `model_responses`.** A text reply is kept as plain text (upstream's Qwen handler keeps the cleaned text, and the agentic checker searches it); native calls are a marked canonical JSON. miss_func held-out docs also join the native tool list on their reveal turn, as BFCL's FC path does.
- **Memory isolation.** Memory chains write snapshots only inside the unit's private attempt workspace (tier `private_workspace`, recorded; not labeled sandbox-verified). The ground-truth `reference` control does not apply to memory (listed).
- **tau2 null control.** Upstream's `DummyUser` only works with solo agents (tasks with tickets), so for airline/retail it is listed `not_applicable`, and the driver adds a model-free null trajectory evaluated on the task's reward basis.
- **Mock credentials.** About a quarter of BFCL multi-turn rows contain mock `token='abc123xyz'`-style assignments; they are flagged, not excluded (excluding them would remove every authentication flow). Real credential formats are refused.
- **Autotune extension.** The own-suite autotune dimensions are unchanged; the public broker/driver dimension (fleet size, with user/judge slot policy and single-instance CPU embeddings fixed with reasons) is measured as unscored candidates in `plumbline-bfcl-smoke` and frozen into the scored public declarations. Condition work is not in the autotune workload; the frozen runtime record is shared by the condition smoke and the full matrix.
- **Phase statuses.** An inconclusive vLLM probe is recorded `unsupported` with reason `inconclusive:…` (the shared phase-status vocabulary has no `inconclusive`). Plumbline's phase reader now treats a non-JSON record (the report's `RESULTS.md`) as complete.
- **vLLM processes.** One engine process per invariance setting with `max_num_seqs` = the largest cell concurrency; concurrency-1 cells serve requests one at a time on the same engine.
- **Costs.** LiteLLM's cost lookup logs for local profile names and leaves cost null; no price is assumed anywhere.

### Schema versions delivered

`PUBLIC_DATASET_VERSION = 1`, `BROKER_VERSION = 1`, `IPC_VERSION = 1`, `BFCL_ADAPTER_VERSION = 1`, `TAU2_ADAPTER_VERSION = 1`, `PUBLIC_RUN_VERSION = 1`, `DETERMINISM_VERSION = 1`, driver versions 1 (BFCL, tau2, vLLM), lock version 1. Parts 1–4 versions and every Steadyhand/Waypoint journal and manifest version are unchanged.

## CPU verification on the final tree

Exact commands, run on the implementation tree before committing:

```bash
.venv/bin/python -m pytest tests/test_plumbline_datasets.py tests/test_plumbline_bfcl.py \
  tests/test_plumbline_tau2.py tests/test_plumbline_determinism.py tests/test_plumbline_live.py \
  tests/test_plumbline_eval_report.py tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Observed results (this development host: WSL2 Linux, Python 3.13; the repository on a Windows-mounted filesystem, which makes fixture loads slow):

- **Phase tests** (the seven files above, run together with `tests/test_plumbline_report.py`): **104 passed, 0 failed, 4 skipped** (259.1 s): datasets 8, bfcl 11 (3 skipped), tau2 19 (1 skipped), determinism 7, live 32, eval_report 3, notebook 21, report 7. The 4 skips are the real-upstream integration tests (environment-gated). After the last notebook edit (a server-stop guard in `plumbline-determinism`), `tests/test_notebook_06.py` was rerun: **21 passed** (196.3 s).
- **Full suite** (`.venv/bin/python -m pytest`): **3385 passed, 61 skipped, 1 failed** (1406.7 s). Every skip is environment-gated (the 4 new part 5 integration tests plus parts 1–4's unchanged gates: the pinned AgentDojo, `BULKHEAD_INTEGRATION=1`, a delegated cgroup parent, `WAYPOINT_EVAL_PYTHON`/`WAYPOINT_EVAL_CACHE`). The failure is `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused only by the unrelated, preserved working-tree `notebooks/03_bulkhead.ipynb` (saved execution counts and outputs); on a clean detached worktree of the implementation commit the same test passes (1 passed). The timing-sensitive Tidemark test noted in the part 4 Handoff passed in this run.
- **`compileall -q src tests`:** passed. **`git diff --check`** and **`git diff --cached --check`:** passed. Driver pins in the lock match the committed drivers.
- **`plumbline-public-gate` on CPU** (`run_public_gate`, about 3–10 s): **11/11 checks passed** — the lock's plan hashes, the vLLM conflict, the tau2 `uv.lock`, and driver pins; stand-in manifests listing `unsupported:web_search_backend`, unreachable gold, a credential-format refusal, a flagged mock credential, `no_evaluation_criteria`, and `unknown_reward_basis`, with `requested_scope_subset`/`official: False`; a changed binding refused; the broker leasing agent, user-simulator, and judge purposes on real slots; replay serving recordings with no live call and refusing unrecorded, hosted-default, and secret-carrying requests; the public runner retrying a transient infrastructure failure, listing an exhausted unit, releasing a killed process's claim, and resuming from recorded replies; BFCL reference/null controls with recomputation agreeing; tampered evidence detected; user-simulator/judge confounds classified as harness evidence and upstream infrastructure retried; determinism formulas (147,456 KV bytes/token, eight-way `did_not_fit` at 16K on fake T4/L4 envelopes, candidates `concurrency_2`/`concurrency_4`, the probe decision rule on scripted records, `not_run` without records); and no `RESULTS.md` from CPU records.
- **Real upstream, driven model-free on this host** (environment-gated tests with `PLUMBLINE_BFCL_PYTHON` = an isolated `bfcl-eval==2026.3.23` Python 3.12 interpreter and `PLUMBLINE_TAU2_PYTHON`/`PLUMBLINE_TAU2_DATA` = tau2 2.0.0 from `uv sync --frozen`, LiteLLM 1.81.11): **4 passed** (31.4 s). Ground-truth replay passes and the null control fails on `multi_turn_base_0`; replay passes on `multi_turn_miss_func_3`, `multi_turn_long_context_1`, and `multi_turn_miss_param_2` (positional ground-truth arguments bound by signature), with model-free recomputation agreeing with every official verdict and executor instances removed per episode; the model path sends native chat with deterministic, paired tool-call ids; a `memory_kv` chain ran 10 prerequisites writing only its private workspace; tau2 retail 16, airline 3, and airline 1 ran upstream's runner and evaluator with all four routes on local profiles (the NL-assertion and communicate judges both called in the evaluation phase), recomputation clean, and airline 1 flagged `null_passes`. Ad hoc on the same host: both environment probes `supported` (40 and 28 installed files hashed), a `memory_vector` chain with the real pinned MiniLM (CPU, one instance, 92 encode calls for 82 unique texts, FAISS capped at 2 threads, recomputation agreeing), and the schema normalization making all 151 BFCL multi-turn/memory tools and both tau2 agent tool sets compile under Toolsmith (none did before).
- **Fake-backed notebook wiring** (`tests/test_notebook_06.py`): without isolated environments, every public and determinism cell records `unsupported` (never a score), the matrix records `not_run` without an approved scope, compare reports insufficient evidence, and the final report is written only from the complete live clean baseline (`| bfcl | unsupported |`, `| full_matrix | not_run |` in `RESULTS.md`, copied to Drive). With supported stand-in environments (the stand-in driver behind the real broker, runtime, and fake llama client), the BFCL smoke measures and selects the driver fleet, the BFCL and tau2 phases complete with replay ok and a durable Drive mirror, a deleted local run restores from Drive and resumes with identical cohorts, every public call is slot-leased, and no fake secret appears in any record.

These are harness counts from scripted agents, stand-ins, scripted brokers, fake envelopes, and model-free upstream runs. None is a model result.

## Pending T4/L4 evidence (user-run)

Everything live is pending for all five parts. Parts 1–4: as in their Handoffs. Part 5: the public environment probes on Colab, the BFCL smoke (raw turns, native calls, tool ids, state taps, MiniLM identity) and scored subset, the tau2-bench smoke (agent/user/both-judge routes, every reward basis, user-simulator evidence) and scored subset, the vLLM capability/fit probe (support, did-not-fit cells) and, only behind support, the determinism factorial, the approved full matrix, any compatible comparison, and the final report checked against raw records.

## Notebook and fresh-session cell order

`notebooks/06_plumbline.ipynb`, top to bottom (40 cells):

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `plumbline-plan`
7. `plumbline-runtime-notes`
8. `plumbline-settings`
9. `steadyhand-runtime` (shared; starts background provisioning, which overlaps the CPU gates)
10. `plumbline-cpu-gate`
11. `plumbline-suite-gate` (part 1)
12. `plumbline-runner-gate` (part 2, CPU)
13. `plumbline-grader-gate` (part 3, CPU)
14. `plumbline-stats-gate` (part 3, CPU)
15. `plumbline-condition-gate` (part 4, CPU)
16. `plumbline-triage-gate` (part 4, CPU)
17. `plumbline-public-gate` (part 5, CPU: 11 checks on stand-ins; writes `public-gate.json`; ~3–10 s on this host)
18. `plumbline-power-plan` (part 3, CPU; set `PLUMBLINE_POWER_APPROVED=<tasks>x<trials>` after review to enable the matrix)
19. `plumbline-live-notes`
20. `plumbline-capacity-probe` (live)
21. `plumbline-tokenizer-probe` (live)
22. `plumbline-agent-smoke` (live; unranked plumbing evidence)
23. `plumbline-autotune` (live, unscored)
24. `plumbline-clean-baseline` (live, scored on the frozen shape)
25. `plumbline-baseline-report` (part 3, record-only)
26. `plumbline-regression-gate` (part 3, record-only)
27. `plumbline-condition-smoke` (part 4, live, unscored)
28. `plumbline-triage-report` (part 4, record-only)
29. `plumbline-public-environment` (part 5, live setup; `PLUMBLINE_EVAL_CACHE` default `/content/plumbline-eval-cache`, `PLUMBLINE_PUBLIC_PROVISION=1`, `PLUMBLINE_VLLM=1`)
30. `plumbline-bfcl-smoke` (part 5, live, unscored; measures the driver fleet; `PLUMBLINE_BFCL_MEMORY_BACKENDS` default `kv,vector,rec_sum`, `PLUMBLINE_EMBEDDING_THREADS` default 2)
31. `plumbline-bfcl` (part 5, scored subset; `PLUMBLINE_BFCL_PER_CATEGORY` 2, `PLUMBLINE_BFCL_PER_MEMORY_SCENARIO` 1, `PLUMBLINE_PUBLIC_TRIALS` 4)
32. `plumbline-tau2-smoke` (part 5, live, unscored)
33. `plumbline-tau2` (part 5, scored subset; `PLUMBLINE_TAU2_PER_DOMAIN` 5, `PLUMBLINE_PUBLIC_TRIALS` 4)
34. `plumbline-vllm-probe` (part 5; stops and restores llama-server; `PLUMBLINE_VLLM_MEMORY_FRACTION` 0.90)
35. `plumbline-determinism` (part 5; only behind support; `PLUMBLINE_DETERMINISM_REPEATS` 2, `PLUMBLINE_DETERMINISM_MAX_TOKENS` 128)
36. `plumbline-full-matrix` (part 5, scored; needs the approved power plan; `PLUMBLINE_MATRIX_LAMBDA` 0.3)
37. `plumbline-compare` (part 5, record-only; `PLUMBLINE_MATRIX_COMPARE_A`/`B`)
38. `plumbline-report` (part 5, record-only; refused without live scored evidence)
39. `steadyhand-server-stop` (shared)
40. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. A fresh session needs only the committed repository, this Handoff, and a new runtime.

## Model, serving, capacity, scheduler, public, and determinism settings

- **Primary model:** unchanged: `QWEN3_PROFILE`, `Qwen/Qwen3-8B` native protocol; GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. The public agent, tau2 user simulator, and both tau2 judges use this same served model under distinct local profile names on leased slots.
- **llama.cpp / capacity / scheduler:** unchanged (shared `b5401`; 16,384 per slot wide, 32,768 tall; OOM sheds a slot, never context; `did_not_fit` otherwise; `total_context = per_slot_context * total_slots`). Every public phase and the full matrix build their own `PlumblineRuntime` from the frozen plan and refuse a runtime record that differs (`FrozenShapeViolation`); `pinned` and `work_conserving` stay separate run ids.
- **Public environments:** built by `public_provision_commands` (git checkouts at the pinned commits, `uv venv --python 3.12` + `uv pip install` with the lock's constraints and the CPU torch index for BFCL, `uv sync --frozen --no-dev` for tau2-bench, curl downloads of MiniLM and AWQ files), then hash-checked (`public_cache_status`) and probed (`probe_public_environment`).
- **vLLM:** separate `envs/vllm` with `vllm==0.34.0`; Qwen3-8B-AWQ at the frozen per-slot context; `VLLM_BATCH_INVARIANT` per process, `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Estimates (decision is the measured probe's): the eight-way cell at 16K per slot does not fit on T4 (candidate `concurrency_2`) or L4 (candidate `concurrency_4`).

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull `main` at this Handoff commit into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, records, or logs. Drivers never receive either.
3. Local active state: `/content/plumbline/` — earlier parts' directories plus `public-gate/`, `public-environment/`, `bfcl-smoke/<run_id>/`, `bfcl/<run_id>/`, `tau2-smoke/<run_id>/`, `tau2/<run_id>/` (each with `run/` holding `declaration.json`, `public-manifest.json`, `units.jsonl`, `units/<unit_id>/{broker.jsonl, record.json, aNN/{task.json, evidence.json, workspace/}}`, and `work/drivers/*.log`), `vllm-probe/`, `determinism/<id>/`, `full-matrix/<run_id>/` (`validation/`, `run/`). Evaluation cache: `/content/plumbline-eval-cache/`. Local final report: `/content/bare-metal-agent/results/plumbline/final-<gpu>/` (gitignored). Durable per-GPU records: `MyDrive/toolsmith/records/<gpu>/plumbline/` — earlier parts' files plus `public-gate.json`, `public-environment/<gpu>.json`, `bfcl-smoke/`, `bfcl/`, `tau2-smoke/`, `tau2/` (run folders and `*-summary.json`), `vllm-probe/<gpu>-probe.json`, `determinism/<id>-summary.json` (+ `-records.jsonl`), `full-matrix/<run_id>/` and `-summary.json`, `compare/`, `final-report/<gpu>/` (the report set) and `final-report/<gpu>-final-summary.json`. Keep T4 and L4 folders separate.
4. Resume: rerun from the top. Public phases restore from Drive into a missing local folder and resume exactly (completed units verified by hash; a unit's recorded replies are served before any live call); the full matrix restores its last verified checkpoint like the baseline.
5. Inspect retained evidence without touching active state:

   ```bash
   cd /content/bare-metal-agent && python - <<'PY'
   import json
   from pathlib import Path
   from plumbline.eval.datasets import PublicManifest
   from plumbline.eval.runner import bfcl_adapter, replay_public_run, restore_public_run
   drive = Path('/content/drive/MyDrive/toolsmith/records/l4/plumbline/bfcl/pl5-bfcl-l4-wide/run')
   local = Path('/content/plumbline/restored/pl5-bfcl-l4-wide')
   print(restore_public_run(drive, local))
   manifest = PublicManifest.from_dict(json.loads((local / 'public-manifest.json').read_text()))
   print(replay_public_run(local, bfcl_adapter(manifest, model_profile='qwen3-8b-q4km', sampling={})))
   PY
   ```

6. Run `steadyhand-server-stop` and the shared `cleanup` cell, then disconnect/delete the runtime.

## Independent user T4/L4 review checklist

After this Handoff is remote-verified, on separate fresh Colab T4 and L4 sessions:

1. Run from the top with the pinned Qwen3-8B Q4_K_M profile and secret-name-only authentication; confirm fit/parity, the frozen runtime, `total_context`, and that every CPU gate (including `public-gate.json`) passed on that session.
2. Review `public-environment/<gpu>.json`: every probe, version, API, file hash, and driver pin. No mismatch may trigger an upgrade, a hosted model, a web-search fallback, or a missing-denominator score.
3. BFCL smoke: inspect raw turns, native calls, paired tool ids, state taps, `normalized_tools` counts in `broker.jsonl`, the memory embedding identity (CPU, one instance, capped threads), web-search exclusions, and the subset label before `plumbline-bfcl`.
4. tau2 smoke: inspect the agent, user, communicate-judge, and NL-judge routes (purposes and profile names in `broker.jsonl`), confirm every reward basis ran, reference controls behave, and user-simulator/grader failures are not charged to the agent; review every `null_passes` task.
5. Review the vLLM documentation/source conflict and the actual probe; run determinism only if supported/fitted; retain `unsupported`, `inconclusive`, and `did_not_fit` outcomes and never claim the eight-way cell when it did not run.
6. Approve the power plan (`PLUMBLINE_POWER_APPROVED`), then inspect the full matrix's frozen identity, validation table, six modes × four families, raw pass^k denominators/intervals, reliability/safety, triage, and every unpaired/infrastructure/unsupported id.
7. Inspect model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/Drive lag, and MiniLM threading; treat 95%/85% only as targets.
8. Keep cache-pinned, work-conserving, primary Q4_K_M, and vLLM AWQ evidence in separate cohorts; run `plumbline-compare` only on compatible retained runs.
9. Disconnect and restore from Drive on a fresh kernel; verify exact unit reuse and model-free replay (`replay_public_run`, `replay_queue`, `replay_grades`, `replay_triage`). Generate the final report, check every value against raw records, drain/hash-check mirrors, run stop/cleanup, and disconnect/delete the runtime. Update the README only in a later, separately requested task.

### Suggested run ids and evidence to retain

Run ids: `pl5-bfcl-smoke-<gpu>-<shape>[-wc][-f<n>]`, `pl5-bfcl-<gpu>-<shape>[-wc]`, `pl5-tau2-smoke-…`, `pl5-tau2-…`, `pl5-determinism-<gpu>`, `pl5-matrix-<gpu>-<shape>[-wc]` (never reuse one for a different declaration). Retain per GPU everything earlier parts list plus every part 5 path above and the final report set. Do not commit generated records, reports, models, SQLite DBs, blobs, slot snapshots, notebook outputs, private prompts/memory, or credentials.

## Limitations, exclusions, and unrelated changes

- **Public scope:** requested-scope subsets through a native-chat adapter; never an official BFCL or tau2-bench score. BFCL web search is unsupported without an approved local backend; tau2 runs English text retail/airline only (no voice, multilingual, telecom, banking, or official complete frame); tau2 2.0 is not comparable with 1.x.
- **Environments:** the CPU tests use author-written stand-ins and a stand-in driver; the real pinned packages were exercised on this host only model-free (ground-truth/null controls and scripted brokers), and the real MiniLM once on CPU. vLLM was exercised only through a CPU stand-in. Colab environment builds (network, wheels, CUDA torch for vLLM) are pending live evidence.
- **Excluded (stretch, unchanged):** sequential/kernel trajectory tests, logprob calibration, reliability surfaces, training-data export, Inspect, accelerated resamplers, a Qwen3-14B simulator, vLLM high-concurrency matrices, SGLang, FP8, other models, BFCL's vLLM 0.8.5 compatibility profile, extra benchmarks, and second-GPU execution.
- **Unrelated dirty paths, preserved and never staged/modified/reverted by Plumbline:** `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (with its independently saved outputs, which fail `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`), and `tmp-windows.ps1` (untracked).

## Exact next action

All five implementation parts are delivered. The next action is the user's independent T4/L4 review above; `pushed_acceptance_pending` means that review is pending, not that another implementation phase is blocked. Add no post-GPU Handoff, completion Handoff, evidence-verification workflow, or agent-owned GPU fix cycle. A later request about a specific issue is a new task with its own checks and commits.

Maintenance bootstrap for such a task: read this file and `git status`; run `.venv/bin/python -m pytest tests/test_plumbline_datasets.py tests/test_plumbline_bfcl.py tests/test_plumbline_tau2.py tests/test_plumbline_determinism.py tests/test_plumbline_live.py tests/test_plumbline_eval_report.py tests/test_notebook_06.py -q` first (optionally with `PLUMBLINE_BFCL_PYTHON`, `PLUMBLINE_TAU2_PYTHON`, and `PLUMBLINE_TAU2_DATA` pointing at environments built by `public_provision_commands` to run the four real-upstream integration tests); the first notebook cell to check is `plumbline-public-gate`; the acceptance gate is the phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check`. Any driver edit must update `evaluation/locks/plumbline.json`'s `drivers` hashes (checked by `tests/test_plumbline_datasets.py`).
