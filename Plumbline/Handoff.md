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

## Switchboard planning checkpoint (next unfinished project)

This section is the canonical fresh-session pointer for the next project. It does not replace or reinterpret any Plumbline commit, delivered scope, verification count, pending review, or limitation above.

- **Status:** `planning_only_uncommitted`. Switchboard has five plan documents, one notebook scaffold, and notebook/plan tests. There is no `src/switchboard/` runtime package, no implementation commit, no implementation-phase Handoff commit, and no push for this planning-only update. The Plumbline status remains `pushed_acceptance_pending` as documented above.
- **Base commit:** `74151e2fb82207a7795adae0fe3364f53255e503` (`Plumbline: hand off part 5 for GPU acceptance`).
- **Switchboard implementation commit:** none; planning documents alone do not trigger an implementation-phase commit/push.
- **Previous Plumbline Handoff commit:** `74151e2fb82207a7795adae0fe3364f53255e503`; this planning checkpoint is an uncommitted edit to that file.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; do not create a feature branch.
- **Written (UTC):** 2026-12-08T07:47:07Z.
- **Live evidence:** no Switchboard live GPU run was performed and no live metrics are claimed. T4/L4 evidence is pending. No implementation, model quality, pass^k, overhead, concurrency, utilization, MAST agreement, MARBLE score, router result, runtime, or cost is asserted.

### Delivered planning scope and pending implementation

```text
Switchboard/01-actor-kernel-and-runtime.md
Switchboard/02-supervision-briefs-and-security.md
Switchboard/03-orchestrator-artifacts-ledger-verifier.md
Switchboard/04-five-topologies-and-task-suite.md
Switchboard/05-matrix-mast-marble-router-and-report.md
notebooks/07_switchboard.ipynb
tests/test_notebook_07.py
README.md
Plumbline/Handoff.md
```

The five plans cover the actor kernel, supervision/Brief/security, orchestrator/artifacts/ledger/verifier, all five topologies/task suite, and frozen matrix/MAST/MARBLE/router/report. The README names the integration boundary and honest pending status. `Switchboard/Handoff.md` does not exist yet; the part 1 implementation will create it before the user's GPU run, with status `pushed_acceptance_pending` only after its commits are pushed and remote-verified.

**Next unfinished implementation part:** [Switchboard part 1, actor kernel and runtime](../Switchboard/01-actor-kernel-and-runtime.md). Implement all five parts in dependency order. Part 1's acceptance activities are 50 scripted agents exchanging 10,000 messages with bounded evidence and a planted wait-cycle reported as `deadlock`; these are future checks, not current results.

### Notebook and fresh-session cell order

`notebooks/07_switchboard.ipynb` is a 14-cell planning scaffold. For a fresh T4 or L4 after part 1 is implemented and its Handoff is remote-verified, use the committed version at that Handoff and run top to bottom. The current scaffold order is:

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `switchboard-plan`
7. `switchboard-runtime-notes`
8. `switchboard-settings`
9. `steadyhand-runtime` (shared; starts background provisioning)
10. `switchboard-cpu-gate` (real existing-component CPU gate)
11. `switchboard-live-notes`
12. `switchboard-live-status` (planning status only)
13. `steadyhand-server-stop` (shared)
14. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. The gate imports no Switchboard package and executes only existing components: 60-task Steadyhand validation, three golden replays, two scripted episodes plus replay, one existing tool grammar, Bulkhead narrowing, the 36-task Plumbline suite and a hand-computed unbiased pass^k value, 36-task Waypoint validation plus a four-task scripted/replayed sample, and fake-envelope T4/L4 capacity arithmetic. These are control-plane checks, never model scores. `switchboard-live-status` records all five parts pending, both GPUs `not_run`, and no live metrics.

Part 1 adds `switchboard-kernel-gate` after the starting gate and replaces `switchboard-live-status` with `switchboard-capacity-probe`, `switchboard-tokenizer-probe`, `switchboard-kernel-smoke`, and `switchboard-autotune`. Later smokes are inserted before autotune; no scored cell precedes the frozen configuration.

### Model, capacity, and scheduler settings to carry forward

- **Primary:** Qwen3-8B Q4_K_M through `QWEN3_PROFILE` and `QWEN3_8B`, using the existing shared GGUF/build provisioning. Other models, including Qwen3.5-9B and the optional Qwen3-4B two-server experiment, require separate explicit profiles and fit/tokenizer/protocol probes. The optional Qwen3-4B pins are in part 5.
- **Detected resources:** total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, actual model configuration/KV needs, pinned llama.cpp help, and measured `/slots`/`id_slot`/decode probes. No GPU-name outcome branches.
- **Candidates only:** T4 two slots at 16K and L4 four slots at 16K, with 32K tall configurations and smaller RAM-bounded pools on T4. Always record `total_context = per_slot_context * total_slots`; shed slots before context and record impossible required shapes `did_not_fit`. Do not shorten tasks/traces to fit.
- **Runtime:** one model-slot semaphore for lead/worker/role/router/planner/compactor/verifier/judge calls, bounded episode workers, one shared bounded CPU process pool, bounded I/O threads, RAM-bounded prefetch, local SSD active state, and asynchronous verified Drive copies. CPU embeddings, if used, are single-instance/batched with capped threads.
- **Stages:** bounded unscored autotune ranked by completed correct replay-clean tasks per minute and whole-candidate wall time, then frozen scored model/KV/cache/slot/batch/thread/worker/scheduler/prefetch configuration. Never change resource settings during paired timing. `pinned` and `work_conserving` are separate cohorts. The 95%/85% occupancy figures are tuning targets only, not outcomes.

### Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull `main` at the relevant implementation-time Switchboard Handoff commit into `/content/bare-metal-agent` and run the notebook from the top. The current planning scaffold is not an implementation release.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive secrets file (`.env` or `.env.txt` under `MyDrive/toolsmith/`). Never put values in cells, commands, Git, records, driver IPC, or logs.
3. Local active state is `/content/switchboard/`; per-GPU evidence is `MyDrive/toolsmith/records/<gpu>/switchboard/`. Keep T4 and L4 folders separate. Models/builds use the existing shared Drive caches. Generated results, models, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory/traces, and credentials are excluded from Git.
4. Resume by rerunning from the top after implementation lands. Local journal/checkpoint writes precede asynchronous Drive copies; a checkpoint is durable only after size/SHA verification. Completed units replay/resume exactly; ordinary replay repeats no model, tool, external execution, network, persistent-memory, artifact, or Drive side effect.
5. Run `steadyhand-server-stop` and the shared `cleanup` cell, then disconnect/delete the runtime. Do not use keep-alive tricks.

### Independent user T4/L4 review checklist for part 1

1. Confirm the implementation-time Handoff's base/implementation/previous-Handoff SHAs, branch/remote, changed paths, schema versions, exact CPU counts/skips, and remote `main` equality before starting.
2. Run the pinned primary model with secret-name-only authentication; inspect GGUF identity/hash, tokenizer/template parity, llama.cpp capabilities, server logs, total context, and every fit attempt. Other models need separate profiles.
3. Review `switchboard-kernel-gate` and unscored smoke evidence: accepted/delivered/deduplicated counts, queue/RSS bounds, cycle witness, slot ids, and replay hash. Do not infer model accuracy or throughput from scripted messages.
4. Inspect model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive lag, and target misses. Do not manufacture work for 95%/85%.
5. Disconnect/reconnect and verify exact checkpoint resume and no-effect ordinary replay. Drain/hash-check Drive mirrors, stop/cleanup, and retain `sb1-kernel-<gpu>-<shape>[-wc]`, manifests, journals, checkpoints, capacity/parity records, resource samples, and gate/smoke summaries.

### Current limitations, unrelated changes, and next-phase bootstrap

- All Switchboard runtime code and every live benchmark are pending. MAST hand labels, MARBLE isolated environments, the full matrix, and router results do not exist. MARBLE Database remains `unsupported:docker_sudo_required` without separate local-Docker work.
- The unrelated pre-existing dirty paths remain untouched: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (with independently saved outputs), and `tmp-windows.ps1` (untracked). Do not stage, modify, or delete them for Switchboard.
- **Exact next setup:** read part 1, `pyproject.toml`, this checkpoint, and `git status --short --branch --untracked-files=all`; preserve those paths and work on `main`. Do not implement later parts first.
- **First implementation test/cell:** `tests/test_switchboard_messages.py` and `switchboard-kernel-gate`, followed by `tests/test_switchboard_kernel.py`, `tests/test_switchboard_runtime.py`, `tests/test_switchboard_manifest.py`, `tests/test_switchboard_replay.py`, and `tests/test_notebook_07.py`.
- **Acceptance gate for part 1 implementation:** its phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check` must pass on the exact final tree. Only then stage exact part-owned paths, review staged diffs/checks, create the implementation commit and separate pre-GPU `Switchboard/Handoff.md` commit, push both with `git push origin main`, and verify remote `main` with `git ls-remote`. A red check or failed publication blocks delivery.
- After remote verification, part 2 may begin immediately. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU fix cycle, or rule blocking later implementation on GPU acceptance.

Planning verification commands for this scaffold (results are recorded only after they actually run):

```bash
.venv/bin/python -m pytest tests/test_notebook_07.py
.venv/bin/python -m pytest tests/test_notebook_01.py tests/test_notebook_02.py tests/test_notebook_03.py \
  tests/test_notebook_04.py tests/test_notebook_05.py tests/test_notebook_06.py tests/test_notebook_07.py
.venv/bin/python -m compileall -q src tests
git diff --check
```

### Planning verification results

- **Switchboard notebook and plan tests:** `.venv/bin/python -m pytest tests/test_notebook_07.py -q` — **11 passed, 0 failed** (10.77 s), including the real existing-component CPU gate and planning live-status gate.
- **Independent notebook check:** JSON parsed; 14 cells; unique ordered ids; every code cell compiled with `ast.parse`; all execution counts null and outputs empty; canonical setup/runtime/stop/cleanup cells identical to their source notebooks.
- **Plan/document check:** exactly five numbered plans; required sections and source links present; local links resolve; balanced code fences; final newlines; no trailing whitespace; runtime/secret/replay/delivery requirement sweep passed. No `src/switchboard/` or `results/switchboard/` was created.
- **Compile and whitespace:** `.venv/bin/python -m compileall -q src tests` — passed. `git diff --check` — passed.
- **All-notebook command:** `.venv/bin/python -m pytest tests/test_notebook_01.py tests/test_notebook_02.py tests/test_notebook_03.py tests/test_notebook_04.py tests/test_notebook_05.py tests/test_notebook_06.py tests/test_notebook_07.py` — **133 passed, 1 failed** (578.20 s; 134 collected). The only failure is `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused by the unrelated pre-existing saved execution count/output in `notebooks/03_bulkhead.ipynb` (`execution_count == 1`, not null). That unrelated notebook was not modified. An initial five-minute command timeout produced no summary and was rerun with a sufficient timeout.
- **Live verification:** none. No GPU session was started and no live benchmark or performance measurement was made.

**Superseded for Switchboard:** this planning checkpoint is committed with the Switchboard part 1 implementation; `Switchboard/Handoff.md` is now the canonical Switchboard operational state. The Plumbline record above is unchanged.

## Whetstone planning checkpoint (next unfinished project)

This section is the canonical fresh-session pointer for Whetstone. It does not replace or reinterpret any Plumbline commit, delivered scope, verification count, pending review or limitation above. It also does not replace `Switchboard/Handoff.md`: all five Switchboard parts are implemented on CPU, with part 5 implementation `48787d1f6237e5b0fa93df3cb863832232e6b3ef` and independent T4/L4 review pending.

- **Status:** `planning_only_uncommitted`. Whetstone has six plan documents, one notebook scaffold and notebook/plan tests. There is no `src/whetstone/` runtime package, no trained adapter, no implementation commit, no implementation-phase Handoff commit and no push for this planning-only update. Plumbline and Switchboard remain `pushed_acceptance_pending` as documented above and in `Switchboard/Handoff.md`.
- **Base commit:** `16971140c3a259d555ab42db60cd3004d68aa934` (`Switchboard: hand off part 5 for GPU acceptance`; local `main` and `origin/main` matched before this work). Work directly on `main`; do not create a feature branch.
- **Whetstone implementation commit:** none; planning documents alone do not trigger an implementation-phase commit/push.
- **Previous Plumbline Handoff commit:** `0f4ca933aeb263f632919c89f18ecb9bf5ac9f70` (the Switchboard part 1 implementation, which added the earlier planning checkpoint). This Whetstone checkpoint is an uncommitted edit to `Plumbline/Handoff.md` and preserves all earlier SHAs and scope.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`).
- **Written (UTC):** 2026-12-11T21:56:55Z.
- **Live evidence:** no Whetstone live GPU run was performed and no live metrics are claimed. T4/L4 evidence is pending. No M0/M8 accuracy, pass^k, training throughput, peak VRAM, contamination result, adapter quality, public benchmark, forgetting, utilization, latency, runtime or cost is asserted.

### Delivered planning scope and pending implementation

```text
Whetstone/01-run-contract-model-profiles-and-m0-baselines.md
Whetstone/02-verified-traces-renderer-and-loss-mask.md
Whetstone/03-teacher-data-decontamination-mix-and-packing.md
Whetstone/04-lora-qlora-smoke-and-main-training.md
Whetstone/05-adapter-export-and-serving.md
Whetstone/06-paired-ablations-forgetting-and-report.md
notebooks/08_whetstone.ipynb
tests/test_notebook_08.py
README.md
Plumbline/Handoff.md
```

The six plans cover run/model/holdout/gate contracts and M0; verified traces and exact masks; local-teacher/public data, decontamination and safe packing; isolated LoRA/QLoRA training; adapter export/serving; and paired M8, public/forgetting/latency/reporting. The README names the integration boundary and honest pending status. `Whetstone/Handoff.md` does not exist yet; part 1's implementation will create it before the user's GPU run, with status `pushed_acceptance_pending` only after its implementation and Handoff commits are pushed and remote-verified.

**Next unfinished implementation part:** [Whetstone part 1, run contract, model profiles, holdouts and M0 baselines](../Whetstone/01-run-contract-model-profiles-and-m0-baselines.md). Implement all six parts in dependency order. M0 K=5, M1 500-samples/50-steps, M2 200-episode zero-diff, M7 50-task artifact smoke and M8 pass@1/3/5 and regression/abstention/safety/forgetting checks are future acceptance activities, not current results.

### Notebook and fresh-session cell order

`notebooks/08_whetstone.ipynb` is a 14-cell planning scaffold. For a fresh T4 or L4 after part 1 is implemented and its Handoff is remote-verified, use the committed version at that Handoff and run top to bottom. The current scaffold order is:

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `whetstone-plan`
7. `whetstone-runtime-notes`
8. `whetstone-settings`
9. `steadyhand-runtime` (shared; starts background provisioning for the existing Qwen3-8B baseline)
10. `whetstone-cpu-gate` (real existing-component CPU gate)
11. `whetstone-live-notes`
12. `whetstone-live-status` (planning status only)
13. `steadyhand-server-stop` (shared)
14. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. The gate imports no Whetstone package and executes only existing components: 60-task Steadyhand validation, three golden replays, two scripted episodes plus replay, one existing tool grammar, the 36-task Plumbline suite and a hand-computed unbiased pass^k, existing Plumbline public driver pins and gate types, and fake-envelope T4/L4 student/teacher capacity arithmetic. These are control-plane checks, never model scores. `whetstone-live-status` records all six parts pending, both GPUs `not_run`, and no live metrics.

Part 1 adds `whetstone-contract-gate` and replaces `whetstone-live-status` with `whetstone-capacity-probe`, `whetstone-tokenizer-probe`, `whetstone-baseline-autotune`, `whetstone-m0-baselines`, and `whetstone-m0-report`. Later parts insert their smokes before the relevant autotune; no scored cell precedes a frozen configuration.

### Model, capacity, scheduler and isolated-environment settings

- **Primary comparison:** existing `QWEN3_PROFILE` and Qwen3-8B Q4_K_M through the shared GGUF/build provisioning. Base-8B-no-think is the primary future gate baseline; base-8B-think is a separate grammar-off cohort.
- **Default student:** `Qwen/Qwen3-4B-Instruct-2507` at inspected revision `cdbee75f17c01a7cc42f958dc650907174af0554`; serving GGUF `unsloth/Qwen3-4B-Instruct-2507-GGUF` at `a06e946bb6b655725eafa393f4a9745d460374c9`, Q4_K_M SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`. Its canonical HF template has no `enable_thinking` switch and no generation markers. The optional prequantized training repository has a different template and cannot be substituted without parity. Hybrid Qwen3-4B, Qwen3.5-9B/4B and all other models need separate explicit profiles and probes.
- **Detected resources:** total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, actual model configuration/KV needs, pinned llama.cpp help and measured `/slots`/`id_slot`/decode/LoRA probes. No GPU-name outcome branches.
- **Candidates only:** T4 two slots at 16K and L4 four slots at 16K, with 32K tall configurations and smaller RAM-bounded pools on T4. Always record `total_context = per_slot_context * total_slots`; shed slots before context and record impossible required shapes `did_not_fit`. Do not shorten tasks/traces to fit. The 8,192-token training ceiling is separate: oversized training rows are rejected, never silently truncated, and evaluation coverage stays unchanged.
- **Runtime:** one model-slot semaphore for agent/planner/teacher/compactor/judge/user-simulator calls, bounded episode workers, one shared bounded CPU process pool, bounded I/O threads, RAM-bounded prefetch, local SSD active state and asynchronous verified Drive copies. CPU embeddings are single-instance/batched with capped Torch/tokenizer/BLAS threads and no duplicate model per process.
- **Stages:** bounded unscored autotune ranked by completed correct replay-clean tasks per minute and whole-candidate wall time, then frozen scored model/KV/cache/slot/batch/thread/worker/scheduler/prefetch configuration. Never change resource settings during paired timing. `pinned` and `work_conserving` are separate cohorts. The 95%/85% occupancy figures are tuning targets only, not outcomes.
- **Training/serving isolation:** TRL 1.19.0 + PEFT 0.22.0 + Transformers 5.18.0 + Torch 2.14.0 in the training environment; vLLM 0.34.0 in a separate environment. `datasets 4.7.0` requires `huggingface-hub<2`, while vLLM 0.34.0 requires `huggingface-hub>=2`; never resolve them into one environment. Stop serving before training and release training VRAM before serving.

### Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull `main` at the relevant implementation-time Whetstone Handoff commit into `/content/bare-metal-agent` and run the notebook from the top. The current planning scaffold is not an implementation release.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive secrets file (`.env` or `.env.txt` under `MyDrive/toolsmith/`). Never put values in cells, commands, Git, driver IPC, records or logs. Gated xLAM requires live authorization and a downloaded-file SHA check before use.
3. Local active state is `/content/whetstone/`; isolated caches are `/content/whetstone-eval-cache/`; per-GPU evidence is `MyDrive/toolsmith/records/<gpu>/whetstone/`. Keep T4 and L4 folders separate. Models/builds use the existing shared Drive caches. Generated results, models, adapters, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory/traces and credentials are excluded from Git.
4. Resume by rerunning from the top after implementation lands. Local journal/checkpoint writes precede asynchronous Drive copies; a checkpoint is durable only after size/SHA verification. Completed units replay/resume exactly; ordinary replay repeats no model, tool, external execution, network, persistent-memory, training, artifact-conversion or Drive side effect.
5. Run `steadyhand-server-stop` and the shared `cleanup` cell, then disconnect/delete the runtime. Do not use keep-alive tricks.

### Independent user T4/L4 review checklist for part 1

1. Confirm the implementation-time Handoff's base/implementation/previous-Handoff SHAs, branch/remote, changed paths, schema versions, exact CPU counts/skips and remote `main` equality before starting.
2. Run the pinned primary model and explicit student profile with secret-name-only authentication; inspect HF/GGUF identities/hashes, canonical tokenizer/template parity, llama.cpp capabilities, server logs, total context and every fit attempt. Other models need separate profiles.
3. Review `whetstone_holdout_v1.json` and `whetstone_gate_v1.json` before outcomes: at least 30% of semantic tool families are held out, every evaluation episode is excluded from SFT and no result-dependent split edit occurred.
4. Review every unscored autotune candidate and the frozen M0 shape. Inspect model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive lag and target misses. Do not manufacture work for 95%/85%.
5. Inspect M0 base-4B, base-8B-no-think and base-8B-think raw denominators/intervals, all grammar cohorts and six modes, and every unpaired/infrastructure/unsupported/did-not-fit ID. Do not infer a tuned-model result from the base gap.
6. Disconnect/reconnect and verify exact checkpoint resume and no-effect ordinary replay. Drain/hash-check Drive mirrors, stop/cleanup and retain `ws1-m0-<model>-<gpu>-<shape>[-wc]`, manifests, journals, queue backups, grades, capacity/parity/autotune records, resource samples and gate/baseline summaries.

### Current limitations, unrelated changes, and next-phase bootstrap

- All Whetstone runtime code, corpus generation, training, adapters and live benchmarks are pending. Gated xLAM's unauthenticated Hub metadata hides its file OID, so its actual downloaded SHA remains a live hard gate. No local contamination, model-quality, runtime or memory claim is made.
- External BFCL/When2Call/τ²/lm-eval interfaces and the training stack were inspected and pinned in the plans; their packages were not installed or run here. BFCL `format_sensitivity` is non-scoring, When2Call MCQ and local-judge evidence stay separate, and τ² telecom is additive without changing Plumbline's legacy defaults.
- The unrelated pre-existing dirty paths remain untouched: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (with independently saved outputs), and `tmp-windows.ps1` (untracked). Do not stage, modify or delete them for Whetstone.
- **Exact next setup:** read part 1, `pyproject.toml`, this checkpoint and `git status --short --branch --untracked-files=all`; preserve those paths and work on `main`. Do not implement later parts first.
- **First implementation test/cell:** `tests/test_whetstone_profiles.py` and `whetstone-contract-gate`, followed by `tests/test_whetstone_holdouts.py`, `tests/test_whetstone_manifest.py`, `tests/test_whetstone_runtime.py`, `tests/test_whetstone_baselines.py`, and `tests/test_notebook_08.py`.
- **Acceptance gate for part 1 implementation:** its phase tests, the full suite, every notebook CPU gate, `compileall` and `git diff --check` must pass on the exact final tree. Only then stage exact part-owned paths, review staged diffs/checks, create the implementation commit and separate pre-GPU `Whetstone/Handoff.md` commit, push both with `git push origin main`, and verify remote `main` with `git ls-remote`. A red check or failed publication blocks delivery.
- After remote verification, part 2 may begin immediately. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU fix cycle or rule blocking later implementation on GPU acceptance.

Planning verification commands for this scaffold (results are recorded only after they actually run):

```bash
.venv/bin/python -m pytest tests/test_notebook_08.py
.venv/bin/python -m pytest tests/test_notebook_01.py tests/test_notebook_02.py tests/test_notebook_03.py \
  tests/test_notebook_04.py tests/test_notebook_05.py tests/test_notebook_06.py \
  tests/test_notebook_07.py tests/test_notebook_08.py
.venv/bin/python -m compileall -q src tests
git diff --check
```

### Planning verification results

- **Whetstone notebook and plan tests:** `.venv/bin/python -m pytest tests/test_notebook_08.py -q` — **10 passed, 0 failed** (9.54 s), including the real existing-component CPU gate, planning live-status gate, shared-cell equality, secret checks and all six plan/README/Handoff checks.
- **Independent notebook check:** JSON parsed; 14 cells; unique ordered IDs; every code cell compiled with `ast.parse`; all execution counts null and outputs empty; canonical setup/runtime/stop/cleanup cells identical to their source notebooks. No `src/whetstone/` or `results/whetstone/` was created.
- **Plan/document check:** exactly six numbered plans; first-part table and required sections present; local links resolve; balanced code fences; final newlines; no trailing whitespace. No runtime package, adapter, result record or credential was created. A credential-pattern scan found no token/private-key material in the new plans, notebook, tests or this checkpoint.
- **All-notebook command:** `.venv/bin/python -m pytest tests/test_notebook_01.py tests/test_notebook_02.py tests/test_notebook_03.py tests/test_notebook_04.py tests/test_notebook_05.py tests/test_notebook_06.py tests/test_notebook_07.py tests/test_notebook_08.py` — **154 passed, 1 failed** (737.93 s; 155 collected). The only failure is `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused by the unrelated pre-existing `notebooks/03_bulkhead.ipynb` cell with `execution_count == 1` rather than null. That notebook was not modified.
- **Compile and whitespace:** `.venv/bin/python -m compileall -q src tests` — passed. `git diff --check` — passed.
- **Live verification:** none. No GPU session was started and no live benchmark, training run or performance measurement was made. The brief's iframe was decoded and read in full; upstream APIs/source files were inspected and pinned in the plans, but their training/benchmark environments were not installed or run. Gated xLAM's actual downloaded-file hash remains a live hard gate.

**Superseded for Whetstone:** this planning checkpoint is committed with the Whetstone part 1 implementation; `Whetstone/Handoff.md` is now the canonical Whetstone operational state. The Plumbline and Switchboard records above are unchanged.
