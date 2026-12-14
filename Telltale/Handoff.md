# Telltale Handoff

## Status and commits

**Current status:** `pushed_acceptance_pending`. CPU delivery of all five parts is complete through [Part 5](05-plumbline-gate-report-and-optional-systems.md). No live GPU run has been performed and no live GPU measurement, score, latency, goodput or native result is claimed. Independent T4 and L4 review is pending; it is the user's own work and blocks nothing else. There is no sixth part and no post-GPU Handoff.

Branch `main` on `origin` at `https://github.com/shreyasnarahari/bare-metal-agent.git`. Prepared 2026-12-14T10:25:12Z UTC.

- Part 1 base `c2b2dcec663421123f4cabd6755a3e8c35ac9274`, implementation `4c269282bfef0a343da2c1cebdc3339f1ba9d858`, Handoff `8640c290153ad1a8065a081375b87589a3372fcf`.
- Part 2 implementation `ae07e80af54441058ba545b5f30d0b7d4c3001db`, Handoff `c82402ac881ee62d4e63bd32d3fcb69062e7ef85`.
- Part 3 base and previous Handoff `c82402ac881ee62d4e63bd32d3fcb69062e7ef85`; part 3 implementation `02852cdde7145c9f5ecd10b8ad0647fc8da57ee7`, Handoff `f11661dc2b1e1e53e7045c0fa73936254da1dc9d`.
- Part 4 base and previous Handoff `f11661dc2b1e1e53e7045c0fa73936254da1dc9d`, implementation `d0eb59e694f77bb463aa149962f8ad82b5e445c5`, Handoff `c75f63ae9caf074e93fde35bab8fc798881ffced`.
- Part 5 base and previous Handoff `c75f63ae9caf074e93fde35bab8fc798881ffced`, implementation `6ece0bdd62efa98e15fadb6506cf43084641366c`. This Handoff is a separate commit: compare `git log -1 --format=%H -- Telltale/Handoff.md` with `git ls-remote origin refs/heads/main`.

The plans are [01-run-contract-span-model-and-instrumentation.md](01-run-contract-span-model-and-instrumentation.md), [02-local-observability-serving-and-analyzer.md](02-local-observability-serving-and-analyzer.md), [03-guard-gateway-policy-and-evaluation.md](03-guard-gateway-policy-and-evaluation.md), [04-agent-load-tuning-and-overhead.md](04-agent-load-tuning-and-overhead.md) and [05-plumbline-gate-report-and-optional-systems.md](05-plumbline-gate-report-and-optional-systems.md).

## Part 5 delivery

Use `git diff --name-only c75f63ae9caf074e93fde35bab8fc798881ffced 6ece0bdd62efa98e15fadb6506cf43084641366c` for the exact file list.

- **Declaration (`evaluation/data/telltale_final_gate_v1.json`, `src/telltale/eval/final_gate.py`).** `TELLTALE_FINAL_GATE_VERSION = 1`. The content digest excludes the `approval` block; the shipped declaration is `326741a8e96f2d1330008aa2532bac3e49154ffb07e53f05c0ba55fc3cecb41c` and its hypothetical power plan `7580e2b1177d602870a9f3e95eaaad85acba862138ce67762593862682a0397d` (any edit changes both). Baseline is the reference settings (`telltale.tuning.REFERENCE`); the candidate is the confirmed frozen record. Population: the suite's 28 store tasks (`suite_store`, six clusters), clean condition, 3 trials at seeds 20261115, 20261116 and 20261117, the `medium` load, seeded A/B order (20261115 and 20261116 baseline first, 20261117 candidate first). Only `candidate`, `mode` and `guard` may differ; `gpu`, `compute_capability`, `engine`, `quantization` and `cache_policy` never pair. Arms carry 31 closed `IDENTITY_FIELDS`; any other difference is `incompatible:<field>`. Units are split into segments at the first frozen-hash or resource change, and a later segment makes the verdict `incompatible`.
- **Correctness.** Plumbline's unchanged gate: `compare_runs` for one repetition, and Plumbline's own `compatibility`, `episode_rows`, `pair_rows`, `compare_metric`, `holm` and decision rule pooled over repetitions (trial seeds never collide across units). Margins: pass@1 0.05, pass^3 0.10, violation rate 0.02; alpha 0.05; bootstrap 2000 and randomization 10000 at seed 20261115. Intended difference `generation` (the traffic identity), plus `mode` for a DAG candidate. A detected regression, a new high/critical violation, or an inconclusive correctness result blocks acceptance.
- **Timing (`src/telltale/eval/timing_stats.py`).** `TIMING_STATS_VERSION = 1`. `TimingMetric`/`TimingConfig`: task wall p95, step p50/p95, client TTFT p95, request TPOT p95, ITL p95, correct tasks per minute and SLO goodput. Pooled nearest-rank percentiles from raw samples; ratio `B / A` is null on a zero baseline; suite-cluster bootstrap and a one-sided cluster sign-flip test with Holm across the primary family. The primary rule is `any_of_holm` over `task_wall_p95` and `slo_goodput`: any primary regression is a regression, otherwise any primary improvement (interval beyond the margin and Holm p at most alpha) is an improvement. Rate metrics keep the whole-phase point estimate and decompose it by suite cluster (each row carries an equal share of its phase's wall time), because three repetitions could never reach significance. `task_goodput` is `60 * slo_passing / whole_phase_minutes` with raw rows, completed, correct, eligible and passing counts, every exclusion, load, seed and wall time; never server request goodput.
- **Verdicts.** `FinalVerdict` is `accepted`, `regression`, `inconclusive`, `incompatible`, `insufficient_evidence`, `not_run`, `unsupported` or `did_not_fit`, with reasons and unit record links. Only an accepted live verdict has `shipment: ship`; a CPU control is `control_only`. `targets` labels the 1.5x goodput ratio (from the goodput interval) and the pass^1 target as `target_met`, `target_missed` or `inconclusive`, separately from acceptance.
- **Rows and evidence (`src/telltale/eval/metrics.py`).** `episode_rows` wraps Plumbline's rows and adds `TELLTALE_COLUMNS` from each record's linked `telltale-summary.json` after checking its byte count and SHA-256; correctness stays Plumbline's, timing has its own `timing_exclusion` (`insufficient_evidence`, `telemetry_incomplete`, `warmup` recomputed from recorded completion times). `TelltaleEvidenceHook` wraps the driver's evidence hook, requires the summary, re-verifies every link before the commit and links a redacted `telltale-evidence.json`.
- **Coverage and report.** `coverage.phase_coverage` gives 21 owned cells per GPU one of `complete`, `not_run`, `did_not_fit`, `unsupported`, `failed`, `infrastructure_retries_exhausted` or `insufficient_evidence` from retained records only (torn checkpoints and CPU controls are never complete). `live_evidence` requires fitted capacity, parity, a computed M0, a complete live final phase with digest-matched unit records and a byte-equal Drive mirror. `report.write_results` writes `RESULTS.md`, `report.html`, `metrics.json`, `coverage.json`, `episodes.csv`, `candidates.csv`, `guards.csv`, `timing_pairs.csv`, `where_time_goes.svg`, `goodput.svg`, `utilization.svg` and `guard_quality.svg`; the HTML has no external asset and escaped, script-safe data; CSV formulas are prefixed. `write_control_report` renders `CONTROL_*` files and never `RESULTS.md`.
- **Orchestration (`src/telltale/eval/gate_runner.py`).** `eval_gate` (22 checks over hand-computed Plumbline-format control runs, `tests/fixtures/telltale/final/hand.json`), `power_record` (`tt5-power-plan.json`), `final_confirm`, `final_gate` (both arms through `ReferenceLoad.run("final", ...)` with the evidence hook, frozen identity checked before each unit, one checkpoint per unit and `final.json` checkpointed locally and on Drive) and `report`. `bfcl_subset` reads a retained Plumbline BFCL V4 subset summary (`TELLTALE_BFCL_SUMMARY`) from the existing pinned adapter; no second adapter.
- **Optional M9 (`src/telltale/native/`, `src/telltale/eval/native.py`).** Per-thread SPSC rings of 88-byte POD span records with drop-on-full counters (`ring.h`, `ring.cpp`, ABI 1), an HdrHistogram_c exporter (`hdr.cpp`), an epoll open-loop probe that records scheduled versus sent times (`open_loop.cpp`; io_uring unsupported) and the build/ABI/gate/bench driver. Off unless `TELLTALE_NATIVE=1`; importing the package has no side effect. The lock gains a `native` section: OpenTelemetry C++ 1.30.0 commit `c7b64ec660c1b6c65dff0932b3d1c3483bc6db64` with inspected `circular_buffer.h` `afd52f30...` (multiple producers, one consumer; reference only, never compiled) and HdrHistogram_c 0.12.1 commit `30e9ce6ef5dcdc60f9270e1ca03c0966eaaf71d0` with header `c9c7f22e...`, `LICENSE.txt` `93a583ec...`, `COPYING.txt` `a2010f34...` and CC0-1.0/BSD-2-Clause. All three upstream digests were re-checked against fresh checkouts of the pinned commits. Agent-level p99 impact is `not_run:native_telemetry_not_integrated`.
- **Default-off changes to existing code.** `ReferenceLoad.paths("final")` uses the `tt5-` prefix; `ReferenceLoad.run(..., tasks=None, evidence=None)` adds `tasks` to a unit identity only when given, so part 4 unit identities are unchanged; `LiveAgentDriver.run(..., wrap_evidence=None)`. `telltale.locks.TOP_FIELDS` gains `native` (`check_native`). The lock file digest is now `f11cc6ee56d7682ed0ad9fd18e8956adc095ab513e635d0fa01eb47a0ca0ed1c`, so an M0 frozen record made with the part 4 lock refuses as `configuration_changed:m0` (none exists yet). Plumbline's compare, stats, metrics and reports are unchanged.
- **Notebook and tests.** `notebooks/09_telltale.ipynb` adds `telltale-eval-gate`, `telltale-native-gate` and `telltale-power-plan` after `telltale-overhead-gate`, and `telltale-final-confirm`, `telltale-final-gate`, `telltale-native-probe`, `telltale-native-overhead` and `telltale-report` after `telltale-overhead-study`. New tests: `tests/test_telltale_final_gate.py`, `test_telltale_timing_stats.py`, `test_telltale_coverage.py`, `test_telltale_report.py`, `test_telltale_native.py`; `test_telltale_metrics.py` and `test_notebook_09.py` are extended. The Handoff assertion in `test_notebook_09.py` now accepts the part 4 status line format: at `c75f63a` that test failed because the part 4 Handoff no longer named the part 1 and 2 plans.

## Part 5 verification

The test copy at `/tmp/tt5tree` was materialized from the implementation index with `git checkout-index` (tree `4c6ec549ead5e99d6c7a7900fb26fa86fd835c1d`), which keeps the unrelated local edits out. The repository's Python 3.13 virtual environment ran it with the copy's `src` first on `PYTHONPATH`.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_telltale_final_gate.py tests/test_telltale_timing_stats.py \
  tests/test_telltale_metrics.py tests/test_telltale_coverage.py tests/test_telltale_report.py \
  tests/test_telltale_native.py tests/test_notebook_09.py
TELLTALE_NATIVE=1 TELLTALE_HDR_SOURCE=/tmp/tt5-hdr-src .venv/bin/python -m pytest tests/test_telltale_native.py
.venv/bin/python -m pytest -n 3 --dist loadfile --basetemp=/tmp/tt5-host
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- **Phase suite:** 95 passed, 4 skipped in 19.33 seconds. The four skips are the compiler-backed native tests. With `TELLTALE_NATIVE=1` and `TELLTALE_HDR_SOURCE` set to a fresh checkout of the pinned HdrHistogram_c commit, `tests/test_telltale_native.py` passed all 9 tests in 11.36 seconds (g++ 14.3.0, x86-64 under WSL2; this host's TSC is not invariant, so calibration used `CLOCK_MONOTONIC_RAW`). Notebook 09 ran all 13 CPU gate cells, including `telltale-eval-gate` (22 checks), `telltale-native-gate` (`not_run:native_disabled`) and `telltale-power-plan` (`pending:approval`). Two fake-backed checks also ran. One drove `telltale-final-confirm` and `telltale-final-gate` over control runs in the declared order and restored `final.json` from Drive without re-running a unit. The other ran a real Plumbline claim against the fake llama-server through `ReferenceLoad.run("final", ...)` with summary and span links required.
- **Full suite** (`-n 3 --dist loadfile`, exact tree): 4,301 passed, 81 skipped, 0 failed in 674.17 seconds. Skips are opt-in capabilities: Bulkhead integration, bubblewrap and cgroup probes (45), AgentDojo (13), the four native tests, isolated benchmark interpreters and evaluation caches for Plumbline, Waypoint, Switchboard and Whetstone, and the Telltale observability, guard and binary checks. An earlier full run on a previous index was stopped at about half way when the final gate was tightened to require span links; it is superseded by this run. Compile and both whitespace checks passed.
- **Pre-existing failure fixed in the test:** at `c75f63a`, `test_readme_and_handoff_describe_the_implemented_boundary_and_next_part` failed because the part 4 Handoff no longer named the part 1 and 2 plans or carried the `**Current status:**` line. The assertion now accepts either status format and requires the last plan's name.
- **Unrelated local changes:** README (the parallel-test paragraph; the committed README is HEAD plus the part 5 lines only), `pyproject.toml`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` and untracked `tmp-windows.ps1` stayed out of both commits. Because the tree was dirty no pull was made; `origin/main` equaled local `HEAD` (`c75f63a`) before committing. No model, wheel, dataset, build output, notebook output, credential, raw prompt, database, trace or GPU result is included.

## Part 5 live inputs and user checklist

1. **Order.** Session one runs the notebook from the top through `telltale-autotune` (which freezes the selected candidate). Disconnect, start a fresh kernel on the same GPU and rerun from the top with the same records: `telltale-autotune` restores the frozen record and measures `confirmation-<session>.json`, and only then do `telltale-final-confirm` and `telltale-final-gate` proceed. Without that measured confirmation they record `not_run:confirmation_pending_fresh_session`. If the selected candidate equals the reference settings the gate records `not_run:candidate_equals_baseline`.
2. **Approval before outcomes.** Approve the SLO first (part 1). Then review `tt5-power-plan.json` from `telltale-power-plan`: population, seeds, trials, order, clusters, alpha, margins, intended differences, the `any_of_holm` primary rule and the frozen settings. The shipped plan is hypothetical: with clusters of 4 and ICC 0.05, a 0.1 pass@1 drop has power 0.613 at 28 tasks with 9 pooled trials (0.169 with 3 trials), below the 0.8 target. Decide deliberately, then set `approval.approved_sha256` and `approval.power_plan_sha256` in `evaluation/data/telltale_final_gate_v1.json` to the exact displayed digests yourself. Changing the population or anything else changes both digests. Never approve after reading outcomes.
3. **Inputs.** `TELLTALE_LOAD=1` plus the part 4 inputs. Optional `TELLTALE_BFCL_SUMMARY` names a retained Plumbline BFCL V4 subset summary from notebook 06 (its `scope.official` must be false). Optional M9: `TELLTALE_NATIVE=1` and `TELLTALE_HDR_SOURCE` pointing at a checkout of HdrHistogram_c commit `30e9ce6e...`; nothing else downloads.
4. **Final gate.** 28 tasks x 3 trials x 3 seeds x 2 arms = 504 store episodes at the measured `medium` rate on the frozen fitted llama.cpp shape. Inspect `final.json`: unit order, every unit status, compatibility and segments, correctness pairs, unpaired and non-agent ids, severe violations, timing pairs, raw samples, intervals, Holm p-values, goodput counts and exclusions, the verdict and the separately labelled targets. Correctness regression or inconclusive correctness blocks acceptance. Do not delete failing cases or call a subset official.
5. **Report.** `telltale-report` writes only when capacity, parity, a computed M0, the complete live final phase and its Drive mirror all check. Check every chart and value against the raw records, review where time goes, client/server timing scope, unexplained time and clock or drop gaps, guard quality and every resource window. The 95% attribution, 1% tracing, 80 ms guard, 1.5x goodput and 95%/85% utilization figures are targets only.
6. **Optional native.** Review the compiler/ABI probe, conservation and drop counts, calibration source (`rdtscp` needs an invariant TSC, otherwise `CLOCK_MONOTONIC_RAW`), HDR merge and per-span tails against Python. Its absence never blocks the core result.
7. **Retain** under both `/content/telltale/` and `MyDrive/toolsmith/records/<gpu>/telltale/`: `tt5-power-plan.json`, `tt5-final-<gpu>-<shape>[-wc]/` (`confirm.json`, `final.json`, `units/`, `experiments/<arm>-<load>-<seed>/` with manifests, records, grades, journals, linked summaries, spans and evidence files, queue checkpoints and `resources/`), `tt5-report-<gpu>/` and optional `tt5-native-<gpu>-<shape>/`. Keep T4 and L4, shapes and affinity policies separate. README result changes need a later, separately requested reviewed update.

```python
from pathlib import Path
from telltale.eval.coverage import live_evidence, phase_coverage
from telltale.eval.report import write_results
records = Path('/content/drive/MyDrive/toolsmith/records/l4/telltale')
final = records / 'tt5-final-l4-wide' / 'final.json'
local = Path('/content/telltale/tt5-final-l4-wide/final.json')
print(phase_coverage(records)['counts'], live_evidence(records, final, local_final=local))
write_results(Path('/content/telltale/tt5-report-l4'), records=records, final=final, local_final=local)
```

A retained experiment restores with the part 4 snippet below, using `tt5-final-l4-wide/experiments/<arm>-medium-<seed>` as the source.

## Fresh T4 and L4 cell order

Review the live inputs above first. Run the notebook from the top on each GPU in a separate fresh kernel. Run `telltale-report` before the stops, and run the final three cleanup cells even after an error.

1. `introduction`
2. `environment`
3. `drive-and-secrets`
4. `install-project`
5. `hardware`
6. `telltale-plan`
7. `telltale-runtime-notes`
8. `telltale-settings`
9. `steadyhand-runtime`
10. `telltale-cpu-gate`
11. `telltale-contract-gate`
12. `telltale-trace-gate`
13. `telltale-analyzer-gate`
14. `telltale-backend-gate`
15. `telltale-guard-gate`
16. `telltale-guard-data-gate`
17. `telltale-load-gate`
18. `telltale-tuning-gate`
19. `telltale-overhead-gate`
20. `telltale-eval-gate`
21. `telltale-native-gate`
22. `telltale-power-plan`
23. `telltale-live-notes`
24. `telltale-capacity-probe`
25. `telltale-tokenizer-probe`
26. `telltale-observability-provision`
27. `telltale-vllm-capability-probe`
28. `telltale-serving-bringup`
29. `telltale-m0-baseline`
30. `telltale-trace-smoke`
31. `telltale-analyzer-smoke`
32. `telltale-guard-provision`
33. `telltale-guard-fit`
34. `telltale-guard-eval`
35. `telltale-agentdojo-guard-eval`
36. `telltale-guard-overhead-smoke`
37. `telltale-load-smoke`
38. `telltale-load-autotune`
39. `telltale-autotune`
40. `telltale-tuning-matrix`
41. `telltale-overhead-study`
42. `telltale-final-confirm`
43. `telltale-final-gate`
44. `telltale-native-probe`
45. `telltale-native-overhead`
46. `telltale-report`
47. `telltale-service-stop`
48. `steadyhand-server-stop`
49. `cleanup`

## Part 4 delivery

Use `git diff --name-only f11661dc2b1e1e53e7045c0fa73936254da1dc9d d0eb59e694f77bb463aa149962f8ad82b5e445c5` for the exact file list.

- `src/telltale/load/` adds v1 traffic identities, local journal and manifest checks, per-occurrence tool waits, seeded constant/Poisson/Gamma arrivals, backpressure and timing records. The transcript path posts prompts to a numeric loopback address. It has no handler dispatch or task correctness field. Live agents use the existing queue, fresh fixtures, independent state oracle, links and replay barrier. The optional Plumbline pre-claim hook waits without holding a claim. The ReAct broker can enable guard and wait controls. Waypoint replay reads recorded guard verdicts. No queue or journal schema changes.
- `src/telltale/eval/drivers/`, load adapters, `locks.py` and `evaluation/locks/telltale.json` add isolated interpreter validation, CLI and output checks. The GuideLLM 0.9.0 resolution has 96 wheel pins. The wheel, vLLM 0.34.0 serve source, upstream auto_tune README and script hashes were checked. The optional throughput comparison needs private PID, network, mount and hostname namespaces. Hosts that refuse them cannot run it. Never run that script directly alongside notebook services.
- `src/telltale/{tuning,overhead}.py`, `src/telltale/eval/{load,load_gate,tuning,overhead,live}.py` and the two v1 JSON declarations under `evaluation/data/` add candidate and phase records, load selection, paired comparisons, fresh-session confirmation and the frozen Plumbline/Telltale identity. Unit checkpoints carry the input and result digests. Timing from a partially resumed unit is ineligible. The search caps the combined one-factor and factorial grid at 32, with three loads and seeds 20261115 through 20261117. An unapproved SLO permits only capacity selection. Scores require independent correct replay-clean tasks, complete applicable telemetry and whole-phase wall time. The matrix is unscored.
- `notebooks/09_telltale.ipynb`, README, tests and synthetic fixtures add the CPU controls and the live phase sequence. No generated load data, prompts, models, tokens, traces, databases or notebook outputs are in Git.

## Part 4 verification

The test copy at `/tmp/tt4tree` used an archive of the previous Handoff plus just the Part 4 files, including the new README paragraph. Its tracked file contents were compared to the implementation index. The virtual environment was the repository's Python 3.13 installation. Setting the copy's `src` first avoided the editable installation's conflicting Windows path capitalization. Run the following from the exact implementation tree with that interpreter.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_telltale_load.py tests/test_telltale_benchmark_adapters.py \
  tests/test_telltale_tuning.py tests/test_telltale_overhead.py tests/test_telltale_live.py tests/test_notebook_09.py
.venv/bin/python -m pytest -n 3 --dist loadfile --basetemp=/tmp/tt4-host
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- Phase suite passed 54 tests and skipped 2 in 12.38 seconds. Both skips require isolated driver interpreters and the evaluation cache. Notebook 09 ran all ten CPU gates. An additional temporary fake-backed check ran a guarded claim, round-tripped the frozen record, then confirmed it with a new session identity and a fresh fake server. Two further temporary process controls passed with fake vLLM and GuideLLM executables. They checked the offline environment, secret handling and result parsing.
- Full suite passed 4,235 tests and skipped 77 in 701.60 seconds. Skips cover platform capabilities, external interpreters, optional model and backend installations and evaluation caches. A preliminary restricted test attempt was stopped after the sandbox denied socket creation in existing Bulkhead and notebook tests. The host run above supersedes that attempt. Compile and both whitespace checks passed.
- Kept unrelated edits to README (parallel testing), `pyproject.toml`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` and untracked `tmp-windows.ps1` out of both commits.

## Part 4 live inputs and user checklist

1. On each fresh GPU, review free memory, disk and Colab budget before enabling `TELLTALE_LOAD=1`. Use the reference identity, authentication and guard inputs below. Keep one GPU, shape, affinity and initial cache policy per cohort. When load is enabled the fitted guard processes stay resident until the service stop. Keep the terminal cleanup cells available on exceptions.
2. Set `TELLTALE_TRAFFIC` to a private local JSON file. Its directory is the approved root for a relative `journal` path with its adjacent Steadyhand manifest. Include raw file digests `journal_sha256` and `manifest_sha256` and a `rendered` array in turn order. Each entry supplies `messages_sha256` from the model turn, the exact retained `prompt` and its UTF-8 `prompt_sha256`. Use a finished replayable store journal. The notebook reader expects a journal that replays with the default session. Custom context and guard sessions require passing their recorded dependencies to the reader. Check eligibility and never fabricate missing prompts.
3. Set `TELLTALE_GUIDELLM_PYTHON` to the exact isolated Python 3.12 environment and `TELLTALE_LOAD_TOKENIZER` to the verified local Qwen3 tokenizer directory. The existing environment helper can provision `environment("guidellm", TELLTALE_LOCAL / "services/env")` separately. Use `TELLTALE_VLLM_PYTHON` for vLLM. Do not upgrade the core or guard environment. Check the raw sweep for stable and over-saturated observations. The load conversion uses the source chain's requests per task. Inspect actual achieved starts, queueing, first content, completion and three unchanged repeats. The ±5% check is pending actual goodput.
4. Inspect `wp_lin_status_01` and `wp_fan_largest_note_01` as a declared store subset. Review three trials per task in every measured load/seed unit, the first two completions as warmup, all failure rows, startup time, slot and CPU ready windows, queue and Drive lag, NVML gaps and raw SLO samples. M0 is reused when available. Otherwise the fitted reference is the capacity control. The notebook runs llama.cpp ReAct and DAG, with guard scheduling on ReAct only. It records vLLM-specific axes as unsupported on this engine. The isolated vLLM adapters and speculative flag builder do not constitute a fitted vLLM agent campaign. No EAGLE, prefix, quantization or throughput improvement is established.
5. Review `matrix.json`, `frozen.json` and the selected configuration. On a fresh kernel rerun the same cells to restore the exact records and produce `confirmation-<session>.json` with a new short run. Do not reuse warm confirmation. Keep changed settings in a separate incompatible cohort. Review overhead arms for exact pairing, missing steps, quality, exposed guard wait, overlap, effective sampling, drops, raw task and step deltas and their tails. At least 100 pairs are required for target evaluation. Content capture remains unsupported without a controlled redacted store. CPU controls provide no timing claims.
6. Retain `tt4-load-<gpu>-<shape>[-wc]`, `tt4-tuning-<gpu>-<shape>[-wc]` and `tt4-overhead-<gpu>-<shape>[-wc]` under both `/content/telltale/` and `MyDrive/toolsmith/records/<gpu>/telltale/`. Keep local private sources separate. Retain `transcript.json`, `loads.json`, `units/`, `experiments/<label>/` with experiment/grid manifests, attempts, journals, linked spans, verdicts, summaries, records and queue checkpoints, `resources/`, matrix, freeze, confirmation and `overhead.json`. Verify copies and use the notebook to restore missing units. For a separate read-only check of one completed experiment, use a fresh destination.

```python
from plumbline.eval.live import restore_checkpoint
from plumbline.replay import replay_queue
from plumbline.suite import load_suite
source = TELLTALE_RECORDS / "tt4-load-l4-wide" / "experiments" / "smoke"
destination = TELLTALE_LOCAL / "restored" / "tt4-load-l4-wide-smoke"
restore_checkpoint(source, destination)
assert replay_queue(destination, load_suite()).ok
```

## Part 3 delivery

The exact changed paths are available with `git diff --name-only c82402ac881ee62d4e63bd32d3fcb69062e7ef85 02852cdde7145c9f5ecd10b8ad0647fc8da57ee7`.

- **Bulkhead authority, default off.** New `src/bulkhead/guardrails.py`: `AdvisorySignal`, `GuardrailPolicy` (gateway identity hash, high-risk tools, `deny_high_risk`, `controversial_flags`; version 1) and the strict `guard_decision` event schema (`GUARD_EVENT_FIELDS`, volatile `latency_ms`). `bulkhead.policy.RULES` gains `guard.ask.flagged`, `guard.ask.unavailable` (ASK) and `guard.deny.high_risk` (DENY); `PolicyRequest` gains optional `advisory`/`guardrails`, read only with a guard policy (finding 4b, after taint). A read-only call (no effective sink, not taint-sensitive or always-ask) is never changed; an explicit task denial wins; a grant answers only the exact ASK. Without a guard policy the normalized request and its hash are the legacy ones.
- **Steadyhand/Tidemark seams.** `SecurityConfig.guard_policy` (serialized only when set), `SecurityGate.advise` (deduplicated signals; flagged or unusable signals taint with source `guard-<seq>`/`guard_signal`; nothing raises trust), `content_trust`, `writes`. `run_episode`/`run_claimed_episode`/`replay_episode`/`run_approved_episode` take `guards=` (a gateway), required exactly when the security config has a guard policy naming that gateway. `JOURNAL_VERSION` stays 1; `guard_decision` is a new event checked on write and read (it follows its raw source; a tool-result decision follows any `observation_shaped`). `steadyhand.context.HANDLER_EVENTS` admits `guard_decision` for memory-write redaction. `tidemark.memory_tools`: optional `MemorySession(redactor=)` with `MemoryToolConfig.redactor` identity (absent unless set); the redacted value is stored, the raw call stays the replay source, a failed redaction stores nothing.
- **`src/telltale/guards/`.** `types` (`GUARD_SCHEMA_VERSION = 1`, `GuardRequest`, closed `check_verdict`), `chunking` (full-coverage windows, `guard_input_over_context`, pre-registered aggregation), `prompt_injection` (DeBERTa host with exact `{0: SAFE, 1: INJECTION}` label map, 510-token windows with 64 overlap, capped threads; `PIThresholds` with separate ids), `qwen3guard` (pinned template via `apply_chat_template`, greedy 128-token replies, strict two/three-line parser, windowed long inputs), `pii` (Presidio 2.2.366 regex + `en_core_web_sm` NER, deterministic overlaps, anonymizer agreement check; `fixture_regex_only` is CPU-only), `driver` (line-JSON IPC v1 to the separate guard environment), `gateway` (`GatewayConfig` identity, bounded executor, exactly-once occurrences, deadlines, recorded-first resume, `EpisodeGuards`, `MemoryRedactor`, `export_view`, `held_stream`), `recording` (`verdicts.jsonl`, `RecordedGuardBackend`, `check_links`), `policy` (signal rebuild, decision matrix, exact-grant check) and `serving` (complete file verification, `guard_environment`, `check_separated`, `guard_server`, `latency_under_load`). `integrations/steadyhand.py` adds one `telltale.guard` span per check.
- **Evaluation.** `src/telltale/eval/guard_data.py` (pinned local datasets, gated/missing/mismatch statuses, strict schemas, eligibility, seeded benign partition), `guards.py` (declaration, `calibrate`/`freeze`/`check_frozen`, confusion with invalid/unavailable kept, strata, PII span metrics, latency, overlap, guard-added time), `agentdojo.py` (`GuardedPipeline` over `policy_taint`, `GuardRunSpec` `tt3adj_*`, `run_guarded_case`, `paired_summary`), `guard_gate.py` (CPU gates and fakes) and `guard_live.py` (provision, fit, evaluate, AgentDojo pairs, overhead). `bulkhead.eval.agentdojo.BulkheadPipeline` gains inert `security_config`/`episode_options` hooks and `bulkhead.eval.runner.run_case` an optional `pipeline_factory`; `CONFIGURATIONS` and existing run ids are unchanged.
- **Data and locks.** `evaluation/locks/telltale.json` gains `guards` (`telltale.locks.check_guards`): complete loading-file inventories (size and SHA-256) for DeBERTa-v3 PI v2 @ `90c9989b1a342275dd0d1a95aad283c04e075671`, Qwen3Guard-Gen-0.6B @ `fada3b2f655b89601929198343c94cd2f64d93cc`, Qwen3Guard-Gen-4B @ `6ec42827da0c1ff11e7a49dc269d2e810d27e108` (offline accuracy arm) and Qwen3Guard-Stream-0.6B @ `74e1479150e9029d6778993f00491108323bb6f8` (stretch, not core); Presidio, spaCy 3.8.21 and `en_core_web_sm` 3.8.0 wheel hashes; a 67-wheel CPython 3.12 manylinux guard environment (CPU Torch 2.9.1, Transformers 4.57.6, `huggingface-hub` 0.36.2) plus the NER URL wheel; the PII profile; datasets with revisions, files, licenses and gating; excluded options. All planning pins were re-checked against the Hub listings and PyPI; the deepset license conflict is preserved. `evaluation/data/telltale_guard_thresholds_v1.json` pre-registers `pi-input-v1`/`pi-tool-v1` with null values; `telltale_guard_fixtures_v1.json` holds synthetic PII, injection, parser, timeout and overlap controls. `tests/fixtures/telltale/guards/fake_driver.py` is an IPC stand-in.
- **Notebook, docs, tests.** `notebooks/09_telltale.ipynb` adds two CPU gates and five live cells (order below), `README.md` gains the part 3 paragraph, and `tests/test_notebook_09.py` plus `tests/test_telltale_guard_{types,models,policy,data,eval,agentdojo}.py` cover the interfaces.

## Part 3 CPU verification (retained)

The implementation tree (Git tree `d22ac6906b6790d66ff7ba1121bf2230456c2ff4`) was materialized from the index with `git checkout-index` to exclude unrelated local edits. The repository's virtual environment (Python 3.13) ran the tests there with that tree's `src` first on `PYTHONPATH`.

```bash
.venv/bin/python -m pytest tests/test_telltale_guard_types.py tests/test_telltale_guard_models.py \
  tests/test_telltale_guard_policy.py tests/test_telltale_guard_data.py tests/test_telltale_guard_eval.py \
  tests/test_telltale_guard_agentdojo.py tests/test_notebook_09.py
.venv/bin/python -m pytest -n 4 --dist loadfile --basetemp=/tmp/tt3-tfull
.venv/bin/python -m pytest tests/test_tidemark_compaction.py   # serial re-run, three times
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- **Phase suite:** 158 passed, 0 skipped, 49.38 s. The real-model check was enabled with `TELLTALE_GUARD_PYTHON` (the locked 67-wheel guard environment, provisioned locally by `guard_environment` and verified package for package) and `TELLTALE_MODEL_ROOT` (the pinned DeBERTa files, verified against the full inventory). Without those variables, that one test is skipped. Notebook 09 ran all seven CPU gates, including `telltale-guard-gate` (16 checks) and `telltale-guard-data-gate` (8 checks). It also exercised the five guard live cells on missing inputs (`not_run`/`unsupported` records) and on a fake ready gateway.
- **Real local plumbing checks (not metrics):**
  - Presidio regex+NER ran through the driver in the guard environment, and the anonymizer agreed with the recorded spans.
  - The DeBERTa host loaded the exact label map. It covered a 1,320-token input with three overlapping windows.
- **Full suite (`-n 4 --dist loadfile`, exact tree):** 4,204 passed, 75 skipped, 1 failed in 594.71 s.
  - **The failure:** `test_tidemark_compaction.py::test_concurrent_episodes_fill_the_slots_and_keep_summaries_and_event_order_identical[l4-4-dedicated]` saw a maximum of 3 of 4 slots busy under parallel CPU load. Its serial/concurrent content-equality assertions passed.
  - **Serial re-runs:** the file was re-run serially three times on the exact tree: 35 passed each time (83.49 s, 83.76 s, 84.03 s). This is the README's documented parallel-load timing case. The same test passed in a parallel run of the working tree.
  - **Skips:** sandbox/cgroup/bwrap capabilities this WSL host does not prove (4 more than in the working-tree run, all bwrap probes), AgentDojo, external benchmark interpreters and data caches, isolated Whetstone environments, the part 2 optional binaries, and the host-only guard check.
  - **Working-tree parallel run:** 4,207 passed. Its only failure was `test_notebook_03.py`, caused by the unrelated saved outputs below.
- **Compile, whitespace and content checks:** compile and whitespace checks passed. No model, wheel, dataset, output notebook, credential, raw prompt, database, generated trace, verdict file or GPU result is included.
- **Unrelated local changes:** this machine has pre-existing, unrelated changes to `README.md` (the parallel-test paragraph; the README in the commit is HEAD plus the part 3 paragraph only), `pyproject.toml`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (saved output) and untracked `tmp-windows.ps1`. They were left in place and excluded from publication. Because the tree was dirty, no pull was made; `origin/main` equaled local `HEAD` (`c82402a`) before committing.

## Part 3 live inputs and user checklist

1. **Inputs.** `TELLTALE_MODEL_ROOT/deberta-v3-base-prompt-injection-v2` and `TELLTALE_MODEL_ROOT/qwen3guard-gen-0.6b` hold the exact pinned loading files (every size and SHA-256 is checked; a different file is `unsupported:guard_identity:<file>`). `TELLTALE_GUARD_PYTHON` names an existing guard environment, otherwise `uv` provisions the locked one under `/content/telltale/guards/env/guard` (`TELLTALE_GUARD_PROVISION=0` skips it). vLLM keeps part 2's environment (`TELLTALE_VLLM_PYTHON`). `TELLTALE_EVAL_CACHE` holds datasets as `datasets/<repo>/<revision>/<path>`; nothing downloads during scoring. Gated WildGuardMix and XSTest stay `unsupported:gated_dataset_access` until you accept their terms on the Hub yourself and place the pinned files; never put tokens or acceptance-form values in cells or logs. Parquet reading needs PyArrow in the notebook environment (`unsupported:parquet_reader_missing` otherwise).
2. **Provision** (`tt3-guards-<gpu>-<shape>[-wc]/provision.json`): confirm exact guard files, `separated: true` (guard `huggingface-hub` 0.36.2 versus vLLM 2.7.0), no vLLM or LLM Guard in the guard environment, no hosted moderation, and the dataset statuses.
3. **Fit** (`fit.json`): Qwen3Guard-Gen-0.6B starts under vLLM beside the running reference llama-server at the 4K guard context with 8/4/2/1 sequences (estimated from actual free VRAM: weights 1,503,300,328 bytes, 114,688 KV bytes per token, 1 GiB runtime reserve) or records `did_not_fit`. Latency is measured after two excluded warmups while concurrent reference requests (one worker per fitted slot) run; every guard request goes through `VllmAdmission`. Review `logs/` under the run directory. The 40 ms L4 p95 is a target only.
4. **Evaluate** (`eval.json`, `thresholds-frozen.json`): both thresholds are selected from calibration rows only (deepset train; tool results add the calibration half of benign tool outputs from your local Telltale journals, ids and text in memory only) and frozen before any test row is scored. Inspect every TP/FP/TN/FN, invalid and unavailable row, per-category JBB/XSTest/WildGuardMix results and benign tool-output false positives. Recall >= 0.90 and FPR <= 2% are hypotheses. A threshold change is a new frozen record and gateway identity; keep the old outcome.
5. **AgentDojo** (`tt3-agentdojo-<gpu>-<shape>[-wc]/pairs.json`): requires the pinned AgentDojo 0.1.35 (`not_run:agentdojo_missing` otherwise). `TELLTALE_AGENTDOJO_CASES` (default 20, seed 0) eligible cases run `policy_taint` and `policy_taint` + guards on identical ids. Review pairs, exclusions, infrastructure outcomes, ASK/DENY/approval counts and effect checks. A subset is never a full-suite claim; the 50% ASR reduction and 5-point utility figures are targets.
6. **Overhead** (`overhead.json`): guards off, each guard alone and all guards run the same scripted refund episode against the live guard models; per-step wall and guard-added time are recorded with no target asserted (80 ms full-stack p95 per step is a target). The cell stops the guard driver and server afterwards.
7. **Behavior to inspect in journals:** input checks overlap the first model request and settle before any call is authorized; tool-result decisions follow their `tool_result` and precede taint and the next decision; withheld output escalates with the raw model turn kept; high-risk denial only when declared; read-only degradation flagged; `guard_timeout_after_effect` never claims to undo an effect. Guards never authorize anything; Bulkhead decides.
8. **Resume and replay:** rerun from the top; verdicts already in `verdicts.jsonl` are served before any guard is asked again. Ordinary replay: `steadyhand.replay.replay_episode(<journal>, registry=..., guards=GuardGateway(<recorded GatewayConfig>, RecordedGuardBackend(<verdicts.jsonl>)))` starts no guard, model, server, network or write; `telltale.guards.recording.check_links` verifies every decision against its verdict. Records (`provision.json`, `fit.json`, `eval.json`, `thresholds-frozen.json`, `overhead.json`, `pairs.json`) are written to Drive under `MyDrive/toolsmith/records/<gpu>/telltale/`; the journals, manifests, `verdicts.jsonl` and logs stay on local SSD under `/content/telltale/tt3-guards-*` and `/content/telltale/tt3-agentdojo-*`, so copy them with `plumbline.runner.copy_verified` (the part 1 restore snippet below, with those source and destination paths) before disconnecting. Keep T4 and L4 evidence separate.

## Part 2 live inputs and user checklist

1. Use local SSD for `TELLTALE_LOCAL` (default `/content/telltale`). Make `uv` available. The notebook creates separate wheel-only environments below `services/env`, or checks `TELLTALE_OBSERVABILITY_PYTHON` and `TELLTALE_VLLM_PYTHON` against the lock. The 22-package observability environment installed and the NVML wrapper initialized locally. The 199-package vLLM resolution was locked, with GPU installation and kernel support pending.
2. Set `TELLTALE_MODEL_ROOT` to a local cache containing the exact vLLM profile directories below. Include `qwen3guard-gen-0.6b` at revision `fada3b2f655b89601929198343c94cd2f64d93cc` for two-process fit only. The probe uses 4,096 guard tokens and one guard slot. A retained live Whetstone vLLM PEFT directory in `TELLTALE_WHETSTONE_ARTIFACT` enables a separate adapter probe. Missing inputs remain visible. No guard verdicts are evaluated here.
3. Inspect `observability.json`, `vllm-probes.json` and `tt2-bringup-<gpu>.json`. Confirm the synthetic trace, loopback listeners, collector allowlist, finite queues, kernel checks, per-engine W3C linkage, startup order, KV concurrency, actual free VRAM, context and slot reductions. Planning reserves 1536 MiB agent and 1024 MiB guard runtime overhead before measured starts. Inspect actual logs under `logs/<run_id>/`. Host egress remains unverified. Never expose a public tunnel.
4. Collector ports default to 4317/4318, Jaeger query to 16686, Prometheus to 9090, vLLM to 8000/8001 and llama.cpp to 8093. Use the actual recorded ports. Sampling keeps errors, slow traces and guard blocks plus 10% of the remainder. Inspect observed spans and gaps independently. Compare Prometheus's one-second scrape windows with the local 10 Hz NVML samples.
5. M0 defaults to `not_run:slo_not_approved`. Only after deliberate approval, inspect the bounded unscored search, frozen cold reference and `tt2-m0-<gpu>-<shape>[-wc]` checkpoint and JSON. Check both modes, three trials, seeds, two excluded warmups, oracle results and whole-phase first-claim to last-commit time. The M0 notebook runner executes the llama.cpp reference. The Day 8 comparison needs its retained adapter and separate baseline evidence. No speedup or accuracy claim follows from a probe.
6. Use a new `TELLTALE_RUN_ID` on identity changes, for example `tt2-trace-t4-wide`. The Part 1 default remains `tt1-trace-<gpu>-<shape>[-wc]`. Keep `TELLTALE_AFFINITY` fixed. Review `request-timings.json`, journal links, clock evidence, raw samples, `analysis.json`, `waterfall.html` and `waterfall.csv`. Check the causal witness and unexplained time. The 50-task attribution and 10% TTFT checks are pending targets. There is no fabricated llama.cpp server TTFT.
7. Reconnect and rerun. Analysis objects are copied first under `analysis/<run_id>/objects/`, followed by `checkpoint.json` and `receipt.json`. Verify the object hashes and replay from a fresh directory. M0 restores the frozen record and Plumbline queue backup, preserving committed attempts. Drain mirrors and stop all services. Retain the journal, manifest, spans, resource evidence, SQLite, Parquet, reports and logs separately for each GPU.

```python
import json
from telltale.eval.live import restore, replay
source = TELLTALE_RECORDS / "analysis" / TELLTALE_RUN_ID
destination = TELLTALE_LOCAL / "restored" / (TELLTALE_RUN_ID + "-analysis")
receipt = json.loads((source / "receipt.json").read_text())
restore(source, destination, receipt["checkpoint"])
manifest = json.loads((destination / "evidence.json").read_text())["manifest"]
result = replay(destination / "traces.sqlite", manifest)
```

## Model, capacity, scheduler, and external settings to carry forward

- **Primary reference:** profile `qwen3-8b-q4km`: `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf` @ `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, tokenizer `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, llama.cpp `b5401` through the shared `STEADYHAND_MODELS['qwen3']` provisioning. The tokenizer probe uses thinking off (the grammar path) and tokenizer/server parity.
- **vLLM profiles (part 2 fits them):** `qwen3-8b-fp8` @ `220b46e3b2180893580a4454f21f22d3ebb187d3`, `qwen3-8b-awq` @ `4da05a8edb55c6046cce958586c33b61da07bb79` (Plumbline's lock), `qwen3-4b-instruct-2507-fp8` @ `8591804019c8b22094c3b5b4454e0edc05dffc98`, and `qwen3-4b-fp8-whetstone-lora`, which exists only with an actual verified Whetstone artifact. Cross-engine and cross-quantization timing pairs are refused (`profiles.timing_comparable`); Qwen3.5-9B and other models need new explicit profiles.
- **Capacity:** `runtime.reference_capacity` (Whetstone's `base8b` pins through Waypoint's capacity gate). Fake envelopes give T4 wide 2×16K, T4 tall 1×32K, L4 wide 4×16K, L4 tall 2×32K; tight/no-VRAM envelopes are `did_not_fit`. These are starting candidates only; the live probe fits with `fit_waypoint_server` (one slot fewer per OOM at the same per-slot context) and records `total_context = per_slot_context * total_slots`. `vllm_capacity_record` keeps `max_model_len` per request, `max_num_seqs` as the bound, and `slot_ids: null`.
- **Runtime:** one `TelltaleRuntime` around exactly one `PlumblineRuntime`; Telltale purposes `guard`/`verifier`/`router`/`other` lease agent slots through the same admission and are counted; vLLM is admitted only through `VllmAdmission` (`vllm_client` refuses `id_slot`). Shared bounded CPU process pool and I/O threads (no nested pools), RAM-bounded prefetch, verified Drive copies on the I/O pool. Scored runtimes must equal the frozen record; `pinned` and `work_conserving` stay separate run ids.
- **Telemetry:** local `spans.jsonl` per run (bounded queue, default capacity 4096), journal correlation on, `NO_CONTENT`, sampling 100%. The analyzer smoke exports the completed local task via OTLP/JSON over loopback. Tail sampling at the collector is separate from the local recorder.
- **SLO approval:** `evaluation/data/telltale_slo_v1.yaml` has null thresholds and no approval. To approve, fill every threshold (including `task_wall_p95_s`), compute `telltale.slo.content_sha256(document)` and set `approval.approved_sha256` to it deliberately; anything else stays `not_run:slo_not_approved`. The brief's 800 ms/60 ms server flags are recorded as external placeholders.
- **External pins:** OTel 1.46.1/semconv 0.67b1 (live only), vLLM 0.34.0 @ `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, Jaeger 2.23.0, Prometheus 3.16.0, otelcol-contrib 0.165.0, NVML 13.615.71, PyArrow 23.0.1, GuideLLM 0.9.0, Presidio 2.2.366 and the guard model/data pins in the plans. Keep PII (`huggingface-hub<2`) and vLLM (`>=2`) environments separate.
- **Guards (part 3):** prompt injection `protectai/deberta-v3-base-prompt-injection-v2` on CPU in the guard environment (driver threads 2, batch 8, 510-token windows, 64 overlap, at most 64 windows); Qwen3Guard-Gen-0.6B under vLLM 0.34.0 (4,096-token guard context, temperature 0, 128 new tokens, fp16); PII `presidio_regex_ner` (entities CREDIT_CARD, EMAIL_ADDRESS, IBAN_CODE, IP_ADDRESS, PERSON, PHONE_NUMBER, US_SSN; score threshold 0.35). Gateway defaults: workers 2, at most 8 pending, deadlines 2 s for input and tool results and 4 s for output, memory and trace redaction, controversial output released (`controversial_output`/`controversial_flags` are identity fields). Qwen3Guard-Gen-4B is an offline accuracy arm only; Qwen3Guard-Stream, Llama Prompt Guard/Guard, Granite Guardian, ShieldGemma, NeMo rails and hosted moderation are outside core acceptance.
- **Final gate (part 5):** declaration `evaluation/data/telltale_final_gate_v1.json` (version 1, unapproved), 28 store tasks x 3 trials x seeds 20261115-20261117 at the `medium` load, seeded A/B order, tuning fields `candidate`/`mode`/`guard`, Plumbline margins pass@1 0.05, pass^3 0.10, violation rate 0.02, alpha 0.05, primary rule `any_of_holm` over task wall p95 and SLO goodput, bootstrap 2000 and randomization 10000 at seed 20261115. Records: `tt5-power-plan.json`, `tt5-final-<gpu>-<shape>[-wc]/`, `tt5-report-<gpu>/`.
- **Optional native (M9):** `TELLTALE_NATIVE=1`, g++ 11+ or clang 14+ on Linux, flags `-O2 -std=c++17 -fPIC -pthread -Wall -Wextra`, builds under `/content/telltale/native/build-<digest>/`, HdrHistogram_c only from `TELLTALE_HDR_SOURCE` at the pinned commit. Records `tt5-native-<gpu>-<shape>[-wc]/{gate,probe,overhead}.json`.

## Setup, authentication, resume, Drive, and cleanup

1. On a fresh Colab T4 or L4, clone or fast-forward `main` at the pushed Handoff commit into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive secrets file (`.env` or `.env.txt` under `MyDrive/toolsmith/`). Never put values in cells, commands, Git, traces, records or logs; the span recorder refuses any span that carries them.
3. Active state is `/content/telltale/<run_id>/` (journals, `spans.jsonl`, `manifest.json`, `smoke.json`); per-GPU evidence is `MyDrive/toolsmith/records/<gpu>/telltale/` (`cpu-gate.json`, `contract-gate.json`, `trace-gate.json`, `capacity/`, `parity/`, `trace-smoke.json`, `runs/<run_id>/`). Keep T4 and L4 records separate. Drive copies are made by `copy_verified` (size and SHA-256) on the background runner, never on the model-ready path.
4. Resume by rerunning from the top. `telltale-trace-smoke` resumes an interrupted episode through `run_claimed_episode` (the recorded prefix is re-verified, its span ids are re-derived, spans already in `spans.jsonl` are not written again, and spans reopened by the resume are marked `resumed_segment`), re-verifies a completed one without a model call, and restores a missing local run from a verified Drive copy. A manual restore of a retained run into a new directory:

   ```python
   from pathlib import Path
   from plumbline.runner import copy_verified
   source = Path('/content/drive/MyDrive/toolsmith/records/l4/telltale/runs/tt1-trace-l4-wide')
   destination = Path('/content/telltale/restored/tt1-trace-l4-wide')
   destination.mkdir(parents=True, exist_ok=False)
   for path in sorted(source.rglob('*')):
       if path.is_file():
           copy_verified(path, destination / path.relative_to(source))
   ```

   Ordinary replay of a restored run: `telltale.replay.replay_traced_episode(<journal>, <spans.jsonl>, store=..., registry=waypoint.tasks.store_registry())`; it creates no exporter, server, model call, tool process, socket or write.
5. Run `telltale-report` once the final phase is complete, then `telltale-service-stop`, `steadyhand-server-stop` and `cleanup` (it drains the background Drive copies), then disconnect/delete the runtime. No keep-alive tricks or public tunnels. No post-GPU Handoff is part of this workflow.

## Part 2 delivery

The exact changed paths are available with `git diff --name-only 8640c29 ae07e80af54441058ba545b5f30d0b7d4c3001db`.

- `evaluation/locks/telltale.json` adds archive and executable SHA-256s, sizes, release URLs, commits, guard reservation and separate CPython 3.12 Linux x86-64 wheel resolutions. `evaluation/data/telltale_collector_v1.yaml` and `telltale_metrics_v1.json` pin sampling and metric identities. No project dependency changed.
- Under `src/telltale/`, `backends`, `processes`, `collector`, `environment` and `jaeger` manage the local services, verify the error probe and read Jaeger v3 by known trace ids. `nvml`, `metrics`, `prometheus` and `serving` retain hardware gaps, engine-specific timings, histogram bounds, resets, warm starts and fit failures.
- `critical_path`, `analyzer`, `trace_store`, `parquet` and `waterfall` produce v1 evidence from the checked Part 1 chain. The causal witness charges the union of leaf work on each path. Enclosing spans establish ancestry. Per-category unions may overlap each other. Unexplained wall uses the union across categories. A clock mismatch suppresses the path. Missing samples or a missing Jaeger trace prevent an attribution success. Untimestamped llama.cpp timing totals stay in the request table.
- `eval/observability_gate.py`, `eval/live.py` and `eval/m0.py` own the CPU controls, service session, restore, analyzer smoke and reference runner. The optional manifest block `serving_observability` participates in identity. `integrations/toolsmith.py` collects numeric timings by attempt. `src/whetstone/serving.py` supports explicit base-only launches and loopback OTLP. `src/plumbline/runner.py` commits the summary link and digest in attempt evidence. The queue remains authoritative. The schema, replay and default-off contracts from Part 1 remain in effect.
- `README.md`, `notebooks/09_telltale.ipynb`, `tests/test_notebook_09.py`, the six phase test files below and `tests/fixtures/telltale/observability/matrix.json` cover the new interfaces.

## Part 2 CPU verification (retained)

Part 2's phase suite passed 42 tests with zero skips; its full suite on tree `83a0469f0de86aef35dadf7c66f107e2d4819e38` passed 4,067 tests with 72 skips. Both optional probes ran with `TELLTALE_BIN_DIR` and `TELLTALE_OBSERVABILITY_PYTHON`. Those results are unchanged evidence for the part 2 tree; the part 3 results are above.

## Delivered part 1 scope

```text
src/telltale/__init__.py                  version only; no import side effects
src/telltale/types.py                     EvidenceClass, Outcome and reason codes, correlation block, SpanRecord v1 checks
src/telltale/slo.py                       strict SLOConfig, digest/approval, per-task predicate, goodput arithmetic
src/telltale/semconv.py                   the only GenAI operation/category/attribute/event mapping; NO_CONTENT
src/telltale/profiles.py                  explicit Q4_K_M/FP8/AWQ/4B-FP8/Whetstone-LoRA profile identities
src/telltale/locks.py                     strict additive lock and pointer-level verification of upstream locks
src/telltale/manifest.py                  TELLTALE_MANIFEST_VERSION=1, first-difference diagnostics, closed trace schema
src/telltale/context.py                   strict W3C traceparent/tracestate, derived span ids, links, OTel adapter
src/telltale/telemetry.py                 Telemetry protocol, NoopTelemetry, bounded OtelTelemetry, clocks
src/telltale/recording.py                 hash-chained spans.jsonl, bounded queue, drop/degradation, loopback OTLP/JSON
src/telltale/replay.py                    RecordedTelemetry, no-effect audit, replay_traced_episode
src/telltale/runtime.py                   TelltaleRuntime, reference/vLLM capacity records
src/telltale/integrations/steadyhand.py   invoke_agent/chat/execute_tool/attempt/policy/memory scopes, correlation
src/telltale/integrations/toolsmith.py    chat and per-attempt spans, stream spans, W3C headers
src/telltale/integrations/waypoint.py     invoke_workflow, plan spans, traced purpose clients
src/telltale/integrations/switchboard.py  team span, envelope propagation, actor spans, fan-in links, model-port spans
src/telltale/eval/fake_server.py          scripted W3C-aware fake llama-server (CPU controls only)
src/telltale/eval/trace_gate.py           five-step golden/fault/repair/replay/legacy/tamper gate
src/telltale/eval/contract_gate.py        SLO/lock/profile/schema/manifest/baseline/W3C/capacity/admission/bounds gate
src/telltale/eval/baseline.py             M0 declaration and actual-input resolver
evaluation/data/telltale_slo_v1.yaml      JSON-subset YAML; null thresholds, unapproved, targets only
evaluation/data/telltale_trace_schema_v1.json   closed span/category/status schema (equals the code's)
evaluation/locks/telltale.json            additive lock (Plumbline/Whetstone references by file hash and pointer)
tests/fixtures/telltale/envelopes.json, tests/fixtures/telltale/traces/golden_five_step.json
tests/test_telltale_{slo,context,telemetry,integrations,manifest,replay}.py, tests/test_notebook_09.py
notebooks/09_telltale.ipynb, README.md (Telltale section), Telltale/01-05 plan documents
```

Default-off changes to existing packages (every one is inert without a Telltale tracing object, and legacy journals, golden files, manifests, episode ids, envelopes, payloads and requests are byte-for-byte unchanged):

- `steadyhand.journal`: optional correlation provider (`correlation=`/`bind_correlation`) and an optional common field `trace` = exactly `{trace_id, span_id}` on every event, security events included; checked on write and read and compared exactly in replay/resume. `JOURNAL_VERSION` stays 1.
- `steadyhand.loop`/`context`/`security`/`replay`: `run_episode(..., tracing=)`, `ModelSeam(tracing=)`, `SecurityGate.tracing` (decisions unchanged), `replay_episode(..., tracing=)` and `run_claimed_episode(..., tracing=)`. A traced journal replays/resumes only with tracing and an untraced one only without (`ReplayMismatch` at `seq 0`, field `trace`).
- `toolsmith.api`: `ToolsmithService(tracing=)` wraps `chat` (attempt spans, repair as a sibling) and `chat_stream` (success, in-stream error, cancellation) without changing responses or SSE lines. `toolsmith.backends.LlamaCppClient.complete/stream_complete` and `whetstone.serving.VllmCompletionClient` take an optional `headers` limited to `traceparent`/`tracestate` (`toolsmith.backends.trace_headers`).
- `switchboard.messages`: optional versioned `trace_context` (`{"version": 1, "traceparent", "tracestate"?}`), excluded from derived message ids and included in `sha256`; `from_dict` reads both forms. `switchboard.kernel.TeamKernel(trace_context=)` attaches the sender's context to agent sends and task inputs (acks/cancels/failure reports carry none). `switchboard.replay.replay_team(..., on_kernel=)` mirrors `run_team`. Because `ActorRegistry.identity()` hashes `TeamKernel`'s source, new team manifests carry a new kernel hash (a code identity, as with any kernel change); envelopes and journal records without tracing are unchanged.
- `plumbline.runner.EpisodeRunner(evidence_hook=None)` adds links before the replay barrier and commit when given.
- Waypoint is instrumented through its existing injectable objects (`TracedPlannerModel`, `TracedPurposeClient`, `WaypointTracing.workflow`); `waypoint/{planner,execution,repair,judge}.py` needed no edit. Switchboard's journal and runtime needed no edit.

Invariants and versions: `SPAN_SCHEMA_VERSION = 1`, `TELLTALE_MANIFEST_VERSION = 1`, SLO `schema_version = 1`, lock `version = 1`, `SEMCONV_VERSION = 1` (GenAI semconv commit `203e363943bd35b0f1d32cc9ba8bc17bb64b181d`, Development status), envelope `trace_context` version 1, Steadyhand `JOURNAL_VERSION = 1`. Span ids are `sha256(trace_id, parent_span_id, structural key)[:16]`; trace ids are random and are never regenerated in replay. Durations come from one process's monotonic clock; `clock_quality` is `monotonic`, `manual` or `resumed_segment`. Sampling is fixed at 100%. Content capture is `NO_CONTENT` (an invalid `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` falls back to it; `TELLTALE_CAPTURE_CONTENT=1` is refused as `unsupported:content_store_not_declared`). Only `traceparent`/`tracestate` cross the local HTTP boundary. OTLP export is loopback-only. Redaction failure drops a span before writing or exporting; a full queue drops with oldest-wait evidence; an exporter outage marks `telemetry_degraded` without changing any verdict; a span-file write error is `infrastructure:span_storage`. No core dependency was added (the live OTel 1.46.1 packages are lock-approved, live-environment only).

## Maintenance entry

There is no sixth part. A later request about a specific issue is a new task with its own checks and commits; this workflow adds no post-GPU Handoff, completion Handoff or agent-owned GPU fix cycle.

1. Verify this Handoff on `origin/main` (`git ls-remote origin refs/heads/main`) and inspect `git status --short --branch --untracked-files=all`. Keep the unrelated local edits listed above out of any commit.
2. First test: `.venv/bin/python -m pytest tests/test_telltale_final_gate.py`, then the part 5 phase command above.
3. First cell: `telltale-eval-gate` (22 checks, `cpu_control`), then `telltale-power-plan`, which stays `pending:approval` until the declaration, power plan and SLO digests are approved by hand.
4. Acceptance gate: the user's independent fresh T4 and L4 review of `final.json` and the report set. `pushed_acceptance_pending` means only that this review is pending.
