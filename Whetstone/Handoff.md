# Whetstone Part 6 pre-GPU handoff

**pushed_acceptance_pending** · [Paired M8 evaluation and write-up](06-paired-ablations-forgetting-and-report.md) · 2026-12-13 04:04 UTC

No live GPU run, quality score, validation win, speedup or shipment decision is claimed. Independent T4 and L4 review remains pending. No live RESULTS.md has been generated.

## Publication and scope

- `main` on `origin` at `https://github.com/shreyasnarahari/bare-metal-agent.git`. The base and previous [Part 5 handoff](05-adapter-export-and-serving.md) are `633f75f85b1d006ce011ccedf75533185375a798`. Its implementation was `d24423d1f911e4075b737bfd2f0a3098ecf4b6eb`.
- Part 6 implementation `e14164ec5398734c7452c535d3e79417c87296c5`. The next commit contains this handoff alone. Compare `git rev-parse HEAD` with `git ls-remote origin refs/heads/main` at publication.
- The workspace's unrelated README paragraph on parallel tests, `pyproject.toml`, `notebooks/03_bulkhead.ipynb`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py` and untracked `tmp-windows.ps1` remain outside the commits. No credentials, private model calls, weights, snapshots, generated reports, databases or notebook outputs are committed.

## Delivered interfaces

The version 1 protocol extends `src/whetstone/manifest.py` and `src/whetstone/eval/baselines.py` with the M8 phase and artifact identities. In `src/whetstone/eval/`, `matrix.py` declares one-factor arms and the hypothetical plan. `live.py` verifies Part 5 candidates and runs the Plumbline queue. `gates.py` uses the pre-registered primary comparison, family Holm correction, safety and public checks. `ablations.py` preserves the mode-level denominators, exclusions, matched pairs and uncertainty. The main comparison is grammar-on ReAct against base-8B-no-think with a 0.01 pass@1 margin. The family comparator is base-4B. Keep K=5, pass@1, pass^3 and pass^5. Regression, missing evidence and inconclusive outcomes block shipment.

`environment.py`, `public.py`, `interactive.py`, `bfcl.py`, `when2call.py`, `tau2.py`, `forgetting.py` and `drivers/{public,bfcl_single,when2call,forgetting}.py` provide offline probes, local broker calls, pinned scoring and replay. `evaluation/locks/whetstone.json` pins the added data, drivers and source files. The lock hash changed. Keep older evidence under its original identity and use fresh run roots for the new comparison.

`evaluation/data/whetstone_forgetting_v1.json` declares 70 MMLU-Pro questions across 14 categories, five validation examples per category, 50 GSM8K positions with five training examples, 50 IFEval positions and 32 UltraChat test-gen positions. IDs use pinned file order except for MMLU-Pro question IDs. Pre-outcome choices are seed 42, greedy generation and a maximum two-percentage-point drop for each slice. Strict GSM8K controls the decision. Flexible extraction is diagnostic. IFEval keeps prompt and instruction strict and loose metrics. The local chat rubric is non-comparable.

`latency.py` checks compatibility for cold Q4_K_M comparisons, first-token and decode timings, per-task time and correct replay-clean tasks per minute. `report.py` derives the final CSV, JSON, SVG and Markdown from retained evidence. `gate_runner.py`, `tests/fixtures/whetstone/eval/control.json`, the phase tests below, README and `notebooks/08_whetstone.ipynb` provide the CPU entry points.

## CPU verification

The clean candidate was built from the Git base plus the exact changed paths with the repository's Python 3.13 environment. All eight notebooks' CPU gates were included. The full suite was divided into two disjoint groups so the asynchronous backup and concurrency checks ran without competing workers. Commands used in the candidate and whitespace checks in the checkout follow.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_whetstone_{matrix,gates,bfcl,when2call,tau2,forgetting,latency,eval_report}.py tests/test_notebook_08.py
.venv/bin/python -m pytest tests/test_tidemark_memory_backup.py tests/test_tidemark_compaction.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/w6-33fd --ignore=tests/test_tidemark_compaction.py --ignore=tests/test_tidemark_memory_backup.py
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

The serial group passed 46 tests in 79.80 seconds. The parallel group passed 3,864 tests with 72 skips in 454.81 seconds. Combined coverage was 3,910 passes and zero failures. Skips covered optional Linux sandbox capabilities, upstream data and benchmark environments, and the pinned training and public interpreter probes. The final phase suite passed 55 tests with one environment skip in 131.99 seconds, including all 24 notebook 08 checks. Compilation and both whitespace checks passed. All 1,168 staged paths matched the comparison tree by Git blob hash.

The phase run initially exposed a timing-dependent assertion in the fake teacher autotune test. Only that test fixture changed during the full run. The final phase run used an equal-duration fake clock to verify the declared yield comparison. Live timing and all production code stayed unchanged.

The earlier parallel run hit the stale-snapshot assertion in `test_a_failed_mirror_is_durability_lag_never_a_claimed_checkpoint`. The unmodified backup file passed all 11 tests serially. Part 6 controls exercise a real scripted five-trial journal run, resume without new model calls, audited replay, the hand-calculated 4/5, 0.4 and zero pass rates, all four gate outcomes, missing-artifact refusal, and a changed score against the retained reply. Both MMLU-Pro parquet hashes, both When2Call input hashes and selected upstream scoring files were checked separately. No public benchmark model was run.

## Fresh-session order and review

1. On separate fresh T4 and L4 sessions start from a clean fast-forwarded checkout at the published SHA. Use only `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive environment file. Keep values out of driver arguments, logs and cells. Use the local SSD at `/content/whetstone` and durable `/content/drive/MyDrive/toolsmith/records/<gpu>/whetstone/`.
2. Run `environment`, `drive-and-secrets`, `install-project`, `hardware`, `whetstone-settings`, `steadyhand-runtime`, `whetstone-cpu-gate`, `whetstone-contract-gate`, `whetstone-harvest-gate`, `whetstone-renderer-gate`, `whetstone-mask-visualizer` and `whetstone-data-gate`.
3. Run `whetstone-capacity-probe`, `whetstone-tokenizer-probe`, `whetstone-baseline-autotune`, `whetstone-m0-baselines`, `whetstone-m0-report`, `whetstone-template-parity` and `whetstone-harvest-smoke`. Use both base profiles and retain the matching M0 controls. Keep all 36 tasks and six modes unless deliberately approving a subset. The baseline is Qwen3-8B Q4_K_M with thinking off. Thinking remains a grammar-off cohort. The student is Qwen3-4B-Instruct-2507 with HF tokenizer revision `cdbee75f17c01a7cc42f958dc650907174af0554` and template SHA-256 `64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326`.
4. Run `whetstone-public-data`, `whetstone-teacher-autotune`, `whetstone-rejection-sample`, `whetstone-decontaminate`, `whetstone-corpus-report`, `whetstone-packing-gate`, `whetstone-training-gate`, `whetstone-training-environment`, `whetstone-train-smoke`, `whetstone-train-autotune`, `whetstone-train-main` and `whetstone-training-report`. Follow [Part 2](02-verified-traces-renderer-and-loss-mask.md) through Part 4 for approved inputs, isolated environments and validation. Require zero residual contamination and complete eligible mixes. The 15k main mix requires 9,000 verified own examples. Do not weaken selection to fill a shortfall.
5. Run `whetstone-export-gate`, `whetstone-export`, `whetstone-serving-probe`, `whetstone-adapter-smoke`, `whetstone-serving-autotune` and `whetstone-artifact-report`. Keep the verified training records, exported artifacts, probes, 50-task smoke and frozen serving candidates. Separate adapter-over-Q4, merged Q4/Q8 and full-precision vLLM PEFT. Use llama.cpp b5401 and the pinned vLLM 0.34.0 environment. Never batch different adapters together.
6. Run `whetstone-eval-gate` and `whetstone-power-plan`. Inspect the task list, seed order, cluster assumptions, five-point hypothetical drop, Monte Carlo error, selected validation-qualified main adapter and margins. Power uses a balanced cluster-size approximation. The initial cell deliberately pauses. After independent approval set `WHETSTONE_APPROVED_POWER_SHA256` to the exact displayed proposal digest and rerun the cell. A changed protocol requires a new run directory.
7. Run `whetstone-public-environment` and `whetstone-eval-autotune`. The latter rechecks the Part 5 bounded unscored search by useful replay-clean tasks per whole minute and freezes the results. It does not repeat that search. Review every failed candidate. T4 2×16K and L4 4×16K are starting points with 32K tall alternatives. Keep total context equal to slots times per-slot context, shedding slots before reducing coverage. Freeze cache, KV, worker, thread, batch, prefetch and scheduler settings. Separate pinned and work-conserving cohorts. Inspect model-ready and CPU-ready windows, idle time, queues, migration, Drive lag and whole-phase times. The 95% and 85% utilization figures are targets.
8. Run `whetstone-m8-matrix`, `whetstone-ablations`, `whetstone-public-evals`, `whetstone-forgetting`, `whetstone-latency`, `whetstone-regression-gate` and `whetstone-report`. Review every raw denominator, unpaired ID, exclusion, grade, new severe violation, Holm result, public answer and latency compatibility refusal. Review negative or inconclusive outcomes without deleting any failed cells. Verify mirrors, restore on a fresh kernel, and check replay. Finish with `steadyhand-server-stop` and `cleanup` even after failures, then disconnect the runtime.

## Offline inputs and limitations

Prepare isolated interpreters in advance. Set `WHETSTONE_BFCL_PYTHON`, `WHETSTONE_TAU2_PYTHON`, `WHETSTONE_VLLM_PYTHON`, `WHETSTONE_EVAL_CACHE`, `WHETSTONE_BFCL_SOURCE`, `WHETSTONE_TAU2_SOURCE` and `WHETSTONE_MODEL_DIR`. The environment cell verifies existing installations and local files. It does not install or upgrade packages. The cache needs `bfcl/`, `tau2/`, `when2call/` and `lm_eval/` subdirectories with the exact relative paths and SHA-256s in the evaluation lock. BFCL source points to the parent of `bfcl_eval`. Tau2 source points to the checkout containing `data/tau2`. Use bfcl-eval 2026.3.23, tau2 2.0.0, lm-eval 0.4.13 and local vLLM. Keep the training and vLLM Hub environments separate.

The selected comparison uses the verified main QLoRA r32 adapter over Q4. The Part 5 exporter supports the student profile only, so the 8B upper bound remains unavailable without a suitable export. Web search is unsupported. Format sensitivity records native validity on the pinned IDs with an explicit refusal for additional upstream formats. When2Call log likelihoods remain separate from local judgments. Telecom uses the pinned text orchestrator with the additional subset and a fixed 8B user and judge on the same GPU. Verify dual-tool synchronization, reward coverage and two-server fit on the actual hardware. Never treat a simulator or grader failure as agent evidence.

Single-turn BFCL AST checks and IFEval instruction checks run in isolated environments. Replay uses their retained checker outputs, linked replies, MCQ likelihoods and recorded judge responses. It does not re-execute the external Python checkers. Interactive Plumbline runs recompute their verdicts from retained evidence. Latency uses store tasks only. Concurrencies 1, 4 and 8 above the selected frozen slot ceiling are excluded from measured pairs. No cross-engine speed claim is supported. Verify first-failure attribution against the underlying grade. Missing or single-cluster intervals can leave the family gate inconclusive.

## Retention and restore

Keep `ws6-matrix-<gpu>-<shape>[-wc]/` with power, approval, environment, freeze, coverage and gate JSON, Plumbline run directories, queue checkpoints, events, journals, grades, native calls and resource samples. Public, forgetting and timing summaries live under that run. Preserve the interactive ledgers and local timing journals as well as mirrored files. For separate archives use `ws6-public-<benchmark>-<gpu>`, `ws6-forgetting-<gpu>`, `ws6-latency-<gpu>-<shape>[-wc]` and `ws6-report-<gpu>`. The report writes locally to `results/whetstone/`. Keep RESULTS.md, episodes.csv, ablations.csv, public.csv, forgetting.csv, latency.csv, comparisons.json, metrics.json and the four SVGs together. The record-only report cell performs no Drive copy.

Restore to an empty SSD tree after restoring Parts 1–5 with the same identities. Use the matching GPU, shape and affinity. Resume only verified committed units. Do not repeat unknown effects.

```python
from plumbline.runner import copy_verified
from whetstone.eval.baselines import restore_cohort
suffix = "-wc" if WHETSTONE_AFFINITY == "work_conserving" else ""
run = f"ws6-matrix-{DRIVE_RECORDS.name}-{WHETSTONE_SHAPE}{suffix}"
src, dst = WHETSTONE_RECORDS / run, WHETSTONE_LOCAL / run
for path in src.glob("ws6-*"):
    if path.is_dir():
        restore_cohort(path, dst / path.name)
for path in src.rglob("*"):
    rel = path.relative_to(src)
    if path.is_file() and not rel.parts[0].startswith("ws6-"):
        copy_verified(path, dst / rel)
```

## Maintenance

Start with `git status --short --untracked-files=all`, a clean fast-forwarded checkout and the same virtual environment. Run `tests/test_whetstone_matrix.py` first, then the full phase and notebook checks. Begin notebook maintenance at `whetstone-eval-gate` after restoring verified Part 5 inputs. Require exact replay, K=5 pairing and coverage, every independent decision and the live report barrier before making a release claim. This is the sixth and final planned implementation part.
