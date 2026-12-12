# Whetstone Part 4 pre-GPU handoff

**pushed_acceptance_pending** · [LoRA and QLoRA training](04-lora-qlora-smoke-and-main-training.md) · 2026-12-12 15:13 UTC

No live training, GPU fit, throughput, validation improvement or adapter quality is claimed. M1 requires independent save/resume evidence, and Part 5 completes its dual-server checks. M6 requires the sealed main mix and measured held-out-family validation.

## Publication and scope

- Branch `main`, remote `origin` at `https://github.com/shreyasnarahari/bare-metal-agent.git`. The base and previous [Part 3 handoff](03-teacher-data-decontamination-mix-and-packing.md) are `32f099e890118a25a41d73a4a0dde205e39e078b`. Its implementation was `aa44a9eeed7cda3d915931f3443de81c18e0295f`.
- Part 4 implementation `e19b682cfcb99424362eeb4719b4858f01984342`. The next commit contains only this handoff. Compare `git rev-parse HEAD` with `git ls-remote origin refs/heads/main` at publication.
- The checkout's pre-existing edits to `notebooks/03_bulkhead.ipynb`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, the README paragraph on parallel tests, `pyproject.toml` and untracked `tmp-windows.ps1` are outside this delivery. No weights, shards, credentials, live prompts, checkpoints or notebook outputs are committed.

## Interfaces and invariants

The version 1 interfaces live under `src/whetstone/training/`. `config.TrainingConfig` declares phases, profiles and arms. `capacity` separates estimates from measurements. `environment` provides offline provisioning and probes. `data.prepare` rechecks the [Part 2](02-verified-traces-renderer-and-loss-mask.md) labels, holdout, contamination ledger and Part 3 selection. The Part 3 manifest builder in `src/whetstone/mix.py` now preserves the shard hash and nullable packed entry. Previously it attempted to coerce both to dictionaries.

`runner.run_phase` launches `driver` under the isolated interpreter with `-s -P`, an allowlisted environment and local inputs. TRL receives conversational metadata with previously verified labels, skips dataset preparation and uses its own collator. Packed runs require passing Part 3 isolation and TRL checks, whole-sequence BFD bins, FlashAttention 2 and restarting positions. An unpacked decision stays unpacked. No truncation is allowed above 8,192 tokens.

`tuning.freeze` ranks eligible three-step trials by correct replay-clean training tasks per whole minute, with throughput tie-breakers. The four fixed tasks are drawn from the training-only teacher declaration. Trials use micro-batches 1, 2 and 4, effective batch 16, bounded workers and prefetch. OOM ends escalation. Packing, attention and gradient checkpointing are fixed within the search. A trial without correct tasks cannot win. The one-slot task probe uses a 16K ceiling. This search runs locally on the adapted model and has no M8 role.

`checkpoints` snapshots the trainer directory and hashes every file including optimizer, scheduler, RNG, tokenizer, adapter, training arguments, progress and fp16 scaler. The latest pointer follows verification. Local and mirrored stores retain two sealed steps each. Trainer scratch is temporary. A torn or foreign checkpoint blocks resume. Only trusted private records should be restored. `validation` compares paired adapter-minus-base NLL on the public validation split of each held-out family. A nonnegative family-mean delta, nonfinite loss or a loss above four times the preceding ten-step median blocks shipment. `replay` re-derives summaries from retained evidence without importing CUDA or training libraries.

## CPU verification

The clean candidate was materialized from the base and exact changed paths using the repository Python 3.13 environment. Every notebook's CPU gates are included in the full suite. Commands used in the candidate and whitespace checks in the checkout follow.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_whetstone_training_config.py tests/test_whetstone_training_capacity.py \
  tests/test_whetstone_training_runner.py tests/test_whetstone_training_checkpoints.py \
  tests/test_whetstone_training_validation.py tests/test_notebook_08.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/ws4-f90c --durations=12
.venv/bin/python -m pytest tests/test_tidemark_compaction.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/ws4-p2ac --ignore=tests/test_tidemark_compaction.py
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

Phase tests passed 53 checks with one skip in 99.47 seconds. The initial parallel suite passed 3,797 with 69 skips and one timing failure in 426.20 seconds. The Tidemark compaction case observed three busy slots instead of four under load. Its content checks passed. The final verification split the same tree into two disjoint groups. All 35 compaction tests passed serially in 76.62 seconds. The remaining 3,763 passed with 69 skips in 396.34 seconds. Combined coverage was 3,798 passed, 69 skipped, zero failures. Skips covered unproven sandbox capabilities, opt-in integration and cgroup tests, external benchmark environments and data, and the pinned training probe requiring both WHETSTONE_TRAIN_PYTHON and WHETSTONE_EVAL_CACHE. Compilation and both whitespace checks passed. All 1,127 staged paths matched the tested candidate by Git blob hash.

`src/whetstone/eval/training_gate.py` exercises a simulated step-25 restore and completion at step 50, RNG corruption, replay, tuning and validation failures. Tests include `tests/fixtures/whetstone/training/cases.json` and the six files above. A separate temporary 500-row synthetic input check passed through Part 3 rendering, manifest and shard creation and Part 4 admission. A changed raw shard was refused. This checks the data path only.

## Independent T4 and L4 checklist

1. Use separate fresh sessions. Start from a clean checkout at the published SHA. Keep `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive environment file. Provision only in the parent. Keep vLLM, BFCL and tau2 environments separate. The training worker gets no secret values or remote model names as command-line inputs.
2. In `notebooks/08_whetstone.ipynb`, run `environment`, `drive-and-secrets`, `install-project`, `hardware`, `whetstone-settings`, `steadyhand-runtime`, then the CPU, contract, harvest, renderer, mask visualizer and data gates. Run capacity and tokenizer probes, baseline autotune, M0 baselines/report, template parity and harvest smoke. Preserve the Part 1–3 evidence. The serving baseline is Qwen3-8B Q4_K_M with llama.cpp b5401. T4 2×16K and L4 4×16K are starting candidates, with 32K tall alternatives. Require `total_context = per_slot_context * total_slots`. Keep `pinned` and `work_conserving` cohorts separate.
3. Run public data, teacher autotune, rejection sampling, decontamination, corpus report and packing gate in order. Use the approved BFCL and tau2 inputs from Part 3. Check `verdict=zero` and the selected arm's actual count. The 15k main mix needs 9,000 accepted own rows. The current bounded teacher declaration alone cannot supply that many. An insufficient arm remains blocked. Never fill it by repeating or weakening examples. M1 needs 500 distinct eligible public rows.
4. Run `whetstone-training-gate` and `whetstone-training-environment`. Check that all serving has stopped and no external GPU server still occupies VRAM. Inspect CUDA, free memory, actual dtype and NF4 forward/backward results, package identities and packing evidence. Missing settings leave work unrun. The worker uses an 8,192-token admission probe and retains separate memory estimates and measured peaks.
5. Run `whetstone-train-smoke`. Require 500 public examples, 50 optimizer steps and a recorded resume from 25. Inspect the local and mirrored checkpoints and actual tokens/s and peak bytes. Run `whetstone-train-autotune` and review every candidate, including failures, before accepting the freeze. Inspect resource samples, CPU-ready work, queue/slot idle time, GPU memory, RAM, disk and mirror durations. The 95% and 85% utilization figures remain tuning targets.
6. Run `whetstone-train-main` followed by `whetstone-training-report`. Default QLoRA uses NF4 with double quantization, probed compute dtype, all seven linear projections per layer, rank and alpha 32, zero dropout, cosine LR 1e-4, two epochs, seed 42 and paged AdamW 8-bit. There is no embedding, head or special-token training. Check the frozen settings, actual sample counts, every validation pair and all blocking outcomes. NLL is not task accuracy. Restore and repeat the report on a fresh kernel. Finish with `steadyhand-server-stop` and `cleanup`, including on failure.

## Environment and restore

- Reuse the separate `WHETSTONE_TRAIN_PYTHON` provisioned for Parts 2 and 3. For offline provisioning the parent can use `WHETSTONE_WHEELHOUSE` with the reviewed, fully resolved `requirements.lock` and every referenced wheel. Use the same environment for the earlier cells. The builder requires hashes and binary wheels, with no package index. A prebuilt interpreter records installed versions and package record fingerprints. Original wheel receipts must be retained separately. No CUDA wheel set was resolved or installed on the CPU host.
- Use Python 3.12, Torch 2.14.0, Transformers 5.18.0, TRL 1.19.0, PEFT 0.22.0, Accelerate 1.16.0, datasets 4.7.0, bitsandbytes 0.51.0, a compatible pinned 1.x Hub and pyarrow ≥21. FlashAttention 2.8.3.post2 is optional for unpacked training. Pin the CUDA-specific wheels to the actual machine.
- Set `WHETSTONE_MODEL_DIR` and `WHETSTONE_TOKENIZER_DIR` to the complete local HF student snapshot `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Use the source template hash `64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326` and the verified derived training template from Part 2. GGUF weights never enter training.
- `WHETSTONE_TRAIN_ARMS` defaults to `main`. Optional comma-separated labels are `rank8`, `rank128`, `size1000`, `size4000`, `size16000`, `a0`, `own`, `public`, `lora-bf16`, `lora-fp16` and `upper8b`. Compare the 4k source and abstention arms against their matching 4k controls. Own-only has zero abstention by declaration. The upper bound requires `WHETSTONE_8B_DIR` with the independently pinned teacher HF weights and its own fit. It retains the student tokenized data. No arm substitutes for a failed one.
- Local default `/content/whetstone`. Durable root `/content/drive/MyDrive/toolsmith/records/<gpu>/whetstone`. Keep the Part 3 source, corpus, screen, manifest, decision and shard files. Retain `ws4-environment-<gpu>`, `ws4-smoke-qlora-<gpu>`, `ws4-tune-b<batch>-w<workers>-<gpu>`, `ws4-main-qlora-r32-<gpu>`, `ws4-<arm>-<gpu>` and the affinity-specific phase summaries and freeze. Work-conserving run directories append `-wc`. Retain `identity.json`, `latest.json`, sealed `step-*` directories, estimates, samples, evidence, reports and the local tuning journals. The main save cadence is 100 steps and the final step. Keep private files out of Git.

Restore the exact Part 3 records, matching model and environment first. On an empty SSD restore the sealed groups below in the notebook kernel. The driver also verifies and restores the latest durable trainer state on launch. Re-run the appropriate cell with the original settings. Do not edit a pointer to bypass a mismatch.

```python
from plumbline.runner import copy_verified
gpu = DRIVE_RECORDS.name
for prefix in ("ws3-public-", "ws3-decontamination-", "ws3-corpus-", "ws3-packing-", "ws4-"):
    for group in WHETSTONE_RECORDS.glob(prefix + "*"):
        if gpu not in group.name:
            continue
        files = group.rglob("*") if group.is_dir() else [group]
        for path in files:
            if path.is_file():
                copy_verified(path, WHETSTONE_LOCAL / path.relative_to(WHETSTONE_RECORDS))
```

## Part 5

After remote SHA verification, start [adapter export and serving](05-adapter-export-and-serving.md) with `tests/test_whetstone_artifacts.py` and `whetstone-export-gate` after `whetstone-training-report`. Require hash-linked artifacts, exact source and tokenizer identities, full-precision merge only, distinct arithmetic paths, capacity checks, reload and dual-server parity before claiming acceptance. Independent GPU review may proceed in parallel.
