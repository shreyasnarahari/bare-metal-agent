# Part 4 — LoRA/QLoRA smoke, fitting, and main training

**Track and source:** [Whetstone, Agent Track Day 8 of 10 (Nov 14, 2026)](https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/).
**Milestone / effort:** brief M1 (1 day) and M6 (1.5 days): 50 steps on 500 public samples with save/resume, then main QLoRA r=32, α=32–64, all linear layers, LR about 1e-4–2e-4, two cosine epochs, packing and held-out-family validation. External VRAM/hour/unit estimates guide user planning only.
**Package / component:** `src/whetstone/training/`, an isolated TRL/PEFT driver, fit/autotune records, checkpoint/manifest/replay support, and CPU fakes.
**Depends on:** [part 3](03-teacher-data-decontamination-mix-and-packing.md): clean mixed shards, exact labels and boundary-safe packing; [part 1](01-run-contract-model-profiles-and-m0-baselines.md): source model identities and M0; [part 5](05-adapter-export-and-serving.md) later completes M1's dual-server export acceptance.
**Concrete outputs:** smoke and main PEFT adapters with complete hyperparameter/data/template identities, measured training fit/throughput/peak-VRAM records, resumable local/Drive checkpoints, held-out-family validation evidence, and declared ablation adapters.

## Outcome and scope

Train only from a sealed part 3 manifest. The default arm is QLoRA on Qwen3-4B-Instruct-2507 with `target_modules="all-linear"`, r=32, α=32, LR 1e-4, two cosine epochs and the frozen data/packing configuration. A bf16 LoRA arm uses the same data/rank/alpha/LR schedule where bf16 is actually supported; a fp16 fallback is a separately named arm and is never reported as bf16 evidence.

The M1 smoke and M6 main run share one driver and checkpoint contract, not one identity. M1 is exactly 50 optimizer steps on a declared 500-public-sample subset, saves and resumes once, and records measured training tokens/second and peak VRAM. M1's GGUF/vLLM load requirements close in part 5. M6 selects by held-out-family validation and later M8, never by training loss alone. “Beats base-4B on validation” and “no loss spikes” are outcomes to test, not facts to write before training.

## What already exists

- Part 3's raw/packed shard hashes, actual mix, assistant labels, over-context ledger, position-ID/attention evidence and `unsafe_packing` fallback. A changed shard, label, holdout or bin requires a new training identity.
- Part 1's inspected HF student weights/template, M0 base-4B and base-8B records, capacity/resource sampler, frozen serving settings and no-effect replay contract.
- `src/toolsmith/prompting.py`: canonical serving renderer and token identities used by the training adapter metadata.
- `src/tidemark/runtime.py`: CPU/GPU/RAM/VRAM/disk/queue/Drive-lag samples and ready-window utilization summaries; `src/waypoint/eval/tuning.py`: bounded candidate and frozen-shape mechanics.
- `src/toolsmith/artifacts.py`, `src/toolsmith/drive.py`: atomic local copies, Drive flush/mount and idempotent shared caches used for checkpoint mirrors.
- `src/plumbline/eval/runner.py`: small training-only, unscored correct-replay-clean task smoke used during autotune; it never becomes M8 selection evidence.
- `tests/plumbline_public_support.py`, `tests/switchboard_support.py`: existing isolated-driver/fake-server patterns for CPU wiring without Torch, CUDA or training packages.

No TRL, PEFT, bitsandbytes, datasets, accelerate, Unsloth or vLLM package is installed in the repository's core development environment. They are not added to `pyproject.toml` or silently installed by a unit test.

## Inspected package stack and hard environment split

The primary backend is **TRL + PEFT**, not Unsloth. Direct pins and actual APIs were inspected on 2026-12-12:

| Component | Exact pin and source evidence | Use / caveat |
|---|---|---|
| Python / Torch | Python 3.12; `torch==2.14.0` (requires Python >=3.10); vLLM 0.34.0 uses the same Torch | Install CUDA wheels from the declared index, hash them, and probe actual driver/CUDA/dtype support. No CPU test downloads Torch |
| Transformers | `transformers==5.18.0`, `AutoModelForCausalLM`, `AutoTokenizer`, `BitsAndBytesConfig`, `trainer.train(resume_from_checkpoint=True)` | Minimum needed by TRL assistant-only loss. The training and vLLM environments may share this version but not one dependency resolution |
| TRL | `trl==1.19.0`; commit `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`; `SFTConfig` SHA-256 `3bf48107b21044e96b505c92ebd529b3d16eb1c03e9950cb0f92c62471e6faf0`; `SFTTrainer` SHA-256 `b85b8f7ea6a077a7a28c310cc6f83e85bbd69e841b5bcdf5071fa1bdb098df62`; `chat_template_utils.py` SHA-256 `7c8dfa565ef9780a46c55374cf9a0098458ab38431797604bce8dc6f58b1369d` | `assistant_only_loss=True`, `max_length=8192`, `packing`/`packing_strategy="bfd"`, `padding_free`, exact TRL collator, validation and resume. No `bfd_split` or `wrapped` |
| PEFT | `peft==0.22.0`; commit `0ea6d9656692aacf3f2e996cb156bcdfeaa63963`; `src/peft/tuners/lora/config.py` SHA-256 `f24a940da3c04139e3995107f3d5a5e8c956bbcc66e52a154864ddbaf00607a5`; `peft_model.py` SHA-256 `240b95031ebff2e9c212e0c352c75f05cd97dd4c8dc42d41477e596d4b5927c8` | `LoraConfig(target_modules="all-linear")`, `get_peft_model`, `save_pretrained`; merge only from a full-precision source in part 5 |
| Accelerate / data | `accelerate==1.16.0`, `datasets==4.7.0`, `huggingface-hub<2` (choose a pinned compatible 1.x), `pyarrow>=21` | TRL requires datasets >=4.7.0. All dataset shards and package wheels are hash-checked |
| Quantization | `bitsandbytes==0.51.0`, `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=<measured>)`, paged optimizer | Probe NF4/double-quant forward/backward on the actual GPU. T4 is not assumed to support bf16; no GPU-name dtype branch |
| Attention | `flash-attn==2.8.3.post2` only when the pinned wheel/source probe supports Torch/CUDA/compute capability | Required for padding-free FlashAttention 2. Unsupported build means `unsafe_packing` and explicit unpacked training, not an unsafe packed run or an unreviewed upgrade |
| vLLM (separate environment) | `vllm==0.34.0`, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, `torch==2.14.0`, `transformers>=5.16.1,<5.23` pinned at 5.18.0, `huggingface-hub>=2` pinned separately | Used by part 3/5/6 in its own environment. `datasets 4.7.0` requires `huggingface-hub<2` while vLLM requires >=2, so **one shared environment is forbidden** |
| Unsloth | Optional separate backend only; latest inspected release is not silently adopted | Its published VRAM/context figures are external estimates. No Unsloth backend is required for core acceptance and no package is added without a separate reviewed profile |

The lock records direct pins, the fully resolved isolated environments, wheel hashes, driver hashes and environment-probe results. An environment conflict or hash mismatch is `unsupported:environment`, never a reason to resolve “latest” during a run. Public BFCL/tau2 environments remain separate as in Plumbline.

## What this part adds

```text
src/whetstone/training/__init__.py             # no Torch import at core import time
src/whetstone/training/config.py               # TrainingConfig, LoRA/QLoRA arms and schema version 1
src/whetstone/training/capacity.py             # detected dtype/fit/memory probes and did_not_fit records
src/whetstone/training/driver.py               # isolated python -s -P SFT entry point
src/whetstone/training/runner.py               # smoke/main/ablation orchestration and bounded retries
src/whetstone/training/checkpoints.py          # atomic checkpoint sets, validation, Drive restore
src/whetstone/training/tuning.py               # bounded unscored training/serving autotune and freeze
src/whetstone/training/validation.py           # paired held-out-family NLL and finite-loss/spike checks
src/whetstone/training/replay.py               # recorded training/log/metric replay, never retraining
src/whetstone/eval/training_gate.py             # fake backend/checkpoint/resume/config CPU gate
tests/fixtures/whetstone/training/            # tiny shards, fake optimizer/checkpoint/log/corruption cases
tests/test_whetstone_training_config.py
tests/test_whetstone_training_capacity.py
tests/test_whetstone_training_runner.py
tests/test_whetstone_training_checkpoints.py
tests/test_whetstone_training_validation.py
tests/test_notebook_08.py
notebooks/08_whetstone.ipynb
Whetstone/Handoff.md                          # pre-GPU operational state for this phase
README.md                                     # CPU-only implementation status
```

The isolated driver receives only local file paths and non-secret configuration. `HF_TOKEN` is used by the provisioning parent to download/hash models and is never placed in driver argv, JSONL, logs or adapter metadata. The training environment imports Whetstone plus its pinned dependencies; vLLM and public evaluation run under different interpreters. GPU serving stops before training starts and does not resume until the training process and its VRAM are released.

## Training configuration and invariants

`WHETSTONE_TRAINING_VERSION = 1` fixes:

- `run_id`, code/model/HF weight/tokenizer/source and training-template hashes, data/raw/packed/contamination/holdout manifests, exact package/CUDA/driver and attention backend identities.
- `method` (`qlora` or `lora`), base quantization, NF4/double-quant settings, compute dtype, `rank`, `alpha`, `dropout`, `use_rslora=False`, exact discovered target modules and `modules_to_save=[]`.
- learning rate/schedule/warmup/weight decay, two epochs, seed/data order, micro-batch, gradient accumulation/effective batch, gradient clipping, optimizer, gradient checkpointing, `max_length=8192`, packed/unpacked mode, validation and checkpoint cadence.
- M1's special `sample_count=500`, `max_steps=50`, public-only subset and required resume; M6's full sealed mix, held-out-family validation and declared ablation label.

Main defaults are r=32, α=32, LR 1e-4, cosine, all linear. The implementation enumerates actual `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` modules and fails if any are missing or an embedding/lm-head is accidentally selected. No special tokens or embeddings are trained.

Rank ablations are r ∈ {8,32,128} with α=32 and the same LR/data/schedule, so rank is the intended difference. Data-size arms are {1k,4k,16k}; source arms are own-only/public-only/mix; abstention arms are 0%/10%; LoRA and QLoRA use the same main data and optimization settings where supported. QLoRA-8B is a separate explicit upper-bound profile and fit, never a silent substitution for the 4B student. Ablation arms are a predeclared one-factor-at-a-time list, not an accidental full Cartesian explosion.

QLoRA loads the exact part 1 HF source with NF4/double quantization. `lora` loads the same full-precision weights with the probed dtype. NF4 training, bf16/fp16 LoRA training, adapter-over-Q4_K_M, merged-bf16→Q4_K_M and merged→Q8_0 are separate arithmetic/artifact identities. Validation and M8 must name the actual artifact, not just the training method.

## Measured fit, dtype, and useful autotune

`TrainingFit` first estimates then measures base weights, adapter weights, gradients, optimizer state, activation/logit workspace (including the 151,936-token vocabulary), CUDA context, attention workspace and free margin. It uses total/free VRAM, vCPU, total/free RAM, local disk, compute capability, actual config, batch/sequence/packing and optimizer choices. An estimate never becomes a measured peak.

Dtype support comes from actual CUDA capability plus finite forward/backward probes, not `torch.cuda.is_bf16_supported()` alone. If bf16 is unsupported, QLoRA may use probed fp16 compute; the bf16 LoRA arm records `unsupported:bf16`, while any optional fp16 LoRA arm has a different label. T4 and L4 are not hardcoded into dtype or fit outcomes.

Every serving smoke enforces `total_context = per_slot_context * total_slots`; OOM sheds slots without reducing per-slot context, and a required one-slot failure is `did_not_fit`. No evaluation task or training row is shortened to obtain a fit.

The bounded unscored phase starts with M1-scale work and tries declared caps of micro-batch, gradient accumulation, packed/unpacked mode, attention backend, gradient checkpointing and CPU dataloader/prefetch depth. It never changes the 8,192-token sample requirement or silently drops rows. Each candidate:

1. Loads and performs finite forward/backward steps while sampling actual peak VRAM/RAM/CPU/GPU and disk. OOM reduces micro-batch or episode/slot concurrency only; otherwise it records `did_not_fit`.
2. Runs the same short training workload and a fixed training-only unscored task smoke through the existing recorded/replay-clean harness. Rank completed correct replay-clean tasks per minute of whole-candidate wall time, with validated training examples/second and measured tokens/second as secondary training telemetry. Do not rank by loss or completed-but-wrong tasks.
3. Retains every candidate, fixed/untuned dimension, crash/OOM, ineligible and replay failure. A candidate that cannot pass data/mask/replay checks is ineligible even if faster.

The selected model/data/template/quantization/rank/LR/batch/thread/worker/scheduler/prefetch/packing configuration is frozen before M6 and before any paired timing comparison. `pinned` cache measurement and `work_conserving` throughput remain separate. Record model-ready slot occupancy only for serving smoke, allocated-CPU utilization during CPU-ready windows, ready-but-idle, correct tasks/minute and whole-phase wall time, plus training GPU/RAM/VRAM/disk/queue/migration/Drive lag. The 95%/85% figures are tuning targets only, never outcomes to manufacture with extra epochs or busy loops.

## Checkpoint, validation, replay, and failure behavior

Checkpoints occur every declared 100–200 main steps (M1 uses a cadence that proves a mid-smoke resume), with at most two retained per run. Each checkpoint set includes adapter/model files, optimizer/scaler/scheduler/trainer state, RNG/data cursor, exact config and manifest, training-log prefix and required tokenizer/template metadata. `save_total_limit=2` applies only inside that run and never deletes unrelated files.

Every set is written to a temporary local directory, fsynced, hash-indexed and atomically renamed, then copied object-first/manifest-last to Drive on bounded I/O threads. A set is durable only after all sizes/SHA-256s verify. Resume uses `trainer.train(resume_from_checkpoint=True)` only after checking all required files, package/model/data/template/step identities and RNG/data order. A torn, foreign, rolled-back or partially mirrored set is `checkpoint_invalid` and cannot silently restart from step zero.

Held-out-family validation uses the pre-registered public validation rows, never training or M8 test rows. Compute paired per-example next-token loss with the same labels and no packing leakage, plus base-4B NLL under the same configuration. `validation_not_improved`, non-finite loss, or a predeclared loss-spike rule remains visible and blocks shipping until reviewed; it is not edited out of the log. Validation loss is not task accuracy and cannot satisfy M8.

Failure records include `did_not_fit`, `unsupported:bf16`, `unsupported:environment`, `unsafe_packing`, `checkpoint_invalid`, `data_identity_mismatch`, `masked_empty`, `non_finite_loss`, `loss_spike`, `validation_not_improved`, `infrastructure`, and `infrastructure_retries_exhausted`. Training retry is allowed only before an optimizer step or from a verified checkpoint; a possibly corrupted optimizer/adapter state is never retried as though clean.

Ordinary replay reads the sealed config, shard/bin identities, checkpoint/log records and validation responses, then re-derives counts, metrics, validation tables and report links. It never initializes CUDA, trains a step, loads a model for generation, calls a tool/network, writes persistent memory or copies Drive. With Whetstone disabled no training environment or server lifecycle change occurs, and every existing model profile, episode/unit ID, manifest, golden journal and replay remains unchanged.

## Notebook cells owned by this part

1. Add `whetstone-training-gate` after `whetstone-packing-gate`: fake backend config/dtype/fit, checkpoint crash/resume, identity/tamper and validation tests without Torch/CUDA.
2. Add `whetstone-training-environment`: build and hash-check the isolated training environment, stop all serving, probe actual CUDA/dtype/NF4/attention and record `unsupported`/`did_not_fit` explicitly.
3. Add `whetstone-train-smoke`: M1's 500 public samples, 50 steps, save/resume and measured training throughput/peak VRAM. No number is prefilled.
4. Add `whetstone-train-autotune`: bounded unscored candidates and training-only correct replay-clean task smoke, then freeze the complete M6 shape.
5. Add `whetstone-train-main` and `whetstone-training-report`: main and declared ablation adapters, held-out-family validation, record-derived training report and verified Drive mirrors. `whetstone-export` remains a later cell.
6. Extend `tests/test_notebook_08.py` for fake package probes, train/resume/autotune wiring, no-secret logs and no-live-evidence barriers.

## Ordered implementation tasks

1. Implement strict training configs, isolated environment provisioning and measured dtype/NF4/attention/fit probes.
2. Implement the TRL/PEFT driver with exact model/data/template identities, target-module checks and M1/M6 profiles.
3. Implement bounded training autotune/freeze, resource telemetry and training-only unscored correctness smoke.
4. Implement atomic local/Drive checkpoints, exact resume, validation and no-effect record replay.
5. Add declared ablation configurations, notebook gates/live cells and real/fake-backed tests.
6. Run final-tree checks and publish only through the implementation-phase procedure.

## Tests

- **Unit/config:** main and every ablation identity, all-linear module discovery, no embeddings/special tokens, rank/alpha/LR invariants, forbidden strategies, package conflicts and secret-free driver envelopes.
- **Fit/integration:** fake and real-package-gated dtype/NF4/attention probes, estimated-versus-measured VRAM, OOM micro-batch reduction, `did_not_fit`, and no serving process while training owns the GPU.
- **Runner/autotune:** M1 500/50 declaration, correct replay-clean selection rather than completed/loss selection, bounded candidates, frozen shape, separate affinity policies and no mid-pair resource change.
- **Checkpoint/replay:** save/resume continues at the exact step/data cursor/RNG, torn/foreign/rolled-back checkpoints fail at exact fields, Drive restore repeats no completed step and ordinary replay initializes no Torch/CUDA/model/tool/network.
- **Validation/evaluation:** paired NLL on held-out families only, non-finite/spike/not-improved outcomes, no M8 row used for model selection, and no external VRAM/time/target printed as local evidence.
- **Notebook/security:** real CPU gate, fake environment/train/resume paths, AST/no outputs/shared cells, no tokens/private prompts in logs or adapter metadata.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_whetstone_training_config.py \
  tests/test_whetstone_training_capacity.py tests/test_whetstone_training_runner.py \
  tests/test_whetstone_training_checkpoints.py tests/test_whetstone_training_validation.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Environment-gated integration tests run only when `WHETSTONE_TRAIN_PYTHON` points to the exact locked training environment and `WHETSTONE_EVAL_CACHE` to hash-checked inputs. Their actual counts/skips are recorded; the core suite never installs training packages.

## Required live verification (user-run only)

After part 4's remote-verified pre-GPU Handoff, on separate fresh T4 and L4 sessions:

1. Check the Resources panel and locked training environment, then run from the top with secret-name-only authentication. Verify serving has stopped, actual CUDA/driver/NF4/dtype/attention probes pass, and no training package changed the core or vLLM environments.
2. Inspect `whetstone-training-gate`, exact HF weight/template/data/contamination/packing hashes and all-linear targets. No missing evaluation holdout, masked-empty row or unsafe packed bin may proceed.
3. Run M1 and inspect its 500-public-sample/50-step declaration, mid-checkpoint resume, measured tokens/second, peak VRAM and finite training log. Part 5 will verify the saved adapter in both servers.
4. Review every unscored autotune candidate, including correct replay-clean smoke results and whole-candidate wall time. Confirm the frozen M6 configuration before training; never tune on M8.
5. Inspect main/ablation logs, held-out-family NLL against base-4B, loss-spike/not-improved outcomes and actual data/mix/rank/method labels. Do not interpret validation loss as task accuracy or promise that the adapter wins.
6. Review CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag telemetry, model-ready/CPU-ready windows, ready-but-idle and whole-phase wall time. The 95%/85% figures are targets only.
7. Kill and restart the session, restore the latest fully verified checkpoint and confirm exact resume without re-executing completed steps. Drain/hash-check mirrors, keep serving stopped until training VRAM is released, and retain `ws4-smoke-<method>-<gpu>`, `ws4-main-<method>-r32-<gpu>`, and declared ablation IDs with configs, checkpoints, logs, validation and resource records.

## Acceptance criteria

- M1 trains/saves/resumes on the exact 500/50 declaration and produces a hash-identified PEFT adapter for part 5; measured throughput and peak VRAM are recorded only from the live run.
- M6 and every declared ablation use sealed data and exact frozen identities, with no unsafe packing, accidental embedding training, hidden evaluation leakage or mid-comparison resource change.
- Checkpoint restore is exact, validation uses only held-out-family validation rows, failures remain visible and ordinary replay never retrains.
- The CPU-tested implementation and pre-GPU Handoff are pushed and remote-verified. Part 5 may begin immediately; M1's dual-server acceptance completes there.

## Pitfalls and explicit non-goals

- Do not merge into a 4-bit base, train on raw tool observations, silently truncate to `max_length`, use an unsupported dtype, or call fp16 evidence bf16.
- Do not use one environment for incompatible `datasets` and vLLM Hub requirements, resolve latest packages, send `HF_TOKEN` to the driver, or train while llama-server/vLLM still owns VRAM.
- Do not select by training loss alone, tune on M8, hide loss spikes, treat validation NLL as accuracy, or claim any brief VRAM/hour/unit figure as measured.
- No GGUF export, dual-server acceptance, M8 gate, GRPO, DPO, Unsloth backend, multi-LoRA, speculative decoding, Qwen3.5, A100 or RunPod work belongs to this part.

## Phase delivery and pre-GPU Handoff

This procedure runs only after implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes on `main`, pulling only clean with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials. Never use broad add, destructive reset/clean, force push, automatic history resolution, retry loops or embedded tokens.
4. Review the staged diff and `git diff --cached --check`; commit `Whetstone: implement part 4 LoRA and QLoRA training` and record its SHA.
5. Update `Whetstone/Handoff.md` before GPU review with `pushed_acceptance_pending`, base/implementation/previous-Handoff SHAs, branch/remote/UTC, delivered paths/interfaces/invariants/schema versions, exact CPU commands/counts/skips/compile/diff results and pending T4/L4 evidence.
6. Include ordered cells, model/GGUF/tokenizer/template/training-environment/capacity/scheduler settings, secret-name-only setup/resume/Drive/cleanup, user checklist, run IDs/manifests/checkpoints/logs/metrics/resource samples/reports, durable paths and restore commands, limitations/skips/dirty paths/exclusions, and part 5's exact first test/cell and acceptance gate.
7. Commit only the Handoff as `Whetstone: hand off part 4 for GPU acceptance`; push both with `git push origin main`; require `git ls-remote origin refs/heads/main` to equal the local Handoff SHA. Stop on failure without force, automatic rebase/merge or retries.
8. Part 5 may begin immediately after remote verification. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, evidence-verification workflow, agent-owned GPU fix cycle or separate post-GPU status.
