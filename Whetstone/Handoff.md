# Whetstone Part 3 pre-GPU handoff

**pushed_acceptance_pending** · [Teacher data, decontamination, mixing and safe packing](03-teacher-data-decontamination-mix-and-packing.md) · 2026-12-12 14:06 UTC

No live T4 or L4 run has been performed. Public downloads, local-teacher generation (M4), the real contamination report, the corpus arms (M5), the live attention probe and every model-quality result remain pending. CPU gates and the scripted teacher are control-plane evidence only.

## Publication

- Branch `main` on `origin` at `https://github.com/shreyasnarahari/bare-metal-agent.git`. Verify the published handoff with `git ls-remote origin refs/heads/main` against `git rev-parse HEAD`.
- Part 3 base and previous handoff `3fdaec17eebaa952f1432e698cb514725d657e05`, the [Part 2](02-verified-traces-renderer-and-loss-mask.md) pre-GPU handoff. Its implementation was `d77a45fc0793d344b090680112b76e32f8d939cd`.
- Part 3 implementation `aa44a9eeed7cda3d915931f3443de81c18e0295f`. The following commit delivers only this document.

## What's available

`public_data.py` reads every public dataset from the new `public_data` section of `evaluation/locks/whetstone.json`. The section pins repository, full revision, license, gating, role, category, adapter, upstream provenance and files. Pinned files are checked by bytes and SHA-256. Gated xLAM has no hash in the unauthenticated API, so its authorized download is hashed and the observed SHA-256 is recorded in `downloads.json` and `public.json` before any row is read. A missing hash is never treated as a hash. UltraChat shards are resolved from the Hub tree at the pinned revision and matched to their pinned LFS hashes. Downloads stream through `httpx` into an isolated cache, hashing while writing, and the token travels only as a header. Seven strict adapters (xLAM, xLAM irrelevance, ToolACE, Hermes, Glaive, When2Call, UltraChat) emit part 2 `Conversation` records or categorized rejects. Source types go through one reviewed mapping (`SCHEMA_MAP_VERSION = 1`). Open objects, unknown types and anything Toolsmith's grammar compiler refuses are `constraint_unsupported`. Every call is validated with Toolsmith's parser and validator. Malformed rows are rejected, never repaired. APIGen-MT (CC-BY-NC) is excluded and NexusRaven (no license) is evaluation-only.

Public rows get their family from reviewed operation rules in `evaluation/data/whetstone_mix_v1.json`, applied to the original tool names before any augmentation. A row with any unmapped tool, or a train-family row that mentions a held-out risk term, is `quarantined:unmapped_family`, as the part 1 holdout and its own weather-row fixture require. Rows without tools (general replay) have no tool family; they are split by stable source id and still face every text layer.

`teacher.py` freezes `evaluation/data/whetstone_teacher_v1.json` before any candidate: the local base-8B profile (Qwen3-8B Q4_K_M, llama.cpp b5401, non-thinking, grammar on, hosted endpoints forbidden), N=4 (4–8 allowed), T=0.7, the declared seed rule, maximum tokens and context, two infrastructure retries, never retrying unknown effects, a bounded unscored autotune, and eight training-only store templates in train families. The templates expand to 217 deterministic variants. Each variant's reference must reach its gold on a fresh store and match its declared family, and its scripted reference control must pass on the real episode path. Paraphrases come from one leased teacher call. They must keep every literal and marker of the source goal and are rejected, never corrected.

Each candidate runs on a fresh store through `run_claimed_episode` with Bulkhead's policy layer (only the template's tools plus store reads allowed). Every model call holds a teacher lease, raw replies are recorded per candidate attempt (`RecordedLlamaClient`), slot ids are recorded, and post-write snapshots are fsynced. Steadyhand's `score_episode` is the oracle. A candidate becomes `provenance="rejection_sampled"` only after the oracle passes and part 2's `verify` replays it cleanly. Repairs, invalid output, oracle failures and policy mismatches are candidate rejections. Backend failures are `infrastructure` and retry under a new attempt label up to the bound, then become `infrastructure_retries_exhausted`. Exceptions with unknown effects are `unknown_effects`. None of these ever becomes a training example. Resume truncates only a torn final append, drops an accepted sample whose candidate record never committed, and re-derives completed journals with no model call. `yield.json` reports data yield per family and template (`data_yield_not_model_accuracy`). `replay_teacher` re-derives every record on the audited replay thread.

`decontaminate.py` hashes `DecontaminationConfig` from the mix declaration and the holdout. The exact layer covers a rename- and order-invariant schema shape plus the normalized query, informative argument multisets and upstream source ids. The 13-gram layer stores user and argument payloads in 16 SQLite shards, with exact matching for fields under 13 tokens. The near-duplicate layer is 128-permutation MinHash in 32×4 bands, re-scored by exact Jaccard (0.7, or 0.5 when the arguments are equal). The optional MiniLM screen is declared but disabled and could only add hits. Evaluation sources are the four holdout suites, Plumbline paraphrases, Steadyhand review tasks, BFCL (every `data/BFCL_v4_*.json` at the pinned commit), tau2, When2Call test and UltraChat test. The family holdout is enforced independently of text. Any hit removes or quarantines the training row. Exact hits cannot be reviewed away; near-duplicate false positives need a versioned review ledger and stay listed. Augmentation must prove that undoing the renames returns the original gold calls, and an augmented evaluation row stays contaminated. The verdict is `zero` only when every required source is indexed with hashes and the re-screen of kept rows is empty. Otherwise it is `nonzero` or `insufficient_evidence`, and training is blocked. Reports carry ids and hashes, never row text.

`mix.py` implements the pre-registered arms: `mix`, `own_only` and `public_only` × `a0`/`a10` × 1k/4k/16k, plus the main `ws3-corpus-mix-15k-a10` for two epochs. Selection uses largest-remainder allocation and per-category prefixes of one stable order (source priority, then a seeded hash), with declared caps (Glaive at most 2,000). There is no upsampling or duplication. A shortfall is `insufficient_data` with actual counts. `data_manifest` (`WHETSTONE_DATA_VERSION = 1`) lists only complete arms as trainable, and only under a zero contamination verdict.

`packing.py` renders through part 2's `normalize` and ledgers every sample over 8,192 tokens with its actual length; nothing is truncated or split. Bins are deterministic best-fit decreasing over whole samples. `check_bins` proves no token loss, per-sample position resets, exact `cu_seq_lens` and an untrained first label for every sample. Packing is used only when both the live FlashAttention isolation probe and TRL's own pinned `pack_dataset` check pass. Otherwise the decision is the explicit unpacked fallback with its `unsafe_packing:<reason>`. T4 (compute 7.5) always falls back. Bins are planned from lengths alone and streamed into the shard one at a time, each checked as it is written. Shards are fsynced, hashed and bound to the decision hash.

`runtime.py` gains `WhetstoneRuntime.end_owner`, so a finished candidate or paraphrase frees its pinned slot. The CPU gates are `eval/data_gate.py` and `eval/packing_gate.py`. `eval/packing_gate.py` also runs the isolated `corpus` and `packing` workers. Fixtures are in `tests/fixtures/whetstone/{public_data,teacher,decontamination,packing}/`.

## CPU verification

The publication candidate was materialized in a temporary worktree from `HEAD` plus the exact part-owned files, using the repository's Python 3.13 virtual environment and `PYTHONPATH` set to the candidate's `src`. The README carried only the Whetstone hunks. Unrelated local edits were excluded.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_whetstone_public_data.py tests/test_whetstone_teacher.py \
  tests/test_whetstone_decontaminate.py tests/test_whetstone_mix.py tests/test_whetstone_packing.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/ws3-pt --durations=12
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- The part 3 and notebook 08 phase tests passed all 82 checks in 110.50 seconds when run serially.
- The full run passed 3,764 tests with 68 skips and zero failures in 451.07 seconds (pytest-xdist, six workers, `--dist loadfile`). The skips are the same categories as Part 2: external benchmark data and environments, unproven bubblewrap capabilities, opt-in integration tests and delegated cgroups.
- Compilation and both whitespace checks passed. The staged index tree `976f3edb38aafa0fceeeb7c1632e6787add85ae9` equals the tested candidate tree (1,109 tracked files).

The CPU data gate covers the following:

- **Public:** all seven adapters reproduce their reviewed accepted/reject/label/split counts, and the license and hash refusals hold.
- **Teacher:** 24 scripted candidates give 12 accepted, 10 failed and 2 unknown effects. One backend failure per variant is retried and accepted. Two paraphrases are valid and two invalid. Every raw call carries a lease. Replay is effect-free and a rerun makes zero model calls.
- **Decontamination:** every planted collision is removed or quarantined at its expected layer, clean controls are kept, augmentation cannot launder an evaluation copy, the stand-in verdict is zero after removal, and replay is effect-free.
- **Mix:** a declared CPU subset is deterministic, and an over-large arm reports `insufficient_data`.
- **Packing:** the overlength fixture is ledgered at 9,080 tokens, tampered bins and shards are refused, the toy isolation probe separates boundary-aware from leaky attention, and the CPU decision is the unpacked fallback.

These controls prove logic, not a clean real corpus.

## Independent T4 and L4 checklist

1. Use fresh sessions and a clean fast-forwarded checkout. Configure only the names `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive environment file. Keep values out of code, logs, reports and command lines. Local SSD is `/content/whetstone` (`WHETSTONE_LOCAL`); the Drive root is `/content/drive/MyDrive/toolsmith`.
2. Run the part 1 and part 2 cells in notebook order through `whetstone-mask-visualizer`, then `whetstone-data-gate`. Review its JSON. Part 1's `whetstone-capacity-probe` and `whetstone-baseline-autotune` must have fitted and frozen `base8b`; the teacher reuses that shape.
3. `whetstone-public-data`: review licenses, gating and every recorded hash in `ws3-public-<gpu>/public.json` and `downloads.json`. xLAM needs `HF_TOKEN` authorization; a 401 is listed under `failures` and leaves the other sources running. Confirm APIGen-MT and NexusRaven never appear as training sources. UltraChat parquet needs `pyarrow` in the serving kernel; Colab normally provides it. Without it the source is listed as `failed`, the other sources still adapt, and `ultrachat_test` stays unindexed, which blocks a zero verdict. Expect most public rows to be `quarantined:unmapped_family` (see limitations).
4. `whetstone-teacher-autotune`: confirm the local GGUF, the canonical template, `enable_thinking=False` and that no hosted endpoint appears anywhere. Review every unscored configuration and the frozen record under `teacher/<shape>-<affinity>-{autotune,frozen}.json`.
5. `whetstone-rejection-sample`: inspect `ws3-teacher-<gpu>-<shape>[-wc]/`. That includes raw native turns in `model_calls/`, seeds and slot ids in `candidates.jsonl`, journals, reviews and snapshots under `episodes/`, per-family yields in `yield.json`, and every infrastructure, unknown-effect and repair rejection. Yield is not accuracy. Never fill a target with weak rows. The replay must report zero effects.
6. Point `WHETSTONE_BFCL_SOURCE` at the directory holding the pinned `bfcl_eval` package (commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`). Point `WHETSTONE_TAU2_SOURCE` at the pinned tau2 checkout. Then run `whetstone-decontaminate`. Review the thresholds, every collision in `screen/decisions.jsonl`, the family assignments and `screen/contamination.json`. Anything except `zero` (including `insufficient_evidence` from an unindexed source) stops training. Optional near-duplicate reviews go in `WHETSTONE_DECONTAMINATION_REVIEWS` (version 1; reviewer and rationale required).
7. Set `WHETSTONE_TRAIN_PYTHON` and `WHETSTONE_TOKENIZER_DIR` exactly as for Part 2. The training environment must also provide `datasets 4.7.0`/`pyarrow` for UltraChat parquet, and FlashAttention 2 on L4. Run `whetstone-corpus-report`. Inspect actual proportions, every arm's targets, actuals and shortfalls in `arms.json`, and the over-context ledger.
8. `whetstone-packing-gate`: inspect TRL's `pack_dataset` check (pinned `trl/data_utils.py` SHA-256 `24e80d9427de17026cc74e25a7b11612746d57d213317b82132ff1bc7ae9468b`), the live two-sample probe, `decision.json`, shard hashes and `data-manifest.json`. On T4 the expected result is the unpacked fallback with `unsafe_packing:compute_capability_75_below_80`.
9. Check model-ready/CPU-ready utilization, ready-but-idle, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/migration and Drive lag in `resources.json` and `resource_samples.jsonl`. The 95%/85% figures are targets only; do not add artificial work.
10. Restore on a fresh kernel and rerun the cells. The public phase re-verifies `public.json`. The teacher phase serves recorded work with zero new calls and replays. Decontamination reopens the hash-checked index. Run `steadyhand-server-stop` and `cleanup` even after a failure. Keep the Drive mirrors.

## Run ids, retained evidence and restore

- `ws3-public-<gpu>/`: `public.json`, `downloads.json`, `public/<source>.jsonl` (accepted records and categorized rejects).
- `ws3-teacher-<gpu>-<shape>[-wc]/`: `teacher.json`, `controls.jsonl`, `paraphrases.jsonl`, `candidates.jsonl`, `accepted.jsonl`, `yield.json`, `resources.json`, `episodes/`, `model_calls/`, `paraphrase_calls/`, `resource_samples.jsonl`.
- `ws3-decontamination-<gpu>/`: `index/manifest.json`, `screen/decisions.jsonl`, `screen/contamination.json`, `screen/kept.jsonl`. Raw SQLite shards stay on local SSD.
- `ws3-corpus-<gpu>/`: `samples.jsonl`, `over_context.jsonl`, `render_reject.jsonl`, `arms.json`, a `ws3-corpus-<mix>-<size>-a<abstention>.ids.json` per arm, and `report.json`.
- `ws3-packing-<gpu>/`: `decision.json`, `shards.json`, the raw (and packed) shard, `report.json`, `data-manifest.json`.
- Restore copies with `plumbline.runner.copy_verified` into an empty local directory, then reruns the cell. For example, for the teacher run:

```python
from plumbline.runner import copy_verified
run_id = WHETSTONE_TEACHER_RUN
for path in sorted((WHETSTONE_RECORDS / run_id).rglob('*')):
    if path.is_file():
        copy_verified(path, WHETSTONE_LOCAL / run_id / path.relative_to(WHETSTONE_RECORDS / run_id))
```

Private prompts, candidates, conversations, SQLite databases, shards, caches, model files, blobs, secrets and notebook outputs never enter Git.

## Limitations and scope

- **Public rows are mostly quarantined by design.** The part 1 holdout maps rows only to its eight store/sandbox families and quarantines anything unmapped. Public rows on unrelated APIs (weather, finance and so on), and abstention rows offering such tools, are therefore `quarantined:unmapped_family`. Only rows whose tools match a reviewed train-family operation rule can train. Expect the `public_function_calling` and `abstention` categories to be short, with `insufficient_data` reported for review. Admitting out-of-domain public rows would require a new reviewed holdout (a new data and gate identity), never an edit to this one.
- **Adapters for unconfirmed shapes may reject real rows.** The adapters follow the inspected first-row schemas. When2Call and the test files are read strictly (labels only from `answer_type`/`label`/`category`), so live reject counts are the first real check of conformance. Mismatches surface as categorized rejects, never silent acceptance.
- **Lock hash change.** Adding `public_data` and the two declaration hashes changed the lock file hash. An interrupted M0 run started on an earlier commit cannot resume under part 3. Completed M0 records still replay and report.
- **Teacher scope.** The teacher covers store templates only. `sandbox.file_reports` needs the proven sandbox and is not generated in version 1. Autotune varies N and episode workers inside part 1's frozen base-8B server shape; other server shapes would be separate declared configurations. The several-thousand-trace goal is not guaranteed.
- **Packing.** Whole-episode splitting is disabled (`split_policy` exclude). The embedding screen is declared but disabled.
- **Preserved outside these commits:** the unrelated edits to `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb`, `pyproject.toml`, the README parallel-test paragraph, and untracked `tmp-windows.ps1`.

## Part 4

After remote SHA verification, begin [Part 4](04-lora-qlora-smoke-and-main-training.md) with `tests/test_whetstone_training_config.py`. Add `whetstone-training-gate` after `whetstone-packing-gate`. Part 4 may train only from a data manifest whose contamination verdict is `zero`, using a complete arm listed in `trainable_arms`, the frozen packing decision (packed with its bin hash, or the explicit unpacked fallback) and the recorded shard hashes. It must refuse any other corpus. Independent GPU review can proceed in parallel.
