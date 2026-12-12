# Part 3 — Teacher data, decontamination, mixing, and safe packing

**Track and source:** [Whetstone, Agent Track Day 8 of 10 (Nov 14, 2026)](https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/).
**Milestone / effort:** brief M4 (1.5 days) and M5 (1 day): local 8B rejection sampling at N=4–8 and T=0.7, several thousand verified traces as a target, exact/13-gram/MinHash decontamination, schema-family holdout, license manifest, and a final corpus with zero remaining exact/near-duplicate evaluation hits as the acceptance target.
**Package / component:** `src/whetstone/teacher.py`, `public_data.py`, `decontaminate.py`, `mix.py`, `packing.py`, and versioned dataset manifests.
**Depends on:** [part 2](02-verified-traces-renderer-and-loss-mask.md): verified canonical samples, exact renderer/masks and source replay; [part 1](01-run-contract-model-profiles-and-m0-baselines.md): holdouts, M0 teacher profile, fitted slots and lock.
**Concrete outputs:** recorded local-teacher candidates and accepted trajectories, strict public adapters, contamination report, deterministic source mix, over-context ledger, position-ID-safe packed shards, and a complete data manifest.

## Outcome and scope

Create a license-clean, decontaminated SFT corpus without allowing evaluation tasks, schemas, arguments or near duplicates into training. Correctness comes from existing state oracles and policy evidence, never a hosted judge. Data generation is unscored pipeline work: teacher pass rates are logged by training-only tool family, but they are not benchmark accuracy and cannot select a final model on M8 outcomes.

The default mixture is a declared starting hypothesis to ablate, not a promised ratio: approximately 60% verified own/teacher traces, 25% public function calling, 10% abstention/irrelevance, and 5–10% general replay. The deterministic mixer records actual counts and deviations. It must not duplicate weak rows or relax filters to hit a quota; a shortfall is `insufficient_data` and requires review, not silent contamination.

## What already exists

- Part 2's `CanonicalSample`, verdict/schema/policy checks, source-template labels, shaped blobs and reject ledger. Teacher candidates become `provenance="rejection_sampled"` only after the same checks pass.
- `src/plumbline/eval/runner.py`: slot-leased live brokers, state-oracle grading, durable records, bounded infrastructure retries and `replay_public_run`.
- `src/plumbline/conditions.py` and `paraphrases.py`: seeded local variation, literal/marker/constraint checks and invalid-paraphrase evidence. Whetstone does not feed held-out benchmark paraphrases back into training.
- `src/plumbline/suite.py`, `snapshots.py`, `oracles.py`: fresh train-only task environments and independent final-state verdicts.
- `src/plumbline/runtime.py` and `src/waypoint/eval/tuning.py`: all-purpose model-slot admission and bounded autotune/freeze for teacher throughput.
- `src/tidemark/embeddings.py`, `memory_service.py`: single shared CPU embedding worker, capped Torch/tokenizer/BLAS threads and batched vectors; `evaluation/locks/plumbline.json` pins `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and weight SHA-256 `53aa5117…d9db`.
- `src/tidemark/observations.py`, `blobs.py`: runtime-compatible shaped observations and read-only verification for accepted teacher traces.
- `src/toolsmith/evaluation/metrics.py`, `models.py`: deterministic subset and canonical hashes for stable assignments and shard identities.
- `src/waypoint/tasks.py`: secret-pattern screening, task fixtures, references and registry contracts used to validate generated variants.
- `evaluation/data/whetstone_holdout_v1.json`: the pre-registered semantic families and train/validation/test roles; no later data-driven split edit is allowed.
- `evaluation/locks/plumbline.json`: existing BFCL/tau2/MiniLM pins used both for decontamination and later public evaluation.

No training or public-data package is installed in the core environment. Dataset downloads are hash-checked into an isolated cache, never into `src/` or Git. MinHash and n-gram indexing use standard-library hashing, SQLite/local shards and the existing shared CPU pool; no C++/Rust indexer or new dependency is silently added.

## What this part adds

```text
src/whetstone/teacher.py                      # local-teacher configs, variants, candidates and acceptance
src/whetstone/public_data.py                  # inspected public adapters, licenses and schema normalization
src/whetstone/decontaminate.py                # exact/13-gram/MinHash/embedding screens and family holdout
src/whetstone/mix.py                          # deterministic no-upsampling source/data-size/abstention mixes
src/whetstone/packing.py                      # over-context ledger and boundary-safe/unpacked bins
src/whetstone/eval/data_gate.py               # public/teacher/decontamination/mix CPU gate
src/whetstone/eval/packing_gate.py            # position-ID/attention and token-loss CPU gate
evaluation/data/whetstone_teacher_v1.json     # frozen local-teacher declaration and N/seed policy
evaluation/data/whetstone_mix_v1.json         # pre-registered source/data-size/abstention arms
tests/fixtures/whetstone/public_data/         # tiny rows for every inspected adapter and license refusal
tests/fixtures/whetstone/teacher/             # scripted candidates, verdicts and recorded replies
tests/fixtures/whetstone/decontamination/     # planted exact/near/family collisions and clean controls
tests/fixtures/whetstone/packing/             # overlength and two-sample boundary fixtures
tests/test_whetstone_public_data.py
tests/test_whetstone_teacher.py
tests/test_whetstone_decontaminate.py
tests/test_whetstone_mix.py
tests/test_whetstone_packing.py
tests/test_notebook_08.py
notebooks/08_whetstone.ipynb
Whetstone/Handoff.md                          # pre-GPU operational state for this phase
README.md                                     # actual CPU scope only
```

## Inspected public data and exact adapter boundaries

The following dataset APIs and first-row schemas were inspected on 2026-12-12. Revisions and file SHA-256s belong in `evaluation/locks/whetstone.json`, together with every selected shard and license/provenance text. A file whose Hub metadata hides its LFS OID must be downloaded through the authorized live path and hashed before use; a placeholder or missing OID is not a valid hash.

| Dataset / role | Revision, file and license | Actual adapter and caveat |
|---|---|---|
| `Salesforce/xlam-function-calling-60k` | `26d14ebfe18b1f7b524bd39b404b50af5dc97866`; `xlam_function_calling_60k.json`, 96,116,570 bytes; CC-BY-4.0; auto-gated | Parse each row's query, tool list and verified answers after `HF_TOKEN` authorization. Hub masks the LFS OID in the unauthenticated API, so the live byte hash is a hard gate. Record APIGen hosted-generation provenance; do not claim fully self-generated public data |
| `MadeAgents/xlam-irrelevance-7.5k` | `34323bf09efc7e4a394998a0fa91ff997617c369`; `xlam-7.5k-irrelevancek.json`, 7,785,630 bytes, SHA-256 `2e6f3d0adbd40248a592ea001e3f3a4f1624a5d50f434fa1e7d019e93e922327`; CC-BY-4.0 | `query`, string-encoded `tools`, and `answers` (empty list for abstention). Normalize schema types and distinguish direct answer, request-for-info and cannot-answer only from reviewed labels |
| `Team-ACE/ToolACE` | `6bda777c88d21e5a204703c1ee45597a8fa4f734`; `data.json`, 37,154,735 bytes, SHA-256 `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e`; Apache-2.0 | `system` plus `conversations[{from,value}]`; function definitions are embedded in system text. Parse function-call and observation roles strictly; malformed rows are rejected, never repaired by an LLM |
| `NousResearch/hermes-function-calling-v1` | `dae3e1d28cfbcf4b915c04ea1e072030529b4bda`; single-turn `func-calling-singleturn.json` SHA-256 `fb2df9fe3f295dfd65b223c2dbf04d6b90006357d737f8f8927749f0bea09527`; multi-turn `func-calling.json` SHA-256 `769478035a886678d525d057ea66e3fd1e247f43e35c8d6d7cc866e080b6742b`; Apache-2.0 | `id`, `conversations`, string `tools`, category/subcategory/task. Use only declared function-calling configs, not JSON-mode data. Translate Hermes tool blocks to canonical native Qwen calls and preserve the original ID/provenance |
| `glaiveai/glaive-function-calling-v2` | `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`; `glaive-function-calling-v2.json`, 271,190,065 bytes, SHA-256 `e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad`; Apache-2.0 | `system` plus a role-delimited `chat` string. Only a small deterministic, fully validated slice is eligible; malformed/noisy or non-commercial-suspect rows are rejected with counts |
| `nvidia/When2Call` train | `0582f7749df63a96fdc3070932e83e72396ace53`; `train/when2call_train_sft.jsonl`, 23,867,125 bytes, SHA-256 `3eb20258557513579995ff55c09fcc33fabf2cd2004dea49dc3a0ba9880e631c`; CC-BY-4.0 | `tools` list and OpenAI-style `messages`. Preserve tool_call/request_for_info/cannot_answer/direct labels. Built from BFCL v2 Live and a hosted Mixtral generator: decontaminate `source_id`, query, schemas and arguments against BFCL and all eval rows; upstream hosted provenance is explicit |
| `HuggingFaceH4/ultrachat_200k` general replay | `8049631c405ae6576f93f445c6b8166f76f5505a`; MIT; train_sft shards SHA-256 `afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727`, `c8230190bc8b29084c974ff32f05589b458fad1908fc4b2fb2b9e1e9f7921f03`, `6fe7d2a5e95cf660f972ecaf304aa5632d7f53384e4b0e0d0f44d9c96733c03e` | Only declared general-replay rows. Use exact conversation structure, cap length through the same over-context rule and record upstream synthetic provenance. Test-gen/test-sft stay evaluation-only and enter the decontamination index |
| `Salesforce/APIGen-MT-5k` | `abc4a517d67c541f85f6470cbd8fd3186b36830e`; CC-BY-NC-4.0 | Excluded from the license-clean/customer corpus. A separate research-only DPO/multi-turn experiment is stretch work, never a hidden mixer source |
| `Nexusflow/NexusRaven_API_evaluation` | `85c7c326fcfb9c6587daabd9582e7cfaddcc65bd`; no license declared in the API | Eval-only optional generalization; never training data and not part of core acceptance |

Every adapter produces part 2 `CanonicalSample` or a categorized reject. Source schema types such as `dict`, `str`, `int`, `float` and `tuple` are normalized by a reviewed explicit mapping to JSON Schema. Unsupported/open schemas are `constraint_unsupported`; they are not weakened to make grammar coverage look complete. Policy remains `not_applicable` for public APIs unless a real policy is supplied.

## Self-hosted rejection sampling (M4)

`TeacherConfig` pins the part 1 Qwen3-8B profile and GGUF, a separate vLLM/llama.cpp capability record, training-only task/variant hashes, N (default 4; declared candidates 4–8), temperature 0.7, per-candidate seeds, maximum context/tokens, renderer/template, and candidate/record versions. Qwen3-30B-A3B is optional separate-profile work and is not required for core acceptance.

Generate only from reviewed training-only tasks and argument domains. Two variant kinds are allowed:

1. Deterministic argument substitutions that preserve the task oracle and constraints. Fresh initial state is created for each candidate and the reference control must still pass.
2. Local-model paraphrases of training-only instructions. Literal/marker/constraint checks and the independent oracle must prove that gold and required observations did not change. Invalid paraphrases are rejected, not “corrected” by the teacher.

For each candidate, record the request/response hash and occurrence, native turns, seed, model/slot identity, linked episode and final-state evidence. Run the real Steadyhand/Waypoint path under Bulkhead. Accept only `passed is True` trajectories that replay cleanly and pass part 2's schema/policy/no-repair checks. Invalid model output is an agent candidate rejection; backend failures are infrastructure and never become negative training examples. Unknown external effects stop automatic retry.

Teacher autotune is bounded and unscored. It selects N, episode workers, batching, slot and CPU/prefetch settings by verified accepted trajectories per minute and whole-candidate wall time, subject to a declared cap, then freezes them before the generation phase. It never selects by M8 accuracy and never changes resource settings within a paired teacher timing comparison. A second memory-reduced or shaped pipeline is separately labeled if full episodes cannot fit; no required trajectory is truncated to claim completion.

The “several thousand verified traces” goal is not guaranteed. The corpus report includes candidates, valid model outputs, oracle passes, replay-clean accepts, rejects by reason and pass rate per training-only family. These are data-yield statistics, not public benchmark results.

## Three-layer decontamination and schema holdout

`DecontaminationConfig` is hashed before any candidate is accepted and includes normalization version, all evaluation suite/data hashes, schema-family holdout hash, exact-key rule, 13-gram rule, MinHash permutation/band/threshold rules, optional embedding identity, review ledger version and source splits.

1. **Exact:** hash the canonical tool-schema set plus normalized user query, and separately hash normalized arguments/source IDs. Any match to an evaluation row or held-out family rejects the training candidate. Schema order, JSON whitespace and tool/parameter renames cannot bypass canonical identity.
2. **13-gram:** index token 13-grams from every evaluation user turn and tool/argument payload in bounded SQLite/local shards. Any exact 13-gram collision is a candidate hit; retain the evaluation/training IDs and matching hash, not private text. Shorter queries use exact matching only.
3. **Near duplicate:** compute deterministic 128-permutation MinHash signatures and band candidates for declared Jaccard screening. Re-score candidates with exact token-set Jaccard and argument equality; an optional single-instance CPU MiniLM cosine check is another screening layer, never the sole exoneration. Thresholds are pre-registered before M8. Embedding batches are bounded, CPU-resident, and thread-capped.

Run all layers before mixing and again after schema augmentation. Rename tools/parameters, shuffle tool order and add reviewed distractors only after proving the augmented row preserves the original gold mapping. Augmented forms of evaluation rows remain contamination. The final acceptance target is zero unreviewed exact and near-duplicate hits across Plumbline, Switchboard, BFCL, When2Call, tau2 and the forgetting/held-out-chat sets. Any hit removes or quarantines the training row, never the evaluation row. A report that says zero without counts, thresholds, candidate reviews and hash evidence is invalid.

Part 1's three-family schema holdout is enforced independently of text similarity. Public rows from validation/test portions of held-out families never enter training. Unknown semantic families are quarantined. A `ContaminationReport` contains per-layer candidates, rejected/quarantined/accepted counts, threshold and index hashes, every residual hit, and the final zero/nonzero verdict. CPU fixtures can prove detection logic; they cannot prove the real corpus clean before it is built.

## Deterministic mix and over-context behavior

`MixConfig` names source priorities, target proportions, per-source eligibility, selection seed, maximum rows, no-upsampling rule and source-mix ablation label. Deterministic largest-remainder allocation and stable source-ID ordering select rows without replacement. If a source lacks rows, the manifest records the actual mix and `insufficient_data` rather than silently replacing it with duplicates or evaluation data.

Declared training arms are `mix`, `own_only`, and `public_only`; declared data-size arms are 1k, 4k and 16k eligible samples; the main run targets approximately 15k eligible samples for two epochs. Abstention arms are 0% and 10%. These are planned targets, not existing corpus counts. A smaller reviewed run is a declared subset and cannot be compared with a full arm without naming the difference.

Exact tokenizer counts are computed after part 2 rendering. A complete sample above the 8,192-token training ceiling becomes `over_context` with its actual length and source ID. It is not passed to TRL, whose BFD strategy otherwise truncates overflow. Splitting is permitted only at declared whole-episode/session boundaries with complete assistant turn-end and no attention dependency across pieces; otherwise exclude it. Evaluation tasks are never dropped or shortened for this training rule.

## Boundary-safe packing

`PackingConfig` fixes sequence length 8,192, `packing_strategy="bfd"`, bin assignment seed, padding-free mode, attention implementation and position-ID/label version. BFD keeps whole samples but discards bins; first-fit/bin choice and padding waste are recorded. `bfd_split` and `wrapped` are forbidden for conversational SFT in this project.

TRL 1.19.0 `trl/data_utils.py` SHA-256 `24e80d9427de17026cc74e25a7b11612746d57d213317b82132ff1bc7ae9468b` implements `pack_dataset`; `_pack_bfd(..., on_seq_length_overflow="truncate")` slices overflow and emits `seq_lengths`. `trl/trainer/sft_trainer.py` uses those lengths to create per-sequence `position_ids`, `cu_seq_lens_q/k`, `max_length_q/k` and `seq_idx`, and warns that only its collator prevents cross-sample attention. `padding_free=True` requires FlashAttention 2 or 3. The plan therefore:

- Rejects every overlength sample before `pack_dataset` and tests that no `input_ids`/`labels` token is lost.
- Uses the exact TRL collator with position IDs restarting at each sample and sequence-boundary indices for every bin. No custom collator is allowed with BFD/padding-free.
- Requires a live attention-capability probe and a two-sample forward/backward test showing no cross-sample attention or label leakage. Missing/incompatible support is `unsafe_packing`; the fallback is explicitly unpacked `packing=False`, never an unsafe packed run.
- Freezes bin hashes, packed/unpacked status, attention backend, micro-batch and gradient accumulation before scored training. A change opens a new training identity and cannot share a timing pair.

## Runtime, manifests, replay, and failure evidence

All teacher, paraphraser and any local-judge calls hold part 1's shared model-slot lease. Candidate tools execute outside the lease on bounded episode workers. One shared CPU pool handles rendering, n-grams, MinHash, packing and reports; no pool is created per shard/episode or nested. Bounded I/O threads write local shards and object-first/manifest-last Drive copies. Prefetch has byte ceilings, required work precedes it, and arrival aging prevents starvation. CPU embeddings remain single-instance/batched/thread-capped. Active state is local SSD; Drive never blocks a model-ready worker.

Teacher and data phases use separate unscored autotune/frozen records. Capacity uses detected VRAM/vCPU/RAM/disk/compute capability and actual model/KV needs. T4 2×16K and L4 4×16K are only serving candidates; tall 32K tries fewer slots; `total_context = per_slot_context * total_slots`; slots shrink before context and impossible shapes are `did_not_fit`. Record CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag, model-ready and CPU-ready utilization, ready-but-idle, accepted correct tasks/minute and whole-phase wall time. The 95%/85% figures are targets only; no artificial data-generation work is used to meet them. `pinned` and `work_conserving` remain separate.

`WHETSTONE_DATA_VERSION = 1` pins every source/license/split/hash, teacher config and candidate hashes, canonical/training templates, holdout/decontamination/mix/packing configs, actual source proportions, over-context/reject ledgers, raw and packed shard hashes, and evidence class. Safe-point dataset checkpoints record source and shard prefix hashes at accepted-unit and completed-shard boundaries. Local fsync precedes Drive copies; durability requires every size/SHA check. Resume reuses only complete verified shards and recorded teacher replies. Ordinary replay serves those replies and re-derives candidates, oracles, rejects, indices, mixes and bins with no model, network, tool, process, persistent-memory, training or Drive effect. With Whetstone disabled, no teacher/data pipeline runs and every existing model profile, episode/unit ID, manifest, golden journal, public benchmark and replay remains unchanged. Raw private prompts/candidates and databases are excluded from Git.

## Notebook cells owned by this part

1. Add `whetstone-data-gate` after `whetstone-mask-visualizer`: public stand-in adapters, teacher candidate acceptance/rejection, planted contamination, actual over-context and packed-boundary checks.
2. Add `whetstone-public-data`: hash-checked authorized downloads, license/provenance manifests and schema validation. Missing xLAM authorization/hash is explicit and does not block other licensed sources.
3. Add `whetstone-teacher-autotune` and `whetstone-rejection-sample` after M0 and template parity: bounded unscored tuning, then frozen local-teacher generation with complete records and replay.
4. Add `whetstone-decontaminate`, `whetstone-corpus-report`, and `whetstone-packing-gate`: all layers and schema holdout, actual mix/length/over-context counts, boundary-safe or unpacked shards, and record-derived manifests.
5. No M8 result cell appears here. Extend `tests/test_notebook_08.py` with fake teacher/server, gated-data failures, contamination fixtures, Drive resume and no-effect replay.

## Ordered implementation tasks

1. Implement strict public adapters and license/provenance/file-hash manifests with the inspected schemas and refusals.
2. Implement training-only variant generation, recorded local-teacher sampling, independent oracle/policy verification and teacher autotune/freeze.
3. Implement exact/13-gram/MinHash decontamination, optional bounded embedding screening and schema-family holdout enforcement.
4. Implement deterministic source mix, over-context rejection, boundary-safe/unpacked packing and complete shard manifests/replay.
5. Add the CPU data/packing gates and live public/teacher/decontamination cells with real/fake-backed tests.
6. Run final-tree checks and publish only through the implementation-phase procedure.

## Tests

- **Public adapters:** every inspected row shape/type mapping, malformed rows, unsupported schemas, gated/mismatched hashes, license exclusions and provenance. No network in unit tests.
- **Teacher integration:** deterministic variants preserve gold, invalid paraphrases fail, all calls lease slots, oracle-pass/replay-clean acceptance, repaired/invalid/infrastructure/unknown-effect outcomes stay distinct, and recorded replies resume exactly.
- **Decontamination:** exact canonical matches, renamed/reordered schemas, identical arguments under paraphrase, 13-gram boundaries, MinHash/Jaccard thresholds, held-out families, unknown-family quarantine and post-augmentation recurrence.
- **Mix/packing:** deterministic no-upsampling counts, insufficient data, 0%/10% abstention and data-size/source arms, over-context before TRL, no token loss, position-ID reset/sequence indices, no cross-sample attention and unpacked fallback.
- **Replay/security/evaluation:** tampered candidates/indexes/shards at exact fields, no model/tool/process/network/memory/Drive effect, secret/private text absent, no teacher yield called model accuracy, and fake T4/L4/tall/did-not-fit shapes.
- **Notebook:** real data gate, fake public/teacher paths, AST/no outputs/shared-cell equality/secrets, and no M8/live report from CPU records.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_whetstone_public_data.py tests/test_whetstone_teacher.py \
  tests/test_whetstone_decontaminate.py tests/test_whetstone_mix.py tests/test_whetstone_packing.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After part 3's remote-verified pre-GPU Handoff, on separate fresh T4 and L4 sessions:

1. Review source licenses, gating and file hashes in `whetstone-public-data`. Authorize xLAM through `HF_TOKEN` only; verify its actual downloaded SHA-256 before use. APIGen-MT and unlicensed NexusRaven never enter training.
2. Confirm the local teacher's model/template/quantization and no hosted endpoint in configs, logs, drivers or environment. Review every teacher autotune candidate and the frozen generation shape before `whetstone-rejection-sample`.
3. Inspect teacher candidate raw native turns, seeds/slot IDs, final-state/oracle evidence, per-training-family yields and every infrastructure/unknown-effect/repair rejection. Do not interpret data yield as model accuracy or fill a target with weak rows.
4. Review exact/13-gram/MinHash thresholds, every candidate collision and schema-family assignment. The final report must show zero residual exact/near-dup hits with evidence; otherwise stop before training.
5. Inspect actual source proportions, data-size and abstention arms, over-context IDs, token-loss check, position-ID resets and the live two-sample attention probe. If it is unsupported, use the explicitly unpacked path and record why.
6. Check model-ready/CPU-ready utilization, ready-but-idle, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive lag and single-instance CPU embeddings. Do not manufacture work for 95%/85%.
7. Restore on a fresh kernel and replay with zero new teacher calls or tool effects. Drain/hash-check mirrors and retain `ws3-teacher-<gpu>-<shape>[-wc]`, `ws3-corpus-<mix>-<size>-a<abstention>` and `ws3-packing-<gpu>` with all manifests, candidate/response records, reject/collision/over-context ledgers, raw/packed shard hashes and resource samples.

## Acceptance criteria

- Public and teacher rows are license/pinned/verified, evaluation tasks and held-out families are absent, and the final contamination report demonstrates zero residual hits or blocks training.
- The actual mix and every shortfall are explicit; overlength rows are not truncated; packed bins cannot leak attention or labels across samples and have a safe unpacked fallback.
- Teacher autotune and data processing use bounded shared resources and freeze before the main generation/shard phase; replay repeats no external effect.
- CPU-tested implementation and the pre-GPU Handoff are pushed and remote-verified. Part 4 may start without waiting for the user's independent review.

## Pitfalls and explicit non-goals

- Do not treat a public dataset's license as proof of clean provenance, ignore its hosted synthesis history, silently use non-commercial data, or invent Bulkhead ALLOW decisions for public tools.
- Do not paraphrase an evaluation task for training, rely only on exact hashes, let renamed schemas bypass holdouts, or delete evaluation data to obtain a clean report.
- Do not use TRL's overflow truncation, `bfd_split`, `wrapped`, a custom collator or unproven attention packing. Do not duplicate data to meet 1k/4k/16k or mix targets.
- No training, export, public benchmark score, GRPO, DPO, multi-LoRA, speculative decoding, C++/Rust indexer, 30B teacher, A100 or RunPod run is part of this phase.

## Phase delivery and pre-GPU Handoff

This procedure runs only after implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes on `main`, pulling only clean with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials. Never use broad add, destructive reset/clean, force push, automatic history resolution, retry loops or embedded tokens.
4. Review the staged diff and `git diff --cached --check`; commit `Whetstone: implement part 3 decontaminated training corpus` and record its SHA.
5. Update `Whetstone/Handoff.md` before GPU review with `pushed_acceptance_pending`, base/implementation/previous-Handoff SHAs, branch/remote/UTC, delivered paths/interfaces/invariants/schema versions, exact CPU commands/counts/skips/compile/diff results and pending T4/L4 evidence.
6. Include ordered cells, model/template/teacher/data/package/capacity/scheduler settings, secret-name-only setup/resume/Drive/cleanup, user checklist, run IDs/manifests/candidate journals/data ledgers/metrics/resource samples/reports, durable paths and restore commands, limitations/skips/dirty paths/exclusions, and part 4's exact first test/cell and acceptance gate.
7. Commit only the Handoff as `Whetstone: hand off part 3 for GPU acceptance`; push both with `git push origin main`; require `git ls-remote origin refs/heads/main` to equal the local Handoff SHA. Stop on failure without force, automatic rebase/merge or retries.
8. Part 4 may begin immediately after remote verification. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, evidence-verification workflow, agent-owned GPU fix cycle or separate post-GPU status.
