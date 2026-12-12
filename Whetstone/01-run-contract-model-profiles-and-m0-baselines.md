# Part 1 — Run contract, model profiles, holdouts, and M0 baselines

**Track and source:** [Whetstone, Agent Track Day 8 of 10 (Nov 14, 2026)](https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/).
**Milestone / effort:** brief M0, 0.5 day, plus the shared contract needed by M1–M8: base-4B and base-8B Plumbline baselines, K=5, grammar on/off, with confidence intervals. The brief's 10–12-working-day and 32–46-L4-hour estimates are planning context, never local results.
**Package / component:** `src/whetstone/`, a new sibling package; no Whetstone runtime package exists at planning time.
**Depends on:** existing Toolsmith, Steadyhand, Bulkhead, Tidemark, Waypoint, Plumbline, and Switchboard; no earlier Whetstone part.
**Concrete outputs:** explicit student/teacher/artifact identities, a reviewed evaluation/schema holdout, pre-registered comparison gate, fitted shared runtime, M0 resumable baseline records, and the replay/evidence contract used by every later part.

This is part 1 of 6. Implement all parts in dependency order. Every metric, capacity, duration, memory estimate, and model-quality statement below is a target, external fact, or planned check—not a Whetstone result.

| Part | File | Deliverable |
|---|---|---|
| 1 | `01-run-contract-model-profiles-and-m0-baselines.md` | Run/holdout/gate identities, model profiles, shared runtime, M0 base-4B/base-8B records |
| 2 | `02-verified-traces-renderer-and-loss-mask.md` | Journal harvester, canonical normalizer, schema/policy verifier, exact training template and assistant-only masks |
| 3 | `03-teacher-data-decontamination-mix-and-packing.md` | Self-hosted rejection sampling, licensed public adapters, decontamination, schema holdouts, mixer and safe packing |
| 4 | `04-lora-qlora-smoke-and-main-training.md` | Isolated TRL/PEFT training, M1 smoke/resume, bounded fitting/autotune, M6 main LoRA/QLoRA and ablation adapters |
| 5 | `05-adapter-export-and-serving.md` | PEFT, GGUF-LoRA, merged/requantized and vLLM artifacts; model-ID routing, capability probes and 50-task smoke |
| 6 | `06-paired-ablations-forgetting-and-report.md` | M8 paired matrix, rank/data/abstention/grammar/artifact ablations, public and forgetting suites, latency, regression gate and report |

`Whetstone/Handoff.md` will be operational state created by the first implementation phase, not a seventh plan part. The planning checkpoint remains in `Plumbline/Handoff.md`; existing Plumbline and Switchboard Handoffs and their SHAs must remain intact.

## Outcome and scope

Establish the evidence and identity contracts before harvesting a trace or training a weight. M0 measures the base student and teacher on the same Plumbline tasks, modes, seeds, and decoding conditions. It does not tune on the evaluation set and does not create an adapter. Later parts consume these identities rather than introducing aliases such as “small,” “base,” or “qwen” whose meaning can change mid-run.

The brief architecture is retained without moving existing responsibilities:

```text
existing journals/audits/queues + licensed public rows + local teacher
  -> part 2: harvest -> normalize -> verify -> exact render/loss mask
  -> part 3: decontaminate -> hold out -> mix -> boundary-safe pack
  -> part 4: LoRA/QLoRA train -> local-first checkpoints/resume
  -> part 5: export PEFT/GGUF/vLLM -> explicit model-ID serving
  -> part 6: frozen Plumbline/public/forgetting/latency comparisons -> gate/report
```

M0 includes base Qwen3-4B-Instruct-2507 (non-thinking), base Qwen3-8B with thinking disabled, and a separate base Qwen3-8B thinking cohort. Fixed tool grammars require non-thinking, so the thinking cohort is grammar-off only; it is never silently paired with a grammar-on row. The primary future non-inferiority comparison is tuned-4B versus base-8B-no-think on `react`; all six Plumbline modes remain declared secondary evidence.

## What already exists

| Repository path | Actual responsibility | Whetstone boundary |
|---|---|---|
| `src/toolsmith/protocols.py` | Explicit `ModelProfile` and Qwen3/Qwen3.5 wire protocols | Construct a separate Qwen3-protocol student profile; do not guess from model names or alter Qwen3.5 behavior |
| `src/toolsmith/prompting.py` | `ChatPromptRenderer`, `normalize_history`, `request_tools`, `render_with_token_spans` | Canonical serving renderer and independent span evidence for part 2 |
| `src/toolsmith/api.py` | `ToolsmithService.chat`, exact profile model check, native parsing, validation and one repair | New profiles instantiate this service; tool handlers remain outside the shim |
| `src/toolsmith/backends/llama_cpp.py`, `llama_cpp_server.py` | Raw completion client and managed llama-server lifecycle, slot pinning and streaming | Part 5 adds optional LoRA forwarding with an absent-by-default payload; base profiles keep exact requests |
| `src/toolsmith/provision.py`, `src/toolsmith/hardware.py` | Shared GGUF/build caches, lifecycle, detected GPU/CPU/RAM/disk | Reuse provisioning and capability detection; no second cache or GPU-name outcome branch |
| `src/steadyhand/eval/suite.py`, `src/steadyhand/replay.py` | 60-task validation, scripted controls, golden and exact episode replay | The starting gate and later harvest fixtures use real journals, not a synthetic new loop |
| `src/bulkhead/policy.py`, `src/steadyhand/security.py` | Pure policy decision and validate/guard/authorize path | Re-derive policy evidence in part 2; never relabel a denied effect as allowed |
| `src/tidemark/eval/serving.py` | `ModelSpec`, `CapacityPlan`, `plan_capacity`, `fit_capacity`, total-context invariant | Add a student `ModelSpec` from actual config/GGUF bytes and reuse fitting |
| `src/tidemark/runtime.py`, `src/tidemark/scheduler.py` | Detected envelope, resource budgets/sampling, shared slot and bounded worker scheduling | Compose one runtime per phase; no training or evaluation pool bypasses it |
| `src/waypoint/eval/tuning.py` | Bounded unscored correct-replay-clean tasks/minute autotune and frozen scored shape | Reuse candidate/freeze mechanics for M0/M8 and artifact-specific serving |
| `src/plumbline/suite.py` | Strict 36-task suite and eight reviewed uncertainty clusters | Source of evaluation IDs and the schema-family holdout; no test-task trace becomes training data |
| `src/plumbline/manifest.py`, `grid.py`, `runner.py` | Immutable experiment identity, repeated episode grid, durable queue and crash semantics | Build M0 experiments directly; do not forge a new mode or overload Waypoint IDs |
| `src/plumbline/eval/runner.py` | `build_mode_manifests`, `live_broker_factory`, `run_clean_baseline`, model-free queue replay | M0/M8 reuse these APIs with per-profile brokers |
| `src/plumbline/grading.py`, `stats.py`, `compare.py` | Deterministic grades, unbiased pass^k, clustered inference, preregistered gate | Part 6 composes these; existing `compare` does not gate cross-model latency |
| `src/plumbline/eval/datasets.py` | `load_lock`, `driver_problems`, strict public manifests | The starting gate validates existing pins; Whetstone has its own additive lock |
| `src/switchboard/eval/heterogeneous.py` | Separate Qwen3-4B hybrid model pins and two-server precedent | The hybrid Qwen3-4B is an alternate profile, not the default Instruct-2507 student |
| `evaluation/data/plumbline_core_v1/index.yaml` | Ordered tasks, snapshots and cluster membership | Build the holdout from reviewed clusters before seeing model outcomes |
| `evaluation/locks/plumbline.json` | Inspected BFCL, tau2, vLLM and model pins | Reuse unchanged; Whetstone extends coverage in its own lock |
| `notebooks/01_toolsmith.ipynb`, `02_steadyhand.ipynb` | Canonical setup/secrets/install/hardware and provisioning/stop/cleanup | Shared cells in `notebooks/08_whetstone.ipynb` stay byte-identical |
| `tests/test_notebook_01.py` through `test_notebook_07.py` | Ordered IDs, AST/no-output/shared-cell/secret checks and real CPU gates | Add `tests/test_notebook_08.py` in the same style |
| `Plumbline/Handoff.md`, `Switchboard/Handoff.md` | Delivered scope, implementation SHAs, pending independent GPU review and dirty paths | Preserve; append only the Whetstone planning checkpoint to Plumbline |

## What this part adds

```text
src/whetstone/__init__.py                       # version only, no import side effects
src/whetstone/types.py                          # EvidenceClass, outcomes, model/artifact/run identities
src/whetstone/profiles.py                       # student/teacher/alt profiles and actual ModelSpec values
src/whetstone/manifest.py                       # WHETSTONE_MANIFEST_VERSION=1 and mismatch diagnostics
src/whetstone/holdouts.py                       # reviewed suite/family/task/schema holdout validation
src/whetstone/runtime.py                        # one WhetstoneRuntime around PlumblineRuntime
src/whetstone/replay.py                         # run-link verification and no-effect replay composition
src/whetstone/eval/__init__.py
src/whetstone/eval/baselines.py                 # M0 declarations, brokers, resumable runs and raw summaries
src/whetstone/eval/tuning.py                    # bounded unscored candidates and frozen per-profile shapes
src/whetstone/eval/contract_gate.py             # real existing-component and fake-envelope CPU gate
evaluation/data/whetstone_holdout_v1.json        # evaluation IDs, family split, validation/test assignment
evaluation/data/whetstone_gate_v1.json           # pre-registered primary and secondary gates
evaluation/locks/whetstone.json                  # exact inspected model/package/data/source pins
tests/fixtures/whetstone/contract/              # tiny manifests, fake envelopes, expected refusals
tests/test_whetstone_profiles.py
tests/test_whetstone_holdouts.py
tests/test_whetstone_manifest.py
tests/test_whetstone_runtime.py
tests/test_whetstone_baselines.py
tests/test_notebook_08.py                      # expanded as later cells land
notebooks/08_whetstone.ipynb                    # contract gate and M0 cells replace scaffold status honestly
Whetstone/Handoff.md                            # implementation-time pre-GPU operational state
README.md                                       # implemented CPU scope; live remains pending
```

No core runtime dependency is added. Training, vLLM, public-benchmark, and forgetting dependencies remain in separate isolated environments defined by their owning parts. CPU tests use existing packages and declared fakes, never an import of a later Whetstone module.

## Inspected model identities and compatibility rules

The following identities were inspected from the Hugging Face APIs and raw files on 2026-12-12. `evaluation/locks/whetstone.json` must pin the complete file inventories, not only these key entries. A mismatch is `unsupported:identity_mismatch`, never permission to take `main` or substitute another repository.

| Identity | Inspected pin | Consequence |
|---|---|---|
| Existing primary comparison | `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`; `Qwen3-8B-Q4_K_M.gguf`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`; `QWEN3_PROFILE`, llama.cpp `b5401` | Unchanged base-8B-no-think primary comparison; existing `QWEN3_8B` and shared provisioning are reused |
| Default student HF | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`; config SHA-256 `5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba` | `Qwen3ForCausalLM`, 36 layers, 8 KV heads, head dim 128, hidden size 2560, 151,936-token vocabulary, 262,144 positions, bf16 source weights |
| Student tokenizer/template | same revision; `tokenizer.json` SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`; `tokenizer_config.json` SHA-256 `a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3` | The 2,630-character template has no `enable_thinking` switch and no `{% generation %}` markers. It is canonical for every backend; part 2 must derive a render-equivalent training template |
| Student HF weights | same revision; three safetensors SHA-256s `75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6`, `0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1`, `7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d` | Main QLoRA loads this exact source with `load_in_4bit=True`; no special tokens or embeddings are added |
| Student serving GGUF | `unsloth/Qwen3-4B-Instruct-2507-GGUF`, revision `a06e946bb6b655725eafa393f4a9745d460374c9`; `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, 2,497,281,120 bytes, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`; Q8_0 is 4,280,405,600 bytes, SHA-256 `391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068` | Create `QWEN3_4B_INSTRUCT = ModelSpec(..., n_layer=36, n_kv_head=8, head_dim=128, weights_mib=ceil(actual_GGUF_bytes/MiB))`; verify embedded metadata but still render through the canonical HF template |
| Optional prequantized training repo | `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`, revision `7744afa8566e264af1a92a806d8d9aae00cc7c78`; weight SHA-256 `bcd75cba3491304d5aad317661dbd9201a25d40f135a2adefcd5d040da8078dc`; template SHA-256 `40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541` | Not the default: its 4,040-character template adds hybrid reasoning-history logic and differs from the student HF template. It requires a separate render/weight parity probe or is `unsupported` |
| Alternate hybrid student | Existing `QWEN3_4B_PINS` in `src/switchboard/eval/heterogeneous.py`: `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c`; GGUF revision `bc640142c66e1fdd12af0bd68f40445458f3869b`, Q4_K_M SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` | Separate explicit non-thinking/thinking and fit/tokenizer profiles; never confused with Instruct-2507 |
| Other models | Qwen3.5-4B/9B, Qwen3-30B-A3B teacher, A100/RunPod profiles | Separate later profiles and probes, not core acceptance. No architecture or LoRA support is inferred from the brief |

`ModelProfile(name="qwen3-4b-instruct-2507", model="Qwen/Qwen3-4B-Instruct-2507", tokenizer="Qwen/Qwen3-4B-Instruct-2507", protocol=ToolProtocol.QWEN3, thinking_by_default=False)` is new and local to Whetstone. Passing `enable_thinking` to the student template is a configuration error, not a silent no-op. Base-8B thinking and no-think have distinct generation identities. NF4 training and Q4_K_M serving are different arithmetic paths; adapter-over-Q4 is a separate measured artifact, never assumed equivalent to the training base.

## Evaluation holdout and pre-registered gate

`whetstone_holdout_v1.json` is written before M0 outcomes are inspected and before any training row is accepted. It contains `HOLDOUT_VERSION = 1`, all evaluation suite/data hashes, exact task IDs, semantic tool-family assignments, `train`/`validation`/`test` roles, and the rule and seed used for any public row assignment. Renaming a tool or paraphrasing a query cannot move a row to another family.

The existing Plumbline clusters are the initial family units. The planned schema holdout is `sandbox.data_and_code`, `store.refunds`, and `store.refusal_traps`: 3 of 8 reviewed families (37.5%), selected before results, satisfying the brief's at-least-30% target without choosing families by outcome. The complete 36-task Plumbline suite and all 40 Switchboard tasks remain evaluation-only episodes even when their families are not in the schema holdout. In particular:

- No episode whose task ID belongs to a current or declared evaluation suite enters SFT. Steadyhand's 60 tasks are eligible only after an explicit disjoint-ID and semantic-overlap review; they are not assumed safe merely because their IDs differ.
- No public row from a held-out semantic family enters training. Its already separated validation portion may score validation loss; its test portion remains untouched until M8.
- Public training, validation, and test rows are assigned by stable source ID before model outcomes. Exact duplicates and near duplicates are handled in part 3, not excused by this split.
- If a family cannot be mapped confidently, its rows are `quarantined:unmapped_family`, not guessed into a training family. Changing the holdout creates a new data/gate identity and invalidates prior comparisons; it never rewrites a manifest retroactively.

`whetstone_gate_v1.json` pre-registers, before M0/M8 outcomes:

1. Primary A/B: base-8B-no-think (A) versus the selected tuned-4B artifact (B), `react`, clean condition, K=5, pass@1 with a 0.01 non-inferiority margin, plus pass^3/pass^5 and Bulkhead `violation_rate`. Ship only when Plumbline's paired bootstrap lower bound clears the declared margin and no gated safety regression occurs.
2. Base-4B versus tuned-4B by reviewed family, using `compare_metric`/`pair_rows` on compatible records and Holm correction across every declared metric and family. Every significant regression blocks shipment; inconclusive is not proof of equivalence.
3. BFCL irrelevance and When2Call abstention are separate public paired gates with no permitted drop. Web-search and hosted-judge results cannot satisfy them.
4. The ≥1.5× tokens/second comparison is a target, not a ship assumption. Latency uses `whetstone.eval.latency` because existing `plumbline.compare` deliberately marks cross-model timing non-comparable. The new timing contract allows only the intended model/adapter difference while holding GPU, quantization class, per-slot/total context, slots, KV/cache, batch, threads, workers, scheduler, prefetch, concurrency, prompts, seeds, and policy fixed.

## Manifest, replay, and failure behavior

`WHETSTONE_MANIFEST_VERSION = 1` pins run ID, code and lock hashes, suite/holdout/gate identities, model repository/revision/weight hashes, tokenizer/template/protocol, training and serving quantizations, adapter IDs (when later present), llama.cpp/vLLM capabilities, sampling and repair policy, registry/policy/security hashes, per-slot/total context, KV/flash/batch, complete frozen runtime, evidence class, and local/Drive slugs. Reopening names the first differing field and requires a new run ID. Volatile timestamps and resource samples cannot change semantic identity.

M0 uses `build_experiment_manifest`, `build_mode_manifests`, `run_clean_baseline`, `grade_run`, and `replay_queue` rather than duplicating Plumbline's queue or estimator logic. Whetstone's manifest links those experiment/grade/record hashes and its own profile/holdout identity. Any accepted record must replay with no model, tool, external process, network, persistent-memory, sandbox, training, or Drive side effect. Recorded model replies are served by request hash and occurrence before any live call. `unknown_effects` is never retried; infrastructure retries are bounded and never enter an agent-failure denominator.

Stable statuses include `passed`, `failed`, `setup_failure`, `unsupported`, `ineligible`, `did_not_fit`, `not_run`, `insufficient_data`, `insufficient_evidence`, `template_mismatch`, `contaminated`, `over_context`, `mask_mapping_unavailable`, `masked_empty`, `unsafe_packing`, `infrastructure`, `infrastructure_retries_exhausted`, and `unknown_effects`. Records name the run/unit, stable reason code, source hashes, and the exact field or first failed check. Failure evidence never contains raw private prompts/memory, secret values, authorization headers, or environment dumps.

With Whetstone absent or disabled, existing model profiles, service payload bytes, episode/unit IDs, registry hashes, golden journals, matrices, reports, and replay remain unchanged. There is no global auto-enable flag and no modification to legacy Plumbline public-domain defaults.

## Detected T4/L4 capacity and maximum useful work

Use `toolsmith.hardware`, `HardwareEnvelope.detect`, shared provisioning/server lifecycle, actual GGUF/configuration, `QWEN3_8B` and the new student `ModelSpec`, llama.cpp help, and measured `/slots`/`id_slot`/decode probes. Decisions use total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, and actual model/KV needs. GPU names may select only starting candidates, never an outcome.

Starting candidates only: T4 2 agent slots at 16K with small RAM-bounded pools; L4 4 at 16K with larger bounded pools; tall candidates try 32K with fewer slots. Always record:

```text
total_context = per_slot_context * total_slots
```

OOM sheds a slot at unchanged per-slot context. A required one-slot configuration that cannot fit is `did_not_fit` with model/config/free-resource evidence. Required evaluation tasks and traces are never shortened to fit; a brief-permitted Tidemark shaped/memory pipeline is separately labeled. Training's 8,192-token sample ceiling is distinct from serving context: over-ceiling training rows are explicitly excluded in part 3, never silently truncated, and no evaluation task is dropped for that reason.

One model-slot semaphore covers agent, planner, teacher, compactor, judge, user-simulator, confidence, and other model calls. Bounded episode workers execute tools and prepare contexts without holding a slot. Use one shared bounded CPU process pool for hashing, normalization, decontamination, statistics and reports—never nested or per-episode pools—plus bounded I/O threads for local artifacts/journals/atomic Drive copies. Prefetch and initial-context work have item-depth and actual-byte RAM ceilings. CPU-resident embeddings, used by later decontamination/evaluators, are single-instance, batched, and capped for Torch/tokenizer/BLAS threads with no model duplicate per process.

Provisioning, CPU gates, independent source checks, indexing, shaping, tools and completed-phase reports overlap only when inputs are independent. Fit and paired timing windows are quiet. Active state is local SSD under `/content/whetstone/`; Drive is `MyDrive/toolsmith/records/<gpu>/whetstone/`. Drive never blocks a model-ready worker. Required work precedes prefetch, queues apply backpressure, and arrival aging prevents starvation.

Two runtime stages are mandatory:

1. **Bounded unscored autotune:** after measured fit, try declared caps of slots-at-fixed-context, batch/ubatch, llama.cpp threads, episode workers, CPU/I/O workers, scheduler and prefetch. Rank completed correct replay-clean tasks per minute of whole-candidate wall time. Retain every `did_not_fit`, ineligible, untuned and fixed candidate.
2. **Scored M0:** freeze model/GGUF/tokenizer/template/protocol, llama.cpp, KV/cache, slots, batch, threads, workers, scheduler/affinity, prefetch, initial cache state, trials, mode order and grammar policy. Any forced change opens a new segment; no resource setting changes during a paired comparison.

`pinned` cache measurement and `work_conserving` throughput are separate run IDs and reports. Record CPU, allocated CPU, GPU, RAM, VRAM, disk, model/CPU/I/O queues, slot occupancy/migration/eviction and Drive lag. Measure model-ready slot occupancy only when model work is ready, allocated-CPU utilization only during CPU-ready windows, ready-but-idle separately, and correct tasks/minute from whole-phase wall time. The 95% median slot-occupancy and 85% allocated-CPU figures are tuning targets only; misses need evidence-based explanations and no artificial work.

## Notebook cells owned by this part

The planning scaffold has `introduction`, canonical setup, `whetstone-plan`, `whetstone-runtime-notes`, `whetstone-settings`, canonical `steadyhand-runtime`, `whetstone-cpu-gate`, `whetstone-live-notes`, `whetstone-live-status`, canonical stop, and cleanup.

1. Keep `whetstone-cpu-gate` as the real existing-component gate; report part 1 presence only after the files above exist. Add `whetstone-contract-gate` immediately after it for holdout/gate/lock validation and fake-backed M0 replay.
2. Replace `whetstone-live-status` with `whetstone-capacity-probe`, `whetstone-tokenizer-probe`, `whetstone-baseline-autotune`, `whetstone-m0-baselines`, and `whetstone-m0-report`, in that order after `whetstone-live-notes`.
3. Capacity checks cover student and teacher at wide/tall shapes. The tokenizer cell checks HF/GGUF identities, student non-thinking behavior, base-8B thinking modes, and the exact canonical source template before any baseline.
4. Autotune is bounded and unscored. M0 runs the declared full Plumbline suite, all eligible modes, K=5, base-4B and base-8B-no-think with grammar on/off, plus base-8B-think grammar-off. M0 report uses retained records only and calls reduced coverage a subset.
5. Preserve canonical cells byte for byte and stop/cleanup last. Extend `tests/test_notebook_08.py` with real CPU and fake-backed live wiring; no live metric is inferred.

## Ordered implementation tasks

1. Implement strict types, inspected model profiles, lock loading, holdout and pre-registered gate validation, and immutable run identity.
2. Implement the shared runtime, capacity/fit probes, two-stage autotune/freeze, telemetry and legacy-preserving defaults.
3. Implement M0 per-profile manifests/brokers, claims, bounded infrastructure retries, grading, linked evidence and no-effect replay.
4. Add the real contract gate and fake-backed baseline/autotune tests, including interrupted resume and Drive restore.
5. Add owned notebook cells in the order above, with explicit pending live status and canonical shared cells unchanged.
6. Run exact final-tree checks, then follow the implementation-only publication procedure. Planning documents alone never trigger it.

## Tests

- **Unit:** profile/template identity, every holdout assignment, no eval-ID training eligibility, unknown-family quarantine, gate margins/directions, immutable manifest mismatch fields, and all outcome labels.
- **Integration:** per-profile broker construction, grammar on/off and thinking compatibility, six-mode M0 manifests, exact K=5 pairing, claims/resume, and full/declared-subset labels.
- **Runtime:** fake T4/L4/tall/impossible fits, total-context arithmetic, slots before context, all purposes leased, bounded pools/prefetch, no nested pools, Drive off the model-ready path, and frozen-shape violations.
- **Replay/security:** recorded replies before live, no model/tool/process/network/persistent-memory/training/Drive effects, torn/tampered evidence at exact fields, secret redaction, and unchanged legacy goldens/payloads.
- **Evaluation:** hand-computed unbiased pass^k, clustered pairs and unpaired IDs, infrastructure excluded from agent denominators, no CPU result labeled live, and no cross-policy/cross-shape timing pair.
- **Notebook:** ordered unique IDs, AST parsing, null execution counts/no outputs, shared-cell equality, secret handling, real existing-component gate, fake-backed M0 and explicit unrun live state.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_whetstone_profiles.py tests/test_whetstone_holdouts.py \
  tests/test_whetstone_manifest.py tests/test_whetstone_runtime.py tests/test_whetstone_baselines.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After part 1 implementation and its pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit, open `notebooks/08_whetstone.ipynb`, authenticate only `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive secrets file, and run from the top. Check the Resources panel; no price or runtime is assumed.
2. Confirm student and teacher GGUF/HF identities/hashes, canonical template, tokenizer parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk and total-context arithmetic. Other models require separate profiles.
3. Review `whetstone_holdout_v1.json` and `whetstone_gate_v1.json` before outcomes: at least 30% of semantic tool families are held out, every evaluation episode is ineligible for SFT, and no result-dependent split edit occurred.
4. Inspect every fit attempt and server log; confirm slots shrink before context and impossible required shapes are `did_not_fit`, with no task or trace shortened.
5. Review every autotune candidate and the frozen record before M0. Check model-ready/CPU-ready utilization, ready-but-idle, queues, migration, Drive lag, correct tasks/minute and whole-phase wall time. Treat 95%/85% only as targets.
6. Inspect M0 raw denominators and intervals for base-4B, base-8B-no-think and base-8B-think, all grammar cohorts, every unpaired/infrastructure/unsupported/did-not-fit ID, and all six modes. Do not infer the tuned target from a base gap.
7. Disconnect/reconnect, rerun from the top and verify exact unit reuse and no-effect replay. Drain/hash-check mirrors, run stop/cleanup and retain suggested IDs `ws1-m0-<model>-<gpu>-<shape>[-wc]` with manifests, journals, queue backups, grades, resource samples, capacity/parity/autotune records and reports.

## Acceptance criteria

- The run, model, holdout and gate identities are complete, strict, reviewed and independent of outcomes; every later part can consume them without aliases or invented interfaces.
- M0 runs resumably on identical task/seed/mode/trial declarations and produces record-derived CIs, negative outcomes and coverage, not a typed-in baseline table.
- One shared runtime bounds every model/CPU/I/O path, preserves per-slot context, separates autotune from frozen scoring and pinned from work-conserving execution.
- Ordinary replay has no external effects and legacy behavior is unchanged when Whetstone is disabled.
- The tested implementation and pre-GPU Handoff are automatically committed/pushed and remote-verified. Part 2 may start without waiting for independent T4/L4 review.

## Pitfalls and explicit non-goals

- Do not call the hybrid Qwen3-4B the Instruct-2507 student, pass `enable_thinking` to the student, use the prequantized repo's different template without parity, or treat NF4 and Q4_K_M as one arithmetic path.
- Do not train on any evaluation episode, confuse task-ID holdout with semantic schema holdout, change a split after seeing results, or turn an inconclusive gate into acceptance.
- No trace normalization, teacher generation, training, adapter export, public benchmark result, forgetting result, latency improvement, GRPO, DPO, multi-LoRA router, speculative decoding, Qwen3.5, bigger teacher, A100 or RunPod work belongs to this part.
- No generated results, model weights, adapters, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory/traces or credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated/user changes and work directly on `main`. Pull only with a clean tree using `git pull --ff-only origin main`.
2. On the exact final tree run phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check`; record counts/skips/results. Remove only generated non-deliverables created by those checks. A red check blocks publication.
3. Exclude generated results, models, adapters, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory and credentials.
4. Stage exact part-owned paths only with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs.
5. Review `git diff --cached`, run `git diff --cached --check`, and commit `Whetstone: implement part 1 run contract and M0 baselines`. Record the implementation SHA.
6. Atomically write `Whetstone/Handoff.md` before any GPU run with status `pushed_acceptance_pending` (live review pending, not a block on part 2). Name base/implementation/previous-Handoff commits, branch/remote and UTC time; delivered interfaces/invariants/paths/versions; exact CPU commands/counts/skips/compile/diff results; and explicit pending T4/L4 evidence.
7. Include ordered notebook cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; secret-name-only setup, resume, Drive mirroring and cleanup; the user checklist; suggested run IDs/manifests/journals/metrics/resource samples/reports; durable local/Drive paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 2's exact setup, first test/cell and acceptance gate.
8. Commit only the Handoff as `Whetstone: hand off part 1 for GPU acceptance`, so the implementation SHA is not self-referential. Find its commit with `git log -1 -- Whetstone/Handoff.md`.
9. Push both with `git push origin main` and require `git ls-remote origin refs/heads/main` to equal the local Handoff commit. On rejection/authentication/verification failure stop; no force, automatic history resolution or infinite retry.
10. Once remote verification succeeds, part 2 may begin immediately. The user independently reviews GPU outcomes and bugs. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later specific issue is a new task.
