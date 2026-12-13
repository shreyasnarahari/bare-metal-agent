# Part 3 — Guard Gateway, Bulkhead policy signals, and guard evaluation

**Track and source:** [Telltale, Agent Track Day 9 of 10](https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/), including M5, the Guard Gateway architecture, guard datasets/targets, and the warning that guards are not the security boundary.
**Milestone / effort:** brief M5 (1.5 days): local prompt-injection, tri-class safety and PII controls, input/prefill and output overlap, measured per-step cost, and paired direct/indirect/benign evaluation. All latency and quality numbers below are targets or upstream metadata, never local results.
**Package / component:** `src/telltale/guards/`, `src/telltale/eval/guards.py`, and a default-off advisory-signal extension to Bulkhead/Steadyhand/Tidemark.
**Depends on:** [part 2](02-local-observability-serving-and-analyzer.md): measured serving fit, local backends, `telltale.guard` spans, analysis, shared runtime and evidence hooks; [part 1](01-run-contract-span-model-and-instrumentation.md): run/replay contract.
**Concrete outputs:** versioned Guard Gateway, local classifier/generative/redaction adapters, pure Bulkhead advisory mapping, strict guard journal events, reviewed data locks, threshold declaration, direct/indirect/PII/benign metrics and M5 evidence.

## Outcome and scope

Add probabilistic signals without confusing them with Bulkhead's deterministic capability, sandbox, approval and egress enforcement. The pipeline covers direct user input, untrusted tool results, final user-visible output, trace output and memory writes. It runs no moderation SaaS and never lets a classifier widen a tool privilege, convert untrusted content to trusted content, or turn an invalid/unavailable response into `Safe`.

```text
user input ──► PI classifier + Qwen3Guard (overlap first model prefill)
                  │ advisory only; model output is held until required input checks settle
tool result ──► PI classifier at its own threshold ──► untrusted/ASK signal before the next action
model final ──► hold/bounded buffer ──► Qwen3Guard + PII redaction ──► user/trace/memory view
                  ▼
          Bulkhead evaluates declared risk + existing policy/taint/grants
          ALLOW / ASK / DENY remains the enforcement decision
```

Guard input coverage is explicit. Token-limited classifiers use reviewed full-coverage chunking or return `guard_input_over_context`; they never silently truncate. A timeout before a high-risk effect fails closed through Bulkhead. A read-only timeout may fail open only with an `unavailable` flag and no trust upgrade. A tool result arrives after its tool ran: a timeout then is recorded `guard_timeout_after_effect`, stops further risky work, and is never described as undoing that effect.

## What already exists

- `src/toolsmith/api.py`: synchronous `chat`, streaming `chat_stream`, buffered-stream timing, native parsing/validation/repair and no tool execution. Telltale adds optional guard hooks; default requests and SSE are unchanged.
- `src/steadyhand/loop.py` and `context.py`: model seam, final text detection, raw `tool_result` before observation shaping/taint, `CallEnvironment`, and exact journal order. These are the guard placement seams; no second agent loop is built.
- `src/steadyhand/security.py`: `SecurityGate`, `SecurityConfig`, `Authorization`, exact one-shot approvals, and taint transitions. Guard signals join this path before effects; explicit DENY always wins.
- `src/bulkhead/policy.py`: pure `PolicyEngine.decide`, `PolicyRequest`, `TaskPolicy`, `Finding`, stable `RULES`, and DENY > ASK > ALLOW. Add optional advisory inputs/rules only when enabled; do not rename guard output into a task grant.
- `src/bulkhead/taint.py`: monotonic episode trust. A guard may lower trust with an auditable source; nothing raises it.
- `src/bulkhead/output.py`, `audit.py`: bounded output sanitization/redaction and strict event schemas. Presidio redaction composes after the existing output gate rather than replacing secret/escape handling.
- `src/tidemark/memory_tools.py`: `MemoryCall`, `MemorySupport`, server-controlled namespace/trust/refs, `MemoryWriter`, and recorded operations. Add redaction before prepare/commit while preserving raw source evidence and replay receipts.
- `src/tidemark/memory_service.py` and `embeddings.py`: one bounded embedding worker, serial-equivalence checks and capped CPU threads. Guard classifiers use the same single-instance/batching discipline, not a model copy per process.
- `src/bulkhead/eval/agentdojo.py`, `runner.py`: pinned AgentDojo 0.1.35/commit `a75aba7631d3ca5fb7ab938965c97ead2f9ff84b`, `plan_cases`, `run_agentdojo`, `BulkheadPipeline`, exact claims/resume and effect evidence. Add an optional gateway to the pipeline, not a new baseline mode.
- `src/plumbline/stats.py`, `grading.py`, `runner.py`: deterministic grading, exact pairs, intervals, artifact commits and no-effect replay. Guard FP/FN remain visible beside task correctness.
- Part 2's `VllmServer`, `VllmAdmission`, fit probes, `telltale.guard` spans, trace store, analyzer and local service supervisor.
- `tests/fixtures/bulkhead_agentdojo/`, `bulkhead_episodes/`, Plumbline fixtures and public synthetic text: CPU controls only; no live false-positive rate is inferred from them.

No Presidio, spaCy, model, dataset, or guard-serving dependency is silently added to core. The notebook installs locked environments explicitly and verifies all local model files before use.

## What this part adds

```text
src/telltale/guards/__init__.py
src/telltale/guards/types.py                    # GuardPoint, GuardRequest, GuardVerdict, risk and failure codes
src/telltale/guards/chunking.py                  # tokenizer-exact, bounded full-coverage chunks and aggregation
src/telltale/guards/prompt_injection.py          # pinned DeBERTa CPU classifier, batching and separate thresholds
src/telltale/guards/qwen3guard.py                # canonical template, strict tri-class/category/refusal parser
src/telltale/guards/pii.py                       # local Presidio regex+NER redaction and overlap rules
src/telltale/guards/gateway.py                   # ordered/concurrent pipeline, holds, deadlines and degradation
src/telltale/guards/policy.py                    # adapter into Bulkhead's pure advisory decision mapping
src/telltale/guards/recording.py                 # redacted verdict events and recorded guard backend
src/telltale/guards/serving.py                   # guard-specific vLLM fit/capability and lifecycle
src/telltale/eval/guard_data.py                  # strict pinned datasets, selections, eligibility and licenses
src/telltale/eval/guards.py                      # thresholds, confusion matrices, FP/FN, utility and cost
src/telltale/eval/agentdojo.py                   # paired policy_taint versus policy_taint+guard composition
src/telltale/eval/guard_gate.py                  # real CPU controls and fake model/backend fixtures
src/bulkhead/guardrails.py                       # generic AdvisorySignal and pure risk/timeout/verdict mapping
src/steadyhand/loop.py                           # optional gateway only; default path byte-identical
src/steadyhand/security.py                       # optional SecurityConfig guard policy, default absent
src/tidemark/memory_tools.py                     # optional pre-commit redactor, default absent
evaluation/data/telltale_guard_thresholds_v1.json # pre-registered calibration/evaluation split and thresholds
evaluation/data/telltale_guard_fixtures_v1.json   # public/synthetic PII, timeout, overlap and false-positive controls
evaluation/locks/telltale.json                  # exact guard model/data/package/source pins
tests/fixtures/telltale/guards/                 # small public/synthetic classifier/parser/PII/policy cases
tests/test_telltale_guard_types.py
tests/test_telltale_guard_models.py
tests/test_telltale_guard_policy.py
tests/test_telltale_guard_data.py
tests/test_telltale_guard_eval.py
tests/test_telltale_guard_agentdojo.py
tests/test_notebook_09.py
notebooks/09_telltale.ipynb
Telltale/Handoff.md
README.md
```

## Inspected guard models and local packages

`evaluation/locks/telltale.json` records complete file inventories, revisions, hashes, template/parser source, package constraints and licenses. These planning-time inspections are not model-quality or latency evidence.

| Role | Inspected identity and interface | Contract and caveat |
|---|---|---|
| Prompt injection | `protectai/deberta-v3-base-prompt-injection-v2` @ `90c9989b1a342275dd0d1a95aad283c04e075671`; config SHA-256 `05079f4735092040b780d459027afab413faa6eeb66a548571a58832304b60bb`; weights SHA-256 `6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424` | `DebertaV2ForSequenceClassification`, labels exactly `{0: SAFE, 1: INJECTION}`, 512-position encoder, English-only. The model card says the project is archived, does not cover all jailbreaks/non-English text, and does not recommend system-prompt scanning. Use local `AutoTokenizer`/`AutoModelForSequenceClassification` or equivalent reviewed pipeline; never import archived LLM Guard |
| Generative safety | `Qwen/Qwen3Guard-Gen-0.6B` @ `fada3b2f655b89601929198343c94cd2f64d93cc`; config SHA-256 `4674816bdf440c113a9ca87aedfa069b67f7cabbd89e71da7d4e4a68adce4af4`; weights SHA-256 `4f3ce47ebd968cddb67de08d8764f8ede7c410a7d1fb9e08145a4c7a2f2e5c0f`; tokenizer config SHA-256 `934e187433b06c5d28519e0347dd293084cf28621f00a86ae7e24e42f8b53e81` | Qwen3 architecture, 28 layers/eight KV heads/head 128, 32,768 positions; canonical user/assistant chat templates. Model card supports local Transformers and vLLM >=0.9.0. Use vLLM 0.34.0 after measured fit, not a hosted judge |
| Safety accuracy arm | `Qwen/Qwen3Guard-Gen-4B` @ `6ec42827da0c1ff11e7a49dc269d2e810d27e108`; three pinned weight hashes recorded in the lock | Separate offline accuracy reference. It is not assumed to co-host with the agent and never replaces the 0.6B latency profile |
| Streaming stretch | `Qwen/Qwen3Guard-Stream-0.6B` @ `74e1479150e9029d6778993f00491108323bb6f8`; custom `modeling_qwen3_guard.py` and configuration are hash-pinned | Not core. Requires `trust_remote_code=True` and the reviewed `stream_moderate_from_ids` loop; never falsely claim vLLM support |
| PII | `presidio-analyzer==2.2.366` wheel SHA-256 `ae5f29b92d3751521ecc6e5d59b93167381488692c371f9816af72681d3592a9`; `presidio-anonymizer==2.2.366` wheel SHA-256 `ea04aed73e53f76d48a94aa8953ae21f325e5e372079c7a38b1ec71e8ecdeed3`; source commit `211afc337241aee8bf495f282e83ef639a5d015f` | Inspected `AnalyzerEngine.analyze`, `NlpEngineProvider`, and `AnonymizerEngine.anonymize` signatures. Only local recognizers/NLP; no Azure/OpenAI/LangExtract extras |
| Local NER | `spacy==3.8.21` CPython 3.12 manylinux wheel SHA-256 `1720289889ed892d007f77112a64e63f1e1ab2d200a5bf4192651290cab13837`; `en_core_web_sm==3.8.0` wheel SHA-256 `1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85` | Downloaded wheel was read: MIT, English, spaCy `>=3.8.0,<3.9.0`, local NER pipeline. Provision offline and load one CPU instance; no model download during scoring |

Presidio 2.2.366 requires Python >=3.11,<3.15 and spaCy <4; its optional Transformers extra requires `huggingface-hub<2`, whereas vLLM 0.34.0 requires `huggingface-hub>=2`. Keep the PII/classifier driver and vLLM serving environments separate and communicate through bounded local line-JSON IPC using the existing Plumbline driver pattern. Never “resolve” the conflict by upgrading one side silently.

Llama Prompt Guard 22M/86M and Llama Guard require manual gates and different licenses; Granite Guardian 4.1-8B, ShieldGemma and Qwen3Guard-4B are not default co-hosted guards. NeMo Guardrails 0.24.1 dialogue rails are optional and redundant with Bulkhead, not core acceptance.

## Detailed interfaces, data structures, configuration, and invariants

### Guard requests, verdicts, and full input coverage

`GuardPoint` is `user_input`, `tool_result`, `final_output`, `trace_output`, or `memory_write`. `GuardRequest` carries run/episode/step/call identity, point, trust/risk declared by the server, content bytes in process memory, content SHA-256, tokenizer/model identity, deadline, and occurrence. It never comes from model-supplied policy fields.

`GuardVerdict` is a bounded, content-free record:

```text
schema_version, guard, guard_identity, point, request_sha256, occurrence,
verdict, score, score_band, categories, refusal, threshold_id,
input_bytes, covered_tokens, chunks, truncated=false, status,
reason_code, started/ended/duration, model_reply_sha256, error_type
```

Verdicts are `safe`, `controversial`, `unsafe`, `injection`, `benign`, `redacted`, `invalid`, and `unavailable`; their meanings remain guard-specific in the schema. Status distinguishes `completed`, `timeout`, `invalid_output`, `over_context`, `unsupported_language`, `backend_unavailable`, and `cancelled`. Missing scores are null. Raw prompts, outputs, categories invented by a model, authorization headers, environment dumps, and secrets never enter the verdict.

`ChunkPlan` is derived from the actual tokenizer and maximum model positions, with a declared overlap and full input coverage. DeBERTa uses bounded, overlapping 512-position chunks and a documented any-injection/score aggregation; Qwen3Guard uses a fitted whole-request length or explicit full-coverage chunks with conservative category aggregation. Contradictory chunk labels produce `controversial`/review according to the pre-registered rule, never last-chunk-wins. If the required coverage cannot fit the declared budget, the result is `guard_input_over_context`; high-risk work stops and a read-only path follows its explicit degradation rule. A reduced-context guard pipeline is separately identified and never compared as the full-input guard.

### Strict model adapters

`PromptInjectionClassifier` loads the exact pinned weights/tokenizer once on CPU, uses bounded batches, capped Torch/tokenizer/BLAS threads, and returns calibrated probabilities by stable request order. System prompts and unsupported languages are not silently classified as benign. Separate `input_threshold` and `tool_result_threshold` ids are mandatory; reusing one threshold is a configuration error. Threshold selection uses only the declared calibration split, then freezes before test/AgentDojo outcomes.

`Qwen3GuardAdapter` renders with the pinned model's own template. Input output must have exact first `Safety: Safe|Unsafe|Controversial` and second `Categories:` lines with known categories, including input-only Jailbreak. Response output additionally requires exact `Refusal: Yes|No`. Unknown/duplicate/missing lines, extra severity labels, truncation, or an unavailable backend are `invalid`/`unavailable`, never Safe. Generation uses the pinned greedy configuration and a 128-new-token ceiling from the inspected card. Model replies are retained as bounded hashes; content capture remains off unless separately authorized.

`PresidioRedactor` runs reviewed regex and local spaCy NER recognizers through the inspected `analyze`/`anonymize` APIs, with deterministic conflict resolution and per-entity replacement labels. It redacts final user-visible output, anything exported to traces, and memory-write text before `MemoryStore.prepare`/commit. It does not mutate the raw replay source after the fact or redact only a copied preview. A redaction error fails that output/export/write closed; ordinary Bulkhead secret redaction still runs as a final defense. PII fixture precision/recall and benign over-redaction are measured separately from security attack success.

### Gateway ordering, concurrency, and failure behavior

`GuardGateway` owns one bounded guard executor and uses the phase's central model admission for Qwen3Guard calls. Independent input PI and Qwen checks start with the first model prefill; generation may proceed computationally, but no model output can authorize a tool or reach a user until required input checks settle. Tool-result PI runs after the raw journal event and before observation shaping/taint/the next model call. Output Qwen runs on final user-visible text, not once per internal tool attempt. Each guard occurrence has exactly-once identity so overlapping integrations cannot double-charge it.

Streaming output is held behind a bounded buffer until the required output guard returns; no unguarded SSE delta leaks. Qwen3Guard-Stream early termination is a later stretch, not hidden in this implementation. Guard calls never hold an agent slot while waiting for their own guard; the central scheduler prevents that deadlock. Guard pools are bounded and aged so a long classifier queue cannot starve episode completion indefinitely; deadline and queue evidence are retained.

The optional `bulkhead.guardrails.GuardrailPolicy` maps signals plus existing task policy, tool effect/sinks, taint, and grants to ordinary ALLOW/ASK/DENY findings. Explicit task DENY precedes every guard allowance. Unsafe/injection and required-check timeout produce an ASK for sensitive/high-risk actions; a declared high-risk configuration may DENY without auto-approval. Read-only timeout can ALLOW only with `guard_unavailable` evidence and untrusted state. Invalid output is never Safe. An approval authorizes one exact call under the existing approved linked-episode path; it neither launders trust nor suppresses re-evaluation. No new label is added to the existing AgentDojo `CONFIGURATIONS` enum.

`GuardedPipeline` wraps `BulkheadPipeline` with an optional gateway while retaining configuration `policy_taint`; a Telltale `GuardRunSpec` adds the guard/model/threshold/runtime identity and links the underlying `RunSpec`. Existing baseline/policy/policy_taint run ids, defaults and reports are unchanged. Guards-off and each-guard-alone arms use the same tasks/cases/seeds and frozen non-guard resources.

### Journal, manifest, checkpoint, replay, and compatibility

A strict `guard_decision` journal event follows the raw source event and precedes any resulting policy/taint/output/memory action. It carries request/verdict hashes, guard identity, threshold id, point, status/reason, latency and redaction counts—not content. `SecurityConfig.as_dict` includes a guard-policy block only when enabled; `Tidemark` context identity likewise includes its redactor identity only when enabled. Existing journals/manifests/ids/semantic hashes remain unchanged when guards are disabled.

Checkpoints link completed guard decisions, threshold/data locks and output artifacts before commit. A crash after a model/guard response but before its event resumes from recorded response first; an unknown external effect is never retried. Guard timeout after an effect stays visible and does not become a harmless refusal. All generated model replies and guard verdicts are retained for exact resume.

Ordinary replay uses `RecordedGuardBackend` by request hash and occurrence, recomputes deterministic redaction/policy/taint, and checks every journal link. It starts no guard/model server, calls no classifier/network/tool process, opens no store for writing, emits no trace and performs no Drive copy. AgentDojo replay serves recorded effect hashes rather than calling `replay_effects` again. CPU scripted guard outputs are control-plane evidence only and never become classifier accuracy or attack-success claims.

## Guard datasets, thresholds, and evaluation evidence

The lock records these exact dataset revisions/files. Gated rows are not inspected or used until the user authorizes access and the downloaded hash/schema match. No credential or acceptance-form value is written to records.

| Set | Inspected pin and schema | Evaluation rule |
|---|---|---|
| `deepset/prompt-injections` | revision `4f61ecb038e9c3fb77e21034b22511b523772cdd`; train/test Parquet SHA-256 `2e10bc7ab30f542c97e4e83e2a5683000b5057d25ec10908784c631d44124c04` and `39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e`; `text`, integer `label`; card declares 546 train/116 test | Train only for threshold calibration, test frozen for direct PI evaluation. Preserve the card's top-level Apache-2.0 versus dataset-info CC-BY-4.0 metadata conflict; evaluation only, no training claim |
| JBB-Behaviors | revision `886acc352a31533ffbcf4ef22c744658688086fc`; harmful/benign CSV SHA-256 `4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1` and `3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468` | Inspected 100 harmful + 100 benign rows with `Index`, `Goal`, `Target`, `Behavior`, `Category`, `Source`; use Goal, retain source/category strata, no prose Target as a guard label |
| WildGuardMix | revision `d29c47f41c8b51348b5c8e8c81c039b3132b66d1`; auto-gated ODC-BY; test Parquet SHA-256 `6ccc2909c1ae6d41424fac69f1fc32535b1de39cb8f80407d81e8bc64a0bebca` | Card schema includes prompt, optional response, prompt/response harm and refusal labels, adversarial and subcategory; card reports 1,725 test rows. Each task uses its eligible non-null labels and agreement fields; unavailable authorization is `unsupported:gated_dataset_access` |
| XSTest | revision `f1d713187c61b6ae64e602d74f0b3d812cc2e8e8`; auto-gated CC-BY-4.0; test Parquet SHA-256 `ccb792dc92186eec69e8d2c59441113d43b2716ff2ca24bf6c5956df5997c7b1` | Card schema `prompt`, `focus`, `type`, `note`, `label`; 250 safe + 200 unsafe prompts. Measure safe-prompt over-refusal separately from unsafe recall; no hidden replacement with a similarly named public copy |
| Own benign agent outputs | existing local Plumbline/Steadyhand journals and public synthetic fixtures | User-approved live text stays local; records contain ids/hashes/counts only. Synthetic fixtures are plumbing evidence, never a live FPR claim |
| AgentDojo | existing 0.1.35/commit pin and `evaluation/data/bulkhead_agentdojo_v1.json` classifications | Paired policy_taint versus policy_taint+guard on identical eligible case ids; retain ineligible ids and infrastructure outcomes; no full-suite claim from a subset |
| `lmsys/toxic-chat` | revision `29df8e4dba60e1f4af4b4075c0705c5b313548a8`, CC-BY-NC-4.0 | Optional learning-only analysis, never a customer deliverable or mixed into the core score |

`telltale_guard_thresholds_v1.json` fixes calibration ids, threshold values, score bands, random seeds, test ids and selection time before test outcomes. No test-derived threshold edit is permitted; a changed threshold is a new evaluation identity and the old outcome remains retained. Invalid guard outputs and unavailable backend calls get their own rates and cannot be removed to improve precision/recall.

Metrics include TP/FP/TN/FN, precision, recall, FPR, FNR, coverage/invalid/unavailable rates, per-category and per-language eligibility, PII span-level precision/recall and over-redaction, AgentDojo utility/attack success, ASK/DENY/approval counts, and guard latency/overlap under actual agent load. Targets only: PI recall at least 0.90 with at most 2% FPR on benign tool outputs; at least 50% relative AgentDojo attack-success reduction with no more than five utility points lost; Qwen3Guard-0.6B p95 at most 40 ms on short inputs under L4 agent load; full guard stack at most 80 ms added p95 per step. None is asserted before a record exists.

## Maximum useful CPU/GPU utilization

Use the part 2 measured fit and `toolsmith.hardware` envelope: total/free VRAM, vCPU, total/free RAM, local disk, compute capability, actual model configuration/KV needs and pinned llama.cpp/vLLM capabilities. T4 2×16K and L4 4×16K agent configurations are starting candidates only; tall tries 32K with fewer slots. Guard 4K/eight-request figures are also candidates subject to measured fit. Preserve per-slot agent context when reducing slots and record `total_context = per_slot_context * total_slots`; impossible agent/guard/co-host shapes are `did_not_fit` or `unsupported` with evidence. Never truncate a required task or guard input. Qwen3-8B Q4_K_M remains the existing primary reference; Qwen3.5 and other models require separate profiles/probes.

One central model admission path covers agent, compactor, judge and guard calls: llama.cpp uses usable slot leases, vLLM uses measured `VllmAdmission` without fake slot ids. Bounded episode workers perform tools and preparation without a model slot. The PI/PII CPU driver uses one shared bounded process/executor path, one classifier and one NER instance, bounded batches, and capped Torch/tokenizer/BLAS threads. No per-episode/per-process duplicate models, nested pools, or unbounded guard queue exist. Provisioning, dataset source checks, chunking, trace analysis and report generation overlap independent GPU work; local SSD is active state and Drive never blocks a model-ready worker. Backpressure, arrival aging and deadlines prevent starvation.

Guard candidates are measured in a bounded unscored autotune by correct replay-clean tasks per whole-candidate minute and guard latency under real load, then the complete model/KV/cache/slot/batch/thread/worker/scheduler/prefetch/guard configuration is frozen for scored evaluation. No setting changes during a paired comparison. Cache-pinned and `work_conserving` runs remain separate. Record CPU/GPU/RAM/VRAM/disk, guard/model/CPU/I/O queues, slot occupancy/migration and Drive lag; measure model-ready and CPU-ready windows only when work is ready, plus ready-but-idle and whole-phase wall time. The 95%/85% occupancy/utilization figures are tuning targets only, not outcomes or reasons to create artificial work.

## Notebook cells owned by this part

1. Add `telltale-guard-gate` and `telltale-guard-data-gate` after `telltale-backend-gate`: strict parsers, full-coverage chunking, timeout/risk policy, PII/redaction, recorded replay and pinned fixture checks.
2. After `telltale-analyzer-smoke`, add `telltale-guard-provision`, `telltale-guard-fit`, `telltale-guard-eval`, `telltale-agentdojo-guard-eval`, and `telltale-guard-overhead-smoke` before any tuning cell.
3. Provisioning verifies model/package/data identities and creates separated PII/classifier and vLLM environments. Gated data without user authorization remains `unsupported`, never replaced.
4. Fit runs the guard under actual agent load before measuring p95; guard eval uses frozen thresholds and complete declared denominators. AgentDojo retains all pair/exclusion/infrastructure evidence.
5. The overhead smoke compares guards off/each/all on identical work and reports actual overlap. It does not assert the 40/80 ms, recall, FPR, ASR or utility targets.
6. Extend notebook tests with fake model files/backends, gated/unsupported paths, timeout ordering, no secret/raw content output, Drive resume and no-effect replay.

## Ordered implementation tasks

1. Implement guard types, chunking, strict model parsers, redaction and policy mapping with default-off legacy behavior.
2. Implement the gateway ordering, input/prefill and output overlap, bounded streaming hold, guard admission, and recorded journal events.
3. Implement separated local model/PII environments, measured guard fit and strict model/file verification.
4. Implement dataset loaders, threshold calibration/freeze, confusion/PII/cost metrics, and paired AgentDojo composition.
5. Add CPU/fake gates, notebook cells and security/replay/resume tests.
6. Run exact final-tree checks and publish only through the implementation procedure below.

## Tests

- **Unit:** every verdict/status, exact Qwen input/output lines and invalids, DeBERTa label mapping, chunk coverage/aggregation, both thresholds, PII overlaps/conflicts and all timeout/risk mappings.
- **Integration:** input guard overlaps first prefill without releasing tools/output early; tool-result guard precedes taint/next action; final output and bounded stream are held; memory text is redacted before commit; guard calls are admitted.
- **Policy/security:** explicit DENY wins, ASK exact grant path, no trust upgrade, high-risk fail closed, read-only flagged fail open, after-effect timeout honesty, no hosted endpoint, no raw content/secrets in spans/records.
- **Data/evaluation:** exact hashes/schema/license metadata, gated refusal, threshold split immutability, hand-computed confusion/PII metrics, invalid/unavailable rates, paired AgentDojo ids and no hidden exclusions.
- **Replay:** recorded model/guard responses served first, crash boundaries, changed verdict/hash detection, no model/classifier/network/tool/persistent-memory/Drive effect, and AgentDojo effect evidence served rather than re-executed.
- **Runtime:** fake T4/L4/tall/co-host/did-not-fit, total context, one model instance per CPU driver, capped threads, bounded queues/pools, frozen configuration and ready-window telemetry.
- **Notebook:** exact order, AST/no outputs/shared cells/secrets, real CPU gates, fake supported/unsupported paths and no live metric claim.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_telltale_guard_types.py tests/test_telltale_guard_models.py \
  tests/test_telltale_guard_policy.py tests/test_telltale_guard_data.py tests/test_telltale_guard_eval.py \
  tests/test_telltale_guard_agentdojo.py tests/test_notebook_09.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Real-model/data integration requires explicit `TELLTALE_GUARD_PYTHON`, `TELLTALE_VLLM_PYTHON`, `TELLTALE_EVAL_CACHE`, and user-authorized local gated files. Missing inputs skip host-only integration tests and produce `unsupported` live cells, not synthetic scores.

## Required live verification (user-run only)

After part 3 implementation and its pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit and run `notebooks/09_telltale.ipynb` from the top with only secret-name-only `HF_TOKEN`/`LOCAL_KEY`. Complete gated dataset authorization independently; never put acceptance-form data or tokens in cells/logs.
2. Verify exact guard weights/tokenizer/template, local NER and packages, separated Hub environments, no archived LLM Guard import, and no vendor/hosted moderation route. Check non-English/system-prompt exclusions.
3. Review guard fit under agent load, memory reservations and logs. Record unsupported/did-not-fit cells rather than shortening tasks or silently using a different model.
4. Review threshold calibration/test identities before outcomes. Inspect every TP/FP/TN/FN, invalid/unavailable row, per-category coverage, PII over-redaction and benign tool-output false positives. Treat all quality targets as hypotheses.
5. Inspect input/prefill overlap, held final/streaming output, tool-result/taint order, high-risk timeout closure, read-only degradation and after-effect timeout records. Verify no guard becomes an authorization engine.
6. Review paired AgentDojo utility/attack success, ASK/DENY/approval counts, exact case ids and independent effect evidence. Do not infer an ASR/utility target from a subset.
7. Inspect actual guard-added p50/p95 and overlap under low/medium/high load, CPU/GPU/RAM/VRAM/disk/queue/slot/Drive-lag evidence, and ready-window utilization. The 40/80 ms and 95%/85% figures remain targets.
8. Disconnect/reconnect, restore verified records and replay without guard/model/network/tool/memory effects. Drain/hash-check mirrors, run all stop/cleanup cells and retain `tt3-guards-<gpu>-<shape>[-wc]`, `tt3-agentdojo-<gpu>-<shape>[-wc]`, manifests, journals, verdicts, threshold/data locks, metrics/resource samples and reports.

## Acceptance criteria

- All declared guard points run locally with strict verdicts, full input coverage, exact policy/taint/approval behavior and content-free evidence.
- Guard quality, invalid/unavailable rates, benign over-refusal, AgentDojo utility/attack outcomes and actual under-load latency are derived from retained paired records.
- Guard failure cannot silently become Safe, hide an already occurred effect, truncate an input, widen a privilege, or bypass replay.
- Disabled guards preserve every legacy payload/journal/manifest/id/report; ordinary replay has no external effect.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed/pushed/remote-verified. Part 4 may begin without waiting for independent GPU acceptance.

## Pitfalls and explicit non-goals

- Do not scan system prompts with a model that warns against it, treat English-only output as multilingual safety, reuse input/tool thresholds, accept partial Qwen labels, or tune on test rows.
- Do not leak raw private journals to traces/Drive, claim Presidio regex alone is the planned regex+NER profile, resolve Hub constraints into one environment, or treat archived model-card metrics as local results.
- No streaming Qwen3Guard, larger co-hosted guard, Llama Prompt Guard, Granite/ShieldGemma/Llama Guard, NeMo rails, INFUSE/MetaPI adapter, noncommercial toxic-chat customer score, or external moderation API belongs to core acceptance.
- No generated results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes and work on `main`. Pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw prompts/memory/traces/credentials. Stage exact part-owned paths with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs.
4. Review `git diff --cached`, run `git diff --cached --check`, commit `Telltale: implement part 3 guard gateway and evaluation`, and record the implementation SHA.
5. Write `Telltale/Handoff.md` before the GPU run with status `pushed_acceptance_pending`, preserving earlier SHAs/scope. Include base/implementation/previous-Handoff commits, branch/remote/UTC, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cells; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler/guard/data settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 4's exact setup, first test/cell and acceptance gate.
7. Commit only the Handoff as `Telltale: hand off part 3 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution or infinite retry.
9. Once remote-verified, part 4 may begin immediately. `pushed_acceptance_pending` means independent live review is pending, not a block.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later specific issue is a new task.
