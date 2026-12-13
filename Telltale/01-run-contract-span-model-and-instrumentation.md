# Part 1 — Run contract, span model, and opt-in instrumentation

**Track and source:** [Telltale, Agent Track Day 9 of 10 (Nov 15, 2026)](https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/), canvas content revision `0a668f40893131cd8f3725a52967051d` (the iframe bundle, not merely the page title, was inspected).
**Milestone / effort:** brief M0 (0.5 day) plus M2 (1.5 days): pre-register the SLO/baseline identity and instrument one complete task tree. The 9–12-working-day estimate and every numeric target are planning context, never local results.
**Package / component:** `src/telltale/`, a new sibling package; no Telltale runtime package exists at planning time.
**Depends on:** existing Toolsmith, Steadyhand, Bulkhead, Tidemark, Waypoint, Plumbline, Switchboard, and Whetstone interfaces; no earlier Telltale part.
**Concrete outputs:** versioned SLO/run/span identities, inspected upstream lock, an opt-in OTel tracer and W3C propagation, journal/audit correlation, a golden five-step trace, and a replay-safe baseline input contract.

This is part 1 of 5. Implement all parts in dependency order. No target, paper figure, candidate capacity, or external benchmark number below is a Telltale result.

| Part | File | Deliverable |
|---|---|---|
| 1 | [Run contract, span model, and instrumentation](01-run-contract-span-model-and-instrumentation.md) | SLO/model/run identities, OTel/W3C adapter, journal correlation, golden trace and replay |
| 2 | [Local observability, serving bring-up, and analyzer](02-local-observability-serving-and-analyzer.md) | Collector/Jaeger/Prometheus/NVML, vLLM/llama.cpp probes, Parquet/SQLite export, critical path and M0/M1/M3 |
| 3 | [Guard Gateway, policy signals, and guard evaluation](03-guard-gateway-policy-and-evaluation.md) | Local PI/Qwen3Guard/Presidio guards, Bulkhead mapping, datasets, AgentDojo, guard cost and M5 |
| 4 | [Agent load, tuning campaign, and overhead study](04-agent-load-tuning-and-overhead.md) | Live journal-derived driver, GuideLLM/vLLM adapters, bounded tuning grid, frozen shapes and M4/M6/M7 |
| 5 | [Plumbline latency gate, report, and optional systems track](05-plumbline-gate-report-and-optional-systems.md) | Paired correctness/latency/goodput gate, static report, M8 and optional M9 C++ probe |

`Telltale/Handoff.md` is the canonical session handoff, not a sixth plan part. Its initial state is `planning_only_uncommitted`; each implementation phase replaces it with operational pre-GPU state without losing prior commit references or delivered scope. Existing Handoffs remain untouched.

## Outcome and scope

Make one existing Plumbline task explainable from `invoke_agent` through planning, model attempts, policy, tools, memory, and server work before adding guards or tuning. Traces carry structure and timing; the existing journals remain the replay authority. The brief's architecture is decomposed without moving responsibilities:

```text
existing task -> invoke_agent / invoke_workflow / plan
  -> Steadyhand chat and repair attempts -> execute_tool / policy / memory spans
  -> Toolsmith generation -> W3C traceparent -> llama.cpp or vLLM
  -> Switchboard mailbox context and span links for fan-in
  -> local span records (part 2 adds collector/backends and analysis)
```

M0 defines, but does not fabricate, the baseline. A Day 8/Whetstone baseline must name an actual retained adapter, artifact, and frozen run. If they do not exist, that comparison is `not_run:missing_whetstone_artifact`, not silently replaced by a base model. The existing Qwen3-8B Q4_K_M llama.cpp path is the primary compatibility/reference profile. Brief FP8, AWQ, and 4B-FP8+LoRA arms are explicit, separately fitted vLLM profiles in part 2; no cross-engine or cross-quantization timing is presented as an apples-to-apples win.

## What already exists

| Repository path | Actual responsibility | Telltale boundary |
|---|---|---|
| `src/steadyhand/loop.py` | `run_episode`, one `ModelSeam`, validation/guard/authorize/fault/handler order, deterministic parallel-read planning | Add an optional trace scope; never change decision order or execute a handler in Toolsmith |
| `src/steadyhand/context.py` | `ModelSeam.call`/`record`, all model turns including parse follow-ups/paraphrase, raw-result shaping and memory boundaries | Instrument every generation and repair; context rendering stays Tidemark's |
| `src/steadyhand/journal.py` | Strict `JOURNAL_VERSION = 1`, `EpisodeJournal.append`, exact optional-field and replay rules | Add opt-in common correlation only when tracing is enabled; legacy bytes and goldens stay unchanged |
| `src/steadyhand/replay.py` | `ReplayClient`, `ReplayClock`, claimed resume, recorded execution and memory backends | Serve recorded trace identities during replay; never contact a collector or repeat effects |
| `src/steadyhand/security.py` | `SecurityGate.authorize`, `PolicyEngine.decide`, exact approvals and taint | Wrap decision timing without weakening DENY/ASK or making a classifier authoritative |
| `src/bulkhead/audit.py` | Strict policy/taint/sandbox/egress/output-gate events inside the Steadyhand journal | Correlate the existing events; do not create a second audit log |
| `src/toolsmith/api.py` | `ToolsmithService.chat`, `chat_stream`, `render_prompt`, native parsing/validation/one repair, sanitized per-attempt timings | Optional `chat` and attempt spans; default request/SSE behavior is unchanged |
| `src/toolsmith/timings.py`, `src/steadyhand/types.py` | Sanitized `AttemptTiming`, TTFT only on `buffered_stream`, count/timing separation | Reuse these observations; never invent llama.cpp TTFT histograms |
| `src/toolsmith/backends/`, `src/whetstone/serving.py` | Managed llama.cpp and vLLM raw completion clients and process lifecycle | Add optional, allowlisted W3C headers; absent headers preserve exact payloads and records |
| `src/toolsmith/provision.py`, `src/toolsmith/hardware.py` | Shared GGUF/build caches, detected GPU/vCPU/RAM/disk and process health | Reuse; no new model cache or GPU-name outcome branch |
| `src/tidemark/eval/serving.py` | `ModelSpec`, `QWEN3_8B`, `CapacityPlan`, `plan_capacity`, `fit_capacity` | Actual model/KV fitting and total-context invariant |
| `src/tidemark/scheduler.py`, `src/waypoint/runtime.py`, `src/plumbline/runtime.py` | One slot pool, bounded episode workers, shared CPU process pool, bounded I/O, RAM-bounded prefetch, readiness telemetry | Compose one phase runtime; no Telltale-owned nested pool or unleased model call |
| `src/tidemark/memory_tools.py` | `MemoryCall`, `MemorySession`, `MemorySupport`, replayable operations | Later map operations to current GenAI memory names; no query or fact text in spans |
| `src/waypoint/planner.py`, `repair.py`, `judge.py`, `execution.py` | Planner/repair/judge model purposes and monitored node execution | `plan` spans and causal links reuse these call sites; no planner rewrite |
| `src/switchboard/messages.py` | Strict immutable `MessageEnvelope`, derived ids, bounded payloads and forbidden keys | Add versioned optional W3C context only when enabled; trace context is not a payload |
| `src/switchboard/kernel.py`, `journal.py`, `runtime.py` | Recorded scheduling, strict team journal, bounded model port and mailbox events | Propagate context explicitly across actor worker threads and preserve recorded scheduler order |
| `src/plumbline/types.py`, `runner.py`, `queue.py` | Immutable `EpisodeRecord`, hash-linked artifacts, transactional SQLite evidence and replay | Add optional evidence/artifact links before commit; do not replace the queue schema or mutate a record after commit |
| `src/whetstone/eval/vllm_broker.py` | `VllmAdmission`, `VllmBroker`, bounded vLLM requests without llama.cpp slot ids | Reuse for vLLM; never pass a fake `id_slot` or claim cache pinning |
| `src/whetstone/profiles.py`, `artifacts.py` | Explicit student/teacher profiles and content-identified adapter manifests | Resolve a real Day 8 artifact or retain an explicit missing-input status |
| `evaluation/data/`, `tests/fixtures/` | Reviewed tasks, golden journals, fault pins, AgentDojo and public fixtures | Build golden traces from real journals; no private prompt corpus is committed |
| `evaluation/locks/plumbline.json`, `whetstone.json` | Inspected vLLM 0.34.0, AWQ, model, data and package pins | Reuse exact pins; Telltale's additive lock names them rather than changing their identity |
| `notebooks/01_toolsmith.ipynb`, `02_steadyhand.ipynb` | Canonical setup/secrets/install/hardware and provisioning/stop/cleanup | Shared cells in `notebooks/09_telltale.ipynb` remain byte-identical |
| `tests/test_notebook_01.py` through `test_notebook_08.py` | Ordered IDs, AST/no-output/shared-cell/secret checks and real CPU gates | Add `tests/test_notebook_09.py` in this style |

## What this part adds

```text
src/telltale/__init__.py                         # version only, no import side effects
src/telltale/types.py                            # EvidenceClass, stable outcomes, TraceCorrelation, SpanRecord
src/telltale/slo.py                              # strict SLOConfig and goodput predicate
src/telltale/semconv.py                          # the only GenAI attribute/operation-name mapping
src/telltale/profiles.py                         # explicit Q4_K_M/FP8/AWQ/Whetstone profile identities
src/telltale/locks.py                            # strict additive upstream lock and file verification
src/telltale/manifest.py                         # TELLTALE_MANIFEST_VERSION=1, first-difference diagnostics
src/telltale/context.py                          # W3C traceparent/tracestate validation and links
src/telltale/telemetry.py                        # Telemetry protocol, NoopTelemetry, bounded OTel implementation
src/telltale/recording.py                        # local span recording, drop/degradation evidence, playback
src/telltale/replay.py                           # recorded-context replay and no-effect audit
src/telltale/runtime.py                          # one phase runtime around Plumbline/vLLM admission
src/telltale/integrations/__init__.py
src/telltale/integrations/steadyhand.py          # invoke/chat/tool/policy/memory scopes
src/telltale/integrations/toolsmith.py           # service/attempt scopes and allowlisted HTTP propagation
src/telltale/integrations/waypoint.py            # plan/node/repair/judge scopes
src/telltale/integrations/switchboard.py         # mailbox propagation, actor scopes and fan-in links
src/telltale/eval/__init__.py
src/telltale/eval/trace_gate.py                  # five-step golden/fault/replay controls
src/telltale/eval/baseline.py                    # M0 declaration and actual-input resolver; no invented baseline
src/steadyhand/{loop,context,journal,replay,security}.py # optional trace scopes/correlation; defaults unchanged
src/toolsmith/api.py                             # optional chat/attempt/stream scopes
src/toolsmith/backends/                         # optional allowlisted W3C headers, absent by default
src/waypoint/{planner,execution,repair,judge}.py  # optional plan/node/repair/judge scopes
src/switchboard/{messages,kernel,journal,runtime}.py # optional envelope context and actor scopes
src/whetstone/serving.py                         # optional propagation through the vLLM raw client
src/plumbline/runner.py                          # optional evidence hook, absent by default
evaluation/data/telltale_slo_v1.yaml             # JSON-subset YAML; targets and approval identity, no results
evaluation/data/telltale_trace_schema_v1.json    # closed span/category/status schema
evaluation/locks/telltale.json                   # inspected package/source/model/backend pins
tests/fixtures/telltale/traces/                  # small synthetic timings and golden trees
tests/test_telltale_slo.py
tests/test_telltale_context.py
tests/test_telltale_telemetry.py
tests/test_telltale_integrations.py
tests/test_telltale_manifest.py
tests/test_telltale_replay.py
tests/test_notebook_09.py                       # expanded by later parts
notebooks/09_telltale.ipynb                     # owned cells replace planning status honestly
Telltale/Handoff.md                             # updated only by implementation delivery after planning
README.md                                       # implemented scope only after it exists
```

The core package adds no mandatory dependency. The live OTel adapter imports explicitly provisioned OTel packages lazily; CPU tests use the existing stack plus an in-memory/fake exporter. The notebook's environment cell installs only lock-approved packages. No OpenLLMetry auto-instrumentation, SaaS SDK, or hosted endpoint is needed.

## Detailed interfaces, data structures, configuration, and invariants

### SLO, evidence, and baseline identity

`telltale_slo_v1.yaml` is JSON syntax (valid JSON-subset YAML 1.2), parsed with the existing strict JSON loader; no YAML package is added. `SLOConfig` pins:

- `schema_version`, `slo_id`, `sha256`, task/mode/condition/trial population, warmup exclusion, load definitions, repetitions, seeds, and confidence method;
- per-step TTFT p95, request-level TPOT p95, whole-task wall p95, guard-added p95, and their units and scope;
- `goodput = 60 * correct_tasks_meeting_every_applicable_SLO / whole_phase_minutes`, with raw numerator, eligible denominator, excluded infrastructure ids, and whole-phase wall time;
- headline **targets only**: at least 95% attributed wall time, at most 1% median tracing overhead at 100% sampling, at most 80 ms full-guard p95 per step, at least 1.5x goodput, and no paired pass^1 regression.

The brief's example 800 ms/60 ms server flags are external placeholders, not selected Telltale SLOs. A scored goodput cell refuses with `not_run:slo_not_approved` until the complete SLO file, including a whole-task threshold, is reviewed and its digest explicitly approved. A null threshold never becomes zero or an automatic pass. Server request goodput and Plumbline task goodput remain separate fields.

`BaselineRef` resolves the declared Day 8 configuration, selected Whetstone `ArtifactManifest`, model/tokenizer/template, engine/build, task/seed/mode set, cache state, guard state, and complete runtime. Missing or unverified evidence produces `not_run`, `unsupported`, or `insufficient_evidence` with the exact field. No typed-in baseline table is accepted.

### Span and context model

`SpanRecord` v1 is a closed, bounded JSON structure:

```text
schema_version, trace_id, span_id, parent_span_id, operation, category,
span_kind, status, error_type, start_wall_ns, end_wall_ns, duration_ns,
monotonic_process, monotonic_start_ns, monotonic_end_ns,
attributes (allowlisted scalar/arrays), links, events, resource, source,
recording_sha256, dropped, clock_quality
```

Operations are mapped only in `semconv.py`: `invoke_agent`, `invoke_workflow`, `plan`, `chat`, `execute_tool`, `search_memory`, `create_memory`, `update_memory`, `upsert_memory`, and `delete_memory`, plus custom `telltale.policy` and `telltale.guard`. Standard attributes include `gen_ai.operation.name`, provider, request/response model, token usage, finish reasons, and current Development-status fields. Custom attributes are `telltale.grammar`, `telltale.lora`, `telltale.prefix_hash`, `telltale.cache_n`, `telltale.config_id`, and stable outcome/reason codes. `task_id`, user ids, prompt hashes, and episode ids stay out of Prometheus labels.

W3C `traceparent` accepts only `00-<32 lower hex>-<16 lower hex>-<2 lower hex>` with nonzero ids and known flags; `tracestate` is length/member bounded. `TraceContextTextMapPropagator.extract`/`inject` is the canonical adapter. Only `traceparent` and `tracestate` headers cross the local HTTP boundary. Fan-out children use the sending context; fan-in uses span links, never a cycle-producing parent assignment. Actor worker threads receive context explicitly rather than relying on thread-local inheritance.

`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` defaults to and invalid values fall back to `NO_CONTENT`. Telltale adds an explicit default-off `TELLTALE_CAPTURE_CONTENT=0`; content is never placed on ordinary spans. A separately requested content capture can write only to a declared Bulkhead-controlled local store after redaction, never to an exporter, stdout, Git, or Drive by default. Secret values and forbidden authorization/environment keys are rejected before recording.

### Instrumentation and replay behavior

`Telemetry` is a small protocol implemented by `NoopTelemetry`, `OtelTelemetry`, and `RecordedTelemetry`. Optional integration arguments default to `None`. `ToolsmithService.chat` creates a client `chat` span and per-attempt children, including errors and the single repair. `chat_stream` records cancellation, in-stream validation errors, and terminal finish without changing SSE. `Steadyhand` opens `invoke_agent`, step/tool scopes and `telltale.policy`; retry attempts are sibling spans/events, not unexplained gaps. Waypoint and Switchboard instrument their real planners, workers, judges, mailboxes, and kernel decisions without moving model admission into a second scheduler.

`EpisodeJournal` gains an optional correlation provider. With tracing enabled, every event and Bulkhead security audit record carries a strict `trace_id`/`span_id` correlation block, validated on read and compared exactly on playback. With it disabled, no new key is emitted, all existing golden journals/manifests/ids and semantic hashes remain byte-identical, and `JOURNAL_VERSION` stays 1 under the repository's optional-field compatibility rule. Switchboard's optional envelope context is versioned explicitly, excluded from derived message ids, included in integrity hashes, and readable alongside legacy envelopes; disabled messages retain their old fields and hashes.

A local append-only `spans.jsonl` links run/episode/team ids and span hashes. A bounded queue drops on full with `telemetry_dropped` and oldest-wait evidence; an exporter outage marks `telemetry_degraded`, never changes an agent verdict. Missing spans make attribution `incomplete`, never a claimed 95% result. Redaction failure fails the export closed. A local journal/storage failure remains an infrastructure error rather than being hidden as a timing result.

Ordinary replay validates manifests/links and replays `RecordedTelemetry` from retained correlation/span records. It creates no OTel exporter, server, model call, tool process, socket, persistent-memory mutation, training operation, artifact write, or Drive copy. Existing in-memory fixture handlers remain governed by Steadyhand's normal replay rules. Random trace ids are not regenerated and then treated as semantically equal. Timing differences do not excuse a changed correlation or decision. A separate explicitly named live load driver in part 4 is never mistaken for ordinary replay.

## Detected T4/L4 capacity and maximum useful work

Use `toolsmith.hardware`, `HardwareEnvelope.detect`, shared provisioning/server lifecycle, the actual HF configuration and artifact bytes, `QWEN3_8B`, llama.cpp help plus measured `/slots`/`id_slot`/decode probes, and vLLM capability/startup probes. Decisions use total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, and actual model/KV needs. GPU names select only starting candidates, never an outcome.

Starting candidates only: T4 two agent slots at 16K with small RAM-bounded CPU/I/O pools; L4 four at 16K with larger bounded pools; tall candidates try 32K with fewer slots. Always record:

```text
total_context = per_slot_context * total_slots
```

For llama.cpp this is server `-c`; for vLLM `max_model_len` remains per-request context and `max_num_seqs` bounds requests while the KV estimate accounts for `total_context`. OOM sheds a slot at unchanged per-slot context. A required one-slot configuration that cannot fit is `did_not_fit` with model/config/free-resource evidence. Required tasks, prompts, traces, and guard inputs are never shortened to fit; a brief-permitted shaped/memory pipeline is separately labeled. Qwen3-8B Q4_K_M is the existing primary reference; Qwen3.5-9B and every other model need separate explicit profiles and fit/tokenizer/protocol probes.

One model-slot semaphore covers agent, planner, solver, compactor, judge, monitor, verifier, router, guard, and other model calls to usable llama.cpp slots. vLLM calls use the existing bounded `VllmAdmission` at measured capacity, with `slot_id=None`, never a parallel llama semaphore claimed as the same resource. Bounded episode workers execute tools and prepare contexts without holding a model slot. Use one shared bounded CPU process pool for export, analysis, hashing, statistics and reports—never nested or per-episode pools—plus bounded I/O threads for journals/artifacts/atomic Drive copies. Prefetch and initial-context preparation have item-depth and actual-byte ceilings. Later CPU-resident embeddings/classifiers are single-instance, batched, and capped for Torch/tokenizer/BLAS threads with no duplicate model per process.

Provisioning, CPU gates, independent source checks, indexing, shaping, tools and completed-phase reports overlap only when independent. Fit and paired timing windows are quiet. Active state is local SSD `/content/telltale/`; durable evidence is `MyDrive/toolsmith/records/<gpu>/telltale/`. Drive never blocks a model-ready worker. Required work precedes prefetch, queues apply backpressure, and arrival aging prevents starvation.

Two runtime stages are mandatory: a bounded, unscored autotune measures capacity and completed correct replay-clean tasks per whole-candidate minute, then scored work freezes model/GGUF/tokenizer/template/protocol, engine/build, KV/cache, slots, batch, threads, workers, scheduler/affinity, prefetch and initial cache state. A forced change opens a new incompatible segment; no resource setting changes during a paired comparison. `pinned` cache measurement and `work_conserving` throughput are separate run ids and reports. Record CPU, allocated CPU, GPU, RAM, VRAM, disk, model/CPU/I/O queues, slot occupancy/migration/eviction and Drive lag. Measure model-ready slot occupancy only with ready model work, allocated-CPU utilization only during CPU-ready windows, ready-but-idle separately, and correct tasks/minute from whole-phase wall time. The 95% median slot-occupancy and 85% allocated-CPU figures are tuning targets only; misses need evidence-based explanations and no artificial work.

## Notebook cells owned by this part

The planning scaffold has `introduction`, canonical setup, `telltale-plan`, `telltale-runtime-notes`, `telltale-settings`, canonical `steadyhand-runtime`, `telltale-cpu-gate`, `telltale-live-notes`, `telltale-live-status`, canonical stop, and cleanup.

1. Keep `telltale-cpu-gate` as the real existing-component gate; change its status from `planning_scaffold_no_runtime_package` only when the files above exist.
2. Add `telltale-contract-gate` and `telltale-trace-gate` immediately after it. Validate SLO/lock/manifest rules, a scripted five-step tree with known 100/200/50 ms fake-tool intervals, fault/retry visibility, journal correlation, and no-effect playback.
3. Replace `telltale-live-status` with `telltale-capacity-probe`, `telltale-tokenizer-probe`, and `telltale-trace-smoke`, in that order after `telltale-live-notes`. The smoke proves real llama.cpp correlation and client TTFT, not model quality. The vLLM baseline belongs to part 2.
4. Preserve canonical cells byte for byte and stop/cleanup last. Extend `tests/test_notebook_09.py` with real CPU and fake-backed live wiring; no live metric is inferred.

## Ordered implementation tasks

1. Write the strict SLO/baseline declaration, inspected lock, model profiles, trace schema, manifest, and stable failure taxonomy before examining outcomes.
2. Implement W3C context, bounded recording, optional OTel exporter, no-op/playback implementations, and redaction/secret tests.
3. Add default-off Steadyhand/Toolsmith/Waypoint/Switchboard integrations and versioned journal/envelope correlation with legacy golden checks.
4. Implement the shared runtime and capacity/fit interfaces, including vLLM's lack of llama slot ids.
5. Add the golden five-step/fault/replay CPU gate and fake-backed capacity/tokenizer/trace tests.
6. Add owned notebook cells and explicit pending live state while preserving shared cells.
7. Run exact final-tree checks, then follow the implementation-only publication procedure. Planning documents alone never trigger it.

## Tests

- **Unit:** SLO thresholds/directions/goodput arithmetic, missing approval, every span category, W3C valid/invalid context, content defaults, attribute bounds, model identity, and manifest first mismatch.
- **Integration:** one Plumbline task yields at least one `invoke_agent`, N `chat`, M `execute_tool`, policy/memory spans where exercised, and a server child linked by real propagation; streaming and repair are included.
- **Journal/replay:** every enabled event is correlated; legacy readers/goldens remain unchanged; recorded ids reproduce exactly; torn spans, changed links, missing artifacts and unrecorded calls name the exact field.
- **Security:** no prompt/tool/memory content by default, secret/authorization/environment refusal, redaction-failure closure, bounded attributes/queue, no SaaS/DNS/network except explicit loopback OTLP, and no guard authority in this part.
- **Runtime:** fake T4/L4/tall/impossible fits, total-context arithmetic, slots before context, all purposes admitted, bounded pools/prefetch, no nested pools, Drive off the model-ready path, and frozen-shape violations.
- **Evaluation:** fake 100/200/50 ms durations are recovered within the declared test tolerance; fault retries are siblings; infrastructure and missing telemetry never enter success/goodput denominators.
- **Notebook:** ordered unique IDs, AST parsing, null execution counts/no outputs, shared-cell equality, secret handling, real existing-component gate, fake-backed smoke and explicit unrun live state.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_telltale_slo.py tests/test_telltale_context.py \
  tests/test_telltale_telemetry.py tests/test_telltale_integrations.py \
  tests/test_telltale_manifest.py tests/test_telltale_replay.py tests/test_notebook_09.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After part 1 implementation and its pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit, open `notebooks/09_telltale.ipynb`, authenticate only `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive secrets file, and run from the top.
2. Confirm Qwen3-8B Q4_K_M identity/hash, tokenizer/template parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk, and total-context arithmetic. Other models need separate profiles.
3. Review `telltale_slo_v1.yaml` and baseline resolver before outcomes. Approve a complete SLO only deliberately; a missing Whetstone artifact remains an explicit missing input.
4. Inspect every fit attempt/server log and the trace smoke: parentage, retries, policy/tool/memory events, client TTFT, and `NO_CONTENT`. Confirm no trace leaves loopback and disabled golden episodes are unchanged.
5. Disconnect/reconnect and verify exact journal/span resume and no-effect ordinary replay. Treat the smoke as plumbing, never an accuracy, attribution, overhead, or throughput result.
6. Drain/hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, and retain suggested run id `tt1-trace-<gpu>-<shape>[-wc]`, manifests, journals, span records, capacity/parity records, resource samples, and gate summaries. T4/L4 evidence remains pending until the user performs it.

## Acceptance criteria

- A real existing task produces a complete, content-free, replay-linked trace tree with visible errors/retries and no unleased generation.
- SLO, baseline, model, schema, package, and runtime identities are strict and pre-registered; no missing baseline is manufactured.
- Disabled behavior is byte-compatible; replay repeats no external execution, network, persistent memory, or other side effect.
- Both GPUs have a measured legal reference fit or explicit `did_not_fit`; no target or CPU control is reported as a model result.
- The tested implementation and pre-GPU Handoff are automatically committed/pushed and remote-verified. Part 2 may start without waiting for independent T4/L4 review.

## Pitfalls and explicit non-goals

- Do not treat traces as replay truth, compare monotonic timestamps from different processes, put ids/prompt hashes in Prometheus labels, or silently sample away errors.
- Do not infer llama.cpp TTFT histograms, pass vLLM a llama slot id, enable content by default, or call a missing Day 8 adapter a baseline.
- No collector/Jaeger/Prometheus analyzer, guard model, load sweep, tuning result, C++ ring, SLO controller, or final ship decision belongs to this part.
- No generated results, model files, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory, or credentials are committed.
- Phoenix, Langfuse, Grafana/Tempo, OpenLLMetry, NeMo Guardrails, DCGM, RunPod, speculative tools, streaming guards, and anomaly detection are not enabled by this part; later optional work must preserve their license/telemetry/security caveats.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated/user changes and work directly on `main`. Pull only with a clean tree using `git pull --ff-only origin main`.
2. On the exact final tree run phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check`; record counts/skips/results. Remove only generated non-deliverables created by those checks. A red check blocks publication.
3. Exclude generated results, models, adapters, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory, traces and credentials.
4. Stage exact part-owned paths only with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs.
5. Review `git diff --cached`, run `git diff --cached --check`, and commit `Telltale: implement part 1 tracing contract and instrumentation`. Record the implementation SHA.
6. Atomically write `Telltale/Handoff.md` before any GPU run with status `pushed_acceptance_pending` (live review pending, not a block on part 2). Name base/implementation/previous-Handoff commits, branch/remote and UTC time; delivered interfaces/invariants/paths/versions; exact CPU commands/counts/skips/compile/diff results; and explicit pending T4/L4 evidence.
7. Include ordered notebook cells; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler settings; secret-name-only setup, resume, Drive mirroring and cleanup; the user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable local/Drive paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 2's exact setup, first test/cell and acceptance gate.
8. Commit only the Handoff as `Telltale: hand off part 1 for GPU acceptance`, so the implementation SHA is not self-referential. Find its commit with `git log -1 -- Telltale/Handoff.md`.
9. Push both with `git push origin main` and require `git ls-remote origin refs/heads/main` to equal the local Handoff commit. On rejection/authentication/verification failure stop; no force, automatic history resolution or infinite retry.
10. Once remote verification succeeds, part 2 may begin immediately. The user independently reviews GPU outcomes and bugs. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later specific issue is a new task.
