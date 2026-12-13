# Part 2 — Local observability, serving bring-up, and analyzer

**Track and source:** [Telltale, Agent Track Day 9 of 10](https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/), including its architecture diagram, backend/license table, serving caveats, and M1/M3 requirements.
**Milestone / effort:** brief M1 (1 day) plus M3 (1.5 days), and completion of M0's live baseline after the actual serving input exists: two locally managed model/observability stacks, health/memory/trace checks, Jaeger-to-Parquet export, critical path, and a 50-task attribution target to test—not a result.
**Package / component:** `src/telltale/{backends,serving,metrics,nvml,analyzer}.py` and `src/telltale/eval/`, with additive serving hooks in existing clients.
**Depends on:** [part 1](01-run-contract-span-model-and-instrumentation.md): SLO/model/manifest identities, OTel instrumentation, W3C propagation, shared runtime, and replay contract.
**Concrete outputs:** hash-checked static OTel Collector/Jaeger/Prometheus binaries, measured vLLM/llama.cpp fit and health evidence, NVML samples, normalized trace store, critical-path/category analysis, static waterfall, and retained M0/M1/M3 records.

## Outcome and scope

Run every observability component locally without Docker or a hosted trace/metrics service. Join the part 1 spans to serving metrics and GPU telemetry, then explain where whole-task time goes. The implementation supports both Colab T4 and L4 through detected capabilities and measured starts. It does not assume that an L4 memory estimate is a measurement, that a trace backend's configuration proves egress containment, or that vLLM and llama.cpp expose equivalent telemetry.

```text
Python OTel SDK -> loopback OTLP -> otelcol-contrib (redaction + bounded tail sampling)
  -> Jaeger v2 / Badger -> normalized SQLite + Parquet -> Analyzer -> HTML/CSV/JSON
vLLM /metrics + llama.cpp /metrics/timings + NVML -> Prometheus/local samples
  -> same run/time-window identities -> Analyzer
```

The core final choice remains Jaeger/Prometheus (Apache-2.0). Phoenix ELv2, Langfuse MIT-plus-EE, and Grafana/Tempo AGPL are not core backends. Their brief-listed telemetry defaults and customer-license concerns remain documented exclusions; no optional backend silently enables phone-home telemetry.

## What already exists

- Part 1's `telltale.semconv`, `telemetry`, `recording`, `manifest`, `profiles`, `runtime`, `replay`, and baseline resolver are the only span/run contracts.
- `src/toolsmith/backends/llama_cpp_server.py`: `LlamaCppServer` owns process groups, bounded health checks, logs, and cleanup; `LlamaCppClient` exposes response timings and `/slots` support through the existing serving path.
- `src/whetstone/serving.py`: `VllmCompletionClient`, `VllmServer`, `vllm_argv`, `vllm_environment`, exact model aliases and optional startup LoRA modules. Extend these with optional, default-preserving serving arguments rather than building an unrelated lifecycle.
- `src/whetstone/eval/vllm_broker.py`: `VllmAdmission` and `VllmBroker` bound vLLM requests without llama.cpp slot ids. Its work-conserving policy is not relabeled cache-pinned.
- `src/toolsmith/provision.py`, `background.py`, `artifacts.py`, `drive.py`: shared model/build caches, named background work, atomic copies and Drive flushing.
- `src/tidemark/runtime.py`: `HardwareEnvelope`, `ResourceBudget`, `ResourceSampler`, `GpuSampler`, `classify_sample`, and `summarize_utilization`; existing nvidia-smi telemetry remains useful for llama.cpp and is not duplicated under another name.
- `src/tidemark/eval/serving.py` and `src/waypoint/runtime.py`: model-derived KV arithmetic, measured fit, slot shedding, capacity evidence, shared pools, Drive lag and frozen scheduler records.
- `src/plumbline/types.py`, `runner.py`, `queue.py`: `LinkedRecord`/`ArtifactRef`, exact commit identity, `attempts.evidence_json`, local SQLite queue and consistent backups. Telltale exports are linked before commit; no post-commit edit or second queue is authoritative.
- `src/plumbline/stats.py`: percentiles over retained samples and cluster bootstrap primitives; no averaging of window p95s.
- `src/bulkhead/probe.py`, `backends/`, `egress.py`, `proxy.py`: actual sandbox/egress capability probes and policy enforcement. A backend that cannot contain the service topology is reported `unsupported`, not called an egress proof.
- `tests/fixtures/steadyhand_episodes/`, `bulkhead_episodes/` and existing eval support: real golden event structure and fault/sandbox records for analyzer controls.
- `notebooks/02_steadyhand.ipynb`: canonical provisioning, `stop_steadyhand_runtime`, server stop and cleanup. Telltale extends the same lifecycle and leaves those shared cells byte-identical.

No OTel SDK, NVML Python wrapper, PyArrow, Jaeger, Prometheus, collector, or vLLM dependency is silently added to `pyproject.toml`. The notebook provisions the pinned live environment explicitly; local tests use fakes and existing dependencies.

## What this part adds

```text
src/telltale/backends.py                       # hash-checked static assets and local service descriptors
src/telltale/processes.py                      # bounded multi-process lifecycle, logs, health and cleanup
src/telltale/collector.py                      # validated collector redaction/tail-sampling configuration
src/telltale/jaeger.py                         # versioned query/export adapter and pagination
src/telltale/prometheus.py                     # text parser, query_range, counters and histogram evidence
src/telltale/nvml.py                           # 10–20 Hz candidate NVML sampler and local /metrics endpoint
src/telltale/metrics.py                        # explicit vLLM and llama.cpp metric/timing adapters
src/telltale/serving.py                        # explicit vLLM/llama fit, two-engine memory probes, server identities
src/telltale/trace_store.py                    # normalized local SQLite and Parquet exports
src/telltale/analyzer.py                       # span DAG, clocks, categories, unexplained time and SLO joins
src/telltale/critical_path.py                  # overlap-aware longest-path and interval-union algorithms
src/telltale/waterfall.py                      # escaped, self-contained static HTML/CSV; no remote assets
src/telltale/eval/observability_gate.py         # fake backends, metrics, NVML and golden analyzer controls
src/telltale/eval/m0.py                        # actual M0 baseline execution and record-derived summary
src/telltale/eval/live.py                      # phase map, evidence barriers, Drive restore and mirror checks
src/whetstone/serving.py                         # optional non-LoRA/extra serving args; defaults unchanged
src/toolsmith/backends/                         # optional W3C propagation and metrics flags, absent by default
src/plumbline/runner.py                          # optional pre-commit Telltale evidence hook
evaluation/data/telltale_collector_v1.yaml      # reviewed JSON-subset YAML or validated pinned YAML subset
evaluation/data/telltale_metrics_v1.json        # allowed metrics, units, scope and low-cardinality labels
evaluation/locks/telltale.json                 # add exact binary/source/package/config hashes
tests/fixtures/telltale/observability/          # fake OTLP/Jaeger/Prometheus/NVML and overlapping spans
tests/test_telltale_backends.py
tests/test_telltale_metrics.py
tests/test_telltale_serving.py
tests/test_telltale_trace_store.py
tests/test_telltale_analyzer.py
tests/test_telltale_live.py
tests/test_notebook_09.py
notebooks/09_telltale.ipynb
Telltale/Handoff.md
README.md
results/telltale/                               # generated, gitignored; never a source of invented evidence
```

## Inspected and pinned upstream interfaces

The additive lock records full commits, source hashes, release URLs, artifact sizes/digests, licenses, Python requirements, and exact environment resolutions. The following were inspected during planning; they are external identities and design facts, not local execution results.

| Component | Inspected pin and interface | Required behavior |
|---|---|---|
| OTel Python | `opentelemetry-api/sdk/exporter-otlp==1.46.1`, source tag commit `3838fe8af0d5e4a557df9db8f07f489b2f143926`; semantic-conventions `0.67b1` | `TracerProvider`, `BatchSpanProcessor`, `OTLPSpanExporter`, and W3C propagator signatures are locked; API/SDK wheel SHA-256s `d1250d198381c8e55dc42239e073a9c413cd4149281419971ab766f9e8e2e4b5` and `39a60b871ead2d8679c355e1e03c03ad95a4815c36b7f6d62c9d7bcc2a72a80b`; gRPC exporter wheel `3a55e38bf05e1cb8dc90279e92ad4f38d16f5b2cfc664896cce3c330879c5385` |
| GenAI semconv | repository commit `203e363943bd35b0f1d32cc9ba8bc17bb64b181d`; spans/agent-spans/metrics SHA-256 `a7ffc56d2ddd99eafc6534ffb8a0496c1e49f1f7cfcdffa7319decab9bda1087`, `beb99f6adcae4294c4f177cb659cd5dc70e8ddf4fa5d5708ffeafa1cc905b7e4`, `f14f38aafcd2e870ea3ecb98f573ad7c768707c511744678d9a9cce20056b3ca` | All are Development status. `NO_CONTENT` is the default for `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`; invalid values fall back to no content |
| vLLM | existing `vllm==0.34.0`, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, Python `>=3.11,<3.15`, Torch 2.14.0 | `vllm/tracing/otel.py` SHA-256 `481f62779faa29b87a5b7a1f003a90b94eec81d84fbe6fd8e4e2e843297149bf` extracts W3C headers and configures a batch OTLP exporter; `vllm/tracing/utils.py` SHA-256 `889bce0fdf8e6a13380b32a58ce133401d80623f463b88c37b54a1e504d12fc4` allowlists `traceparent`/`tracestate` |
| Jaeger | v2.23.0, commit `d723f91447f29a345c288f37eb8d1ce7807bc0be`; Linux amd64 tar SHA-256 `4b7bd152ed31d2205e4e73b873d289c61cd3fabaecc86443070143448d40b753` | Static binary, OTLP gRPC/HTTP, UI/query on loopback, Badger directories on local SSD. Inspected `config-badger.yaml` SHA-256 `61730a3cdf44257a8dd8a362454ba520f78bfa8d5e6449749c0fb4d046506a89` uses `directories.keys/values`, not an invented key |
| Prometheus | v3.16.0, peeled commit `e2e28adeee2c5883d000fc82aca6008cfbf7e96d`; Linux amd64 tar SHA-256 `68727009472a2c02e1ff7f062fd5b3e637285bffc8fc2d340c76fb449d6e0f34` | Static binary, loopback scrape targets and `/api/v1/query_range`; admin/snapshot features are enabled only when explicitly configured |
| OTel Collector contrib | v0.165.0, peeled commit `b9425f263115f328bc3bd4e65b825101b499f144`; Linux amd64 tar SHA-256 `bd6e73d94bf3359ad6fac25529a8ee308adb9b0b8a0e8af034ed3891fbe5aa33` | Contrib distribution, not the reduced OTLP-only build; receivers, redaction, bounded tail sampling, batch and OTLP export are probe-checked |
| NVML | `nvidia-ml-py==13.615.71`, wheel SHA-256 `959bf4adf6fe1308e4bd739e722236b0d1ec8392e2cefad33ff70c311380b9b6` | Inspected `nvmlInit`, utilization, memory, power, clocks, temperature and throttle-reason calls; unsupported functions/fields become null with a reason |
| Parquet | `pyarrow==23.0.1`, Python >=3.10; CPython 3.12 manylinux x86_64 wheel SHA-256 `813d99f31275919c383aab17f0f455a04f5a429c261cc411b1e9a8f5e4aaaa05` | `Table.from_pylist` and `parquet.write_table` run in the isolated observability environment; export verifies row counts and a read-back hash |

The vLLM environment remains separate from Whetstone training and GuideLLM where their Hub requirements conflict. It uses the existing vLLM 0.34.0 pin, not the newer package merely because it is available. Exact transitive wheels and hashes are resolved into `evaluation/locks/telltale.json`; an unresolved or mismatched environment is `unsupported:environment_mismatch`, never upgraded implicitly.

## Detailed interfaces, data structures, configuration, and invariants

### Local process and backend contract

`ServiceSpec` contains `name`, exact executable/content hash, fixed argv, loopback host/port, health path and expected payload, minimal environment, local data/log paths, process-group identity, startup/shutdown deadlines, and required capabilities. `ServiceSupervisor` reuses existing process-group and health semantics, refuses to kill an unknown listener, starts each service once, drains bounded logs, and stops in reverse dependency order. API keys travel only through the existing secret-safe environment mechanism, never argv, spans, logs, or manifests.

Default loopback ports are candidates, not proof of availability: collector OTLP 4317/4318, Jaeger 16686, Prometheus 9090, agent vLLM 8000, guard vLLM 8001, and NVML metrics on a separately allocated loopback port. `free_port` or an equivalent checked bind chooses alternatives. Colab's `serve_kernel_port_as_window`/`serve_kernel_port_as_iframe` may expose UIs only through the user's browser session; no public tunnel is permitted.

The collector redacts before storage/export with an allowlist of attribute keys and bounded values. Tail sampling keeps all error, slow, and guard-block traces and a declared 10% of the remainder, with bounded `decision_wait`, trace capacity, and expected traffic. Head and tail probabilities are reported separately; their product is not claimed without measuring accepted traces. Full queues/export errors generate `telemetry_dropped`/`telemetry_degraded` records and make coverage incomplete.

### Serving profiles and measured two-process fit

Part 1's primary llama.cpp Qwen3-8B Q4_K_M reference remains unchanged. The brief's vLLM arms use separate `ServingProfile` records:

- `qwen3-8b-fp8`: `Qwen/Qwen3-8B-FP8` at `220b46e3b2180893580a4454f21f22d3ebb187d3`; config SHA-256 `79e454d6cc36c41ab0e9418c8f78a033afa9ac88e5a58d67c1471de315c8d29a`; two weight SHA-256s `83bb444edc7d4a1ed91ab67ad19620e2ed74724cdd62ede330fcaa7748c64404` and `c59d27856ca358b24770802ea52f1785258830f61ff3ac72a4b3896fad648f9b`; dynamic FP8 W8A8. The pinned hardware table marks Turing unsupported and Ada supported, but the actual startup/kernel log is decisive.
- `qwen3-8b-awq`: existing `Qwen/Qwen3-8B-AWQ` at `4da05a8edb55c6046cce958586c33b61da07bb79` and all hashes in Plumbline's lock; W4A16/fp16, never described as Q4_K_M.
- `qwen3-4b-instruct-2507-fp8`: `Qwen/Qwen3-4B-Instruct-2507-FP8` at `8591804019c8b22094c3b5b4454e0edc05dffc98`; config SHA-256 `46c086c1975c333a0c1423371a711d9927179c01b54a7b7c308a8e90ac9030ee`; weight SHA-256 `b6154d74332140fd6dfbfbe70bbb3650dd6955861132bd59dda6789e6322b485`. A Whetstone LoRA is a separate artifact/profile and requires the retained artifact manifest.

Qwen3Guard's separate part 3 process is reserved in the fit plan. Its actual 0.6B pin has 28 layers, eight KV heads, head dimension 128, 32,768 positions, and a 1,503,300,328-byte weight file. The optional EAGLE head inspected in part 4 is 2,044,116,968 bytes; the brief's smaller estimate is not used for fitting. No ~7–9 GB free-KV estimate is treated as observed.

`VllmFit` derives per-request context, request slots, KV bytes, weights, guard/EAGLE allocations, runtime overhead, local disk and host RAM from the actual profiles and free resources. It probes candidate memory fractions and startup order, records actual free VRAM after warmup/CUDA graph capture, checks for W8A8-to-W8A16 fallback and unsupported kernels, and reduces agent slots before context. A co-host that cannot start safely is `did_not_fit` or `unsupported:<capability>` with both logs; no fraction from the brief is accepted by default. A separate guard-on-llama.cpp GGUF or CPU profile needs its own pins/probes and is never claimed already available.

### Metrics and clock semantics

`MetricSpec` pins name, type, unit, engine, labels, and interpretation. vLLM 0.34.0 supports `/metrics`, TTFT, request queue/prefill/decode, KV use, prefix counters, request-level TPOT, inter-output latency, spec-decode counters, and `vllm:num_requests_waiting`. The adapter does not confuse `vllm:inter_token_latency_seconds` with `vllm:request_time_per_output_token_seconds`, especially under speculative decoding. Prefix hit rate is a counter-ratio over a declared window, with zero query windows null. Counter resets are new server segments; negative deltas are invalid evidence.

llama.cpp uses client-side buffered-stream TTFT and sanitized response `timings` (`cache_n`, prompt/predicted timings and rates) plus only the metrics actually exposed by the pinned `--metrics` endpoint. There is no fabricated llama.cpp TTFT histogram or cross-engine comparison of unlike metrics. Server TTFT starts at the engine's documented arrival point; client TTFT also includes HTTP, shim, guard waits and queueing. Both are retained and their difference is decomposed, not silently reconciled.

OTel wall timestamps support cross-process ordering; monotonic durations remain process-local. `ClockEvidence` records host, boot, process, wall/monotonic calibration, sampling interval, skew and uncertainty. On one VM the analyzer checks for clock reversal and excessive skew; across hosts it requires actual synchronization evidence. Unaligned spans produce `clock_unaligned`, not a precise-looking critical path.

NVML samples at a declared 10–20 Hz candidate, bounded by actual read latency and queue capacity, include SM utilization, memory, power, clocks, temperature and throttle reasons. It exposes a loopback scrape endpoint directly; no nonexistent textfile collector is assumed. `dcgm-exporter` is a RunPod/production option only and is `unsupported:colab_dcgm_unverified` on Colab until separately proven. NVML failure leaves null fields and a gap, never zero utilization.

### Trace store, critical path, and evidence outputs

`TraceStore` writes local-first normalized SQLite with strict tables for spans, links, events, resources, metric windows and run joins. Parquet is an export, not the replay authority. Every row names its source file hash, trace/span ids, run/manifest identity and schema version. Duplicate span ids, dangling references, cycles, negative durations, over-limit attributes and changed hashes are rejected with the exact JSON Pointer/field. Export is bounded by queued chunks and actual byte ceilings, runs on the shared CPU/I/O pools, and is mirrored object-first/manifest-last with size/SHA verification.

`CriticalPath` builds a DAG from parent and causal links, rejects cycles, computes a longest duration-weighted path through overlapping work, and reports its ordered span witness. Category budgets use interval unions so parallel children are not double counted. Categories are `prefill`, `decode`, `vllm_queue`, `tool`, `guard`, `policy`, `agent_overhead`, and `unexplained`; later engine-specific categories must be declared, not folded into a zero. Root intervals minus explained union yield `unexplained_ns`, with clock/drop/uncertainty flags. Missing spans or metric windows yield `incomplete`, not a successful ≥95% attribution claim.

`AnalyzerResult` v1 contains task wall, step TTFT/TPOT/ITL, queue/prefill/decode, guard/policy/tool cost, category durations and fractions, critical path, attributed fraction, SLO attainment and goodput inputs, plus all excluded ids/reasons. The 50-task ≤5% unexplained and server/analyzer TTFT-within-10% figures are targets. Prometheus histograms provide bucket-bounds/error evidence; they are not treated as exact per-request observations or averaged p95s.

`waterfall.py` emits a self-contained static HTML waterfall and a where-time-goes chart from records only. All text is escaped, embedded JSON is script-break safe, no external JS/CSS/font is fetched, and CSV cells that could become formulas are neutralized. Reports retain negative, missing, unsupported and did-not-fit cells.

## Integration, journal, checkpoint, replay, and compatibility

The part 1 manifest gains a `serving_observability` block pinning collector/backend configs and hashes, vLLM/llama capabilities, model/artifact identities, scrape/sample intervals, metric schema, local/Drive slugs and complete runtime. Reopening names the first changed semantic field. Volatile samples and timestamps never change semantic identity.

Checkpoints name completed trace/metric export ranges and their local hashes. Jaeger Badger and Prometheus TSDB may be copied only at a quiet, consistent boundary; ordinary resume prefers verified normalized SQLite/Parquet/JSONL exports over a mutable live backend. A torn export is incomplete and never counted. Drive copies are asynchronous and cannot block a model-ready worker; a run is durable only after all required copies verify.

Ordinary replay reads normalized traces and linked metrics read-only, re-derives critical paths/category budgets/verdicts, and serves part 1 recorded contexts/model/tool/memory results. It starts no service, opens no socket, exports no OTLP, executes no external tool, writes no persistent memory/artifact and performs no Drive copy. Disabled Telltale leaves all existing service arguments, request bodies, journals, manifests, ids and reports unchanged. Live server load is a separate opt-in phase, never ordinary replay.

Plumbline integration uses a default-off evidence hook on `EpisodeRunner` to add `LinkedRecord`s and a redacted `telltale` evidence summary before `queue.commit`. Existing `attempts.evidence_json` and the artifact index therefore carry the committed summary without a queue-schema replacement. The hook cannot mutate an already committed record. CPU-control evidence never satisfies a live report barrier.

## Maximum useful CPU/GPU utilization

One `TelltaleRuntime` composes the part 1 phase runtime: one Plumbline/Tidemark model-slot semaphore for llama.cpp agent/compactor/judge/other purposes, and explicit bounded `VllmAdmission` per vLLM engine at measured request capacity. Guard and observability work cannot overcommit the selected engine. Bounded episode workers run tools/preparation without a model lease; analysis/export uses the one shared bounded CPU process pool and bounded I/O threads, never nested/per-episode pools. NVML and collector queues are bounded, prefetch is item/RAM bounded, and CPU classifiers/embeddings are single-instance/batched with capped Torch/tokenizer/BLAS threads.

Use `toolsmith.hardware`, actual total/free VRAM/RAM/vCPU/disk/compute capability, model configuration/KV requirements, pinned llama.cpp/vLLM capabilities and measured probes. T4 2×16K and L4 4×16K are starting candidates only; tall tries 32K with fewer slots. Always preserve per-slot context when reducing slots and record `total_context = per_slot_context * total_slots`. Impossible configurations are `did_not_fit`; no required task is silently truncated, and a reduced-context/memory pipeline is separately labeled. Qwen3.5-9B or other models need separate explicit profiles and probes.

Provisioning, CPU gates, trace source checks, indexing, tools and completed-phase report generation overlap only when independent; fitting and paired timing windows are quiet. Active state is local SSD, Drive copies are asynchronous, required work precedes prefetch, and backpressure plus arrival aging prevent starvation. A bounded unscored autotune measures completed correct replay-clean tasks per whole-candidate minute before a scored configuration is frozen. Model/KV/cache/slot/batch/thread/worker/scheduler/prefetch settings never change during a paired timing comparison. Cache-pinned and `work_conserving` cohorts remain separate.

Record CPU, allocated CPU, GPU, RAM, VRAM, disk, model/CPU/I/O/export queues, slot occupancy/migration/eviction and Drive lag. Model-ready occupancy is measured only when model work is ready, and allocated-CPU utilization only during CPU-ready windows; ready-but-idle, correct tasks/minute and whole-phase wall time are separate. The 95% median slot-occupancy and 85% allocated-CPU figures are tuning targets only; no artificial busy loop or filler request is created to meet them.

## Notebook cells owned by this part

1. Add `telltale-analyzer-gate` and `telltale-backend-gate` after `telltale-trace-gate`: fake OTLP/Jaeger/Prometheus/NVML, golden overlap/clock/tamper checks, export/read-back and no-effect replay.
2. After part 1's capacity/tokenizer cells, insert `telltale-observability-provision`, `telltale-vllm-capability-probe`, `telltale-serving-bringup`, `telltale-m0-baseline`, and `telltale-analyzer-smoke` before later guard/tuning cells.
3. Provisioning verifies exact assets and installs only locked environments. Capability probes decide FP8/AWQ/LoRA support and two-engine fit from actual hardware/logs; T4 FP8 is an explicit unsupported candidate if confirmed, not a reason to hide T4 coverage.
4. `telltale-m0-baseline` requires the approved complete SLO and actual selected baseline/artifact input. It records baseline numbers only from a live run; a missing Whetstone adapter remains `not_run`.
5. `telltale-analyzer-smoke` exports a real task, compares client/server timing scopes, and emits a record-derived waterfall. It does not claim the 50-task or 10% target.
6. Add `telltale-service-stop` immediately before canonical `steadyhand-server-stop` and `cleanup`; it stops collector/Jaeger/Prometheus/NVML and every Telltale vLLM process even after a failed cell. Extend `tests/test_notebook_09.py` with fake-backed services, unsupported/OOM fits, resume and no-live-report barriers. Canonical shared cells themselves remain byte-identical.

## Ordered implementation tasks

1. Implement lock expansion, static asset verification, service descriptors/supervision, minimal offline environments and capability probes.
2. Implement collector/Jaeger/Prometheus configuration, local storage, health checks and clean stop; prove one synthetic OTLP trace before model work.
3. Implement explicit vLLM/llama fit and serving adapters, including two-engine memory, fallback-log detection and per-engine request admission.
4. Implement NVML and metric adapters, clock evidence, Jaeger export, normalized SQLite/Parquet and Drive checkpoints.
5. Implement the overlap-aware analyzer, SLO/goodput evidence, static waterfall and Plumbline evidence hook.
6. Add real CPU/fake-backend gates, M0 runner, notebook cells and fake live-wiring tests.
7. Run exact final-tree checks and follow implementation-only publication. Planning alone never publishes.

## Tests

- **Unit:** asset/hash refusal, service argv/environment redaction, metric names/types/units, counter resets, zero prefix queries, TPOT versus ITL, W3C server extraction, NVML nulls and histogram uncertainty.
- **Integration:** fake collector-to-Jaeger tree, Prometheus range join, vLLM/llama profile construction, health/deadline/cleanup, two-process OOM/unsupported logs, Parquet/SQLite round trip and exact artifact links.
- **Analyzer:** golden five-step known durations; parallel DAG overlap and fan-in links; cycle/dangling/negative intervals; clock skew; missing spans; category union and longest-path witness; no averaged percentiles.
- **Replay/security:** no-effect replay, no remote backend/tunnel/content/secret, redaction-before-storage, collector queue bounds, malformed Jaeger/Prometheus/NVML input and safe HTML/CSV output.
- **Runtime/evaluation:** fake T4/L4/tall/impossible fits, slots before context, all purposes bounded, ready-window telemetry, exact M0 denominator, missing adapter/SLO barriers and no CPU result labeled live.
- **Notebook:** exact order, AST/no outputs/shared cells/secrets, real CPU gates, fake live paths, Drive restore and report refusal without evidence.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_telltale_backends.py tests/test_telltale_metrics.py \
  tests/test_telltale_serving.py tests/test_telltale_trace_store.py tests/test_telltale_analyzer.py \
  tests/test_telltale_live.py tests/test_notebook_09.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Environment-gated integration tests use explicitly prepared `TELLTALE_VLLM_PYTHON`, `TELLTALE_OBSERVABILITY_PYTHON`, local model/cache roots and static binaries from the lock. A missing path skips the optional host probe and is recorded as a skip; the notebook's live acceptance is not replaced by a fake.

## Required live verification (user-run only)

After part 2 implementation and its pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit and run `notebooks/09_telltale.ipynb` from the top with secret-name-only `HF_TOKEN`/`LOCAL_KEY`. Check actual resources and the user's remaining Colab budget; no unit rate or runtime is assumed.
2. Verify every static asset/package/model hash, exact environment, loopback listener and disabled vendor telemetry. Run a local egress probe where supported; otherwise retain `unverified:host_egress`, not a containment claim. Do not install Docker or expose a public UI tunnel.
3. Review `telltale-vllm-capability-probe`: FP8/AWQ kernel support, any W8A16 fallback, compute capability, model context/KV, guard/EAGLE reservations, actual memory after warmup, every fit attempt and all server logs. The brief's ±2 GB memory-plan criterion is a target to inspect, not prewritten evidence.
4. Confirm collector redaction/tail rules, a test trace in Jaeger, Prometheus scrapes, NVML fields and clean health/stop behavior. Review dropped/degraded telemetry and effective sampling rather than assuming 100% coverage.
5. Review M0 only with the approved SLO and actual baseline artifact/config. Inspect raw task/seed/mode/trial coverage, correctness, whole-phase wall time and goodput numerator/denominator. Missing Day 8 evidence stays `not_run`.
6. Run the analyzer smoke and inspect its span DAG, client/server TTFT scope, queue/prefill/decode split, critical path and unexplained intervals. The 50-task ≤5% and 10% cross-check targets await their actual runs.
7. Disconnect/reconnect, restore normalized exports from Drive and verify exact resume/no-effect replay. Drain/hash-check mirrors, stop all Telltale services and the shared server, run cleanup, and retain `tt2-m0-<gpu>-<shape>[-wc]`, `tt2-bringup-<gpu>`, manifests, journals, spans, SQLite/Parquet exports, metrics/resource samples, server/backend logs and HTML/CSV/JSON reports.

## Acceptance criteria

- Static, hash-verified local backends start, serve one linked trace/metric/GPU dataset and stop cleanly on each supported runtime; unsupported capabilities and failed fits remain visible.
- vLLM and llama.cpp telemetry keep their actual semantics, and the analyzer produces an overlap-aware, clock-qualified, record-derived explanation rather than summed nested durations.
- M0 is measured only from a real declared baseline; no memory, timing, coverage or target number is fabricated.
- Ordinary replay has no external effects; disabled legacy behavior and Plumbline identities are unchanged.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed, pushed and remote-verified. Part 3 may begin immediately without GPU acceptance.

## Pitfalls and explicit non-goals

- Do not confuse client/server TTFT, TPOT/ITL, per-request/total context, cache-pinned/work-conserving runs, or model-name identity with measured kernel support.
- Do not co-host by an unvalidated memory fraction, infer no-egress from a configuration string, average p95s, count duplicate/overlapping spans twice, or hide missing telemetry as zero.
- No guard verdict, tuning win, repeatability result, final shipment gate, Grafana/Tempo/Phoenix/Langfuse deployment, DCGM-on-Colab claim, hosted observability, or RunPod result belongs to this part.
- No generated traces/results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes, work on `main`, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw prompts/memory/traces/credentials. Stage exact part-owned paths with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs.
4. Review `git diff --cached`, run `git diff --cached --check`, commit `Telltale: implement part 2 observability and analyzer`, and record the implementation SHA.
5. Write `Telltale/Handoff.md` before the GPU run with status `pushed_acceptance_pending`, preserving earlier SHAs/scope. Name base/implementation/previous-Handoff commits, branch/remote/UTC, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell IDs; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler/backend settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded optional work; and part 3's exact setup, first test/cell and acceptance gate.
7. Commit only the Handoff as `Telltale: hand off part 2 for GPU acceptance`, so implementation and Handoff SHAs are distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution or infinite retry.
9. Once remote-verified, part 3 may begin immediately. `pushed_acceptance_pending` means live review is pending, not an implementation block.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later specific issue is a new task.
