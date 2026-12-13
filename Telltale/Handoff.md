# Telltale Handoff

## Status and commits

- **Current status:** `pushed_acceptance_pending`. CPU verification covers [part 1](01-run-contract-span-model-and-instrumentation.md) and [part 2](02-local-observability-serving-and-analyzer.md). No live GPU run of either model has been performed. Independent fresh T4 and L4 review is pending. [Part 3](03-guard-gateway-policy-and-evaluation.md) can start after remote verification.
- Branch `main`, remote `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`), written 2026-12-13T18:00:41Z UTC.
- Part 1 base `c2b2dcec663421123f4cabd6755a3e8c35ac9274`, implementation `4c269282bfef0a343da2c1cebdc3339f1ba9d858`.
- Part 2 base and previous Handoff `8640c290153ad1a8065a081375b87589a3372fcf`.
- Part 2 implementation `ae07e80af54441058ba545b5f30d0b7d4c3001db`. Identify the separate Handoff with `git log -1 --format=%H -- Telltale/Handoff.md`. Verify it against `git ls-remote origin refs/heads/main`.
- The numbered plans remain the scope reference. No post-GPU Handoff is planned. The user reviews the two GPU runs independently.

## Part 2 delivery

The exact changed paths are available with `git diff --name-only 8640c29 ae07e80af54441058ba545b5f30d0b7d4c3001db`.

- `evaluation/locks/telltale.json` adds archive and executable SHA-256s, sizes, release URLs, commits, guard reservation and separate CPython 3.12 Linux x86-64 wheel resolutions. `evaluation/data/telltale_collector_v1.yaml` and `telltale_metrics_v1.json` pin sampling and metric identities. No project dependency changed.
- Under `src/telltale/`, `backends`, `processes`, `collector`, `environment` and `jaeger` manage the local services, verify the error probe and read Jaeger v3 by known trace ids. `nvml`, `metrics`, `prometheus` and `serving` retain hardware gaps, engine-specific timings, histogram bounds, resets, warm starts and fit failures.
- `critical_path`, `analyzer`, `trace_store`, `parquet` and `waterfall` produce v1 evidence from the checked Part 1 chain. The causal witness charges the union of leaf work on each path. Enclosing spans establish ancestry. Per-category unions may overlap each other. Unexplained wall uses the union across categories. A clock mismatch suppresses the path. Missing samples or a missing Jaeger trace prevent an attribution success. Untimestamped llama.cpp timing totals stay in the request table.
- `eval/observability_gate.py`, `eval/live.py` and `eval/m0.py` own the CPU controls, service session, restore, analyzer smoke and reference runner. The optional manifest block `serving_observability` participates in identity. `integrations/toolsmith.py` collects numeric timings by attempt. `src/whetstone/serving.py` supports explicit base-only launches and loopback OTLP. `src/plumbline/runner.py` commits the summary link and digest in attempt evidence. The queue remains authoritative. The schema, replay and default-off contracts from Part 1 remain in effect.
- `README.md`, `notebooks/09_telltale.ipynb`, `tests/test_notebook_09.py`, the six phase test files below and `tests/fixtures/telltale/observability/matrix.json` cover the new interfaces.

## CPU verification

The implementation tree was materialized from a temporary Git index to exclude unrelated local edits. The repository's existing virtual environment ran the tests with the isolated tree's `src` first on `PYTHONPATH`. Both optional probes were enabled with `TELLTALE_BIN_DIR` and `TELLTALE_OBSERVABILITY_PYTHON`.

```bash
.venv/bin/python -m pytest tests/test_telltale_backends.py tests/test_telltale_metrics.py \
  tests/test_telltale_serving.py tests/test_telltale_trace_store.py tests/test_telltale_analyzer.py \
  tests/test_telltale_live.py tests/test_notebook_09.py
.venv/bin/python -m pytest -n 4 --dist loadfile --basetemp=/tmp/tt2-r
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- Phase suite passed 42 tests with zero skips in 78.39 seconds. Notebook 09 ran all five CPU gates, verified canonical shared cells, and exercised fake serving, the incomplete report and restore. The real loopback services accepted a synthetic linked trace and scraped simulated GPU data. A separate end-to-end check matched all 38 spans of the historical control in Jaeger, detected absent time-aligned metrics, and verified the content hash of 86 normalized Parquet rows. The backend reads instantaneous spans back as 1 ns. The analyzer preserves their original zero duration. A separate temporary six-episode scripted control exercised the M0 runner and restore with a test-only SLO copy. No control is live evidence.
- Full suite on tree `83a0469f0de86aef35dadf7c66f107e2d4819e38` passed 4,067 tests with zero failures and 72 skips in 520.94 seconds. Skips covered unavailable sandbox and cgroup capabilities, AgentDojo, external benchmark interpreters and data caches, and isolated Whetstone model, build and training environments. No Part 2 tests were skipped.
- Compile and whitespace checks passed. No model, output notebook, credentials, raw prompt, database, generated trace, wheel, binary or GPU result is included.
- This machine had pre-existing changes to `README.md` (parallel-test paragraph), `pyproject.toml`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (saved output) and untracked `tmp-windows.ps1`. They were left in place and excluded from publication. The dirty tree was not pulled.

## Fresh T4 and L4 cell order

Use a new session for each GPU. Review the remaining Colab budget first. Run these 26 cells in order. On failure, run the last three cleanup cells even if an earlier probe raised.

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
15. `telltale-live-notes`
16. `telltale-capacity-probe`
17. `telltale-tokenizer-probe`
18. `telltale-observability-provision`
19. `telltale-vllm-capability-probe`
20. `telltale-serving-bringup`
21. `telltale-m0-baseline`
22. `telltale-trace-smoke`
23. `telltale-analyzer-smoke`
24. `telltale-service-stop`
25. `steadyhand-server-stop`
26. `cleanup`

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
5. Run `telltale-service-stop`, `steadyhand-server-stop` and `cleanup` (it drains the background Drive copies), then disconnect/delete the runtime. No keep-alive tricks or public tunnels. No post-GPU Handoff is part of this workflow.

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

## Part 3 entry

Start on `main` after verifying the Part 2 Handoff SHA and reviewing `git status --short --branch --untracked-files=all`. Follow [the guard gateway plan](03-guard-gateway-policy-and-evaluation.md). Start with `tests/test_telltale_guard_types.py` and the strict verdict and chunk coverage types. Insert `telltale-guard-gate` and `telltale-guard-data-gate` after `telltale-backend-gate`. Keep PII and vLLM environments separate. Use authorized local gated data only.

Acceptance requires strict local coverage at each guard point, unchanged Bulkhead authority, no silent safe fallback, paired quality and latency evidence, no-effect replay and unchanged disabled behavior. Run the phase suite, full suite, notebook gates, compile and diff checks before the separate implementation and Handoff commits. M9, hosted services, optional backends, streaming guards and production DCGM remain outside Part 2.
