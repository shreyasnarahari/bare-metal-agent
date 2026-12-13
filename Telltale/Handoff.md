# Telltale Handoff

Canonical session state for Telltale. The five numbered documents are the implementation plan; this file is operational state, not a sixth plan part. Read it with Git status, recent history, the linked plans and the [source brief](https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/) before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. Part 1 ([run contract, span model and instrumentation](01-run-contract-span-model-and-instrumentation.md)) is implemented and verified on CPU, committed and pushed; its independent T4/L4 review is pending with the user and does not block part 2.
- **Current phase:** part 1 delivered; **next unfinished implementation part:** [part 2, local observability, serving bring-up and analyzer](02-local-observability-serving-and-analyzer.md).
- **Base commit:** `c2b2dcec663421123f4cabd6755a3e8c35ac9274` (`Whetstone: hand off part 6 for GPU acceptance`). Local `main` and `origin/main` matched this SHA when part 1 began.
- **Telltale part 1 implementation commit:** `4c269282bfef0a343da2c1cebdc3339f1ba9d858` (`Telltale: implement part 1 tracing contract and instrumentation`). It also commits the five plan documents and the notebook/test scaffold the planning session left uncommitted.
- **Previous Telltale Handoff commit:** none. The planning-time Handoff (`planning_only_uncommitted`) was never committed; this Handoff replaces it and is committed separately as `Telltale: hand off part 1 for GPU acceptance` (find it with `git log -1 -- Telltale/Handoff.md`), so the implementation SHA above is not self-referential.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; do not create a feature branch.
- **Written (UTC):** 2026-12-13T17:01:11Z.
- **Live evidence:** none. No live GPU run was performed and no live metrics are claimed. T4/L4 evidence for part 1 is pending. No task quality, attribution, tracing overhead, guard quality/latency, throughput, goodput, utilization, runtime or cost result exists. The SLO is unapproved and no Telltale baseline has run.

`Whetstone/Handoff.md` and every earlier project Handoff remain the canonical records for their projects; this file does not replace or reinterpret them.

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

## Verification on the exact final tree

Commands (results recorded only after they ran):

```bash
.venv/bin/python -m pytest tests/test_telltale_slo.py tests/test_telltale_context.py \
  tests/test_telltale_telemetry.py tests/test_telltale_integrations.py \
  tests/test_telltale_manifest.py tests/test_telltale_replay.py tests/test_notebook_09.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

- **Phase tests:** **130 passed, 0 failed, 0 skipped** (22 s): SLO 29, context 24, telemetry 14, integrations 14, manifest/runtime 25, replay 9, notebook 15 (including the real CPU, contract and trace gates and the fake-backed capacity/tokenizer/trace-smoke wiring).
- **Full suite (serial):** **4042 passed, 68 skipped, 2 failed** in 1747.30 s (29 min 7 s; run 2026-12-13T16:27:19Z–16:56:33Z). The two failures are not Telltale's: (1) the pre-existing `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused by the unrelated working-tree notebook 03 cell with `execution_count == 1`; (2) the timing-sensitive `tests/test_tidemark_memory_backup.py::test_a_failed_mirror_is_durability_lag_never_a_claimed_checkpoint`, whose background snapshot timers (`min_interval_s=0`) coalesce differently under the long serial load; it imports no module Telltale changed and passed 6/6 when re-run alone and 3/3 as a whole file (11 passed each), as the README's re-run guidance prescribes. The 68 skips are the existing environment-gated tests (Bulkhead integration/cgroup/AgentDojo; pinned BFCL, tau2, MARBLE, MAST, TextCraft, TravelPlanner, WorfBench and M8 interpreters; isolated vLLM/llama.cpp/training environments). A pre-change baseline (`-n 4 --dist loadfile`) had 3922 passed, 68 skipped, the same notebook 03 failure, and two notebook 09 planning-status failures caused by `src/telltale/` appearing while that run was in progress.
- **Notebook CPU gates:** every `tests/test_notebook_0[1-9].py` gate runs inside the full suite above. `telltale-contract-gate` (11 checks) and `telltale-trace-gate` (12 checks) pass; the trace gate recovers the 100/200/50 ms tool intervals exactly on the manual clock (declared tolerance 0 ms), a 910 ms root with attributed fraction 1.0, 14 model-internal spans served from the record in replay, and zero effects. These are control-plane checks, never model results.
- **Compile / diff:** `.venv/bin/python -m compileall -q src tests` passed; `git diff --check` passed; new files have no trailing whitespace and end with one newline.
- **Live verification:** none.

## Notebook and fresh-session cell order

`notebooks/09_telltale.ipynb` now has 18 cells. Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte.

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `telltale-plan`
7. `telltale-runtime-notes`
8. `telltale-settings` (`TELLTALE_PHASE` `qwen3/wide|tall`, `TELLTALE_AFFINITY` `pinned|work_conserving`, `TELLTALE_SMOKE_TASK` default `wp_fan_largest_note_01`, `TELLTALE_RUN_ID` default `tt1-trace-<gpu>-<shape>[-wc]`, `TELLTALE_LOCAL` default `/content/telltale`)
9. `steadyhand-runtime` (shared; starts background provisioning)
10. `telltale-cpu-gate` (existing components only; imports no Telltale module; status `part_1_implemented`)
11. `telltale-contract-gate` (CPU)
12. `telltale-trace-gate` (CPU)
13. `telltale-live-notes`
14. `telltale-capacity-probe` (live; defines `stop_steadyhand_runtime`)
15. `telltale-tokenizer-probe` (live)
16. `telltale-trace-smoke` (live plumbing only)
17. `steadyhand-server-stop` (shared)
18. `cleanup` (shared, last)

Part 2 adds `telltale-analyzer-gate` and `telltale-backend-gate` after `telltale-trace-gate`, its live observability/vLLM/M0/analyzer cells in the order its plan specifies, and `telltale-service-stop` immediately before the shared server stop and cleanup.

## Model, capacity, scheduler, and external settings to carry forward

- **Primary reference:** profile `qwen3-8b-q4km`: `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf` @ `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, tokenizer `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, llama.cpp `b5401` through the shared `STEADYHAND_MODELS['qwen3']` provisioning. The tokenizer probe uses thinking off (the grammar path) and tokenizer/server parity.
- **vLLM profiles (part 2 fits them):** `qwen3-8b-fp8` @ `220b46e3b2180893580a4454f21f22d3ebb187d3`, `qwen3-8b-awq` @ `4da05a8edb55c6046cce958586c33b61da07bb79` (Plumbline's lock), `qwen3-4b-instruct-2507-fp8` @ `8591804019c8b22094c3b5b4454e0edc05dffc98`, and `qwen3-4b-fp8-whetstone-lora`, which exists only with an actual verified Whetstone artifact. Cross-engine and cross-quantization timing pairs are refused (`profiles.timing_comparable`); Qwen3.5-9B and other models need new explicit profiles.
- **Capacity:** `runtime.reference_capacity` (Whetstone's `base8b` pins through Waypoint's capacity gate). Fake envelopes give T4 wide 2×16K, T4 tall 1×32K, L4 wide 4×16K, L4 tall 2×32K; tight/no-VRAM envelopes are `did_not_fit`. These are starting candidates only; the live probe fits with `fit_waypoint_server` (one slot fewer per OOM at the same per-slot context) and records `total_context = per_slot_context * total_slots`. `vllm_capacity_record` keeps `max_model_len` per request, `max_num_seqs` as the bound, and `slot_ids: null`.
- **Runtime:** one `TelltaleRuntime` around exactly one `PlumblineRuntime`; Telltale purposes `guard`/`verifier`/`router`/`other` lease agent slots through the same admission and are counted; vLLM is admitted only through `VllmAdmission` (`vllm_client` refuses `id_slot`). Shared bounded CPU process pool and I/O threads (no nested pools), RAM-bounded prefetch, verified Drive copies on the I/O pool. Scored runtimes must equal the frozen record; `pinned` and `work_conserving` stay separate run ids.
- **Telemetry:** local `spans.jsonl` per run (bounded queue, default capacity 4096), journal correlation on, `NO_CONTENT`, sampling 100%. Part 2 adds the collector/Jaeger/Prometheus/NVML path; the part 1 exporter is loopback OTLP/JSON only and is not enabled by the notebook.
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
5. Run `steadyhand-server-stop` and `cleanup` (it drains the background Drive copies), then disconnect/delete the runtime. No keep-alive tricks or public tunnels. No post-GPU Handoff is part of this workflow.

## Independent user T4/L4 review checklist for part 1

On separate fresh T4 and L4 sessions, after confirming this Handoff commit is `origin/main`:

1. Confirm the base, implementation and Handoff SHAs, the changed paths, the schema versions, the CPU counts above and remote `main` equality.
2. Run from the top with secret-name-only authentication. Inspect `telltale-capacity-probe`: GGUF bytes, detected envelope, llama.cpp `--help` capabilities, `/slots` and `id_slot` probes, every fit attempt and the server log's `n_ctx` lines against `total_context = per_slot_context * total_slots` (or the `did_not_fit` record). Other models need separate profiles.
3. Inspect `telltale-tokenizer-probe`: GGUF identity/hash against the pin, embedded metadata and tokenizer/template parity.
4. Review `telltale_slo_v1.yaml` and the M0 declaration before any outcome; approve a complete SLO only deliberately. The Whetstone comparison stays `not_run:missing_whetstone_artifact` until an actual retained artifact verifies.
5. Inspect `telltale-trace-smoke` and `runs/<run_id>/spans.jsonl`: one `invoke_agent`, a `chat` span per turn with Toolsmith attempt children, `execute_tool` and attempt spans per call, `telltale.policy` per decision, client TTFT on buffered-stream attempts, the journal's `trace` blocks, `NO_CONTENT`, and the no-effect replay audit. llama.cpp b5401 is not expected to emit server spans (none are recorded for it); the `traceparent` header it receives on every attempt is the correlation evidence. Treat the smoke as plumbing, never accuracy, attribution, overhead or throughput.
6. Disconnect and reconnect mid-smoke, rerun from the top, and verify the exact journal/span resume and no duplicated span; then drain/hash-check the Drive mirror, run stop/cleanup, and retain `tt1-trace-<gpu>-<shape>[-wc]` with its manifest, journals, spans, capacity/parity records and gate/smoke summaries.

## Current limitations, skips, unrelated changes, and excluded optional work

- Parts 2–5 and every live M0–M9 measurement are pending. No SLO is approved, no baseline has run, and no local target result is claimed. Attribution, overhead, guard and goodput numbers in the plans are targets only.
- The part 1 trace smoke is a single traced Plumbline task; Plumbline's queue runner gains only the default-off evidence hook (part 4's live driver uses it). Traced Switchboard teams replay with `replay_team(..., on_kernel=SwitchboardTracing(RecordedTelemetry(...)).instrument)`; an untraced replay of a traced team correctly fails (the integrity hashes include the context).
- The local CPU environment happens to have `opentelemetry-api` 1.45.2 installed, so the canonical-propagator agreement test runs against it (it is skipped where the package is absent); the live notebook pin is 1.46.1 and the core never imports OTel at module load.
- Full-suite skips are the existing environment-gated tests (Bulkhead integration/cgroup/AgentDojo, pinned external benchmark interpreters, isolated vLLM/llama.cpp/training environments).
- Unrelated dirty paths were preserved and not committed: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (independently saved outputs), `pyproject.toml` (pytest-xdist edit), README's pre-existing parallel-test paragraph, and untracked `tmp-windows.ps1`. `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs` fails only because of that unrelated notebook 03 output; it was not modified for Telltale.
- Optional/excluded core work: M9 C++ rings/HDR/open-loop client; read-only speculative tools; Qwen3Guard-Stream; SLO-aware admission; tool-speculator training; trace anomaly detection; Phoenix/Langfuse/Grafana/Tempo; OpenLLMetry/NeMo; DCGM/RunPod; multi-GPU; and the Day 10 capstone.

## Exact next-phase setup and acceptance gate (part 2)

1. Read [part 2](02-local-observability-serving-and-analyzer.md), this Handoff, `pyproject.toml` and `git status --short --branch --untracked-files=all`; work on `main`, preserve unrelated dirty paths, and start from this Handoff commit.
2. **First test/cell:** `tests/test_telltale_backends.py` and `telltale-backend-gate` (with `telltale-analyzer-gate`) after `telltale-trace-gate`, followed by `tests/test_telltale_metrics.py`, `tests/test_telltale_serving.py`, `tests/test_telltale_trace_store.py`, `tests/test_telltale_analyzer.py`, `tests/test_telltale_live.py` and the extended `tests/test_notebook_09.py`.
3. Part 2 acceptance: hash-verified local backends start, serve one linked trace/metric/GPU dataset and stop cleanly; vLLM and llama.cpp telemetry keep their actual semantics; the analyzer is overlap-aware, clock-qualified and record-derived; M0 is measured only from a real declared baseline; ordinary replay has no external effects; disabled legacy behavior and Plumbline identities are unchanged.
4. Run part 2's phase tests, the full suite, every notebook CPU gate, `compileall` and `git diff --check` on the exact final tree; a red check blocks publication.
5. Then stage exact part-owned paths, review staged diffs/checks, commit the implementation, write this Handoff with `pushed_acceptance_pending`, commit it separately, push both with `git push origin main` and verify remote `main` with `git ls-remote origin refs/heads/main`. Part 3 may begin immediately after remote verification; the user reviews GPU results independently.
