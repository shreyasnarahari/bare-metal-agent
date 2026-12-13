# Part 4 — Agent load, tuning campaign, and overhead study

**Track and source:** [Telltale, Agent Track Day 9 of 10](https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/), including M4/M6/M7, the full tuning grid, arrival-process and coordinated-omission caveats, and all target thresholds.
**Milestone / effort:** brief M4 (1 day), M6 (2.5 days), and M7 (0.5 day): journal-derived live load, repeatable open-loop scheduling, one-factor and bounded factorial tuning, then frozen overhead comparisons. The brief's configuration counts, durations, external speedups and goodput targets are plans/targets, never local results.
**Package / component:** `src/telltale/load/`, `src/telltale/tuning.py`, `src/telltale/eval/{load,tuning,overhead}.py`, isolated benchmark drivers, and Plumbline evidence composition.
**Depends on:** [part 3](03-guard-gateway-policy-and-evaluation.md): fitted agent/guard serving, guard controls and spans; [part 2](02-local-observability-serving-and-analyzer.md): analyzer/backends/M0; [part 1](01-run-contract-span-model-and-instrumentation.md): manifests/replay/shared runtime.
**Concrete outputs:** open-loop live agent driver, transcript-only server driver, pinned vLLM/GuideLLM adapters, resumable three-load campaign, bounded autotune/freeze records, tracing/guard ablations, resource telemetry and M4/M6/M7 evidence.

## Outcome and scope

Measure useful completed work under realistic agent traffic, not maximum synthetic tokens/second. Use stable Tidemark prefixes, actual multi-turn tasks, bursty Switchboard/Waypoint fan-out and real guard/policy/tool paths. The primary tuning metric is correct Plumbline tasks per whole-phase minute that satisfy every applicable SLO; raw tokens/second and server request goodput remain descriptive or server-only metrics.

Two intentionally different paths prevent a replay/security confusion:

1. `TranscriptTrafficDriver` sends retained prompt/history chains to a live server at scheduled times and recorded tool-delay profiles. It executes no tool and has no task-correctness claim. It isolates server knobs and prefix caching.
2. `LiveAgentDriver` starts new, claimed Plumbline episodes with fresh state and actual model outputs. Existing authorized handlers run under the declared Bulkhead backend, with optional source-derived tool-delay schedules. Independent state oracles decide correctness. This is the only source of Telltale task goodput.

Neither is Steadyhand's ordinary `replay_episode`. Ordinary replay remains read-only and repeats no external effect. Live load always requires an explicit run phase, local model endpoint and declared side-effect boundary.

## What already exists

- `src/steadyhand/replay.py`: exact recorded turns/clocks, claims, resume and recorded external backends. Reuse journal parsing/identity, not its no-effect replay entry point, for live load.
- `src/waypoint/eval/react.py`: `run_react_baseline`, `run_claimed_episode` composition, bounded `runtime.run_units`, exact resume, faults and store/sandbox evidence.
- `src/waypoint/eval/runner.py`, `modes.py`: balanced paired modes, Williams-square order and all six execution modes.
- `src/plumbline/grid.py`, `runner.py`, `queue.py`: immutable `RunConfig`/`EpisodeSpec`, durable claims, `EpisodeRunner`, independent state oracles, evidence JSON and linked artifacts, unknown-effect handling and local SSD SQLite.
- `src/plumbline/eval/tuning.py`: bounded `run_plumbline_autotune`, correct replay-clean tasks/minute, `PlumblineFrozen`, `confirm_frozen`, exact cache/policy identities and forced incompatible segments.
- `src/plumbline/stats.py`: exact pair keys, cluster bootstrap/sign-flip/Holm, power planning and hand-computable estimators.
- `src/tidemark/assembler.py`, `prefix_lint.py`, `session.py`: stable five-segment prompts, first-divergent-token evidence, affinity/session policies and cache/slot snapshots. Do not insert timestamps into stable prompt prefixes.
- `src/tidemark/scheduler.py`, `src/waypoint/runtime.py`, `src/plumbline/runtime.py`: central model admission, bounded episode/CPU/I/O/prefetch resources and ready-window telemetry.
- `src/whetstone/eval/vllm_broker.py`, `serving.py`, `eval/latency.py`: bounded vLLM admission, lifecycle and prior timing compatibility checks. Telltale adds SLO/goodput semantics; it does not reuse a restricted per-slot vLLM rule as if vLLM had llama slots.
- `src/switchboard/runtime.py`, `kernel.py`: bounded actor/episode work, role admission and queue counts for realistic fan-out.
- Part 1–3 manifests, traces, analyzer, M0 baseline, guard evaluations, static backends and no-effect recorded backends.
- `evaluation/locks/plumbline.json`, `whetstone.json`: existing vLLM/AWQ/model/environment identities to reuse unchanged.
- `tests/plumbline_support.py`, `plumbline_public_support.py`, `switchboard_support.py`: existing scripted/fake-backed harness patterns for CPU controls.

No benchmark package is installed into core. `vllm bench` uses the pinned vLLM environment; GuideLLM and analysis drivers use locked isolated environments. No hosted load service or public endpoint is permitted.

## What this part adds

```text
src/telltale/load/__init__.py
src/telltale/load/spec.py                       # TrafficSpec, load levels, seeds, arrival and timing identities
src/telltale/load/journals.py                   # strict journal-to-workload extraction and eligibility
src/telltale/load/arrivals.py                   # seeded Poisson/Gamma/open-loop schedule and actual-send evidence
src/telltale/load/transcripts.py                # prompt-chain server traffic; no tools or correctness claim
src/telltale/load/agents.py                     # live claimed Plumbline episodes and source-derived tool delays
src/telltale/load/driver.py                     # bounded scheduler, backpressure, cancel/drain and resume
src/telltale/load/vllm_bench.py                 # pinned CLI adapter and strict JSON/stdout record parser
src/telltale/load/guidellm.py                   # pinned `guidellm run` adapter and benchmarks.json/csv reader
src/telltale/load/vllm_auto_tune.py             # pinned auto_tune subprocess and result parser
src/telltale/tuning.py                          # TuneCandidate, one-factor/factorial declarations and TelltaleFrozen
src/telltale/overhead.py                        # paired tracing/guard ablation declarations and metrics
src/telltale/eval/load_gate.py                  # synthetic schedules, side-effect and resume controls
src/telltale/eval/tuning.py                     # candidate eligibility, selection, confirmation and failure taxonomy
src/telltale/eval/overhead.py                   # compatible pairs, intervals and record-only summaries
src/telltale/eval/live.py                       # M4/M6/M7 phases, checkpoints, evidence and Drive restore
src/telltale/eval/drivers/vllm_bench.py         # isolated CLI entry point; no core import in the driver
src/telltale/eval/drivers/guidellm.py           # isolated CLI entry point and output normalization
src/telltale/eval/drivers/vllm_auto_tune.py     # isolated upstream entry point
evaluation/data/telltale_tuning_grid_v1.json    # pre-registered axes, caps, loads, seeds and selection rule
evaluation/data/telltale_overhead_v1.json       # tracing/guard arms and compatibility contract
evaluation/locks/telltale.json                 # exact benchmark/upstream driver pins
tests/fixtures/telltale/load/                  # synthetic journals, schedules and upstream output stand-ins
tests/fixtures/telltale/tuning/                # hand-computed candidate and paired-overhead records
tests/test_telltale_load.py
tests/test_telltale_benchmark_adapters.py
tests/test_telltale_tuning.py
tests/test_telltale_overhead.py
tests/test_telltale_live.py
tests/test_notebook_09.py
notebooks/09_telltale.ipynb
Telltale/Handoff.md
README.md
```

## Inspected benchmark and model interfaces

All source references below are pinned in the additive lock with exact file hashes and environment resolutions. They are external interfaces, not local performance results.

| Component | Inspected pin and verified interface | Adapter rule |
|---|---|---|
| vLLM bench serve | vLLM 0.34.0 commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; `vllm/benchmarks/serve.py` SHA-256 `41e8e852089432ccb844becaf741c5d57c3cba1a0d530f91cdaac881f7d32778` | `--goodput ttft:<ms> tpot:<ms> e2el:<ms>` converts ms to seconds internally; request goodput is requests/second. `--burstiness` uses Poisson at 1 and Gamma otherwise; lower than 1 is burstier. Parse `request_goodput`, TTFT/TPOT/ITL/E2EL, scheduled/client queue fields and spec-decode counters, not terminal formatting |
| Open-loop details | `docs/benchmarking/cli.md` at the same commit, SHA-256 `f24d39f05efb0aa8e3c4ca2eae063f0120a9911582c7aa7fcd8f74075b5b430c` | With finite rate plus max concurrency, include `client_queue_time` and schedule-relative `e2el_including_client_queue`; retain scheduled send, actual send, first token and finish. Never hide coordinated omission behind actual-send-only latency |
| GuideLLM | `guidellm==0.9.0`, tag commit `f89bb05351ac7981f5e50f36d63ace6df4662846`, wheel SHA-256 `a59bbfcfac3edf5f53f37654d12136a8468236c9cd16d9f2534d5363e85aa673` | Use `guidellm run`, not the brief's older `guidellm benchmark` example: `--backend kind=openai_http,target=...`, `--profile kind=sweep`, `--constraint kind=max_duration,seconds=...`, `--data kind=synthetic_text,...`. Parse `benchmarks.json`/CSV, and configure warmup/cooldown/max errors/over-saturation explicitly |
| vLLM auto_tune | same vLLM commit; `benchmarks/auto_tune/README.md` SHA-256 `26161432d898d94e6dd0f3cfcf7913a060d9203ee7f6723880648a29385b2c37` | Optional comparison only. Pin `NUM_SEQS_LIST`, `NUM_BATCHED_TOKENS_LIST`, `MAX_LATENCY_ALLOWED_MS`, `MIN_CACHE_HIT_PCT`; its throughput/E2E/prefix-constrained pick is compared with, never substituted for, Telltale goodput selection. Upstream example numbers are not results |
| EAGLE-3 | `RedHatAI/Qwen3-8B-speculator.eagle3` @ `08610ffa01dd9f16731fe8f627b85905b6aa51c4`; config SHA-256 `84870e0313ac492b78fd0d96de0f1e2958c230a32ca47d0295158f9d3c21981a`; weight SHA-256 `ca1fa9bba3eaa6a42848d6f7aede55ec0cc3a72e23381ee58afb8d594917a69a` | Config declares `Eagle3Speculator`, speculators format 0.2.0.dev11 and verifier `Qwen/Qwen3-8B`; the 2,044,116,968-byte head is included in fit. Probe exact base/quantized-target compatibility, structured-output interaction and tool-JSON acceptance before any timing arm |
| Speculation config | vLLM 0.34.0 speculative docs/source at the same commit | `--speculative-config` is a JSON object with explicit `method`, `model` where needed, and `num_speculative_tokens`; EAGLE k=2/3/5, n-gram and suffix are separate explicit arms. No lossy FLy verifier or assumed structured-output compatibility |

vLLM 0.34.0 requires `huggingface-hub>=2`; GuideLLM 0.9.0 has its own dataset/stack resolution; Whetstone training remains separate. The lock pins complete environments and hashes, and the notebook verifies rather than upgrades them. No new core dependency is added.

## Detailed interfaces, data structures, configuration, and invariants

### Workload identity and journal extraction

`TrafficSpec` v1 includes suite/task/mode/condition/trial/seed identities, source journal and manifest hashes, model/engine/artifact, Tidemark context/prefix identity, tool timing profile, guard/tracing policy, arrival process, initial cache state, warmups, phase wall limits and complete frozen runtime. `WorkloadEligibility` lists every omitted/ineligible/unsupported source row with a reason; a reduced selection is `declared_subset`, never full-suite evidence.

`JournalWorkload` accepts only finished, schema-valid, replay-clean records with matching manifests. It extracts the opening request, exact rendered message/prefix hashes where available, model-turn ordering, tool names/occurrences and measured timing distributions. Raw private prompts/memory are read only from user-approved local records, are never written into Telltale result records, and are excluded from Git. Missing rendered prompts, changed context, unresolved blobs, external content or redacted secrets produce `ineligible:<reason>` rather than a fabricated request.

`ToolTimingProfile` is keyed by declared tool and occurrence with sample count and distribution, not an arbitrary sleep injected into every call. Live agents may use a seeded delay wrapper only after normal validation/guard/authorization, and only when the declared measurement isolates tool wait from handler effects. No delay wrapper changes a tool result or retries an unknown effect.

### Open-loop arrivals and side-effect boundaries

`ArrivalSpec` declares `constant`, `poisson`, or `gamma`, rate, burstiness, seed, count/duration, maximum outstanding episodes, warmup/cooldown and drain limits. `OpenLoopScheduler` sleeps until scheduled work rather than spinning and records `scheduled_start`, `actual_start`, `client_queue`, first content and completion timestamps. Late scheduled work remains visible as client queueing; it is not discarded to improve tails. Queue bounds apply explicit backpressure and `load_not_reached` evidence when the client cannot sustain the requested rate.

Low, medium and high load are measured candidates. A bounded GuideLLM sweep finds approximate saturation before the paired campaign; low starts near one agent, medium/high are selected around declared saturation fractions, and actual achieved rates are recorded. No hardcoded QPS is called the machine's saturation point. Three repetitions, fixed task ids/seeds and balanced mode order are the default declaration. The ±5% repeated-goodput M4 criterion is a target with raw run values, not a precomputed pass.

`TranscriptTrafficDriver` never calls a tool handler, external process, sandbox, persistent memory or store. It sends only explicitly live prompt requests and records server metrics. Its request-level SLO compliance is `server_goodput`, not Plumbline correctness or Telltale task goodput. `LiveAgentDriver` calls `prepare_run`/`EpisodeRunner` with fresh state, bounded workers and the existing broker/mode adapters. Sandbox tasks require a proven backend or are `unsupported`; store tasks use fresh fixtures. Committed results resume exactly, and `unknown_effects` are never repeated.

The existing Plumbline queue is authoritative for task outcomes. Telltale's evidence hook adds analyzer/load summaries and hash-linked span/metric/report artifacts before commit; they appear in the existing SQLite `attempts.evidence_json`/artifact index. There is no second queue, post-commit record mutation, or legacy queue-schema replacement.

### Two-stage tuning and complete frozen identity

`telltale_tuning_grid_v1.json` is declared before reading campaign outcomes. It includes:

| Axis | Declared levels/candidates | Mandatory evidence |
|---|---|---|
| Weights/artifacts | Qwen3-8B-FP8; Qwen3-8B-AWQ; separate Qwen3-4B-Instruct-2507-FP8 plus actual Whetstone LoRA | Exact model/artifact, tokenizer/template, quantization and Plumbline correctness; no cross-engine/quantization timing shortcut |
| `max_num_seqs` | 4, 8, 16, 32 only where fitted | Queue, TPOT, actual started request capacity and did-not-fit cells |
| `max_num_batched_tokens` | 2048, 4096, 8192, 16384 | TTFT, ITL jitter, chunked-prefill setting and actual context compatibility |
| Prefix caching | on/default and off/control | Query/hit counter deltas, byte-stable prefix evidence and Tidemark PrefixLint |
| KV dtype | auto and fp8 | Actual kernel/config support, fitted capacity and correctness; never assume accuracy neutrality |
| Speculation | off; EAGLE-3 k=2/3/5; n-gram; suffix | Startup/grammar compatibility, accepted/draft counters, ITL at low/high load and model/target identity |
| CUDA/compile | default `-O2`; `--enforce-eager` | Startup separately from steady-state TPOT; exact cache warmth and compile-cache identity |
| Agent structure | sequential versus existing Waypoint parallel reads/DAG | Same task/state/effect policy; critical path and no unsafe write speculation |
| Guards | sequential versus declared concurrent input checks | Actual overlap, guard quality unchanged and added task/step latency |

First run one-factor-at-a-time from the measured M0 default. Then declare a small factorial over only the top two or three knobs, with an explicit candidate cap. Every candidate runs identical declared work at all three measured load levels and at least three repetitions; each candidate's settings are fixed for the whole candidate and every paired repeat. Retain failed starts, `did_not_fit`, unsupported, ineligible, untuned and infrastructure outcomes. Never silently drop them from selection.

The campaign is the bounded **unscored autotune/selection** stage even though correctness determines eligibility; its rows are not final benchmark scores. Candidates must complete all required units, have independent correct oracles and clean replay, and meet declared telemetry coverage. Rank correct tasks meeting every applicable SLO per whole-candidate minute, then shorter wall time and stable config hash. Without an approved complete SLO, only capacity/correct-replay-clean tuning is allowed and the goodput winner is `not_run:slo_not_approved`.

`TelltaleFrozen` wraps `PlumblineFrozen` and adds exact vLLM argv/environment identities, model/artifact, guard/threshold, tracing/sampling, backend, load and analyzer versions, plus model/KV/cache/slot/batch/thread/worker/scheduler/prefetch settings. `confirm_frozen` reruns a short representative confirmation on a new session, never blindly reuses a warm measurement. Scored execution in part 5 refuses another shape; a forced change opens a new incompatible segment. No resource setting changes during a paired timing comparison.

Cache-pinned llama.cpp measurement and `work_conserving` throughput are tuned/frozen/reported separately. vLLM has no llama `id_slot` affinity and is not labeled pinned; its prefix-cache experiment is a separate declared axis. No run receives both policies' benefits.

### Overhead study and failure evidence

`telltale_overhead_v1.json` pre-registers compatible pairs:

- tracing off, 10% head sampling, 100% head sampling, and 100% plus content capture; collector tail policy and every other resource are fixed. Content capture needs the declared Bulkhead-controlled redacted store or is `unsupported`;
- guards off, PI alone, Qwen3Guard alone, PII alone, and all guards, with identical tasks/models/runtime and frozen thresholds;
- each arm has enough measured samples for the declared median/p95/p99 analysis and retains its raw task/phase wall time, queue and readiness windows.

Overhead reports median whole-task and per-step change, p95/p99 tails, guard overlap, actual effective sampling/drop rate, correct replay-clean tasks/minute and goodput. The ≤1% median tracing target at 100%, ≤40 ms Qwen short-input target and ≤80 ms full-stack target are evaluated only from retained records. A missed target is a valid outcome with bottleneck evidence, not something to repair with artificial work.

Stable reason codes include `invalid_workload`, `ineligible`, `unsupported`, `did_not_fit`, `slo_not_approved`, `load_not_reached`, `over_saturation`, `coordinated_omission`, `upstream_output_invalid`, `infrastructure`, `infrastructure_retries_exhausted`, `unknown_effects`, `telemetry_incomplete`, `guard_invalid`, `replay_mismatch`, `insufficient_evidence`, and `configuration_changed`. Infrastructure never becomes an agent failure or a valid no-call. Failure records link run/candidate/task/repeat, exact field and bounded sanitized log/record hashes.

## Maximum useful CPU/GPU utilization

Use `toolsmith.hardware`, part 2's measured fit and actual model/KV needs: total/free VRAM, vCPU, total/free RAM, local disk, compute capability, pinned llama.cpp/vLLM capabilities and measured probes. T4 two agent slots at 16K with small RAM-bounded pools and L4 four at 16K with larger bounded pools are starting candidates only; tall tries 32K with fewer slots. Reduce slots before context and always record `total_context = per_slot_context * total_slots`. Impossible models/contexts/concurrency are `did_not_fit`; no task or prompt is silently shortened, and a reduced-context/memory pipeline is separately labeled. Qwen3-8B Q4_K_M remains the existing primary llama.cpp reference; Qwen3.5-9B/other models require separate explicit profiles and probes.

One model-slot semaphore covers every agent/planner/compactor/judge/guard/other llama.cpp call; vLLM calls use measured per-engine `VllmAdmission` without slot ids. Bounded episode workers perform tools/CPU preparation without overcommitting model slots. One shared bounded CPU process pool handles source checks, indexing, analysis, statistics and reports; pools never nest and are not created per episode. Bounded I/O threads handle local artifacts/journals/atomic Drive copies. RAM-bounded prefetch/initial-context preparation has item and actual-byte ceilings. CPU-resident classifiers/embeddings are single-instance, batched, and capped for Torch/tokenizer/BLAS threads with no duplicate model per process.

Provisioning, CPU gates, shaping, source checks, indexing, tools and completed-phase reports overlap independent GPU generation. Fitting, autotune candidates and paired timing windows are quiet apart from the declared background policy. Active state is local SSD `/content/telltale/`; Drive `MyDrive/toolsmith/records/<gpu>/telltale/` never blocks a model-ready worker. Explicit queue bounds/backpressure, required-before-prefetch priorities and arrival aging prevent starvation.

Record CPU, allocated CPU, GPU, RAM, VRAM, disk, model/CPU/I/O/export queues, slot occupancy/migration/eviction, load arrival/actual-send gaps and Drive lag. Model-ready slot occupancy uses only model-ready windows; allocated-CPU utilization uses CPU-ready windows; ready-but-idle, correct tasks/minute and whole-phase wall time are separate. The 95% median slot-occupancy and 85% allocated-CPU figures are tuning targets only. No busy loop, filler request or unnecessary guard call is generated to meet them.

## Notebook cells owned by this part

1. Add `telltale-load-gate`, `telltale-tuning-gate`, and `telltale-overhead-gate` after `telltale-guard-data-gate`: synthetic open-loop schedules, live-versus-replay separation, candidate/freeze guards, adapter output parsing and hand-computed overhead controls.
2. After `telltale-guard-overhead-smoke`, insert `telltale-load-smoke`, `telltale-load-autotune`, `telltale-autotune`, `telltale-tuning-matrix`, and `telltale-overhead-study` in that order.
3. `telltale-load-smoke` proves both transcript-only and actual Plumbline paths on a tiny declared subset. `telltale-load-autotune` finds measured load levels and freezes them; it is not a scored benchmark.
4. `telltale-autotune` performs bounded unscored candidate selection and writes `TelltaleFrozen`. `telltale-tuning-matrix` retains the complete declared one-factor/factorial campaign under per-candidate fixed settings; it does not become the final scored gate.
5. `telltale-overhead-study` runs only compatible frozen pairs, keeps content capture behind the controlled-store barrier, and writes record-derived results. No target is asserted in advance.
6. Extend notebook tests with fake upstream CLIs/outputs, unsupported/failed fits, resume without repeated committed/unknown effects and no live metric from CPU controls.

## Ordered implementation tasks

1. Implement strict workload extraction/eligibility, traffic identities, seeded open-loop scheduling and both live driver types.
2. Implement pinned vLLM bench, GuideLLM and auto_tune drivers with strict output schemas, timeouts, offline environments and sanitized logs.
3. Implement Plumbline evidence composition, exact resume, unknown-effect behavior, measured load selection and durable checkpoints.
4. Implement the declared one-factor/factorial grid, SLO-goodput selector, complete frozen identity and confirmation.
5. Implement tracing/guard overhead arms, compatibility checks, raw evidence and record-only summaries.
6. Add CPU/fake gates and owned notebook cells; preserve all canonical cells and pending status until implementation exists.
7. Run exact final-tree checks and publish only through the implementation procedure below.

## Tests

- **Unit:** strict workload eligibility, seeded Poisson/Gamma schedules, scheduled versus actual sends, client queue/E2EL arithmetic, tool timing profiles, stable pair keys and every failure code.
- **Adapter integration:** pinned vLLM goodput ms conversion, spec-decode deltas, GuideLLM 0.9.0 `run`/sweep/outputs, auto_tune declarations and malformed/timeout/unknown-version refusal.
- **Live driver:** transcript mode has zero tools/effects; actual agent mode builds fresh Plumbline episodes and independent oracle results; claims/resume, bounded infrastructure retries and unknown effects behave exactly.
- **Tuning:** one-factor/factorial caps, all load levels/repeats, eligible correct replay-clean SLO goodput, ties, failed starts, missing SLO, did-not-fit/unsupported visibility and frozen-shape/confirmation refusals.
- **Overhead:** exact compatible tracing/guard pairs, no mixed policy/cache/resources, content-store refusal, median/p95/p99 raw inputs and no averaged percentiles or artificial work.
- **Security/replay:** no private content in outputs, no hosted endpoint, default-disabled legacy behavior, ordinary replay with no model/tool/process/network/persistent-memory/Drive effect and exact tamper field.
- **Runtime/evaluation:** fake T4/L4/tall/impossible fits, slots before context, bounded shared resources, ready-window telemetry, whole-phase wall time and no CPU control labeled live.
- **Notebook:** exact order, AST/no outputs/shared cells/secrets, real CPU gates, fake-backed live wiring and explicit pending benchmarks.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_telltale_load.py tests/test_telltale_benchmark_adapters.py \
  tests/test_telltale_tuning.py tests/test_telltale_overhead.py tests/test_telltale_live.py \
  tests/test_notebook_09.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Environment-gated driver tests require `TELLTALE_VLLM_PYTHON`, `TELLTALE_GUIDELLM_PYTHON`, `TELLTALE_EVAL_CACHE` and exact lock-matched installations/data. Missing paths skip host integration tests; no dependency is installed during the core CPU suite.

## Required live verification (user-run only)

After part 4 implementation and its pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit and run `notebooks/09_telltale.ipynb` from the top with secret-name-only authentication. Check actual resources and remaining user budget before the campaign; the brief's hourly/unit estimates are not local facts.
2. Verify upstream package/source/CLI hashes, exact models/artifacts, local endpoints and offline environments. Review the EAGLE base/target and structured-output probes before any speculative arm.
3. Inspect workload eligibility, private-data handling, source journal hashes and actual task/mode/trial/seed coverage. Confirm transcript-only traffic is not called correct and actual goodput comes from new independent Plumbline episodes.
4. Review the measured load sweep and achieved scheduled/actual rates, client queueing and saturation. Repeat the unchanged M4 configuration and inspect both values; ±5% is a target, not an assumed pass.
5. Inspect every candidate at all three loads and every repetition: raw correctness, SLO attainment, goodput numerator/denominator, whole-phase wall time, prefix counters, spec acceptance, startup versus steady state, and all failed/unsupported/did-not-fit/untuned cells.
6. Compare the optional auto_tune pick with the goodput pick without conflating their objectives. Inspect the frozen winner and short confirmation; do not retune during scored work or change a resource during a pair.
7. Review tracing off/10%/100%/content and guard off/each/all arms with identical resources. Inspect actual sampling/drop rates, guard quality, median/p95/p99 change, and every missed target. Content capture requires the controlled redacted store.
8. Inspect CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive lag and model-ready/CPU-ready/ready-but-idle windows. Treat 95%/85%, ≥70% prefix hits, ≥1.5x goodput and ≥25% EAGLE ITL as targets only.
9. Disconnect/reconnect and verify exact candidate/unit resume, no repeated committed or unknown effect, and no-effect ordinary replay. Drain/hash-check mirrors, stop services/server, run cleanup, and retain `tt4-load-<gpu>-<shape>[-wc]`, `tt4-tuning-<gpu>-<shape>[-wc]`, `tt4-overhead-<gpu>-<shape>[-wc]`, manifests, queue backups, journals, traces, candidate/freeze records, metrics/resource samples and reports.

## Acceptance criteria

- The harness produces realistic open-loop agent traffic and actual task goodput while keeping transcript-only server metrics and no-effect replay distinct.
- Every declared axis is measured or explicitly unsupported/did-not-fit, selection is bounded and pre-registered, and the complete chosen configuration is frozen and confirmed.
- M4 repeatability and M7 overhead are reported from raw paired records, with misses and negative outcomes retained.
- All useful model/CPU/I/O work is bounded/shared and measured only in ready windows; no target or external performance figure is claimed as a local result.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed/pushed/remote-verified. Part 5 may begin without independent GPU acceptance.

## Pitfalls and explicit non-goals

- Do not use actual-send-only latency, close the arrival loop after a slow response, treat server request goodput as task goodput, or call a scripted CPU timing a GPU benchmark.
- Do not assume speculative/structured-output compatibility, accuracy-neutral quantization, prefix-cache byte stability, cross-engine timing comparability, or an FP8 fit on T4.
- Do not dynamically change a setting mid-pair, mix cache policies, drop over-saturated/failed candidates, or use auto_tune's throughput objective as Telltale's primary gate.
- Speculative read-only tools, streaming guards, SLO-aware admission, training a tool speculator, anomaly detection, multi-GPU/RunPod and a final shipment decision are outside this part. Their paper speedups remain external figures only.
- No generated results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes and work on `main`. Pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw prompts/memory/traces/credentials. Stage exact part-owned paths with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs.
4. Review `git diff --cached`, run `git diff --cached --check`, commit `Telltale: implement part 4 load tuning and overhead`, and record the implementation SHA.
5. Write `Telltale/Handoff.md` before the GPU run with status `pushed_acceptance_pending`, preserving earlier SHAs/scope. Include base/implementation/previous-Handoff commits, branch/remote/UTC, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cells; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler/load/guard settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 5's exact setup, first test/cell and acceptance gate.
7. Commit only the Handoff as `Telltale: hand off part 4 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution or infinite retry.
9. Once remote-verified, part 5 may begin immediately. `pushed_acceptance_pending` means independent live review is pending, not a block.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later specific issue is a new task.
