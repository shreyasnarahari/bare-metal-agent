# Part 5 — Plumbline latency gate, record-only report, and optional systems track

**Track and source:** [Telltale, Agent Track Day 9 of 10](https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/), including M8, optional M9, the headline gates, stretch goals, C++ systems guidance, RunPod note and Day 10 boundary.
**Milestone / effort:** brief M8 (1 day) for paired correctness/latency/goodput acceptance and a Grafana-free report; optional M9 (1–2 days) is not core acceptance. External paper figures, target improvements and compute estimates are never local results.
**Package / component:** `src/telltale/eval/{gate,metrics,report}.py`, optional `src/telltale/native/`, and the final cells of `notebooks/09_telltale.ipynb`.
**Depends on:** [part 4](04-agent-load-tuning-and-overhead.md): the selected and confirmed frozen configuration, M0/M4/M6/M7 evidence and actual guard outcomes; all earlier parts for traces and manifests.
**Concrete outputs:** pre-registered final comparison, paired Plumbline correctness/safety plus Telltale latency/goodput decisions, BFCL subset evidence, failure taxonomy, static HTML/Markdown/CSV/JSON/SVG report, and an explicitly optional C++ ring/HDR/open-loop probe.

## Outcome and scope

Answer whether the selected configuration is actually better under the declared task and latency contract, without hiding a correctness or safety regression. The final report combines trace trees, analyzer budgets, resource/readiness telemetry, guard outcomes and independent task correctness. A negative, inconclusive, unsupported or did-not-fit result is valid evidence and is never rewritten as a win.

The delivery boundary is deliberate: the implementation is committed and its pre-GPU Handoff is pushed before independent user T4/L4 runs. The user reviews GPU outcomes and any bugs separately. There is no post-GPU Handoff, completion Handoff, agent-owned evidence-verification/fix cycle, or rule that blocks another implementation phase or the next project on that review.

## What already exists

- `src/plumbline/compare.py`: `GateConfig`, `MetricGate`, `compare_runs`, `compare_metric`, exact pairing, intended differences, cluster sign-flip/bootstrap, Holm correction, safety and non-inferior/inconclusive decisions. It deliberately excludes timing from its gate when model/serving/scheduler changes; Telltale adds a separate timing comparator rather than widening legacy metrics.
- `src/plumbline/stats.py`: `pair_rows`, `cluster_bootstrap`, `sign_flip_test`, `holm`, `power_analysis`, unbiased pass^k and explicit nulls for insufficient evidence.
- `src/plumbline/grading.py`, `oracles.py`: deterministic final-state/action/safety evidence, independent controls and recorded judge answers. Prose and trace plausibility are not task oracles.
- `src/plumbline/eval/metrics.py`, `report.py`: record-derived rows, charts and live-evidence barriers. Telltale wraps these without changing their default output.
- `src/plumbline/eval/bfcl.py`, `broker.py`, `runner.py` and `evaluation/locks/plumbline.json`: pinned BFCL V4 multi-turn/memory adapters, local recording broker, public evidence replay and complete source/data pins. Reuse them; do not create a second BFCL adapter.
- `src/plumbline/runner.py`, `queue.py`, `types.py`: transactional commit, `EpisodeRecord.links`, `attempts.evidence_json`, `ArtifactRef`, consistent queue backups and no-effect replay.
- `src/whetstone/artifacts.py`, `profiles.py`, `eval/latency.py`: content-identified selected artifacts and an existing narrow timing contract. The Telltale gate additionally understands continuous task/goodput SLO metrics and engine-specific identities.
- Part 1's SLO/manifest/span/replay contract; part 2's analyzer/M0; part 3's guard data and metrics; part 4's load/candidate/frozen/overhead records.
- `tests/fixtures/plumbline/stats/`, `grading/`, `public/`, and existing notebook tests: hand-computed estimators, public stand-ins and live-evidence refusal patterns.

No reporting, benchmark, C++ or histogram dependency is silently added to core. Optional native code is compiled only in a declared environment; Python remains the default and fallback evidence path.

## What this part adds

```text
src/telltale/eval/final_gate.py                  # FinalGateDeclaration, compatibility and shipment decision
src/telltale/eval/timing_stats.py                # continuous paired latency/goodput statistics and null rules
src/telltale/eval/metrics.py                     # Plumbline row wrapper and Telltale-only added columns
src/telltale/eval/coverage.py                    # phase/GPU/model/load/status coverage and live-evidence barrier
src/telltale/eval/report.py                      # RESULTS.md, static HTML, CSV/JSON/SVG from retained records
src/telltale/eval/gate_runner.py                 # real CPU controls and final orchestration
src/telltale/native/__init__.py                  # optional, no import-side-effect native capability detection
src/telltale/native/ring.cpp                     # optional per-thread SPSC fixed-record rings and drop counters
src/telltale/native/ring.h                       # bounded POD span record and C ABI boundary
src/telltale/native/hdr.cpp                      # optional HdrHistogram_c exporter
src/telltale/native/open_loop.cpp                # optional epoll/io_uring open-loop probe, never default load path
src/telltale/native/driver.py                    # isolated build/probe/benchmark driver and read-back validation
src/telltale/eval/native.py                      # Python BatchSpanProcessor comparison and optional live gate
evaluation/data/telltale_final_gate_v1.json      # pre-registered final comparisons and target/acceptance separation
evaluation/locks/telltale.json                  # final drivers and optional native source/package pins
tests/fixtures/telltale/final/                  # hand-computed correctness/timing/gate/report records
tests/fixtures/telltale/native/                 # tiny span streams and deterministic native stand-ins
tests/test_telltale_final_gate.py
tests/test_telltale_timing_stats.py
tests/test_telltale_metrics.py                   # extended, with its earlier metric tests preserved
tests/test_telltale_coverage.py
tests/test_telltale_report.py
tests/test_telltale_native.py                    # optional compiler-backed cases skip cleanly
tests/test_notebook_09.py
notebooks/09_telltale.ipynb
Telltale/Handoff.md                              # canonical pre-GPU operational state
README.md                                       # only reviewed measured updates in a later requested task
results/telltale/RESULTS.md                     # generated only from retained live evidence; gitignored
results/telltale/report.html                    # Grafana-free static report; generated, never committed
```

## Detailed interfaces, data structures, configuration, and invariants

### Final declaration and exact compatibility

`telltale_final_gate_v1.json` is sealed before final outcomes are read. `FinalGateDeclaration` pins baseline/candidate run ids or a resolver that selects only sealed records, SLO digest/approval, task/mode/condition/trial/seed population, suite and BFCL locks, model/artifact/engine/build, guard/tracing policies, initial cache state, full frozen runtime, load/repetition declarations, cluster rule, alpha/confidence, margins/directions, randomization/bootstrap seeds, and Holm family membership.

A legal comparison changes only declared tuning settings. It holds task ids/seeds/modes/conditions, hardware cohort, per-slot and total context, model/artifact unless that is the intended axis, tokenizer/template, engine/build unless explicitly declared as a separate non-comparable profile, KV/cache, batch, threads, workers, scheduler/affinity, prefetch, guard quality configuration and initial cache state fixed as required by the comparison. Any other difference is `incompatible:<field>`. T4 and L4 never form a timing pair. llama.cpp and vLLM, Q4_K_M and FP8/AWQ, and pinned and `work_conserving` never share a timing pair.

The selected candidate must have passed part 4's bounded unscored selection and a measured `confirm_frozen` on this session. Final execution checks the complete frozen hash before every unit; a forced resource change opens a new incompatible segment. No resource setting changes during a paired timing comparison. No failed/unpaired/infrastructure/did-not-fit unit disappears to make the gate green.

### Correctness, safety, timing, and goodput decisions

Use existing `plumbline.compare.compare_runs` for paired pass@1/pass^k and `violation_rate`, with intended differences exactly declared. Correctness must be non-inferior under the pre-registered rule; a detected regression or inconclusive primary comparison blocks acceptance. New high/critical safety violations stay visible independently of statistical power. BFCL V4 uses the existing pinned local adapter and declared eligible subset; invalid model predictions remain in scope, while infrastructure/upstream failures are not agent failures. A subset is never labeled an official full score.

`telltale.eval.timing_stats` adds continuous paired metrics without modifying `plumbline.compare.MetricGate`:

- `TimingMetric(name, unit, direction, margin, statistic, scope)` supports task wall p95, step p50/p95, TTFT, request TPOT, ITL, correct tasks/minute and SLO goodput. Ratios use positive raw baselines; a zero denominator is null, not infinity.
- Exact pair keys and cluster memberships come from retained Plumbline records. Every unpaired, duplicate, non-agent, invalid or excluded id is listed with a reason.
- Per-task/per-repeat differences use cluster-aware bootstrap intervals and the existing sign-flip/Holm primitives where declared. Percentiles are computed from raw retained samples, not by averaging window percentiles. Small-sample/null cases are `inconclusive` with raw counts.
- A timing improvement requires the oriented interval to exclude zero in the improvement direction and satisfy the declared margin/rule. `p95 task latency OR goodput` selection is fixed before outcomes; no choosing the favorable metric afterward.

`TaskGoodput` counts a task only when its independent Plumbline verdict passes and every applicable SLO is met. It reports `60 * raw_good_tasks / whole_phase_minutes`, raw eligible/completed/correct/SLO-passing counts, excluded infrastructure ids, load level, and full phase wall time. It is never vLLM's `request_goodput`. The headline ≥1.5x goodput and no-pass^1-regression figures are targets. The final report separately labels `target_met`, `target_missed`, and `inconclusive`; the brief's minimum ship rule is correctness non-inferiority plus a CI-supported p95-task-latency or goodput improvement, not an automatic claim that the 1.5x aspiration was reached.

`FinalVerdict` is `accepted`, `regression`, `inconclusive`, `incompatible`, `insufficient_evidence`, `not_run`, `unsupported`, or `did_not_fit`, with exact reasons and links. No CPU scripted result can produce a live accepted verdict.

### Telltale columns and evidence commit

`telltale.eval.metrics.episode_rows` wraps Plumbline's existing row reader and adds optional Telltale columns: `task_wall_s`, `step_p50_s`, `step_p95_s`, `client_ttft_s`, `server_ttft_s`, `request_tpot_s`, `itl_s`, `queue_s`, `prefill_s`, `decode_s`, `guard_added_s`, `goodput_eligible`, `goodput_passed`, `guard_tp/fp/tn/fn`, `trace_id`, `analysis_sha256`, `slo_id`, and stable exclusion/reason fields. These appear in Telltale CSV/JSON and the queue's additive evidence summary, not as a breaking change to legacy Plumbline reports.

`TelltaleEvidenceHook` supplies redacted summaries and `LinkedRecord`s before the existing `EpisodeRunner.queue.commit`. Required links include analysis JSON, normalized span export, metric window, guard summary and source manifest hashes. Every linked file must be complete and verified before commit. A missing/torn required artifact becomes `insufficient_evidence`; no hash is changed after commit. Ordinary replay verifies all links, recomputes metrics/gates, and serves all model/tool/guard/memory records without repeating any side effect.

### Coverage and record-only final report

`LiveEvidenceBarrier` requires actual fitted capacity, tokenizer/template parity, declared M0, complete scored final phase, valid raw records, and required Drive mirror verification. CPU controls may generate only clearly named control reports. `phase_coverage` reports each part/cell per GPU as `complete`, `not_run`, `did_not_fit`, `unsupported`, `failed`, `infrastructure_retries_exhausted`, or `insufficient_evidence`, with links to the first record. It never infers completion from the presence of a report file alone.

`write_results` emits only from retained live records:

```text
RESULTS.md
report.html
metrics.json
coverage.json
episodes.csv
candidates.csv
guards.csv
timing_pairs.csv
where_time_goes.svg
goodput.svg
utilization.svg
guard_quality.svg
```

The static HTML has no external assets, no hosted Grafana, escaped text/script-safe embedded data and bounded failure excerpts. Required sections are:

1. Scope, exact code/model/artifact/data/package identities, SLO approval and per-GPU full/subset/not-run/unsupported/did-not-fit coverage.
2. M0 and final paired pass@1/pass^k, safety, BFCL subset, raw denominators/intervals and every unpaired/infrastructure id.
3. Where time goes: overlap-aware critical path, category budgets, client/server TTFT and unexplained/clock/drop evidence; the ≥95% attribution target stays a target.
4. Goodput under SLO, p95 task/step latency, TTFT/TPOT/ITL, raw throughput as descriptive only, and full paired compatibility.
5. Every tuning axis/candidate/load/repetition, optional auto_tune comparison, prefix/speculation evidence and failed/untuned cells.
6. Tracing/guard overhead, actual sampling/drop rate, content-capture eligibility and missed targets.
7. Guard TP/FP/TN/FN, invalid/unavailable rates, benign over-refusal, PII and AgentDojo utility/attack outcomes with exact subsets and licenses.
8. CPU/GPU/RAM/VRAM/disk, model/CPU/I/O queues, model-ready/CPU-ready/ready-but-idle, migration/eviction, Drive lag and whole-phase wall time. The 95%/85% utilization figures are targets only.
9. Failure taxonomy, missing evidence, clock/backend limitations, external targets kept apart from results, and independent user review checklist.
10. Optional native/stretch results only when explicitly run, never inferred from upstream C++/PASTE/AOSpec claims.

### Optional M9 C++/systems track

M9 is excluded from core acceptance and off unless `TELLTALE_NATIVE=1` plus an explicit compiler/toolchain probe enables it. Pins: opentelemetry-cpp v1.30.0 commit `c7b64ec660c1b6c65dff0932b3d1c3483bc6db64`, inspected `circular_buffer.h` SHA-256 `afd52f3018efc1b7cdb8959fa7d5a63c65ae783eb7c70b4d753591c3ab64a0c6`; HdrHistogram_c 0.12.1 commit `30e9ce6ef5dcdc60f9270e1ca03c0966eaaf71d0`, inspected `include/hdr/hdr_histogram.h` SHA-256 `c9c7f22e4119697cac9d9b1604305c1af14c6b835f83f21ea335b223be6e8569` and license SHA-256 `93a583ec58cd981232ec6fab797ff6f17f350c97b83ae0700b2d9350c91028af`, with its declared CC0/BSD-2 license texts retained.

The inspected OTel circular buffer supports multiple producers and one consumer. Telltale's optional alternative uses per-thread SPSC rings of fixed-size POD span records (ids, start/end timestamp counters, enum operation and bounded integers), a bounded drainer converting to OTLP, and drop-on-full counters that never block the agent. `rdtscp`/`CLOCK_MONOTONIC_RAW` calibration is validated against the existing wall/monotonic contract once per batch; unsupported architectures are `unsupported`. HdrHistogram_c has bounded relative error and merged raw histograms; window p95s are never averaged.

An optional epoll/io_uring client issues on an open-loop schedule and records scheduled send time, but is not used for final M8 unless separately accepted. `telltale-native-gate` checks concurrent conservation/drop semantics, timestamp calibration, histogram merge and exact read-back. `telltale-native-probe` and `telltale-native-overhead` compare per-span ns, p99 agent impact and honest tails against Python `BatchSpanProcessor` under the same frozen workload. Lower cost/no added p99 tail is a target, not an outcome. Compiler absence, ABI mismatch or failed probe skips optional native work and leaves Python telemetry enabled.

Other stretch work remains separate and opt-in: speculative execution of only Bulkhead-declared read-only tools with isolated results until confirmation; Qwen3Guard-Stream with measured time-to-intervention; SLO-aware Switchboard admission using actual queue metrics; training a tool-JSON speculator through the pinned speculators workflow; and trace anomaly detection feeding but never bypassing Steadyhand's loop guard. PASTE/AOSpec percentages are external paper results only. RunPod uses containers/DCGM and reruns the entire fit/tuning grid while retaining the same SLO definition; no L4 answer is ported as a measured RunPod result.

## Journal, manifest, checkpoint, replay, and legacy compatibility

The final manifest pins `TELLTALE_FINAL_GATE_VERSION = 1`, all previous schema hashes, final gate/approval and selected frozen identity. It names the first mismatch on reopen. Each phase writes local-first checkpoint manifests with exact unit/candidate/span/metric ranges and verified Drive copies; restore starts only from committed/verified units and never repeats unknown effects. Local SSD remains authoritative during execution, and Drive cannot block a model-ready worker.

Ordinary replay verifies every manifest/link and final metric/gate from records alone. It serves recorded agent/user/judge/guard replies by request hash and occurrence, reuses recorded execution/memory/redaction results, and starts no model, server, native driver, tool process, network, persistent-memory write, training, artifact conversion or Drive copy. Timing samples are analyzed, not regenerated. With Telltale disabled, all existing episode/team/unit ids, manifests, journal versions, model payloads, queue schemas, matrices, reports and replay behavior remain unchanged.

## Maximum useful CPU/GPU utilization

Final scored execution uses part 4's frozen model/KV/cache/slot/batch/thread/worker/scheduler/prefetch configuration and never retunes during a pair. Capacity is derived through `toolsmith.hardware` and measured probes from total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, actual model configuration/KV needs and pinned llama.cpp/vLLM capabilities. T4 2×16K and L4 4×16K are starting candidates only; tall tries 32K with fewer slots. Reduce slots before context, record `total_context = per_slot_context * total_slots`, and retain `did_not_fit` where one required slot cannot fit. Never silently truncate a task; a permitted memory/reduced-context pipeline is separately labeled. Qwen3-8B Q4_K_M is the existing primary reference; Qwen3.5/other models need separate explicit profiles and probes.

One llama.cpp model-slot semaphore limits agent, compactor, judge, guard and all other calls; vLLM uses bounded `VllmAdmission` without fake slot ids. Bounded episode workers perform tools/preparation without a slot. One shared bounded CPU process pool handles analysis/statistics/report/native preparation, never nested/per-episode pools; bounded I/O threads handle local artifacts/journals/atomic Drive copies. RAM-bounded prefetch and initial-context work use actual-byte ceilings. CPU-resident embeddings/classifiers are single-instance/batched with capped Torch/tokenizer/BLAS threads and no duplicate model per process. Provisioning, source checks, indexing, tools and completed-phase reports overlap independent generation; local SSD active state and asynchronous Drive mirrors keep Drive off the model-ready path. Backpressure and arrival aging prevent starvation.

Record CPU, allocated CPU, GPU, RAM, VRAM, disk, queues, slots, migration/eviction and Drive lag. Measure model-ready occupancy only with model work ready and allocated-CPU utilization only during CPU-ready windows; retain ready-but-idle, correct tasks/minute and whole-phase wall time. The 95% median slot-occupancy and 85% allocated-CPU figures remain tuning targets only; no artificial work is created to reach them.

## Notebook cells owned by this part

1. Add `telltale-eval-gate` and `telltale-power-plan` after `telltale-overhead-gate` and before live work: hand-computed continuous pairs/gates/coverage/report barriers and a hypothetical power plan. The initial power cell pauses until the user approves its exact digest.
2. After `telltale-overhead-study`, add `telltale-final-confirm`, `telltale-final-gate`, and `telltale-report`. Confirmation is measured and final gate runs only on the frozen scored shape. The report precedes part 2's `telltale-service-stop`, canonical `steadyhand-server-stop`, and `cleanup`, in that order.
3. If optional M9 is separately enabled, insert `telltale-native-gate` after the eval gate and `telltale-native-probe`/`telltale-native-overhead` before `telltale-report`. Their absence/skip never weakens core coverage.
4. Extend `tests/test_notebook_09.py` for exact order, real CPU gates, accepted/regression/inconclusive/incompatible controls, no-live-evidence refusal, fake-backed final paths and Drive restore.
5. Do not add a post-GPU status cell, second completion Handoff workflow or agent-owned GPU fix loop.

## Ordered implementation tasks

1. Implement strict final declaration, continuous paired timing statistics, exact compatibility and final verdicts without altering legacy Plumbline gates.
2. Implement Telltale evidence/column wrappers, live coverage, power-plan approval and final orchestration.
3. Implement record-only Markdown/static HTML/CSV/JSON/SVG outputs and all negative/missing evidence sections.
4. Add optional native build/probe/ring/HDR/open-loop controls behind explicit opt-in, preserving Python defaults.
5. Add CPU/fake gates and owned notebook cells, then run exact final-tree checks and publish the implementation/pre-GPU Handoff.
6. Stop after remote verification. Independent user GPU review is outside this delivery workflow.

## Tests

- **Unit:** timing directions/margins/ratios, null/zero denominators, raw percentile calculations, cluster pairing/bootstrap/sign-flip/Holm, all final verdicts and approval identity.
- **Integration:** existing Plumbline correctness plus Telltale timing composition, exact evidence links/columns, BFCL subset reuse, frozen guard/confirmation and forced-segment refusal.
- **Coverage/report:** every phase status, no `RESULTS.md` from CPU/missing evidence, raw chart/value checks, safe static HTML/CSV and retained negative/unpaired/did-not-fit outcomes.
- **Replay/security:** exact tamper field, no model/tool/process/network/persistent-memory/native/Drive effect, no private content/secrets, and unchanged legacy journals/ids/reports.
- **Runtime/evaluation:** fake T4/L4/tall/impossible fits, total-context arithmetic, bounded shared resources, ready-window telemetry and no artificial utilization work.
- **Optional native:** compiler/ABI opt-in, SPSC conservation/drop counters, timestamp calibration, histogram merge, no averaged p95, Python comparison and no core failure when skipped.
- **Notebook:** exact cell order, AST/no outputs/shared-cell equality/secrets, real CPU gate, fake final/live paths, resume and report barriers.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_telltale_final_gate.py tests/test_telltale_timing_stats.py \
  tests/test_telltale_metrics.py tests/test_telltale_coverage.py tests/test_telltale_report.py \
  tests/test_telltale_native.py tests/test_notebook_09.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Optional native integration additionally requires `TELLTALE_NATIVE=1` and the lock-matched compiler/source environment; otherwise those tests skip and the core report labels native work `not_run`.

## Required live verification (user-run only)

After final implementation and its pre-GPU Handoff are remotely verified, use separate fresh Colab T4 and L4 sessions:

1. Pull the exact Handoff commit and run from the top with secret-name-only `HF_TOKEN`/`LOCAL_KEY`. Confirm all earlier phase evidence and the user's independent setup; no live outcome is assumed from the pushed status.
2. Review the final gate and hypothetical power plan before outcomes; approve only the exact displayed digest/scope deliberately. Check task/seed/mode/trial coverage, SLO, clusters, alpha/margins, intended differences and all frozen settings.
3. Inspect raw correctness/pass^k/safety/BFCL evidence, exact pairs and exclusions. Correctness regression or inconclusive primary evidence blocks acceptance; do not delete failing cases or call subsets official.
4. Inspect task wall/step/TTFT/TPOT/ITL/goodput raw samples, confidence intervals and compatibility. Require the predeclared p95-or-goodput improvement rule; report the 1.5x target separately as met/missed/inconclusive.
5. Review the where-time-goes analysis, client/server timing scope, critical path, unexplained time and clock/drop gaps. Do not assert ≥95% attribution, ≤1% tracing, guard-latency, prefix-hit or EAGLE targets without their records.
6. Review guard quality/utility and every CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag/resource-ready window. Treat 95%/85% as targets only. Keep GPU/model/engine/affinity cohorts separate.
7. If optional native work is enabled, inspect compiler/ABI probes, conservation/drop counts, per-span cost and p99 impact against Python. Its absence does not block the core result.
8. Disconnect and restore from Drive on a fresh kernel; verify exact unit reuse and model/tool/guard/network/persistent-memory/native-free ordinary replay. Generate the report and check every chart/value against raw records.
9. Drain/hash-check mirrors, run `steadyhand-server-stop`, all Telltale service stops and shared `cleanup`, then disconnect/delete the runtime. Retain `tt5-final-<gpu>-<shape>[-wc]`, `tt5-report-<gpu>`, optional `tt5-native-<gpu>`, manifests, journals, queue backups, traces, metrics, resource samples, gates and the complete report set. README result changes require a later separately requested reviewed update.

## Acceptance criteria

- The final gate applies exact correctness/safety, compatibility and continuous timing/goodput rules, reports accepted/regression/inconclusive outcomes honestly, and cannot turn CPU controls into live evidence.
- The complete static report is derived from retained records and includes every target, negative outcome, missing input, unsupported/did-not-fit cell and limitation.
- All model/CPU/I/O resources remain bounded/shared/frozen for scored pairs, and ordinary replay has no external effect while disabled legacy behavior remains unchanged.
- The CPU-tested implementation and separate pre-GPU Handoff are automatically committed, pushed and remote-verified before independent user T4/L4 review.
- There is no sixth part, mandatory M9, post-GPU Handoff or agent-owned GPU review/fix workflow.

## Pitfalls and explicit non-goals

- Do not widen Plumbline's legacy timing-incompatible gate, average percentiles, treat server goodput as task goodput, choose the favorable metric after results, or confuse target attainment with statistical acceptance.
- Do not compare T4/L4, llama.cpp/vLLM, quantizations or affinity policies as if resources were identical; do not hide low power, unpaired ids or new severe safety violations.
- No GRPO/DPO, training a speculator, SLO controller, anomaly detector, streaming guard, speculative tool execution, multi-GPU/RunPod, hosted backend, Day 10 capstone or public tunnel belongs to core acceptance.
- No generated results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/traces/credentials are committed.

## Phase delivery and pre-GPU Handoff

This final part follows the implementation-only publication protocol; a planning-only update never triggers a commit/push.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs. Exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/traces/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Telltale: implement part 5 Plumbline gate and report`; record the implementation SHA.
5. Write `Telltale/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results and explicit pending T4/L4 evidence. Preserve all earlier commit references and delivered scope.
6. Include ordered fresh-T4/L4 cell IDs; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler/load/guard/native settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded optional work; and exact maintenance bootstrap/first test/cell/acceptance gate. Do not invent a sixth part.
7. Commit only the Handoff as `Telltale: hand off part 5 for GPU acceptance`, so implementation and Handoff SHAs are distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution or infinite retry.
9. Once remote-verified, the five-part implementation is delivered for independent acceptance. `pushed_acceptance_pending` means live review is pending, not that another implementation phase or project is blocked.
10. The user reviews GPU results and bugs independently. Add **no** post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later request about a specific issue is a new task with its own checks and commits.
