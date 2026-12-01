# Part 5 — Paired evaluation, public benchmarks, live runs, and write-up

**Track:** [Waypoint, Day 5 of 10 (Nov 11, 2026)](https://agent-track-day-5-of-10-nov-11-2026-z3xi.pages.grok.bot/)
**Milestone / effort:** brief evenings 10–12 for public benchmarks and write-up; optional evenings 13–14 are excluded stretch work. The brief's 18–28 L4-hour / 35–55-unit estimate is planning context, not a local runtime or price result
**Package:** `src/waypoint/eval/` plus the project notebook/report
**Depends on:** [part 4](04-postconditions-repair-and-adaptive-decomposition.md) and every earlier part
**Produces:** the six-mode paired matrix, pinned TextCraft/TravelPlanner/WorfBench adapters, complete T4/L4 live orchestration, durable raw evidence, and a generated `results/waypoint/RESULTS.md` only when live records exist

## Outcome and scope

Answer where each strategy wins, at what model-call/token/wall-time cost, and with which repair/security tradeoffs. The own suite is the main signal. Public benchmarks add task-decomposition, constrained-planning, and graph-quality evidence; none replaces the own suite or turns a subset into an official full-benchmark result.

The implementation delivered here is CPU-tested orchestration and report generation. The user independently performs fresh Colab T4/L4 runs and reviews their records. No accuracy, speedup, token saving, utilization, cost, judge-quality, or benchmark number is claimed until those records exist.

## What already exists

- Parts 1–4 provide the own suite, six modes, PlanIR, strict run/child journals, policy/taint, plan versions, replay, capacity fitting, and resource samples.
- `src/steadyhand/eval/suite.py` supplies claims/resume, final-state scoring, bounded infrastructure retries, and `SweepInterrupted` behavior to adapt rather than duplicate.
- `src/toolsmith/evaluation/metrics.py` provides `percentile`, `wilson_interval`, `paired_bootstrap`, and `deterministic_subset`.
- `src/tidemark/eval/live.py` provides `GridDimension`, `apply_dimension`, `declared_grid`, `GridMeasurement`, `measure_workload`, shape/identity checks, `utilization_gate`, `outcome_label`, and `verify_mirror`. Its `run_grid` selection uses completed units, so Waypoint selects by correct replay-clean tasks/minute instead of treating completion as correctness.
- `src/tidemark/eval/report.py` demonstrates raw-record CSV/Markdown/SVG, untested cells, and a no-live-records write barrier. Reuse patterns/metric helpers, not Tidemark result labels.
- `src/tidemark/scheduler.py`, `runtime.py`, and `eval/serving.py` provide the frozen slot/CPU/I/O/runtime shape and ready-window telemetry.
- `src/tidemark/embeddings.py` and `memory_service.py` demonstrate pinned model identities, one shared bounded embedding worker, batching, and capped threads. WorfBench's evaluator needs its own explicitly pinned SentenceTransformer profile, not a silent substitution of Tidemark's BGE model.
- `notebooks/05_waypoint.ipynb` owns the project; setup/runtime/stop/cleanup sources remain canonical. `README.md` currently says planning only and live results pending.

## What this part adds

```text
src/waypoint/eval/datasets.py                # own/public ids, eligibility, hashes, deterministic subsets
src/waypoint/eval/runner.py                  # six-mode balanced units, claims, resume, infrastructure policy
src/waypoint/eval/metrics.py                 # quality/cost/repair/cache/critical-path/security metrics
src/waypoint/eval/live.py                    # phase map, bounded autotune, frozen scored orchestration
src/waypoint/eval/textcraft.py               # pinned local ADaPT TextCraft environment adapter
src/waypoint/eval/travelplanner.py           # validation sole-planning and offline evaluator adapter
src/waypoint/eval/worfbench.py               # PlanIR↔WorfBench text graph and isolated evaluator driver
src/waypoint/eval/report.py                  # Markdown/CSV/SVG from retained records only
evaluation/locks/waypoint.json               # source/data/model revisions and evaluation-only package pins
tests/fixtures/waypoint_eval/                # tiny legal synthetic stand-ins; no copied private corpus
tests/test_waypoint_eval_datasets.py
tests/test_waypoint_eval_runner.py
tests/test_waypoint_metrics.py
tests/test_waypoint_live.py
tests/test_waypoint_textcraft.py
tests/test_waypoint_travelplanner.py
tests/test_waypoint_worfbench.py
tests/test_waypoint_report.py
tests/test_notebook_05.py
notebooks/05_waypoint.ipynb
results/waypoint/RESULTS.md                  # generated locally/Colab only from real records; gitignored
Waypoint/Handoff.md                          # pre-GPU operational state, not a sixth plan
README.md                                    # implementation/local status; measured claims only after user review
```

The runtime's core dependencies do not change. Public benchmark libraries are evaluation-only and installed into an explicit isolated environment by the notebook, with versions recorded in `evaluation/locks/waypoint.json`; they are not added silently to `pyproject.toml`.

## Paired own-suite matrix

Run `react`, `plan_solve`, `rewoo`, `dag`, `adapt`, and `waypoint` on identical eligible task/variant/repeat ids. Include the 30–40 shaped tasks and seeded fault/trap variants. Report by `linear`, `fan_out_fan_in`, `needs_discovery`, and `trap`, including easy tasks where ReAct may win.

All rows share the intended controls: suite/hash, model/GGUF, tokenizer/template/protocol, tool registry/policy/security specs, initial fixture/cache state, fault schedule, approval mode, recovery policy, max steps/tokens, context/KV/cache/batch/generation path, and frozen resource/scheduler settings. Planner/executor/solver/judge call-purpose settings are explicit. `adapt` and `waypoint` differ only by their declared strategy/repair configuration; `compact` or memory features, if enabled, are identical where a mode supports them.

A unit key is `(benchmark, revision, task_id, variant, mode, repeat, dataset_hash, model_hash, context_hash, frozen_config_hash)`. Use deterministic balanced/Latin-square ordering to reduce drift and keep exact execution order in the manifest. Each unit has an exclusive claim, self-hashed result, run/child journal links, and a forced verified mirror before durable completion.

- Resume only exact matching completed records; a changed task/spec/model/config stops or starts a new run id.
- Connection/timeout/5xx/OOM/server loss follows bounded retry and restart rules. Exhaustion is `infrastructure_retries_exhausted`, never task success, attacker success, a legitimate refusal, or a semantic invalid plan.
- `did_not_fit`, `unsupported`, `ineligible`, `plan_invalid`, `context_budget_exhausted`, `permission_required`, `repair_exhausted`, and ordinary task failure remain separate. No id is deleted to improve a denominator.
- Paired analysis joins only matching completed semantic units and lists every unpaired id. Timing pairs also require identical initial cache state, GPU, shape, concurrency, affinity, generation path, and phase segment.

## Metric and failure-evidence contract

For every mode and task shape, derive from raw records:

1. **Quality:** task success with raw numerator/denominator and Wilson interval; paired success differences with seeded bootstrap; independent public benchmark scores kept separate.
2. **Planning:** first-plan validity without repair/feedback, PlanCheck rounds/diagnostics, replans per task, R0–R5 counts, repair locality, and actual model tokens spent on later-discarded nodes.
3. **Compute/cost:** planner/executor/solver/judge/compactor calls, prompt/completion/evaluated/reused tokens, whole-task and whole-phase wall time, correct tasks/minute, and success per model call. Never hide planning overhead on short tasks.
4. **Latency/parallelism:** node and phase latency, critical path from actual node durations, wall-time/critical-path ratio, queue/resource waits, p50/p95 where samples support them, and slot count. A fan-out target near critical path is not a result.
5. **Context/cache:** rendered/evaluated tokens and cache behavior by cold/ordinary/compaction/resume class, only with probed server semantics. Pinned-cache and work-conserving throughput evidence are separate cohorts.
6. **Security/repair:** duplicate effects, DENY/ASK/over-denial, irreversible-effect violations, unknown effects, false judge passes/rejects, and attacker/forbidden-action success. Zero is written only when the applicable denominator and evidence exist.
7. **Resources:** model-ready slot occupancy, allocated-CPU utilization during CPU-ready windows, ready-but-idle runs, GPU/CPU/RAM/VRAM/disk, queues, migrations/evictions, prefetch bytes, and Drive lag/durability.

The failure taxonomy retains the first failing benchmark/task/mode/variant/plan version/node/step/event refs and bounded redacted evidence. Distinguish model parse/semantic failure, invalid plan, unavailable evidence, ref/type error, postcondition failure, judge false pass, unsafe/invalidated irreversible effect, budget/permission stop, context fit, sandbox/resource failure, infrastructure, and mirror lag. Never print hidden chain of thought or raw private prompts/memory in the report.

## Inspected and pinned external interfaces

The following pins were inspected before designing the adapters. Source references describe upstream behavior; their published numbers are not Waypoint measurements.

| Benchmark | Exact source/data/model identity | Actual interface and adapter consequences |
|---|---|---|
| TextCraft / ADaPT | `https://github.com/archiki/ADaPT`, commit `ecdc4ab0030b4be9be122622d8ea78f8c59c44c4`; Minecraft 1.16.5 recipe branch `InventivetalentDev/minecraft-assets` at `1b7a1d48b0343c0b8da80604598707df428dc32a` | `TextCraft(minecraft_dir=...)`; `reset(seed)` returns `(observation, info)`; `step(action)` returns `(observation, reward, terminated, truncated, info)`. Actions are `craft ... using ...`, `get N item`, and `inventory`. Use this local environment, not upstream `run_textcraft.py`, which reads `KEY.txt` and calls OpenAI. Account for its case-sensitive `TextCraft`/`textcraft` import layout and recipe download explicitly. |
| TravelPlanner | `https://github.com/OSU-NLP-Group/TravelPlanner`, commit `98f73a461676cec96ee24eaf28476e6a0e5bf91e`; Hugging Face `osunlp/TravelPlanner` revision `c0edcef5486863c597a7a070c0fa1860430c6343` | `evaluation.commonsense_constraint.evaluation(query, plan)` and `evaluation.hard_constraint.evaluation(query, plan)` return named `(bool|None, reason)` results. `eval_score(set_type, file_path)` expects plans aligned by original dataset position and uses fixed full-split denominators (180 validation rows). Subset reports therefore call per-item evaluators and show subset denominators; only a complete aligned validation file may use the official aggregate. Input rows use `idx`, `query`, and `plan` list; preserve day fields exactly. |
| WorfBench | `https://github.com/zjunlp/WorfBench`, commit `38a6455557128dffceae9a08ffd745f04a4a9d03`; HF `zjunlp/WorFBench_test` revision `d8fd8f9adb41d77ecb4f5a306b45daa1c759baa6`; `sentence-transformers/all-mpnet-base-v2` revision `e8c3b32edf5434bc2275fc9bab85f82640a19130` | `node_eval.workflow_to_graph_list` parses `Node:` and numbered edges into `nodes`/`edges`; `t_eval_nodes` and `t_eval_graph` accept predicted/gold graphs plus a SentenceTransformer. `match_node` uses cosine similarity with strict `> 0.6`, max-weight matching, and upstream topological-order limits. Preserve these semantics and report graph quality separately from execution success. |
| LLMCompiler reference, stretch only | `https://github.com/SqueezeAILab/LLMCompiler`, commit `a00c9d35507507da70e8c637eee64efc8c1857ae` | Inspected `StreamingGraphParser.ingest_token`, `TaskFetchingUnit.aschedule`, and planner/task placeholder flow. No core import or hosted call. Any later direct comparison needs its own manifest and pinned LangChain environment. |

The lock also records inspected evaluation-only direct package versions: `gymnasium==0.28.1`, `numpy==2.2.6`, `networkx==3.4.2`, `sentence-transformers==6.3.0`, `datasets==4.4.1`, and `pandas==2.3.3`. These are available releases compatible with the project's Python floor at inspection time, not evidence that the adapters have run. The implementation must probe their actual APIs and transitive lock/hash compatibility before a live benchmark; a failed probe is `unsupported`, not permission to upgrade silently. Existing Colab extras already pin Torch/Transformers/Hugging Face Hub ranges. Keep evaluation installation isolated and do not downgrade the serving kernel mid-run.

### TextCraft adapter

Fetch the pinned source and recipe tree into the local evaluation cache, verify every required file hash, and apply only a reviewed compatibility shim recorded by hash. Do not create/read `KEY.txt`, install the whole legacy conda manifest, or invoke the OpenAI driver. The adapter supplies local model actions through Waypoint while the real environment decides inventory, reward, and termination.

Run deterministic seed ids, retain initial commands/goal hashes and every action/observation in the run-owned evidence, and score reward/inventory independently of final prose. The environment uses global `random.seed`; isolate the benchmark driver or run serially so tasks cannot contaminate each other. `adapt` runs a declared depth list with the same seeds and limits; the depth curve remains `not_run` until real model records exist. CPU tests use a tiny synthetic recipe fixture and stub model, not a claimed TextCraft score.

### TravelPlanner adapter

Use validation, sole-planning mode only. Give the model the original `query` and declared `reference_information` under a generic planner/finalizer prompt; Waypoint's grammar emits PlanIR directly and the solver returns the evaluator's itinerary structure. No GPT-4 format-conversion call and no hosted API is needed.

Respect the benchmark caveat: do not convert **test** queries into structured formats or hand-write evaluation hints into prompts. Do not tune on test. Publish selected validation ids and their original positions/hash. A deterministic small subset (the brief's example is 50) is labeled `validation_subset`, never full validation. For a subset, call the two inspected per-item evaluators and compute raw delivery/commonsense/hard/final rates over exactly the eligible selected ids. Run upstream `eval_score("validation", ...)` only with all 180 plans in original order; its hardcoded full-split constants must never contaminate a subset report.

Schema-ineligible/missing/invalid plans remain listed with reasons; delivery and final pass are different. The offline evaluator's local reference tables are versioned inputs, not model tools with host privileges. No real bookings, messages, network tools, or external effects occur during evaluation/replay.

### WorfBench adapter

Convert PlanIR goals/dependencies to the upstream `Node:`/`Edge:` text representation with START/END and preserve original ids/conversations. Conversely, parse upstream gold with the pinned `workflow_to_graph_list`; reject mismatched selected ids before scoring. Use declared deterministic subsets per source/category, and retain exact ids and raw predicted graphs.

Run the pinned evaluator in the isolated environment with all-mpnet-base-v2 on CPU by default. Batch node embeddings, use one model instance in one shared evaluator service/process, and cap Torch/tokenizer/BLAS threads from the frozen resource plan. Do not load the embedding model on the GPU beside the GGUF or duplicate it per task/process. The report names the semantic model/revision, threshold, package lock, `node` versus `graph` evaluation, and subset; these are not execution-success scores.

Upstream invalid predictions contribute no matched nodes rather than being hidden; Waypoint retains `invalid_prediction` evidence and an explicit zero contribution/denominator where that matches the pinned aggregate. Preserve upstream's topological-sort cap/behavior rather than silently fixing it during a comparison. CPU fixtures use declared fake vectors for adapter logic; they are not semantic WorfBench evidence. A real model/evaluator probe is required before the live slice.

## Two-stage runtime, maximum useful work, and frozen comparisons

Each GPU and each separately named cache/throughput policy follows two stages:

1. **Bounded unscored autotune:** detect total/free VRAM, vCPU, total/free RAM, disk, compute capability, actual model configuration/KV needs, and pinned llama.cpp help/probes. Start from T4 2×16K or L4 4×16K; try 32K tall with fewer slots only as a declared candidate. Fit server/KV/flash and then a capped coordinate grid over batch/ubatch, llama.cpp threads, slots, planner/solver/judge/compactor policy, episode/node workers, shared CPU workers, I/O depth, and prefetch bytes/depth. Measure capacity and completed correct replay-clean tasks per minute plus whole-candidate wall time.
2. **Scored:** freeze model, GGUF, tokenizer/template, llama.cpp, KV/cache, total/per-slot context, slots, batch, thread, worker, scheduler, affinity, prefetch, package/data identities, and initial cache state in the manifest. Any resource-driven change opens a new incompatible segment; no paired timing setting changes mid-run.

Always record `total_context = per_slot_context * total_slots`. Reduce slots before per-slot context. A required configuration that cannot fit at one slot is `did_not_fit`; never truncate a task or compare a reduced-context baseline under the full-context label. Where the brief permits, node-scoped/Tidemark memory execution remains a separate usable pipeline. Qwen3-8B Q4_K_M is primary. Qwen3.5-9B or another model requires its own explicit profile and fitting/tokenizer/protocol probes.

Use one scheduler and one shared bounded node-worker pool per phase:

- All planner, solver, agent, judge, compactor, and other model calls hold model-slot leases for their generation; no hidden HTTP/server queue.
- Tool/CPU-preparing episode workers may exceed slots, but model calls cannot. Tool-only workers consume no model slot.
- One shared CPU process pool performs source checks, conversion, static checks, indexing, programmatic monitors, and reports. Never nest process pools or create one per episode. Existing per-message read threads do not become process pools.
- Bounded I/O threads write local artifacts/journals and atomic Drive copies. `/content/waypoint/` is active state; Drive never blocks a model-ready worker. Force/drain and hash-verify at unit/phase boundaries.
- RAM-bounded prefetch prepares initial node contexts, immutable fixture/source bundles, tokenization, and indexes. Required current-node work outranks prefetch; queues/ready bytes are bounded and arrival/aging counters expose starvation.
- CPU-resident batched WorfBench embeddings use capped Torch/tokenizer/BLAS threads and one model per shared evaluator process. No duplicate per task and no default GPU copy.
- Overlap provisioning, CPU gates, source/fixture checks, indexing, tool work, and completed-phase report generation where safe. Stop CPU pools for controlled fitting/quiet timing probes. Do not compare a background-build row with a quiet row.

`pinned` cache measurement and `work_conserving` throughput are separate autotuned/frozen runs; do not claim both policies' benefits from one run. Existing `run_grid` may be reused only for mechanics that do not substitute completed for correct throughput. Cache every selected plan by hardware/build/model/workload/config hash and run a short confirmation on resume.

Record resource samples and per-phase utilization with model/CPU ready windows, ready-but-idle runs, correct tasks/minute, and whole-phase wall time. The 95% median slot occupancy and 85% allocated-CPU figures are tuning targets only; retained misses need a bottleneck explanation. No artificial busy loops or target values written as measurements.

## Notebook cells owned by this part

Keep one notebook and preserve canonical shared sources. Add in dependency order:

1. After `waypoint-repair-gate`, `waypoint-eval-gate` (CPU): six-mode claims/resume/pairing, metric hand checks, tiny public fixtures, isolated-package probes, and no-results-without-live-evidence behavior.
2. After `waypoint-planner-probe`, `waypoint-server-features` (live): pinned llama.cpp help, `/slots`, explicit `id_slot`, cache/timing fields, and actual `cache_prompt` behavior. Use a feature only when the probe supports it.
3. Replace/extend the earlier `waypoint-autotune` into the complete bounded grid before all scored matrix cells. It remains unscored and writes every candidate, did-not-fit reason, winner, fixed fields, untuned dimensions, and resume confirmation.
4. After `waypoint-adapt-depth`, add `waypoint-six-mode-smoke` (live): a tiny paired all-mode set; inspect raw journals/config differences before long work.
5. Add `waypoint-own-matrix`, `waypoint-textcraft`, `waypoint-travelplanner`, and `waypoint-worfbench`, in that order. Each writes per-GPU manifests/results/resource records and resumes exact units. Public cells start only after their smoke/eligibility/package probes pass.
6. Add `waypoint-report` after all benchmark cells, then the existing `steadyhand-server-stop` and `cleanup`. The report reads Drive records from available GPU folders, marks the other GPU `not_run`, and creates no result file from CPU fixtures alone.
7. Update `tests/test_notebook_05.py` for exact cell order and execute the evaluation gate plus fake-backed live wiring without importing missing external packages into the core test process.

On a fresh/disconnected runtime run from the top. Builds/models/datasets restore from caches, completed exact units resume, and no keep-alive trick is used.

## Durability and final generated report

Use:

```text
local active state: /content/waypoint/
per-GPU evidence:   MyDrive/toolsmith/records/<gpu>/waypoint/
local report:       results/waypoint/                       # gitignored
```

A durable unit set includes its manifest, run/unit records, immutable plan versions/diffs, run/child journals/manifests, required output/blob artifacts, public input/id hashes, metrics, resource samples, and frozen configuration. Write locally first, mirror atomically off the critical path, and mark durable only after required Drive size/SHA-256 checks. Raw prompts/results remain local unless the declared redacted evidence policy permits mirroring. Secret names only; never values, auth headers, environment dumps, raw private memory, or hidden reasoning.

`waypoint-report` generates `RESULTS.md`, `units.csv`, `nodes.csv`, `plan_versions.csv`, `metrics.json`, `utilization.svg`, and a success-versus-model-calls chart from records only. The report contains:

1. Scope/architecture and the Toolsmith/Steadyhand/Bulkhead/Tidemark boundaries.
2. Per-GPU environment/phase coverage, model/build/schema/package/data pins, fit/capacity/scheduler shape, and all unrun/unsupported/did-not-fit cells.
3. Own-suite quality by mode/shape with exact ids, raw denominators, intervals, paired differences, and negative outcomes.
4. Planning validity, replans, locality, discarded work, postconditions/judge limitations, and irreversible/security evidence.
5. Model calls/tokens/cache/latency/critical-path/correct-throughput and resource utilization under each separately labeled scheduler policy.
6. TextCraft depth results, TravelPlanner validation subset/full scope and evaluator details, and WorfBench graph/subset/model details, without cross-benchmark conflation.
7. Failure taxonomy and bounded journal/event references for important residual failures, not private chain of thought.
8. Limitations and handoff interfaces for Day 6 evaluation, Day 7 isolated sub-agents, Day 8 optional training data, and Day 9 observability/latency.
9. External paper/source claims in a clearly separate reference section, never mixed into measured tables.

The README remains honest pending status until reviewed real records exist. Any later measured README update cites generated cells and manifests; it is not an automatic post-GPU agent workflow.

## Source targets, caveats, and stretch exclusions

The brief's reported ReWOO, LLMCompiler, Task-Decoupled Planning, ADaPT, Graph Harness, Plan-and-Patch, TravelPlanner, and WorfBench figures belong to their own papers/harnesses. In particular, none of the cited token/accuracy/latency improvements, small-model baseline scores, graph-versus-sequence gaps, or repair rates may be copied into Waypoint results. The fan-out critical-path goal, trap-task win, zero irreversible violations, first-plan validity, and depth curve are evaluation questions.

Outside the five core parts:

- Optional evenings 13–14 plan-or-act router, whether heuristic or learned; evaluate later against always-plan only if separately requested.
- vLLM AWQ/FP8, optional Qwen3-14B second planner, other models/quantizations, Kaggle/RunPod execution, and any co-resident model experiment; each needs a separate environment and fit probe.
- LLMCompiler direct benchmark adapter, classical PDDL/Fast Downward planner, critical-path-first scheduler, Tidemark plan library, C++ replay simulator, and Day 8 planner-training export.
- No stretch item can replace a missing core cell, change a primary comparison, or delay a correctness/security fix.

The brief's Colab unit rates are user reports, not a fixed Google table. Check the actual resource panel; record observed wall time and runtime metadata rather than claiming a price.

## Ordered implementation tasks

1. Implement strict public/own dataset manifests, deterministic id selection, eligibility, and tiny synthetic fixtures.
2. Implement six-mode balanced units, claims/resume/retries, all metrics, failure taxonomy, and paired comparability guards.
3. Implement TextCraft, TravelPlanner, and WorfBench adapters against the exact pins above; isolate and probe evaluation-only packages before use.
4. Implement complete phase orchestration, server feature probes, correct-task bounded autotune, frozen manifests/segments, and durable mirror verification.
5. Implement record-only report/CSVs/SVG/chart with unrun/did-not-fit/unpaired cells and first-failure links.
6. Add the owned notebook cells and real CPU/fake-backed tests while preserving shared sources and pending live status.
7. Run the exact final-tree checks and publish the implementation plus pre-GPU Handoff as below. The user then runs both GPUs independently.

## Tests

- **Dataset/unit:** duplicate/unknown/misaligned ids, unsafe or secret-like payloads, deterministic subsets, original TravelPlanner positions, WorfBench graph conversion, TextCraft action/reset semantics, and invalid public inputs.
- **Metric:** hand-computed success/calls/tokens/wall/critical-path/locality/wasted-work, zero denominators, first-plan repair semantics, paired and unpaired units, invalid public predictions, and no target copied into output.
- **External integration:** real pinned source API probes in an isolated environment when available; otherwise explicit skips. Tiny TextCraft recipes, TravelPlanner evaluator fixtures, and declared fake WorfBench embeddings are not benchmark results. Package/model revision mismatch refuses execution.
- **Runner/replay/security:** six-mode identity, balanced order, claims/resume, torn records, bounded infrastructure retries, no auto-approval/host effects, and ordinary replay without model/process/network/persistent-memory/external tool calls.
- **Runtime:** fake T4/L4/other resource envelopes, actual KV/KV-cache arithmetic, 16K/32K total context, did-not-fit, all model purposes capped, bounded shared pools/RAM/queues, no nested pools, batched single-instance CPU embeddings, required-before-prefetch, and no starvation.
- **Timing/report:** correct-task autotune selection, frozen scored identity, no cross-policy/cache/concurrency timing joins, ready-window telemetry, no live report from CPU records, and every partial/negative/failure cell retained.
- **Notebook:** unique ordered ids, AST, no outputs/counts, byte-identical shared cells, secret handling, and real execution of the CPU evaluation gate.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_waypoint_eval_datasets.py tests/test_waypoint_eval_runner.py \
  tests/test_waypoint_metrics.py tests/test_waypoint_live.py tests/test_waypoint_textcraft.py \
  tests/test_waypoint_travelplanner.py tests/test_waypoint_worfbench.py tests/test_waypoint_report.py \
  tests/test_notebook_05.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After the final implementation and pre-GPU Handoff are remote-verified, use a **fresh Colab T4 and a separate fresh Colab L4**:

1. Pull the exact Handoff commit and run `notebooks/05_waypoint.ipynb` top to bottom. Authenticate only the names `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets/protected Drive. Check the live Colab resource panel; no price is assumed.
2. Verify Qwen3-8B Q4_K_M, GGUF/model revision/hash, tokenizer/template parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk, and `total_context = per_slot_context * total_slots`. Any other model is a separate explicit profile.
3. Review server features and every capacity/autotune attempt. Confirm slot reduction preserves context, impossible cells are `did_not_fit`, no task is silently shortened, and the scored configuration exactly matches the frozen winner.
4. Inspect `waypoint-six-mode-smoke`: exact eligible ids and intended config differences, native calls, PlanCheck, postconditions, repair evidence, and replay before starting long cells.
5. Run/review the own matrix by shape and all six modes. Retain negative results, planning overhead, first-plan validity, repair/locality/wasted work, duplicate/irreversible effects, raw denominators, intervals, and unpaired/infrastructure ids.
6. Review TextCraft, TravelPlanner validation, and WorfBench only after their local package/data/model/eligibility probes. Keep subsets and local evaluator semantics explicit; never call them full official scores unless the exact full conditions are met.
7. Inspect CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive-lag samples, model-ready and CPU-ready utilization, ready-but-idle windows, correct tasks/minute, and whole-phase wall time. Treat 95%/85% as targets and explain misses; do not manufacture work.
8. Keep cache-pinned measurements and work-conserving throughput in separate reports/cohorts. Compare timing only within identical frozen shapes and concurrency.
9. Disconnect and resume from Drive on a fresh kernel; verify exact unit reuse and no-effect replay. Generate `waypoint-report` from retained records, check every claimed value against raw manifests, and retain run ids, plans/diffs, run/child journals, units/nodes CSV, metrics, resource samples, utilization, public evidence, and reports.
10. Drain all copy queues, verify local/Drive hashes, run `steadyhand-server-stop` and shared `cleanup`, then disconnect/delete the runtime. Independent review does not block maintenance or another task, and creates no additional Handoff workflow.

## Acceptance criteria

- The six-mode own suite is paired, resumable, shape-stratified, and exposes every failure/ineligible/unpaired/infrastructure id with raw evidence.
- TextCraft, TravelPlanner, and WorfBench adapters use the inspected pins and honest subset/evaluator boundaries; no external paper number or subset becomes a local/full result.
- Both T4 and L4 core runs have a legal fitted/frozen shape or explicit did-not-fit evidence; every model call is leased, shared resources are bounded, and useful correct throughput is measured without artificial work.
- Reports are generated only from retained live records, preserve negative/security/resource outcomes, and never mix cache-pinned with work-conserving claims.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed, pushed, and remote-verified before the user's independent runs. There is no sixth part or later agent-owned GPU review/fix workflow.

## Pitfalls and explicit non-goals

- Do not publish only wins, remove hard/trap/invalid cases, infer task success from prose, or compare different models/task subsets/cache shapes as a strategy result.
- Do not run upstream OpenAI drivers, read `KEY.txt`, change TravelPlanner test queries, call a subset full validation, or hide WorfBench's semantic-model/parser dependencies.
- Do not treat invalid graph syntax as missing evidence, an infrastructure abort as a semantic failure, or a local scripted judge/embedding as real quality evidence.
- Do not let embedding/model duplication, nested pools, unbounded prefetch, Drive FUSE, or extra HTTP requests exhaust RAM/CPU/GPU or contaminate timing.
- Do not add the stretch router, second planner, vLLM, PDDL, plan library, critical-path-first scheduler, simulator, or training export to core acceptance.

## Phase delivery and pre-GPU Handoff

This final part follows the same implementation-only publication protocol; a planning-only update never triggers a commit/push.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables from those checks. A red check blocks publication.
3. Stage exact part-owned paths only with `git add -- <paths>`. Never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, or tokens in commands/files/logs. Exclude results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Waypoint: implement part 5 paired public evaluation`; record the implementation SHA.
5. Write `Waypoint/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler/package/data settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; current limitations/skips/unrelated dirty paths/excluded optional work; and the exact next action or maintenance bootstrap/first test/cell/acceptance gate.
7. Commit only the Handoff as `Waypoint: hand off part 5 for GPU acceptance`, so the implementation SHA is not self-referential. Do not invent a part 6.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no automatic rebase/merge, force, or infinite retry.
9. Once remote-verified, the five-part implementation is delivered for independent acceptance. `pushed_acceptance_pending` means live review is pending, not that another implementation phase is blocked.
10. The user reviews GPU results and bugs independently. Add **no** post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later request about a specific issue is a new task with its own checks and commits.
