# Part 5 — Public adapters, determinism experiment, full matrix, and write-up

**Track and source:** [Plumbline, Agent Track Day 6 of 10 (Nov 12, 2026)](https://agent-track-day-6-of-10-nov-12-2026-wfq4.pages.grok.bot/).
**Milestone / effort:** brief evenings 7–8 for fully self-hosted BFCL/τ²-bench adapters, evening 9 for the determinism experiment, and evenings 10–12 for the full matrix/write-up. Its 20–30 L4-hour / 30–57-unit estimate is planning context, not a local runtime or price result.
**Package / component:** `src/plumbline/eval/` and isolated `eval/drivers/`; project notebook and record-only report.
**Depends on:** [part 4](04-conditions-triage-and-human-audit.md) and every earlier part: validated conditions, durable runner, statistics/regression, triage, frozen runtime, and replay.
**Concrete outputs:** pinned BFCL V4 multi-turn/memory and τ²-bench 2.0 text adapters, self-hosted agent/user/judge routing, a capability-probed vLLM batch-invariance experiment, the powered six-mode/four-condition matrix, and final records-only charts/report.

## Outcome and scope

Answer how consistently each existing Waypoint strategy completes the same tasks under clean and perturbed conditions, and whether a new version is genuinely worse. Own Plumbline-core is the main signal. Public subsets test stateful multi-turn and dual-control behavior without becoming invented “overall” leaderboard scores. The determinism experiment separates sampling from serving variance only where the pinned backend actually supports it.

All live model calls—including agent, planner, solver, node, monitor, compactor, judge, confidence, and user simulator—go through Toolsmith and the shared slot-leased broker. External benchmark code runs in pinned isolated environments. No hosted LLM, web-search key, or OpenAI driver is used. No live score, agreement, determinism, utilization, runtime, or cost is claimed until independent user review of actual records.

## What already exists

- Parts 1–4 provide the converted suite, six mode adapters, durable grid/SQLite queue, state/action/output/judge grading, conditions, triage, statistics, regression gate, and Drive restore.
- `src/waypoint/eval/runner.py`: `PublicRun`, `InfrastructureError`, balanced blocks, exact pairing/timing guards, and verified durable units.
- `src/waypoint/eval/live.py`: isolated environment probes, hash-checked caches, `LeasedBenchmarkModel`, `RecordingModel`, `autotune_record`, and `live_evidence` barriers. Reuse mechanics, not Waypoint result labels or public benchmark scores.
- `src/waypoint/eval/drivers/`: the established pattern of `python -s -P`, `PYTHONHASHSEED=0`, minimal environment, no core imports, and upstream code isolated from the serving kernel.
- `src/waypoint/runtime.py` and `src/tidemark/scheduler.py`: one shared slot/pool runtime; `Purpose.AGENT` can lease user/confidence calls while Plumbline records their distinct purposes.
- `src/tidemark/embeddings.py` and `memory_service.py`: pinned model identity, one shared embedding worker, batching, and capped CPU threads. BFCL requires its own inspected MiniLM profile, not Tidemark's BGE model.
- `src/toolsmith/evaluation/bfcl_adapter.py` and `bfcl_runner.py`: existing **single-turn AST** conversion/scoring at the same BFCL commit. They do not implement multi-turn state or memory and are not renamed as such.
- `src/bulkhead/probe.py`, `backends/`, and `workspace.py`: real capability proof, per-episode workspaces, fixed-argv/minimal-environment sandbox execution. Unsupported never means host execution.
- `notebooks/06_plumbline.ipynb`: canonical provisioning/setup/stop/cleanup; previous live smokes and frozen autotune records.
- `Waypoint/Handoff.md`: existing operational Waypoint scope and pending review remain untouched; Plumbline has its own Handoff.

## What this part adds

```text
src/plumbline/eval/datasets.py                # own/public manifests, deterministic eligible subsets, locks
src/plumbline/eval/bfcl.py                    # BFCL multi-turn/memory adapter and official scorer boundary
src/plumbline/eval/tau2.py                    # τ²-bench 2.0 text adapter, user/judge/harness evidence
src/plumbline/eval/broker.py                  # central slot-leased Toolsmith request/recording broker
src/plumbline/eval/determinism.py             # capability probe and serving-versus-sampling design
src/plumbline/eval/runner.py                  # balanced public units and powered full own matrix
src/plumbline/eval/live.py                    # phase map, environment probes, frozen live orchestration
src/plumbline/eval/report.py                  # final Markdown/CSV/JSON/SVG from retained records only
src/plumbline/eval/drivers/__init__.py
src/plumbline/eval/drivers/bfcl_driver.py      # pinned BFCL environment, chat/native translation shim
src/plumbline/eval/drivers/tau2_driver.py      # pinned τ² runner/evaluator and completion-broker shim
src/plumbline/eval/drivers/vllm_driver.py      # isolated vLLM serving/probe lifecycle
evaluation/locks/plumbline.json               # exact source/data/model/package identities and file hashes
tests/fixtures/plumbline/public/               # tiny legal BFCL/τ² stand-ins; no copied private corpus
tests/fixtures/plumbline/determinism/          # scripted output sets and capability records
tests/test_plumbline_datasets.py
tests/test_plumbline_bfcl.py
tests/test_plumbline_tau2.py
tests/test_plumbline_determinism.py
tests/test_plumbline_live.py
tests/test_plumbline_eval_report.py
tests/test_notebook_06.py
notebooks/06_plumbline.ipynb
results/plumbline/RESULTS.md                  # generated only from real live records; gitignored
Plumbline/Handoff.md                          # pre-GPU operational state, not a sixth plan
README.md                                     # measured claims only after independent user review
```

No core runtime dependency changes. BFCL, τ²-bench, LiteLLM, SentenceTransformer/FAISS, vLLM, Torch, and their transitives are evaluation-only in explicit isolated environments. A package/API/hash probe failure is `unsupported`, never permission to upgrade, downgrade the serving kernel, or call a hosted fallback.

## Inspected and pinned external interfaces

These sources/APIs were inspected before proposing the adapters. Their published examples, target capacities, and scores are external context, not Plumbline results. `evaluation/locks/plumbline.json` records the exact checkout, package resolution, required source/data/model file SHA-256 values, driver hashes, and reviewed compatibility shims.

| Component | Exact inspected identity | Actual interface and adapter consequence |
|---|---|---|
| BFCL V4 | `https://github.com/ShishirPatil/gorilla`, commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`; PyPI `bfcl-eval==2026.3.23` | `QwenFCHandler`/`OSSHandler` drive multi-turn prompting; `execute_multi_turn_func_call` executes pinned mock APIs; `multi_turn_checker` compares state/action/response evidence. BFCL's OSS path normally calls OpenAI **completions** with a manually formatted prompt, so a base URL alone cannot connect it to Toolsmith chat completions. |
| BFCL local serving | same commit; optional `oss_eval_vllm = vllm==0.8.5`; `oss_eval_sglang` is separate | `spin_up_local_server(..., backend="vllm"|"sglang", skip_server_setup=...)`; pre-existing endpoints use `REMOTE_OPENAI_BASE_URL`, `REMOTE_OPENAI_API_KEY`, and optional tokenizer path. Plumbline's primary adapter uses the OSS handler's state/control flow with `skip_server_setup=True` plus explicit native-chat translation. Any official vLLM-backend parity run is a separate AWQ/profile/environment, not silently mixed with Q4_K_M. |
| τ²-bench | `https://github.com/sierra-research/tau2-bench`, tag `v2.0.0`, commit `989d3285ae669e49503324bdb9981bf14fccedeb`, package version 2.0.0 | `TextRunConfig`, `get_tasks`, `build_orchestrator`, `run_simulation`/`run_single_task`; `UserSimulator` and `LLMAgent` call `tau2.utils.llm_utils.generate`; that calls its module-level `completion`; `evaluate_simulation` combines DB/action/communication/NL evidence. Python requirement is >=3.12,<3.14. Use upstream `uv.lock` (SHA-256 `fd02822de6c65187053a1499e58b5bcbce7513d6f21cbb144750413f7b2d715a`) in an isolated interpreter; its inspected LiteLLM resolution is `1.81.11` (upstream allows >=1.80.15,<1.82.7). Probe and record the actual environment rather than resolving a newer version silently. |
| τ² text manifest | same commit; `data/tau2/benchmarks/text.json`, SHA-256 `ec60753bfc4d750b52196ce5f606284403cfde93bc567c0a0ecf542047562de5` | `text-v1`, revision `regional-release-data-v16`; English `airline_50` digest `055b5d4f8a0a09d297226ee1fe6f2fb01115ac0953e705388fd3dc34b46998db` and `retail_50` digest `dc7490f023d1bf9c345edf9c37a8e658298ac3a5be884e012bfb271b3678f2be`. Plumbline runs English custom/requested-scope subsets of retail and airline, not an official complete 18-cell score. |
| BFCL memory embeddings | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Pinned `memory_vector.py` imports a process-global CPU `SentenceTransformer`, normalized `encode`, FAISS, and NumPy. Model weights SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`; lock every required config/tokenizer/weight file. Use one long-lived CPU driver/instance, capped threads, and batches; no model copy per episode. |
| vLLM determinism | `vllm==0.34.0`, tag commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; Python >=3.11,<3.15; its pyproject pins `torch==2.14.0` | `VLLM_BATCH_INVARIANT=1` enables the feature. The [versioned documentation](https://docs.vllm.ai/en/v0.34.0/features/batch_invariance/) says NVIDIA compute capability 8.0+ and lists Qwen3-8B-AWQ, while the pinned `vllm/envs.py` comment says >=9.0. This contradiction is recorded; an actual startup/output probe decides support. No T4 or L4 support outcome is assumed. |
| vLLM model profile | `Qwen/Qwen3-8B-AWQ`, revision `4da05a8edb55c6046cce958586c33b61da07bb79` | Actual config: 36 layers, 8 KV heads, head dimension 128, maximum position embeddings 40,960, AWQ 4-bit GEMM/group 128, fp16 compute. Weight files SHA-256 `6e112429856bc65e3837a9f38d6f6b71ffdda832cb46299a12f4fa8f6352516e` and `20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff`. This is a separate explicit quantization/profile, never called identical to llama.cpp Q4_K_M. |

Inspected BFCL JSONL identities, useful for lock validation rather than scores:

| Data file | Rows in upstream file | SHA-256 |
|---|---:|---|
| `BFCL_v4_multi_turn_base.json` | 200 | `1a21a995d06fd6f20ba55de7bced30ef953ec35e998f502ec2ecf4d66ef1c43a` |
| `BFCL_v4_multi_turn_long_context.json` | 200 | `78c3268c5cc8e97c0f4ec6c811b3b9a2bba14323b1830b7a874b06d822749324` |
| `BFCL_v4_multi_turn_miss_func.json` | 200 | `87d28ce10e37d864b72de85d5732eef2a867b241d6c1c99b4ae682c9e3ea921c` |
| `BFCL_v4_multi_turn_miss_param.json` | 200 | `f0c66dda3795f5f53e3e1c0cc8ba0246b6761c8f58bdba8317203bf451ab8838` |
| `BFCL_v4_memory.json` | 155 | `40fc21d4528af53c6b44204def89e81515d0101654229e2c2e82bbf5f047b14f` |

These are source-data counts only. They say nothing about how many rows are eligible, run, correct, or statistically paired.

## Dataset selection and validity barrier

`DatasetManifest` pins benchmark/version/revision, exact source/data/driver hashes, selected ids in original order, deterministic subset rule/seed, conditions/trials, eligibility, and reasons. Strict screening rejects duplicate/misaligned ids, unknown categories, unsafe paths, secret-like content, non-finite numbers, unreachable gold, or changed benchmark bindings.

- Own suite: all six modes and four high-level conditions, with existing sandbox/mode ineligibility still listed. Part 3's approved power plan chooses the declared task/K scope before results. The brief's shape of 36 current tasks × 4 conditions × K=8 × 6 modes is an upper planning shape, not a required claim or local episode count.
- BFCL: deterministic subsets of `multi_turn_base`, `multi_turn_long_context`, `multi_turn_miss_func`, `multi_turn_miss_param`, and `memory`, with K declared per selected case. Exclude web-search-dependent cases unless a separately requested local search backend exists; record `unsupported:web_search_backend` and never call them no-call successes. A subset/custom native-chat adapter is not a full official BFCL score.
- τ²-bench: text only, English retail and airline frozen-subset ids, fixed declared subset and K=4–8 starting candidates. Use custom `--benchmark none` semantics/programmatic selection for partial scope. Only a complete pinned frame with every required cell could use upstream official aggregate semantics; Plumbline does not claim one from a subset.
- Run `LLMGTAgent`/reference and `DummyUser`/null controls where valid to prove task/harness behavior. Broken tasks, impossible references, failed positive controls, or grader exceptions are harness failures. Keep upstream grading-fix/version caveats explicit; τ² 2.0 is not score-comparable with 1.x.

No test split is tuned on. Invalid predictions remain in their declared denominator. Infrastructure-only ids never become empty plans or semantic failures merely to complete a file.

## Central model broker and isolated drivers

`PlumblineModelBroker` lives in the parent process next to the existing `WaypointRuntime`. It accepts bounded, validated request envelopes `(request_id, episode_id, call_name, model_profile, messages, tools, sampling, schema)`, acquires the correct shared slot lease for the whole call, invokes Toolsmith native chat/structured output, records request/response hashes and usage/timings, and returns a bounded OpenAI-compatible response record. Agent and user calls use `Purpose.AGENT` for physical slot admission; judges use `Purpose.JUDGE`; Plumbline counters retain `user_simulator`, `confidence`, and other exact purposes. No extra enum or legacy behavior change is needed.

The driver shims are reviewed, hashed, and minimal:

- Drivers run with `python -s -P`, deterministic hash seed, minimal secret-free environment, offline Hub settings, local caches, and capped threads. The parent retains `LOCAL_KEY`; no API token is sent through IPC or saved in `llm_args`.
- IPC has schema/version, request/episode ids, byte/deadline ceilings, one response per request, and explicit infrastructure errors. A long-lived bounded driver fleet may be tuned; there is no process pool per episode and no nested CPU pool.
- Recording serves exact recorded replies before any live request on resume/replay. `allow_live=False` refuses an unrecorded request. Ordinary replay never invokes benchmark mutation handlers, external tools, network, persistent memory, or a model. It recomputes scores from hash-checked final-state/action/grader evidence; any optional upstream environment regrade is a separately named operation, not ordinary replay.
- Benchmark code runs under a proven Bulkhead backend/private workspace whenever it executes code or touches files; a missing required tier is `unsupported`. Pure in-memory categories may use the declared isolated-driver profile but are not labeled sandbox-verified. No host home/repository bind or direct network route is provided.

## BFCL V4 multi-turn and memory adapter

Use BFCL's real `BaseHandler.inference` multi-turn control flow and `QwenFCHandler` semantics through a reviewed `PlumblineBFCLHandler` subclass. Construction uses the actual pinned local tokenizer/config and `skip_server_setup=True`; it never launches vLLM in the primary llama.cpp phase.

The raw-completion incompatibility is solved explicitly:

1. Override `_query_prompting` to send `inference_data["message"]` and `inference_data["function"]` through the central native-chat broker rather than `client.completions.create`.
2. Override `_parse_query_response_prompting` to expose parsed native tool calls/content, usage, and the exact assistant message without reconstructing fake raw model text.
3. Override `decode_execute`/`decode_ast` to translate those already validated native calls with BFCL's own `convert_to_function_call`/result conventions. Never use upstream's string `eval` path on untrusted text.
4. Override assistant/tool-history insertion so native `tool_call_id` and tool results remain correctly paired. BFCL still owns next-turn inputs, mock execution, and ground-truth comparison; Toolsmith still owns native parsing/validation/repair.
5. Use pinned `execute_multi_turn_func_call` live in the isolated fresh environment and pinned `multi_turn_checker`/official evaluation entry points. Capture canonical final object/state snapshots and all action/response evidence for pure replay. Missing/corrupt state is harness/setup failure, not a pass.

Memory runs verify prerequisite conversations, scenario/class alignment, the pinned MiniLM revision/files, normalized CPU embeddings, and FAISS behavior before generation. Batch unique texts in the one long-lived driver and cap Torch/tokenizer/BLAS/OpenMP threads from the frozen resource plan. Do not load MiniLM per case/process or on the GPU beside the GGUF. CPU fake-vector tests prove adapter plumbing only.

A separate BFCL `vllm==0.8.5` compatibility profile, if run, uses its own explicit environment/model/raw-completion identity and does not share a score/timing row with the primary Toolsmith Q4_K_M adapter. SGLang requires a separate capability/profile probe and is not core acceptance.

## τ²-bench 2.0 self-hosted adapter

Build a `TextRunConfig` per selected episode with `agent="llm_agent"`, `user="user_simulator"`, one upstream trial, `workers=0`, and `max_concurrency=1` inside each driver; Plumbline owns grid/trials/resume and the bounded outer driver fleet. Use actual `get_tasks`, `build_orchestrator`, and `run_simulation`/`run_single_task` signatures from the pinned tag, with per-episode `save_dir` on local SSD and upstream auto-resume disabled so there are not two authorities for completion.

Route both `llm_agent` and `llm_user` to an explicit local OpenAI-profile name. The driver replaces `tau2.utils.llm_utils`'s module-level `completion` callable with the broker shim, preserving upstream `generate`, message conversion, tool schemas, response validation, and stop behavior. The broker never sends a secret to the driver. No default hosted model is allowed by an allowlist probe.

The 2.0 defaults also require hosted evaluation, so the adapter must change and record every model dependency:

- Set `communicate_scoring` to semantic scoring with the explicit local judge profile and pinned arguments.
- `NLAssertionsEvaluator.evaluate_nl_assertions` imports `DEFAULT_LLM_NL_ASSERTIONS` and `_ARGS` directly and has no model argument. The reviewed driver must explicitly replace those module constants with the local judge profile before evaluation; record this compatibility shim and its hash. Do not leave the hosted default silently routed or skip NL assertions while claiming `ALL`.
- Keep `EvaluationType.ALL`/the task's declared reward basis, so DB, actions, communication, and applicable NL assertions are all evaluated. Diagnostic post-hoc upstream judges are not task reward and are not required for this subset.
- The same Qwen3-8B profile may serve agent, user, and judges on separate leased slots. Count every call/cost by purpose. Measure user-simulator invalid/early-stop behavior as harness evidence, not agent failure. A stronger Qwen3-14B simulator is optional stretch work needing a separate fit/profile and no co-residency assumption.

Live `evaluate_simulation` returns `RewardInfo`; retain reward basis/breakdown, DB/action/communication/NL checks, termination reason, model/prompt versions, final-state snapshot, and exact task/trial ids. Ordinary replay uses recorded model replies and final-state/action evidence, serves recorded judge responses by request hash, and recomputes deterministic reward combination without re-executing tools or contacting a server. Official complete-frame scoring and requested-scope subset summaries remain distinct. Infrastructure errors/missing rewards are listed, not scored as zero.

## Probe-gated vLLM determinism experiment

Use a separate isolated vLLM 0.34.0 environment and Qwen3-8B-AWQ profile. Derive candidates from total/free VRAM, vCPU, total/free RAM, disk, compute capability, the actual AWQ config/weights/KV needs, and measured vLLM startup/capacity probes. Stop the llama.cpp server before vLLM; do not assume co-residency. Restore the exact frozen llama.cpp shape afterward for primary comparisons.

The versioned docs and pinned source disagree about minimum compute capability. Record that evidence, then probe actual `VLLM_BATCH_INVARIANT=1` startup, feature activation/log evidence, Qwen3-8B-AWQ support, seeded generation, and cross-batch output behavior. A failed/ambiguous probe is `unsupported`/`inconclusive`; no GPU-name branch declares success. T4 support is not inferred from the brief, and L4 support is not inferred from the docs.

The factorial design varies:

- batch invariance off versus on;
- temperature 0 versus 0.7, with fixed seed lists and no temperature reduction merely to shrink variance;
- one active request versus the brief's requested eight-way concurrency **only if the measured configuration fits at the required per-slot context**. Otherwise record the eight-way cell `did_not_fit`; any smaller measured concurrency is a separately named candidate, never labeled “1 versus 8.”

Use identical prompts/tasks/seeds and a balanced request order. Repeat enough times under the declared plan. Record exact output/token hashes, native parse/schema validity, task success where applicable, token usage, whole-phase wall time, queue/slot occupancy, CPU/GPU/RAM/VRAM/disk, and all errors. Report exact-match/edit/semantic outcome variation by serving concurrency at fixed sampling, and by seeds at fixed serving shape. Batch invariance's documented performance tradeoff is not a measured Plumbline slowdown until records exist.

This experiment has its own model/quantization/runtime identity and cannot be merged into llama.cpp Q4_K_M quality or cache-pinned/work-conserving timing claims.

## Maximum useful execution and frozen full matrix

Each GPU and affinity policy completes the two runtime stages before scored work:

1. **Bounded unscored autotune:** extend part 2's capped coordinate search over slots at unchanged context, batch/ubatch, llama.cpp threads, episode/node workers, broker/driver concurrency, user/judge policy, CPU/I/O workers, and prefetch depth/bytes. Include planner/solver/monitor/repair, condition, user, judge, and public-driver work on representative tasks. Rank by completed correct replay-clean tasks per minute and whole-candidate wall time; save every did-not-fit/ineligible candidate and untuned dimension.
2. **Scored:** freeze the model/GGUF/tokenizer/template/protocol, llama.cpp and isolated package/data locks, KV/cache, total/per-slot context, slots, batch/threads/workers, scheduler/affinity/prefetch, driver count, embedding threads, initial cache state, and condition/seed order. No resource changes during paired timing; forced changes open a new segment.

Always preserve `total_context = per_slot_context * total_slots`; reduce slots before context, record impossible shapes `did_not_fit`, and never truncate tasks or silently lower context. T4 2×16K / L4 4×16K and tall 32K-with-fewer-slots are starting candidates only. Qwen3.5-9B, Qwen3-14B, vLLM AWQ/FP8, or other models always require separate profiles/probes.

Useful-work rules remain mandatory:

- One model-slot semaphore covers every model purpose; episode workers can perform tools/preparation without exceeding model capacity.
- One shared bounded CPU process pool handles source checks, conversion, static checks, statistics, and report generation; no nested or per-episode pools. External drivers form only a bounded fleet, not nested pools.
- Bounded I/O threads write local journals/artifacts and atomic Drive backups. Active state is local SSD; Drive cannot block a model-ready worker. Checkpoint durability requires size/SHA verification.
- RAM-bounded prefetch covers initial contexts, pinned source/data bundles, and validation, with required-before-prefetch priority, arrival aging, and cancellation at safe boundaries.
- MiniLM is CPU-resident, batched, single-instance in its driver, with capped Torch/tokenizer/BLAS/OpenMP threads. No default GPU embedding or duplicate per process.
- Overlap provisioning, CPU gates, public source checks, cache indexing, tools, and completed-phase reports where safe. Quiet fit/paired timing windows exclude unrelated builds/load.
- Record model-ready slot occupancy, allocated-CPU utilization during CPU-ready windows, ready-but-idle, queue/slot/migration/Drive lag, correct tasks/minute, and whole-phase wall time. The 95%/85% figures are tuning targets only; misses need evidence-based explanations, never artificial work.

The own matrix runs seeded blocks with Williams-square mode order, balanced condition/trial assignment, exact claims/resume, and replay before durable completion. Cache-pinned and work-conserving runs are separate matrices. Every unsupported/ineligible/unpaired/infrastructure/did-not-fit id is retained.

## Notebook cells owned by this part

Keep one project notebook and canonical shared cells. Add in dependency order:

1. `plumbline-public-gate` after `plumbline-triage-gate` (CPU): lock/schema checks, tiny public stand-ins, broker leases/replay, judge/user confounds, determinism formulas, and the no-live-report barrier. Real upstream package probes are explicit optional integration tests.
2. `plumbline-public-environment` (live setup): build/probe isolated environments and fetch/hash-check only missing pinned inputs. No benchmark starts on a failed probe.
3. `plumbline-bfcl-smoke`, then `plumbline-bfcl`; inspect a tiny multi-turn and memory sample before selected scored subsets.
4. `plumbline-tau2-smoke`, then `plumbline-tau2`; inspect local agent/user/both-judge routing and reference/null controls before selected subsets.
5. `plumbline-vllm-probe`, then `plumbline-determinism` only behind actual support/fit. Stop/restart llama.cpp around the separate runtime and preserve its frozen shape.
6. Extend `plumbline-autotune` with broker/public/condition dimensions before `plumbline-full-matrix`; rerun only a short frozen confirmation on resume. Ensure the approved `plumbline-power-plan` precedes the long cell.
7. Add `plumbline-full-matrix`, `plumbline-compare`, and `plumbline-report`, in that order, followed by canonical `steadyhand-server-stop` and `cleanup`.
8. Extend `tests/test_notebook_06.py` for exact cell order, real CPU public gate, and fake-backed live wiring including unsupported environments and Drive resume. Cells import no unavailable package into the core test process.

On a fresh/disconnected runtime, rerun from the top. Models/builds/data restore from hash-checked caches; completed exact units replay/resume; no keep-alive trick or post-GPU agent workflow is introduced.

## Durability and final record-only report

Use:

```text
local active state: /content/plumbline/
per-GPU evidence:   MyDrive/toolsmith/records/<gpu>/plumbline/
local final report: results/plumbline/                       # gitignored
```

A durable set includes experiment/public manifests, queue backup, run/attempt records, run/child journals/manifests, resolved conditions/seeds, final-state/action/oracle evidence, plan versions where applicable, recorded broker replies, triage/hand labels, power/gate configuration, metrics, resource samples, and frozen runtime identity. Raw private prompts/memory and credentials are excluded; only declared redacted/bounded evidence is mirrored.

`plumbline-report` writes `RESULTS.md`, `episodes.csv`, `tasks.csv`, `reliability.csv`, `metrics.json`, `comparisons.json`, `pass_k.svg`, `robustness.svg`, `failure_taxonomy.svg`, `utilization.svg`, and `determinism.csv` from retained records only. It writes no live result file without fitted capacity, parity, and completed live scored evidence. Sections:

1. Scope/architecture and Toolsmith/Steadyhand/Bulkhead/Tidemark/Waypoint boundaries.
2. Per-GPU coverage, source/model/package/data pins, fit/frozen configuration, and every not-run/unsupported/did-not-fit cell.
3. Own-suite pass@1 and full pass^k curves per mode, with clustered intervals, raw denominators, consistent-and-correct, and negative results.
4. Robustness bars for fault/environment/prompt conditions with clean denominators and every invalid/unpaired id.
5. Trajectory/resource consistency, calibration/AUROC/Brier, and separate compliance/harm/severity safety evidence.
6. Failure taxonomy, triage/user-simulator/grader agreement, suspicious flags, and links to exact worst/severe journals.
7. BFCL/τ² selected scopes, upstream evaluator semantics, local user/judge agreement, and no full-leaderboard conflation.
8. Determinism table separating serving and sampling variance, with explicit model/backend/capability support and did-not-fit cells.
9. Planning/model-call/token/latency/correct-throughput/resource costs, pinned versus work-conserving cohorts, and regression-gate outcomes.
10. Limitations, external references kept apart from measurements, and Day 7–10 handoff interfaces.

README status remains pending until a later user-requested update based on reviewed records; no automatic post-GPU evidence or Handoff workflow is added.

## Brief targets, caveats, and explicit stretch exclusions

The brief's pass^k curves, robustness improvements, high occupancy, a caught regression, judge/triage agreement, and serving-versus-sampling decomposition are evaluation goals, not expected numbers. Its external Rabanser/Miller/ReliabilityBench/ABC/τ²/BFCL figures and reported Colab rates never enter a Plumbline result table. Read the actual Colab resource panel; record observed wall time and metadata rather than claiming a price.

Outside the five core parts:

- Sequential/early-stop testing, kernel MMD/U-statistic trajectory tests, logprob-derived calibration, and a lambda/epsilon reliability surface.
- Saving failures as Day 8 training examples, an Inspect cross-harness comparison, or a C++/NumPy accelerated resampler without measured need.
- Optional Qwen3-14B simulator, vLLM high-concurrency matrix, SGLang, FP8, other models, Kaggle/RunPod/second-GPU execution, or co-resident simulator. Each needs a separate explicit environment/profile/fit.
- BFCL web search without an approved local backend, voice/multilingual/telecom/banking/entity extensions, or any official full-frame claim from selected subsets.

No stretch item can replace a missing core cell, hide an invalid task, or change the primary comparison.

## Ordered implementation tasks

1. Implement strict public/own manifests, inspected lock/file hashes, deterministic subsets, eligibility, and tiny legal stand-ins.
2. Implement the central slot-leased recording broker, bounded IPC/driver lifecycle, and no-effect replay barrier.
3. Implement BFCL native-chat/OSS translation, multi-turn/memory state capture, official scorer boundary, and single-instance CPU embeddings.
4. Implement τ² local agent/user/communication/NL routing, run/reward evidence, reference/null controls, and harness-failure classification.
5. Implement isolated vLLM capability/fit probes and the balanced serving/sampling experiment with explicit unsupported/did-not-fit outcomes.
6. Implement complete live phase orchestration, extended bounded autotune, powered full matrix, pairing/regression, mirrors, and record-only final report/charts.
7. Add notebook public/smoke/determinism/matrix/report cells and real/fake-backed tests while preserving shared sources and pending status.
8. Run exact final-tree checks and publish the implementation/pre-GPU Handoff as below. The user independently runs both GPUs; planning alone never publishes.

## Tests

- **Dataset/unit:** exact pins/hashes, duplicate/misaligned/secret-like/invalid rows, deterministic subsets, original positions, version non-comparability, and all excluded ids/reasons.
- **Broker:** every model purpose leased, bounded IPC/timeouts, no secrets in driver/config/logs, recorded-request exactness, no live call on replay, and one-response/error behavior.
- **BFCL integration:** native chat versus raw-completion mismatch covered; multi-turn tool ids/history, strict no-`eval` translation, state snapshots, official checker on tiny fixtures, memory prerequisite alignment, and batched single-instance MiniLM with capped threads.
- **τ² integration:** actual pinned `TextRunConfig`/runner/evaluator APIs in the isolated environment; agent/user/both judge models local; `ALL` reward bases including NL; normal versus invalid user stops; requested-scope denominators; and GT/null controls.
- **Determinism:** documented/source capability conflict retained, probe-gated support, temperature/seed/concurrency factorial identity, eight-way did-not-fit without context reduction, no llama/vLLM co-residency, and no variance claim without records.
- **Runner/replay/security:** balanced six-mode/four-condition units, crash/resume/mirror verification, no repeated external effects, no hosted fallback/web search, tamper fields exact, and no sandboxless execution where a tier is required.
- **Stats/runtime/report:** correct replay-clean autotune, frozen comparisons, no cross-policy/backend joins, bounded shared resources/no starvation, ready-window telemetry, and no live report from CPU/stand-in records.
- **Notebook:** exact ordered ids, AST/no outputs/null counts, byte-identical shared cells, secret handling, real public CPU gate, and fake-backed live cells with explicit unsupported outcomes.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_plumbline_datasets.py tests/test_plumbline_bfcl.py \
  tests/test_plumbline_tau2.py tests/test_plumbline_determinism.py tests/test_plumbline_live.py \
  tests/test_plumbline_eval_report.py tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After the final implementation and pre-GPU Handoff are remote-verified, use a fresh Colab T4 and a separate fresh Colab L4:

1. Pull the exact Handoff commit and run the notebook top to bottom. Authenticate only `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets/protected Drive. Drivers receive no secret. Check the actual resource panel; no price is assumed.
2. Verify Qwen3-8B Q4_K_M identity/hash, tokenizer/template parity, llama.cpp capabilities, free resources, total context, and the exact frozen scored shape. Other models are separate profiles.
3. Review all environment/source/data/model probes and hashes before public cells. No mismatch may trigger an upgrade, hosted model, web-search fallback, or missing-denominator score.
4. Inspect BFCL smoke raw turns/native calls/tool ids/state and memory embeddings before subsets. Confirm web-search exclusions and custom/subset labels.
5. Inspect τ² smoke agent, user, communication judge, and NL judge routes; confirm every reward basis ran, reference/null controls behave, and user-simulator/harness failures are not charged to the agent.
6. Review the vLLM documentation/source conflict and actual capability probe. Run determinism only if supported/fitted; retain `unsupported`, `inconclusive`, and `did_not_fit` outcomes and do not claim the requested eight-way cell when it did not run.
7. Inspect the approved power plan, all autotune candidates, and the full matrix's frozen identity before the long run. Review six modes/four conditions, raw pass^k denominators/intervals, reliability/safety, triage, all unpaired/infrastructure/unsupported ids, and negative outcomes.
8. Inspect model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive lag, and MiniLM threading. Treat 95%/85% only as targets and explain misses without manufactured work.
9. Keep cache-pinned, work-conserving, primary Q4_K_M, BFCL compatibility, and vLLM AWQ evidence in separate cohorts. Run `plumbline compare` only on compatible retained runs and inspect pair construction/gate configuration.
10. Disconnect and restore from Drive on a fresh kernel; verify exact unit reuse and model/tool/network/memory-free ordinary replay. Generate the final report, check every value against raw records, drain/hash-check mirrors, run stop/cleanup, and disconnect/delete the runtime.

## Acceptance criteria

- BFCL and τ² adapters use the inspected pins and actual APIs, with all agent/user/judge dependencies local and explicit subset/evaluator/version limitations.
- The vLLM experiment is capability- and fit-probed, separates serving/sampling variance only on real records, and never assumes T4/L4 or eight-slot support.
- The own matrix is powered, paired, frozen, resumable, and complete about negative/ineligible/unpaired/infrastructure outcomes; no task is shortened to fit.
- All model purposes are leased, resources are bounded/shared, CPU embeddings are single-instance/batched, Drive is off the critical path, and useful correct throughput is measured without artificial work.
- Reports come only from retained live records, preserve safety/failures/resource evidence, and never mix external figures, policies, backends, or subset/full claims.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed, pushed, and remote-verified before independent user runs. There is no sixth part or agent-owned post-GPU review/fix workflow.

## Pitfalls and explicit non-goals

- Do not point BFCL's raw completions client at a chat endpoint, use its untrusted string `eval`, hide parser/adapter differences, or call a custom subset an official score.
- Do not leave τ²'s hosted user/communication/NL defaults, skip NL while claiming `ALL`, route secrets through IPC, or count simulator/grader failures as agent failures.
- Do not infer batch-invariant support from a GPU name/document alone, compare AWQ with Q4_K_M as the same serving configuration, or force eight slots by reducing context.
- Do not delete hard/invalid/negative cases, manufacture utilization, create nested/per-episode pools, duplicate embedding models, or block model-ready work on Drive.
- Do not add the stretch sequential/kernel/logprob/surface/Inspect/training/C++ work, second simulator, extra benchmarks, or alternate serving stacks to core acceptance.

## Phase delivery and pre-GPU Handoff

This final part follows the implementation-only publication protocol; a planning-only update never triggers a commit/push.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables from those checks. A red check blocks publication.
3. Stage exact part-owned paths only with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, or tokens in commands/files/logs. Exclude results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Plumbline: implement part 5 reliability evaluation and write-up`; record the implementation SHA.
5. Write `Plumbline/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler/package/data settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; current limitations/skips/unrelated dirty paths/excluded optional work; and exact maintenance bootstrap/first test/cell/acceptance gate. Do not invent a part 6.
7. Commit only the Handoff as `Plumbline: hand off part 5 for GPU acceptance`, so implementation and Handoff SHAs are distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or infinite retry.
9. Once remote-verified, the five-part implementation is delivered for independent acceptance. `pushed_acceptance_pending` means live review is pending, not that another implementation phase is blocked.
10. The user reviews GPU results and bugs independently. Add **no** post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later request about a specific issue is a new task with its own checks and commits.
