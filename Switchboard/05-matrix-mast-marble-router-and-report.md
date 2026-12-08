# Part 5 — Frozen matrix, MAST/MARBLE, router, and write-up

**Track and source:** [Switchboard, Agent Track Day 7 of 10 (Nov 13, 2026)](https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/).
**Milestone / effort:** brief evenings 8–12: the 40-task × five-topology × three-family × K=4 matrix, 30 hand-labeled failed traces plus local-judge agreement, a train/test router, and three record-derived charts. The brief's 15–25 L4-hour / 23–49-unit estimate is planning context, never a local runtime or price result.
**Package / component:** `src/switchboard/eval/`, isolated public drivers, `notebooks/07_switchboard.ipynb`, and record-only reporting.
**Depends on:** [part 4](04-five-topologies-and-task-suite.md): all five topologies, suite/oracles/grid/queue/replay, and every earlier runtime/security/artifact contract.
**Concrete outputs:** powered frozen matrix and ledger ablation, calibrated MAST analysis, pinned MARBLE research/coding adapters, held-out rule router, heterogeneous-model probe option, and `RESULTS.md`/CSV/JSON/SVG only from retained live records.

## Outcome and scope

Answer when coordination helps, when it hurts, and what it costs on the same self-hosted model and tools. The main evidence is the declared Switchboard suite. MAST calibrates failure analysis; MARBLE supplies small external protocol checks, not an “overall” leaderboard claim. A router is evaluated only on held-out tasks after its configuration is frozen.

No paper figure, capacity example, utilization target, hypothetical budget, upstream score, or source-data count becomes a Switchboard result. Unsupported environments, `did_not_fit`, ineligible cells, infrastructure, missing labels, and unpaired ids remain visible.

## What already exists

- Parts 1–4 provide the actor/supervision/security/artifact/ledger/verifier layers, all five topologies, 40 main + five conflict tasks, durable topology records, and Plumbline statistics/runtime integration.
- `src/plumbline/stats.py`, `reliability.py`, `eval/metrics.py`: unbiased pass^k, paired/clustered inference, trajectory/resource consistency, power planning, and record-only metric patterns. `group_metrics` accepts generic rows; `compute_metrics`/`RunEvidence` are Plumbline-specific and are not fed forged Switchboard experiments.
- `src/plumbline/eval/audit.py`: hand-label agreement patterns; `src/plumbline/triage.py`: deterministic-first failure triage. MAST is a separate taxonomy and is not forced into Plumbline's five labels.
- `src/plumbline/eval/broker.py`, `eval/drivers/`: bounded line-JSON IPC, local-profile allowlists, recorded replies first, isolated `python -s -P` drivers, minimal environments, and no secret transport.
- `src/waypoint/eval/live.py`: hash-checked external environments, capability probes, phase status/evidence barriers, and record-only report conventions.
- `src/bulkhead/backends/`, `workspace.py`: private workspaces and proven execution for external drivers and generated code. Missing tier means `unsupported`, never host pytest/subprocess execution.
- `src/bulkhead/proxy.py`, `egress.py`: exact-authority, byte-capped network path for any approved research metadata fetch. Hosted LLM endpoints are never allowlisted.
- `src/plumbline/runtime.py`, `eval/tuning.py`: all-purpose admission, unscored correct-throughput autotune, and frozen scored configuration.
- `notebooks/06_plumbline.ipynb`: public-environment/smoke/subset/report pattern and canonical shared cells; `tests/test_notebook_06.py` supplies real/fake-backed public-cell testing style.
- `Plumbline/Handoff.md`: existing Plumbline operational state stays intact; Switchboard creates its own pre-GPU Handoff during implementation.

## What this part adds

```text
src/switchboard/eval/live.py                    # phase map, environment probes, frozen orchestration
src/switchboard/eval/matrix.py                  # full main matrix + separate conflict ablation
src/switchboard/eval/mast.py                    # MAST schema maps, local judge, agreement, replay
src/switchboard/eval/marble.py                  # MARBLE manifests, subsets, verdict recomputation
src/switchboard/eval/public_broker.py           # bounded recording broker and local model profiles
src/switchboard/eval/drivers/__init__.py        # isolated-driver flags/version
src/switchboard/eval/drivers/marble_driver.py   # pinned Engine/Config and LiteLLM broker shim
src/switchboard/eval/router.py                  # explainable rule fitting and held-out evaluation
src/switchboard/eval/failures.py                # MAST mix, verifier, redundancy, amplification tables
src/switchboard/eval/report.py                  # record-only Markdown/CSV/JSON/SVG
src/switchboard/eval/gates.py                   # matrix/public/router CPU gates and live barrier
src/switchboard/eval/heterogeneous.py           # optional separate two-server profile/fitting
evaluation/locks/switchboard.json               # MAST/MARBLE/data/model/package/driver hashes
evaluation/data/switchboard_mast_map_v1.json    # reviewed definition/name/category crosswalk
tests/fixtures/switchboard/public/             # tiny MAST/MARBLE stand-ins, no private trace corpus
tests/fixtures/switchboard/router/             # feature/outcome records with known split/regret
tests/test_switchboard_matrix.py
tests/test_switchboard_mast.py
tests/test_switchboard_marble.py
tests/test_switchboard_router.py
tests/test_switchboard_live.py
tests/test_switchboard_eval_report.py
tests/test_notebook_07.py
notebooks/07_switchboard.ipynb
results/switchboard/RESULTS.md                 # generated only from real live records; gitignored
Switchboard/Handoff.md                         # pre-GPU operational state, not a sixth plan
README.md                                      # measured claims only after independent user review
```

No core dependency changes. MAST data and MARBLE/Python/LiteLLM environments are evaluation-only. MARBLE requires an isolated Python >=3.9,<3.12 environment; use Python 3.11, not the repository's current interpreter. A package/API/hash probe failure is `unsupported`, never permission to upgrade, use a hosted judge, or execute outside the required sandbox.

## Inspected and pinned external interfaces

These identities were inspected on 2026-12-08 before proposing adapters. `evaluation/locks/switchboard.json` must carry the commits, file sizes/SHA-256s, direct package constraints, selected-data hashes, driver hashes, and any reviewed compatibility shims. Source counts are upstream facts, not run/success counts.

| Component | Exact inspected identity | Actual interface and adapter consequence |
|---|---|---|
| MAST source | `https://github.com/multi-agent-systems-failure-taxonomy/MAST`, commit `a70542e541b2104ef8fcd785778179e173fb8d70` | `taxonomy_definitions_examples/definitions.txt` SHA-256 `bfefa4f2c788fa1658f6879afa8a2b4577a027f224ce3e3b6ba0927dfd82f9ce`; `examples.txt` `3cf84f024eccecbb1f51deddae889bd8d14d55b539002665210555f00fe60964`; `llm_judge_pipeline.ipynb` `0a40d8e29d766f27eb0d436ee9d4d41b0da0777a05f540991a56e5154ef2e850`. The notebook builds an o1 chat call, requests 14 binary modes plus completion/evidence, and defaults missing parsed answers to `no`; Switchboard must use local constrained output and must **not** convert missing/invalid answers into `no`. |
| MAST human data | Hugging Face `mcemri/MAD` redirects to `mcemri/MAST-Data`, revision `95118ac951421753cf1deb87ddea3b01e693c41b` | `MAD_human_labelled_dataset.json`: 2,662,908 bytes, SHA-256 `30a0c4075078e9a1b8c39bc608d2b5156cc64c6bda1f6fd262786eb81ff4a286`, 19 traces with `round`, `mas_name`, `benchmark_name`, `trace_id`, `trace`, and per-mode three-annotator booleans. The full file is 199,574,367 bytes with LFS SHA-256 `d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f`; it is not needed for the human calibration subset. |
| MAST schema caveat | same sources | The repository judge uses 14 modes. Human rounds use different label sets: Round 1 has 18, Rounds 2–3 have 17, and only the four `Generlazability` rows have the same 14-position shape. Names/categories and the notebook's verification numbering also differ. Map by reviewed definition text/name/category, never annotation position alone; retain per-round/unmapped labels and do not claim all 19 share one schema. |
| MARBLE source | `https://github.com/MultiagentBench/MARBLE`, commit `8892e9cfb69282db568e6b018f2b1cd8eec31ba6` | `pyproject.toml` SHA-256 `642b91ab2d862a258126694d6cf86255c102bee962c9cc8e4fc47b723a17ccce`: package 0.0.1, Python >=3.9,<3.12, Pydantic ^2.9.2, LiteLLM ^1.52.1. Pin the isolated resolution explicitly (starting direct pin `litellm==1.52.1`) and probe it; never resolve whatever is newest during a run. |
| MARBLE engine | same commit | `Config.load` parses YAML; `Engine.start` dispatches `star`, `graph`, `chain`, `tree`; `main.py` accepts **`--config_path`**, while shipped scripts use `--config` and sometimes a directory. Driver invokes `python -s -P marble/main.py --config_path <exact file>` and records this launcher incompatibility rather than silently using broken scripts. Relevant SHA-256s: `main.py` `e9807d339dccb0f3c9d87cb0700142767c1b91c7fc094fc1eb5927121a4c7392`, `engine.py` `649867349144d057db96638275568186b67d379d3b07b5a1b4884d17e94c7c52`, `agent_graph.py` `ea4940c352ebeefe477e134fa1d27b2353a5d14de92875a2fda3481e5cf383a6`. |
| MARBLE model/evaluator | same commit | `llms/model_prompting.py` calls module-level `litellm.completion` and supports messages/tools/sampling; evaluator research/code-quality methods call it too, while `scripts/database/batch_eval.py` directly chooses `gpt-4o-mini`. The isolated driver replaces every model route with the local recording broker and checks no hosted default remains. Use actual broker usage, not upstream `token_counter` estimates. `model_prompting.py` SHA-256 `1d0a860256239876f2c4bfdae32dd0cd9be62315ffcbca88b751ea0fa8033de5`; `evaluator.py` `cc9234a9003792538acc5e01579f484d16446da696319cb0c34a7f3466990ad8`. |
| MARBLE research | same commit | `research_main.jsonl` has 100 source rows, 1,791,147 bytes, SHA-256 `1c7583f1ee0583ac12a625fb5c19de7b5983344dde89a2254c1782d6309310e9`; `profile_1.yaml` SHA-256 `59b9ec14332c48dfbe7bd88b667f3f898f951e50e311e86b9efa2e0e5f6d48b0`. Research tools can fetch paper/web metadata through `research_env.py` (SHA-256 `24d65b9ff111b7309e7ce37e4114799eed6efe78225f414c0943a8bca203b0d8`). Use exact approved caches or Bulkhead egress; no hosted LLM/web fallback. |
| MARBLE coding | same commit | `coding_utils/assets/benchmark.jsonl` has 100 source rows, 186,473 bytes, SHA-256 `5b2165d9ca80758c58cd42d889d3c4b8c6f658770652578bb81583a1ae65e90f`; `coding_config.yaml` SHA-256 `307431797921821c802b8d85a37e192cb81411a8e28db6294a1d317da9a88995`. `tester.py` calls in-process `pytest.main` and `subprocess.Popen`; `coder.py` writes files. The whole isolated driver therefore runs in a proven Bulkhead backend/private workspace, never directly on the host. |
| MARBLE database | same commit | `db_env.py` construction invokes `sudo docker compose down/up` and Docker logs; its documentation requires Docker/sudo. Record `unsupported:docker_sudo_required` on Colab and do not instantiate it. A local-Docker run is separate later work, not a silent core cell. |

### MAST local judge and agreement

`MAST_ADAPTER_VERSION = 1` fixes the 14 canonical FC1 design / FC2 inter-agent / FC3 verification modes from the inspected definitions and a reviewed `switchboard_mast_map_v1.json` crosswalk for every human round. Preserve raw annotator votes and majority labels; unmapped labels stay listed. Do not pool incompatible rounds as though their codes meant the same thing.

The local judge receives a bounded trace plus the pinned definitions and a declared example subset, never the whole 67 KB example file by default. Long traces are chunked with coverage evidence or marked `context_required`/`did_not_fit`; they are never truncated merely to fit. It emits closed JSON containing `task_completed`, one entry per canonical code with `present` and `evidence_refs`, and a bounded summary. Every positive label needs a trace event/line reference that exists. Malformed, missing, ambiguous, or unsupported evidence is `judge_invalid`/`infrastructure`, never `no`.

First the user hand-labels 30 failed Switchboard traces with event references. The local judge then labels those same traces. Report per-mode and per-category agreement, exact-set agreement, false-positive/false-negative counts, Cohen's kappa with its denominator, and every disagreement link. MAST's external o1 kappa and failure percentages are references only. CPU stand-ins and 30 synthetic labels test computation, never live agreement.

The 19 human traces provide a second small calibration set, with majority vote and per-round schema. Screening rejects or quarantines secret-like material; judge inputs remain local and raw traces are not mirrored into Git/reports. Reports carry hashes and bounded redacted evidence excerpts only. Ordinary replay serves recorded judge replies and recomputes agreement without model/network/trace mutation.

### MARBLE isolated research/coding adapters

`MARBLE_ADAPTER_VERSION = 1` declares deterministic small subsets in original order, every exclusion/reason, `requested_scope_subset`, and `official: false`. Research and coding run each applicable upstream `star`, `chain`, `tree`, and `graph` protocol through the pinned `Engine`, with all other case/model/tool/evaluator settings identical. These upstream protocols are not renamed as Switchboard's five topologies and are not merged into the main matrix.

The parent broker validates bounded request envelopes, leases agent slots for workers and judge slots for evaluator calls, invokes Toolsmith, and records replies by request hash/occurrence. The isolated driver patches LiteLLM's completion route in its own process and asserts every agent/evaluator model is a declared local profile. No `OPENAI_API_KEY`, other provider key, `HF_TOKEN`, or `LOCAL_KEY` is passed into the driver. Replay refuses an unrecorded request.

Every external driver runs with fixed argv, `PYTHONHASHSEED=0`, offline Hub settings, capped threads, a private writable workspace, and a proven Bulkhead backend. This contains coding's in-process pytest, generated code, file writes, and subprocesses. Research network access is denied unless its exact metadata authorities are declared through the egress policy; otherwise those cases are `unsupported:network_or_cache_unavailable`. Hash-checked cached metadata is preferred. Database cells remain `unsupported:docker_sudo_required` and never invoke the constructor.

Retain upstream outputs, communication/planning/task evidence, native model turns, final files, test outcomes, evaluator responses, and official-verdict inputs. Recompute success and task/evaluator fields from that evidence and mark disagreement `harness_failure:replay_mismatch`. Invalid predictions stay in the selected denominator; upstream/infrastructure errors do not become zero-score predictions. Several scores use a local Qwen judge instead of upstream hosted judges, so the report names that change and rejects direct official-score comparability.

## Frozen main matrix and conflict ablation

Capacity always preserves `total_context = per_slot_context * total_slots`. T4 2×16K and L4 4×16K are starting candidates only, with 32K tall configurations; reduce slots before context and record impossible required shapes `did_not_fit` rather than shortening a task or trace.

The declared full main grid is 40 tasks × five topologies × K=4 = **800 planned units**, partitioned for reports into `parallel`, `sequential`, and `tool_heavy`. The separate ledger ablation is five conflict tasks × ledger off/on × K=4 = **40 planned units**. These are planned dimensions, not completed local or live runs. The user may reduce task/K scope after reviewing the hypothetical power plan, but the result is then a declared subset, never called the full matrix.

Before scoring:

1. Run `switchboard-power-plan` using Plumbline's hypothetical `power_analysis`; record assumptions, budget, detectable effect, Monte Carlo error where applicable, and the user's approved scope. Do not infer observed effects.
2. Complete the bounded unscored autotune on representative topology/verifier/ledger/public-driver work. Include slot-at-fixed-context, batch/ubatch, llama.cpp threads, episode workers, control policy, CPU/I/O workers, scheduler/prefetch, external driver count, and CPU embedding threads where used. Rank correct replay-clean tasks per minute and whole-candidate wall time.
3. Freeze model/GGUF/tokenizer/template/protocol, code/data locks, KV/cache, slots, batch, threads, workers, scheduler/affinity, prefetch, equal token/call budgets, driver count, seed/topology order, and initial cache state. Scored cells require the exact hash. A forced change opens a new segment; nothing changes during a paired timing comparison.

`pinned` cache measurement and `work_conserving` throughput are separate matrices. No result combines cache hits from one with speed/occupancy from the other. Record CPU, allocated CPU, GPU, RAM, VRAM, disk, queues, slot/migration/eviction, actor waits, external-driver queues, and Drive lag. Measure model-ready slot occupancy, allocated-CPU utilization during CPU-ready windows, ready-but-idle, correct tasks/minute, and whole-phase wall time only on relevant ready windows. The 95%/85% figures are tuning targets only, never outcomes or reasons to fabricate work.

Every unit is replay-verified before its durable commit and object-first/manifest-last Drive mirror. Unknown effects never rerun. All unpaired, unsupported, ineligible, `did_not_fit`, infrastructure, and missing-evidence ids are listed. The budget ladder runs separately under declared cap segments and is never mixed with equal-cap timing pairs.

## Held-out rule router

`ROUTER_CONFIG_VERSION = 1` uses only the 40 main tasks. Before inspecting topology outcomes, split them deterministically into 20 training and 20 held-out tasks, stratified by family, and hash the split. Conflict tasks and public benchmarks never enter fitting.

Features are explainable and available before selection: lead PlanIR estimated parallel width, sequential dependency/constraint depth, actual available tool count, declared task family, and single-agent pass rate for that family computed from **training runs only**. Held-out outcomes, wall time, slot telemetry, and target-topology scores cannot be features.

Fit a small explainable threshold/rule grid on training data with a declared success-versus-token objective and tie-break rule. The paper's capability/saturation figures are not learned defaults. Freeze the rule, feature schema, training statistics, objective, and split hash before test evaluation. For each held-out task, use the router's selected topology and look up that topology's already recorded equal-cap matrix outcome; no extra model run is needed for this counterfactual evaluation.

Report held-out success, tokens, correct tasks/minute where wall evidence is compatible, regret against the best recorded topology, and paired comparisons against `always_sas` and the declared `always_orchestrator` team rule with intervals/unpaired ids. “Beats both always-single and always-team” is a target to test, not an acceptance assumption; an inconclusive or losing router is reported honestly. A learned logistic/classifier router is stretch-only.

## Optional heterogeneous model profile (not primary evidence)

Qwen3-8B Q4_K_M remains the only primary comparison. The brief's optional Qwen3-4B second-server experiment requires its own profile, fitting, tokenizer/template/protocol, and two-server scheduler identity. Inspected pins for that separate option:

- `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c`; config SHA-256 `8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a`, with 36 layers, 8 KV heads, head dimension 128, and 40,960 positions.
- `Qwen/Qwen3-4B-GGUF` revision `bc640142c66e1fdd12af0bd68f40445458f3869b`; `Qwen3-4B-Q4_K_M.gguf`, 2,497,280,256 bytes, LFS SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`.

Use the actual GGUF size/config to construct a distinct `ModelSpec`; do not borrow Qwen3-8B weights or call this Qwen3.5. Probe both orientations: 8B lead/verifier + 4B workers and 4B lead/verifier + 8B workers. Each llama-server needs its own fit, and the global admission key is `(server_id, slot_id)`, never two colliding numeric slot ids. Combined VRAM/RAM/disk and simultaneous decode are measured. If both servers cannot coexist at required per-slot contexts, record `did_not_fit`; do not simulate a heterogeneous team sequentially. These records never join the homogeneous matrix. Qwen3.5-9B, vLLM/SGLang, LoRA adapters, Kaggle two-T4, and RunPod profiles are outside core acceptance.

The source's 8K/20-GB VRAM sketch, external model-quality claims, and Colab rates are not plan outcomes. Read the live resource panel before sessions; the 15–25 L4-hour estimate and budget warning guide user planning only.

## Notebook cells owned by this part

Keep one notebook and canonical shared cells. Add in dependency order:

1. `switchboard-eval-gate`, `switchboard-public-gate`, `switchboard-router-gate`, and `switchboard-power-plan` after `switchboard-suite-gate` and before live cells. They cover estimator/matrix/replay, MAST/MARBLE stand-ins, router split/regret, and hypothetical power only.
2. `switchboard-public-environment`: provision/hash-check/probe MAST/MARBLE isolated inputs and sandbox/backend support; failed probes record `unsupported`, never a score.
3. Final `switchboard-autotune`: extend the unscored workload with matrix/verifier/public roles and freeze the winner before any scored cell. A cached winner gets one measured confirmation, not silent reuse.
4. `switchboard-matrix` (scored declared full/subset), then `switchboard-ledger-matrix` (separate ablation), and `switchboard-budget-curve` (separate cap segments).
5. `switchboard-mast`, `switchboard-marble`, and `switchboard-router`, each with raw-record review before report generation. MAST's 30 user hand labels and public-environment support are explicit gates.
6. `switchboard-report`: record-only three headline charts plus all supporting tables, followed by canonical `steadyhand-server-stop` and `cleanup`.
7. Optional `switchboard-heterogeneous-probe` only behind the separate Qwen3-4B profile and two-server fit; it cannot block or alter the primary matrix.
8. Extend `tests/test_notebook_07.py` for exact order, real CPU gates, and fake-backed unsupported/supported public paths, Drive resume, replay, secrets, and no-live-report barriers.

## Durable evidence and final record-only report

Use:

```text
local active state: /content/switchboard/
per-GPU evidence:   MyDrive/toolsmith/records/<gpu>/switchboard/
local final report: results/switchboard/                       # gitignored
```

Durable sets include frozen manifests/grid/power plan, queue backups/events, parent/child journals/manifests, Brief/ledger/verifier records, artifact handles/catalogs/grants, model broker recordings, public source/config/data hashes, final-state/oracle evidence, MAST hand labels and judge replies, MARBLE verdict evidence, router split/config, resource samples, and mirror manifests. Raw private prompts/memory/traces, generated models/embeddings/DBs/blobs/slot snapshots, notebook outputs, and credentials are not committed.

`switchboard-report` writes `RESULTS.md`, `episodes.csv`, `tasks.csv`, `topology.csv`, `metrics.json`, `comparisons.json`, `mast.csv`, `router.json`, `success_by_topology.svg`, `tokens_vs_success.svg`, `mast_failure_mix.svg`, and `utilization.svg` only from retained live records with fitted capacity, tokenizer parity, and a complete scored phase. Otherwise it writes nothing (CPU controls may produce a separately named control report). Required sections:

1. Scope, architecture, per-GPU coverage, model/data/package pins, frozen shape, and every not-run/unsupported/did-not-fit cell.
2. Topology-by-family success and pass^k with raw denominators, clustered intervals, and negative results.
3. Tokens/calls/wall, overhead, efficiency, correct tasks/minute, redundancy, and error amplification with pair construction.
4. Ledger off/on conflicts, verifier catch/false-reject, safety/taint/duplicate effects, and stale results.
5. MAST category/mode mix, hand-label agreement/disagreements, schema-version caveats, and exact failed-trace links.
6. MARBLE selected research/coding scopes/protocols/local-judge changes, with database and environment limitations.
7. Router split/features/rule, held-out success/cost/regret and always-single/always-team comparisons.
8. Model-ready/CPU-ready utilization, ready-but-idle, whole-phase wall time, queue/slot/migration/Drive lag, and target misses explained from evidence.
9. Pinned versus work-conserving and homogeneous versus optional heterogeneous evidence, kept separate.
10. Limitations, external figures kept apart from results, excluded stretch work, and independent user review checklist.

README remains pending until a later user-requested update based on reviewed records; there is no automatic post-GPU evidence or Handoff workflow.

## Brief targets, caveats, and stretch exclusions

Headline targets are a topology/family interval table, one demonstrated team win and loss, ledger on/off evidence, verifier catch rate, and a router that beats both fixed rules. None is promised. External Anthropic/Google/MAST/OneFlow/MARBLE figures and reported Colab prices remain citations, never local results.

Outside the five core parts:

- Asynchronous lead steering/cancellation, cross-agent KVComm/TokenDance transport, a learned classifier, debate as a sixth topology, and a local A2A HTTP worker boundary.
- C++/io_uring actor core, role LoRA training, vLLM/SGLang serving, other models, and second-GPU/Kaggle/RunPod execution. Part 2's role tags merely leave room for future adapters.
- `Who and When` automated failure attribution, MARBLE Database/Docker, full official MARBLE/MAST benchmark claims, and unreviewed full-trace upload/mirroring.
- Automatic post-GPU analysis, a post-GPU Handoff, or an agent-owned GPU bug-fix cycle.

No stretch item can replace a missing core cell, hide invalid/negative cases, or change the primary comparison.

## Ordered implementation tasks

1. Implement phase map/live evidence barrier, approved power plan, final bounded autotune/freeze, full/conflict matrices, and durable replay/mirrors.
2. Implement MAST crosswalk/screening/local judge, 30-label agreement, replay, and failure-mix metrics.
3. Implement MARBLE isolated broker/driver, research/coding subsets and four protocols, local judges, verdict recomputation, and explicit database/environment refusals.
4. Implement frozen held-out rule router and record-derived comparisons.
5. Implement optional separate two-server Qwen3-4B fit/probe without touching primary identity.
6. Implement final record-only report/charts, notebook public/matrix/router cells, and real/fake-backed tests.
7. Run exact final-tree checks and publish the implementation/pre-GPU Handoff as below. The user independently runs both GPUs; planning alone never publishes.

## Tests

- **Matrix/unit/integration:** declared 800+40 dimensions, scope labels, Williams order, frozen-shape violations, equal-cap pairing, every excluded outcome, crash/resume, unknown effects, and no repeated completed unit.
- **MAST:** exact pins/hashes, per-round crosswalk, no positional schema mix, evidence refs required, invalid judge never becomes `no`, 30-label agreement/kappa/zero denominators, secret screening, and replay with no model/network.
- **MARBLE:** actual isolated package probes, `--config_path` launcher, all four protocol routes, local agent/evaluator models, no hosted defaults/secrets, sandboxed pytest/subprocess, research network refusal, Docker refusal, verdict recomputation/tamper fields.
- **Router:** split fixed before outcomes, no test leakage, feature/training-only statistics, frozen rule, known regret/comparisons, and losing/inconclusive outcomes not rewritten as wins.
- **Runtime/security/evaluation:** every call leased, two-server ids never collide, bounded shared resources, no nested/per-episode pools, CPU embeddings single-instance/capped where used, Drive off critical path, and ordinary replay with no external effect.
- **Report/notebook:** no `RESULTS.md` from CPU/stand-ins, three charts only from records, external figures excluded, exact cell order/AST/no outputs/shared cells/secrets, and real/fake-backed public/live paths.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_switchboard_matrix.py tests/test_switchboard_mast.py \
  tests/test_switchboard_marble.py tests/test_switchboard_router.py tests/test_switchboard_live.py \
  tests/test_switchboard_eval_report.py tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Environment-gated integration tests use `SWITCHBOARD_MARBLE_PYTHON` and `SWITCHBOARD_EVAL_CACHE` pointing to the locked Python 3.11 environment/cache. Their skips and actual counts are recorded in the Handoff; they are never replaced with a download during the core test suite.

## Required live verification (user-run only)

After final implementation and pre-GPU Handoff are remote-verified, use separate fresh Colab T4 and L4 sessions:

1. Pull the exact Handoff commit and run top to bottom with secret-name-only authentication. Check the actual resource panel; no price/runtime is assumed.
2. Verify Qwen3-8B Q4_K_M identity/hash, tokenizer/template parity, llama.cpp capabilities, free resources, total context, equal caps, and frozen scored shape. Other models are separate profiles.
3. Review the hypothetical power plan and approved scope, every autotune candidate, and frozen identity before the long matrix. Do not call a reduced grid the full 800-unit matrix.
4. Inspect main-matrix raw success/pass^k denominators, all topology/family cells, tokens/calls/wall, overhead, redundancy, error amplification, every unpaired/infrastructure/unsupported id, and negative outcomes.
5. Inspect the separate conflict ablation and verifier records: prevented/caught/missed/false conflicts, stale results, catch/false-reject rates, and independent positive controls.
6. Review model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time, CPU/GPU/RAM/VRAM/disk, queue/slot/migration/Drive lag, and any external driver/embedding threads. Treat 95%/85% only as targets.
7. Supply/review the 30 failed-trace hand labels before `switchboard-mast`; inspect every judge route/evidence ref, disagreement, kappa denominator, and per-round MAST mapping. Do not use missing output as `no` or external o1 agreement as local agreement.
8. Review MARBLE environment/source/data/driver hashes and the actual backend before research/coding. Inspect local agent/evaluator routes, four protocol manifests, sandboxed generated-code tests, subset labels, and verdict recomputation. Database remains unsupported without separate Docker work.
9. Inspect router split/features/frozen rule before held-out results; check train-only family statistics, held-out success/cost/regret, and always-single/always-team comparisons without requiring a win.
10. Keep pinned, work-conserving, primary Q4_K_M, public-subset, and optional Qwen3-4B two-server evidence in separate cohorts. If the heterogeneous probe runs, inspect simultaneous fit/decode and `(server_id, slot_id)` admission; never merge it into the primary matrix.
11. Disconnect and restore from Drive on a fresh kernel; verify exact unit reuse and model/tool/network/memory-free ordinary replay. Generate the final report and check every chart/value against raw records.
12. Drain/hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, disconnect/delete the runtime, and retain suggested ids `sb5-matrix-<gpu>-<shape>[-wc]`, `sb5-ledger-<gpu>-<shape>`, `sb5-mast-<gpu>`, `sb5-marble-<gpu>-<shape>`, and `sb5-router-<gpu>` with all manifests, journals, metrics, resource samples, and reports. Update README only in a later separately requested task.

## Acceptance criteria

- The matrix is powered, frozen, paired, resumable, and explicit about full/subset scope and every negative/ineligible/unpaired/infrastructure outcome; no task or trace is shortened to fit.
- MAST uses reviewed mappings and evidence-citing local judgments with real hand-label agreement; MARBLE uses inspected pins, local model routes, sandboxed execution, and honest environment/subset limitations.
- Router training/frozen evaluation has no held-out leakage and reports wins, losses, and inconclusive comparisons alike.
- All model purposes are leased, resources bounded/shared, Drive off the critical path, and ordinary replay has no external effects. Reports come only from retained live records.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed, pushed, and remote-verified before independent user runs. There is no sixth part or agent-owned post-GPU review/fix workflow.

## Pitfalls and explicit non-goals

- Do not give a topology more budget, call upstream/source counts local results, mix matrix/conflict/public cohorts, hide invalid predictions, or claim a full benchmark from a subset.
- Do not map MAST labels by position across rounds, default invalid judgments to `no`, mirror private traces, call LiteLLM's hosted defaults, use upstream token estimates as actual usage, or run MARBLE code/Docker on the host.
- Do not train/tune on held-out tasks, require the router to win, merge heterogeneous/pinned/work-conserving evidence, or lower per-slot context to force a model/server fit.
- Do not add the stretch async lead, cross-agent KV transport, learned classifier, debate, A2A, C++ core, LoRA, alternate serving stack, Database/Docker, or second-GPU work to core acceptance.
- Do not add a post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, or agent-owned GPU bug-fix cycle.

## Phase delivery and pre-GPU Handoff

This final part follows the implementation-only publication protocol; a planning-only update never triggers a commit/push.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables from those checks. A red check blocks publication.
3. Stage exact part-owned paths only with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops, or tokens in commands/files/logs. Exclude results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Switchboard: implement part 5 matrix MAST MARBLE router and report`; record the implementation SHA.
5. Write `Switchboard/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler/package/data settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; current limitations/skips/unrelated dirty paths/excluded optional work; and exact maintenance bootstrap/first test/cell/acceptance gate. Do not invent a part 6.
7. Commit only the Handoff as `Switchboard: hand off part 5 for GPU acceptance`, so implementation and Handoff SHAs are distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or infinite retry.
9. Once remote-verified, the five-part implementation is delivered for independent acceptance. `pushed_acceptance_pending` means live review is pending, not that another implementation phase is blocked.
10. The user reviews GPU results and bugs independently. Add **no** post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later request about a specific issue is a new task with its own checks and commits.
