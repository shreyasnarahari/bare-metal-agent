# Waypoint Handoff

Canonical operational state for a fresh Waypoint session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, the next numbered plan, Git status, and recent history before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending` for part 2 (and still for part 1). Independent live T4/L4 review of parts 1 and 2 is pending; it does **not** block part 3.
- **Current phase:** part 2 ([PlanIR, constrained planning, static checks, policy preflight](02-planir-grammar-and-static-checking.md)) implemented and CPU-verified. Next unfinished implementation: [part 3](03-execution-modes-and-dag-scheduler.md), `plan_solve`, `rewoo`, and `dag` with safe streaming intake and the ready-set scheduler.
- **Base commit:** `ba68a33c3d4b175ff8f602d000584203a3634df6` (the part 1 Handoff commit; `main` and `origin/main` matched before implementation).
- **Implementation commit:** `7fbd73ad1fcdb68642e8dab10537662c60517d99` (`Waypoint: implement part 2 typed plans and preflight`).
- **Previous Waypoint Handoff commit:** `ba68a33c3d4b175ff8f602d000584203a3634df6` (`Waypoint: hand off part 1 for GPU acceptance`). **This Handoff commit:** the commit that last touched this file; find it with `git log -1 -- Waypoint/Handoff.md`.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch.
- **Written (UTC):** 2026-12-01T09:22:58Z.
- **Live evidence:** no Waypoint T4/L4 session has run (neither part 1 nor part 2 cells). No model accuracy, first-plan rate, latency, throughput, utilization, cache, or cost result exists or is claimed.

## Delivered in part 2

### Paths

```text
src/waypoint/planir.py          # immutable Plan/Node/Argument/Ref/OutputDecl/Postcondition/PlanBudget, Diagnostic, ceilings, codes
src/waypoint/plan_schema.py     # PLAN_IR_SCHEMA_VERSION = 1, closed PLAN_RESPONSE_SCHEMA, assert_supported, compile_plan_grammar, schema_problems
src/waypoint/types_check.py     # RFC 6901 pointers, $defs inlining, select/items_for_fanout, sound compatible(), subtask output subset
src/waypoint/tool_contracts.py  # reviewed WaypointToolContract table (effect/resource/check tools/rate limits), contract_problems
src/waypoint/preflight.py       # PreflightContext, planning_task_policy, preflight() (PolicyEngine dry runs), taint_lineage
src/waypoint/check.py           # PlanCheck (8 passes), TaskBudget/Spent, CheckResult, policy presets, fixture evaluator
src/waypoint/planner.py         # PlannerConfig, two profiles, Planner, ToolsmithPlannerModel, leasers, PlanningRun, ScriptedLlamaClient
src/waypoint/journal.py         # + planning_started/planner_attempt/plan_checked/policy_preflight/plan_committed/planning_finished
src/waypoint/replay.py          # + RecordedPlanner, replay_planning(_run), ReplayMismatch, handler_counting_registry
src/waypoint/runtime.py         # + WaypointRuntime.leased(), ModelCallCap, optional purpose_limits
src/waypoint/eval/tuning.py     # + planner_concurrency_dimension, evaluate_planner_candidate, tune_planner_concurrency, PlannerFrozen
src/toolsmith/api.py            # chat_stream(request, *, id_slot=None): optional slot pin; default path unchanged
tests/fixtures/waypoint/plans/*.json        # 4 valid plans + 47 planted defects, each with its exact expected diagnostics
tests/fixtures/waypoint/planner_turns.json  # synthetic protocol turns (hand-written; never model evidence)
tests/test_waypoint_planir.py, test_waypoint_check.py, test_waypoint_preflight.py, test_waypoint_planner.py,
tests/test_waypoint_replay.py (+ planning replay), test_api.py (+ streaming slot pin), test_notebook_05.py, waypoint_support.py
notebooks/05_waypoint.ipynb (waypoint-plan-gate, waypoint-planner-probe, autotune planner pass), README.md, Waypoint/Handoff.md
```

No dependency was added. No Steadyhand, Bulkhead, or Tidemark source file changed. The one Toolsmith change is the optional `id_slot` keyword on `chat_stream`/`_stream_completion`; without it the upstream settings, SSE lines, and recorder record are byte-identical (tested).

### Interfaces and invariants

- **PlanIR v1.** Envelope `{plan_version, goal, nodes, budget}`; `plan_version` is the revision (1 for a first plan), `PLAN_IR_SCHEMA_VERSION = 1` is part of `Plan.sha256` (`canonical_hash({"plan_ir_schema_version": 1, "plan": ...})`). Node fields `id, goal, kind(tool|subtask), tool, args, deps, effect(read|write|irreversible), resource, checks, outputs, post, alternatives`. `Argument = {name, literal_json, ref}` (exactly one set), `Ref = {node, pointer, many}`, `OutputDecl = {name, schema_json}`, `Postcondition = {check(exists|non_empty|equals|not_equals|judge), pointer, value_json, description}`. A ref pointer's first token names an output: a tool node has exactly one, `result`, typed by `registry.result_schema(tool)` (a declaration is `output_override`); subtasks declare theirs in the reviewed subset. `many=true` must select a non-nullable array; each item feeds one instance, and that node's outputs become arrays. Ceilings: 64 KiB canonical plan, 32 nodes, depth 16, 16 args/deps, 8 checks/outputs, 4 KiB literals (depth 8), 4 KiB schemas, 8-token pointers, budget ceilings `max_llm_calls ≤ 256`, `max_tool_calls ≤ 512`, `max_wall_s ≤ 3600`, `max_replans ≤ 8`.
- **Grammar.** The closed response schema uses only closed objects (all fields required), scalar types and enums, inline arrays, and `anyOf [X, null]`; schema sha256 `d02de7b3d84cac9248e1104d3ab2d79ac2da00b2bb07127f00f51379bf7246b6`. Its grammar compiles for `qwen3` and `qwen35` (identical text, 62 rules). `$ref`, `pattern`, `oneOf`, general `anyOf`, `const`, open objects, type lists, and itemless arrays are refused explicitly (`SchemaNotSupportedError`), never silently accepted.
- **PlanCheck.** `PlanCheck.check(candidate, registry, task_policy_or_context, task_budget, *, spent, round)` is pure (no file, socket, process, clock) and runs envelope, graph, references, types, effects, ordering, policy, and budget passes; diagnostics are sorted by pass, node, field, code and never echo literal values (a secret-like candidate records only `secret_like_value`). Codes: `envelope_invalid plan_version empty_goal bounds_exceeded bad_id duplicate_id bad_name duplicate_argument duplicate_output kind_mismatch argument_form duplicate_alternative secret_like_value dangling_ref forward_ref duplicate_dep cycle ref_not_dep bad_pointer unknown_output fanout_ambiguous unknown_tool unknown_argument missing_argument invalid_literal type_mismatch unsupported_type fanout_invalid output_override invalid_output_schema invalid_postcondition missing_contract contract_mismatch effect_mismatch missing_resource resource_mismatch irreversible_unchecked check_not_applicable irreversible_before_verify check_not_upstream policy_deny policy_ask irreversible_not_gated deferred_ref_invalid budget_exceeded`. A plan is accepted only with no diagnostic. Unknown tools are reported once (their unknown output types are not re-reported).
- **Types.** `compatible(source, destination)` is sound, not complete: a nullable source never fits a non-nullable argument, a free string never fits an enum, unprovable destination keywords (`minimum`, `pattern`...) are refused unless the source is an enum whose every member validates. Runtime values must be validated again in part 3.
- **Tool contracts** (`CONTRACTS_VERSION = 1`, sha256 joins the run identity): store reads (`get_order`, `get_customer`, `list_payments`, `get_ticket`, `search_orders`) are `read`; `create_ticket`, `add_order_note`, `set_ticket_status` are `write`; **`issue_refund` (checks `get_order`/`list_payments`) and `cancel_order` (checks `get_order`) are `irreversible`**; `run_python`/`run_shell` are `write` on `workspace:out` with `max_concurrency=1`. Resource labels are `<kind>:<literal key>` or `<kind>:*` for a ref key. `contract_problems` checks each contract against `ToolPolicy` and `SecuritySpec` (a read must be `Effect.READ` with no sink).
- **Preflight.** `PolicyEngine.decide` with `via="policy"` per tool node (no handler, no I/O). Known-argument hashes equal the runtime gate's `decode_for_policy` hash; ref arguments are omitted and named (`deferred`), hashed as `{"known": ..., "deferred": [...]}`, so no grant from a preflight can cover a substituted value. DENY → `policy_deny`; a known ASK → `policy_ask` with its exact requested grant (`permission_required`); ungated irreversible tools → `irreversible_not_gated`; a deferred argument whose static type a task rule cannot read, or whose enum members all violate the rule's bounds → `deferred_ref_invalid`. Nodes with a false read label (or unknown/uncontracted tools) are `skipped`; a missing `SecuritySpec` is still decided (Bulkhead's `bulkhead.spec.missing` DENY). Subtasks are `subtask` (authorized per call at runtime). Taint: a node's `taint_before` is untrusted when any ref source (transitively) produced untrusted output (tool `output_trust`; subtask outputs always untrusted) or the task starts untrusted; the source ids are recorded.
- **Planner.** `PlannerConfig(profile, model, prompt_version="planir-v1.0", max_plan_bytes=65536, max_plan_tokens=2048, max_notes_tokens=1024, max_notes_chars=2000, feedback_rounds=2, seed=0, temperature=0.0, streaming=False)`; prompt sha256 `c45ec415751a69641e68cafaef089d40e87ae8b33c2c4686d81ca3db220ec035`. `constrained`: one `enable_thinking=false`, `tools=[]`, `tool_choice=None`, strict `json_schema` request per round. `two_stage_thinking`: one `enable_thinking=true`, no-tool, unconstrained notes call (visible content bounded to `max_notes_chars`; reasoning only hashed), then the same constrained call with the notes appended. Every call holds a `Purpose.PLANNER` slot lease (an `agent` slot) under the caller's owner and is pinned with `id_slot`; `streaming=True` uses `chat_stream(id_slot=...)`. Outcomes: `committed`, `candidate_truncated`, `candidate_invalid`, `unsupported_schema`, `planner_unavailable` (infrastructure, never a semantic plan), `budget_exhausted` (cap, or no room left for a final answer), `plan_invalid` (feedback exhausted), `policy_denied`, `permission_required`. Policy diagnostics are terminal, never fed back. Feedback sends the last candidate plus ≤ 20 diagnostics. `first_plan_valid` = round 0 accepted with 0 Toolsmith repairs; a repaired round-0 candidate is `first_candidate_repaired` instead.
- **Journal** (version stays 1; additive): `planning_started`, `planner_attempt` (+ volatile `timings`, `lease`), `plan_checked` (≤ 128 diagnostics, `diagnostic_count`), `policy_preflight`, `plan_committed`, `planning_finished`. `plan_committed` needs an accepted `plan_checked` for the same hash, occurs at most once per planning, and its canonical plan must rebuild its hash; a planning must finish before its unit or the run. Forbidden keys (`prompt`, `messages`, `reasoning`...) and secret-like values are refused. Part 1 journals still read and replay unchanged.
- **Planning runs.** `build_planning_manifest` (mode `planning_only`; `plan_ir` holds schema/planner/check-bounds/contracts hashes, `task_policy` the preflight-context hash) and `PlanningRun` (`manifest.json`, `run.jsonl`, `planner_calls.jsonl` with each call's sanitized reply: candidate text, visible notes, usage, repair count; never prompts or reasoning). A finished run refuses reuse; an interrupted planning is abandoned and re-planned under a new attempt id.
- **Replay.** `RecordedPlanner` serves a reply only when planning id, stage, round, profile, request sha256, prompt sha256, and schema sha256 all match. `replay_planning_run` re-runs the real planner, PlanCheck, and preflight with no model, tool, socket, or process, and raises `ReplayMismatch(seq, event, field)` for an edited candidate, diagnostic, ref, or verdict; missing or orphan recordings fail too.
- **Runtime.** `WaypointRuntime.leased(owner, purpose, *, cap)` is the single admission path (cap → optional `purpose_limits` semaphore → slot lease); `PurposeLeasedClient` uses it with unchanged behavior. `stats()` adds `purpose_limits`.
- **Autotune.** After the ReAct shape is frozen (its hash is unchanged), `planner_concurrency_dimension` tries planner calls on every agent slot (default) and on one slot, ranked by semantic planner outcomes per minute (eligible: no infrastructure outcome, every planning replays; ties keep the default), and `freeze_planner` writes `PlannerFrozen {base_sha256, policy, planner_concurrency}` to `autotune/<shape>-<affinity>-planner-frozen.json`.

## CPU verification on the exact implementation tree

```bash
.venv/bin/python -m pytest tests/test_waypoint_planir.py tests/test_waypoint_planner.py \
  tests/test_waypoint_check.py tests/test_waypoint_preflight.py tests/test_waypoint_replay.py \
  tests/test_api.py tests/test_notebook_05.py
# 191 passed in 51.0s (no skips on this host)
.venv/bin/python -m pytest
# 2691 passed, 54 skipped, 1 failed in 974.9s: the pre-existing tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs
.venv/bin/python -m compileall -q src tests   # passed
git diff --check                               # passed (new files checked with intent-to-add)
```

The one failure is pre-existing and unrelated: `notebooks/01_toolsmith.ipynb` holds saved error outputs, and its blob `968b774793fd807be49ab4fd099509bc1f4a4bef` is identical to the base commit (the part 1 Handoff records the same failure). The 54 skips are the existing environment-gated AgentDojo and Bulkhead integration tests. All of part 1's Waypoint suites (`test_waypoint_tasks`, `test_waypoint_react`, `test_waypoint_runtime`, `test_waypoint_replay`) pass unchanged with the runtime's new `leased()` admission path.

The notebook CPU gates ran for real inside `tests/test_notebook_05.py`: `waypoint-cpu-gate`, `waypoint-baseline-gate` (73 units, every unit replayed), and the new `waypoint-plan-gate`: both protocol grammars compiled, contracts consistent, Toolsmith's thinking-plus-grammar refusal confirmed, all 51 plan fixtures matched exactly, ten synthetic planner cases through a real `ToolsmithService` with every call slot-leased (constrained = one grammar call, two-stage = notes then grammar), every planning replayed, and zero tool calls through a handler-counting registry. The live cells (planner probe and the autotune planner pass included) ran end to end against fakes. These are control-plane checks on hand-written synthetic turns, not model or live-hardware results.

## Pending T4/L4 evidence

Nothing below has run. On separate fresh Colab T4 and L4 sessions: everything pending from part 1 (capacity, `/slots`/`id_slot`, tokenizer parity, autotune, scored ReAct baseline, utilization, resume, report), plus the part 2 planner probe (both profiles on `wp_lin_status_01` with Qwen3-8B Q4_K_M: raw bounded candidates and notes, PlanCheck diagnostics, preflight records, first-plan validity), the planner-concurrency autotune pass and its frozen record, planner slot occupancy and queueing, and Drive resume plus model-free replay of the probe runs.

## Notebook and fresh T4/L4 cell order

`notebooks/05_waypoint.ipynb`, run top to bottom:

1. `introduction`
2. `environment`
3. `drive-and-secrets`
4. `install-project`
5. `hardware`
6. `waypoint-plan`
7. `waypoint-runtime-notes`
8. `waypoint-settings`
9. `steadyhand-runtime` (shared; starts provisioning in the background)
10. `waypoint-cpu-gate`
11. `waypoint-baseline-gate` (probes bubblewrap; `WAYPOINT_SANDBOX=0` disables sandbox units)
12. `waypoint-plan-gate` (new, CPU)
13. `waypoint-live-notes`
14. `waypoint-capacity-probe`
15. `waypoint-tokenizer-probe`
16. `waypoint-planner-probe` (new, live)
17. `waypoint-autotune` (now ends with the planner-concurrency pass)
18. `waypoint-react-baseline`
19. `waypoint-baseline-report`
20. `steadyhand-server-stop` (shared)
21. `cleanup` (shared)

Setup cells still match `01_toolsmith.ipynb` and the runtime/stop/cleanup cells `02_steadyhand.ipynb` byte for byte. Cells import only part 1 and part 2 Waypoint modules.

## Model, serving, capacity, and scheduler settings

- **Model:** `QWEN3_PROFILE` (`Qwen/Qwen3-8B`, native Qwen3 protocol), GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`; revision, GGUF sha256, tokenizer, and chat-template hash come from `waypoint-tokenizer-probe` (`WAYPOINT_MODEL`), which the planner probe records as its model identity.
- **llama.cpp:** shared `b5401`; capabilities in `WAYPOINT_CAPABILITIES`.
- **Settings (environment):** part 1's `WAYPOINT_PHASE`, `WAYPOINT_AFFINITY`, `WAYPOINT_MAX_TOKENS` (512), `WAYPOINT_RUN_ID`, `WAYPOINT_LOCAL`, `WAYPOINT_SANDBOX`, `WAYPOINT_AUTOTUNE_CANDIDATES` (6), `WAYPOINT_AUTOTUNE_PER_SHAPE` (2; also the planner-concurrency workload), `WAYPOINT_SERVER_LOG`; new `WAYPOINT_PROBE_TASKS` (comma-separated suite ids, default `wp_lin_status_01`).
- **Planner:** `PlannerConfig` defaults above; planning policy `planning_task_policy()` (the store policy with `issue_refund` and `cancel_order` in `ask_tools`) under `deny_all`; task budget `TaskBudget.for_steps(task.max_steps, max_tokens=WAYPOINT_MAX_TOKENS)` (`2 * max_steps + 2` model calls, `4 * max_steps` tool calls, 900 s, fan-out bound 8).
- **Capacity / scheduler:** unchanged from part 1 (T4 wide 2×16,384 / L4 wide 4×16,384 starting estimates, `total_context = per_slot_context * total_slots`, slots shrink before context, `did_not_fit` otherwise). Planner calls lease agent slots; planner concurrency is the separately frozen purpose limit.

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull this exact `main` into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, logs, or records.
3. Active state is local SSD under `/content/waypoint/`; durable records are `MyDrive/toolsmith/records/<gpu>/waypoint/` with part 1's folders plus `plan-gate.json`, `planner-probe/<run_id>/` (one per profile), `planner-probe/<gpu>-<shape>.json`, and `autotune/<shape>-<affinity>-planner-frozen.json`. Never mix T4 and L4 folders.
4. After a disconnect, rerun from the top. `waypoint-planner-probe` restores each profile's run from Drive when the local copy is missing; a finished run is replayed, never re-planned; an interrupted one resumes and re-plans only the unfinished task under a new attempt id. `waypoint-autotune` reuses both frozen records when the hardware, build, and model (and the base shape hash) match.
5. The probe copies each run to Drive and requires `verify_mirror(...)['durable']`. Then run `steadyhand-server-stop` and `cleanup`.

Manual restore into a fresh folder (never over active state), then replay:

```bash
mkdir -p /content/waypoint/planner-probe
cp -a /content/drive/MyDrive/toolsmith/records/t4/waypoint/planner-probe/wp2-planner-probe-t4-wide-constrained /content/waypoint/planner-probe/
```

```python
from waypoint.replay import replay_planning_run
from waypoint.tasks import load_suite
print(replay_planning_run('/content/waypoint/planner-probe/wp2-planner-probe-t4-wide-constrained', load_suite()).as_dict())
```

## Independent user T4/L4 review checklist

1. Pull this Handoff commit, set the two secrets, run all cells from the top on a fresh T4, then separately on a fresh L4.
2. Through `waypoint-planner-probe`: confirm Qwen3-8B Q4_K_M identity (model/GGUF/tokenizer/template hashes), llama.cpp `b5401` evidence, and the plan gate record `plan-gate.json` (`passed`, 51 fixtures, 0 tool calls).
3. Review the two profiles separately in `planner-probe/<run_id>/run.jsonl` and `planner_calls.jsonl`: `constrained` has one `planner_attempt` per round; `two_stage_thinking` has a `notes` attempt then a `plan` attempt (two model calls; no claim of native thinking plus grammar). No raw reasoning appears anywhere (only `reasoning_sha256`).
4. Inspect each candidate, `plan_checked` diagnostics, and `policy_preflight` records. Verify `first_plan_valid` counts only unrepaired (`repair_attempts == 0`), unfeedbacked round-0 candidates.
5. Plant an ASK and a DENY in a disposable task. ASK: set `WAYPOINT_PROBE_TASKS=wp_lin_status_01,wp_lin_refund_01` before the probe first runs for that GPU and shape (a finished probe run is only replayed; to re-plan, move its folders aside locally and on Drive first). The refund planning should end `permission_required` with its exact requested grant (or `plan_invalid` if the model never produces a structurally valid refund plan, which is a reportable first-plan result, not a pass); either way `tool_calls: 0` and no `plan_committed` for it. DENY: re-check that recorded live candidate under the deny preset (pure; no model or tool):

   ```python
   import json
   from waypoint.check import POLICY_PRESETS, PlanCheck, TaskBudget
   from waypoint.tasks import store_registry
   run = '/content/waypoint/planner-probe/wp2-planner-probe-t4-wide-constrained'
   journal = [json.loads(line) for line in open(f'{run}/run.jsonl')]
   refund = next(r['planning_id'] for r in journal if r['event'] == 'planning_started' and r['task_id'] == 'wp_lin_refund_01')
   calls = [json.loads(line) for line in open(f'{run}/planner_calls.jsonl')]
   candidate = [c for c in calls if c['planning_id'] == refund and c['stage'] == 'plan'][-1]['reply']['content']
   result = PlanCheck.check(candidate, store_registry(), POLICY_PRESETS['store_deny_refund'](), TaskBudget.for_steps(4))
   print(result.codes(), [(n.node_id, n.status, n.deferred_arguments) for n in result.preflight.nodes])
   ```

   Expect `policy_deny` on the refund node. Where a candidate passes a value by ref, confirm it is `deferred`, never guessed.
6. Check planner slot occupancy (`runtime.json`, `resource_samples.jsonl` in the `planning` phase) and the planner-concurrency candidates in `autotune/*-planner-frozen.json`; the global execution barrier is unchanged.
7. Disconnect, rerun from the top, and confirm the probe replays from Drive without a model or tool (`replay.json`).
8. Stop and clean up. Live quality and first-plan rates stay pending until this review; part 3 does not wait for it.

### Run ids and evidence to retain

Suggested ids: `wp2-planner-probe-<gpu>-<shape>-constrained` and `...-two_stage_thinking` (for example `wp2-planner-probe-t4-wide-constrained`), plus part 1's `wp1-react-v1-<gpu>-<shape>`. Retain per GPU: `plan-gate.json`, `planner-probe/` (manifests, `run.jsonl`, `planner_calls.jsonl`, `runtime.json`, `resource_samples.jsonl`, `replay.json`), `planner-probe/<gpu>-<shape>.json`, `autotune/*-frozen.json` and `*-planner-frozen.json` with candidate folders under local `/content/waypoint/autotune/`, and every part 1 record. Do not commit generated records.

## Limitations, exclusions, and unrelated changes

- All live cells (part 1 and part 2) are unrun. The planner's CPU evidence comes from hand-written synthetic protocol turns, not a model.
- Irreversible store tools always need approval in planning modes (`ask_tools`), while the part 1 ReAct policy runs them freely; a paired comparison in part 5 must use one approval setting for every mode.
- PlanCheck runs inline on the planning worker thread (pure, millisecond-scale); only the CPU gate and determinism test run checks on the shared pool. Preflight windows are not separately labelled in telemetry (they are inside `planning`); `ready`/`dependency_idle` labels arrive with part 3's scheduler.
- A fan-out over a tool node requires the selected array's items to fit the argument type (pure RFC 6901, no wildcards); per-item field selection needs a subtask.
- Child-episode trust (`SecurityConfig.initial_taint`) and runtime re-authorization of deferred arguments are part 3's; part 2 records the lineage and the deferral only.
- Excluded from part 2: node scheduler, incremental node extraction (part 3), repair ladder, public benchmarks, a second planner model, and a plan library.
- `notebooks/03_bulkhead.ipynb` was already modified before this work (cell key reordering). It is unrelated user work: not staged, modified, reverted, or deleted.
- Known pre-existing failure: `tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs` (see *CPU verification*).

## Exact next implementation action (part 3)

1. Read this file and `Waypoint/03-execution-modes-and-dag-scheduler.md`; inspect `git status --short --untracked-files=all`, `git log -5 --oneline`, and the remote. Stay on `main`; preserve unrelated dirty paths; `git pull --ff-only origin main` only with a clean tree.
2. Re-run the part 2 gate first: `.venv/bin/python -m pytest tests/test_notebook_05.py tests/test_waypoint_check.py tests/test_waypoint_replay.py -q`.
3. Start with part 3's first ordered task: output artifacts, runtime ref selection/substitution against committed PlanIR (`src/waypoint/artifacts.py`, `refs.py`), and runtime re-authorization with dependency trust (`src/waypoint/security.py`, using part 2's `deferred_arguments` and `taint_lineage`, plus the additive `SecurityConfig.initial_taint`); the first new test is `.venv/bin/python -m pytest tests/test_waypoint_security.py -q`. Then the bounded streaming node extractor (`tests/test_waypoint_streaming.py`): nodes stay provisional until `plan_committed`.
4. The first notebook cell is `waypoint-execution-gate` (CPU) right after `waypoint-plan-gate`; `waypoint-dag-smoke` (live) goes after `waypoint-planner-probe`. Keep shared cells byte-identical.
5. Part 3's acceptance gate: its exact local verification (its phase tests, full suite, every notebook CPU gate, `compileall`, `git diff --check`) on the exact final tree, then the implementation commit, a separate pre-GPU Handoff commit, push, and remote-SHA verification.
