# Part 2 — PlanIR, constrained planning, static checks, and policy preflight

**Track:** [Waypoint, Day 5 of 10 (Nov 11, 2026)](https://agent-track-day-5-of-10-nov-11-2026-z3xi.pages.grok.bot/)
**Milestone / effort:** brief evenings 2–3; milestone is that every planted plan defect receives a precise diagnostic before execution
**Package:** `src/waypoint/`
**Depends on:** [part 1](01-task-suite-baselines-and-runtime.md), especially the run journal/manifest, frozen runtime, and ReAct controls
**Produces:** PlanIR v1, its Toolsmith grammar, bounded planner feedback, pure PlanCheck, and whole-plan Bulkhead preflight

## Outcome and scope

Turn a task into a typed, immutable JSON DAG before any tool runs. A planner proposes; deterministic code decides whether the graph is structurally, type, budget, and policy admissible. Invalid candidates return bounded typed diagnostics to the planner for at most the declared number of feedback rounds. Exhaustion ends `plan_invalid` with no tool effect.

The brief asks for planner thinking and constrained JSON. Current `ToolsmithService._prepare` rejects `thinking_with_grammar_unsupported` when a fixed grammar is combined with thinking. Do not weaken that guard or claim a single mixed response works. Support two explicit profiles:

- `constrained`: one non-thinking, grammar-constrained PlanIR request;
- `two_stage_thinking`: a no-tool, thinking-enabled request for bounded visible planning notes, then a separate non-thinking grammar-constrained PlanIR request. The second receives the visible notes, not hidden reasoning. Both calls, prompts, hashes, and costs are recorded separately.

The source-faithful thinking experiment is therefore explicitly two-call, not silently presented as one planner call. Any future native reasoning-plus-grammar implementation is a separate Toolsmith capability/profile with parity tests.

## What already exists

- `src/toolsmith/api.py`: `ChatCompletionRequest`, `ToolsmithService.chat`, structured `response_format`, one bounded non-streaming model-output repair, `chat_stream`, and `id_slot` on `chat`. A schema request cannot also carry tools. `buffered_stream` buffers output and does not expose incremental nodes.
- `src/toolsmith/grammar.py` and `validation.py`: `GBNFCompiler.compile_schema`, closed objects, scalar enums, homogeneous arrays, and nullable single schemas; `$ref`, regex patterns, arbitrary unions, and open objects are rejected. Post-validation remains mandatory.
- `src/toolsmith/json_utils.py`: strict JSON parsing rejects duplicate keys and non-finite numbers; `toolsmith.evaluation.models.canonical_hash` supplies stable identity.
- `src/steadyhand/registry.py`: `SteadyhandRegistry.result_schema`, `validator`, `policy`, `security`, `schemas`, and schema/policy/security hashes. Result schemas are server metadata, not model-facing tool arguments.
- `src/steadyhand/policy.py`: the authoritative `Effect` values are `read`, `idempotent_write`, `non_idempotent_write`, and `exec`; there is no existing `irreversible` enum.
- `src/bulkhead/policy.py`: pure `PolicyEngine.decide(PolicyRequest)` returns ALLOW/DENY/ASK with stable rules and normalized request/grant evidence. `via="policy"` is valid and does not journal by itself.
- `src/bulkhead/manifest.py` and `taint.py`: `SecuritySpec`, sandbox/path/egress/limits metadata, `Trust`, and sinks including `EXTERNAL_EFFECT`.
- `src/steadyhand/security.py`: runtime `SecurityGate.authorize` still decides every actual call after validation/guard; a preflight never authorizes execution by itself.
- Part 1's `WaypointRunJournal`, run manifest, unit identities, slot-leased runtime, and task budgets.
- `notebooks/05_waypoint.ipynb` and `tests/test_notebook_05.py`: project-owned cells and structural/executable tests.

## What this part adds

```text
src/waypoint/planir.py                       # immutable Plan/Node/Argument/Ref/Postcondition values
src/waypoint/plan_schema.py                  # PLAN_IR_SCHEMA_VERSION=1, closed response schema
src/waypoint/planner.py                      # PlannerConfig, two explicit profiles, feedback rounds
src/waypoint/check.py                        # PlanCheck and ordered Diagnostic values
src/waypoint/types_check.py                  # JSON Pointer selection and schema compatibility
src/waypoint/preflight.py                    # symbolic/known-argument PolicyEngine dry runs
src/waypoint/tool_contracts.py               # reviewed effect/resource/irreversible/rate-limit mapping
src/waypoint/journal.py                      # plan/check/preflight events and strict validators
src/waypoint/replay.py                       # recorded planner candidates by request hash
src/toolsmith/api.py                         # optional id_slot on chat_stream; default path unchanged
tests/fixtures/waypoint/plans/               # valid plans and each planted defect
tests/fixtures/waypoint/planner_turns.json    # synthetic protocol candidates, not model evidence
tests/test_waypoint_planir.py
tests/test_waypoint_planner.py
tests/test_waypoint_check.py
tests/test_waypoint_preflight.py
tests/test_waypoint_replay.py                # recorded planner and no-effect proof
tests/test_api.py                            # optional streaming slot pin; legacy equivalence
tests/test_notebook_05.py
notebooks/05_waypoint.ipynb
Waypoint/Handoff.md
README.md
```

No new package dependency is introduced. JSON Schema validation uses declared `jsonschema`; parsing and graph algorithms use the standard library.

## PlanIR v1 data contract

`PLAN_IR_SCHEMA_VERSION = 1`. `plan_version` is the immutable plan revision (initially 1), not the schema version; part 4 increments it and records the parent hash. The canonical envelope is:

```json
{
  "plan_version": 1,
  "goal": "Find the shared failing cause and patch it",
  "nodes": [],
  "budget": {
    "max_llm_calls": 40,
    "max_tool_calls": 80,
    "max_wall_s": 600,
    "max_replans": 3
  }
}
```

Each node has:

```text
id, goal, kind=tool|subtask, tool:string|null,
args:[Argument], deps:[node_id], effect=read|write|irreversible,
resource:string|null, checks:[node_id], outputs:[OutputDecl],
post:Postcondition|null, alternatives:[retry|rerun|decompose|patch|replan|escalate]
```

`kind="tool"` needs a registered `tool`; `kind="subtask"` has `tool=null` and is executed by Steadyhand in part 3. `checks` names upstream nodes whose postconditions justify an irreversible node. Every irreversible node needs at least one applicable check and a policy that asks for it. The model cannot reclassify a tool to evade a lock or approval.

Toolsmith's supported grammar cannot express arbitrary per-tool argument objects, general unions, `$ref`, or regex constraints. Do not silently emit an unsupported schema. PlanIR uses a closed representation:

```text
Argument = {name, literal_json:string|null, ref:Ref|null}
Ref      = {node, pointer, many:boolean}
OutputDecl = {name, schema_json:string}
```

Exactly one of `literal_json` and `ref` is required, enforced by PlanCheck. `literal_json` is bounded strict JSON text decoded after the envelope validates. `pointer` is an RFC 6901 JSON Pointer into the referenced declared output; `many=true` is the declared fan-out selection. Identifiers, depth, node/argument/output counts, string bytes, literal depth, and total plan bytes have static ceilings. The prompt explains this encoding generically; no task-specific answer hints are allowed.

Tool nodes obtain their output schema from `registry.result_schema(tool)`; a model declaration cannot replace it. Subtask output declarations are parsed as strict JSON Schema and must use a reviewed validator subset. Missing output types are legal only when no later reference consumes them. A reference to an unknown/unsupported type is a diagnostic, not permission to insert a guessed literal.

## Planner and model-call contract

`PlannerConfig` contains the profile, prompt version, schema/prompt hashes, maximum plan bytes/tokens, maximum feedback rounds `k`, seed, temperature, and streaming choice. The frozen few-shot examples live in the shared prefix and are generic. Record both planning stages' model purpose, token/timing metrics, repair count, request/response hashes, and slot lease.

For the thinking profile, retain only bounded visible planning notes needed by stage two. Raw `reasoning_content` is not used as evidence or written to Waypoint's journal; record at most its hash and token counts if available. The final stage always has `tools=[]`, `tool_choice=None`, `enable_thinking=false`, and strict `response_format=json_schema`.

`first_plan_valid` means the first model candidate passes syntax/schema and PlanCheck without Toolsmith repair or planner feedback. A Toolsmith-repaired candidate is marked `first_candidate_repaired`; it cannot inflate the unrepaired first-plan rate. PlanCheck feedback rounds are distinct from Toolsmith's at-most-one parse/schema repair.

Failures retain `candidate_sha256`, round, sanitized parser/schema diagnostic, model/runtime identity, and outcome: `candidate_truncated`, `candidate_invalid`, `unsupported_schema`, `planner_unavailable`, or `plan_invalid`. Backend/timeout/5xx outcomes follow bounded infrastructure policy and never count as a valid or invalid semantic plan. No invalid candidate reaches the scheduler.

## PlanCheck passes and diagnostics

`PlanCheck.check(plan, registry, task_policy, task_budget)` is pure and deterministic. It performs all applicable passes and returns sorted diagnostics rather than stopping at the first convenient error:

1. **Envelope:** exact fields, schema version/revision, bounds, unique safe ids, legal node kinds, and non-empty goal.
2. **Graph:** dependencies exist, refer only to earlier declared nodes, are unique, and form an acyclic graph; deterministic topological order and unreachable/orphan nodes are reported.
3. **References:** every ref names a direct dependency, a declared output, and a valid pointer; fan-out cardinality and required current-task values are explicit.
4. **Types:** decode literals and validate against `registry.validator(tool)` after constructing the argument object. For refs, compute source schemas through object properties/array items and require compatibility with the destination argument schema after substitution. Runtime values are validated again.
5. **Effects/resources:** compare the declaration with `WaypointToolContract` plus `ToolPolicy` and `SecuritySpec`. Missing reviewed contracts, false read labels, unbound write resources, and invalid irreversible checks are errors.
6. **Ordering:** irreversible nodes occur after all named checks and their upstream postconditions. Side-effect-free discovery/subtask nodes are used when runtime-only values cannot be known up front.
7. **Policy:** run the whole-plan preflight below. Explicit DENY or unresolved known ASK stops before node 1. Symbolic values are marked `deferred_ref`, never guessed.
8. **Budget:** estimated planner/executor/solver calls, tool calls, token ceilings, and wall-time upper bounds must fit the task's budget. An unknown estimate is bounded by the declared maximum, not treated as zero. Over-budget plans are rejected without reducing task requirements.

Diagnostic evidence format:

```json
{
  "code": "dangling_ref",
  "node_id": "n4",
  "field": "/nodes/3/args/0/ref/node",
  "message": "n4 refers to n7, which does not exist",
  "related_nodes": ["n7"],
  "plan_sha256": "...",
  "round": 0
}
```

Messages are bounded and do not include secret/raw private argument values. Stable codes cover at least `cycle`, `forward_ref`, `dangling_ref`, `unknown_output`, `bad_pointer`, `type_mismatch`, `unknown_tool`, `invalid_literal`, `effect_mismatch`, `missing_resource`, `irreversible_before_verify`, `policy_deny`, `policy_ask`, `deferred_ref_invalid`, and `budget_exceeded`.

## Whole-plan Bulkhead preflight

For every tool node with fully known arguments, build the actual `PolicyRequest` with `via="policy"`, the task policy, registry security spec, available probed tiers, and current declared trust. Call `PolicyEngine.decide` directly; do not instantiate a fake handler or call a tool. Journal one `policy_preflight` result per node with normalized request hash, policy hash, verdict, rule ids, and requested-grant summary.

- DENY wins and no node runs. Known ASK produces `permission_required` and its exact grant request; there is no automatic approval.
- A ref-containing argument receives only checks possible from its static type/constraints. Its decision is explicitly deferred. After real outputs arrive, part 3 reconstructs the complete arguments and repeats policy authorization before execution. A preflight grant never covers a different substituted value.
- A model-declared `read` that is actually a write/exec is rejected before preflight. An irreversible tool must be in the task's `ask_tools`; otherwise `irreversible_not_gated` stops the plan. The existing runtime `SecurityGate` remains mandatory even after an ALLOW preflight.
- Untrusted dependency outputs propagate along refs into later policy decisions. Part 3 must supply that trust to child episodes through a deliberately additive `SecurityConfig.initial_taint` (absent/default trusted preserves old serialization and hashes) and record the source lineage. Never use Tidemark memory retrieval as a disguised taint hook.

Preflight proves deterministic policy evaluation only; it does not prove sandbox enforcement. Live execution and replay evidence remain separate.

## Journal, manifest, replay, and compatibility

Add strict run events:

```text
planner_attempt: stage, purpose, round, request/response hashes, candidate status,
                 model/grammar/prompt/schema hashes, repair count, usage/timings
plan_checked: candidate hash, accepted flag, ordered diagnostics
plan_committed: plan_version, parent hash, canonical PlanIR, plan hash
policy_preflight: plan/node ids, known/deferred arguments hash, decision evidence
```

A committed plan is immutable and has a content hash. Plans and diagnostics are bounded; large candidates are local redacted artifacts referenced by hash. `plan_committed` is the execution barrier. Early parsed nodes in part 3 remain provisional until this record and successful global checks/preflight exist.

`RecordedPlanner` serves candidates and visible notes only when the recomputed request hash, stage, profile, prompt/schema identity, and round match. Replay re-runs PlanCheck and preflight and compares every diagnostic/decision. It makes no model/tool/network/process/memory calls. An edited candidate, diagnostic, ref, or policy verdict raises `ReplayMismatch` at the run event/field.

PlanIR configuration, planner profile/prompt, tool contracts, and policy/security hashes join the Waypoint run identity. Existing Steadyhand journal/manifest versions and all Waypoint-off behavior remain unchanged. Optional `chat_stream(id_slot=...)` defaults to the old behavior; existing SSE and parser outputs stay identical without the argument.

## Integration boundaries and utilization

Toolsmith owns rendering, native protocol parsing, grammars, structured validation, and model-output repair. Waypoint owns PlanIR composition and semantic graph checks. Steadyhand owns actual tool execution/recovery in part 3. Bulkhead owns ALLOW/DENY/ASK, taint, approvals, and sandbox evidence. Tidemark owns slot/pool telemetry and, later, node-scoped contexts/compaction.

Plan checking and fixture/reference preparation run on the shared CPU pool while provisioning or other GPU work is safe. Planner stages lease model slots just like agent calls. Feedback is sequential for one run but other ready tasks may use free slots under the frozen scheduler. Do not start tools to fill GPU idle time before the global barrier. CPU/GPU telemetry labels `planning`, `preflight`, `ready`, and `dependency_idle` windows rather than treating a safety barrier as a throughput failure.

## Notebook cells owned by this part

After `waypoint-baseline-gate`, add `waypoint-plan-gate` (CPU): compile PlanIR, run every planted defect, execute planner profiles against fake backends, and prove zero tool effects for rejected plans.

After `waypoint-tokenizer-probe` and before `waypoint-autotune`, add `waypoint-planner-probe` (live): verify both grammar/protocol behavior and the explicit two-stage thinking profile on a tiny generic task, inspect raw bounded responses, and record first-plan validity without calling a tool.

Extend `waypoint-autotune` with planner concurrency only as an unscored candidate dimension; the chosen shape is frozen before any paired baseline/planning comparison. Update the structural test order and execute the new CPU gate for real.

## Ordered implementation tasks

1. Implement immutable PlanIR values, canonical serialization, strict literals/output declarations, and the closed response schema; compile with both relevant protocol profiles only when explicitly selected.
2. Implement graph/reference/type/effect/resource/order/budget checks and all planted diagnostics.
3. Implement reviewed tool contracts and symbolic/known-argument Bulkhead preflight with runtime-deferral evidence.
4. Implement both planner profiles, model/slot accounting, bounded feedback, and first-plan validity semantics.
5. Add optional streaming `id_slot` pass-through without changing default Toolsmith behavior; leave incremental node extraction to part 3.
6. Add run events, manifests, recorded planner replay, and tamper/no-effect tests.
7. Add the notebook gates/probe and extend the autotune/scored identity without importing later monitor/mode APIs.
8. Run exact final-tree verification and publish the implementation plus pre-GPU Handoff as below.

## Tests

- **Unit/schema:** valid PlanIR round trips; every unsupported grammar feature is rejected explicitly; every planted cycle, forward/dangling ref, pointer/type/effect/resource/order/budget defect has the exact path/code.
- **Planner:** both profiles use the intended thinking flags; two-stage notes are bounded and raw reasoning is not journaled; truncation, invalid JSON, repair, feedback exhaustion, backend failure, and first-plan accounting are distinct.
- **Security:** known DENY/ASK before any handler; false read labels; missing specs/tiers; symbolic refs deferred and reauthorized; exact grant mismatch; untrusted lineage; irreversible ASK. Preflight itself performs no I/O.
- **Replay:** recorded requests/candidates reproduce identical plans, diagnostics, hashes, and decisions with no external effect; edited artifacts fail at their event.
- **Integration/runtime:** schema grammar through real `ToolsmithService` fakes, optional SSE slot pinning, all planner/solver/agent calls bounded by slots, CPU checks deterministic under shared-pool concurrency, and scored configurations frozen.
- **Notebook:** ordered cells, shared-source equality, AST/no outputs/secrets, and the real CPU plan gate.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_waypoint_planir.py tests/test_waypoint_planner.py \
  tests/test_waypoint_check.py tests/test_waypoint_preflight.py tests/test_waypoint_replay.py \
  tests/test_api.py tests/test_notebook_05.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

On fresh T4 and L4 sessions after remote Handoff verification:

1. Run from the top through `waypoint-planner-probe` with Qwen3-8B Q4_K_M; inspect the model/GGUF/tokenizer/template/grammar hashes and llama.cpp evidence.
2. Review the constrained and two-stage-thinking profiles separately. Confirm the latter records two model calls and never claims native thinking-plus-grammar in one response.
3. Inspect accepted/rejected plans and typed diagnostics. Verify first-plan validity counts unrepaired, unfeedbacked candidates only.
4. Plant a DENY and an ASK in a disposable task and confirm zero node/tool effects; inspect symbolic-ref deferral and exact requested grants.
5. Check planner slot occupancy and queueing during ready work without weakening the global execution barrier.
6. Resume from Drive and replay the recorded plans without a model or tool; retain planner/run manifests, journals, candidate hashes, probe records, and resource samples.
7. Finish with stop/cleanup. Live quality and first-plan rates remain pending until the user's independent review; part 3 does not wait for it.

## Acceptance criteria

- Every planted defect is caught before execution with a stable, precise diagnostic; no open/unsupported schema is silently accepted.
- PlanIR supports typed refs, fan-out declarations, effects, irreversible checks, and budgets within Toolsmith's real grammar subset.
- Both planner profiles are explicit and measured separately; no unsupported thinking/grammar behavior is claimed.
- Whole-plan preflight and runtime reauthorization preserve Bulkhead semantics and exact grants.
- Plans replay without side effects, the CPU gates pass, and the tested implementation/pre-GPU Handoff are remotely verified. Part 3 may start immediately afterward.

## Pitfalls and explicit non-goals

- Do not confuse schema validity with a semantically correct plan, or hide a first-candidate failure behind repair.
- Do not use pattern/`$ref`/general-union features Toolsmith rejects, evaluate literal JSON as Python, or trust model-declared effects.
- Do not execute a provisionally parsed node before global cycle/policy checks, or preapprove unknown substituted arguments.
- No node scheduler, actual repair ladder, public benchmark, second planner model, or plan library is implemented here.

## Phase delivery and pre-GPU Handoff

Only a completed implementation triggers this procedure; editing plans alone does not.

1. Inspect `git status --short --untracked-files=all`, preserve unrelated changes, and stay on `main`. Use `git pull --ff-only origin main` only with a clean tree.
2. Run the phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips. Remove only check-generated non-deliverables. Red checks block publication.
3. Stage only explicit part-owned paths with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, or tokens in commands/files/logs. Exclude all generated results/models/embeddings/DBs/blobs/slots/outputs/private content.
4. Review the staged diff and `git diff --cached --check`; commit `Waypoint: implement part 2 typed plans and preflight`; record its SHA.
5. Before any GPU run, rewrite `Waypoint/Handoff.md` with status `pushed_acceptance_pending`, base/implementation/previous-Handoff SHAs, branch/remote/time, delivered interfaces/paths/invariants/schema versions, exact CPU evidence, and explicit pending T4/L4 status.
6. Include ordered cells, model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings, secret-name-only authentication, setup/resume/Drive/cleanup, user review checklist, suggested run ids/manifests/journals/metrics/resource reports, durable paths and restore commands, limitations/dirty paths/exclusions, and part 3's exact first test/cell/acceptance gate.
7. Commit only the Handoff as `Waypoint: hand off part 2 for GPU acceptance`; this separate commit avoids a self-referential implementation SHA.
8. `git push origin main`; verify remote `main` equals the local Handoff SHA using `git ls-remote`. A rejection/authentication/mismatch stops publication; no automatic rebase/merge, force, or infinite retry.
9. `pushed_acceptance_pending` means independent live review is pending, not that part 3 is blocked. The next part may start as soon as remote verification succeeds.
10. The user owns GPU review and any fixes. Add no post-GPU Handoff, second completion Handoff, evidence-verification workflow, or agent-owned GPU bug-fix cycle; a later specific issue is a new task.
