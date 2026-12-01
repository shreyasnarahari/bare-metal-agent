# Part 3 — Execution modes, streaming intake, node contexts, and DAG scheduling

**Track:** [Waypoint, Day 5 of 10 (Nov 11, 2026)](https://agent-track-day-5-of-10-nov-11-2026-z3xi.pages.grok.bot/)
**Milestone / effort:** brief evenings 4–6: `plan_solve` and `rewoo` run end to end, then a ready-set DAG scheduler; fan-out wall time approaching measured critical-path time is a target, not a result
**Package:** `src/waypoint/`
**Depends on:** [part 2](02-planir-grammar-and-static-checking.md), its accepted immutable PlanIR and global execution barrier
**Produces:** `plan_solve`, `rewoo`, and `dag` modes; safe streaming plan intake; typed ref substitution; effect/resource-aware scheduling; node-scoped Tidemark sessions; side-effect-free run replay

## Outcome and scope

Execute an accepted graph with the same model, tools, task inputs, and run evidence as ReAct. Independent read-only work can overlap, writes are serialized by reviewed resource key, and irreversible nodes wait for their checks and explicit policy gate. Tool-only nodes use no model call; `subtask` nodes use the actual Steadyhand loop with a node-local context. The solver/finalizer assembles the answer from DONE outputs and cites node ids.

This part deliberately separates three baselines:

- `plan_solve`: linear plan, sequential execution, solver;
- `rewoo`: placeholders and tool-only workers, then solver, with no model calls between workers;
- `dag`: DAG execution with no local repair ladder; any declared replan happens only after the terminal failure/end.

`react` remains part 1. `adapt` and full `waypoint` arrive in part 4. No mode may silently acquire another mode's monitor, repair, tools, or task subset.

## What already exists

- Part 2's PlanIR, diagnostics, immutable committed plans, symbolic preflight, and `RecordedPlanner`.
- `src/steadyhand/loop.py`: `run_episode`, per-message read parallelism, validation → guard → authorization → fault → handler, recovery, and raw-result/taint ordering.
- `src/steadyhand/replay.py`: `run_claimed_episode`, `ResumingClient`/`ResumingBackend`, exact child replay, and no-effect recorded exec/memory behavior.
- `src/steadyhand/executor.py`: `SequentialExecutor.run`, policy timeouts, fault injection, idempotency keys, server-only execution context, and backend dispatch.
- `src/steadyhand/security.py`: `SecurityGate.authorize`, `batchable`, refusal/escalation, and approved child episodes.
- `src/tidemark/assembler.py`: `PrefixStableSession`, exact rendering/budgets, observations, compaction, memory hooks, and per-episode state.
- `src/tidemark/recitation.py`: typed `PlanItem`/`RecitationState` and deterministic bounding.
- `src/tidemark/blobs.py`, `observations.py`, and `resources.py`: content-addressed artifacts, catalogs, shaping, namespace checks, and trusted handler resources.
- `src/tidemark/scheduler.py`: `Scheduler`, `SlotPool`, `SlotLeasedClient`, `REQUIRED`/`PREFETCH`, bounded CPU/I/O pools, and queue snapshots.
- `src/tidemark/runtime.py` and `eval/serving.py`: resource telemetry and fitted per-slot/total context.
- `src/toolsmith/api.py`: `chat_stream` emits SSE, validates only at the end, and does not repair after deltas. Part 2 adds optional `id_slot` without changing default behavior.
- `src/toolsmith/sse.py`: SSE serialization used by Toolsmith; streamed content remains untrusted model output until final structured validation.
- `src/bulkhead/workspace.py`: private per-episode workspaces and copied fixture files.
- The inspected LLMCompiler source at commit `a00c9d35507507da70e8c637eee64efc8c1857ae`: `StreamingGraphParser.ingest_token` and `TaskFetchingUnit.aschedule` are design references only. Its LangChain stack is not a dependency and its string substitution is not type-safe enough to copy.

## What this part adds

```text
src/waypoint/execution.py                    # NodeExecutor, NodeResult, tool-only and subtask paths
src/waypoint/scheduler.py                    # GraphScheduler, ready set, locks, bounded node workers
src/waypoint/refs.py                         # runtime selection, substitution, output validation
src/waypoint/streaming.py                    # bounded incremental JSON node extractor
src/waypoint/context.py                      # NodeContext factory and live typed plan recitation
src/waypoint/modes.py                        # explicit react/plan_solve/rewoo/dag mode drivers
src/waypoint/security.py                     # runtime reauthorization and dependency trust propagation
src/waypoint/artifacts.py                    # run/node output artifacts and read-only replay views
src/waypoint/journal.py                      # node/scheduler/ref/solver events and validators
src/waypoint/replay.py                       # recorded node artifacts, child replay, scheduler comparison
src/waypoint/runtime.py                      # one phase-shared node pool and queue counters
src/tidemark/assembler.py                    # optional recitation hook; default rendering unchanged
src/steadyhand/security.py                   # optional initial_taint; legacy absence stays trusted
tests/fixtures/waypoint/execution/           # golden graphs, child journals, node artifacts
tests/test_waypoint_modes.py
tests/test_waypoint_scheduler.py
tests/test_waypoint_streaming.py
tests/test_waypoint_context.py
tests/test_waypoint_security.py
tests/test_waypoint_replay.py
tests/test_tidemark_assembler.py             # default hook and PrefixLint compatibility
tests/test_steadyhand_security.py            # default initial trust and golden compatibility
tests/test_notebook_05.py
notebooks/05_waypoint.ipynb
Waypoint/Handoff.md
README.md
```

No LangChain, LLMCompiler, vLLM, or other dependency is added. Tool-only execution uses existing Steadyhand/Bulkhead machinery, not a second privileged execution route.

## Node and output evidence

`NodeResult` is an immutable value containing:

```text
run_id, plan_version, node_id, instance_id, attempt, outcome,
goal, resolved arguments hash, dependency ids/result hashes,
output schema/hash, output artifact handle/sha256/bytes,
trust and trust-source refs, child episode id/journal/manifest hashes,
model calls/usage/timings, tool calls, monitor ref (part 4),
started/finished volatile timings, error/reason code
```

`instance_id` distinguishes each declared `many=true` expansion from the static node id. A result is DONE only when execution and its enabled postcondition pass; part 3 modes without postconditions use the declared execution-completion rule and label that weaker evidence. Tool return alone is never represented as a Waypoint-monitor pass.

Full outputs live in run-owned local artifacts, content-hash checked and secret-redacted under the same policy as child journals. The run journal carries hashes, ids, sizes, trust, and bounded provenance, not unbounded private payloads. Replay needs these artifacts and stops before any call if one is missing/corrupt. Generated artifacts never enter Git.

## Streaming plan intake without an unsafe early effect

Implement a bounded incremental JSON lexer/parser for the PlanIR response. It tracks object/array depth, string escapes, Unicode text, and the `nodes` array; a node is emitted only after its complete closing object parses as strict JSON. It handles arbitrary SSE/content chunk boundaries and has per-node/total buffer ceilings. Syntax, truncation, missing terminal event, and final schema failure are separate errors.

The existing `chat_stream` validates structured output only at the end and cannot repair after deltas. Waypoint therefore:

1. Holds one model-slot lease for the complete stream, with optional `id_slot` pass-through.
2. Feeds content deltas to the node extractor and performs node-local syntax/type preparation as nodes close.
3. Places valid-looking nodes in a **provisional** scheduler queue and may prepare scoped contexts/artifacts on CPU.
4. Runs no tool or subtask until final Toolsmith validation, complete PlanCheck (including cycles and forward refs), whole-plan policy preflight, and `plan_committed` all succeed.
5. Discards every provisional node on any final error; the failure record retains hashes/diagnostics and zero handler calls.

This preserves the brief's streaming/parsing overlap without violating its stronger “PlanCheck before any tool” and whole-plan DENY/ASK requirement. It does not claim LLMCompiler-style execution overlap that the safety barrier forbids.

## Ref selection and substitution

At dispatch, resolve every `Ref` from immutable DONE artifacts:

- RFC 6901 pointer traversal supports declared object properties and array indexes; missing, wrong-type, and ambiguous selections are `ref_resolution_failed` before the handler.
- `many=true` produces a deterministic ordered list of instances from an array selection. Zero instances is explicit, not an implicit success. Fan-out count and total resolved bytes are capped by task/RAM budgets.
- Validate the selected value against the declared source schema, construct the target argument object, and validate with `registry.validator(tool)` again. Never stringify a structured value into an argument merely to make it fit.
- Large outputs stay on local SSD. Materialize a dependency into the consumer's Tidemark blob namespace by verified content-addressed reference/copy, so the consumer can read only handles explicitly supplied to its context. Do not expose the producer's whole namespace.
- Record source node/instance/result hashes, pointer, resolved value hash, target argument hash, and materialized handle. Raw private values remain out of the run journal.

After substitution, re-run `PolicyEngine.decide` with the complete arguments and actual dependency trust. Any changed/deferred DENY or ASK stops that node before a fault slot or handler is touched; an exact prior grant covers only the identical normalized request.

## Effect-aware ready-set scheduler

`GraphScheduler` consumes only a committed valid plan. Its deterministic state machine is:

```text
BLOCKED -> PROVISIONAL -> READY -> RUNNING -> DONE
                                  |-> FAILED
                                  |-> DID_NOT_FIT
                                  |-> INFRASTRUCTURE
                                  |-> ESCALATED
BLOCKED/READY -> SKIPPED          # a failed AND ancestor or selected OR sibling
```

No FAILED node unblocks a dependent. A node becomes READY only when all dependencies are DONE, required monitors passed, its refs resolve, its resource/policy gates permit dispatch, and queue budgets admit it. Provisional streaming nodes cannot become RUNNING before the global barrier.

Scheduling rules:

- Default dispatch is FIFO by accepted plan index/ready sequence. Compute critical path for reporting, but critical-path-first scheduling is a stretch comparison, not the default.
- Read-only nodes can overlap when the reviewed tool contract and `SecurityGate.batchable` permit it. Per-tool rate/concurrency ceilings apply even to reads.
- Writes, exec, and irreversible effects take their reviewed canonical resource lock. Lock acquisition and journal order are deterministic. Model-provided resource labels are checked against the tool contract, never trusted alone.
- Irreversible nodes additionally wait for every `checks` node and upstream postcondition, then consume their exact ASK approval path. No rollback is implied after an irreversible effect.
- A sink/egress or any disallowed batchable call follows the existing sequential security behavior. Do not let a same-turn untrusted read outrun a sensitive write.
- Tool-only nodes use no slot lease. Every subtask agent, planner, solver, and other model call leases an agent-purpose slot; later judges/compactors use their existing kinds. The total never exceeds usable llama.cpp slots.
- One bounded node-worker pool is shared by every graph in a phase. It uses the existing shared CPU process and I/O pools rather than constructing nested/per-episode process pools. Ready output bytes and queued work are bounded.
- Required work needed by running nodes precedes prefetch. Ready queues use arrival order and aging/counters to expose starvation; no new task may endlessly overtake an old one. Cancellation occurs only at safe node/model/tool boundaries and unknown effects are never called clean.

Record ready/running/waiting nodes, dependency-blocked counts, resource waits, active tools, model-ready queue, CPU/I/O queues, slot migrations/evictions, prepared bytes, RAM/VRAM/disk, and Drive lag through `ResourceSampler.add_counts`. The report includes correct tasks/minute, whole-phase wall time, and ready-but-idle windows.

## Three execution modes

| Control | `plan_solve` | `rewoo` | `dag` |
|---|---|---|---|
| Accepted PlanIR | Linear chain required | Tool-only nodes + placeholders | General acyclic DAG |
| Node execution | Sequential | Independent workers under resource/policy bounds | Ready-set scheduler |
| Model between tool workers | Only a declared subtask is ineligible for the pure row | None | Subtask Steadyhand loops allowed |
| Solver | One structured/text finalizer, citations | One finalizer from worker outputs | One finalizer/end replan only if declared |
| Postconditions | Off by default | Off by default | Execution completion; no part 4 ladder |
| Repair | No R0–R5 beyond existing child recovery | Same | No local patch/decompose; terminal replan is labeled |

A `rewoo` graph requiring a model-driven subtask is `ineligible:rewoo_subtask`, not silently executed as ReWOO. Existing child recovery still applies according to the shared recovery policy; that is not presented as Waypoint R0–R5. Every row preserves model/GGUF, eligible task ids, initial fixtures, tools, seed/temperature by call purpose, max tokens, context, cache, server and scheduler controls. Strategy-specific prompts/call purposes are intentional differences and are hashed.

The finalizer request includes only declared DONE outputs/handles and their node ids. It cannot invoke tools or write memory. Its output schema/prompt identity and cost are journaled. Missing/failed required evidence produces `solver_evidence_missing` or an honest failure, not an invented answer.

## Node-scoped Tidemark integration

Each subtask gets a fresh `PrefixStableSession` and opening charter containing only the node goal, plan/node ids, declared constraints, and explicitly supplied dependency outputs/handles. It never receives the global run history or another node's model trace. Its own observations, shaping, compaction, and memory behavior use the existing optional Tidemark configuration and journals.

Add an optional recitation hook to `PrefixStableSession` that transforms the typed `RecitationState` at render time. Waypoint supplies the current immutable plan snapshot as bounded `PlanItem`s (`done`, `ready`, `blocked`, `failed`), the node's next action, remaining budget, and unresolved approval. No timestamp, random anchor, raw reasoning, environment fact, or whole summary enters the tail. With no hook, Tidemark rendering, hashes, golden episodes, and PrefixLint results remain byte-identical.

Large dependency outputs use Tidemark's blob catalog and shaping; exact source-backed facts stay in cited context/memory, not the uncited recitation. Contexts are measured with the parity-checked real tokenizer. Over-limit required node inputs fail `context_budget_exhausted`/`did_not_fit`; do not truncate a dependency or lower per-slot context. Tidemark compaction is allowed only by the frozen context configuration and remains slot-leased.

Dependency trust is computed from reviewed `SecuritySpec.output_trust` and child evidence, then propagated along consumed refs. Add optional `initial_taint` to `SecurityConfig`, serialized only when non-default, so an untrusted-input child starts untrusted and Bulkhead still asks at a sensitive sink. Existing secured runs omit it and remain trusted exactly as before. Runtime authorization and child taint transitions are both retained; an approval never launders untrusted content.

## Run journal, checkpoint, resume, and replay

Add strict events:

```text
node_parsed (provisional only), node_ready, node_started, node_finished,
ref_resolved, resource_acquired/released, runtime_policy_decision,
dependency_materialized, solver_attempt, run_finished
```

Events name run/plan/node/instance/attempt and relevant hashes. `node_started` is not proof of a side effect; the child journal/artifact proves handler execution. Commit a unit checkpoint after every completed node and at run end. Each set includes run manifest/journal, current immutable plan, node result artifacts, child journals/manifests, required blob catalog entries, frozen capacity/scheduler identity, and mirror hashes.

Resume reconstructs the graph only from an exactly matching manifest and verified artifacts. DONE nodes are not rerun. An incomplete RUNNING node follows the existing child claim/resume rules and can have unknown effects; non-idempotent/irreversible work is never blindly repeated. A changed plan/config/model/context opens a new run id or stops. Local SSD is authoritative during execution; Drive copies are bounded, atomic, and verified before a checkpoint is called durable.

Default run replay serves recorded planner streams, finalizer responses, and tool-only results from artifacts, and calls ordinary `replay_episode` for child loops. It verifies ready/dispatch order, ref values, resource/policy decisions, context renders, outputs, and citations without starting a model, process, network connection, sandbox, persistent memory store, or external tool. Timing/queue samples are volatile and separate.

## Notebook cells owned by this part

1. After `waypoint-plan-gate`, add `waypoint-execution-gate` (CPU): all three modes, chunk-boundary streaming, refs/fan-out, resource conflicts, trust propagation, scoped contexts, checkpoint/resume, and replay with fake models/backends.
2. After `waypoint-planner-probe`, add `waypoint-dag-smoke` (live): a tiny linear/fan-out/trap set for `plan_solve`, `rewoo`, and `dag`, with raw plan/journal inspection before any longer run.
3. Extend `waypoint-autotune` with bounded slot/worker/prefetch/resource-pool candidates on representative linear and fan-out tasks. Keep the winner frozen for each scored mode.
4. Add `waypoint-scheduler-report` after `waypoint-baseline-report`: record-derived node latency, critical path, wall/critical-path ratio, utilization, queue and migration evidence, with unrun cells explicit.
5. Preserve shared-cell identity and execute the new CPU gate in `tests/test_notebook_05.py`.

## Ordered implementation tasks

1. Implement output artifacts, ref selection/substitution, runtime policy reauthorization, and trust propagation.
2. Implement streaming node extraction, provisional queues, final-validation discard, and the global commit barrier.
3. Implement the shared GraphScheduler, resource/rate locks, bounded workers/queues, counters, and no-starvation behavior.
4. Implement tool-only/subtask executors, node-scoped contexts/recitation, and finalizer citations.
5. Add the three explicit mode drivers and their eligibility rules without changing ReAct.
6. Add node checkpoints, resume, read-only run replay, and golden execution fixtures.
7. Add the optional Tidemark/Steadyhand hooks with default compatibility tests.
8. Add notebook gates/smoke/report and autotune integration; run final-tree checks and publish below.

## Tests

- **Unit:** chunk at every character and randomized boundaries; malformed/truncated JSON; strict literals/pointers; schema compatibility; zero/large fan-out; deterministic ready sets and critical-path arithmetic.
- **Scheduler integration:** deps never run early; reads overlap; two writers never share a resource; irreversible checks and ASK gate; read rate limits; bounded queues/RAM; no nested process pools; all model purposes capped; required work does not starve.
- **Modes:** each mode runs its intended path and only that path; ReWOO rejects model-needing nodes; DAG has no local repair; finalizers cite DONE node ids and cannot call tools.
- **Context/security:** node sees no global history/other trace; live plan tail is typed/bounded; dependency trust and initial child taint survive resume; changed substituted args require a new decision/grant; default Tidemark/Steadyhand goldens unchanged.
- **Replay/resume:** DONE nodes never reexecute; crashes at every node event recover safely; no model/process/network/persistent-memory/external tool on replay; edited output/order/ref/trust/journal hashes fail exactly.
- **Evaluation:** measured node latencies produce critical-path and wall-ratio records; no fan-out speedup is asserted without raw live samples; utilization only counts ready windows.
- **Notebook:** exact order/syntax/no outputs/shared cells/secrets and real execution gate.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_waypoint_modes.py tests/test_waypoint_scheduler.py \
  tests/test_waypoint_streaming.py tests/test_waypoint_context.py tests/test_waypoint_security.py \
  tests/test_waypoint_replay.py tests/test_tidemark_assembler.py tests/test_steadyhand_security.py \
  tests/test_notebook_05.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After remote verification, independently on fresh T4 and L4:

1. Run through `waypoint-dag-smoke` using the primary model. Inspect streamed candidates, final schema validation, PlanCheck/preflight, and confirm zero tool calls before `plan_committed`.
2. Run the same tiny eligible ids in `plan_solve`, `rewoo`, and `dag`; inspect task inputs, tools, call purposes, outputs, citations, and all intended configuration differences.
3. On fan-out cases confirm ready reads overlap and same-resource writes/irreversible actions do not. Inspect rate-limited reads and dependency-blocked windows.
4. Compare measured wall time with computed critical path only within the same frozen GPU/shape/scheduler cohort. Do not use the brief's external speedup figures as local results.
5. Verify all model purposes stay within slot capacity; review queues, CPU-ready/model-ready utilization, migrations, RAM/VRAM/disk, and Drive lag. Keep cache-pinned and work-conserving runs separate.
6. Pause/disconnect and resume; verify DONE artifacts are reused and replay produces no external execution. Drain mirrors and retain run/node/child evidence and scheduler reports.
7. Run stop/cleanup. Part 4 can begin after the pre-GPU Handoff's remote verification regardless of this independent review.

## Acceptance criteria

- All three modes run end to end with explicit eligibility, identical required controls, and record-derived evidence.
- Streaming overlaps parsing/preparation but never bypasses final validation, global checks, or whole-plan preflight.
- Refs are type-correct, outputs scoped, trust propagated, resources serialized, and every model call bounded by usable slots.
- Node contexts show typed live plan status without global history; replay/resume repeats no side effects and never reruns DONE nodes.
- CPU tests and the implementation/pre-GPU Handoff publication pass before user GPU review; the next part is not blocked by that review.

## Pitfalls and explicit non-goals

- Do not copy LLMCompiler's string substitution, unbounded asyncio creation, or LangChain dependency; use the pinned source only as design context.
- Do not call provisional parsing safe execution, confuse tool return with postcondition success, or infer an effect/resource from an untrusted label.
- Do not silently turn a ReWOO subtask into an extra model worker, add local repair to `dag`, or compare unlike cache/scheduler shapes.
- Do not truncate required node inputs, share global history/memory connections, create per-node process pools, or let Drive stall model-ready work.
- No R0–R5 ladder, adaptive recursion, public benchmark, critical-path-first policy, vLLM, second model, or C++ simulator belongs here.

## Phase delivery and pre-GPU Handoff

This runs after implementation, not for planning-only edits.

1. Inspect `git status --short --untracked-files=all`; stay on `main`, preserve unrelated dirty paths, and pull only clean with `git pull --ff-only origin main`.
2. Run phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the final tree. Record counts/skips and remove only generated non-deliverables from those checks. Any red check blocks publication.
3. Stage exact part-owned paths only. Never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force push, automatically rebase/merge, or expose tokens. Exclude results/models/embeddings/DBs/blobs/slot snapshots/notebook outputs/private prompts/memory.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Waypoint: implement part 3 DAG execution modes` and record the implementation SHA.
5. Write the pre-GPU `Waypoint/Handoff.md`, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered scope/interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered notebook cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; setup, secret-name-only auth, resume, Drive mirror, cleanup; user checklist; suggested run ids and retained manifests/journals/metrics/samples/reports; durable local/Drive paths and restore commands; current limitations/dirty paths/excluded options; and part 4's exact setup, first test/cell, and acceptance gate.
7. Commit only `Waypoint/Handoff.md` as `Waypoint: hand off part 3 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both commits with `git push origin main`; verify remote `main` equals the local Handoff commit with `git ls-remote`. Stop on failure; no force, automatic history resolution, or retry loop.
9. Once remote-verified, part 4 may start immediately. `pushed_acceptance_pending` does not block it.
10. The user independently reviews GPU results/fixes. Do not create a post-GPU Handoff, second completion commit, evidence-verification workflow, or agent-owned GPU fix cycle; later issue requests are new tasks.
