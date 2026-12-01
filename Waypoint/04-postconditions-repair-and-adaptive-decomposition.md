# Part 4 — Postconditions, local repair, adaptive decomposition, and full Waypoint

**Track:** [Waypoint, Day 5 of 10 (Nov 11, 2026)](https://agent-track-day-5-of-10-nov-11-2026-z3xi.pages.grok.bot/)
**Milestone / effort:** brief evenings 7–9: postconditions/R0–R5 with frozen DONE nodes, then `adapt`; trap-task improvement over `dag` and the success-versus-depth curve are measurements, not promised outcomes
**Package:** `src/waypoint/`
**Depends on:** [part 3](03-execution-modes-and-dag-scheduler.md), its node artifacts, deterministic scheduler, contexts, policy gates, and replay
**Produces:** programmatic-first monitoring, bounded R0–R5 repair, structural plan diffs, full `waypoint` mode, and AND/OR as-needed `adapt` decomposition

## Outcome and scope

A tool returning is not the same as a node succeeding. Verify each node against its declared postcondition, using deterministic checks first and a local model judge only when no programmatic check can decide. On failure, choose the cheapest safe rung and preserve unrelated completed work. Every repair is bounded, journaled, replayable, and explicit about unknown side effects.

Full `waypoint` combines DAG + PlanCheck + postconditions + the complete repair ladder. `adapt` starts by trying the task directly and recursively decomposes only after failure, with AND/OR combinators and a frozen depth limit. Existing `react`, `plan_solve`, `rewoo`, and `dag` behavior remains unchanged.

## What already exists

- Part 2's `Postcondition`, `checks`, alternatives, tool contracts, PlanCheck, immutable plan hashes, and Bulkhead preflight.
- Part 3's `NodeResult`, run/node events, scheduler states, child episodes, trust propagation, output artifacts, and recorded execution.
- `src/steadyhand/recovery.py`, `faults.py`, and `eval/suite.py`: existing typed recovery, seeded fault schedules, recovery budgets, and forced failures. These supply R0 evidence without inventing a second fault injector.
- `src/steadyhand/policy.py`: retry/idempotency/exec restrictions, verify probes, and alternatives. Non-idempotent writes and exec cannot be automatically retried.
- `src/steadyhand/security.py` and `bulkhead/approvals.py`: exact one-shot grants, ASK escalation, and linked approved episodes.
- `src/steadyhand/eval/suite.py`: `store_diff`, `score_diff`, and objective-based success.
- `src/bulkhead/backends/base.py`: typed exec results distinguish nonzero exit, timeout, resource exhaustion, setup failure, and output truncation.
- `src/toolsmith/api.py`: strict structured output for a local judge through the resident Toolsmith model.
- `src/tidemark/compaction.py` and `source_check.py`: slot-leased compactor/judge and cited evidence checks.
- `src/tidemark/recitation.py`, `assembler.py`, and `session.py`: typed plan tail, safe boundaries, and logical checkpoints.
- `src/tidemark/scheduler.py`: priority/arrival slot leases, judge/compactor kinds, and shared bounded CPU/I/O pools.
- `src/toolsmith/evaluation/metrics.py`: rates, intervals, percentiles, and paired bootstrap.

## What this part adds

```text
src/waypoint/monitor.py                      # Monitor, verdicts, programmatic checks, judge protocol
src/waypoint/judge.py                        # strict local structured judge and labeled evaluation hooks
src/waypoint/repair.py                       # RepairController, rung eligibility, budgets, oscillation guard
src/waypoint/versions.py                     # immutable versions, structural diffs, DONE reuse bindings
src/waypoint/decompose.py                    # 2–5-child closed decomposition schema and graph grafting
src/waypoint/adapt.py                        # direct-first recursive AND/OR executor
src/waypoint/journal.py                      # monitor/repair/version/decomposition events
src/waypoint/replay.py                       # recorded judges, compactor output, repairs, and versions
src/waypoint/modes.py                        # waypoint and adapt added without altering earlier rows
tests/fixtures/waypoint/monitor/             # labeled programmatic/judge outcomes and false-pass controls
tests/fixtures/waypoint/repair/              # seeded trap/fault/crash/version goldens
tests/test_waypoint_monitor.py
tests/test_waypoint_repair.py
tests/test_waypoint_adapt.py
tests/test_waypoint_versions.py
tests/test_waypoint_replay.py
tests/test_notebook_05.py
notebooks/05_waypoint.ipynb
Waypoint/Handoff.md
README.md
```

No new runtime dependency is introduced. Programmatic predicates are reviewed registered functions, never `eval` of planner text. A local judge uses the same resident model by default and consumes model slots like every other call.

## Monitor and postcondition contract

`Monitor.check(node, result, environment)` returns a typed `MonitorVerdict`:

```text
node/instance/attempt, postcondition hash,
outcome=pass|fail|unavailable|not_applicable,
check_kind, evidence refs/hashes, reason code,
programmatic results, judge request/answer hashes,
volatile elapsed/usage
```

Check order and failure behavior:

1. **Schema:** validate result/output and required fields with `jsonschema`; a malformed result fails, never passes vacuously.
2. **Independent programmatic check:** final store diff via existing scorers; file hash/content/existence inside a run-owned workspace; SQLite rows; test runner/exit evidence; or a reviewed predicate. File checks do not follow sandbox-created symlinks. A failed positive control is `setup_failure`, not a task failure/pass.
3. **Read-only verification tool:** execute through the same validation, guard, Bulkhead, fault, and audit path. Count its model/tool/resource cost and require its own schema/sanity checks. Never use a write as a monitor.
4. **Local judge last:** only for a declared non-programmatic postcondition. A fixed closed response schema returns `{"verdict":"pass"|"fail"}`. `fail`, malformed/truncated output, unavailable backend, timeout, or ambiguity cannot become a pass. Infrastructure unavailability is `unavailable`, not semantic failure.

The judge sees only the node goal, postcondition, bounded cited output excerpts, and independent evidence; no global history or hidden reasoning. Pin its prompt/schema/model/seed/temperature/token limit. The run records judge calls under `kind="judge"`, including when it shares an episode's slot under the existing scheduler rules. A labeled CPU fixture includes true/false/ambiguous cases and measures judge false pass/false reject only when a real judge runs; scripted answers are plumbing evidence.

`unavailable` follows bounded infrastructure handling; `fail` enters repair; `not_applicable` is legal only for a mode that explicitly disables postconditions. Full Waypoint requires a declared decidable postcondition for every node that affects final success or gates an irreversible action.

## Repair ladder R0–R5

`RepairController` chooses the cheapest eligible rung, records why, and enforces per-node/per-run limits. It runs only at safe node boundaries; no running write is assumed reversible.

| Rung | Trigger and implementation | Safety/failure behavior |
|---|---|---|
| R0 retry node | Transient tool error; use the existing Steadyhand recovery policy/backoff | Only policy-approved idempotent/safe retries; non-idempotent/exec and unknown-effect timeout never auto-repeat |
| R1 rerun node loop | Executor wandered without a relevant external effect; fresh node context, same goal | Preserve the same inputs/policy/budget. An idempotent lost acknowledgement verifies by id first; irreversible/unknown effects require ASK |
| R2 decompose node | Node is too hard; replace the failed subtask with 2–5 children | Closed decomposition schema, AND/OR combinators, frozen depth/count ceilings, full PlanCheck/preflight of the graft; no decomposition of an already-done irreversible effect |
| R3 patch subgraph | A runtime assumption/observation invalidates a node | Quiesce at safe boundaries; replace only the failed node and descendants; DONE nodes frozen; new `plan_version` and structural diff |
| R4 full replan | Goal/global approach misunderstood; request a new graph using a bounded cited failure summary | New full immutable graph with explicit DONE reuse bindings; never rerun retained DONE work; cap full replans and detect oscillation |
| R5 escalate | Budget exhausted, permission needed, unsafe/no eligible rung | End `escalated`/`permission_required` with exact Bulkhead grant evidence; no auto-approval and no fake success |

Existing child recovery is included in cost and can be the mechanism for R0, but the run-level rung and reason are still journaled. A failed repair does not silently climb past an excluded rung. Exhaustion produces `repair_exhausted` with the attempted rung history.

### R2 decomposition schema and graft

The model emits closed JSON containing `parent_node`, `reason_code`, `combinator="and"|"or"`, and 2–5 child Nodes. It cannot rewrite unrelated/DONE nodes. Children receive deterministic ids derived from parent/version/index, and their dependencies are checked after grafting. AND requires every child DONE; OR selects the first successful valid branch and skips unstarted siblings.

Only independent/read-only OR branches may execute concurrently. Write/exec/irreversible alternatives run serially in declared order against isolated snapshots where supported; after a success, no later effectful alternative runs. A failed speculative branch with an outside effect makes the run `unknown_effects` and blocks further speculation. Depth and total expanded-node limits apply across every repair, not separately per recursion branch.

### R3/R4 immutable versions and repair locality

`PlanVersion` records:

```text
plan_version, plan_id, parent_version/id/hash, cause/rung, failed node ids,
canonical plan/hash, structural diff, reused DONE bindings,
created at a safe journal seq (not a semantic clock value)
```

The structural diff lists added/removed/changed nodes with changed field paths and dependency edges. A changed goal/tool/effect/resource/check/output on a DONE node is forbidden. R3 reuses original DONE ids/artifacts directly. R4 may bind a new node to a DONE result only through explicit `reuse_of`, compatible goal/tool/output schema, valid artifact hashes, and unchanged policy requirements; retained DONE work is never reexecuted.

If a new candidate repeats an earlier active plan hash or alternates versions without new evidence, stop `repair_oscillation`. Frozen DONE outputs remain trusted/untrusted as originally recorded. Replanning cannot upgrade trust, broaden policy, or revoke an already-observed invalidation.

Metrics derive from versions and child journals:

```text
repair_locality = retained DONE nodes / DONE nodes before repair  # zero denominator -> null
wasted_tokens   = actual model tokens on nodes later discarded
replans/task    = R3 + R4 counts, with R2/R0/R1 kept separate
irreversible_effect_violations = effects later invalidated by an upstream failure
```

The brief's target is zero irreversible-effect violations for `waypoint`; this is a target to test, not a value to write before records exist. Trap-task success versus `dag` is reported as a paired difference with every unpaired id, not forced positive.

## Full `waypoint` and `adapt` modes

`waypoint` enables the accepted DAG, complete PlanCheck/preflight, node postconditions, and R0–R5 under one frozen `RepairConfig`. No mode-specific tool privileges or easier gold are allowed.

`adapt` deliberately differs:

1. Try the goal directly with a fresh Steadyhand subtask and its declared monitor.
2. On success, finish without a planner call. On eligible failure, request a 2–5-way decomposition and recurse only on failed required children.
3. Enforce `max_depth`, model/tool/token/wall budgets, and node/expansion ceilings. At the depth limit, return the last monitored failure instead of decomposing again.
4. AND stops scheduling required descendants after a failure; OR stops after a valid success and never runs later effectful alternatives. Every state transition and skipped branch is journaled.
5. Do not apply R3/R4 in `adapt`; those belong to `waypoint`. R0/R1 remain only under their declared shared policy.

The success-versus-max-depth curve uses the same task ids and controls at each declared depth, including depth 1/direct controls. The brief's ADaPT recursion is design context; Waypoint does not import its OpenAI driver or copy its global-environment mutation into concurrent runs.

## Compaction, checkpoints, replay, and compatibility

R4 uses a deterministic failure bundle of node ids, reason codes, failed postconditions, relevant plan diffs, and source refs. When configured, Tidemark's existing compactor produces a cited summary through `CompactionEngine`; unsupported entries are dropped by the existing source checker. Compactor unavailability does not permit uncited model prose to become evidence: use the bounded deterministic failure record or stop according to `RepairConfig`.

The compactor and judge share the frozen model-slot semaphore; a due hard-limit compaction retains existing priority. Their calls and post-repair re-prefill are included in cost. No background CPU judge/index pool may change a verdict; concurrent evaluation returns results in candidate order.

Commit a logical checkpoint after every monitor verdict, repair decision, and plan version. It links the journal prefix hash, active plan/version, node states, DONE output artifacts, child checkpoints, blob catalog revisions, and frozen runtime identity. Crash tests immediately before/after each commit produce zero or one version, never a half-applied graft. Resume first serves all recorded repairs/compactions/judgments, then permits live work only at the next safe boundary.

Default replay serves recorded judge answers and compactor candidates by request hash, re-runs deterministic monitors/PlanCheck/diffs, reuses DONE artifacts, and replays child Steadyhand journals. It makes no model, tool, network, process, sandbox, persistent-memory, or other external call. Editing a verdict, rung reason, diff, reuse binding, or artifact hash fails at its exact event/field. Timings/utilization remain volatile.

Earlier modes and all Waypoint-off legacy episodes keep their schemas, manifests, hashes, and behavior. `REPAIR_CONFIG_VERSION = 1` and `DECOMPOSITION_SCHEMA_VERSION = 1` join only runs that enable those features.

## Integration boundaries and utilization

- **Toolsmith:** constrained decomposition/judge responses and native model parsing; no tool execution in the shim.
- **Steadyhand:** per-node loop, R0 recovery, policy-safe retries, faults, child journals, and approval lineage.
- **Bulkhead:** actual authorization, irreversible ASK, taint/trust, sandbox and independent effects. Waypoint never grants or rolls back authority itself.
- **Tidemark:** scoped node contexts, typed live recitation, cited failure compaction, checkpoints, slot/pools, and resource telemetry.
- **Later components:** part 5 consumes raw monitor/repair/version events; Day 6 can reuse the paired metrics; Day 7 must treat any future sub-agent as a fresh context/namespace with explicit cited digest; Day 9 consumes timing/queue/critical-path records without semantic timing fields contaminating replay.

Monitor programmatic checks run on the shared CPU pool; judge/decomposition/compaction calls fill only leased slots. Other independent ready nodes may proceed while a failed node waits for a repair model call, subject to dependency/resource/security constraints. Irreversible or same-resource work remains stopped. Prefetch repair inputs under RAM limits, but required current-node evidence precedes speculative work. Record repair-ready/dependency-idle windows separately and never create synthetic work to meet the 95%/85% tuning targets.

## Notebook cells owned by this part

1. After `waypoint-execution-gate`, add `waypoint-repair-gate` (CPU): labeled monitor outcomes, every R0–R5 rung, seeded trap faults, AND/OR/depth behavior, crash/resume, frozen DONE nodes, and no-effect replay.
2. After `waypoint-dag-smoke`, add `waypoint-repair-smoke` (live): small `dag`, `waypoint`, and `adapt` comparison with the real programmatic monitors and judge; inspect raw judge/repair evidence before any matrix.
3. Add `waypoint-adapt-depth` immediately after that smoke: the declared own-suite depth curve, resumable per `(task, depth)` unit. TextCraft's public depth run belongs to part 5.
4. Extend autotune only during the unscored stage with shared/dedicated judge/compactor policy and bounded repair-worker choices; freeze all choices before paired scoring.
5. Extend notebook structural tests and execute the real CPU repair gate.

## Ordered implementation tasks

1. Implement programmatic monitors, strict verdict/evidence formats, the structured judge, and labeled monitor fixtures.
2. Implement R0/R1 eligibility using existing recovery/idempotency/policy evidence; prove unsafe retries impossible.
3. Implement decomposition parsing/grafting, AND/OR semantics, depth/count limits, and adaptive direct-first execution.
4. Implement R3/R4 versions/diffs/DONE reuse, failure bundles/compaction, oscillation detection, and R5 escalation.
5. Add full `waypoint` configuration and preserve every earlier mode.
6. Add checkpoint/replay support, crash matrices, trust/policy compatibility, and all repair metrics.
7. Add notebook gates/live cells and extend bounded autotune without changing scored shapes.
8. Run exact final-tree verification and publish the implementation/pre-GPU Handoff below.

## Tests

- **Unit:** every postcondition kind, malformed evidence, failed positive controls, judge false-pass controls, rung eligibility, version diffs, reuse validation, locality/wasted-token formulas with zero denominators.
- **Integration:** seeded failures force each rung reproducibly; DONE nodes remain untouched; R3 affects only failed descendants; R4 reuse is explicit; R5 has exact grants and no auto-approval; all six mode configurations retain their intended controls.
- **Adaptive:** direct success avoids planning; failure-only recursion; AND/OR short circuit; effectful OR branches never race; depth ceiling and success/depth records use identical ids.
- **Security/replay:** no non-idempotent/unknown-effect retry; untrusted repairs cannot widen policy; ordinary replay has no model/tool/process/network/persistent-memory effects; every tampered monitor/diff/version/judge/compaction record fails exactly.
- **Crash/runtime:** before/after every commit; resume with one epoch/version; shared slot caps include judge/compactor/decomposer; required CPU work precedes prefetch; queues/RAM bounded; no starvation.
- **Evaluation/notebook:** trap pairs and unpaired ids remain visible; no target is emitted as a result; ordered/AST/shared-cell/no-output/secret checks and the real CPU gate pass.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_waypoint_monitor.py tests/test_waypoint_repair.py \
  tests/test_waypoint_adapt.py tests/test_waypoint_versions.py tests/test_waypoint_replay.py \
  tests/test_waypoint_modes.py tests/test_notebook_05.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

On separate fresh T4/L4 sessions after the Handoff is remote-verified:

1. Run through `waypoint-repair-smoke`; inspect one programmatic pass/fail, judge false-pass controls, and each failure's evidence before accepting any repair outcome.
2. Review forced trap tasks under `dag` and `waypoint`: exact plan diffs, retained DONE nodes, rung reasons, wasted tokens, repair locality, and irreversible-effect violations. Report the measured paired result even if Waypoint loses.
3. Run the declared `adapt` depths on identical own-suite ids; inspect direct-only successes, AND/OR branches, depth exhaustion, and total model/tool cost.
4. Verify unsafe retries and effectful OR races do not occur, and every irreversible/invalidated action follows Bulkhead ASK/policy evidence.
5. Check judge/compactor/decomposer slot leases, queue/utilization windows, migrations, RAM/VRAM/disk and Drive lag. Keep any pinned cache and work-conserving throughput cohorts separate.
6. Disconnect/resume across a repair boundary, verify exactly one committed version and no DONE rerun, then replay without side effects. Retain manifests, run/child journals, versions/diffs, judge evidence, resource samples and reports.
7. Drain mirrors and run stop/cleanup. Part 5 may begin after publication without waiting for this review.

## Acceptance criteria

- Every monitored node has independent evidence; judge failure never becomes a pass and real judge quality is measured separately from scripted plumbing.
- R0–R5 are bounded, eligible, journaled, and replayable; R3/R4 never reexecute frozen DONE work and irreversible effects are gated.
- Full `waypoint` and direct-first `adapt` work without changing earlier modes; the depth curve and trap comparison come only from records.
- CPU/security/crash/replay tests pass and the implementation plus pre-GPU Handoff are remote-verified. Part 5 is not blocked by independent GPU review.

## Pitfalls and explicit non-goals

- Do not use planner-supplied Python as a predicate, treat a nonzero test exit as infrastructure, or hide a failed positive control.
- Do not auto-retry non-idempotent/unknown effects, oscillate plans without a cap, approve R5 automatically, or claim rollback of irreversible actions.
- Do not count a compactor summary as evidence without source checks, or drop its model/re-prefill cost.
- No public benchmark adapter, plan-or-act router, plan library, second planner model, vLLM, PDDL planner, critical-path-first scheduler, or training-data export is core scope here.

## Phase delivery and pre-GPU Handoff

Only implemented, CPU-tested work enters this procedure; planning-only changes do not.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and use `git pull --ff-only origin main` only on a clean tree.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only check-generated non-deliverables. Any red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`, never `git add -A`/`git add .`; never reset hard, clean, force push, or expose tokens. Exclude results/models/embeddings/DBs/blobs/slots/outputs/private prompts or memory.
4. Review the staged diff and `git diff --cached --check`; commit `Waypoint: implement part 4 monitored repair and adapt`; record the implementation SHA.
5. Write pre-GPU `Waypoint/Handoff.md` with status `pushed_acceptance_pending`, base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and pending T4/L4 evidence.
6. Include ordered cells, model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler/repair settings, setup and secret-name-only auth, resume/Drive/cleanup, user review checklist, suggested run ids and retained evidence, durable paths/restore commands, limitations/dirty paths/exclusions, and part 5's exact setup, first test/cell, and acceptance gate.
7. Commit only the Handoff as `Waypoint: hand off part 4 for GPU acceptance`, separate from the implementation commit.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit via `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic rebase/merge, or infinite retry.
9. Remote verification immediately unlocks part 5; `pushed_acceptance_pending` means only live review is pending.
10. The user owns independent GPU outcomes and fixes. No post-GPU Handoff, second completion Handoff, evidence-verification workflow, or agent-owned bug-fix cycle is added; a later specific issue is a new task.
