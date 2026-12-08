# Part 4 — Five topologies, task suite, and Plumbline bridge

**Track and source:** [Switchboard, Agent Track Day 7 of 10 (Nov 13, 2026)](https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/).
**Milestone / effort:** brief evening 7: `sas`, `sas_roles`, `orchestrator`, `pipeline`, and `ensemble` run the same suite through Plumbline-compatible records at the same token cap. This is an implementation target, not evidence that any topology has run or won.
**Package / component:** `src/switchboard/topologies/`, `src/switchboard/eval/`, and versioned Switchboard task data.
**Depends on:** [part 3](03-orchestrator-artifacts-ledger-verifier.md): orchestrator/artifacts/ledger/verifier, and all earlier kernel/supervision/runtime contracts.
**Concrete outputs:** five interchangeable topology adapters, a 40-task three-family main suite plus the separate five-task conflict suite, equal team-wide accounting budgets, and durable Plumbline-compatible episode/metric records.

## Outcome and scope

Compare coordination strategies rather than model/vendor/tool budgets. All topologies use the same Qwen3-8B profile, semantic tool availability, initial snapshots, declared seeds, equal total token/call caps, independent final-state oracles, and frozen resource shape. Differences in parallelism and role/context layout are the intended treatment.

The single-agent baseline remains strong and unchanged algorithmically. Team overhead is never hidden by allowing more tokens, dropping failures, coalescing independent ensemble calls, or counting only completed tasks.

## What already exists

- Part 3 supplies the complete `orchestrator` topology, verified artifacts, decision ledger, independent worker contexts, and replay.
- `src/waypoint/modes.py`: `run_plan_mode` runs the existing full `waypoint` strategy with claims and replay. `sas` delegates here rather than reimplementing ReAct/PlanIR/repair.
- `src/waypoint/eval/react.py`: existing ReAct runner is available for control/reference checks but is not relabeled as the brief's full Waypoint `sas` baseline.
- `src/waypoint/types.py`: only six legacy `Mode` values. `sas` maps internally to `Mode.WAYPOINT`; the other four topology names never enter that enum.
- `src/plumbline/suite.py`, `oracles.py`, `snapshots.py`: converted Waypoint/Plumbline task specifications, fresh state, final-state/action oracle, and non-vacuous controls.
- `evaluation/data/plumbline_core_v1/`: all 36 reviewed Waypoint tasks and their source hashes, constraints, clusters, snapshots, references, and eligibility. These are source data, not Switchboard outcomes.
- `evaluation/data/waypoint_tasks_v1.jsonl`: 28 store and 8 sandbox tasks. Existing plan-mode sandbox ineligibility must stay listed rather than silently producing a smaller “full” matrix.
- `src/plumbline/stats.py`: generic `task_counts`, `pass_k_curve`, `group_metrics` inputs, `pair_rows` with configurable fields, clustered intervals, sign-flip/Holm, and power planning.
- `src/plumbline/reliability.py`: outcome/trajectory/resource consistency from generic rows with task ids, success/exclusion, tool names, and resource values.
- `src/plumbline/runtime.py`: shared phase runtime and starvation/prefetch counters, reusable without using Plumbline's Waypoint-only `EpisodeKey` or `SQLiteQueue` row schema.
- `src/plumbline/queue.py`: the durable WAL/claim/checkpoint pattern. Its public record contract validates Plumbline `EpisodeKey`, so Switchboard needs its own topology-keyed queue rather than weakening that validation.
- `src/plumbline/eval/tuning.py`: correct replay-clean selector and immutable `PlumblineFrozen` shape used by scored phases.
- `src/tidemark/assembler.py`: independent `PrefixStableSession`s and a pure recitation hook; `sas_roles` deliberately uses one session, not many session objects with cosmetic role names.
- `src/steadyhand/idempotency.py`, `journal.py`: effect/idempotency evidence used to isolate ensemble candidates and prevent a selected result from being applied twice.
- Part 2's claimed worker and part 3's verifier provide every non-`sas` model role through the same budget/slot/recording broker.

## What this part adds

```text
src/switchboard/topologies/__init__.py
src/switchboard/topologies/base.py             # TopologyAdapter, TeamRequest, TeamResult
src/switchboard/topologies/sas.py              # unchanged Waypoint-mode delegate
src/switchboard/topologies/sas_roles.py        # one-context sequential role executor
src/switchboard/topologies/orchestrator.py     # part 3 adapter behind common interface
src/switchboard/topologies/pipeline.py         # fixed plan/execute/review stages
src/switchboard/topologies/ensemble.py         # K isolated candidates + deterministic vote/verifier
src/switchboard/broker.py                      # recording, equal-budget model admission across roles
src/switchboard/tasks.py                       # SwitchboardSuite, family/topology eligibility, validation
src/switchboard/eval/records.py                # TeamEpisodeRecord, generic Plumbline row conversion
src/switchboard/eval/grid.py                   # balanced topology/trial grid and pair identities
src/switchboard/eval/queue.py                  # topology-keyed WAL SQLite queue, claims, checkpoints
src/switchboard/eval/runner.py                 # resume/retry/oracle/replay/durable commit
src/switchboard/eval/metrics.py                # pass^k, costs, redundancy, error amplification
src/switchboard/eval/plumbline.py              # direct calls into Plumbline statistics/reliability
src/switchboard/eval/topology_gate.py           # five-mode CPU control gate
evaluation/data/switchboard_tasks_v1/           # index + 40 main task docs + source/snapshot hashes
evaluation/data/switchboard_fixtures_v1/        # only four new main fixtures; existing ones linked
tests/fixtures/switchboard/topologies/         # scripted role turns, state votes, failure cases
tests/test_switchboard_topologies.py
tests/test_switchboard_tasks.py
tests/test_switchboard_broker.py
tests/test_switchboard_eval_runner.py
tests/test_switchboard_metrics.py
tests/test_notebook_07.py
notebooks/07_switchboard.ipynb
Switchboard/Handoff.md
README.md
```

No Plumbline/Waypoint source suite or legacy mode is edited. No topology-specific package is imported by the planning scaffold; these files are implementation-time additions only.

## Task suite and independent scoring

`switchboard_tasks_v1` has exactly 40 main tasks. It retains all 36 Waypoint/Plumbline source tasks with their ids, source row hashes, goals, gold, evidence labels, snapshots, references, constraints, and original eligibility, and adds four reviewed tasks: independent parallel aggregation, a sequential TravelPlanner-style constraint chain, a tool-heavy cross-check, and a mixed join with a negative control. The five conflict tasks from part 3 stay in `switchboard_conflicts_v1`, outside the main 40 and outside router fitting.

A review assigns every main task to exactly one family—`parallel`, `sequential`, or `tool_heavy`—before any topology outcome exists. Tool-heavy means a declared available set of at least ten actual registered tools, not ten hypothetical file APIs. The original eight Plumbline clusters, augmented for the four new tasks, remain the uncertainty clusters; the three families are reporting strata, not a replacement for clustered inference.

New tasks use actual Waypoint-compatible `wp_sb_...` ids and strict source/snapshot/oracle documents, fresh executable references, evidence labels, and null controls. Existing sandbox tasks retain their declared `unsupported`/ineligible cells for plan-style topologies. Any shared-write topology that cannot isolate or serialize effects is likewise `ineligible:shared_write`, never run unsafely to fill a cell.

`SwitchboardSuite` composes the existing Plumbline task/oracle/snapshot objects with a separate topology-eligibility overlay. `StateOracle` scores final state/actions, not final prose. Reference and null controls prove each new task solvable and non-vacuous. Source-data counts are not model results, and planned matrix dimensions are not completed run counts.

## Common topology and equal-budget contract

`TopologyAdapter.run(TeamRequest) -> TeamResult` returns a versioned record with task/topology/trial/seed, child team/journal links, final-state/oracle evidence, success or exclusion, actual model calls by role, prompt/completion tokens, tool calls, whole-run wall time, verifier stats, duplicate/redundant calls, and first failing field. `TeamEpisodeKey` remains outside Waypoint `Mode` and Plumbline `EpisodeKey`.

`BudgetedModelBroker` is the only model path for every topology and purpose, including lead/worker/verifier/planner/solver/repair/judge/compactor. It:

1. renders/counts the actual prompt and rejects it if it exceeds the remaining team budget or required slot context;
2. leases through `SwitchboardRuntime` for the whole request and forwards the exact `id_slot`;
3. limits completion allowance to the remaining equal cap without silently relabeling truncation as success;
4. records request/response hashes, occurrence, role, usage, timings, and native outcome;
5. deducts actual prompt/completion usage from child/service evidence and returns `budget_exhausted` at the cap.

The equal cap includes all roles and verification. Semantic tool availability is identical across topologies even when the lead intentionally does not call tools. Sampling/model/protocol and per-task total model/tool caps are frozen; a role's internal per-turn maximum does not create a larger team budget. Infrastructure outcomes are retried only under the declared bounded policy and are never counted as model failures.

A separate budget-ladder configuration declares capped points before results for the brief's success-versus-token curve. Its highest point remains a hard safety ceiling; do not call a finite run “uncapped” unless it truly has no token cap, and never remove the wall/tool safety caps.

## The five topology adapters

### `sas`: unchanged Waypoint baseline

`sas` calls `run_plan_mode` with `mode="waypoint"` on the same source suite through factories wrapped by the budgeted recording broker. It uses the existing planner, execution, monitors, R0–R5 repair, finalizer, claims, journals, and replay. No Switchboard repair or delegation is inserted into that algorithm. Its additional team cap can end a unit `budget_exhausted`; the cap is recorded as an evaluation wrapper, not a change to legacy Waypoint defaults.

### `sas_roles`: one context, sequential roles

One actor and one `PrefixStableSession` play lead, each worker, and verifier in sequence. Role text is appended after the frozen system prefix; role-specific `allowed_tool_names` and Bulkhead policy still constrain each turn. The same recitation/session state carries forward deliberately. Every transition is a typed role event, and the role executor makes no claim of independent contexts or concurrent workers. Verifier decisions use the same deterministic-first path, with any judge call made as the verifier role in that same context.

### `orchestrator`: separate contexts and centralized verification

Part 3's lead/worker/verifier implementation is exposed unchanged behind `TopologyAdapter`. Workers have independent contexts and narrowed manifests, results pass the verifier before merge, and artifacts/ledger versions remain visible. This is the centralized condition for later error-amplification comparisons.

### `pipeline`: fixed plan, execute, review

A fixed plan stage emits bounded Briefs; one or more execute stages produce authorized artifacts; a review stage applies the same verifier and merge rules. There is no dynamic lead between stages and no free-form repair loop. Inputs/outputs, ledger version, and done conditions cross stage boundaries only as typed messages/handles. Any execute-stage parallelism must fit the frozen runtime and preserve resource/effect ordering.

### `ensemble`: isolated independent candidates and selection

`K` candidates run the same task independently with the same model, tools, initial state, and seed schedule, without inter-agent messages before selection. `K` and worker concurrency are bounded/frozen, not assumed equal. Each candidate has an isolated store/workspace, so two candidates cannot duplicate a real external effect.

Selection first compares canonical structured output/final-state hashes: an exact majority wins deterministically. A tie or noncanonical result goes to the same verifier for evidence-based selection; it is not a random vote. The selected snapshot/evidence becomes the run's output without rerunning the winning tools. Duplicate candidate work remains in redundancy/cost metrics; it is never coalesced to make ensemble look cheaper. This is the independent condition for error amplification.

## Capacity and fair execution

T4 2×16K and L4 4×16K are starting candidates only, with 32K tall configurations derived from measured resources and model/KV requirements. Always record `total_context = per_slot_context * total_slots`; reduce slots before context and record impossible required configurations `did_not_fit`, never by deleting hard tasks or shortening contexts. All five topologies use the same frozen scored shape after bounded unscored autotune; no resource setting changes during a paired comparison, and `pinned`/`work_conserving` evidence stays separate. Record model-ready and CPU-ready windows, ready-but-idle, correct tasks/minute, and whole-phase wall time; the 95%/85% figures are tuning targets only, never measured outcomes or reasons to manufacture work.

## Durable grid, replay, and Plumbline integration

The part 4 grid declares `(task, topology, trial, seed)` units, a Williams-square topology order in seeded blocks, equal cap, initial cache state, and all ineligible/omitted cells with reasons. Conflict-ledger ablation is a separate `(conflict task, ledger off|on, trial, seed)` grid. Do not mix it into the 40-task topology matrix or router split.

`switchboard.eval.queue` uses WAL, `synchronous=FULL`, foreign keys, bounded busy timeouts, short `BEGIN IMMEDIATE` transactions, one running/committed attempt per `TeamEpisodeKey`, hash-chained run events, and a runner `flock` on local SSD. This new queue is necessary because Plumbline's queue validates its Waypoint-only key; it does not modify that queue. Commits require final-state/oracle evidence, child links, replay verification, and self-hashed result in one transaction. Unknown effects are committed and never repeated.

`switchboard.eval.plumbline` converts committed records into generic rows and calls the real `plumbline.stats.task_counts`, `pass_k_curve`, `clustered_se`, `cluster_bootstrap`, `pair_rows`, `sign_flip_test`, `holm`, `power_analysis`, `group_metrics`, and `plumbline.reliability` functions where their contracts apply. Pair fields are explicitly `(suite_sha256, task_id, condition_id, condition_hash, trial, seed)`, with topology/model/team config removed only after compatibility checks. This is Plumbline statistics/runtime/oracle integration with Switchboard-owned records, not a forged six-mode Plumbline experiment.

Ordinary replay verifies queue backup/event chains and all child/model/artifact/oracle records, follows recorded scheduling/vote/merge decisions, and performs no model/tool/process/network/persistent-memory/Drive writes. Resume restores from verified local/Drive checkpoints and serves recordings before live calls. Legacy Plumbline and Waypoint run identities are unchanged.

## Cost, redundancy, and error-amplification evidence

Per task/topology/family retain `success`, unbiased `pass^k`, `tokens_total`, `calls_total`, and `wall_s`, then compute:

```text
overhead_pct = (tokens_topology - tokens_sas) / tokens_sas * 100  # sas > 0, paired ids only
efficiency   = successes / (tokens_total / 1000)                 # raw successes/tokens beside it
redundancy   = duplicate_worker_read_calls / total_worker_read_calls
```

A duplicate read is the same normalized tool and canonical arguments issued by different workers in one team run with the same result hash; the first is not a duplicate. Writes/irreversible calls are reported as safety/duplicate-effect evidence, not normalized away as redundancy. Keep per-role counts and distinguish intentional verification reads from worker duplication.

For error amplification, a sub-step is wrong only when an independent verifier/oracle marks it wrong. Compute `P(final_wrong | any_substep_wrong)` with raw numerator/denominator per topology and the ratio to `sas`, null when either denominator is zero. The external 17.2x/4.4x figures are references only and never seeded as local values. Confidence intervals use Plumbline's clustered paired methods; unpaired/infrastructure/ineligible ids remain listed.

## Notebook cells owned by this part

1. Add `switchboard-topology-gate` and `switchboard-suite-gate` after `switchboard-ledger-gate`.
2. The topology gate runs all five on scripted tasks at one equal cap, verifies one-context versus separate-context behavior, isolated ensemble effects, durable resume, and no-effect replay.
3. The suite gate validates all 40 main and five conflict tasks, references/nulls, source hashes, family/topology eligibility, and hand-computed Plumbline bridge metrics.
4. Insert `switchboard-topology-smoke` and `switchboard-topology-report` after `switchboard-ledger-smoke` and before `switchboard-autotune`. The smoke is unscored and uses a tiny declared subset, not the main matrix. Extend `switchboard-autotune` after the smoke with all five topology workloads and budget-broker dimensions; no scored cell precedes it.
6. Extend real/fake-backed structural/CPU tests. No live quality, overhead, or concurrency result is inferred from the smoke.

## Ordered implementation tasks

1. Implement common topology adapter, recording equal-budget broker, and unchanged `sas` delegation.
2. Implement `sas_roles`, adapt `orchestrator`, and implement fixed `pipeline` and isolated `ensemble` selection.
3. Author/validate the 40-task main suite and link the five conflict tasks, references, snapshots, and oracles.
4. Implement topology grid, durable queue/runner, generic Plumbline bridge, cost/redundancy/error-amplification metrics, and no-effect replay.
5. Extend autotune for every topology and add the two CPU gates, unscored smoke, and control-only report.
6. Run exact final-tree checks and publish through the implementation-only procedure.

## Tests

- **Topology integration:** all five run the same scripted tasks; `sas` uses real Waypoint runner; `sas_roles` has one session; orchestrator has independent verified workers; pipeline stage order is fixed; ensemble candidates cannot share/duplicate real effects.
- **Budget/fairness:** all roles included in token/call cap, prompt prechecks, completion caps, identical tool/model/seed identity, no failed/truncated unit hidden, and no resource change during paired comparison.
- **Task/oracle:** exactly 40 main + five conflict documents, every new reference/null, family/tool-count labels, unsafe/unreachable gold, and preserved sandbox/shared-write ineligibility.
- **Queue/replay/security:** balanced grid, claims/crash resume/unknown effects, Drive restore, exact tamper field, no model/tool/network/memory side effects, and secrets excluded.
- **Metrics:** hand-computed pass^k/overhead/efficiency/redundancy/error amplification, zero denominators null, unpaired ids listed, and no external paper number used as an observed result.
- **Runtime/notebook:** every role slot-leased, pools bounded, autotune uses correct replay-clean throughput, real CPU gates and fake five-topology smoke with explicit pending live status.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_switchboard_topologies.py tests/test_switchboard_tasks.py \
  tests/test_switchboard_broker.py tests/test_switchboard_eval_runner.py tests/test_switchboard_metrics.py \
  tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After remote verification, on separate fresh T4 and L4 sessions:

1. Run from the top with `HF_TOKEN` and `LOCAL_KEY` supplied only through Colab Secrets or the protected Drive secrets file, and confirm the primary model, exact fit/parity, equal-cap declaration, and frozen runtime before the topology smoke.
2. Inspect `switchboard-suite-gate`: 40 main/five conflict ids, family membership, source hashes, reference/null outcomes, and every unsupported/ineligible cell. Source/reference counts are not model scores.
3. Inspect `switchboard-topology-smoke`: all five topology manifests and child journals, identical task/seed/tool/model/token-cap identity, actual role usage, isolated ensemble candidates, and no duplicate external effect.
4. Verify `sas_roles` really uses one context while orchestrator/pipeline/ensemble use their declared context layout; inspect shared-prefix evidence rather than assuming it.
5. Check the topology-order/frozen autotune records and `control-report.md`; do not treat it as a benchmark report or infer a winning topology from a tiny smoke.
6. Disconnect/restore and verify exact completed-unit reuse plus no-effect replay. Drain/hash-check mirrors, stop/cleanup, and retain `sb4-topologies-<gpu>-<shape>[-wc]` manifests, journals, queue backups, resource samples, and control report.

## Acceptance criteria

- All five topologies implement the same adapter and equal-budget contract, with the existing Waypoint algorithm preserved for `sas` and no legacy enum/record changes.
- The 40-task main and five conflict suites have independent oracles and listed eligibility; Plumbline statistics consume record-derived rows without key falsification.
- Ensemble selection cannot duplicate external effects, no role bypasses slot/budget admission, and every completed run replays without side effects.
- Live smoke is explicitly unscored; no success, pass^k, overhead, redundancy, or amplification claim exists before the reviewed matrix.
- Implementation and pre-GPU Handoff are pushed and remote-verified; part 5 does not wait for independent GPU acceptance.

## Pitfalls and explicit non-goals

- Do not give teams more tokens, compare unlike tools/models/seeds, drop unsupported or failing cells, treat completed-unit throughput as correct throughput, or hide ensemble duplication.
- Do not implement `sas` as a new ReAct loop, simulate `sas_roles` with several contexts, add dynamic pipeline replanning, or apply an ensemble winner by rerunning its effects.
- Do not force topology names into Plumbline/Waypoint `Mode`, reuse its queue with forged keys, or relabel Switchboard records as official Plumbline six-mode results.
- No scored full matrix, MAST/MARBLE run, router fit, learned classifier, heterogeneous model, vLLM/SGLang, C++ kernel, async lead, debate, or A2A endpoint belongs to this part.

## Phase delivery and pre-GPU Handoff

Only implementation and passing CPU checks trigger this procedure; planning-only edits never do.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; no `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic history resolution, retry loops, or embedded tokens. Exclude generated results/models/embeddings/DBs/blobs/slot snapshots/outputs/private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Switchboard: implement part 4 five topologies and task suite`; record the implementation SHA.
5. Write `Switchboard/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 5's exact setup, first test/cell, and acceptance gate.
7. Commit only the Handoff as `Switchboard: hand off part 4 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit with `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or infinite retry.
9. Once remote-verified, part 5 may start immediately. `pushed_acceptance_pending` means live review pending, not a block on later implementation.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later specific issue is a new task.
