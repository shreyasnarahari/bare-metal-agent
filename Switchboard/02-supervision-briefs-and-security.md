# Part 2 — Supervision, constrained Briefs, budgets, and least privilege

**Track and source:** [Switchboard, Agent Track Day 7 of 10 (Nov 13, 2026)](https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/).
**Milestone / effort:** brief evenings 2–3: killing a worker mid-call reports a typed failure and replay reproduces the team byte-for-byte; a lead cannot emit a Brief granting a tool it does not hold. These are future acceptance checks, not current measurements.
**Package / component:** `src/switchboard/` supervision, schema, budget, security, and replay layers.
**Depends on:** [part 1](01-actor-kernel-and-runtime.md): actor/mailbox invariants, shared runtime, team manifest/journal/checkpoint/replay.
**Concrete outputs:** parent-policy supervision, safe cancellation and per-agent/team budgets, grammar-constrained Brief/Result envelopes, monotone Bulkhead narrowing, child Steadyhand execution, and crash-safe team replay.

## Outcome and scope

Turn scripted actors into governed workers without giving the model kernel authority. A parent may retry with a refined Brief, reassign, or escalate only when the recorded failure/effect policy permits it. Budgets are enforced before work, not requested in prompts. Every worker remains an ordinary Steadyhand episode with its own context and Bulkhead ceiling.

The source Brief example is illustrative, not an existing `list_dir`/`read_file` API. Only registered tools may be delegated. A constrained envelope decides whether delegation is well formed; the lead's model never gets to widen its own privilege set.

## What already exists

- Part 1 supplies actor/table/mailbox states, `MessageEnvelope`, shared `SwitchboardRuntime`, team identities, checkpoints, and recorded-scheduling replay.
- `src/steadyhand/loop.py`: `run_episode(..., budgets=..., cancel=..., security=..., backend=..., context=...)` enforces its controller/loop guards and optional cancellation at safe boundaries.
- `src/steadyhand/controller.py`: `Budgets(max_steps, max_prompt_tokens, max_completion_tokens, max_wall_clock_s)`; its wall-clock comment warns against treating concurrent timing as deterministic.
- `src/steadyhand/replay.py`: `run_claimed_episode` resumes child episodes and serves recorded model/exec/network/memory results; it is the only worker claim path.
- `src/steadyhand/security.py`: `SecurityConfig`, `store_task_policy`, and `initial_taint` for children consuming untrusted inputs.
- `src/steadyhand/registry.py`: tools carry handlers, `ToolPolicy`, result schemas, semantic checks, and Bulkhead specs. There is no existing registry subset method; part 2 must build a reviewed narrowed registry, not mutate a shared one.
- `src/bulkhead/narrowing.py`: `task_widenings(candidate, parent)` is exactly the monotone relation needed for Brief privilege checks; removed deny/ask/taint restrictions and raised limits are widenings.
- `src/bulkhead/policy.py`: `TaskPolicy` and pure `PolicyEngine.decide`; authorization remains after schema validation and repeated-call guards in Steadyhand.
- `src/bulkhead/backends/`: execution requires a proven sandbox; missing tiers never permit host execution.
- `src/toolsmith/grammar.py`: closed objects, arrays, enums, inline nesting, and nullable fields. It does not support arbitrary recursive schemas, `$ref`, general unions, patterns, or per-tool argument objects.
- `src/waypoint/planir.py`: established bounded `literal_json`/`schema_json` encoding and field-level diagnostics; reuse the encoding pattern, not PlanIR as a mailbox substitute.
- `src/waypoint/check.py`: static effect/resource/policy preflight patterns for deferred work; Brief checks happen before worker creation.
- `src/tidemark/assembler.py`: one `PrefixStableSession` per child context with optional pure recitation hook; `None` preserves legacy behavior.
- `src/plumbline/runtime.py`: model-call admission/caps and starvation counters; team budget checks wrap this single path rather than introducing a second meter.

## What this part adds

```text
src/switchboard/briefs.py                      # Brief/Result values, closed schemas, canonical hashes
src/switchboard/schema.py                      # per-parent GBNF compilation and schema_json validation
src/switchboard/budgets.py                     # AgentBudget/TeamBudget, atomic admission and exhaustion
src/switchboard/security.py                    # privilege preflight and narrowed registry construction
src/switchboard/supervision.py                 # retry/refine/reassign/escalate policy and subtree cancel
src/switchboard/workers.py                     # claimed Steadyhand child lifecycle and typed failure mapping
src/switchboard/recovery.py                    # unknown-effect rules and bounded infrastructure retry
src/switchboard/replay.py                      # recorded child/model/clock/cancellation team replay
src/switchboard/eval/supervision_gate.py        # mid-call kill, budget, schema, narrowing, replay gate
tests/fixtures/switchboard/briefs/             # valid/invalid envelopes and privilege-widening cases
tests/fixtures/switchboard/supervision/        # child journals, crash points, unknown-effect cases
tests/test_switchboard_briefs.py
tests/test_switchboard_security.py
tests/test_switchboard_budgets.py
tests/test_switchboard_supervision.py
tests/test_switchboard_workers.py
tests/test_switchboard_replay.py
tests/test_notebook_07.py
notebooks/07_switchboard.ipynb
Switchboard/Handoff.md
README.md
```

No new dependency or file/network tool is introduced. Model-generated Briefs cannot supply executable postconditions, sandbox backends, paths outside the parent's policy, approval grants, or model-selected resource profiles.

## Brief and Result schema contract

`BRIEF_SCHEMA_VERSION = 1` and `RESULT_SCHEMA_VERSION = 1` use strict immutable JSON values. A Brief contains:

```text
brief_id, parent, role, objective, schema_json, tools, boundaries,
respect_decisions, postconditions, done_when, budget, return,
required_context_tokens, initial_trust
```

- `schema_json` is bounded strict JSON text containing the worker's output JSON Schema. It is validated with `jsonschema` and compiled by `GBNFCompiler` only after the outer envelope validates. The brief's free-form nested `output_schema` object cannot itself be constrained by Toolsmith's subset, so the bounded text encoding is mandatory.
- `tools` is an ordered unique subset of the lead's actual registry/policy. The per-parent Brief grammar uses those allowed names as enum values. A missing/unknown tool is `unknown_tool`; a known but wider policy is `policy_widening` with the exact `task_widenings` kinds.
- `postconditions` use the reviewed forms `exists`, `non_empty`, `equals`, `not_equals`, and `judge`, each with a JSON Pointer, optional bounded `value_json`, and description. No Python/expression language is accepted. `judge` is last and requires a declared semantic predicate.
- `done_when` is an explicit structured completion rule, not an instruction to stop when the conversation looks finished. `budget` has positive `max_calls`, `max_tokens`, and `wall_s`, plus bounded `max_tool_calls` and `max_artifact_bytes`; every value is capped by the remaining team budget.
- `required_context_tokens` comes from the task/Brief, never reduced by fitting. `return` is `artifact_handle` or bounded `value_json`; the completed Result must supply the declared form.
- `respect_decisions` initially carries decision ids/hashes, not hidden lead reasoning. Part 3 resolves them against the ledger version.

A Result contains `brief_id`, `agent_id`, `attempt`, `status`, `ledger_version`, `trust`, `summary`, `value_json` or `artifact_handle`, `error_code`, `evidence_refs`, and `usage`. Status is one of `completed`, `failed`, `budget_exhausted`, `timeout`, `cancelled`, `permission_required`, `unknown_effects`, or `infrastructure`. `usage` carries actual prompt/completion tokens and model/tool calls from child journals; wall time is telemetry. Every evidence ref names a child journal seq/hash or an artifact handle.

Static diagnostics are sorted, bounded, value-free records `{code, brief_id, field, message}`. Invalid JSON/schema, unknown tools, privilege widening, excess fan-out, unsafe path/destination, unsupported schema, inconsistent done rule, and budget overflow stop before any model/tool call. Infrastructure/transport failure is not a static Brief failure.

## Grammar, narrowed registry, and security boundary

`BriefCompiler.for_parent(registry, task_policy)` freezes the allowed tool names and parent policy hash, compiles the outer Brief and Result grammars through Toolsmith, and records their SHA-256 values. It never executes a handler. A worker `Result` is parsed/validated by Toolsmith and then checked against `schema_json` and postconditions by part 3's verifier.

`narrow_registry(parent, allowed)` constructs a fresh `SteadyhandRegistry` by copying each selected tool's public handler/parameters/description and its policy, semantic check, result schema, security spec, and program descriptor. It computes the required `policy.verify` closure; a selected write whose verifier is excluded is rejected `missing_verify_closure`, never silently given a different verifier. The original frozen registry is unchanged. The narrowed schema/policy/security hashes go into the child manifest.

When part 3 needs a byte-identical parent tool catalog for prefix measurement, the worker instead retains the parent registry for prompt rendering and passes the Brief's `allowed_tool_names` on every call. Its `SecurityConfig.task_policy` is still the narrowed candidate and Bulkhead still denies every disallowed handler before execution; this is recorded as `shared_parent_schema`, not as the narrowed-registry path. Both forms require a narrowed task policy and exact per-Brief grammar restriction. The shared catalog is never an excuse to call the loop without Bulkhead or to treat a full handler registry as widened authority.

Before worker creation require all of:

1. the candidate tool set is known and a subset of the lead's;
2. `task_widenings(candidate_policy, parent_policy) == ()`;
3. deny/ask rules, taint-sensitive sinks/tools/paths, and required sandbox tier have not been weakened;
4. all exec/network/filesystem capabilities have the same or a stronger proven backend requirement;
5. the narrowed registry and parent policy agree, and approvals remain one-shot exact-call grants.

A tainted Result/Artifact stays tainted. A child consuming it starts with `SecurityConfig.initial_taint=UNTRUSTED`; an approval never launders trust. The lead does not execute leaf tools, and the verifier receives evidence, not new authority. When Switchboard is not used, parent registries and legacy golden manifests remain byte-identical.

## Budgets and supervision policy

`AgentBudget` and `TeamBudget` atomically account for model calls, prompt/completion tokens, tool calls, wall deadlines, fan-out, queued messages/bytes, and artifact bytes. The shared runtime's model-call cap is the per-owner ceiling; Switchboard adds team/role totals around the same admission path. Prompt tokens are checked before generation using the actual Tidemark/Toolsmith render, and completion allowance is `min(requested, remaining)`. Actual usage is deducted from the journal response. A response that reaches the cap ends `budget_exhausted`; it is not silently shortened and called success.

Wall deadlines use a monotonic clock only for live control decisions. The selected `budget_decision` and recorded clock value are journaled so replay repeats the decision, not real waiting. Token/call checks occur before slot lease; slot hold time counts toward wall deadlines, preventing queue evasion.

`SupervisionPolicy` is immutable and hashed. Defaults:

- retry only a declared transient/idempotent failure with no observed or unknown external effect, under a new attempt and refined Brief;
- reassign only within the same narrowed privilege set and remaining budgets;
- never automatically retry `timeout` after a possible effect, `unknown_effects`, denied/ASK calls, irreversible effects, budget exhaustion, cancellation, or static verification failure;
- infrastructure uses the bounded team retry policy and fresh attempt ids, then `infrastructure_retries_exhausted` outside agent denominators;
- cancel-parent recursively marks descendants `cancelling`, signals each child `threading.Event`, waits bounded acknowledgment, then records `cancelled` or `unknown_effects` for any call whose effect cannot be proven absent.

A late result after cancellation is journaled but cannot complete the cancelled team or be silently reused as a fresh successful result. Orphan actors, slot leases, process-pool jobs, and child journal claims are explicitly closed. Killing a worker mid-call therefore produces a typed parent failure and a replayable record, not a hang or duplicate retry.

## Preserved runtime and capacity invariants

Part 1's two-stage runtime contract is unchanged by Briefs and supervision. T4 2×16K and L4 4×16K remain starting candidates only, with 32K tall candidates and capacity derived from detected resources/model probes. Always preserve `total_context = per_slot_context * total_slots`; OOM sheds slots before context, and an impossible required shape is `did_not_fit`, never a narrowed Brief or truncated worker task. Lead, worker, verifier, and every other model call share the same slot semaphore and frozen scored shape. The **unscored autotune** remains bounded; scored supervision runs only after the selected model/KV/slot/batch/thread/worker/scheduler/prefetch configuration is frozen. Record model-ready and CPU-ready windows, ready-but-idle, correct tasks/minute, and whole-phase wall time; `pinned` and `work_conserving` stay separate, and the 95%/85% figures remain targets only.

## Child execution, journal, checkpoint, and replay

Each worker calls `run_claimed_episode` with its narrowed task policy and either the narrowed registry or the recorded `shared_parent_schema` catalog plus per-call `allowed_tool_names`, fresh store/workspace, initial messages, `Budgets`, security/backend, pure context recitation, and child-specific claim id. The parent links `brief_sha256`, child episode/manifest hashes, policy/backend identity, and result evidence. Toolsmith still renders/parses/validates/repairs; Steadyhand still validates, guards, authorizes, faults/recoveries, executes, and journals.

Team events add `brief_proposed`, `brief_checked`, `brief_committed`, `worker_started`, `worker_failed`, `retry_decision`, `cancel_requested`, `cancel_acknowledged`, `budget_decision`, and `worker_finished`. A safe checkpoint may follow every accepted message as the brief requests, but local fsync is the critical path and Drive upload is asynchronous. A checkpoint records outstanding child attempts and whether their effects are `none`, `completed`, or `unknown`.

Resume serves every recorded model turn and completed tool result before considering live work. A missing model record is `unrecorded_request` in replay; a missing exec/network/memory record is an exact-field mismatch. An in-flight child with no external effect may be retried only as declared infrastructure; one with possible effects becomes `unknown_effects` and is never repeated automatically. Ordinary replay performs no model, external execution, network, persistent-memory, sandbox, Drive, or artifact-write operation.

## Notebook cells owned by this part

1. Add `switchboard-supervision-gate`, `switchboard-brief-gate`, and `switchboard-replay-gate` immediately after `switchboard-kernel-gate`, in that order.
2. The supervision gate kills a scripted worker mid-call, checks subtree cancellation/no orphan, exercises every budget, and proves unknown effects are not retried.
3. The Brief gate compiles both grammars, accepts valid closed examples, rejects tool/policy widening before worker creation, and replays a claimed child without effects.
4. The replay gate interrupts at every safe journal boundary, restores from a verified mirror, and compares the semantic team journal byte-for-byte.
5. Replace no earlier live cell. Insert `switchboard-supervision-smoke` after `switchboard-kernel-smoke` and before `switchboard-autotune`; it is unscored plumbing, with a real child timeout/cancel and no quality claim.
6. Extend structural/CPU/fake-backed notebook tests and keep stop/cleanup last.

## Ordered implementation tasks

1. Implement Brief/Result values, per-parent grammars, bounded `schema_json`, diagnostics, and immutable identity hashes.
2. Implement narrowed policy/registry construction, verify closure, taint propagation, and legacy-hash regression checks.
3. Implement atomic agent/team budgets and supervised cancellation/retry/reassign/escalate with unknown-effect rules.
4. Implement claimed Steadyhand workers and typed child/result/evidence mapping through the shared runtime.
5. Extend team journal/checkpoint/resume/replay for mid-call crashes and recorded child/model/cancellation evidence.
6. Add the three CPU gates and live supervision smoke with structural/fake-backed tests.
7. Run exact final-tree checks and publish only through the implementation-phase procedure below.

## Tests

- **Unit/schema:** every valid/invalid Brief and Result, unsupported schema pointers, duplicate fields/tools, required done rules, fan-out/budget bounds, and canonical grammar hashes.
- **Security integration:** tool widening, removed deny/ask/taint restrictions, raised path/egress/resource ceilings, missing verify closure, absent sandbox, tainted child inputs, and no shared-registry mutation.
- **Supervision:** property-generated agent behavior cannot exceed budgets; parent cancel reaches every descendant; late completions/orphans cannot leak; only safe declared failures retry.
- **Worker integration:** narrowed Steadyhand children run through validate/guard/authorize/fault/handler, all model purposes lease slots, and typed child errors map to the correct parent outcome.
- **Replay/crash:** kill before/during/after model and tool calls, resume at each safe point, byte-identical semantic journal, exact tamper field, and no external side effect during ordinary replay.
- **Runtime/evaluation:** team-wide token/call caps span roles, queue wait counts toward deadlines, frozen shapes cannot change mid-pair, excluded failures stay out of success denominators.
- **Notebook:** exact new order, AST/no outputs/shared cells/secrets, all three real CPU gates, and fake-backed mid-call smoke with explicit `unknown_effects`.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_switchboard_briefs.py tests/test_switchboard_security.py \
  tests/test_switchboard_budgets.py tests/test_switchboard_supervision.py tests/test_switchboard_workers.py \
  tests/test_switchboard_replay.py tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After remote verification of the implementation and pre-GPU Handoff, on separate fresh T4 and L4 sessions:

1. Run the notebook from the top with `HF_TOKEN` and `LOCAL_KEY` supplied only through Colab Secrets or the protected Drive secrets file, using the pinned Qwen3-8B profile; confirm the earlier fit/parity and frozen settings are unchanged.
2. Inspect `switchboard-brief-gate` and one live narrowed child manifest: allowed schemas, parent/child policy hashes, verify closure, required tier, and no tool outside the Brief.
3. Review the real `switchboard-supervision-smoke`: mid-call cancellation, parent failure type, late-result handling, child claim cleanup, slot release, and no orphan process.
4. Check every retry against effect evidence; denied/irreversible/unknown-effect calls must not rerun, and exhausted infrastructure retries stay outside success rates.
5. Disconnect during a worker call, restore from Drive, and verify recorded-first resume plus no-effect replay. Do not repeat the interrupted effect to “test” recovery.
6. Retain run id `sb2-supervision-<gpu>-<shape>[-wc]`, Brief grammars/manifests, parent/child journals, cancellation/budget records, checkpoints, resource samples, and replay summary; drain mirrors and run stop/cleanup.

## Acceptance criteria

- Invalid or privilege-widening Briefs stop statically before worker creation; every child has a monotone narrowed policy and intact taint/sandbox behavior.
- The mid-call kill milestone produces a typed parent failure, no orphan, bounded cleanup, and byte-identical semantic replay.
- Agent/team budgets cannot be exceeded silently, and no unsafe retry repeats a possible effect.
- Live T4/L4 evidence is either retained or explicitly pending/`did_not_fit`; no scripted result is described as model behavior.
- Implementation and pre-GPU Handoff are committed, pushed, and remote-verified; part 3 does not wait for independent GPU review.

## Pitfalls and explicit non-goals

- Do not put free-form `output_schema` into a grammar Toolsmith cannot constrain, evaluate model-authored checks, or invent `read_file`/`list_dir` tools.
- Do not mutate a frozen parent registry, drop a verifier to narrow tools, treat an approval as trust laundering, or host-execute a sandbox-required call.
- Do not retry unknown effects, count queue time outside wall budgets, hide a truncated response as success, or spawn an unbounded cancellation thread per agent.
- No orchestrator merge, artifact store, decision ledger, verifier, alternative topology, suite matrix, public adapter, or router belongs to this part.

## Phase delivery and pre-GPU Handoff

Only implementation and passing CPU checks trigger this procedure; planning-only edits never do.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables from those checks. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; no `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic history resolution, retry loops, or tokens in commands/files/logs. Exclude generated results/models/embeddings/DBs/blobs/slot snapshots/outputs/private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Switchboard: implement part 2 supervision Briefs and security`; record the implementation SHA.
5. Write `Switchboard/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 3's exact setup, first test/cell, and acceptance gate.
7. Commit only the Handoff as `Switchboard: hand off part 2 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit with `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or infinite retry.
9. Once remote-verified, part 3 may start immediately. `pushed_acceptance_pending` means live review is pending, not that later implementation is blocked.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later specific issue is a new task.
