# Part 3 — Orchestrator, artifacts, decision ledger, and verifier

**Track and source:** [Switchboard, Agent Track Day 7 of 10 (Nov 13, 2026)](https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/).
**Milestone / effort:** brief evenings 4–6: a 12-input fan-out completes with measured concurrent workers and slot-occupancy evidence; five implicit-decision-conflict tasks compare ledger off versus on. Both are future live/CPU acceptance activities, not current results.
**Package / component:** `src/switchboard/` orchestrator, artifact, ledger, context, and verification layers.
**Depends on:** [part 2](02-supervision-briefs-and-security.md): constrained Briefs, narrowed policies, supervised workers, budgets, and replay.
**Concrete outputs:** lead/worker/verifier orchestration, authorized content-addressed artifacts, a versioned shared Decision Ledger, deterministic-first verification, prefix evidence, and the five-task conflict ablation fixture.

## Outcome and scope

Implement the brief's centralized topology: the lead delegates and merges but does no leaf work; workers execute narrowed Briefs in independent contexts; the verifier checks every Result before the lead can consume it. Large outputs cross the team as verified handles and short summaries, not raw rows.

This part also addresses the two coordination failures the brief emphasizes: lost context and silent implicit decisions. The artifact ledger makes evidence restorable, while the Decision Ledger makes shared assumptions explicit and stale results visible. Neither is presented as proof that a team will beat the single-agent baseline.

## What already exists

- Parts 1–2 provide the actor scheduler, constrained Brief/Result envelopes, narrowed policies/registries, supervised Steadyhand workers, team budgets, and crash/replay evidence.
- `src/tidemark/blobs.py`: `BlobStore`, immutable `blob://sha256:` handles, namespace-catalog authorization, `verify_put` for replay, `BlobMirror`, restore, and full-object verification. UTF-8 canonical JSON artifacts fit its existing contract.
- `src/waypoint/artifacts.py`: a second, JSON-only run-artifact implementation with `ArtifactView`, secret redaction, and read-only replay patterns. Do not confuse its `artifact:` handles with Tidemark `blob://sha256:` handles or widen its closed `ARTIFACT_KINDS` for Switchboard.
- `src/waypoint/monitor.py`: deterministic postconditions, independent read-only verification, positive controls, and judge-last semantics. Reuse its predicate/evidence approach rather than accepting a verifier's prose.
- `src/waypoint/judge.py`: pinned structured judge configuration and slot-leased, tool-free verdicts. Malformed/ambiguous output is not a pass; backend unavailability is infrastructure.
- `src/waypoint/preflight.py`, `check.py`: typed graph/effect/policy diagnostics and deferred-trust checks for the lead's decomposition.
- `src/waypoint/planir.py`: the existing PlanIR DAG. The lead may reuse PlanIR for decomposition, but Switchboard Briefs—not PlanIR nodes smuggled into mailboxes—are the worker contracts.
- `src/tidemark/assembler.py`, `segments.py`: five-segment per-agent contexts, frozen system/tools, pinned charter, and pure recitation hooks. Independent sessions must never share mutable context state.
- `src/steadyhand/client.py`: `complete(..., allowed_tool_names=...)` restricts grammar/validation while keeping the full prompt tool list. `PurposeLeasedClient` forwards that option.
- `src/tidemark/eval/live.py`: server/cache feature probes distinguish documented support from measured prompt reuse.
- `src/plumbline/oracles.py`, `grading.py`: deterministic state/action/output checks before any declared judge and evidence-linked failure records.
- `evaluation/data/waypoint_fixtures_v1/`: bounded stores/workspaces for small fan-out fixtures; sandbox execution still needs a proven Bulkhead backend.
- `src/plumbline/eval/audit.py`: agreement machinery patterns for planted verifier labels and later MAST audit; CPU labels are plumbing evidence, not live judge quality.

## What this part adds

```text
src/switchboard/artifacts.py                   # TeamArtifactStore, authorized views, mirror/restore
src/switchboard/ledger.py                      # Decision, LedgerSnapshot, proposal/commit/supersession
src/switchboard/verifier.py                    # VerifyReport, deterministic checks, judge-last verifier
src/switchboard/orchestrator.py                # LeadPlanner, WorkerPool, VerifiedResult merge
src/switchboard/context.py                     # independent role contexts and shared-prefix evidence
src/switchboard/eval/conflicts.py              # ledger off/on conflict-task runner and counts
src/switchboard/eval/orchestrator_gate.py       # artifacts/verifier/concurrency/replay CPU gate
src/switchboard/eval/tuning.py                 # orchestrator dimensions on the unscored workload
evaluation/data/switchboard_conflicts_v1.jsonl # exactly five reviewed implicit-decision tasks
tests/fixtures/switchboard/verifier/           # planted good/bad/ambiguous results and judge answers
tests/fixtures/switchboard/orchestrator/       # 12-input fan-out and conflict journals
tests/test_switchboard_artifacts.py
tests/test_switchboard_ledger.py
tests/test_switchboard_verifier.py
tests/test_switchboard_orchestrator.py
tests/test_switchboard_context.py
tests/test_switchboard_conflicts.py
tests/test_notebook_07.py
notebooks/07_switchboard.ipynb
Switchboard/Handoff.md
README.md
```

No artifact payload, ledger snapshot, or model-generated decision is written into the repository at runtime. Generated blobs, candidate outputs, raw prompts, and private traces remain excluded from Git.

## Authorized artifact store

`TeamArtifactStore` wraps Tidemark `BlobStore` with `ARTIFACT_VERSION = 1`. Values are canonical bounded UTF-8 JSON written under the run's team namespace with `media_type="application/json"`, `source_episode_id` = worker child id, `source_event_seq` = team journal seq, `source_tool="switchboard_result"`, and `reducer_version="switchboard_artifact_v1"`. A Result carries the existing `blob://sha256:<64 hex>` handle plus byte length and content hash; there is no second path-like handle format.

An `ArtifactGrant` records `(handle, source_agent, authorized_readers, trust, brief_hash, evidence_refs)`. Workers may read only their own inputs and explicitly granted dependency handles. A role-filtered `NamespacedBlobs`-compatible view checks the grant before delegating to `BlobStore.read`; the model never supplies a namespace, root path, arbitrary digest not granted, URL, glob, SQL, or write operation. The existing server-only `execution_context` mechanism may expose the filtered view to `read_blob`; it never appears in the tool schema.

Writes are idempotent and atomic. The local object/catalog entry must verify before a Result becomes visible. `on_write` queues object-first/catalog-last copies through the phase's bounded I/O pool, not `BlobMirror`'s default private executor. Drive is never needed by a model-ready worker. Restore validates every required handle, catalog revision, and grant; replay uses `verify_put`/read-only views and performs no writes.

Failure evidence distinguishes `artifact_missing`, `artifact_corrupt`, `artifact_not_granted`, `artifact_too_large`, `artifact_redacted`, and `mirror_lag`. A missing/corrupt required artifact stops verification as harness/setup failure, not a worker success or semantic failure. Raw private payloads never enter the team journal; only handles, sizes, trust, and bounded provenance are recorded.

## Decision Ledger and stale results

`DecisionLedger` is append-only and MVCC-like, with `LEDGER_VERSION = 1`. A `Decision` has:

```text
decision_id, key, value_json, status=proposed|committed|superseded|rejected,
version, parent_version, actor_id, rationale_code, evidence_refs, trust, sha256
```

- Only the lead can commit or supersede a decision. A worker `DecisionProposed` creates a proposal, never a new committed version and never a silent local assumption.
- `commit` increments exactly one global version and is atomic with its team journal event. A conflicting key needs an explicit supersession rationale; values are never last-writer-wins.
- `snapshot(version)` is immutable and contains only committed values visible at that version. Brief `respect_decisions` binds decision ids and the snapshot hash.
- A Result carries the version used. Verification compares every respected key with the current snapshot. A changed relevant value produces `stale_ledger` with the old/new version and key; it is flagged before the lead sees it and needs lead review/revalidation, not silent acceptance or an automatic fresh execution.
- Proposals/conflicts/questions are typed messages. A deadlock or budget stop with unresolved proposals finishes with those proposals listed, never implicitly committed.

The five committed conflict tasks cover independent date-format choice, output-path choice, join/order convention, precision/rounding convention, and duplicate-handling convention. Each has an independent conflict oracle and a positive control proving the conflict is observable. `ledger off` permits incompatible local choices; `ledger on` must prevent or catch them. Count `conflicts_present`, `prevented`, `caught`, `missed`, and `false_conflicts` on both sides with raw ids. The source milestone expects off-conflicts and on-prevention/catching to be measured, not assumed.

## Deterministic-first verifier

`Verifier.verify(result, brief, artifact_view, ledger) -> VerifyReport` runs in this order:

1. **Identity:** exact Brief/agent/attempt/result hashes and declared return form; no duplicate or late result substitution.
2. **Schema:** strict `value_json` or canonical artifact JSON validates against `schema_json`; unknown/extra fields fail at a JSON Pointer.
3. **Postconditions:** reviewed `exists`/`non_empty`/`equals`/`not_equals` predicates evaluate against artifact values and independent child/store/sandbox evidence. A failed positive control is `setup_failure`, never a task pass/fail.
4. **Ledger/trust/budget:** stale versions, taint, missing grants, over-budget usage, and security violations are surfaced even when earlier checks pass.
5. **Judge last:** only a declared `judge` postcondition calls a pinned, tool-free, structured local model with the Brief objective, postcondition, bounded artifact excerpts, and cited evidence. Exact `pass` is required; `fail`, malformed, ambiguous, or truncated output rejects. Backend unavailability is `infrastructure`, not a semantic rejection.

`VerifyReport` contains every check, evidence hash/ref, first failing field, verdict (`accepted`, `rejected`, `stale_ledger`, `setup_failure`, `infrastructure`), and optional recorded judge request/response hash. Only `accepted` results enter the lead's merge mailbox. The verifier does not repair or execute the worker's tools.

The planted fixture includes valid results, schema violations, false postconditions, missing evidence, stale ledgers, tainted artifacts, judge true/false/ambiguous answers, and a false-pass control. Report verifier catch rate and false-reject rate against labels with raw numerators/denominators. Scripted judge answers test plumbing only; live quality requires independent user labels.

## Orchestrator and context behavior

`LeadPlanner` turns the task and, where useful, a valid Waypoint PlanIR decomposition into at most the frozen fan-out of Briefs. It cannot call leaf tools or change its own policy. Each Brief passes part 2's static preflight before `brief_committed`. Worker pools use the existing bounded episode executor and model-slot semaphore; worker count is derived from fit/autotune, not hardcoded at four. One slot can run the orchestrator serially, but only actual overlapping worker intervals/samples may be called concurrent execution.

The lead and verifier receive admission priority with aging. A dedicated control slot is an optional, separately measured policy. Long worker generations cannot starve control indefinitely: cancellation, deadlines, and slot queue evidence remain mandatory. No busy loop or dummy generation is added to raise occupancy.

Each worker has an independent `PrefixStableSession` and narrowed `SecurityConfig`. For shared-prefix measurement, use the same frozen system text and parent tool schema catalog, put role/Brief text after that prefix, and pass `allowed_tool_names` for grammar/validation while Bulkhead remains the execution barrier. Where a narrowed registry or tool-free structured response changes the tool segment, record that divergence rather than claiming whole-prompt sharing. Measure shared frozen-prefix bytes/tokens and actual llama.cpp cache fields; do not infer cross-agent KV reuse from identical text alone.

The 12-input smoke uses a bounded committed fixture and real registered tools. If it requires exec/file access and no proven sandbox exists, it is `unsupported`, never host execution. The record contains per-worker start/end, slot ids, model-ready occupancy, queue delay, verified artifacts, and replay status. “2–4 workers” is a candidate range, not a promised fit or speedup.

## Capacity, contexts, and frozen execution

T4 2×16K and L4 4×16K are starting candidates only, with 32K tall configurations fitted from detected resources and actual model/KV requirements. Always record `total_context = per_slot_context * total_slots`; shed slots before context and record impossible required configurations as `did_not_fit`, never by truncating a Brief or artifact. The **unscored autotune** stays bounded, then model/KV/cache/slot/batch/thread/worker/scheduler/prefetch settings freeze before any scored phase. Record model-ready and CPU-ready windows, ready-but-idle, correct tasks/minute, and whole-phase wall time. `pinned` and `work_conserving` stay separate, and the 95%/85% utilization figures are targets only.

## Journal, checkpoint, replay, and compatibility

New strict events include `artifact_written`, `artifact_granted`, `decision_proposed`, `decision_committed`, `decision_superseded`, `ledger_snapshot`, `verification_started`, `verifier_check`, `verification_finished`, `verified_result_delivered`, and `merge_finished`. They carry hashes/refs, not raw artifact content or hidden judge reasoning.

Checkpoints add ledger snapshot/hash, artifact catalog revision/grants, verifier verdicts, pending proposals, and merge state. Resume verifies them before any new lead/worker/judge call. A stale result resumes in its recorded state; it is not silently revalidated against a newer ledger and relabeled current.

Ordinary replay serves recorded lead/worker/judge replies, verifies artifacts read-only, re-derives every schema/postcondition/ledger/trust/budget check, and follows recorded scheduling/merge decisions. It repeats no external execution, network, persistent memory, artifact write, or model call. Existing Waypoint/Tidemark handle formats and all legacy manifests remain unchanged.

## Notebook cells owned by this part

1. Add `switchboard-orchestrator-gate` and `switchboard-ledger-gate` after `switchboard-replay-gate`.
2. The orchestrator gate exercises authorized artifacts, planted verifier cases, 12-input scripted fan-out, priority/starvation, and no-effect replay. The ledger gate runs all five conflict tasks off/on with independent oracles.
3. Insert `switchboard-orchestrator-smoke` and `switchboard-ledger-smoke` after `switchboard-supervision-smoke` and before `switchboard-autotune`, in that order. Both are live but unscored; the first proves actual overlap only from records, the second inspects conflict evidence.
4. Extend the existing bounded `switchboard-autotune` workload with lead/worker/verifier roles and control-slot/episode-worker dimensions before any later scored topology phase. If the scaffold's `switchboard-live-status` has not yet been replaced, place autotune after the two smokes; no scored cell precedes it.
5. Add real/fake-backed tests for unsupported sandbox, `did_not_fit`, missing artifact, stale ledger, judge failure, mirror restore, and shared-prefix evidence.

## Ordered implementation tasks

1. Implement authorized artifact/grant storage, object-first/catalog-last mirroring, restore, and read-only replay.
2. Implement MVCC Decision Ledger, proposal/commit/supersession, stale-result verification, and five conflict tasks/oracles.
3. Implement deterministic-first verifier, independent evidence checks, recorded judge-last path, and planted-label metrics.
4. Implement lead decomposition, bounded worker fan-out, verified merge, role contexts, and prefix/cache evidence.
5. Extend checkpoints/replay/autotune for artifact/ledger/verifier state and orchestrator-specific scheduling.
6. Add CPU gates, live unscored smokes, and real/fake-backed notebook tests while preserving shared cells.
7. Run exact final-tree checks and publish through the implementation-only procedure.

## Tests

- **Artifact unit/integration:** content hashes, duplicate puts, grants, unauthorized reads, corrupt/missing/oversize artifacts, taint, mirror ordering, restore, and replay `verify_put` without writes.
- **Ledger:** proposal cannot mutate committed state, atomic versions, conflicting supersession, stale relevant/irrelevant keys, unresolved proposals at termination, and all five off/on oracles.
- **Verifier:** every deterministic failure, positive controls, judge-last call count, malformed/ambiguous/backend outcomes, planted catch/false-reject denominators, and no lead delivery before acceptance.
- **Orchestrator:** 12 inputs truly overlap where capacity permits, one-slot serial behavior stays honest, lead performs no leaf tool, every model call leases, and no worker/control starvation.
- **Context/security:** independent contexts cannot leak mutable state, narrowed policy still denies disallowed handlers, tainted artifacts remain tainted, and prefix/cache claims come only from prompt/probe evidence.
- **Replay/resume/evaluation:** crash at artifact/ledger/verifier/merge boundaries restores exactly; no external effects; conflicts and verifier rates are computed from raw records, not targets.
- **Notebook:** exact order, real CPU gates, fake concurrency/mirror/`did_not_fit` paths, AST/no outputs/shared-cell equality/secrets.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_switchboard_artifacts.py tests/test_switchboard_ledger.py \
  tests/test_switchboard_verifier.py tests/test_switchboard_orchestrator.py tests/test_switchboard_context.py \
  tests/test_switchboard_conflicts.py tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After remote verification, on separate fresh T4 and L4 sessions:

1. Run from the top with `HF_TOKEN` and `LOCAL_KEY` supplied only through Colab Secrets or the protected Drive secrets file, using the pinned Qwen3-8B profile and secret-name-only authentication; confirm fit/parity/frozen runtime and no context reduction.
2. Inspect the 12-input `switchboard-orchestrator-smoke`: actual per-worker overlap, model-ready slot occupancy, queue delay, lead/verifier starvation counters, verified handles/grants, and no lead leaf call. Do not infer speedup from this unscored smoke.
3. Review planted and live verifier evidence: deterministic checks before judge, exact judge requests/recordings, false-pass control, stale ledger handling, and rejected results absent from merge.
4. Inspect all five `switchboard-ledger-smoke` conflicts off/on and their independent oracles; retain every prevented/caught/missed/false-conflict id rather than only a percentage.
5. Review shared-prefix measurements and server cache fields. Do not claim cross-agent KV reuse where the tool/prompt prefix diverged or the probe is inconclusive.
6. Check autotune candidates and frozen configuration before later scored work; retain did-not-fit/untuned candidates and keep pinned/work-conserving records separate.
7. Disconnect/restore, verify artifact/ledger/verifier/merge resume without external effects, drain mirrors, stop/cleanup, and retain `sb3-orchestrator-<gpu>-<shape>[-wc]` and `sb3-ledger-<gpu>-<shape>` evidence sets.

## Acceptance criteria

- Workers return only authorized, verified artifacts; the lead never sees an unverified Result or raw unauthorized payload.
- Every shared assumption has an explicit version, relevant stale results are flagged, and all five conflict tasks have record-derived off/on outcomes.
- Verification is deterministic first and judge last, with planted catch/false-reject evidence and no rubber-stamp success.
- Actual concurrency/prefix reuse is measured rather than inferred, all resources remain bounded, and replay/resume repeats no side effect.
- Implementation and pre-GPU Handoff are pushed and remote-verified; part 4 starts without waiting for GPU acceptance.

## Pitfalls and explicit non-goals

- Do not mix Waypoint `artifact:` and Tidemark `blob://sha256:` handles, expose a raw blob root/namespace to the model, or create a private mirror executor per team.
- Do not let workers commit decisions, overwrite conflicts last-writer-wins, hide stale results, or treat a proposal as a shared decision.
- Do not verify only that output “looks good,” let a judge execute tools, count an unavailable judge as a rejection, or report scripted judge labels as live quality.
- Do not claim concurrent execution from agent count, whole-prompt cache reuse from a short common prefix, or team accuracy from the 12-input plumbing smoke.
- No alternative topology, 40-task matrix, MAST/MARBLE adapter, learned router, asynchronous lead steering, cross-agent KV transport, or heterogeneous model claim belongs to this part.

## Phase delivery and pre-GPU Handoff

This procedure runs only after implementation and passing CPU checks, never for planning-only work.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; no `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic history resolution, retry loops, or embedded tokens. Exclude generated results/models/embeddings/DBs/blobs/slot snapshots/outputs/private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Switchboard: implement part 3 orchestrator artifacts and verifier`; record the implementation SHA.
5. Write `Switchboard/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 4's exact setup, first test/cell, and acceptance gate.
7. Commit only the Handoff as `Switchboard: hand off part 3 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit with `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or infinite retry.
9. Once remote-verified, part 4 may start immediately. `pushed_acceptance_pending` means live review pending, not a block on later implementation.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later specific issue is a new task.
