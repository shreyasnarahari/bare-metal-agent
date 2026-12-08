# Part 1 — Actor kernel, bounded scheduling, and run contract

**Track and source:** [Switchboard, Agent Track Day 7 of 10 (Nov 13, 2026)](https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/).
**Milestone / effort:** brief evening 1, within its 9–12-evening estimate: 50 dummy agents exchange 10,000 messages with conservation and bounded memory, and a planted wait cycle fails as `deadlock` instead of hanging. These are implementation acceptance checks, not results of this planning task.
**Package / component:** `src/switchboard/`, a new sibling package; no runtime package exists at planning time.
**Depends on:** existing Toolsmith, Steadyhand, Bulkhead, Tidemark, Waypoint, and Plumbline; no earlier Switchboard part.
**Concrete outputs:** immutable team/agent/message identities, a bounded actor kernel, wait-for/deadlock detection, one shared model/CPU/I/O runtime, and the versioned team manifest/journal/checkpoint/replay contract used by all later parts.

This is part 1 of 5. Implement the parts in dependency order. Brief targets, external paper figures, candidate capacities, and hypothetical runtimes are never local results.

| Part | File | Deliverable |
|---|---|---|
| 1 | `01-actor-kernel-and-runtime.md` | Agent table, typed bounded mailboxes, backpressure, wait-cycle detection, shared runtime, team run/replay contract |
| 2 | `02-supervision-briefs-and-security.md` | Supervision tree, cancellation/budgets, constrained Brief/Result schemas, narrowed Bulkhead manifests, crash-safe replay |
| 3 | `03-orchestrator-artifacts-ledger-verifier.md` | Orchestrator workers, content-addressed artifacts, decision ledger, deterministic-first verifier, conflict ablation |
| 4 | `04-five-topologies-and-task-suite.md` | `sas`, `sas_roles`, `orchestrator`, `pipeline`, `ensemble`, 40-task main suite plus five conflict tasks, Plumbline bridge |
| 5 | `05-matrix-mast-marble-router-and-report.md` | Frozen K=4 matrix, MAST/MARBLE adapters, held-out router, failure analysis, record-only charts/report |

`Switchboard/Handoff.md` will be operational state created by the first implementation phase, not a sixth plan part. The planning checkpoint remains in `Plumbline/Handoff.md`.

## Outcome and scope

Build the plain-code actor runtime before any multi-agent policy. The model may later decide what to delegate; only the kernel decides which actor runs, which model slot it leases, how much work queues, and when it stops. Part 1 uses a replay stub, not a real model or a multi-agent topology.

The source brief's architecture is preserved, with its boundaries made explicit:

```text
user task -> single|team router (part 5)
  -> lead / fixed topology / independent workers (parts 3–4)
  -> kernel: agent table + bounded typed mailboxes + scheduler
             + supervision + Decision Ledger + Artifact Store (parts 2–3)
  -> per-worker Steadyhand loops and narrowed Bulkhead policies
  -> deterministic-first verifier before the lead sees a Result
  -> verified merge -> Plumbline metrics, MAST analysis, reports
```

The only topology-like behavior in this part is a scripted actor that consumes and produces bounded test messages. No Brief grammar, lead, verifier, ledger semantics, topology, public benchmark, learned router, C++ core, or live score is implemented here.

## What already exists

| Repository path | Actual responsibility | Switchboard boundary |
|---|---|---|
| `src/steadyhand/loop.py` | `run_episode` owns native-call validation, repeated-call guards, recovery, optional cancellation, Bulkhead authorization, taint, and per-episode evidence | Later workers call this loop; the actor kernel never reproduces its tool/controller logic |
| `src/steadyhand/replay.py` | `run_claimed_episode`, `ReplayClient`, recorded exec/network/memory backends, exact resume | Child episodes keep their own claims/journals; team replay composes them without re-execution |
| `src/steadyhand/types.py` | `ModelClient`, `EpisodeResult`, `EpisodeStatus`, token/call records | Fake actors implement the existing client protocol; usage comes from journals, not estimated actor counts |
| `src/steadyhand/eval/suite.py` | 60-task validation, `ScriptedTaskModel`, CPU execution/scoring | The notebook starting gate executes these existing components only |
| `src/toolsmith/api.py` | Toolsmith chat/structured output, native parsing, validation, one bounded repair | Every live role ultimately uses this service; no actor callback or tool handler moves into the shim |
| `src/toolsmith/grammar.py` | `GBNFCompiler.compile_schema` and its explicit closed-schema subset | Part 2 uses it for Brief/Result envelopes; arbitrary nested `output_schema` needs a bounded `schema_json` encoding |
| `src/tidemark/scheduler.py` | `SlotPool`, `SchedulerPlan`, explicit `id_slot` leases, bounded required/prefetch CPU and I/O pools | One physical slot semaphore per phase; Switchboard adds role/admission metadata, not another semaphore |
| `src/waypoint/runtime.py` | `WaypointRuntime.leased`, purpose caps, RAM-bounded units, shared node workers, Drive mirrors, ready-window telemetry | Compose one runtime per phase; lead/worker/router lease agent slots and verifier leases judge slots |
| `src/plumbline/runtime.py` | `PlumblineRuntime` admission tickets, overtakes, aging, per-purpose counters, prefetch, and one `WaypointRuntime` | Reuse the admission/starvation mechanics; add Switchboard role counters rather than changing Waypoint `Purpose` |
| `src/plumbline/stats.py` | `task_counts`, unbiased `pass_hat_k`, Wilson/CR1/bootstrap, exact pairing, sign-flip/Holm, power planning | Part 4 constructs generic rows for these APIs; the starting gate checks one hand-computed estimator |
| `src/plumbline/types.py`, `manifest.py`, `grid.py` | Plumbline episode identity and grid are deliberately restricted to Waypoint's six `Mode` values | Do not insert five topologies into that enum or fake them as `react`; Switchboard owns `TeamEpisodeKey` and reuses estimator/runtime primitives |
| `src/waypoint/types.py` | Six execution `Mode`s, `Outcome`, and `Purpose` slot mappings | Legacy enums and default matrices stay unchanged when Switchboard is absent |
| `src/waypoint/eval/tuning.py` | Correct replay-clean tasks/minute autotune and `FrozenShape`/`ScoredShapeGuard` | Reuse candidate/freeze mechanics with team-workload evaluation |
| `src/tidemark/runtime.py`, `eval/serving.py` | `HardwareEnvelope`, `ResourceBudget`, `ResourceSampler`, `ModelSpec`, `QWEN3_8B`, `plan_capacity`, `fit_capacity` | Detected resource/model fitting, not GPU-name outcomes |
| `src/toolsmith/artifacts.py`, `evaluation/runner.py` | Atomic whole-line copies and strict atomic JSON | Local-first journals/checkpoints and asynchronous verified Drive copies |
| `notebooks/01_toolsmith.ipynb`, `02_steadyhand.ipynb` | Canonical setup/secrets/install/hardware and provisioning/stop/cleanup | Shared cells in `notebooks/07_switchboard.ipynb` remain byte-identical |
| `tests/test_notebook_01.py` through `test_notebook_06.py` | Ordered IDs, AST/no-output/shared-cell/secret checks and executable CPU gates | Add `tests/test_notebook_07.py` in this existing style |
| `Plumbline/Handoff.md` | Current Plumbline SHAs, delivered scope, pending independent GPU review, and unrelated dirty paths | Preserve that operational record; append only the Switchboard planning checkpoint |

## What this part adds

```text
src/switchboard/__init__.py                    # version only; no import side effects
src/switchboard/types.py                       # Topology-independent ids, ActorState, MessageKind, outcomes
src/switchboard/messages.py                    # bounded immutable MessageEnvelope and per-kind validation
src/switchboard/agents.py                      # AgentRecord, AgentTable, strict state transitions
src/switchboard/mailbox.py                     # count+byte bounded mailbox, idempotent delivery, backpressure
src/switchboard/waitfor.py                     # parent/dependency wait-for graph and deterministic cycle witness
src/switchboard/kernel.py                      # asyncio actor loop, runnable selection, termination detection
src/switchboard/runtime.py                     # SwitchboardRuntime around one PlumblineRuntime
src/switchboard/manifest.py                    # TeamManifest, TeamEpisodeKey, frozen identity
src/switchboard/journal.py                     # strict contiguous hash-chained team events
src/switchboard/checkpoint.py                  # safe-point state snapshots and Drive restore validation
src/switchboard/replay.py                      # recorded scheduling/model/artifact replay; no side effects
src/switchboard/eval/__init__.py
src/switchboard/eval/tuning.py                 # bounded unscored candidates and frozen scored shape
src/switchboard/eval/kernel_gate.py            # 50-agent/10,000-message and deadlock CPU gate
tests/fixtures/switchboard/kernel/             # tiny scripted actors, cycles, torn/tampered records
tests/test_switchboard_messages.py
tests/test_switchboard_kernel.py
tests/test_switchboard_runtime.py
tests/test_switchboard_manifest.py
tests/test_switchboard_replay.py
tests/test_notebook_07.py                      # expanded as cells land
notebooks/07_switchboard.ipynb                 # implemented gates/probes replace scaffold status honestly
Switchboard/Handoff.md                         # implementation-time pre-GPU operational state
README.md                                      # implemented CPU scope; live remains pending
```

No core dependency is added. `asyncio`, threads, processes, SQLite, and JSONL use the standard library and already declared dependencies. No AutoGen, LangGraph, CrewAI, MARBLE, MAST annotator, or other framework becomes a runtime dependency.

## Actor, message, and failure contract

`TeamEpisodeKey` hashes `(suite_hash, task_id, topology, trial, seed, model_hash, team_config_hash)`. It is separate from Plumbline's Waypoint-only `EpisodeKey`; topology labels are `sas`, `sas_roles`, `orchestrator`, `pipeline`, and `ensemble` only when later parts enable them. Part 1 admits only the internal `kernel_control` evidence kind.

An `AgentRecord` contains `agent_id`, `role`, `parent_id`, `state`, `attempt`, `manifest_sha256`, `mailbox_id`, `budget`, `blocked_on`, and `terminal_failure`. Payloads, prompts, secrets, and raw reasoning are forbidden from the table. States are `created`, `waiting`, `runnable`, `running`, `completed`, `failed`, `cancelling`, and `cancelled`; only the documented transition table may mutate them. Every child has one existing parent, the root has no parent, and parent links are acyclic at creation.

The immutable `MessageEnvelope` has:

```text
version, message_id, team_id, sender, recipient, kind,
correlation_id, causation_id, parent_message_id, attempt,
sender_seq, ledger_version, trust, payload, payload_sha256
```

`kind` starts with `brief`, `result`, `question`, `cancel`, `decision_proposed`, `decision_committed`, `ack`, and `failure`. Part 1 validates envelope/system fields and bounded opaque test payloads; part 2 adds the closed Brief/Result payload schemas. `message_id` is derived from team/sender/attempt/sender_seq/kind/payload hash, so transport retry is idempotent. `ack` names the accepted message hash, never merely its correlation id.

Mailbox invariants:

- Per-agent message-count and total-byte bounds are enforced before enqueue. Ordinary producers wait with cancellation/deadline support; nothing is silently dropped or spooled to Drive.
- A bounded high-priority control lane carries cancellation and failure reports. It cannot be starved by ordinary Briefs, and it is also bounded.
- Delivery is at-least-once at the transport edge and exactly-once at the actor-state edge through durable message/idempotency hashes. This does **not** claim exactly-once external effects.
- FIFO applies within a priority; aging records overtakes. A full mailbox, cancelled waiter, or deadline produces `mailbox_backpressure`, `cancelled`, or `timeout` evidence.
- A team is finished only when every nonterminal agent acknowledges its terminal state and no accepted-but-unacknowledged message remains. Waiting alone is not completion: a nonempty wait-for cycle returns `deadlock` with the ordered agent/message witness.

Failure outcomes stay distinct: `success`, `failure`, `deadlock`, `timeout`, `budget_exhausted`, `permission_required`, `cancelled`, `unknown_effects`, `infrastructure`, `infrastructure_retries_exhausted`, `unsupported`, `ineligible`, and `did_not_fit`. Only valid agent outcomes enter success denominators; the rest remain listed with ids/reasons.

## Shared runtime and maximum useful work

`SwitchboardRuntime` composes exactly one `PlumblineRuntime`, which composes one `WaypointRuntime` and Tidemark `Scheduler`. There is one admission path and one physical model-slot semaphore. Logical roles are counters, not new Waypoint enum values:

| Logical call | Physical lease | Scheduling rule |
|---|---|---|
| lead, worker, single-context roles, router, vote candidate | agent slot | `Purpose.AGENT`; role/team/agent ids remain in Switchboard records |
| verifier, semantic MAST/MARBLE judge | judge slot | `Purpose.JUDGE`; deterministic checks do not consume a slot |
| compactor, if a scoped context needs it | compactor slot | Existing Tidemark policy, unchanged |

Lead/verifier priority is an admission option with arrival aging; an optional dedicated control slot is a separately measured configuration, never an idle slot claimed as useful concurrency. Every generation holds its lease for the full request. Actor workers can execute tools and prepare contexts while not holding a model slot. The actor event loop never uses the ambient unbounded `asyncio.to_thread` pool: blocking child episodes run on the phase's bounded episode executor.

Use one shared bounded CPU process pool for static checks, artifact hashing, source validation, statistics, and reports; never nest pools or create one per agent/episode. Bounded I/O threads handle local artifacts, journals, and atomic Drive copies. Initial-context preparation and prefetch have both item-depth and actual-byte ceilings; an oversized item runs alone or is refused. Required work precedes prefetch, queues apply backpressure, and aged waits prevent starvation. CPU-resident batched embeddings, if a later evaluator needs them, use one shared instance with capped Torch/tokenizer/BLAS threads and no duplicate model per process.

Provisioning, CPU gates, source checks, fixture preparation, indexing, tools, and completed-phase reports overlap only when their inputs are independent. Controlled fit and paired timing windows are quiet. Active state is `/content/switchboard/`; Drive is `MyDrive/toolsmith/records/<gpu>/switchboard/`. Local SSD reads never wait for Drive, and Drive cannot block a model-ready worker.

### Detected T4/L4 capacity

Use `toolsmith.hardware`, `HardwareEnvelope.detect`, the shared provisioning/server lifecycle, actual GGUF size/configuration, `QWEN3_8B`, `QWEN3_PROFILE`, llama.cpp help, and measured `/slots`/`id_slot`/decode probes. Derive decisions from total/free VRAM, vCPU, total/free RAM, local disk, compute capability, and model/KV requirements. Never branch to an outcome on a GPU name.

Starting candidates only: T4 2 agent slots at 16K each with small RAM-bounded pools; L4 4 at 16K with larger bounded pools; tall candidates try 32K with fewer slots. Always record:

```text
total_context = per_slot_context * total_slots
```

Reduce slot count before context; `CapacityPlan.with_fit` must continue rejecting changed per-slot context. A required one-slot configuration that cannot fit is `did_not_fit` with model/config/free-resource evidence. Never truncate a task or lower its required context. A brief-permitted scoped/memory pipeline is separately labeled, not a full-history substitute. Qwen3-8B Q4_K_M is primary; Qwen3.5-9B and every other model require an explicit profile, tokenizer/protocol checks, and new fit probes.

### Two stages and honest telemetry

1. **Bounded, unscored autotune:** from the fitted plan, try a declared cap of slots-at-fixed-context, batch/ubatch, llama.cpp threads, episode workers, control-slot policy, CPU/I/O workers, scheduler, and prefetch candidates on representative unscored work. Rank completed **correct replay-clean** tasks per minute of whole-candidate wall time; retain `did_not_fit`, ineligible, and untuned candidates.
2. **Scored:** freeze model/GGUF/tokenizer/template/protocol, llama.cpp, KV/cache, per-slot/total context, slots, batch, threads, workers, scheduler/affinity, prefetch, and initial cache state. Any forced change opens a new segment. No resource setting changes during a paired timing comparison.

`pinned` measures cache affinity; `work_conserving` measures throughput. They are autotuned/frozen and reported separately, never credited with each other's benefits. No artificial work or busy loops are permitted.

Record CPU, allocated CPU, GPU, RAM, VRAM, disk, model/CPU/I/O/actor queues, slot occupancy/migration/eviction, message waits, and Drive lag. Measure model-ready slot occupancy only when model work is ready, allocated-CPU utilization only during CPU-ready windows, and ready-but-idle separately. Report correct tasks/minute with raw numerator and whole-phase wall time. The 95% median slot-occupancy and 85% allocated-CPU figures are tuning targets only; misses need evidence-based explanations, never manufactured work.

## Manifest, journal, checkpoint, replay, and compatibility

`TEAM_MANIFEST_VERSION = 1`, `TEAM_JOURNAL_VERSION = 1`, and `MESSAGE_VERSION = 1` are independent of every legacy schema. The manifest pins suite/task/topology/trial/seed, code and adapter hashes, model/GGUF/tokenizer/template/protocol, llama.cpp capabilities, generation and equal-token budget, registry/policy/security hashes, per-slot/total context, KV/flash/batch, complete frozen runtime, artifact/ledger versions, evidence class, and local/Drive slugs. Reopening compares every semantic field and names the first mismatch.

The team journal starts with `run_started` and includes `agent_registered`, `agent_state`, `message_enqueued`, `message_delivered`, `message_deduplicated`, `scheduler_decision`, `slot_acquired`, `slot_released`, `budget_decision`, `failure_reported`, `checkpoint`, and `run_finished`. Each record is contiguous and hash-chained; links name child Steadyhand/Waypoint manifests and journal hashes. Wall time and telemetry are volatile side records, not semantic identity. Secret values, authorization headers, environment dumps, raw hidden reasoning, and unredacted private prompts are forbidden.

A checkpoint is taken only at a recorded safe point and holds the manifest hash, journal-prefix hash, agent/mailbox state, accepted message/idempotency hashes, ledger/artifact revisions when introduced, child-journal links, and frozen runtime identity. Local append/fsync comes first; Drive copies are atomic and asynchronous and become durable only after size/SHA verification. Resume refuses changed identity, torn required artifacts, or a prefix mismatch.

Ordinary replay follows recorded `scheduler_decision` order rather than racing actors again. It validates every link, re-derives transitions/messages/budgets, serves recorded model and judge replies by request hash and occurrence, verifies artifacts read-only, and replays child episodes through their existing recorded backends. It starts no server, opens no socket, spawns no sandbox/tool process, writes no persistent memory or artifact, and repeats no external effect. The result is a semantic journal hash plus the first differing field on tampering. Timing/resource differences do not excuse semantic differences.

With Switchboard absent or disabled, all existing episode/unit ids, `Mode`/`Purpose` enums, registries, manifests, golden journals, matrices, and replay behavior remain unchanged. There is no global auto-enable flag.

## Notebook cells owned by this part

The planning scaffold has `introduction`, canonical setup, `switchboard-plan`, `switchboard-runtime-notes`, `switchboard-settings`, canonical `steadyhand-runtime`, `switchboard-cpu-gate`, `switchboard-live-notes`, `switchboard-live-status`, canonical stop, and cleanup.

1. Keep `switchboard-cpu-gate` as the real existing-component gate; update its status from `planning_scaffold_no_runtime_package` to the part 1 control milestone.
2. Add `switchboard-kernel-gate` immediately after it: 50 scripted agents, 10,000 messages, maximum queue/heap evidence, a planted cycle, and no-effect replay.
3. Replace `switchboard-live-status` with `switchboard-capacity-probe`, `switchboard-tokenizer-probe`, `switchboard-kernel-smoke`, and `switchboard-autotune`, in that order after `switchboard-live-notes`. The smoke and autotune remain unscored control-plane evidence; later parts insert their smokes before `switchboard-autotune`, which always precedes scored work.
4. Capacity/tokenizer cells use the existing fitting/parity paths and expose the `stop_steadyhand_runtime` name expected by canonical cleanup. Record `did_not_fit`; never use older fixed 8K presets.
5. Preserve shared sources and stop/cleanup last. Extend `tests/test_notebook_07.py` with real CPU and fake-backed live wiring. No live metric is inferred.

## Ordered implementation tasks

1. Implement immutable ids, envelopes, state transitions, count/byte-bounded mailboxes, idempotent delivery, and exact failure records.
2. Implement the actor loop, wait-for graph/cycle witness, parent-child terminal acknowledgements, and backpressure/aging.
3. Implement the shared runtime/admission metadata and quiet two-stage capacity/autotune/freeze contract with legacy-preserving defaults.
4. Implement team identity, strict journal, safe-point checkpoints, Drive resume, and recorded-scheduling replay.
5. Add the 50-agent/10,000-message/deadlock CPU gate and fake T4/L4/tall/impossible runtime tests.
6. Add owned notebook cells and real/fake-backed tests while preserving canonical cells and pending live status.
7. Run exact final-tree checks, then follow the implementation-only publication procedure. Planning documents alone never trigger it.

## Tests

- **Unit:** envelope/field bounds, duplicate/idempotent messages, every state transition, byte/count backpressure, cancellation while blocked, wait-cycle witnesses, and terminal acknowledgement.
- **Kernel integration:** exactly 50 dummy agents and 10,000 accepted unique messages with zero lost/duplicated actor deliveries, bounded queues/heap evidence, and a planted cycle reported `deadlock` within a test deadline.
- **Runtime:** every role leased; lead/verifier priority and aging; bounded workers/pools/prepared bytes; no nested pools; quiet autotune selects correct replay-clean throughput and scored shape mutation is refused/segmented.
- **Manifest/replay:** exact identity/resume, torn tail/checkpoint/artifact failures at exact fields, recorded scheduling reproduces semantic journal bytes, and no model/tool/process/network/persistent-memory side effect.
- **Security:** secrets never enter messages/records/logs; mailbox payload caps cannot be bypassed; no tool executes in this part; existing golden episodes and six-mode matrices remain unchanged.
- **Evaluation:** hand-computed Plumbline estimator smoke, excluded outcomes stay out of denominators, fake-envelope total-context/slot-shrink/`did_not_fit`, and no CPU count labeled as a model result.
- **Notebook:** ordered unique IDs, AST parsing, null counts/no outputs, byte-identical shared cells, secret handling, real CPU-gate execution, and explicit unrun live state.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_switchboard_messages.py tests/test_switchboard_kernel.py \
  tests/test_switchboard_runtime.py tests/test_switchboard_manifest.py tests/test_switchboard_replay.py \
  tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After the part 1 implementation and pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit, open `notebooks/07_switchboard.ipynb`, authenticate only `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive secrets file, and run from the top.
2. Confirm Qwen3-8B Q4_K_M identity/hash, tokenizer/template parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk, and total-context arithmetic. Other models need separate profiles.
3. Review every fit attempt and server log; confirm slots shrink before context, impossible shapes are `did_not_fit`, and no task/requirement is shortened.
4. Inspect `switchboard-kernel-gate` and the unscored smoke: accepted/delivered/deduplicated counts, maximum queue/RSS evidence, cycle witness, slot ids, and replay hash. These are not accuracy or throughput results.
5. Inspect resource samples only for useful readiness: model-ready/CPU-ready windows, ready-but-idle, queues, migration, Drive lag, and whole-phase wall time. Treat 95%/85% only as targets.
6. Disconnect/reconnect, rerun from the top, and confirm exact verified resume with no repeated accepted message, completed episode, or replay side effect.
7. Drain/hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, and retain suggested run id `sb1-kernel-<gpu>-<shape>[-wc]`, manifests, journals, checkpoints, capacity/parity records, resource samples, and gate/smoke summaries.

## Acceptance criteria

- The 50-agent/10,000-message and planted-cycle milestones pass on CPU with bounded evidence, not merely a return code.
- One shared runtime bounds every model/CPU/I/O path, preserves per-slot context, and distinguishes autotune from frozen scoring and pinned from work-conserving execution.
- Team identity/journal/checkpoint/replay support later supervision without repeating external effects or changing legacy behavior.
- Both GPUs have a measured legal fit or explicit `did_not_fit`; no target or CPU control is reported as a model result.
- The tested implementation and pre-GPU Handoff are automatically committed/pushed and remote-verified. Part 2 may then start without waiting for GPU acceptance.

## Pitfalls and explicit non-goals

- Do not confuse at-least-once transport with exactly-once effects, treat waiting as termination, drop cancellation behind a full ordinary queue, or use an unbounded ambient executor.
- Do not add topology names to Waypoint `Mode`, create another model semaphore, infer a live fit from fake envelopes, or call scripted message counts model throughput.
- No Brief grammar, supervision policy, artifact/ledger semantics, verifier, topology, MAST/MARBLE adapter, learned router, C++ actor core, asynchronous lead, cross-agent KV transport, debate, or A2A server belongs to this part.
- No generated results, model files, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory, or credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated/user changes and work directly on `main`. Pull only with a clean tree using `git pull --ff-only origin main`.
2. On the exact final tree run phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check`; record counts/skips/results. Remove only generated non-deliverables created by those checks. A red check blocks publication.
3. Exclude generated results, models, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory, and credentials.
4. Stage exact part-owned paths only with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops, or tokens in commands/files/logs.
5. Review `git diff --cached`, run `git diff --cached --check`, and commit `Switchboard: implement part 1 actor kernel and runtime`. Record the implementation SHA.
6. Atomically write `Switchboard/Handoff.md` before any GPU run with status `pushed_acceptance_pending` (live review pending, not a block on part 2). Name base/implementation/previous-Handoff commits, branch/remote and UTC time; delivered interfaces/invariants/paths/versions; exact CPU commands/counts/skips/compile/diff results; and explicit pending T4/L4 evidence.
7. Include ordered notebook cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; secret-name-only setup, resume, Drive mirroring, and cleanup; the user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable local/Drive paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 2's exact setup, first test/cell, and acceptance gate.
8. Commit only the Handoff as `Switchboard: hand off part 1 for GPU acceptance`, so the implementation SHA is not self-referential. Find its commit with `git log -1 -- Switchboard/Handoff.md`.
9. Push both with `git push origin main` and require `git ls-remote origin refs/heads/main` to equal the local Handoff commit. On rejection/authentication/verification failure stop; no force, automatic history resolution, or infinite retry.
10. Once remote verification succeeds, part 2 may begin immediately. The user independently reviews GPU outcomes and bugs. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status. A later specific issue is a new task.
