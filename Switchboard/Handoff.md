# Switchboard Handoff

Canonical operational state for a fresh Switchboard session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, Git status, recent history, and the linked source brief ([Agent Track Day 7 of 10](https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/)) before changing code. This Handoff describes the **pushed part 1 implementation** awaiting independent live review.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. Part 1 ([actor kernel, bounded scheduling, and run contract](01-actor-kernel-and-runtime.md)) is implemented, CPU-verified, committed, and pushed; its live T4/L4 review is pending with the user and **does not block part 2**. Parts 2–5 are pending. There is no part 6.
- **Current phase:** part 2 ([supervision, constrained Briefs, budgets, and least privilege](02-supervision-briefs-and-security.md)) is the next unfinished implementation part and may start now.
- **Base commit:** `74151e2fb82207a7795adae0fe3364f53255e503` (`Plumbline: hand off part 5 for GPU acceptance`; local and remote `main` matched it before this work).
- **Implementation commit:** `0f4ca933aeb263f632919c89f18ecb9bf5ac9f70` (`Switchboard: implement part 1 actor kernel and runtime`). It also carries the previously uncommitted Switchboard planning scaffold (the five plans, the notebook, its test, the README section, and the planning checkpoint appended to `Plumbline/Handoff.md`), which part 1 completes.
- **Previous Handoff commit:** `74151e2fb82207a7795adae0fe3364f53255e503` (the last Plumbline Handoff; there was no earlier Switchboard Handoff). **This Handoff commit:** `Switchboard: hand off part 1 for GPU acceptance`; find its SHA with `git log -1 -- Switchboard/Handoff.md` (it is not written here, so the file is not self-referential).
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`.
- **Written (UTC):** 2026-12-08T12:31:31Z.
- **Publication:** both commits are pushed with `git push origin main`; success requires `git ls-remote origin refs/heads/main` to equal the local Handoff commit.
- **Live evidence:** no live run: no Switchboard T4/L4 session has run. No capacity fit, kernel smoke, autotune, accuracy, pass^k, overhead, throughput, utilization, judge agreement, router result, runtime, or cost exists or is claimed. Scripted message counts are control-plane evidence, never model accuracy or throughput.

`Plumbline/Handoff.md` remains the Plumbline operational state; its only change is the appended Switchboard planning checkpoint (written during planning) and a one-line pointer here.

## Delivered part 1 scope

### Paths

```text
src/switchboard/__init__.py            # version only; importing starts nothing and reads no file
src/switchboard/types.py               # ids, ActorState + TRANSITIONS, MessageKind, Lane, Trust, Role, TeamOutcome, TeamEpisodeKey
src/switchboard/messages.py            # immutable MessageEnvelope, derived ids, bounded payloads, acks naming message hashes
src/switchboard/agents.py              # AgentBudget, BlockedOn, AgentRecord, AgentTable (strict transitions, acyclic parents)
src/switchboard/mailbox.py             # MailboxBounds, Mailbox (ordinary + bounded control lane), PostOffice (idempotency, pending, blocked)
src/switchboard/waitfor.py             # wait-for edges and deterministic cycle witness
src/switchboard/kernel.py              # Actor/Step/ActorContext, TeamKernel, LivePolicy, ModelPort, run_kernel
src/switchboard/runtime.py             # SwitchboardRuntime around one PlumblineRuntime, LiveModelPort, team_capacity
src/switchboard/manifest.py            # AgentSpec, InitialMessage, TeamSpec, TeamManifest, open/load, first mismatch
src/switchboard/journal.py             # strict contiguous hash-chained team journal (writer, streaming reader, semantic hash)
src/switchboard/checkpoint.py          # safe-point checkpoints, verifying store, Drive mirror/verify/restore
src/switchboard/replay.py              # recorded-scheduling replay, exact resume, run_team, model-call log, effect audit
src/switchboard/eval/__init__.py
src/switchboard/eval/kernel_gate.py    # 50-agent/10,000-message flow, planted cycle, resume check, smoke teams and actors
src/switchboard/eval/tuning.py         # bounded unscored autotune, control-slot pass, SwitchboardFrozen
src/waypoint/runtime.py                # WaypointRuntime.leased gains optional priority=1 (default keeps every caller unchanged)
tests/switchboard_support.py           # small scripted actors and team builders for the tests
tests/test_switchboard_messages.py     # envelopes, bounds, ids, mailboxes, transition table, outcomes
tests/test_switchboard_kernel.py       # backpressure, deadlines, deadlock/stall, terminal acks, budgets, 50/10k gate
tests/test_switchboard_runtime.py      # role leases, priority/aging, reserved control slot, pools, capacity, autotune/freeze, legacy
tests/test_switchboard_manifest.py     # manifest identity, team spec, strict journal, checkpoint refusals
tests/test_switchboard_replay.py       # replay hashes and tampering, no effects, resume, recorded model calls, Drive, links
tests/test_notebook_07.py              # notebook structure, CPU and kernel gates, fake-backed live cells
notebooks/07_switchboard.ipynb         # switchboard-kernel-gate plus capacity/tokenizer/kernel-smoke/autotune live cells
README.md                              # Switchboard section: implemented CPU scope, live status pending
Plumbline/Handoff.md                   # planning checkpoint (appended during planning) and a pointer to this file
Switchboard/01-05*.md                  # the five plans (unchanged by part 1)
```

No dependency was added. No generated result, journal, checkpoint, model, SQLite database, blob, notebook output, or credential is committed. The plan's `tests/fixtures/switchboard/kernel/` is not needed: scripted actors live in `tests/switchboard_support.py` and `switchboard.eval.kernel_gate`, and torn or tampered records are produced per test from fresh runs.

### Interfaces and invariants

- **Identities.** `TeamEpisodeKey(suite_hash, task_id, topology, trial, seed, model_hash, team_config_hash)`; `team_id = "team_" + sha256[:24]`. It is separate from Plumbline's Waypoint-only `EpisodeKey`; no Waypoint `Mode`/`Purpose` value is added. Topologies `sas`, `sas_roles`, `orchestrator`, `pipeline`, `ensemble` are declared and raise `Unsupported` until a later part enables them; part 1 admits only `kernel_control`. Agent ids are lowercase identifiers (`kernel` is the reserved pseudo-sender of task input and kernel control).
- **Messages (`MESSAGE_VERSION = 1`).** `MessageEnvelope` has exactly `version, message_id, team_id, sender, recipient, kind, correlation_id, causation_id, parent_message_id, attempt, sender_seq, ledger_version, trust, payload, payload_sha256`. `message_id = "msg_" + sha256(team, sender, attempt, sender_seq, kind, payload hash)[:32]`; `sha256` hashes the whole envelope. Kinds: `brief`, `result`, `question`, `cancel`, `decision_proposed`, `decision_committed`, `ack`, `failure`. `cancel`, `failure`, and `ack` payloads are closed; `ack = {acked_message_id, acked_sha256, disposition}` with disposition `handled`/`discarded_terminal`/`cancelled`. Other payloads are opaque JSON objects (≤ 16 KiB canonical, depth ≤ 8, ≤ 64 keys); a team's `payload_limit` only tightens the cap; every construction (including `from_dict`) re-validates; forbidden keys (prompts, reasoning, messages, credentials, headers, env) and secret-like values are refused. Agent-produced messages are `untrusted`; kernel-built task input, cancels, failure reports, and acks are `trusted`.
- **Agent table.** `AgentRecord` holds exactly `agent_id, role, parent_id, state, attempt, manifest_sha256, mailbox_id, budget, blocked_on, terminal_failure`. States `created, waiting, runnable, running, completed, failed, cancelling, cancelled`; only `TRANSITIONS` may change them (`waiting -> completed` only for deferred parent completion, `waiting -> waiting` only when a block changes). One root; parents registered before children. `blocked_on` is closed: `dependency` (named agents), `mailbox` (one recipient, the held message, its lane), `children`.
- **Mailboxes.** Per agent: an ordinary lane and a separate bounded control lane, each bounded by message count and canonical bytes, checked before acceptance. A queued `cancel` is delivered first and has one reserved place (plus 1 KiB), so a lane of failure reports cannot keep it out. A message that can never fit its lane is refused (`invalid_message`). `PostOffice` keeps every accepted id with its envelope hash: a retry with the same hash is deduplicated (`message_deduplicated`), the same id with another envelope is refused. Delivery is at-least-once at the transport edge and exactly-once at the actor-state edge; nothing here claims exactly-once external effects.
- **Kernel.** Handlers (sync or `async`) return a `Step` (`sends`, `then` ∈ continue/wait/complete/fail, `waiting_on`, `failure`, `reason`, `links`, `send_timeout_s`); the kernel commits it atomically. Live choices: operator/team-deadline cancel, expired send deadlines, a due checkpoint at a safe point, finished handlers in dispatch order, then the dispatchable agent whose head was accepted earliest (control before ordinary); at most `max_running` handlers. A full lane blocks the sender (`scheduler_decision block` + `waiting` with a `mailbox` block) with its remaining sends held; blocked senders resume FIFO (`resume`). Each handled message is acknowledged by one kernel-built ack when its handler commits; messages left for a terminal agent are acknowledged `discarded_terminal` with `failure_reported`; sends to a terminal agent are refused with `recipient_terminal`; held sends of a cancelled or failed agent are reported `cancelled`. A parent's completion waits for every child to be terminal; a failed child reports to its parent through the control lane; a failed or cancelled agent's children are cancelled; every cancellation is acknowledged by the agent's own `on_cancel` commit. A wait-for cycle is detected the moment it forms (`deadlock`, ordered agent/message witness, every agent cancelled); an acyclic quiescent wait is `stalled` (team `failure`). Steps, sends, and model calls are budgeted (`budget_decision deny`, `budget_exhausted`); a handler exception is `handler_error` with only the exception type recorded. The loop runs in its own thread, installs a refusing default executor (the ambient `asyncio.to_thread` pool is never used), and runs blocking work on the bounded executor it is given.
- **Termination.** A team finishes only when every agent is terminal and no accepted message is unacknowledged; the journal reader refuses any `run_finished` that breaks this. Outcome: the first of deadlock / team timeout / operator cancel / stall, else the root's ending.
- **Runtime.** `SwitchboardRuntime(plan, aging_s=60, control_slot="shared"|"reserved", priority_roles={lead, verifier}, **plumbline_options)` composes exactly one `PlumblineRuntime`. Roles map lead/worker/single/router/vote → `Purpose.AGENT`, verifier/judge → `Purpose.JUDGE`, compactor → `Purpose.COMPACTOR`; role counters, waits, priority grants, and aging demotions are recorded. Priority calls ask the slot pool for priority 0 unless an ordinary call has waited longer than `aging_s` (then arrival order). `reserved` caps ordinary agent-slot calls at `agent_slots - 1` (needs two slots); it is an admission limit, never a second semaphore, and is selected only by measurement. `episode_executor` has `plan.workers` threads; CPU and I/O work use Plumbline's shared pools; nesting raises `NestedPoolError`. `attach(kernel)` adds actor queue counts to resource samples. `LiveModelPort` leases one slot per call on the episode executor, passes `id_slot`, records the reply in `model_calls.jsonl` before the commit, and serves a recorded reply instead of calling again; under `pinned` affinity the pin ends after each call (part 1 actors are long-lived and outnumber slots). `team_capacity` wraps Waypoint's `capacity_decisions`/`capacity_gate`; `capacity_summary` refuses `total_context != per_slot_context * total_slots`.
- **Manifest (`TEAM_MANIFEST_VERSION = 1`).** `TeamManifest` pins run id, suite, task, topology, trial, seed, code/schema versions and commit, adapters (actor and kernel source hashes), model, llama.cpp, generation (with `equal_token_budget`), security, serving (context arithmetic enforced), the complete runtime record, the team spec, schema versions (`artifact`/`ledger` `None` in part 1), evidence class (`cpu_control`/`live_unscored`/`live`), and slugs. `created_at` and `local_root_slug` are not identity; reopening raises `TeamManifestMismatch` naming the first differing `/`-path.
- **Journal (`TEAM_JOURNAL_VERSION = 1`).** Events `run_started`, `run_resumed`, `agent_registered`, `agent_state`, `message_enqueued`, `message_delivered`, `message_deduplicated`, `scheduler_decision` (choices `dispatch`, `commit`, `timeout`, `cancel_team`, `checkpoint`; derived `block`, `resume`, `deadlock`, `stall`, `finish`), `slot_acquired`, `slot_released`, `budget_decision`, `failure_reported`, `child_linked`, `checkpoint`, `run_finished`. Contiguous `seq`, canonical line form, raw and semantic chains (`recorded_at` and `timings` are volatile). The reader enforces fields, transitions from the current state, single acceptance and delivery, one ack per message from its recipient, deduplication only of accepted messages with the same hash, contiguous decision steps, paired slot records, safe-point checkpoints naming the semantic prefix, and the finish rule. Payloads never appear (hash and size only); forbidden keys and secret-like strings fail; known secret values are redacted. Appends are flushed per record and fsynced every 256 records and at checkpoints, resumes, finish, and close; a torn tail is trimmed only on reopen.
- **Checkpoints (`CHECKPOINT_VERSION = 1`).** Canonical JSON of the safe-point state (manifest hash, semantic journal prefix and length, next step, agent table, mailboxes, accepted index and pending set, held outboxes and continuations, budgets used, model-call occurrences, actor state, child links, `ledger`/`artifacts` `None`, runtime hash); no wall time, so identical executions write identical files. Written temporary → fsync → rename → directory fsync before the journal's `checkpoint` record. `load_checkpoint` refuses missing (`path`), torn (`checkpoint`), edited (`checkpoint_sha256`), foreign (`manifest_sha256`, `team_id`), or misaligned (`journal_prefix_sha256`, `journal_seq`, `step`) checkpoints. Drive copies (`schedule_mirror` on the I/O pool at prefetch priority, `mirror_team_run`) count only after `verify_mirror` matches size and SHA-256; `restore_team_run` copies back only into an empty local run.
- **Replay and resume.** `replay_team(run_dir, registry)` re-executes under recorded choices, re-derives and compares every other record (first differing seq/event/field), serves model replies by agent, request hash, and occurrence (verifying each reply's hash), verifies checkpoints and child links read-only, and returns the re-derived semantic hash (equal to the journal's when it replays). It runs on a thread named `switchboard-replay` where a process audit hook refuses and counts writes, network, and process events. `run_team(run_dir, manifest, registry, ...)` writes or checks `team.json`, then runs live, or resumes: trim a torn tail, strictly re-read, restore the last checkpoint, re-execute the recorded tail under recorded choices, append `run_resumed`, continue live. A finished run is refused (replay it instead).
- **Legacy unchanged.** `WaypointRuntime.leased(..., priority=1)` defaults to the slot pool's previous priority; Waypoint's six modes, Plumbline's matrix modes, Purpose values, registries, golden Steadyhand journals, and replays are unchanged; no legacy package imports Switchboard.

### Schema versions delivered

`TEAM_MANIFEST_VERSION = 1`, `TEAM_JOURNAL_VERSION = 1`, `MESSAGE_VERSION = 1`, `CHECKPOINT_VERSION = 1`, `TUNING_VERSION = 1`. Artifact and ledger versions are `None` until part 3. Every legacy journal/manifest version is unchanged.

## CPU verification on the final tree

Exact commands, run on the implementation tree before committing:

```bash
.venv/bin/python -m pytest tests/test_switchboard_messages.py tests/test_switchboard_kernel.py \
  tests/test_switchboard_runtime.py tests/test_switchboard_manifest.py tests/test_switchboard_replay.py \
  tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Observed results (this development host: WSL2 Linux, Python 3.13.16, 8 vCPUs):

- **Phase tests** (the six files above): **79 passed, 0 failed, 0 skipped** (85.5 s): messages 11, kernel 16, runtime 10, manifest 14, replay 12, notebook 16.
- **Full suite** (`.venv/bin/python -m pytest`): **3464 passed, 61 skipped, 1 failed** (1507.5 s). Every skip is environment-gated: 13 need the pinned AgentDojo, 27 need `BULKHEAD_INTEGRATION=1`, 14 also need a delegated cgroup parent, 3 need `PLUMBLINE_BFCL_PYTHON`, 1 needs `PLUMBLINE_TAU2_PYTHON`/`PLUMBLINE_TAU2_DATA`, and 3 need `WAYPOINT_EVAL_PYTHON`/`WAYPOINT_EVAL_CACHE`. The single failure is `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused only by the unrelated, preserved working-tree `notebooks/03_bulkhead.ipynb` (`execution_count == 1`). On a clean detached worktree of the implementation commit the same test passes (1 passed). Switchboard did not create, modify, stage, or revert that notebook.
- **After the last documentation edit** (one appended line in `Plumbline/Handoff.md`): `tests/test_notebook_07.py` re-run, **16 passed** (43.4 s).
- **`compileall -q src tests`:** passed. **`git diff --check`** and **`git diff --cached --check`:** passed. New untracked files were also scanned for trailing whitespace and final newlines.
- **Kernel gate** (`run_kernel_gate`, heap tracing on, re-run on the committed tree, 51.8 s): passed every check. Token flow: 50 agents (lead, 7 group leads, 42 workers), exactly **10,000** accepted unique messages (all ordinary, the task input and 49 shutdown briefs included), 10,000 deliveries and 10,000 unique deliveries (0 duplicate deliveries), 10,000 handled, 0 discarded, 10,000 acks, **108** transport retries deduplicated, **351** backpressure blocks and 351 resumes, queue maxima 4 messages / 1,972 bytes against bounds of 4 / 2,560, peak 42 accepted-but-unacknowledged, 3 checkpoints, 87,556 journal records (27.1 MB), all 50 agents `completed`, outcome `success`; traced heap peak **5.57 MiB** (bound 256 MiB), process max RSS 60.7 → 72.8 MiB, flow wall 30.5 s with tracing. Planted cycle: `deadlock` in 0.021 s with witness `agent_a -> agent_b -> agent_c -> agent_a` (dependency edges); every agent terminal. Replays: flow 87,556 records and cycle 95 records re-derived with identical semantic hashes, 3 checkpoints verified, 0 writes / 0 network / 0 process events. Resume check (1,000-message flow interrupted at record 5,323 with a torn line after 3 checkpoints): resumed `success`, semantically identical to the uninterrupted run, each message accepted once, replay clean.
- **Fake-backed live cells** (`tests/test_notebook_07.py`): the capacity probe sheds one slot at constant 16,384 per slot after a fake OOM (attempts `shrink`, `ok`); parity and pins pass; the smoke ran 2 teams (lead 2, worker 4, verifier 2 leases; agent 6, judge 2 calls; `id_slot` on every call; replays clean; Drive copies verified), and a rerun with an empty SSD restored both teams from Drive and replayed them with 0 model calls; the autotune froze a shape (one slot, so `shared` only) and a second run reused it only after a confirmed measurement; zero free VRAM is `did_not_fit` before any server start; a different GGUF hash stops at the tokenizer probe; no secret value appears in any record.

These are control-plane counts from scripted actors, a CPU stand-in model client, and fake envelopes. None is a model result.

## Notebook cells (ordered) and settings

`notebooks/07_switchboard.ipynb`, 18 cells, run top to bottom on a fresh T4 or L4:

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `switchboard-plan`
7. `switchboard-runtime-notes`
8. `switchboard-settings` — `SWITCHBOARD_PHASE` (`qwen3/wide` default, `qwen3/tall`), `SWITCHBOARD_AFFINITY` (`pinned` default, `work_conserving`; never mixed), `SWITCHBOARD_TRIALS`, `SWITCHBOARD_LOCAL` (`/content/switchboard`), `SWITCHBOARD_RUN_ID` (`sb1-kernel-<gpu>-<shape>[-wc]`); records go to `DRIVE_RECORDS/switchboard`.
9. `steadyhand-runtime` (shared; starts background provisioning)
10. `switchboard-cpu-gate` — existing-component starting gate (imports no Switchboard module), records `part_1_actor_kernel_implemented_cpu`.
11. `switchboard-kernel-gate` — the CPU gate above; writes `kernel-gate.json` and mirrors the flow and cycle runs. `SWITCHBOARD_TRACE_HEAP=0` turns heap tracing off (on by default; about 3–4× slower).
12. `switchboard-live-notes`
13. `switchboard-capacity-probe` — detected envelope, every KV/flash rung at the shape's per-slot context, `fit_waypoint_server` (OOM costs a slot, never context), `/slots` and `id_slot` probes, `did_not_fit` record on failure; defines `stop_steadyhand_runtime`.
14. `switchboard-tokenizer-probe` — GGUF identity/hash and tokenizer/template parity against the inspected Qwen3-8B Q4_K_M pins (`SWITCHBOARD_EXPECTED_GGUF_SHA256` overrides the expected hash only for a deliberate new profile).
15. `switchboard-kernel-smoke` — `SWITCHBOARD_SMOKE_TEAMS` (2) teams of lead, two workers, and a verifier, one call each through the existing `SteadyhandClient` (`SWITCHBOARD_MAX_TOKENS`, 64); unscored.
16. `switchboard-autotune` — `SWITCHBOARD_AUTOTUNE_TEAMS` (4) teams per candidate, `SWITCHBOARD_AUTOTUNE_CANDIDATES` (4); control-slot pass; frozen record reused only after a measured confirmation.
17. `steadyhand-server-stop` (shared)
18. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb` and runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. Later parts insert their smokes before `switchboard-autotune` and their scored cells after it.

**Model and serving.** Qwen3-8B Q4_K_M (`Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`), `QWEN3_PROFILE`, llama.cpp `b5401`, shared GGUF/build Drive caches. Other models (Qwen3.5-9B, the optional Qwen3-4B) need explicit profiles and new fit/tokenizer/protocol probes. Capacity from detected total/free VRAM, vCPUs, total/free RAM, disk, compute capability, and the actual GGUF size; T4 2×16K and L4 4×16K (tall: 32K with fewer slots) are starting candidates only; `total_context = per_slot_context * total_slots`; slots shrink before context; one slot that cannot fit is `did_not_fit`.

**Secrets.** Only `HF_TOKEN` and `LOCAL_KEY`, from Colab Secrets or the protected Drive secrets file (`.env`/`.env.txt` under `MyDrive/toolsmith/`). Never in cells, commands, Git, records, or logs; journals and call logs redact known values and refuse secret-like strings.

## Resume, Drive, and cleanup

- **Local active state:** `/content/switchboard/` — `kernel-gate/gate-*/{flow,cycle,resume}/`, `kernel-smoke/<run_id>/team-NN/`, `autotune/<shape>-<affinity>/run-*/candidate-NN-<policy>/`. Each team run holds `team.json`, `team.jsonl`, `checkpoints/checkpoint-NNNNNN.json`, `model_calls.jsonl` (live), and `resource_samples.jsonl` (runtime samples at the run root).
- **Drive:** `MyDrive/toolsmith/records/<gpu>/switchboard/` — `cpu-gate.json`, `kernel-gate.json`, `kernel-gate/<gate>/{flow,cycle}/`, `capacity/<shape>-<plan>.json` or `<shape>-did-not-fit.json`, `parity/<run_id>.json`, `kernel-smoke/<run_id>.json` and `kernel-smoke/<run_id>/team-NN/`, `autotune/<shape>-<affinity>-frozen.json` and `-autotune.json`. T4 and L4 folders stay separate.
- **Resume:** rerun from the top. The smoke cell restores each team from Drive when the SSD is empty (`restore_team_run`), replays finished teams without running them again, and resumes unfinished ones exactly (recorded replies are served, never re-requested). The autotune reuses a cached frozen record only after a measured confirmation on this session's server. To restore a run by hand: `from switchboard.checkpoint import restore_team_run; restore_team_run(local_dir, drive_dir)`, then `replay_team(local_dir, registry)` (`switchboard.eval.kernel_gate.gate_registry()` or `smoke_registry()`).
- **Durability:** local writes and fsync come first; a Drive copy counts only after `verify_mirror` matches size and SHA-256 (`mirror_durable` in each summary).
- **Cleanup:** run `steadyhand-server-stop` and the shared `cleanup` cell (drains background Drive copies and flushes Drive), then disconnect or delete the runtime. No keep-alive tricks.

## Independent user T4/L4 review checklist (part 1)

1. Confirm this Handoff's base/implementation SHAs, `git log -1 -- Switchboard/Handoff.md`, and `git ls-remote origin refs/heads/main` equal to the local Handoff commit.
2. On separate fresh Colab T4 and L4 sessions, pull `main` at the Handoff commit into `/content/bare-metal-agent`, open `notebooks/07_switchboard.ipynb`, set only `HF_TOKEN` and `LOCAL_KEY`, and run from the top.
3. Confirm the Qwen3-8B Q4_K_M identity/hash, tokenizer/template parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk, and total-context arithmetic in the capacity and parity records.
4. Review every fit attempt and the server log: slots shrink before context, an impossible shape is `did_not_fit`, no task or requirement is shortened.
5. Inspect `switchboard-kernel-gate` (accepted/delivered/deduplicated counts, queue maxima, heap peak, RSS, cycle witness, replay hashes, resume check) and the unscored smoke (slot ids per role, `id_slot` passed, replay hashes). These are not accuracy or throughput results.
6. Inspect resource samples only for useful readiness: model-ready/CPU-ready windows, ready-but-idle, actor/model/CPU/I/O queues, slot migration, Drive lag, and whole-phase wall time. 95%/85% are tuning targets only.
7. Disconnect/reconnect, rerun from the top, and confirm restored teams replay (`previous_state: finished`, `model_calls: 0`), no accepted message repeats, and the autotune reuse is confirmed.
8. Drain/hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, and retain run id `sb1-kernel-<gpu>-<shape>[-wc]` (smoke `sb1-smoke-<gpu>-<shape>[-wc]`), manifests, journals, checkpoints, capacity/parity records, resource samples, and gate/smoke/autotune summaries.

## Limitations, skips, and excluded options

- Parts 2–5 are pending: no supervision tree, Brief/Result schemas, narrowed Bulkhead manifests, artifacts, Decision Ledger, verifier, topology, task suite, matrix, MAST/MARBLE adapters, router, or report. The CPU gate's actors are scripted; the smoke and autotune teams make one probe call per role and grade nothing.
- `pinned` affinity ends each agent's pin after its call in part 1 (agent-lifetime pins would idle slots while long-lived actors wait); per-episode pinning arrives with part 3/4 worker episodes. The cache-affinity cohort is therefore per-call in part 1.
- The accepted-message idempotency index grows with the number of accepted messages (about 10,000 entries in the gate); queues, pending messages, and held sends are bounded. The traced heap peak is recorded as evidence.
- Heap tracing slows the kernel gate (51.8 s for the whole traced gate on this host, against about 24 s for the untraced 10,000-message flow and its replay); the notebook test runs the gate untraced and the kernel tests run a traced 2,000-message flow.
- The effect audit refuses effects only on the replay thread; it is a process audit hook installed on first replay.
- Unrelated pre-existing dirty paths were preserved and not staged: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (saved outputs; it alone fails `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs` in the working tree), and `tmp-windows.ps1` (untracked).
- Excluded by the plan: no AutoGen/LangGraph/CrewAI/MARBLE/MAST runtime dependency, no C++ actor core, no cross-agent KV transport, no asynchronous lead, no debate, no A2A server.

## Next phase: part 2

- **Setup:** read [part 2](02-supervision-briefs-and-security.md), this Handoff, `pyproject.toml`, and `git status --short --branch --untracked-files=all`; preserve the unrelated paths above; work on `main`.
- **First test/cell:** `tests/test_switchboard_supervision.py` (with `test_switchboard_briefs.py`, `test_switchboard_security.py`, `test_switchboard_budgets.py`, `test_switchboard_workers.py`, and the extended `test_switchboard_replay.py`) and `switchboard-supervision-gate`, inserted right after `switchboard-kernel-gate` and followed by `switchboard-brief-gate` and `switchboard-replay-gate`; `switchboard-supervision-smoke` goes after `switchboard-kernel-smoke` and before `switchboard-autotune`. Supervision builds on the kernel's cancellation, budgets, terminal acknowledgements, and `ModelPort`.
- **Acceptance gate:** part 2's phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; then the implementation commit, a separate pre-GPU Handoff commit, `git push origin main`, and `git ls-remote` verification. A red check or failed publication blocks delivery. GPU review stays independent; add no post-GPU Handoff or agent-owned GPU fix cycle.
