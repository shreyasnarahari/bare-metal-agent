# Switchboard Handoff

## Status

`pushed_acceptance_pending`. [Part 2](02-supervision-briefs-and-security.md) is the current implementation. The previous Handoff contains Part 1's independent CPU and benchmark-control evidence. Fresh T4 and L4 acceptance results are pending for both parts. Part 3 can begin after publication verification.

| Record | Value |
| --- | --- |
| Base and previous Handoff | `03bf3a5a5617cf8a60f11d164ae8e4ffb80939ed` |
| Part 2 implementation | `d0c9e6102ded8cd291145f29c27e1cf86a29134e` |
| Verified implementation tree | `ce77efe5a10785c1289e07cccc365e27679cd730` |
| Part 2 Handoff | `git log -1 -- Switchboard/Handoff.md` |
| Branch and remote | `main` and `origin` |
| Remote repository | [bare-metal-agent](https://github.com/shreyasnarahari/bare-metal-agent) |
| Written UTC | `2026-12-08T15:01:00Z` |
| Published SHA verification | `git ls-remote origin refs/heads/main` must match the local Handoff commit |

## Delivered interfaces

- `Brief`, `Result` and `BriefCompiler` use version 1 closed wire schemas. The parent catalog fixes the allowed tool enum and the policy and grammar hashes. The bounded `schema_json` field undergoes strict JSON validation and Toolsmith compilation after envelope validation. Workers return bounded JSON or an artifact handle checked by a host-provided resolver.
- `preflight` and `narrow_registry` apply Bulkhead's `task_widenings`, preserve verification dependencies and selected tool metadata, and keep the parent registry intact. A reviewed backend must prove the required tier before external capabilities enter a worker. The child starts with its input taint and routes tool calls through Steadyhand's authorization. Model-authored approval grants and executable postconditions are outside the wire schema.
- `AgentBudget`, `TeamLimits`, and `TeamBudget` enforce ceilings before model or tool work. Each physical generation and repair gets a reservation for the rendered prompt plus its completion allowance. Lead, worker and verifier calls use the same runtime slots and team meter. Worker tool invocations, returned artifact bytes, fan-out, ordinary queue count and bytes, and monotonic deadlines are bounded. The existing bounded kernel control lane retains its cancellation reserve.
- `SupervisionPolicy`, `CancellationTree` and `WorkerRunner.prepare_retry` expose parent-owned refinement and reassignment under the same privilege. A possible effect prevents an automatic retry. Infrastructure recovery uses a fresh permitted attempt. Active attempts receive a cancellation signal and release resources at their Steadyhand, transport or sandbox boundaries.
- `SteadyhandWorker`, `WorkerRunner` and `ActorContext.propose_brief` connect the actor kernel to constrained Toolsmith generation and the single Steadyhand claim path. Each child has its own starting store, prefix-stable context, registry and task policy. The team journal pins the receipt, child manifest and journal hashes. Worker intents are fsynced before dispatch. Recovery uses completed receipts or records a typed interruption from the durable prefix. Ordinary replay has no live child, model, tool, network, persistent-memory or artifact operation.
- Version 1 team manifests, message envelopes, checkpoints and team journals retain their legacy encodings. Supervised runs opt in through `security.switchboard_worker` and version 1 worker receipts. Toolsmith accepts an internal final schema and a generation admission callback. Steadyhand and the shared runtime add opt-in forwarding and interruptible admission. Default callers keep the existing API and golden records.

## Changed implementation paths

- New Switchboard modules under `src/switchboard/` include `briefs.py`, `schema.py`, `security.py`, `budgets.py`, `supervision.py`, `workers.py`, `recovery.py`, `eval/supervision_gate.py`.
- Switchboard integration updates `journal.py`, `kernel.py`, `messages.py`, `replay.py`, `runtime.py`, and `types.py`.
- Shared generation and slot admission updates `src/toolsmith/api.py`, `src/toolsmith/grammar.py`, `src/toolsmith/backends/llama_cpp.py`, `src/steadyhand/client.py`, `src/tidemark/scheduler.py`, `src/waypoint/runtime.py`, and `src/plumbline/runtime.py`.
- Tests include `tests/test_switchboard_{briefs,security,budgets,supervision,workers,replay}.py` and `tests/test_notebook_07.py`. Test fixtures are constructed per run so crash prefixes, tamper tests and checksums reflect the current implementation.
- User entry points are `notebooks/07_switchboard.ipynb`, `README.md` and this Handoff. No new Python dependency is required.

## Final-tree CPU verification

The test checkout used the adjacent repository's Python 3.13.16 virtual environment with `PYTHONPATH=src` so its editable installation resolved to the test checkout.

```bash
export PYTHONPATH=src
.venv/bin/python -m pytest tests/test_switchboard_briefs.py tests/test_switchboard_security.py   tests/test_switchboard_budgets.py tests/test_switchboard_supervision.py tests/test_switchboard_workers.py   tests/test_switchboard_replay.py tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- The Part 2 phase and notebook tests reported 50 passed, 0 skipped and 0 failed in 60.30 s.
- The full regression suite reported 3,483 passed, 65 skipped and 0 failed in 1,179.66 s. The skips were 13 pinned AgentDojo tests, 27 opt-in Bulkhead integration tests, 14 tests that also need a delegated cgroup parent, four tests that require proven bubblewrap namespaces, three BFCL tests, one τ²-bench test and three Waypoint pinned-upstream tests.
- Compile and whitespace checks passed. A separate admission check confirmed that a queued worker reached its wall deadline with zero model requests. A sandbox preflight check refused an external capability before work when no proven backend was available.
- The notebook tests execute the existing-component and 50-agent/10,000-message gates, exercise mid-call process kills for model and tool work, and validate Brief schemas and policy ceilings. A killed model call produces `infrastructure`. A killed call with a possible tool effect produces `unknown_effects`. No killed call is repeated. The fixture runs close their claims and slots.
- The replay gate checks canonical semantic journal records across the recorded worker and checkpoint boundaries after restoring a verified mirror. Resume markers and their journal-position fields are normalized for cross-run equality. Ordinary replay checks the exact semantic hash for the resulting run. The fake-backed live smoke checks that a cancelled worker releases its lease and claim and that a fresh local restore does not regenerate.
- The clean verification checkout excludes the original checkout's unrelated changes to `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb`, and `tmp-windows.ps1`. The saved output in the original Bulkhead notebook was a known Part 1 working-tree failure. Those paths remain user-owned. The short scripted runs give control-plane evidence only.

## Fresh T4 and L4 notebook order

Run `notebooks/07_switchboard.ipynb` from the top on separate fresh sessions pinned to the verified Handoff commit.

1. `introduction`
2. `environment`
3. `drive-and-secrets`
4. `install-project`
5. `hardware`
6. `switchboard-plan`
7. `switchboard-runtime-notes`
8. `switchboard-settings`
9. `steadyhand-runtime`
10. `switchboard-cpu-gate`
11. `switchboard-kernel-gate`
12. `switchboard-supervision-gate`
13. `switchboard-brief-gate`
14. `switchboard-replay-gate`
15. `switchboard-live-notes`
16. `switchboard-capacity-probe`
17. `switchboard-tokenizer-probe`
18. `switchboard-kernel-smoke`
19. `switchboard-supervision-smoke`
20. `switchboard-autotune`
21. `steadyhand-server-stop`
22. `cleanup`

Use only the `HF_TOKEN` and `LOCAL_KEY` secret names in Colab Secrets or the protected Drive secrets file. The model is Qwen3-8B Q4_K_M from `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, with `QWEN3_PROFILE` and llama.cpp `b5401`. Confirm the tokenizer and template parity record before using any token measurement.

Use `SWITCHBOARD_PHASE=qwen3/wide` for 16K per slot or `qwen3/tall` for 32K. The starting wide candidates are T4 2×16K and L4 4×16K. The probe selects an actual fit from detected VRAM, vCPUs, RAM, disk and model data. Confirm `total_context = per_slot_context * total_slots` and that OOM reduces slots first. An impossible fit is `did_not_fit`. Keep `SWITCHBOARD_AFFINITY=pinned` and `work_conserving` in separate runs. The unscored autotune freezes the detected model, KV, slot, batch, thread, worker, scheduler and prefetch settings before later scored cells.

## Independent GPU acceptance and durable evidence

1. Confirm the remote Handoff SHA and the capacity and parity records. Keep the GGUF, llama.cpp and fitted serving configuration pinned for the review.
2. Check the Brief gate and worker manifest for the allowed tool catalog, grammar and policy hashes, verify dependencies, required sandbox tier, and the use of the declared tools. A read-only child uses the registered `get_order` control.
3. Inspect the supervised smoke's cancellation result, late-result flag, remaining leases, child claims, and exact replay. The smoke exercises the actual model transport through a bounded request. Its evidence is unscored.
4. Check effect and retry decisions. An interrupted call with a possible effect has an `unknown_effects` outcome and cannot authorize retry. Exhausted infrastructure retries are outside the agent success denominator.
5. Disconnect during a worker call and restore the last durable record. Check that completed replies and receipts are served from the recording. A torn or interrupted attempt is classified from its durable intent before the parent can choose another attempt.
6. Retain `sb2-supervision-<gpu>-<shape>[-wc]`, the manifest, team and child journals, attempt/receipt records, checkpoints, resources, capacity/parity, replay and smoke summaries. Keep T4 and L4 material separate. Drain the mirror and run the final two cleanup cells.

Local smoke runs live under `/content/switchboard/supervision-smoke/<run_id>/`. The Drive mirror is `MyDrive/toolsmith/records/<gpu>/switchboard/supervision-smoke/<run_id>/`. A fresh local run restores from the Drive copy before opening the local journal. For manual restore, call `restore_team_run(local_dir, drive_dir)` and `replay_team(local_dir, supervision_registry())`. Compare `verify_mirror(local_dir, drive_dir)` before treating the Drive copy as durable. Local evidence includes `team.jsonl`, `checkpoints/`, optional `model_calls.jsonl`, and per-episode files under `workers/` and `control_calls/`.

## Limits and next phase

The CPU crash controls kill a test-owned process blocked at a dispatch boundary. Live cancellation waits for the bounded transport or sandbox boundary. Reviewed in-process handlers execute synchronously to avoid daemon work surviving the attempt. Part 2 records the result and its evidence for verification. Part 3 owns artifact storage, the Decision Ledger, deterministic postcondition verification and the orchestrator's retry choices.

Read [Part 3](03-orchestrator-artifacts-ledger-verifier.md), this Handoff and the current Git status. Start with `tests/test_switchboard_artifacts.py` and `tests/test_switchboard_ledger.py`, then add `switchboard-orchestrator-gate` followed by `switchboard-ledger-gate` immediately after `switchboard-replay-gate`. The Part 3 acceptance gate includes content-addressed artifact privileges, a versioned ledger, deterministic postconditions before a judge, replayable orchestration and exact phase, full-suite, notebook, compile and diff checks before its separate implementation and pre-GPU Handoff commits.
