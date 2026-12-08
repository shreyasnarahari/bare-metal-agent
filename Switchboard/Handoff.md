# Switchboard Handoff

## Status

`publication_pending`. The status after remote SHA verification is `pushed_acceptance_pending`. [Part 3](03-orchestrator-artifacts-ledger-verifier.md) is implemented. No live T4 or L4 run has been performed for Switchboard. The CPU results below establish the control flow and replay contract. The user's independent GPU review is pending. The worker contract is described in the [Part 2 plan](02-supervision-briefs-and-security.md).

| Record | Value |
| --- | --- |
| Base and previous Handoff | `5f52fca19dbfee36a0e89ce21f54f3da5fdd3327` |
| Part 3 implementation | `78053786a912ff30f0ce1ea4355b71499b184785` |
| Verified implementation tree | `5031ddaa631757fa6a60b88dbcc543c7098861cf` |
| Part 3 Handoff | `git log -1 -- Switchboard/Handoff.md` |
| Branch and remote | `main` and `origin` |
| Remote repository | [bare-metal-agent](https://github.com/shreyasnarahari/bare-metal-agent) |
| Written UTC | `2026-12-08T19:27:34Z` |
| Publication check | `git ls-remote origin refs/heads/main` must match the local Handoff commit |

## Interfaces and invariants

- `LeadPlanner`, `WorkerPool`, and `VerifierActor` use the existing actor kernel. The lead may order reviewed inputs or refine preapproved Briefs through a tool-free structured turn. Leaves pass the supervised preflight before commitment. Physical leaf concurrency follows the fitted episode executor and model-slot limits. A bounded control executor lets lead and verifier calls reach the same aging slot queue even when leaf episode threads are occupied.
- `TeamArtifactStore` stores canonical JSON in Tidemark with a `blob://sha256:` handle. The worker Result, receipt, and verified delivery bind the digest and byte count. Grants bind custody to a worker, Brief, readers, trust, and evidence hashes. Verifier grants precede the check. Lead grants follow acceptance. The bounded I/O queue mirrors objects before the catalog and publishes the durable team journal prefix last.
- `DecisionLedger` uses immutable, versioned snapshots. Only the lead commits or supersedes proposals. The Brief binds selected decision IDs to a snapshot hash. The verifier surfaces relevant changes as `stale_ledger`, with affected keys and versions. Pending proposals remain visible in the final merge record.
- `Verifier` checks identity, closed schema, reviewed predicates and independent evidence, ledger bindings, trust, security, and budgets. A declared judge runs last through the recorded model port with verdict repairs disabled. Only the exact structured pass verdict authorizes delivery. Verdicts and accepted projections survive checkpoint and read-only replay. The verifier preserves worker taint.
- New sources are `src/switchboard/{artifacts,ledger,verifier,orchestrator,context}.py` and `src/switchboard/eval/{conflicts,orchestrator_gate}.py`. The journal, checkpoint, runtime, worker, replay, and tuning paths connect the new topology to the prior protocol. The user-facing changes are `notebooks/07_switchboard.ipynb` and `README.md`. Reviewed controls are in `evaluation/data/switchboard_conflicts_v1.jsonl` and `tests/fixtures/switchboard/`.
- The orchestrator opts into artifact, ledger, and verifier version 1. Team manifest, journal, message, checkpoint, Brief, Result, and receipt version 1 encodings remain readable. Artifact metadata is optional on the legacy Result contract and required by orchestration verification for artifact returns.

## Changed paths

- `README.md`
- `evaluation/data/switchboard_conflicts_v1.jsonl`
- `notebooks/07_switchboard.ipynb`
- `src/switchboard/artifacts.py`
- `src/switchboard/briefs.py`
- `src/switchboard/budgets.py`
- `src/switchboard/checkpoint.py`
- `src/switchboard/context.py`
- `src/switchboard/eval/conflicts.py`
- `src/switchboard/eval/orchestrator_gate.py`
- `src/switchboard/eval/tuning.py`
- `src/switchboard/journal.py`
- `src/switchboard/kernel.py`
- `src/switchboard/ledger.py`
- `src/switchboard/manifest.py`
- `src/switchboard/orchestrator.py`
- `src/switchboard/replay.py`
- `src/switchboard/runtime.py`
- `src/switchboard/schema.py`
- `src/switchboard/types.py`
- `src/switchboard/verifier.py`
- `src/switchboard/workers.py`
- `tests/fixtures/switchboard/orchestrator/fanout.json`
- `tests/fixtures/switchboard/verifier/cases.json`
- `tests/test_notebook_07.py`
- `tests/test_switchboard_artifacts.py`
- `tests/test_switchboard_conflicts.py`
- `tests/test_switchboard_context.py`
- `tests/test_switchboard_ledger.py`
- `tests/test_switchboard_manifest.py`
- `tests/test_switchboard_messages.py`
- `tests/test_switchboard_orchestrator.py`
- `tests/test_switchboard_verifier.py`

## Final-tree CPU verification

The clean verification checkout used the repository's Python 3.13 virtual environment with `PYTHONPATH=src` to resolve the editable installation to that checkout.

```bash
export PYTHONPATH=src
.venv/bin/python -m pytest tests/test_switchboard_artifacts.py tests/test_switchboard_ledger.py \
  tests/test_switchboard_verifier.py tests/test_switchboard_orchestrator.py tests/test_switchboard_context.py \
  tests/test_switchboard_conflicts.py tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- Phase tests and all notebook CPU gates reported 31 passed, 0 skipped, and 0 failed in 75.50 s.
- The full suite reported 3,496 passed, 65 skipped, and 0 failed in 1,232.07 s. The skips cover 13 AgentDojo cases, 27 opt-in Bulkhead integration cases, 14 cases requiring a delegated cgroup parent, four cases requiring proven bubblewrap namespaces, three BFCL cases, one τ²-bench case, and three pinned-upstream Waypoint cases.
- Compile and whitespace checks passed.
- The 12-input scripted fan-out verified all 12 artifacts and reached two simultaneous worker generations on a two-slot CPU control. The one-slot case observed peak overlap of one. The controls recorded lead and verifier leases, independent worker evidence, and zero replay writes, network calls, or processes.
- The scripted verifier caught 7 of 7 planted invalid outputs, with 0 false rejections among 1 planted valid output. Three separately classified cases exercise setup failure or infrastructure. All five conflict IDs were observed and missed with the ledger off, then observed as prevented with the ledger on. These are scripted controls.
- Tests cut the journal at artifact, grant, verification, and merge boundaries and recover the same semantic record from durable evidence without another model call. Phase tests cover the unsupported sandbox. Fake notebook tests cover fit, mirroring, and one-slot live wiring. The original checkout's unrelated edits to `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb`, and `tmp-windows.ps1` were excluded from the verification tree and preserved.

## Fresh T4 and L4 notebook order

Run [the Switchboard notebook](../notebooks/07_switchboard.ipynb) top to bottom on separate fresh T4 and L4 sessions pinned to the remotely verified Handoff commit.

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
15. `switchboard-orchestrator-gate`
16. `switchboard-ledger-gate`
17. `switchboard-live-notes`
18. `switchboard-capacity-probe`
19. `switchboard-tokenizer-probe`
20. `switchboard-kernel-smoke`
21. `switchboard-supervision-smoke`
22. `switchboard-orchestrator-smoke`
23. `switchboard-ledger-smoke`
24. `switchboard-autotune`
25. `steadyhand-server-stop`
26. `cleanup`

Supply only the `HF_TOKEN` and `LOCAL_KEY` secret names through Colab Secrets or the protected Drive secrets file. The model is Qwen3-8B Q4_K_M from `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, using `QWEN3_PROFILE` and llama.cpp `b5401`. Confirm local/server tokenizer and template parity before reading token measurements.

Set `SWITCHBOARD_PHASE=qwen3/wide` for 16K or `qwen3/tall` for 32K per slot. The starting wide candidates are T4 2×16K and L4 4×16K. The probe selects an actual fit and records `total_context = per_slot_context * total_slots` alongside the model, KV, cache, batch, threads, slots, worker count and scheduler settings. OOM reduces slots first and an impossible fit records `did_not_fit`. Keep `SWITCHBOARD_AFFINITY=pinned` and `work_conserving` in separate runs. Autotune compares replay-clean correct workloads with lead, worker and verifier calls, then freezes the winner including the measured control-slot policy.

## Independent GPU acceptance

1. Verify the Handoff SHA, capability and fit records, GGUF SHA, and tokenizer/template parity. Retain the fitted shape and admission policy.
2. Inspect the twelve worker intervals, slot IDs, queue delays, lead/verifier waits, model-ready and CPU-ready windows, and the verified artifact and grant records. Use actual overlapping intervals to determine whether workers ran concurrently. There is no scored speedup claim.
3. Inspect deterministic checks and the recorded judge requests and responses. Confirm failed, stale, ambiguous, or unavailable verdicts stay out of the merge. Compare observed server cache fields with rendered frozen-prefix bytes and tokens. Cache fields or a common prefix alone leave cross-agent KV reuse unconfirmed.
4. Keep all five paired ledger runs, independent positive and negative controls, and raw IDs for each conflict category. Inspect any missed or false conflict and any setup or infrastructure exclusion.
5. Review the autotune candidates, fit exclusions, whole-phase time, correct tasks/minute and frozen serving settings. Keep the two affinity settings separate.
6. Disconnect during a smoke and reopen with an empty local run directory. Verify the durable prefix, restore missing local files from Drive, resume from the sealed checkpoint or terminal journal, and confirm the replay-effect counters are zero. Run the server stop and cleanup cells after the mirror is durable.

Use `sb3-orchestrator-<gpu>-<shape>[-wc]` and `sb3-ledger-<gpu>-<shape>[-wc]`. Local paths are `/content/switchboard/orchestrator-smoke/<id>/` and `/content/switchboard/ledger-smoke/<id>/<off|on>/<task>/`. Drive mirrors are under `MyDrive/toolsmith/records/<gpu>/switchboard/` with the same subpaths. Keep the run manifests, `team.jsonl`, `model_calls.jsonl`, checkpoints, worker receipts and child journals, `team_artifacts/`, capacity/parity records, resource samples, and smoke and autotune summaries. A finished run can be loaded with `restore_team_run(local_team, drive_team)` and `replay_team(local_team, orchestrator_registry())`. `verify_mirror(local_team, drive_team)` checks the retained files. The notebook takes the live resume path for a nonterminal restored run.

## Next phase

Read [Part 4](04-five-topologies-and-task-suite.md) and inspect Git status on the remotely verified Handoff commit. Use the existing virtual environment with `PYTHONPATH=src`. Start with `tests/test_switchboard_topologies.py` and add `switchboard-topology-gate` followed by `switchboard-suite-gate` immediately after `switchboard-ledger-gate`. Its CPU acceptance runs all five topology adapters on shared bounded fixtures with equal team caps and independent oracles, validates the 40-task suite, bridges the records to Plumbline, and replays with zero effects. GPU review for Parts 1–3 can proceed independently.
