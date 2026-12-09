# Switchboard Handoff

## Status

`pushed_acceptance_pending` after the remote SHA check. [Part 4](04-five-topologies-and-task-suite.md) is implemented. No live Switchboard GPU run has been performed. T4 and L4 acceptance is independent user work. The earlier contracts are in the [Part 2 supervision plan](02-supervision-briefs-and-security.md) and the [Part 3 orchestration plan](03-orchestrator-artifacts-ledger-verifier.md).

| Record | Value |
| --- | --- |
| Base and previous Handoff | `3316c1b598b4765b2379121fffdf954842e35b78` |
| Tidemark prerequisite | `8e843d0767f7d845aa47de10d1b870182b811654` |
| Part 4 implementation | `c76810d9bd659c4296f38f10818151d3a6d51be6` |
| Verified implementation tree | `5c2a664bc0072c4f5ef18296781465e3c191ee73` |
| Part 4 Handoff | `git log -1 -- Switchboard/Handoff.md` |
| Branch and remote | `main` and `origin` |
| Remote repository | [bare-metal-agent](https://github.com/shreyasnarahari/bare-metal-agent) |
| Written UTC | `2026-12-09T06:15:54Z` |
| Remote check | `git ls-remote origin refs/heads/main` must match the local Handoff commit |

## Interfaces and evidence

- The common adapter contract is `TopologyAdapter.run(TeamRequest) -> TeamResult`. `sas` calls the existing Waypoint planner, monitored graph, repairs, and finalizer. Its opt-in executor seam adds tool admission to the usual execution path. Legacy Waypoint modes and source data keep their existing encodings.
- `sas_roles` carries one PrefixStable session through lead, worker, and verifier transitions. The centralized adapter delegates through the Part 3 worker/verifier mailbox. The fixed pipeline passes reviewed Briefs through the same verified mailbox in serial stage order. Ensemble workers each start from the same fresh mock-store snapshot. Selection reads their output and final state and uses an exact majority or independent evidence for a tie. The selected worker's effects are already present in its own snapshot.
- `BudgetedModelBroker` shares physical model and tool ceilings across the run. It charges rendered prompt tokens, reserves generation tokens before dispatch, leases the actual slot, and records role, request, response and native usage. The declared token ladder is 8,192, 16,384, 32,768 and 65,536, with bounded tool and wall allowances. The queue carries earlier attempt spending into any permitted infrastructure retry.
- The index pins 36 source tasks to their existing source, snapshot and review identities. Four reviewed mock-store fixtures add parallel aggregation, a sequential itinerary constraint chain, a tool cross-check, and a mixed join. The five conflict tasks have a separate grid. Source tasks keep their eight uncertainty clusters and have one reviewed reporting family each.
- The WAL queue takes a local runner lock, hashes its transitions, and commits evidence-linked records after replay and independent state-oracle checks. Incomplete possible-effect intents close as `unknown_effects`. Drive checkpoints copy a SQLite backup and evidence files and publish their hash manifest last. Final-state snapshots and child journals stay in the normal run directories outside the repository.
- Switchboard-owned version 1 grid, broker, queue and episode records bridge to generic Plumbline rows. The bridge pairs exact suite/task/condition/trial/seed fields and checks model, serving shape, starting snapshot, tool catalog and equal caps. It uses Plumbline's real estimators and reliability functions. The notebook control report lists fixture outcomes and replay evidence. Scored estimates are owned by Part 5.

## Changed paths

- `README.md`
- `notebooks/07_switchboard.ipynb`
- `src/switchboard/__init__.py`
- `src/switchboard/broker.py`
- `src/switchboard/budgets.py`
- `src/switchboard/eval/grid.py`
- `src/switchboard/eval/metrics.py`
- `src/switchboard/eval/plumbline.py`
- `src/switchboard/eval/queue.py`
- `src/switchboard/eval/records.py`
- `src/switchboard/eval/runner.py`
- `src/switchboard/eval/topology_gate.py`
- `src/switchboard/eval/tuning.py`
- `src/switchboard/tasks.py`
- `src/switchboard/topologies/__init__.py`
- `src/switchboard/topologies/base.py`
- `src/switchboard/topologies/ensemble.py`
- `src/switchboard/topologies/orchestrator.py`
- `src/switchboard/topologies/pipeline.py`
- `src/switchboard/topologies/sas.py`
- `src/switchboard/topologies/sas_roles.py`
- `src/switchboard/types.py`
- `src/switchboard/workers.py`
- `src/waypoint/execution.py`
- `src/waypoint/modes.py`
- `tests/fixtures/switchboard/topologies/control.json`
- `tests/test_notebook_07.py`
- `tests/test_switchboard_broker.py`
- `tests/test_switchboard_eval_runner.py`
- `tests/test_switchboard_messages.py`
- `tests/test_switchboard_metrics.py`
- `tests/test_switchboard_tasks.py`
- `tests/test_switchboard_topologies.py`
- `evaluation/data/switchboard_tasks_v1/` contains the index, forty task documents, and four snapshot manifests.
- `evaluation/data/switchboard_fixtures_v1/` contains the source rows, fixture index, and four store fixtures.
- The separate prerequisite changes `notebooks/04_tidemark.ipynb` and `tests/test_notebook_04.py`.
- `git diff-tree --no-commit-id --name-only -r c76810d9bd659c4296f38f10818151d3a6d51be6` lists every implementation path.

## Final-tree CPU verification

The isolated checkout used the repository's Python 3.13 virtualenv with `PYTHONPATH=src` to resolve the editable installation to the verified tree. The full run used localhost socket access for the existing integration probes.

```bash
export PYTHONPATH=src
.venv/bin/python -m pytest tests/test_switchboard_topologies.py tests/test_switchboard_tasks.py \
  tests/test_switchboard_broker.py tests/test_switchboard_eval_runner.py tests/test_switchboard_metrics.py \
  tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- Part 4 and all notebook CPU gates reported 32 passed, 0 skipped, and 0 failed in 95.69 s.
- The full suite reported 3,509 passed, 65 skipped, and 0 failed in 1,227.82 s. Skipped cases cover AgentDojo, opt-in Bulkhead integration and delegated cgroups, unproven bubblewrap namespaces, BFCL, τ²-bench, and pinned-upstream Waypoint cases.
- Compile and whitespace checks passed. The separate Tidemark prerequisite fixes the autotune cache key when a different serving shape wins. A forced alternate winner now confirms its saved grid on rerun.
- All five adapters completed the same scripted fixture at one cap. Tests checked per-role usage, one-session role transitions, fixed stages, independent ensemble stores, a forced SAS tool-cap stop, queue backup/restore, exact evidence tamper diagnostics, and replay with zero model calls. The mutable ensemble control recorded three independent mock-store changes and selected one stored snapshot.
- The suite gate checked 40 main IDs, five conflict IDs, 32 executable fresh-store reference and null controls, and the unsupported sandbox cells. The hand-computed pass^k control uses planted rows. Notebook fakes exercised the live control, report, restore, and all-five autotune workload.
- The isolated tree excludes the original checkout's unrelated working changes in `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb`, and `tmp-windows.ps1`. Bulkhead's environment-gated sandbox cases remain unsupported under this fit.

## Fresh T4 and L4 notebook order

After remote SHA verification, run [the Switchboard notebook](../notebooks/07_switchboard.ipynb) top to bottom on separate fresh T4 and L4 sessions pinned to the Handoff SHA.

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
17. `switchboard-topology-gate`
18. `switchboard-suite-gate`
19. `switchboard-live-notes`
20. `switchboard-capacity-probe`
21. `switchboard-tokenizer-probe`
22. `switchboard-kernel-smoke`
23. `switchboard-supervision-smoke`
24. `switchboard-orchestrator-smoke`
25. `switchboard-ledger-smoke`
26. `switchboard-topology-smoke`
27. `switchboard-topology-report`
28. `switchboard-autotune`
29. `steadyhand-server-stop`
30. `cleanup`

Use the `HF_TOKEN` and `LOCAL_KEY` secret names in Colab Secrets or the protected Drive secrets file. The model is Qwen3-8B Q4_K_M from `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, with `QWEN3_PROFILE` and llama.cpp `b5401`. Record tokenizer/template parity before reading token results.

Select `SWITCHBOARD_PHASE=qwen3/wide` for 16K per slot or `qwen3/tall` for 32K. T4 2×16K and L4 4×16K are starting candidates. Review actual model/KV, batch, thread, worker and slot fit. The probe enforces `total_context = per_slot_context * total_slots`, sheds slots before context, and records impossible shapes as `did_not_fit`. Keep `pinned` and `work_conserving` separate. The topology smoke uses a declared warm cache condition and the fitted runtime. Autotune measures bounded five-topology blocks and then freezes the selected runtime before later scored work.

## T4 and L4 acceptance checklist

1. Review model, tokenizer, serving fit, and equal-cap declarations. Inspect the grid's actual seed, tools, snapshot roles and model SHA for each of the five smoke units.
2. Check the 40 reviewed task identities, five conflict IDs, reference/null controls, source and snapshot hashes, and unsupported cells in `suite-gate.json`.
3. Inspect the separate Waypoint, role-session, centralized, pipeline and ensemble journals. Confirm one shared context for `sas_roles`, separate workers where declared, leased slots, and independent candidate snapshots. Compare context hashes and raw backend cache fields. The smoke does not establish cross-agent cache reuse.
4. Review control outcomes in `control-report.md` and the recorded autotune candidates, ready windows, correct throughput, and frozen shape. Retain any partial, unsupported or infrastructure row.
5. Disconnect after a checkpoint and reopen on a fresh session. Reload verified Drive records and replay the completed units with no model or tool effects. An unfinished local attempt uses its recorded prefix. If local SSD state is lost, the latest verified Drive checkpoint determines the recovery point.
6. Keep the queue backup and manifest, artifact and child journals, runtime samples, notebook summaries and control report. Run the stop and cleanup cells after the mirror checks.

Suggested run IDs are `sb4-topologies-<gpu>-<shape>[-wc]`. Records live locally under `/content/switchboard/topology-smoke/<id>/` and on Drive under `MyDrive/toolsmith/records/<gpu>/switchboard/topology-smoke/<id>/`. Use `TopologyRunner.restore(local_root, drive_root)` to recover into an empty local root. Reconstruct the same grid and frozen runtime through the notebook and call `runner.replay()` to verify the backup, child evidence, and state-oracle hashes without live work. The notebook opens the queue for an unfinished run and reuses sealed units. This phase excludes the scored matrix, MAST/MARBLE, router fitting, and optional heterogeneous profiles.

## Next phase

Read [Part 5](05-matrix-mast-marble-router-and-report.md) and check Git status on the verified Handoff SHA. Use the same virtualenv with `PYTHONPATH=src`. Start with `tests/test_switchboard_matrix.py` and add `switchboard-eval-gate` immediately after `switchboard-suite-gate`, followed by the public, router and power-plan gates. Matrix acceptance begins with the powered, paired, frozen declarations and durable unit replay. The later public environment probes and held-out router checks use the versioned records, retaining unsupported cells and review evidence. Independent GPU review for the earlier parts can proceed separately.
