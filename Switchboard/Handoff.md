# Switchboard Handoff

## Status

`pushed_acceptance_pending` after the remote SHA check. [Part 5](05-matrix-mast-marble-router-and-report.md) is implemented, so all five parts are implemented on CPU. No live Switchboard GPU run has been performed and no live result is claimed. T4 and L4 acceptance is independent user work. The earlier contracts are in the [Part 4 topology plan](04-five-topologies-and-task-suite.md) and the [Part 2 supervision plan](02-supervision-briefs-and-security.md).

| Record | Value |
| --- | --- |
| Base and previous Handoff | `99816f0613bd5eb2fe48b6e6dc5d716b1e639bad` |
| Part 5 implementation | `48787d1f6237e5b0fa93df3cb863832232e6b3ef` |
| Verified implementation tree | `9a5650ad13fd2fa5082b43c7cde38675257737d5` |
| Part 5 Handoff | `git log -1 -- Switchboard/Handoff.md` |
| Branch and remote | `main` and `origin` |
| Remote repository | [bare-metal-agent](https://github.com/shreyasnarahari/bare-metal-agent) |
| Written UTC | `2026-12-09T12:48:26Z` |
| Remote check | `git ls-remote origin refs/heads/main` must match the local Handoff commit |

## Decisions that need your review before the MARBLE cells

These came out of fetching and hash-checking every pinned file on 2026-12-09. Every pin in the plan matched. Three facts differ from the plan's assumptions, and each one defaults to the conservative path.

1. **The pinned MARBLE evaluator does not parse.** At commit `8892e9cf…`, `marble/evaluator/evaluator.py` has a misplaced `except`/`else` in `parse_research_ratings`. Importing the Engine raises `SyntaxError`, so every MARBLE unit records `unsupported` by default. The driver carries one opt-in shim, `evaluator_parse_research_ratings_syntax_v1`. It re-indents only that block: the `try` moves inside the `if`. It applies only when the file, the replaced block and the patched file all match their pinned SHA-256s. It is off (`approved: false` in `evaluation/locks/switchboard.json`). To use it, set `SWITCHBOARD_MARBLE_SHIMS=evaluator_parse_research_ratings_syntax_v1` after reviewing it. Switchboard recomputes every verdict from the raw judge replies, so the shim does not change any recomputed score.
2. **litellm 1.52.1 is no longer published.** PyPI has no litellm release between 1.14.5 and 1.53.0. The lock pins `litellm==1.53.1`, the lowest available release satisfying MARBLE's `^1.52.1`, with its wheel SHA-256 `7a0b480c…`. The probe accepts only that version.
3. **Three of the 19 MAST human traces are quarantined.** The AppWorld traces (`0`, `5` and `11`) match the generic `token=`/`password=` assignment pattern. They are probably AppWorld's mock credentials, but they are quarantined and never sent to the judge, so human calibration covers 16 traces. Trace `18` has two missing (NaN) votes. They are recorded as missing; both of its majorities are still decided by the two votes present.

## Interfaces and evidence

- `switchboard.eval.matrix` declares the 40-task × five-topology × K=4 grid (800 planned units) and the separate five-task ledger off/on × K=4 ablation (40 planned units). A scope is `full_matrix` only with all 40 tasks and K=4. Any other scope is a `declared_subset`. A scored (`live`) grid needs the user's approved hypothetical power plan naming that exact scope. `require_frozen` refuses another plan, control slot, runtime record or policy. `matrix_summary` reads committed, replay-verified records only. It reports Plumbline estimators through the part 4 bridge, topology × family pass^k with raw denominators, every excluded id by reason, pending ids, and correct tasks per minute from whole-phase wall time. That value is null after a resume. `ledger_summary` pools per-trial oracle counts by mode. `budget_summary` keeps one segment per cap.
- `switchboard.eval.mast` fixes the 14 canonical MAST modes by name (`MAST_ADAPTER_VERSION = 1`). `evaluation/data/switchboard_mast_map_v1.json` maps each human-round label by reviewed definition text and pins its full-text SHA-256. Rounds have 18, 17, 17 and 14 labels. Four Round 1 labels and three Round 2/3 labels have no canonical counterpart and stay listed. The judge notebook numbers the two verification modes the other way round from `definitions.txt`. Labels are found by text hash within their own round, never by position, and rounds are never pooled. `LocalMastJudge` chunks traces without truncation and marks an event that cannot fit as `did_not_fit`. It sends the pinned definitions and no example file by default through the recording broker on judge slots, with a closed schema. Each positive needs a reference that exists in the chunk. Malformed, missing or ambiguous output is `judge_invalid`, never `no`. `agreement` reports per-mode and per-category agreement, exact-set agreement, false positives and negatives, Cohen's kappa with its denominator or null reason, and every disagreement with its link. `calibration_agreement` compares the judge with the human majority per round.
- `switchboard.eval.marble`, `public_broker` and `drivers/marble_driver.py` (`MARBLE_ADAPTER_VERSION = 1`) declare deterministic subsets in original order with every exclusion, `requested_scope_subset` and `official: false`. Each research/coding case runs under `star`, `chain`, `tree` and `graph` through MARBLE's own `marble/main.py --config_path`, inside the driver process. LiteLLM's completion route goes to the parent's slot-leased recording broker. Agents use `Role.WORKER` agent slots and evaluators use `Role.JUDGE` judge slots. Only the two declared local profiles exist, and hosted defaults are refused. Driver refusals derive from `BaseException`, so MARBLE's catch-all retry decorator cannot hide them. The private workspace layout resolves upstream's three relative paths. The driver runs only inside a proven Bulkhead bubblewrap view: namespace flags, no network, read-only interpreter/checkout/driver, one writable `/workspace`, and Bulkhead's seccomp filter. `recompute` parses each recorded judge reply strictly; it never takes upstream's parse-failure defaults of 3 or 1. Graph and chain have no upstream coding evaluator, and chain research does not write `task_evaluation`; both facts are recorded. A strict parse that differs from upstream is `harness_failure:replay_mismatch`. Research without declared egress is `unsupported:network_or_cache_unavailable`. Database is always `unsupported:docker_sudo_required` and never constructed.
- `switchboard.eval.router` (`ROUTER_CONFIG_VERSION = 1`) splits the 40 tasks 20/20 by family from ids and families alone and hashes the split. The real suite has 28 sequential, 11 parallel and 1 tool-heavy task, so the split is 14/14, 6/5 and 0/1, and the held-out tool-heavy task has no training family rate. Features are the recorded `sas` PlanIR width and depth, tool count, family, and the train-only `sas` family rate. The rule grid uses a declared objective and tie-break, and the frozen rule is hashed before held-out rows are read. Evaluation looks up recorded equal-cap outcomes and reports regret and task-paired comparisons with `always_sas` and `always_orchestrator`. A comparison is a win or loss only when its interval excludes zero.
- `switchboard.eval.live` maps every live cell to its records and derives coverage from records alone. `final_live_evidence` needs fitted capacity arithmetic, a passed parity record with matching pins, and a complete scored live matrix. `public_environment` records per-scenario `unsupported` reasons. `heterogeneous` builds the Qwen3-4B `ModelSpec` from the pinned GGUF size and fits both orientations without shrinking context. It records `did_not_fit` when both servers cannot coexist, uses `(server_id, slot_id)` admission keys, and stays in the `heterogeneous_optional` cohort. `report.write_final_report` writes the 12 required files only past the barrier. Otherwise the notebook writes a separately named CPU control report.

## Changed paths

- `README.md`
- `evaluation/data/switchboard_mast_map_v1.json`
- `evaluation/locks/switchboard.json`
- `notebooks/07_switchboard.ipynb`
- `src/switchboard/__init__.py`
- `src/switchboard/eval/__init__.py`
- `src/switchboard/eval/drivers/__init__.py`
- `src/switchboard/eval/drivers/marble_driver.py`
- `src/switchboard/eval/failures.py`
- `src/switchboard/eval/gates.py`
- `src/switchboard/eval/heterogeneous.py`
- `src/switchboard/eval/live.py`
- `src/switchboard/eval/marble.py`
- `src/switchboard/eval/mast.py`
- `src/switchboard/eval/matrix.py`
- `src/switchboard/eval/public_broker.py`
- `src/switchboard/eval/report.py`
- `src/switchboard/eval/router.py`
- `tests/fixtures/switchboard/public/mast/README.md`
- `tests/fixtures/switchboard/public/mast/definitions_standin.txt`
- `tests/fixtures/switchboard/public/mast/human_standin.json`
- `tests/fixtures/switchboard/router/records.json`
- `tests/test_notebook_07.py`
- `tests/test_switchboard_eval_report.py`
- `tests/test_switchboard_live.py`
- `tests/test_switchboard_marble.py`
- `tests/test_switchboard_mast.py`
- `tests/test_switchboard_matrix.py`
- `tests/test_switchboard_router.py`
- `tests/fixtures/switchboard/public/marble_standin/` (the stand-in `marble` package, `litellm`, and synthetic rows; see its README)
- `git diff-tree --no-commit-id --name-only -r 48787d1f6237e5b0fa93df3cb863832232e6b3ef` lists every implementation path.

## Final-tree CPU verification

The isolated checkout of `48787d1` used the repository's Python 3.13 virtualenv with `PYTHONPATH=src`, so the editable installation resolves to the verified tree.

```bash
export PYTHONPATH=src
.venv/bin/python -m pytest tests/test_switchboard_matrix.py tests/test_switchboard_mast.py \
  tests/test_switchboard_marble.py tests/test_switchboard_router.py tests/test_switchboard_live.py \
  tests/test_switchboard_eval_report.py tests/test_notebook_07.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- Part 5 and all notebook CPU gates: 72 passed, 3 skipped, 0 failed in 136.38 s. The three skips are the env-gated tests: the real human file, the real evaluator, and the locked Python 3.11 environment.
- `SWITCHBOARD_EVAL_CACHE` was then pointed at the hash-checked pinned MAST/MARBLE files fetched on 2026-12-09. Both file-based env-gated tests passed: all 19 human traces mapped per round, and the pinned evaluator failed to parse while the shim produced the pinned patched hash. The locked Python 3.11 MARBLE environment (`SWITCHBOARD_MARBLE_PYTHON`) was not built here, because keybert pulls in torch, so its probe test stayed skipped (2 passed, 1 skipped).
- Full suite on the isolated tree: 3,561 passed, 68 skipped, and 0 failed in 1,311.00 s. Four sandbox-dependent cases (`tests/test_notebook_06.py:404`, `tests/test_plumbline_oracles.py:83`, and `tests/test_waypoint_react.py:278` and `:292`) skipped because the host Bulkhead probe did not prove bubblewrap namespaces from the isolated checkout; they passed in the original checkout's run. The other skips are the existing AgentDojo, opt-in Bulkhead integration and delegated-cgroup, bubblewrap, BFCL, τ²-bench, and pinned-upstream Waypoint cases.
- Compile and whitespace checks passed.
- Every check passed in the eval, public and router gates. In the public gate, the real isolated MARBLE driver ran 24 stand-in units (research and coding × three cases × four protocols) through the recording broker, and the MAST checks ran the constrained judge with recorded replay. The notebook fakes ran the public environment (unsupported), the scored matrix (a five-unit declared subset), the ledger ablation (10 units), the budget ladder (one cap), MAST (awaiting hand labels), MARBLE (unsupported), the router (not run, since the subset is not 40 tasks), the heterogeneous probe (not run), a Drive restore with zero new model calls, and the report path.
- An earlier full run in the original checkout reported 3,564 passed, 64 skipped and 1 failed. The failure is `test_notebook_03`, which trips on an executed output cell in the unrelated uncommitted `notebooks/03_bulkhead.ipynb`; the isolated tree excludes that change.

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
19. `switchboard-eval-gate`
20. `switchboard-public-gate`
21. `switchboard-router-gate`
22. `switchboard-power-plan`
23. `switchboard-live-notes`
24. `switchboard-capacity-probe`
25. `switchboard-tokenizer-probe`
26. `switchboard-kernel-smoke`
27. `switchboard-supervision-smoke`
28. `switchboard-orchestrator-smoke`
29. `switchboard-ledger-smoke`
30. `switchboard-topology-smoke`
31. `switchboard-topology-report`
32. `switchboard-public-environment`
33. `switchboard-autotune`
34. `switchboard-matrix`
35. `switchboard-ledger-matrix`
36. `switchboard-budget-curve`
37. `switchboard-mast`
38. `switchboard-marble`
39. `switchboard-router`
40. `switchboard-heterogeneous-probe`
41. `switchboard-report`
42. `steadyhand-server-stop`
43. `cleanup`

Use the `HF_TOKEN` and `LOCAL_KEY` secret names in Colab Secrets or the protected Drive secrets file. The model is Qwen3-8B Q4_K_M from `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`, with `QWEN3_PROFILE` and llama.cpp `b5401`. Select `SWITCHBOARD_PHASE=qwen3/wide` (16K per slot) or `qwen3/tall` (32K). `total_context = per_slot_context * total_slots` is enforced, slots are shed before context, and impossible shapes are `did_not_fit`. `pinned` and `work_conserving` are separate runs (`SWITCHBOARD_AFFINITY`).

Part 5 settings:

| Variable | Purpose |
| --- | --- |
| `SWITCHBOARD_APPROVED_SCOPE`, `SWITCHBOARD_APPROVED_BY` | Approve the scored scope in `switchboard-power-plan` (`full`, or `task,task,...:K`) before any scored cell |
| `SWITCHBOARD_EVAL_CACHE` (default `/content/switchboard-eval-cache`), `SWITCHBOARD_PUBLIC_PROVISION` (default `1`) | Fetch pinned MAST/MARBLE inputs and build the Python 3.11 MARBLE environment |
| `SWITCHBOARD_BWRAP` | The bubblewrap binary for the Bulkhead probe (default: `bwrap` on PATH). Without a proven probe, MARBLE is unsupported. |
| `SWITCHBOARD_MARBLE_EGRESS` | Comma-separated research metadata authorities (lock candidates `export.arxiv.org`, `arxiv.org`, `api.semanticscholar.org`). Unset means research is unsupported. |
| `SWITCHBOARD_MARBLE_SHIMS` | Approved opt-in source shims (see the review section) |
| `SWITCHBOARD_MARBLE_COUNT` (default `3`), `SWITCHBOARD_MARBLE_DRIVERS` (default `1`) | Requested subset size per scenario and isolated drivers |
| `SWITCHBOARD_LEDGER_TRIALS` | Ledger ablation K (defaults to the approved K) |
| `SWITCHBOARD_BUDGET_TASKS`, `SWITCHBOARD_BUDGET_CAPS` | Declared budget-ladder subset (defaults: one approved task per family, every ladder cap) |
| `SWITCHBOARD_MAST_LABELS` | The 30 hand labels (default `<records>/mast/sb5-mast-<gpu>/hand-labels.jsonl`) |
| `SWITCHBOARD_HETEROGENEOUS=1`, `SWITCHBOARD_QWEN3_4B_GGUF` | The optional two-server probe and its hash-checked Qwen3-4B GGUF |

## T4 and L4 acceptance checklist

1. Run the CPU gates, including `switchboard-eval-gate`, `switchboard-public-gate`, `switchboard-router-gate` and `switchboard-power-plan`. Review the hypothetical power plan, then approve a scope with `SWITCHBOARD_APPROVED_SCOPE`/`SWITCHBOARD_APPROVED_BY` and rerun `switchboard-power-plan`. Only `full` (40 tasks × K=4) may be called the full 800-unit matrix.
2. Verify the Qwen3-8B Q4_K_M identity/hash, tokenizer/template parity, llama.cpp capabilities, free resources, `total_context`, equal caps and the frozen shape. Review every autotune candidate before the scored cells.
3. In `switchboard-public-environment`, review the cache hashes, the Python 3.11 probe (litellm 1.53.1, see the review section), the Bulkhead probe report, and the per-scenario `unsupported` reasons. Decide about `SWITCHBOARD_MARBLE_SHIMS` and `SWITCHBOARD_MARBLE_EGRESS` before `switchboard-marble`.
4. Inspect `matrix/<id>/summary.json`: raw success and pass^k denominators per topology × family, tokens, calls and wall time, overhead, redundancy, amplification, every excluded and pending id, and the negative outcomes. Correct tasks per minute is null after a resume, by design.
5. Inspect the ledger ablation (prevented/caught/missed/false conflicts per mode, setup failures, paired runs) and the verifier co-occurrence rows. True catch and false-reject rates need the part 3 planted controls.
6. Review model-ready and CPU-ready utilization, ready-but-idle time, whole-phase wall time, queue/slot/migration figures and Drive lag in the resource samples. 95% and 85% are tuning targets only.
7. Hand-label the failed traces listed in `mast/sb5-mast-<gpu>/selection.json` into `hand-labels.jsonl`: every canonical mode, with an event reference for every positive. Then rerun `switchboard-mast` and inspect every judge route, evidence reference, disagreement, kappa denominator, and the per-round calibration (16 traces; the AppWorld three are quarantined).
8. Review the MARBLE source/data/driver hashes, the sandbox spec, the four protocol manifests, the local agent and judge routes, sandboxed generated-code runs, subset labels, `not_applicable` coding cells (graph and chain), and every `judge_invalid` or `replay_mismatch` unit. Database stays unsupported.
9. Inspect `router/sb5-router-<gpu>/split.json` and `frozen.json` before `summary.json`. Check the train-only family rates, held-out success, cost and regret, and both fixed-rule comparisons, without requiring a win. The router runs only when the matrix covers all 40 tasks.
10. Keep pinned, work-conserving, public-subset and optional Qwen3-4B evidence separate. If `SWITCHBOARD_HETEROGENEOUS=1`, inspect both fits, the simultaneous decode and the `(server_id, slot_id)` keys.
11. Disconnect and reopen on a fresh kernel. Rerun `switchboard-matrix`: it restores from Drive and replays every sealed unit with no model call. Then generate the report and check every chart and value against the raw records.
12. Drain and hash-check the mirrors, then run `steadyhand-server-stop` and `cleanup`. Retain the run ids below with their manifests, journals, metrics, resource samples and reports. README stays as written until a separately requested update.

## Durable records and restore

Suggested run ids are `sb5-matrix-<gpu>-<shape>[-wc]`, `sb5-ledger-<gpu>-<shape>[-wc]`, `sb5-budget-<gpu>-<shape>-cap<N>[-wc]`, `sb5-mast-<gpu>`, `sb5-marble-<gpu>-<shape>-<scenario>`, `sb5-router-<gpu>`, `sb5-heterogeneous-<gpu>` and `sb5-report-<gpu>-<shape>[-wc]`. Active state lives under `/content/switchboard/<phase>/<id>/`. Per-GPU durable evidence lives under `MyDrive/toolsmith/records/<gpu>/switchboard/` in `power-plan.json`, `public-environment/`, `matrix/`, `ledger-matrix/`, `budget-curve/`, `mast/` (selection, hand labels, recordings, summary), `marble/`, `router/`, `heterogeneous/` and `final-report/`. The local report is written to `results/switchboard/<id>/`, which is gitignored.

Matrix and budget runs use the part 4 `TopologyRunner`. Each unit is sealed after replay and independent oracle checks, then mirrored object-first and manifest-last. To restore into an empty local root, call `TopologyRunner.restore(local_root, drive_root)`. The notebook does this automatically when `mirror.json` exists and no local queue does. Rebuild the same grid through `switchboard-matrix` and call `runner.replay()` for model-free verification. A MARBLE unit's `record.json` seals its evidence and broker hashes, and `MarbleRunner.replay()` recomputes every verdict without a driver or model. MAST recordings are copied to `mast/<id>/recordings/` and served before any live call when the cell reruns.

## Limitations, skips, and excluded work

- MARBLE is `unsupported` until the user approves the syntax shim, the Python 3.11 environment probes exactly, and a proven bubblewrap probe exists. Research also needs declared egress. Database is never run. The sandbox applies namespaces, no network, a read-only view, one writable workspace and Bulkhead's seccomp filter to a long-lived driver. It has no per-call cgroup leaf, unlike the one-shot `BwrapBackend`.
- The autotune workload declares the matrix roles and fixes one public driver per worker. It does not measure a MARBLE driver fleet, because the sandbox admits one private workspace per driver. CPU embeddings are not used.
- MAST judging covers the selected failed traces and the 16 unquarantined human traces. It does not judge every failed trace. The failure mix is computed over the judged traces only.
- The router needs the full 40-task matrix. The suite has only one tool-heavy task, and it lands in the held-out half.
- The heterogeneous probe is optional and starts a second server only with a hash-checked Qwen3-4B GGUF. Its records never join the primary matrix.
- Env-gated tests skipped in the core run: the real-human-file and real-evaluator checks (run separately against the hash-checked files, passed) and the locked Python 3.11 MARBLE environment probe (not built here; see the CPU verification section).
- Unrelated dirty paths are preserved and not part of either commit: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` and `tmp-windows.ps1`.
- Excluded stretch work: asynchronous lead steering, cross-agent KV transport, a learned router, debate, A2A workers, a C++ core, LoRA, other serving stacks, MARBLE Database/Docker, and second-GPU runs.

## Maintenance bootstrap

Read [Part 5](05-matrix-mast-marble-router-and-report.md) and this Handoff, then check `git status` on the Handoff SHA. Use the repository's Python 3.13 virtualenv with `PYTHONPATH=src`. The first test to run is `tests/test_switchboard_matrix.py`, the first cell is `switchboard-eval-gate`, and the acceptance gate is a remote-verified Handoff commit. There is no sixth part. A later request about a specific GPU finding is a new task with its own checks and commits.
