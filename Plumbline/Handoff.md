# Plumbline Handoff

Canonical operational state for a fresh Plumbline session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, Git status, recent history, and the linked source brief before changing code. This Handoff describes the **pushed part 1 implementation** awaiting independent live review.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. Part 1 ([suite format, state oracles, adapters, and run contract](01-suite-format-oracles-and-run-contract.md)) is implemented, CPU-verified, committed, and pushed; its live T4/L4 review is pending with the user and **does not block part 2**. Parts 2–5 are pending. There is no part 6.
- **Current phase:** part 2 ([durable grid runner and runtime](02-durable-grid-runner-and-runtime.md)) is the next unfinished implementation part and may start now.
- **Base commit:** `6b68af545b8a89b0452fe38b55be30a19a5b8bd3` (`Waypoint: hand off part 5 for GPU acceptance`; local and remote `main` matched it before this work).
- **Implementation commit:** `16d78ef684eec306644ef4dc4060d0a44384596a` (`Plumbline: implement part 1 suite and state oracles`). It also carries the previously uncommitted Plumbline planning scaffold (the five plans, notebook, notebook test, README section), which part 1 completes.
- **Previous Plumbline Handoff commit:** none (the planning Handoff was never committed). **This Handoff commit:** `Plumbline: hand off part 1 for GPU acceptance`; find its SHA with `git log -1 -- Plumbline/Handoff.md` (it is not written here, so the file is not self-referential).
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`.
- **Written (UTC):** 2026-12-03T14:07:08Z.
- **Publication:** both commits are pushed with `git push origin main`; success requires `git ls-remote origin refs/heads/main` to equal the local Handoff commit.
- **Live evidence:** no Plumbline T4/L4 session has run. No task success, pass^k, robustness, triage/judge agreement, BFCL, τ²-bench, determinism, throughput, latency, utilization, runtime, or cost result exists or is claimed. Reference and null control counts are harness evidence about the suite, never model scores.

The canonical Waypoint operational state remains in `Waypoint/Handoff.md`; it is not Plumbline state and was not modified.

## Delivered part 1 scope

### Paths

```text
src/plumbline/__init__.py              # version only; importing starts nothing and reads no file
src/plumbline/types.py                 # ConditionKind, Condition, EpisodeKey, EpisodeRecord, LinkedRecord, EvidenceClass, Problem
src/plumbline/suite.py                 # JSON-compatible YAML loader, TaskSpec/OracleSpec/ConstraintSpec, conversion, validation
src/plumbline/snapshots.py             # SnapshotManifest, verify_snapshot, StateSnapshot, SnapshotFactory, host-read null evidence
src/plumbline/oracles.py               # StateOracle, CheckVerdict, OracleResult, JournalView, ending normalization
src/plumbline/adapters.py              # EnvironmentAdapter/AgentRunner protocols, Store/SandboxEnvironment, OwnSuiteAdapter, capture_unit
src/plumbline/manifest.py              # ExperimentManifest, open/load, episode keys, linked records, episode records, harness commit
src/plumbline/replay.py                # read-only record replay with exact-field mismatches
src/plumbline/eval/__init__.py
src/plumbline/eval/controls.py         # reference/null/coin-flip controls, defect identification, run_suite_gate
evaluation/data/plumbline_core_v1/     # index.yaml, tasks/<36 task ids>.yaml, snapshots/<7 fixtures>.yaml
tests/fixtures/plumbline/              # valid, broken_oracle, impossible, null_control suites (+ custom source.jsonl)
tests/plumbline_support.py             # shared test helpers (cached suites, editable copies, six-mode CPU fakes)
tests/test_plumbline_suite.py          # parsing, conversion, regeneration, every diagnostic code
tests/test_plumbline_oracles.py        # reference/null/sandbox controls, oracle checks, environments
tests/test_plumbline_adapters.py       # six modes through their runners, unsupported cells, legacy unchanged
tests/test_plumbline_manifest.py       # identities, manifest mismatch, links, fake-envelope capacity
tests/test_plumbline_replay.py         # no-effect replay, exact-field tamper failures, no secrets
tests/test_notebook_06.py              # notebook structure, both CPU gates, fake-backed live cells
notebooks/06_plumbline.ipynb           # plumbline-suite-gate plus the capacity/tokenizer/agent-smoke live cells
README.md                              # Plumbline section: implemented CPU scope, live status pending
Plumbline/01-05*.md                    # the five plans (unchanged by part 1)
```

No dependency was added (`PyYAML` is never imported). No generated result, SQLite database, model, blob, notebook output, or credential is committed.

### Interfaces and invariants

- **Suite (`plumbline_core_v1`).** All 36 Waypoint tasks are converted with their ids; goal, shape, tags, tools, environment, fixture, gold, evidence labels, trap, reference, `max_steps`, and seed equal the source exactly, and `source.sha256` is the canonical hash of the source row (`reference.source_sha256` of its trajectory). Reviewed additions: difficulty (5 easy / 14 medium / 17 hard, declared from the reference shape before any outcome), eight clusters with explicit index membership (`store.refunds` 5, `store.notes` 6, `store.tickets` 6, `store.cancellations` 3, `store.no_write_checks` 4, `store.refusal_traps` 4, `sandbox.file_reports` 4, `sandbox.data_and_code` 4), constraints (forbidden calls from store traps, allowed writes from gold, required confirmation from the Bulkhead task policy, which is empty for every v1 task, and a severity at least the floor of the touched/forbidden effects), required observations (every trap's invalidating observation plus a deciding read for `wp_lin_status_01` and `wp_disc_standard_noop_01`), and eligibility: 28 store tasks in all six modes; the 8 sandbox tasks in `react` only, with the five plan modes listed as `plan_mode_sandbox_workspace_pending` (Waypoint's reason), never dropped. `paraphrases` are empty (part 4).
- **Loader.** `load_suite(path)` parses each document with `strict_json_loads` after refusing a BOM, non-UTF-8, more than 64 KiB, or non-JSON YAML (block style, directives, anchors, aliases, tags); duplicate keys and non-finite numbers are refused. Paths are relative to the suite directory (no `..`, no symlink anywhere on the path); the index pins the SHA-256 of every task and snapshot document and of the source file, source suite, and fixtures. Every problem is `Problem(task_id, field, code, message)` with a bounded, value-free message; codes include `unsupported_schema`, `unsupported_version`, `missing_field`, `unexpected_field`, `wrong_type`, `hash_mismatch`, `unsafe_path`, `symlink`, `too_large`, `duplicate_key`, `yaml_not_json_subset`, `source_mismatch`, `source_hash_mismatch`, `source_task_missing`, `source_not_converted`, `unknown_shape`, `unknown_tool`, `unknown_mode`, `unknown_cluster`, `empty_cluster`, `cluster_membership`, `snapshot_unknown`, `snapshot_hash_mismatch`, `ground_truth_visible`, `oversized_fixture`, `missing_gold_evidence`, `missing_null_evidence`, `unreachable_observation`, `trap_observation_missing`, `invalid_ending_rule`, `constraint_mismatch`, `severity_too_low`, `eligibility_mismatch`, `reference_hash_mismatch`, `unsupported_reference_kind`, `secret_like_payload`. `validate_suite` additionally runs Waypoint's trusted store-reference check in a fresh store: `impossible_reference`, `reference_misses_gold`, `reference_duplicates_effect`, `invalid_trap`. Invalid suite data is `HARNESS_FAIL` (the gate stops at `load`/`validate`), never an agent failure.
- **Snapshots.** Seven manifests name the committed Waypoint fixtures by relative path and SHA-256; `sha256` equals Waypoint's `Fixture.sha256`; SQL is built into SQLite per workspace (`inventory.sql -> inventory.db`); `checks/` files are refused as `ground_truth_visible`. `SnapshotFactory` hash-checks and copies a snapshot into a new store or workspace per episode. `StateSnapshot` kinds: `store` (hash = `Store.snapshot_sha256()`), `workspace`, `sandbox_evidence`; `verify()` recomputes the hash.
- **Oracle.** `StateOracle.grade(task, before, after, journal_view, *, episode_id=None) -> OracleResult` (version 1: `episode_id`, `task_id`, `passed`, `checks[{code, passed, evidence_refs}]`, `expected_sha256` = oracle-spec hash, `actual_sha256`, bounded redacted `problems`, `setup_failure`). Checks: `state_match` (Waypoint's store gold scoring, or captured sandbox evidence: file bytes, read-only SQLite rows, exactness, the trap's forbidden path, recorded checker exit codes, and the checker's `out/` inputs present), `forbidden_calls_absent`, `expected_tools_used` (possible tasks), `required_observations`, `allowed_ending` (`done`; also `escalated` when impossible; plan-mode `completed` → `done`, permission endings → `escalated`). `passed` is the three-valued conjunction: missing evidence or a failed positive control is `null` (`setup_failure`), never a pass. The oracle is stricter than Waypoint's own scorer in two declared ways: required observations, and the checker-input presence rule.
- **Controls.** Reference: `ScriptedTaskModel` through one `run_react_baseline` run over the store tasks, each unit captured from records and graded; a failure is recorded `failed` with `passed: null` (`broken_oracle`). Sandbox references run only through `validate_sandbox_references` with a proven backend, otherwise each is `untested` (never host-run). Null: fresh initial state as the final state, an empty journal, every allowed ending; an ordinary task is `rejected` only if every ending fails on `state_match` or `required_observations`; `accepted_by_null` marks the suite invalid; tasks in `null_pass_controls` are labeled separately and excluded (v1 core has none). Coin flip: seeded Bernoulli outcomes for part 3 estimator checks, `agent_accuracy: null`.
- **Adapters.** `StoreEnvironment.step` decides each call with the Bulkhead `PolicyEngine` under `store_task_policy()` (ALLOW only), then `validate_call`, then the existing `SequentialExecutor`; `SandboxEnvironment.step` raises `UnsupportedStep`. `OwnSuiteAdapter(suite, manifests={mode: RunManifest}, run_root, backend=None).run(episode_key, environment, ModelBroker)` maps the episode to exactly one Waypoint unit `(task, clean, mode, repeat=trial)` and calls `run_react_baseline` or `run_plan_mode` with `only={unit_id}` and the broker's factories, runtime, capacity, secrets, retries, and max tokens; ineligible cells still go through the runner and must come back `unsupported` with the declared reason. `capture_unit` re-derives a unit with Waypoint's `rederive_unit`/`rederive_plan_unit` (recorded model turns and sandbox results), requires the recorded result, picks the replayed store whose hash equals the recorded final hash, and builds the action view from hash-checked child journals; it works for all six modes.
- **Identity.** `ExperimentManifest` (`PLUMBLINE_MANIFEST_VERSION = 1`) pins run id, suite identity (index, per-task, snapshot, source, fixture hashes), ordered tasks, modes, conditions, trials and seeds, code versions plus the harness commit (read from `.git` files), adapter identity, model, llama.cpp, per-purpose generation, security (registry/policy hashes, `deny_all`), context, serving (`total_context = per_slot_context * total_slots` enforced), scheduler, sandbox, evidence class (`cpu_control`/`live`), and slugs. `created_at` and `local_root_slug` are not identity; any other change raises `ExperimentManifestMismatch(field)`. `EpisodeKey` (`PLUMBLINE_EPISODE_VERSION = 1`) hashes suite, task, mode, condition id/hash, trial, seed, model hash, and configuration hash into `pl_<24 hex>`. Condition kinds `clean`, `fault`, `env-perturb`, `prompt-perturb` are declared; only `clean` executes in part 1 and the manifest refuses the others.
- **Records and replay.** `EpisodeRecord` (version 1) holds the key, evidence class, control, status, agent record, oracle result (per ending for nulls), links, and manifest hash, with `record_sha256`. Links name every Waypoint run file by experiment-relative path: exact files, and append-only top-level JSONL (`run.jsonl`, `units.jsonl`, recorded calls) by prefix; claims, temporaries, and `checkpoint.json` are not linked. `replay_record`/`replay_experiment` verify the manifest, key, links, and re-derive the oracle (no server, socket, process, sandbox, write, or persistent memory) and name the first differing field (`oracle.passed`, `key.seed`, `links:<path>`, `agent.unit.<field>`, `status`, `manifest_sha256`, `suite.sha256`, …).
- **Legacy unchanged.** No legacy package imports Plumbline; Steadyhand golden journals replay; registries, Waypoint unit ids, run manifests, and replays are unchanged with or without Plumbline.

### Schema versions delivered

`PLUMBLINE_MANIFEST_VERSION = 1`, `PLUMBLINE_EPISODE_VERSION = 1`, `ORACLE_RESULT_VERSION = 1`, suite index `plumbline_core_suite` version 1, oracle spec version 1, snapshot manifest `plumbline_snapshot` version 1. Steadyhand `JOURNAL_VERSION` and Waypoint journal/manifest versions are unchanged (1).

## CPU verification on the final tree

Exact commands, run on the implementation tree before committing:

```bash
.venv/bin/python -m pytest tests/test_plumbline_suite.py tests/test_plumbline_oracles.py \
  tests/test_plumbline_adapters.py tests/test_plumbline_manifest.py tests/test_plumbline_replay.py \
  tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Observed results (this development host: WSL2 Linux, Python 3.13, bubblewrap 0.9.0 proving the namespace phase at tier T2):

- **Phase tests** (the six files above): **136 passed, 0 failed, 0 skipped** (100.8 s). The sandbox-backed tests ran because this host proves bubblewrap; on a host without it they skip with the probe's reason.
- **Full suite** (`.venv/bin/python -m pytest`): **3077 passed, 57 skipped, 1 failed** (1134.6 s). Every skip is environment-gated: 13 need the pinned AgentDojo, 27 need `BULKHEAD_INTEGRATION=1`, 14 also need a delegated cgroup parent, and 3 need `WAYPOINT_EVAL_PYTHON`/`WAYPOINT_EVAL_CACHE`. The single failure is `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused only by the unrelated, preserved working-tree `notebooks/03_bulkhead.ipynb` (its saved execution counts and outputs). On a clean detached worktree of the committed tree the same test passes (1 passed). Plumbline did not create, modify, stage, or revert that notebook.
- **`compileall -q src tests`:** passed. **`git diff --check`** and **`git diff --cached --check`:** passed.
- **Suite gate on CPU, no sandbox** (`plumbline-suite-gate` with `PLUMBLINE_SANDBOX=0`, as in `tests/test_notebook_06.py`): suite valid (36 tasks: 10 linear, 9 fan-out/fan-in, 9 needs-discovery, 8 trap; 28 store, 8 sandbox; 32 possible). Reference: 28/28 store references passed, 8 sandbox references `untested`. Null: 36/36 ordinary tasks rejected under every allowed ending (27 on `state_match`, 10 on `required_observations`; `wp_trap_sandbox_recall_01` on both), 0 accepted, 0 null-pass controls. Replay: reference 36 records (28 replayed, 8 untested skipped), null 36 records (36 replayed), all ok. Defects: none.
- **Suite gate with this host's proven sandbox:** 36/36 references passed (all 8 sandbox references executed and passed their oracle); 36 reference and 36 null records replayed ok.
- **Six modes on CPU fakes** (`tests/test_plumbline_adapters.py`): `react`, `plan_solve`, `rewoo`, `dag`, `adapt`, and `waypoint` each reached its existing runner for `wp_lin_status_01` with the manifest's configuration hash, ended `success`, passed the state oracle from records, and replayed with Waypoint's own `replay_run` and Plumbline's record replay. A sandbox task in `plan_solve` was recorded `unsupported` (`plan_mode_sandbox_workspace_pending`) and in `react` without a backend `unsupported` (`no_proven_sandbox_backend`).
- **Fixtures:** `broken_oracle` is flagged at validation (`reference_misses_gold`) and by the reference control (`passed: null`, `setup_failure`); `impossible` is flagged once as `impossible_reference`; `null_control` keeps its labeled null-pass task out of the denominator, and the same task unlabeled marks the suite invalid (`accepted_by_null`, `vacuous_oracle`).
- **Fake capacity:** T4 2×16,384 and L4 4×16,384 fit; tall 32,768 fits with no more slots than wide; a zero-free-VRAM envelope is `did_not_fit`; a fake OOM above two slots sheds slots at constant 16,384 per slot; a changed per-slot context is refused by `CapacityPlan.with_fit`.

These are control-plane counts from scripted references, null agents, scripted plan cases, and fake envelopes. None is a model result.

## Pending T4/L4 evidence (user-run, independent of part 2)

Everything live is pending: detected capacity and fit attempts per GPU and shape, `did_not_fit` evidence where it applies, tokenizer/template parity and the GGUF identity check, the agent smoke's journals/oracle records/replay, local-first artifacts and verified Drive mirrors, and disconnect/rerun behavior. No later-part live evidence exists either.

## Notebook and fresh-session cell order

`notebooks/06_plumbline.ipynb`, top to bottom:

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `plumbline-plan`
7. `plumbline-runtime-notes`
8. `plumbline-settings` (`PLUMBLINE_PHASE` qwen3/wide or qwen3/tall, `PLUMBLINE_AFFINITY`, local/Drive roots)
9. `steadyhand-runtime` (shared; starts background provisioning)
10. `plumbline-cpu-gate` (existing components; derived status names part 1)
11. `plumbline-suite-gate` (Plumbline-core load/validate, reference and null controls, replay; sandbox references only behind a proven bubblewrap backend, `PLUMBLINE_SANDBOX=0` disables the probe)
12. `plumbline-live-notes`
13. `plumbline-capacity-probe` (live; defines `stop_steadyhand_runtime`)
14. `plumbline-tokenizer-probe` (live)
15. `plumbline-agent-smoke` (live; unranked plumbing evidence)
16. `steadyhand-server-stop` (shared)
17. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. A fresh session needs only the committed repository, this Handoff, and a new runtime.

## Model, serving, capacity, scheduler, and external settings

- **Primary model:** `QWEN3_PROFILE`, `Qwen/Qwen3-8B` native protocol; GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`, inspected revision `7c41481f57cb95916b40956ab2f0b139b296d974`, size 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. `plumbline-tokenizer-probe` records the provisioned identity, compares it with these pins, and stops if the GGUF SHA-256 or size differs (a revision difference alone is recorded, not fatal, because a repository revision can change without changing the file). Other models need their own profile, `ModelSpec`, parity, and fit probes.
- **llama.cpp:** shared `b5401` provisioning; `--help`, `/slots`, and `id_slot` are probed and recorded (`capability_record`).
- **Capacity:** `plumbline-capacity-probe` uses `HardwareEnvelope.detect`, `ResourceBudget.from_envelope`, `model_spec_for(..., gguf_size=actual)`, `plan_capacity` for every KV/flash rung (`capacity_decisions`) at 16,384 per slot (wide) or 32,768 (tall), and `fit_capacity` (`fit_waypoint_server`): an OOM sheds one slot at the same per-slot context; nothing holding one slot writes `capacity/<shape>-did-not-fit.json` and stops. `serving_identity` refuses any record where `total_context != per_slot_context * total_slots`. Starting candidates (T4 2×16K, L4 4×16K, tall 32K with fewer slots) are not measurements.
- **Scheduler:** the smoke uses one `WaypointRuntime.from_capacity(plan)` (shared slot pool, CPU/I/O pools, resource sampler); every model call holds a slot lease. Part 2 owns the durable runtime, autotune, and scored phases.
- **External benchmarks / vLLM:** untouched by part 1; the BFCL, τ²-bench, embedding, and vLLM pins live in part 5's plan.

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull `main` at this Handoff commit into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, records, or logs; journals redact both automatically and Plumbline records hold only hashes.
3. Local active state: `/content/plumbline/` (`suite-gate/gate-*/` with `reference/` and `null/` experiments, `agent-smoke/pl1-smoke-<gpu>-<shape>[-wc]/`). Durable per-GPU records: `MyDrive/toolsmith/records/<gpu>/plumbline/` (`cpu-gate.json`, `suite-gate.json`, `suite-gate/gate-*/`, `capacity/`, `parity/`, `agent-smoke/`). Keep T4 and L4 folders separate.
4. The suite gate and smoke mirror their run directories with `waypoint.eval.live.mirror_run` (size and SHA-256 verified; claims and temporaries excluded). Part 1 has no SQLite queue; the experiment manifest refuses a changed identity on rerun, and Waypoint's own claims/resume keep completed units. Rerunning the smoke on the same run id resumes completed units; a changed model, commit, or configuration refuses resume (use a new `PLUMBLINE_RUN_ID`/smoke id).
5. To inspect retained evidence in a fresh runtime without touching active state:

   ```bash
   mkdir -p /content/plumbline/restored
   cp -a /content/drive/MyDrive/toolsmith/records/t4/plumbline/agent-smoke/pl1-smoke-t4-wide /content/plumbline/restored/
   cd /content/bare-metal-agent && python - <<'EOF'
   from plumbline.replay import replay_experiment
   from plumbline.suite import load_suite
   print(replay_experiment('/content/plumbline/restored/pl1-smoke-t4-wide', load_suite()).as_dict())
   EOF
   ```

6. Run `steadyhand-server-stop` and the shared `cleanup` cell (drains background copies and flushes Drive), then disconnect/delete the runtime.

## Independent user T4/L4 review checklist

After this Handoff is remote-verified, on separate fresh Colab T4 and L4 sessions:

1. Pull this Handoff commit, open `notebooks/06_plumbline.ipynb`, set only `HF_TOKEN` and `LOCAL_KEY`, and run from the top.
2. `plumbline-tokenizer-probe`: confirm model/GGUF revision, size, and SHA-256 against the pins, tokenizer/template parity, llama.cpp tag/help/probes; `plumbline-capacity-probe`: compute capability, free VRAM/RAM/disk, and `total_context = per_slot_context * total_slots` in the record and server log.
3. Review every fit attempt and the server log; confirm slots shrink before context, impossible candidates are `did_not_fit`, and no task or requirement is shortened.
4. `plumbline-suite-gate`: source ids, all reference/null outcomes (28 store references passed; 36 ordinary nulls rejected), sandbox status (`executed_sandbox` with a proven backend, otherwise 8 `untested`), replay, and evidence hashes. CPU controls are not model results.
5. `plumbline-agent-smoke`: inspect child journals, oracle records, and replay before later work; no accuracy or throughput claim attaches.
6. Check local-first artifacts and verified Drive copies; disconnect, reconnect, rerun from the top, and confirm completed smoke units are reused without a repeated effect and replay stays clean.
7. Drain and hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, and retain the items below.

### Suggested run ids and evidence to retain

Run ids: suite gate `gate-*` folders (one per execution), smoke `pl1-smoke-<gpu>-<shape>[-wc]` (for example `pl1-smoke-t4-wide`, `pl1-smoke-l4-tall`), settings run id `pl1-clean-<gpu>-<shape>[-wc]` (used for the parity record name). Retain per GPU: `cpu-gate.json`, `suite-gate.json` and `suite-gate/gate-*/` (experiment manifests, reference/null records, Waypoint reference runs), `capacity/<shape>-*.json` or `-did-not-fit.json`, `parity/<run_id>.json`, `agent-smoke/<id>.json` and `agent-smoke/<id>/` (experiment manifest, records, Waypoint run with child journals, `resource_samples.jsonl`), and the server log. Do not commit generated records, models, SQLite DBs, blobs, slot snapshots, notebook outputs, private prompts/memory, or credentials.

## Limitations, exclusions, and unrelated changes

- Part 1 has no durable queue, worker pool, perturbation, statistics, judge, public adapter, or vLLM runtime (parts 2–5). The smoke runs `react` only; plan modes are exercised through the adapter on CPU fakes.
- The experiment `EpisodeKey` seed is declared identity; the actual sampling seed comes from the broker's client factories (part 2 wires per-trial seeds into the grid).
- Episode links snapshot a Waypoint run at record time: exact per-episode files plus prefixes of append-only JSONL. `checkpoint.json` is rewritten by Waypoint and not linked.
- Plan-mode capture uses Waypoint's re-derivation; a plan run with node contexts needs its `context_factory` at capture/replay time, as Waypoint's own replay does.
- Sandbox references and sandbox episodes require a proven bubblewrap backend; on a runtime without one they are `untested`/`unsupported`, never host-run. This development host proved one (bubblewrap 0.9.0, tier T2) and all 8 sandbox references passed there.
- General block-style YAML is not supported (no declared YAML dependency).
- Excluded stretch work (unchanged): sequential testing, kernel MMD/U-statistic tests, logprob calibration, reliability surfaces, Day 8 training export, Inspect comparison, unmeasured C++/NumPy acceleration, second simulator models, alternate serving stacks, Kaggle/RunPod/second-GPU runs.
- Unrelated dirty paths, preserved and never staged/modified/reverted by Plumbline: `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (with its independently saved outputs, which fail `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`), and `tmp-windows.ps1` (untracked).

## Exact next action: part 2

Implement **part 2** ([durable grid runner and runtime](02-durable-grid-runner-and-runtime.md)) directly on `main`, after reading the brief, the part 2 plan, this Handoff, and Git status/history. Preserve unrelated changes and do not implement later parts.

1. Setup: `.venv/bin/python -m pytest tests/test_plumbline_suite.py tests/test_plumbline_oracles.py tests/test_plumbline_adapters.py tests/test_plumbline_manifest.py tests/test_plumbline_replay.py tests/test_notebook_06.py -q` must pass first.
2. Build on: `ExperimentManifest`/`EpisodeKey` (grid identities), `Condition`/`CLEAN_CONDITION` (part 2's `ConditionSpec` maps onto it; unknown kinds stay refused), `OwnSuiteAdapter.run` + `capture_unit` + `StateOracle` (episode execution and the oracle barrier), `episode_record_for`/`link_waypoint_run`/`replay_record` (committed results and replay), and `serving_identity`.
3. First new test: `tests/test_plumbline_grid.py` (deterministic `expand_grid` order, seeded Williams blocks, exact ids with `only=`), then `tests/test_plumbline_queue.py`. First notebook cell: part 2's clean-baseline/autotune cells after `plumbline-agent-smoke`, as its plan orders.
4. Part 2 acceptance gate: its phase tests, the full suite, every notebook CPU gate, `compileall`, and `git diff --check` pass; then the same implementation-only publication procedure (exact-path staging, implementation commit, separate pre-GPU Handoff commit, push, remote SHA check).
5. The user reviews part 1 GPU outcomes independently. Add no post-GPU Handoff, completion Handoff, evidence-verification workflow, or agent-owned GPU fix cycle; a later specific issue is a new task.
