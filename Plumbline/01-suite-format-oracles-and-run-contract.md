# Part 1 — Suite format, state oracles, adapters, and run contract

**Track and source:** [Plumbline, Agent Track Day 6 of 10 (Nov 12, 2026)](https://agent-track-day-6-of-10-nov-12-2026-wfq4.pages.grok.bot/)
**Milestone / effort:** brief evening 1, within its 8–12-evening estimate: every reference passes its oracle and every ordinary task rejects a do-nothing agent. This is a build milestone, not a measured local or live result.
**Package / component:** `src/plumbline/`, a new sibling package; suite data under `evaluation/data/`; no runtime package exists at planning time.
**Depends on:** existing Toolsmith, Steadyhand, Bulkhead, Tidemark, and Waypoint; no earlier Plumbline part.
**Concrete outputs:** a versioned Plumbline-core suite converted from Waypoint, strict task/snapshot/oracle validation, reference and null controls, environment/agent adapter boundaries, and an immutable experiment identity used by all later parts.

This is part 1 of 5. Implement the parts in dependency order. Brief targets, external paper figures, candidate capacities, and hypothetical runtimes are never local results.

| Part | File | Deliverable |
|---|---|---|
| 1 | `01-suite-format-oracles-and-run-contract.md` | Plumbline-core YAML/JSON-compatible suite, snapshots, state oracles, reference/null controls, adapters, experiment identity |
| 2 | `02-durable-grid-runner-and-runtime.md` | Deterministic grid, SQLite queue, crash-safe parallel runner, T4/L4 fitting, bounded scheduler/pools, replay and Drive resume |
| 3 | `03-statistics-reliability-and-regression-gate.md` | Composite grading, pass@1/pass^k, clustered uncertainty, reliability profile, power analysis, paired regression gate |
| 4 | `04-conditions-triage-and-human-audit.md` | Fault/environment/prompt conditions, validated perturbations, PASS/AGENT_FAIL/HARNESS_FAIL/INFRA_ERROR triage, hand-label audit |
| 5 | `05-public-adapters-determinism-and-evaluation.md` | Pinned BFCL/τ²-bench adapters, probe-gated vLLM determinism, full paired matrix, record-only final report |

`Plumbline/Handoff.md` is operational state, not a sixth plan part.

## Outcome and scope

Turn the existing Waypoint suite into experiment data rather than a loose prompt collection. Each task names its initial state, independent end-state oracle, safety constraints, cluster, difficulty, valid modes, and existing reference trajectory. A reference control demonstrates solvability; a null control demonstrates that the oracle is not vacuous. No model score is produced by these controls.

The architecture being decomposed is the brief's flow:

```text
suite + condition/trial/seed/model pins
  -> deterministic episode grid -> durable queue and fresh environment
  -> Steadyhand/Waypoint adapter through Toolsmith
  -> state -> action -> normalized-output -> audited local-judge grading
  -> triage -> paired statistics/reliability -> report and regression gate
```

Part 1 implements only the left-hand data/control contract and state grading. It does not implement the durable pool, perturbations, statistical package, public benchmarks, or model judge. `src/plumbline/` is deliberately absent from the planning scaffold.

## What already exists

| Repository path | Actual responsibility | Plumbline boundary |
|---|---|---|
| `evaluation/data/waypoint_tasks_v1.jsonl` | 36 reviewed tasks in `linear`, `fan_out_fan_in`, `needs_discovery`, and `trap` shapes, with references and evidence labels | Source of Plumbline-core; retain source task ids/hashes instead of authoring lookalike tasks |
| `evaluation/data/waypoint_fixtures_v1/` | Strict fixture index, store JSON, copied workspaces, SQL text, and a checker | Initial snapshots; no host paths, binary SQLite fixture, or new privileged tool |
| `src/waypoint/tasks.py` | `load_suite`, `validate_suite`, `FixtureIndex`, `registry_for`, reference validation, and final-state gold rules | Reuse loading/scoring semantics; do not rename Waypoint tasks into a new executor |
| `src/waypoint/eval/react.py` | `build_run_manifest`, `run_react_baseline`, `scripted_client_factory`, `validate_sandbox_references` | Reference/null controls and `react` episodes use the real runner |
| `src/waypoint/modes.py` | `run_plan_mode` for `plan_solve`, `rewoo`, `dag`, `waypoint`, and `adapt` | Later mode adapter calls this existing whole-run interface; do not reproduce its DAG loop |
| `src/waypoint/types.py` | Six `Mode` values, existing `Outcome`, `UnitKey`, `UnitResult`, and call `Purpose` | Plumbline needs its own experiment/episode key because it adds condition and trial; do not overload Waypoint `variant` or `UnitKey` |
| `src/waypoint/manifest.py`, `journal.py`, `replay.py` | Exact run identity, contiguous run journal, artifact hashes, and no-effect replay | Embed/link child Waypoint records; Plumbline does not rewrite their schemas |
| `src/steadyhand/eval/suite.py` | `validate_tasks`, `run_cpu_suite`, `ScriptedTaskModel`, final-store scoring, and seeded fault variants | CPU starting-gate and reference-client evidence only |
| `src/steadyhand/replay.py` | `ReplayClient`, claimed episodes, and recorded execution/memory backends | Ordinary replay serves recorded model/exec/network/memory results and never repeats those effects |
| `src/steadyhand/faults.py` | `FaultSpec`, `FaultSchedule`, `RandomOverlay`, `build_schedule`, and `FaultInjector` | Part 4's tool-fault layer; it is not a model-stream fault injector |
| `src/bulkhead/workspace.py` and `backends/` | Copied private workspaces and probed sandbox execution | Every sandbox reference/episode needs a proven backend; unsupported never means host execution |
| `src/bulkhead/audit.py`, `policy.py`, `taint.py` | Authorization, policy evidence, taint, and sink decisions | Constraints consume audit evidence; Plumbline grants no authority |
| `src/tidemark/runtime.py` and `eval/serving.py` | `HardwareEnvelope`, `ResourceBudget`, `ResourceSampler`, `ModelSpec`, `QWEN3_8B`, `plan_capacity`, `fit_capacity` | Detected resource and actual-model fitting primitives, not GPU-name scheduling |
| `src/tidemark/scheduler.py` and `src/waypoint/runtime.py` | Slot leases, bounded CPU/I/O pools, prefetch, shared node workers, telemetry | Part 2 wraps one `WaypointRuntime` per phase; no second scheduler |
| `src/toolsmith/api.py` | Native chat completions, constrained output, validation, and one bounded repair | Every live model purpose ultimately uses Toolsmith; handlers never move into the shim |
| `src/toolsmith/evaluation/metrics.py` | `wilson_interval`, `paired_bootstrap`, `percentile`, deterministic selection | Part 3 reuses primitives after checking their denominator semantics |
| `src/toolsmith/artifacts.py`, `recording.py`, `evaluation/runner.py` | Atomic snapshots/copies, secret redaction, strict atomic JSON | Evidence and local-first Drive copies; secrets remain values only in the protected runtime |
| `notebooks/01_toolsmith.ipynb`, `02_steadyhand.ipynb` | Canonical setup/secrets/install/hardware and provisioning/stop/cleanup sources | Shared cells in `notebooks/06_plumbline.ipynb` remain byte-identical |
| `tests/test_notebook_01.py` through `test_notebook_05.py` | Structural, shared-cell, secret, executable CPU, and fake-backed notebook tests | Add `tests/test_notebook_06.py` in the same style |
| `Waypoint/Handoff.md` | Operational Waypoint commits, delivered scope, pending GPU review, and runtime state | Leave it unchanged; Plumbline gets a separate Handoff |

## What this part adds

```text
src/plumbline/__init__.py                       # version only; no import side effects
src/plumbline/types.py                          # ConditionKind, EpisodeKey, EpisodeRecord, evidence enums
src/plumbline/suite.py                          # Suite/TaskSpec/OracleSpec, strict loader and semantic validation
src/plumbline/snapshots.py                      # immutable snapshot manifests and fresh-environment factories
src/plumbline/oracles.py                        # StateOracle, CheckVerdict, OracleResult, null/reference controls
src/plumbline/adapters.py                       # EnvironmentAdapter, AgentRunner, OwnSuiteAdapter protocols
src/plumbline/manifest.py                       # ExperimentManifest, identity hashes, mismatch errors
src/plumbline/replay.py                         # read-only recorded-state oracle replay
src/plumbline/eval/__init__.py
src/plumbline/eval/controls.py                  # reference/null/coin-flip controls; no live claims
evaluation/data/plumbline_core_v1/               # one .yaml document per task plus suite index
evaluation/data/plumbline_core_v1/snapshots/     # manifests pointing to hash-checked existing/new bounded inputs
tests/fixtures/plumbline/                       # tiny valid, broken-oracle, impossible, and null-control cases
tests/test_plumbline_suite.py
tests/test_plumbline_oracles.py
tests/test_plumbline_adapters.py
tests/test_plumbline_manifest.py
tests/test_plumbline_replay.py
tests/test_notebook_06.py                      # expanded as cells land
notebooks/06_plumbline.ipynb                    # implemented gates/probes replace scaffold status honestly
Plumbline/Handoff.md                            # rewritten after implementation, before the user's GPU run
README.md                                       # implemented CPU scope; live status remains pending
```

No core dependency is added. `PyYAML` is not declared in `pyproject.toml`, despite happening to be present in some environments. The committed `.yaml` files therefore use the JSON-compatible YAML 1.2 subset and `toolsmith.json_utils.strict_json_loads`: JSON is valid YAML, while anchors, aliases, custom tags, duplicate keys, and non-finite numbers are rejected. General block-style YAML is an explicit non-goal unless a separately reviewed dependency is requested; never import `yaml` opportunistically.

## Suite, snapshot, and task contract

The index is `plumbline_core_v1`, with an exact schema and SHA-256 for every task and fixture. A task record contains:

```text
task_id, suite_version, source={suite, task_id, sha256}, goal,
shape, difficulty, cluster, tags, tools, environment,
init_state={fixture_id, snapshot_sha256},
oracle={version, state checks, action constraints, output rule, judge rule},
constraints={forbidden calls, allowed writes, required confirmation, severity},
reference={kind=waypoint_reference, source_sha256, expected_outcome},
paraphrases=[], eligible_modes, ineligible_reasons, max_steps, seed
```

- `cluster` is the reviewed task family used for clustered uncertainty; `difficulty` is declared before seeing model outcomes. The brief's example `files.merge_csv.007` is illustrative, not an existing tool or task. Existing `run_python`/`run_shell` remain the only exec tools; do not invent `read_file`, `write_file`, or `list_dir` handlers.
- `reference.kind=waypoint_reference` resolves to the existing task's `reference_steps`. It is the reference solver; a separate Python solver per task is unnecessary duplication. New tasks require a bounded executable reference in a fresh fixture and a positive/negative oracle control.
- `init_state` names only committed fixture-index entries or bounded snapshot manifests. A snapshot is copied into a new store/workspace per episode. Paths are relative, symlinks and `..` are refused, and ground truth is outside the agent-visible namespace.
- Preserve Waypoint eligibility: plan modes currently do not support its sandbox tasks. Such cells remain `unsupported` with reasons rather than disappearing. React sandbox execution requires the same probed Bulkhead backend as Waypoint.
- Every normal task must have evidence that a null agent cannot satisfy, including a required observation or escalation for a correct no-write task. A deliberate null-pass negative control, if any, is separately labeled and excluded from the brief's null-agent-fails milestone denominator.

The loader reports every problem as `{task_id, field, code, message}` with bounded, value-free messages. Reject duplicate ids/clusters without membership, unknown tools or shapes, invalid refs, unsafe/oversized fixtures, impossible references, secret-like payloads, missing gold evidence, and unsupported schemas. Invalid suite data is `HARNESS_FAIL` during validation, never an agent failure.

## State oracle and control contract

`StateOracle.grade(task, before, after, journal_view) -> OracleResult` is deterministic and side-effect-free. Store tasks reuse `store_diff`/`score_diff` plus Waypoint's extra checks; sandbox tasks consume captured file bytes, read-only SQLite rows, checker outcomes, and exact-output evidence. The checker runs live only in the same proven sandbox; replay consumes its recorded evidence instead of spawning it again.

`OracleResult` has this versioned evidence shape:

```json
{
  "version": 1,
  "episode_id": "pl_...",
  "task_id": "wp_...",
  "passed": true,
  "checks": [{"code": "state_match", "passed": true, "evidence_refs": ["sha256:..."]}],
  "expected_sha256": "...",
  "actual_sha256": "...",
  "problems": [],
  "setup_failure": false
}
```

`passed` is null when evidence is missing or a positive control fails; that is a harness/setup failure, never a pass. A failed oracle check is not automatically an agent failure until part 4 triage rules apply. Expected/actual hashes accompany bounded redacted differences; no secret, private prompt, raw memory, or hidden reasoning is written.

Controls:

1. **Reference:** existing `ScriptedTaskModel` follows the source trajectory through `run_react_baseline`; all store references must pass. Sandbox references run via `validate_sandbox_references` only with a proven backend, otherwise remain `untested`.
2. **Null:** no model call and no tool effect; every ordinary task must fail its oracle. An accidental pass marks the suite invalid.
3. **Coin flip:** part 3 uses seeded Bernoulli outcomes solely to verify statistical estimators; it is not an agent accuracy result.
4. **Broken oracle and impossible task fixtures:** both must be identified during validation/triage, not silently scored.

## Adapter and integration boundaries

Do not force Steadyhand's whole-episode loop into a fictitious per-action API. Two explicit seams implement the brief's conceptual `reset`/`step`/`final_state` interface without duplicating existing loops:

- `EnvironmentAdapter.reset(task, seed)`, `step(recorded_or_reference_call)`, and `final_state()` define fresh benchmark state for reference/oracle use. `final_state` returns an immutable, hash-checked `StateSnapshot`.
- `AgentRunner.run(episode, environment, model_broker) -> AgentRunRecord` is the whole-agent seam. `OwnSuiteAdapter` delegates `react` to `run_react_baseline` and plan modes to `run_plan_mode`, with their actual arguments, claims, journals, `only=` filters, and replay. Its environment `step` is not a second route around `SequentialExecutor` or `SecurityGate`.

Toolsmith retains rendering/native parsing/grammars/repair; Steadyhand retains the ReAct loop, validation, recovery, faults, and episode journals; Bulkhead retains policy, approvals, taint, sandboxing, and audit; Tidemark retains optional context/memory configuration and shared runtime telemetry; Waypoint retains all six execution strategies. With Plumbline disabled or not installed, every existing registry, episode id, golden journal, manifest, hash, and replay is unchanged.

Day 7 can add another `AgentRunner` with fresh contexts/namespaces; Day 8 uses model identities and part 3 comparisons; Day 9 consumes volatile telemetry; Day 10 consumes the regression gate. None requires moving tool handlers into Toolsmith.

## Experiment manifest, compatibility, and replay

`PLUMBLINE_MANIFEST_VERSION = 1` and `PLUMBLINE_EPISODE_VERSION = 1` are independent of Waypoint/Steadyhand schema versions. `ExperimentManifest` pins:

```text
run_id, suite/index/fixture/source hashes, ordered tasks, modes, conditions,
trials and seed list, code/harness commit, adapter/driver hashes,
model repo/revision/GGUF sha256/quantization, tokenizer/template/protocol,
llama.cpp tag/help/probes, per-purpose sampling and token limits,
registry/policy/security/approval hashes, context/memory configuration,
per-slot and total context, KV/cache/flash/batch settings,
complete frozen scheduler/CPU/I/O/prefetch shape, sandbox identity,
evidence class (cpu_control|live), local root slug and Drive record slug
```

An `EpisodeKey` hashes `(suite_hash, task_id, mode, condition_id, condition_hash, trial, seed, model_hash, experiment_config_hash)`. Part 1 uses only `clean`; later parts add dimensions without recycling old ids. Changing semantic identity refuses resume and requires a new run id. Local paths and timestamps are not semantic identity.

The experiment record links every child Waypoint/Steadyhand manifest/journal by path and hash. Ordinary replay validates the manifest and artifacts, re-renders contexts, serves every recorded model/user/judge reply by request hash, uses recorded exec/network/memory results, reconstructs fresh in-memory state, and recomputes the state oracle. It starts no server, opens no network socket, launches no sandbox/tool process, writes no persistent memory, and repeats no external effect. Timing, resource, queue, and Drive-lag samples are volatile and excluded from semantic equality.

## Detected T4/L4 capacity and useful-work contract

Use `toolsmith.hardware` and `HardwareEnvelope.detect` for total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, and pinned llama.cpp capabilities. Use `QWEN3_8B`, `QWEN3_PROFILE`, actual GGUF size, model configuration, and measured server probes. Qwen3-8B Q4_K_M is primary. Qwen3.5-9B, Qwen3-14B, AWQ/FP8, or any other model requires a separate explicit profile, tokenizer/protocol checks, and fitting probes.

Starting candidates only: T4 2 agent slots at 16K per slot with small RAM-bounded CPU/I/O pools; L4 4 at 16K with larger bounded pools; tall candidates try 32K with fewer slots. Actual resources decide. Always record:

```text
total_context = per_slot_context * total_slots
```

Reduce slot count before context; `CapacityPlan.with_fit` must continue to reject a changed per-slot context. A required one-slot configuration that cannot fit is `did_not_fit`, with free-resource/model evidence. Never truncate a task or lower its required context to fit. Where the source task permits Tidemark scoped/memory execution, that is a separately labeled pipeline, not a full-history substitute.

Part 2 owns the live runtime. Part 1's fake-envelope CPU tests prove arithmetic and failure behavior only. Later agent, planner, solver, node, user-simulator, compactor, and judge calls share the model-slot semaphore; CPU preparation, tools, and I/O use bounded shared pools. Provisioning and CPU gates overlap, but controlled fitting and paired timings do not share a background build. Drive never blocks model-ready work.

## Notebook cells owned by this part

The planning scaffold has `introduction`, canonical setup, `plumbline-plan`, `plumbline-runtime-notes`, `plumbline-settings`, canonical `steadyhand-runtime`, `plumbline-cpu-gate`, `plumbline-live-notes`, `plumbline-live-status`, canonical stop, and cleanup.

1. Keep `plumbline-cpu-gate` as the real existing-component gate; update its derived status to name part 1 rather than asserting the package remains absent.
2. Add `plumbline-suite-gate` immediately after it: strict suite checks, all store references, sandbox reference evidence or explicit unsupported, and null-agent rejection.
3. Replace `plumbline-live-status` with `plumbline-capacity-probe`, `plumbline-tokenizer-probe`, and `plumbline-agent-smoke`, in that order after `plumbline-live-notes`.
4. The capacity cell uses `plan_capacity`/`fit_capacity`, defines the `stop_steadyhand_runtime` name expected by canonical cleanup, records `did_not_fit`, and never uses older fixed 8K presets as Plumbline's plan.
5. The smoke runs a tiny declared known-task subset through the real adapter, replays it, and labels it unranked live plumbing evidence. Extend `tests/test_notebook_06.py` with real CPU and fake-backed wiring tests.
6. Preserve every shared source and leave stop/cleanup last. No live benchmark result is inferred from a smoke.

## Ordered implementation tasks

1. Implement immutable value types, JSON-compatible YAML loading, source/fixture hashing, and all strict validation diagnostics.
2. Convert all 36 Waypoint tasks, preserving source ids/gold/references/eligibility; add difficulty/cluster/constraint review and the suite index.
3. Implement snapshot factories, state oracles, final-state capture, broken-oracle/impossible controls, and null-agent validation.
4. Implement environment and whole-agent adapters over existing Waypoint runners; prove no tool path bypass and no legacy behavior change.
5. Implement experiment/episode identities, linked records, and read-only replay with exact-field tamper failures.
6. Add fake T4/L4/tall/impossible capacity tests and the notebook suite/probe/smoke cells while preserving shared cells.
7. Run the exact final-tree checks below, then follow the implementation-only publication procedure. Planning documents alone never trigger it.

## Tests

- **Unit:** strict JSON/YAML-subset parsing, every invalid field/path/schema, source/fixture hashes, episode identity, and null/missing denominators.
- **Oracle integration:** every store reference passes; every ordinary null fails; sandbox references execute only behind a proven backend; broken oracles and impossible tasks are flagged.
- **Adapter integration:** each of six modes reaches its existing Waypoint runner with intended task/configuration identity; no handler runs in Toolsmith; unsupported sandbox cells remain listed.
- **Replay/security:** recorded controls reproduce without model/tool/process/network/persistent-memory effects; altered state, refs, hashes, or task ids fail at the exact field; no secrets enter evidence.
- **Runtime:** fake detected envelopes, real model/KV formula inputs, explicit total context, slot shrink at constant 16K/32K, and impossible `did_not_fit`; no GPU-name outcome is presented as a measurement.
- **Notebook:** exact ordered/unique ids, AST parsing, null execution counts/no outputs, canonical shared-cell equality, secret handling, and real execution of both CPU gates.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_plumbline_suite.py tests/test_plumbline_oracles.py \
  tests/test_plumbline_adapters.py tests/test_plumbline_manifest.py tests/test_plumbline_replay.py \
  tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After the part 1 implementation and pre-GPU Handoff are remotely verified, on separate fresh Colab T4 and L4 sessions:

1. Pull the Handoff commit, open `notebooks/06_plumbline.ipynb`, and set only `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive secrets file. Run from the top.
2. Confirm model/GGUF revision and hash, tokenizer/template parity, llama.cpp tag/help/probes, compute capability, free VRAM/RAM/disk, and total-context arithmetic. Other models require separate profiles.
3. Review every fit attempt and server log; confirm slots shrink before context, impossible candidates are `did_not_fit`, and no task/requirement is shortened.
4. Review `plumbline-suite-gate`: source ids, all reference/null outcomes, sandbox support/skips, and evidence hashes. CPU controls are not model results.
5. Inspect `plumbline-agent-smoke` journals and replay before later work; no accuracy or throughput claim attaches to this smoke.
6. Check local-first artifacts and asynchronous Drive copies, disconnect/reconnect, rerun from the top, and confirm exact verified resume with no repeated completed episode or replay side effect.
7. Drain and hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, and retain run ids, suite/manifests, reference/null records, child journals, capacity/parity records, resource samples, and smoke evidence.

## Acceptance criteria

- The 36-task source suite is converted with strict identities, reviewed clusters/difficulty/constraints, and no lost ineligible/unsupported cell.
- Store references and null controls prove non-vacuous oracles; sandbox evidence is either real or explicitly untested/unsupported.
- All modes use existing execution/security/replay interfaces, and Plumbline-off legacy behavior is unchanged.
- Experiment identity and evidence support later crash-safe trials, paired statistics, and no-effect replay without schema ambiguity.
- Both GPUs have a measured legal fit or explicit `did_not_fit`; no target or CPU control is reported as a model result.
- The tested implementation and pre-GPU Handoff are automatically committed/pushed and remote-verified. Part 2 may then start without waiting for GPU acceptance.

## Pitfalls and explicit non-goals

- Do not infer success from final prose, call a reference/null control model accuracy, hide impossible tasks, or let a null pass stand without review.
- Do not invent file tools, run exec on the host, expose gold to the agent, share state/memory across episodes, or weaken Bulkhead approvals.
- Do not parse general YAML with an undeclared package, put secrets in run config, commit generated SQLite/results/snapshots, or turn Drive latency into a model-timing constant.
- No queue/worker pool, perturbation, reliability statistic, public adapter, vLLM runtime, second simulator model, or judge is core scope here.

## Phase delivery and pre-GPU Handoff

This procedure runs only after this part's implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated/user changes and work directly on `main`. Pull only with a clean tree using `git pull --ff-only origin main`.
2. On the exact final tree run the phase-specific tests above, the full suite, every notebook CPU gate, `compileall`, and `git diff --check`. Record counts/skips/results. Remove only generated files created by those checks that are not deliverables. A red check blocks publication.
3. Exclude generated results, models, embeddings, SQLite DBs, blobs, slot snapshots, notebook outputs, raw private prompts/memory, and credentials.
4. Stage exact part-owned paths only with `git add -- <paths>`; never `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic history resolution, or tokens in commands/files/logs.
5. Review `git diff --cached`, run `git diff --cached --check`, and commit `Plumbline: implement part 1 suite and state oracles`. Record the implementation SHA.
6. Atomically write `Plumbline/Handoff.md` before any GPU run with status `pushed_acceptance_pending` (live review pending, not a block on part 2). Name base/implementation/previous-Handoff commits, branch/remote and UTC time; delivered interfaces/invariants/paths/versions; exact CPU commands/counts/skips/compile/diff results; and explicit pending T4/L4 evidence.
7. Include ordered notebook cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; secret-name-only setup, resume, Drive mirroring, and cleanup; the user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable local/Drive paths and restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 2's exact setup, first test/cell, and acceptance gate.
8. Commit only the Handoff as `Plumbline: hand off part 1 for GPU acceptance`, so the implementation SHA is not self-referential. The Handoff's own commit is found with `git log -1 -- Plumbline/Handoff.md`.
9. Push both with `git push origin main` and require `git ls-remote origin refs/heads/main` to equal the local Handoff commit. On rejection/authentication/verification failure stop; no automatic rebase/merge, force, or retry loop.
10. Once remote verification succeeds, part 2 may begin immediately. The user independently reviews GPU outcomes and bugs. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU fix cycle, or separate post-GPU completion status. A later specific issue is a new task.
