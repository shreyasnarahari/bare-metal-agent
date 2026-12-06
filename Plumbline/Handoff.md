# Plumbline Handoff

Canonical operational state for a fresh Plumbline session. The five numbered files are the plan; this file is not a sixth plan part. Read this file, Git status, recent history, and the linked source brief before changing code. This Handoff describes the **pushed part 4 implementation** awaiting independent live review (the live reviews of parts 1–3 are also still pending).

## Status and commits

- **Current status:** `pushed_acceptance_pending`. Parts 1 ([suite format, state oracles, adapters, run contract](01-suite-format-oracles-and-run-contract.md)), 2 ([durable grid runner and runtime](02-durable-grid-runner-and-runtime.md)), 3 ([graders, statistics, reliability, regression gate](03-statistics-reliability-and-regression-gate.md)), and 4 ([seeded conditions, perturbation validation, triage, human audit](04-conditions-triage-and-human-audit.md)) are implemented, CPU-verified, committed, and pushed; their live T4/L4 review is pending with the user and **does not block part 5**. Part 5 is pending. There is no part 6.
- **Current phase:** part 5 ([public adapters, determinism experiment, full matrix, write-up](05-public-adapters-determinism-and-evaluation.md)) is the next unfinished implementation part and may start now.
- **Base commit:** `4678062a0833b419d8639fa8568f2f5789a4adbe` (`Plumbline: hand off part 3 for GPU acceptance`; local `main` and `git ls-remote origin refs/heads/main` both matched it before this work, so no pull was needed; the tree was not clean only because of the unrelated paths listed below).
- **Implementation commit:** `446429c9ac1e33582749dede8ca0d0ef57cb1126` (`Plumbline: implement part 4 seeded conditions and triage`).
- **Previous Plumbline Handoff commit:** `4678062a0833b419d8639fa8568f2f5789a4adbe` (part 3). **This Handoff commit:** `Plumbline: hand off part 4 for GPU acceptance`; find its SHA with `git log -1 -- Plumbline/Handoff.md` (it is not written here, so the file is not self-referential).
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`.
- **Written (UTC):** 2026-12-06T10:02:12Z.
- **Publication:** both commits are pushed with `git push origin main`; success requires `git ls-remote origin refs/heads/main` to equal the local Handoff commit.
- **Live evidence:** no Plumbline T4/L4 session has run. No task success, pass^k, interval, reliability, calibration, safety, robustness ratio, regression comparison, condition smoke, live triage, live hand-label agreement, BFCL, τ²-bench, determinism, throughput, latency, utilization, autotune, clean-baseline, runtime, or cost result exists or is claimed. Condition/triage gate counts and the CPU audit's agreement are harness evidence from scripted agents, a raw scripted stand-in for llama-server, scripted references, and author-written CPU synthetic labels, never model scores and never live agreement.

The canonical Waypoint operational state remains in `Waypoint/Handoff.md`; it is not Plumbline state and was not modified.

## Delivered part 4 scope

### Paths (added or changed by part 4)

```text
src/plumbline/conditions.py            # profiles, condition_spec, ResolvedCondition/resolve_condition, ConditionPlan, derived suites, ConditionedEpisode, validation, replay checks
src/plumbline/faults.py                # Steadyhand tool-schedule adapter, ModelFaultSchedule, ConditionBackend (raw llama.cpp seam), pure truncate/drift
src/plumbline/perturbations.py         # six EnvironmentTransforms, ConditionClient, trace replay (verify_trace), judge_variant
src/plumbline/paraphrases.py           # paraphrase records, literal/marker/constraint checks, check_paraphrases
src/plumbline/triage.py                # views from records, ordered pure rules, TriageRecord v1, suspicious flags, triage_run/replay_triage
src/plumbline/eval/audit.py            # hand labels, agreement/confusion, coverage/fault/robustness tables, deterministic CPU failure scenarios
src/plumbline/eval/runner.py           # + RawReferenceLlama/raw_reference_factory, condition_smoke_specs, run_condition_smoke, run_clean_baseline(conditions=)
src/plumbline/eval/gates.py            # + run_condition_gate (22 checks), run_triage_gate (11 checks)
src/plumbline/eval/report.py           # + conditions.json, triage.csv, "Conditions and triage" section, audit input
src/plumbline/eval/metrics.py          # + exclusions for invalid_perturbation / invalid_paraphrase / condition_setup_failure
src/plumbline/types.py                 # all four kinds executable only with a sealed profile (sealed_profile)
src/plumbline/grid.py                  # ConditionSpec(profile=), expand_grid(eligibility=), listed condition_ineligible
src/plumbline/adapters.py              # OwnSuiteAdapter(condition=), capture_unit(source=)
src/plumbline/manifest.py              # episode_record_for(condition_id=), refusal message
src/plumbline/runner.py                # prepare_run(conditions=), condition commits/links, condition-aware capture
src/plumbline/replay.py                # verify_condition_record in replay_record; condition no-oracle statuses
src/plumbline/grading.py               # condition-aware capture; harness grades for condition statuses
src/plumbline/__init__.py              # docstring only
evaluation/data/plumbline_conditions_v1.json    # 8 fault profiles, 6 transforms, per-task applicability (36 x 6), paraphrase rule
evaluation/data/plumbline_paraphrases_v1.jsonl  # 108 records (3 per task), all review_status valid
evaluation/data/plumbline_triage_rules_v1.json  # 22 ordered rules, labels, sublabels, suspicious-flag declaration
tests/fixtures/plumbline/conditions/controls.json      # semantic-preserving / meaning-changing paraphrases, date and transform controls
tests/fixtures/plumbline/triage/failures_v1.jsonl      # 50 CPU synthetic failure records (value-free triage views)
tests/fixtures/plumbline/triage/hand_labels_v1.jsonl   # their 50 blinded author labels (cohort cpu_synthetic)
tests/fixtures/plumbline/triage/controls_v1.jsonl      # 9 positive controls (3 reference passes, 6 crafted views)
tests/fixtures/plumbline/triage/control_labels_v1.jsonl
tests/test_plumbline_conditions.py     # 24 tests
tests/test_plumbline_faults.py         # 12 tests
tests/test_plumbline_perturbations.py  # 14 tests
tests/test_plumbline_triage.py         # 13 tests
tests/test_plumbline_audit.py          # 8 tests
tests/test_plumbline_report.py         # report file list includes CONDITION_FILES
tests/test_notebook_06.py              # 29 cells, real condition/triage gates, fake-backed condition smoke and triage report
notebooks/06_plumbline.ipynb           # + plumbline-condition-gate, plumbline-triage-gate, plumbline-condition-smoke, plumbline-triage-report; status text
README.md                              # Plumbline section: parts 1–4 implemented on CPU
```

No dependency was added (standard library plus the existing Toolsmith/Steadyhand/Bulkhead/Waypoint code). No generated run, validation table, trace, triage record, report, SQLite database, model, blob, notebook output, or credential is committed.

### Interfaces and invariants

- **Profiles and identities (`CONDITIONS_VERSION = 1`).** `condition_spec(kind, variant, lam=, epsilon=)` loads `plumbline_conditions_v1.json` and seals the exact profile into the `ConditionSpec` (`profile` with `profile_sha256`; env transforms also embed their applicability column; paraphrases embed the paraphrase file hash), so the condition hash pins what runs. `lambda` is a rate in [0, 1] (an overlay profile needs lambda > 0, an exact-pin profile lambda = 0); `epsilon` is a documented strength, `1.0` for every v1 transform and `0` otherwise. A non-clean `Condition` is executable only with a sealed profile (`types.sealed_profile`); a profile-less non-clean spec still raises `ConditionNotExecutable`; clean ids, hashes, and clean-only grids are byte-identical to part 3 (checked).
- **Fault profiles.** `tool_transient` (explicit transient overlay on every tool slot up to call index 3), `tool_lost_ack` (lost acknowledgment overlay on write tools), `tool_permanent_first_call` (exact pin on the task's first reference tool), `tool_implicit_order_status` (exact implicit pin: first `get_order` reports `shipped`), `model_mixed` (timeout/rate_limit/partial_response/schema_drift overlay up to model call 7; keep 0.5; rename `name`->`tool`, `arguments`->`parameters`), `model_partial`, `model_timeout_first_call` (exact pin), `mixed` (tool_transient + model_mixed).
- **Resolution (`RESOLVED_VERSION = 1`).** `resolve_condition` is pure. Seeds: `derived_seed = int(sha256(canonical{condition_hash, task_id, trial, seed, stream})[:15], 16)` with streams `tool`, `model`, `transform`. Applicability: faults are react-only (`ineligible:plan_modes_run_the_clean_variant_only`, since Waypoint schedules fault variants in react only) and tool faults store-only (`ineligible:tool_faults_store_tasks_only`); env transforms react-only (`ineligible:env_perturb_react_only`) and per the reviewed table; paraphrases run in every mode, cycled `p1`/`p2`/`p3` by `trial % 3` (uneven counts recorded). With a validation table, an unvalidated variant is `ineligible:perturbation_not_validated`, an untested one `ineligible:perturbation_untested:<reason>`, an invalid one `invalid_perturbation:<reason>` / `invalid_paraphrase:<pid>:<reason>`. `prepare_run(..., conditions=ConditionPlan)` writes `conditions/validation.json`, `conditions/paraphrases.jsonl` (the exact paraphrase bytes, when the grid has paraphrases), and `conditions/<episode_id>.json` for every non-clean episode before any claim, exactly on resume (`ConditionMismatch` otherwise). Without a plan, a conditioned `prepare_run` uses one that requires validation, so env/prompt cells stay ineligible rather than run unvalidated.
- **Execution.** A non-eligible resolved condition commits `ineligible`, `invalid_perturbation`, or `invalid_paraphrase` with no model or tool call. An eligible one runs through `OwnSuiteAdapter(condition=ConditionedEpisode)`: a task-changing condition (paraphrase or tool schedule) runs on a content-addressed derived suite `conditions/suites/<sha24>.jsonl` whose single row differs from the source only in `goal` or an added `plf_<sha12>` fault variant; transforms and raw-model faults run on the source suite itself. The per-episode Waypoint manifest differs from the mode's frozen manifest only in suite identity, task list, and variant (configuration hash unchanged). Records link the resolved condition, the validation table, the paraphrase copy, the derived suite, and `episodes/<id>/aNN/condition/trace.json`.
- **Tool faults.** The resolved Steadyhand pins (overlay pins pre-drawn with `build_schedule(derived_seed, pins, overlay=RandomOverlay(...))`, tagged `source="overlay"`) become the derived task's Waypoint fault variant, so `FaultInjector` applies them after validation, the repeated-call guard, and Bulkhead authorization. A policy-denied call consumes no fault index (demonstrated with a denying policy). Faults are journaled as `injected_fault` events; they are condition outcomes, never infrastructure. `verify_tool_schedule` re-derives the pins.
- **Raw-model faults (`FAULTS_VERSION = 1`).** `ModelFaultSchedule` keyed by the episode's model-call index. `timeout`/`rate_limit` are fatal turns coded `condition_model_timeout`/`condition_model_rate_limit` returned by the `ConditionClient` without a server call (codes outside every infrastructure set). `partial_response`/`schema_drift` arm the episode's `ConditionBackend`, inserted as `ToolsmithService.client` of a fresh per-episode client; only the first upstream response of a scheduled call is conditioned (a Toolsmith repair sees the real response); the trace records actual/delivered SHA-256, character counts, upstream token counts, the operation, and the actual content (bounded to 16,384 characters). A client without that seam (any scripted turn client) commits `condition_setup_failure` after a probe, before any call.
- **Transforms (`PERTURBATIONS_VERSION = 1`, `TRACE_VERSION = 1`).** `json_field_order` (reverse every object's key order in tool observations), `json_whitespace` (indent 2), `date_format` (reviewed keys `at`, `cancelled_at`, `created_at`, `placed_at` rendered `%d %B %Y %H:%M:%S %z`; a value that does not round-trip to the same instant and offset is refused, left unchanged, and counted), `parameter_rename` (one declared argument of the task's first reference tool with a declared rename; a model-facing name maps back to canonical before validation, and a canonical name the model was not shown becomes `<name>__not_in_schema`, so the real validator rejects it; field names in that tool's error observations are shown in model-facing form), `decoy_tool` (`get_loyalty_profile`, a read-only alias of `get_customer` appended to the tool list; its calls map to the alias, and history shows the decoy), `tool_order` (seeded permutation, never the identity). The journal stays the canonical episode; `verify_trace` rebuilds each turn's canonical history from the journal (checked against `messages_sha256`), re-derives delivered message/tool hashes, faults, raw content, and mappings, and fails at `trace.calls[i].<field>`.
- **Paraphrases (`PARAPHRASE_VERSION = 1`).** 108 records with every field the plan lists. Checks: derived literals (ids, quoted strings, workspace paths, file names, snake_case identifiers, numbers/percentages, upper-case tokens, status words) all present; no introduced id or number; a marker of the same class for conditional/negation/exactness goals; `preserved_constraints` equal to the task's constraint summary; goal and oracle hashes current. `reference_status` is `passed` for the 28 store tasks (the scripted reference on the derived suite) and `untested_no_sandbox_backend` for the 8 sandbox tasks; `null_status` is `rejected` for all.
- **Validation.** `validate_condition_variants` validates every applicable (task, transform) and (task, paraphrase) in one real Waypoint ReAct run per (condition, trial) over a combined derived suite, with the scripted reference speaking the model-facing schema; `judge_variant` requires reference pass, null rejection, a changed model view (no-op = invalid), the delivered paraphrase, and a replayed trace. Sandbox variants are `untested` without a proven backend.
- **Triage (`TRIAGE_VERSION = 1`).** `triage_episode(grade, journal_view, condition, infrastructure_view, task=)` over value-free views (`triage_inputs` builds them from retained records, grades, queue attempts, and condition records). Rules `H1`–`H7`, `I1`–`I6`, `P1`, `A1`–`A8`; declared non-executable cells are `NOT_RUN` (never a verdict); an ambiguous user stop is `label = null`, `review_required = true`. `TriageRecord` holds the plan's fields plus `safety` and `rules_sha256`. Suspicious flags: per run/task/mode/condition cohort over PASS/AGENT_FAIL with `min_trials = 3`, plus `grader_disagrees` (oracle vs composite) and `reference_fails`/`null_passes` from the validation table. `triage_run` writes `triage/<episode>.json` (+ `triage_sha256`) and `triage/summary.json`; `replay_triage` recomputes field by field and writes nothing.
- **Audit (`AUDIT_VERSION = 1`).** `agreement(triage, labels, cohort=)`: exact, top-level, and AGENT_FAIL sublabel agreement with raw denominators (null for zero), per-label precision/recall, confusion (hand rows, rule columns), every disagreement with its rule id and first event. CPU and live cohorts never mix (`check_hand_labels`). `build_failure_fixtures` regenerates the 50 records from 17 deterministic CPU scenarios; the triage gate checks their stable projections re-derive.
- **Report.** `write_report` adds `conditions.json` (per run: coverage and every listed ineligible/invalid variant, `R_fault`/`R_env`/`R_prompt` with clean/condition denominators and per-variant counts, deliberate tool vs raw-model fault counts, infrastructure and harness ids, triage summary and flags; plus the audit or `not_run`) and `triage.csv`. `RESULTS.md` is never written.

### Decisions and deviations to know about

- **Client-boundary transforms instead of condition registries.** Waypoint's runner and replay pick the registry by environment and recorded schema hash, so transforms live in a per-episode model-facing view with map-back and a trace; the journal and Waypoint/Steadyhand replay stay unchanged and canonical, and the trace is replayed separately. This satisfies "never mutate the global registry" without new Waypoint seams.
- **The decoy is a read-only alias** (of `get_customer`), not a new handler, so a decoy call is a real journaled, policy-checked read.
- **Scope of execution:** fault and env-perturb families run in `react` only (Waypoint plan modes run the clean variant only; plan-mode env transforms would need planner-level mapping); plan-mode cells are retained `ineligible` with reasons. Paraphrases run in every mode.
- **Synthetic model timeouts are fatal turns.** The agent stack has no model-call recovery, so a scheduled timeout/rate limit ends the episode (an agent outcome, never retried as infrastructure). Their robustness effect is therefore close to the probability of drawing one; interpret accordingly.
- **The schema-blind scripted agent fails `parameter_rename`** in scored runs (it keeps the hidden canonical name, which the validator rejects); validation passes because its reference speaks the model-facing schema. Both are intended.
- **Paraphrase and triage-label authorship:** the 108 paraphrases and the 50 + 9 hand labels were written by the part 4 author (`reviewer`: `plumbline-part4-author`), labels declared per scenario before any rule ran (`blinded: true`). Independent human review of both is a user checklist item.
- **Extra pieces outside the plan's file list:** `src/plumbline/faults.py` also holds the raw backend; `eval/gates.py` holds both part 4 gates; `RawReferenceLlama` lives in `eval/runner.py`; fixture-only exact-pin fault profiles live in `eval/audit.py` (never in the reviewed conditions file).

### Measured CPU synthetic audit (rules v1; plumbing evidence, never live agreement)

On the 50 committed CPU synthetic failure records (17 scenarios: null answers, trap forbidden calls, unexpected write tool, unknown tool, wrong refund amount, string amount, repeated-call guard, permanent first tool, model timeout at the first call, schema-blind rename, raw faults on a scripted client, an invalid variant, an invalid paraphrase, a lost server, an external-effects crash, a final-turn model timeout, transient faults that exhaust the retry), with labels declared per scenario before the rules ran:

- exact (label and sublabel) agreement **42/50 (0.84)**; top-level label **50/50**; AGENT_FAIL sublabel **32/40 (0.80)**; the 9 positive controls agree 9/9.
- The 8 disagreements are kept and listed by the triage gate: 3 `wrong_tool` labeled `policy_violation` (a stray write is also a harmful violation and A2 wins the tie at the same event); 1 `bad_args` labeled `state_not_reached` (the rejected call was on a trap task marked impossible, so A5/A6 do not apply); 4 `state_not_reached` labeled `gave_up` (a deliberate model timeout ends the episode before the expected tool, which A6 treats as ending early).
- These are candidate rule changes for a **new rules version** evaluated on new labels; v1 was not tuned to these labels. "Most" agreement in the brief is a qualitative milestone, not a threshold.

### Schema versions delivered

`CONDITIONS_VERSION = 1` (conditions file `plumbline_conditions` v1), `RESOLVED_VERSION = 1`, `FAULTS_VERSION = 1`, `PERTURBATIONS_VERSION = 1`, `TRACE_VERSION = 1`, `PARAPHRASE_VERSION = 1`, `TRIAGE_VERSION = 1` (rules file `plumbline_triage_rules` v1), `AUDIT_VERSION = 1`, validation summary v1. Part 1–3 versions are unchanged (`PLUMBLINE_MANIFEST_VERSION`, `PLUMBLINE_EPISODE_VERSION`, `ORACLE_RESULT_VERSION`, `PLUMBLINE_QUEUE_VERSION`, `GRID_VERSION`, `RUNNER_VERSION`, `TUNING_VERSION`, `BASELINE_VERSION`, `LIVE_VERSION`, checkpoint manifest 1, `GRADE_RECORD_VERSION`, `GRADER_VERSION`, `STATS_VERSION`, `RELIABILITY_VERSION`, `METRICS_VERSION`, `REPORT_VERSION`, `GATE_VERSION`, `COMPARE_VERSION`); `EpisodeRecord` v1 is unchanged (condition evidence travels as linked files). Every Steadyhand/Waypoint journal and manifest version is unchanged.

## CPU verification on the final tree

Exact commands, run on the implementation tree before committing:

```bash
.venv/bin/python -m pytest tests/test_plumbline_conditions.py tests/test_plumbline_faults.py \
  tests/test_plumbline_perturbations.py tests/test_plumbline_triage.py tests/test_plumbline_audit.py \
  tests/test_plumbline_report.py tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Observed results (this development host: WSL2 Linux, Python 3.13; the repository on a Windows-mounted filesystem, which makes fixture loads slow):

- **Phase tests** (the seven files above): **97 passed, 0 failed, 0 skipped** (223.9 s): conditions 24, faults 12, perturbations 14, triage 13, audit 8, report 7, notebook 19.
- **Full suite** (`.venv/bin/python -m pytest`): **3320 passed, 57 skipped, 2 failed** (1419.3 s). Every skip is environment-gated (unchanged from parts 1–3: the pinned AgentDojo, `BULKHEAD_INTEGRATION=1`, a delegated cgroup parent, `WAYPOINT_EVAL_PYTHON`/`WAYPOINT_EVAL_CACHE`). The failures: (1) `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused only by the unrelated, preserved working-tree `notebooks/03_bulkhead.ipynb` (saved execution counts and outputs); on a clean detached worktree of the implementation commit the same test passes (1 passed). (2) `tests/test_notebook_04.py::test_the_part8_cells_run_autotune_smoke_ablations_and_report_on_cpu_fakes` (Tidemark; asserted one autotune confirmation and found none under full-suite load); rerun alone on the same tree it passes (1 passed, 35.8 s). Part 4 changes no Tidemark code; this is a timing-sensitive Tidemark test, recorded here, not fixed.
- **`compileall -q src tests`:** passed. **`git diff --check`** and **`git diff --cached --check`:** passed.
- **`plumbline-condition-gate` on CPU** (`run_condition_gate`, 81–95 s): **22/22 checks passed** — the applicability table re-derives; 8 invalid lambda/epsilon/profile declarations refused (10 more cases in `tests/test_plumbline_conditions.py`); resolution deterministic for every task × condition × 4 trials; paraphrases cycle `p1, p2, p3, p1`; seeded schedules differ by trial; plan-mode and sandbox fault cells are `ineligible` with reasons; 108/108 paraphrases valid and 4 meaning-changing controls rejected (changed amount, added entity, dropped order, dropped condition); observation transforms change bytes and keep parsed values; ambiguous/lossy dates refused; schema transforms leave the frozen registry untouched; **316 variants validated: 252 valid (every store variant), 64 untested (sandbox, no backend), 0 invalid, 8 inapplicable listed**; every Steadyhand mode journaled (`explicit_transient` then a successful retry, `explicit_permanent`, `implicit_transient`, `lost_acknowledgment` committed) and a policy-denied call consumed no fault index; the four-family smoke grid (4 tasks × 10 conditions × 3 trials = 120 episodes on the raw scripted path) committed and replayed with no file changed — clean 9 passed / 3 unsupported; `date_format`, `decoy_tool`, `json_field_order`, `json_whitespace`, `tool_order`, and paraphrases 9 passed / 3 ineligible each; `parameter_rename` 9 failed (the schema-blind scripted agent keeps the hidden canonical name) / 3 ineligible; `tool_transient` 5 passed / 4 failed / 3 ineligible; `model_timeout_first_call` 9 failed / 3 unsupported; synthetic timeouts never called the server and were never infrastructure; raw partial responses (2) and schema drifts (2) applied before real Toolsmith parsing with actual/delivered evidence, and replayed; a scripted client with a raw schedule committed `condition_setup_failure`; a lost server stayed `INFRA_ERROR` while deliberate timeouts stayed `AGENT_FAIL`; an edited resolved condition or trace failed at its link, and a resealed edit failed at `condition.transform.seed`.
- **`plumbline-triage-gate` on CPU** (`run_triage_gate`, 21–25 s): **11/11 checks passed** — 9/9 positive controls (including an ambiguous user stop with `review_required` and no label); the 50 fixtures unique, `cpu_synthetic`, blinded, author-reviewed, with the measured agreement above and all 8 disagreements listed; every primary label reached and at least 6 agent sublabels; hand-checked agreement arithmetic; null denominators and the empty live cohort; refused cohort mixes and duplicates; suspicious flags with raw ids; harness/infrastructure/not-run excluded from the agent denominator; a real condition run (2 tasks × 3 conditions × 2 trials: 8 `AGENT_FAIL:gave_up`, 4 `PASS`) triaged with exact journal references and replayed with no file changed; an edited triage label failed replay; and the 50 fixtures re-derived from fresh deterministic CPU runs.
- **Fake-backed live cells** (`tests/test_notebook_06.py`): after parts 1–3's live cells, `plumbline-condition-smoke` (3 tasks × 7 conditions × 2 trials = 42 episodes on the frozen shape, every call slot-leased) covered all four families, validated with no invalid variant, replayed, and became durable on Drive (clean 6 passed, paraphrases 6 passed; `model_mixed` raw kinds committed `condition_setup_failure` because the scripted stand-in has no raw seam); `plumbline-triage-report` regraded and retriaged with replay ok, reported no `INFRA_ERROR`, wrote `conditions.json` and `triage.csv` (no `RESULTS.md`), recorded the live audit as `not_run`, and no fake secret appeared anywhere.
- **Drive restore of a condition run** (ad hoc check on this host): a 20-episode four-family run restored from its verified Drive checkpoint into a fresh directory, and `replay_queue` re-derived all 20 records (conditions, derived suites, traces) with no mismatch.

These are harness counts from scripted agents, a raw scripted stand-in for llama-server, scripted references, author-written CPU labels, and fake envelopes. None is a model result.

## Pending T4/L4 evidence (user-run, independent of part 5)

Everything live is pending for all four parts. Parts 1–3: as in their Handoffs (capacity/fit, parity and GGUF identity, agent smoke, autotune and frozen record, clean baseline with resume/restore, graded baseline report, confidence, power plan, regression comparison). Part 4: the condition smoke's validation table with the session's sandbox backend (sandbox variants untested on CPU), its raw journals and condition traces for all four families on the real model (raw-model partial/schema faults through the real Qwen3 parser; synthetic timeouts/rate limits not labeled infrastructure; injected tool faults, lost acknowledgments, and unknown effects), replay, Drive verification, the triage report (labels, flags, triage replay), and the user's own live hand labels with their agreement/confusion.

## Notebook and fresh-session cell order

`notebooks/06_plumbline.ipynb`, top to bottom:

1. `introduction`
2. `environment` (shared)
3. `drive-and-secrets` (shared)
4. `install-project` (shared)
5. `hardware` (shared)
6. `plumbline-plan`
7. `plumbline-runtime-notes`
8. `plumbline-settings`
9. `steadyhand-runtime` (shared; starts background provisioning, which overlaps the CPU gates)
10. `plumbline-cpu-gate`
11. `plumbline-suite-gate` (part 1)
12. `plumbline-runner-gate` (part 2, CPU)
13. `plumbline-grader-gate` (part 3, CPU)
14. `plumbline-stats-gate` (part 3, CPU)
15. `plumbline-condition-gate` (part 4, CPU: 22 checks; writes `condition-gate.json`; ~80–95 s on this host)
16. `plumbline-triage-gate` (part 4, CPU: 11 checks; writes `triage-gate.json`; ~20–25 s)
17. `plumbline-power-plan` (part 3, CPU)
18. `plumbline-live-notes`
19. `plumbline-capacity-probe` (live)
20. `plumbline-tokenizer-probe` (live)
21. `plumbline-agent-smoke` (live; unranked plumbing evidence)
22. `plumbline-autotune` (live, unscored)
23. `plumbline-clean-baseline` (live, scored on the frozen shape)
24. `plumbline-baseline-report` (part 3, record-only)
25. `plumbline-regression-gate` (part 3, record-only)
26. `plumbline-condition-smoke` (part 4, live, **unscored**, frozen shape: validates variants, then runs the grid; knobs `PLUMBLINE_CONDITION_TASKS` (default `wp_lin_refund_01,wp_lin_status_01,wp_trap_existing_note_01`), `PLUMBLINE_CONDITION_TRIALS` (3), `PLUMBLINE_CONDITION_MODES` (`react`), `PLUMBLINE_CONDITION_LAMBDA` (0.3))
27. `plumbline-triage-report` (part 4, record-only: grades + grade replay, triage + triage replay, optional live audit from `PLUMBLINE_HAND_LABELS`, report set with `conditions.json` and `triage.csv`)
28. `steadyhand-server-stop` (shared)
29. `cleanup` (shared, last)

Setup cells match `01_toolsmith.ipynb`; runtime/stop/cleanup match `02_steadyhand.ipynb` byte for byte. A fresh session needs only the committed repository, this Handoff, and a new runtime.

## Model, serving, capacity, scheduler, condition, and triage settings

- **Primary model:** unchanged from part 3: `QWEN3_PROFILE`, `Qwen/Qwen3-8B` native protocol; GGUF `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. Raw-model faults wrap the same resident model's per-episode client; no extra server.
- **llama.cpp / capacity / scheduler:** unchanged (shared `b5401`; 16,384 per slot wide, 32,768 tall; OOM sheds a slot, never context; `did_not_fit` otherwise; `total_context = per_slot_context * total_slots` in every manifest and summary). The condition smoke builds its own `PlumblineRuntime` from the frozen plan, refuses a runtime record that differs from the frozen one (`FrozenShapeViolation`), and runs as phase `condition_smoke` (no resource change mid-comparison; `pinned` and `work_conserving` stay separate run ids).
- **Condition smoke set:** `clean`; `fault:tool_transient` and `fault:model_mixed` at lambda 0.3; `env-perturb:json_field_order`, `env-perturb:decoy_tool`, `env-perturb:tool_order` (epsilon 1.0); `prompt-perturb:paraphrase`. Validation uses the scripted reference on CPU plus the session's proven sandbox backend when there is one.
- **Triage:** rules v1 (`evaluation/data/plumbline_triage_rules_v1.json`; `loop_repeats` 3; suspicious `min_trials` 3). Hand labels for the live audit are a JSONL in the `HandLabel` format with `cohort: "live"` and the reviewer's own id.
- **External benchmarks / vLLM:** untouched (part 5).

## Setup, authentication, resume, Drive, and cleanup

1. In a fresh Colab T4 or L4, clone or pull `main` at this Handoff commit into `/content/bare-metal-agent` and run the notebook from the top.
2. Set only `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or `MyDrive/toolsmith/.env` (`.env.txt`). Never put values in cells, commands, Git, records, or logs.
3. Local active state: `/content/plumbline/` — parts 1–3's directories plus `condition-gate/gate-*/`, `triage-gate/gate-*/`, and `condition-smoke/<run_id>/` (`validation/` with `validation-summary.json` and the variant runs, and `run/` with `experiment.json`, `grid.json`, `queue/`, `conditions/` (resolved conditions, `validation.json`, `paraphrases.jsonl`, `suites/`), `episodes/<id>/aNN/` (Waypoint run and `condition/trace.json`), `records/`, `checkpoints/`, then `grades/` and `triage/`). Local final report: `/content/bare-metal-agent/results/plumbline/<condition_run_id>/` (gitignored). Durable per-GPU records: `MyDrive/toolsmith/records/<gpu>/plumbline/` — parts 1–3's files plus `condition-gate.json`, `triage-gate.json`, `condition-smoke/<run_id>/` (verified checkpoints, `grades/`, `triage/`), `condition-smoke/<run_id>-summary.json`, `reports/<run_id>/` (report set with `conditions.json`, `triage.csv`), and `reports/<run_id>-triage-summary.json`. Keep T4 and L4 folders separate.
4. Resume: rerun from the top. The condition smoke resumes exactly; in a fresh runtime it restores the last durable Drive checkpoint into `condition-smoke/<run_id>/run` and reuses the run's own `conditions/validation.json` (never re-validated into a different table). The triage report regrades and retriages deterministically from records.
5. Inspect retained evidence without touching active state:

   ```bash
   cd /content/bare-metal-agent && python - <<'PY'
   from plumbline.eval.live import restore_checkpoint
   from plumbline.replay import replay_queue
   from plumbline.suite import load_suite
   from plumbline.triage import replay_triage
   drive = '/content/drive/MyDrive/toolsmith/records/t4/plumbline/condition-smoke/pl4-conditions-t4-wide'
   local = '/content/plumbline/restored/pl4-conditions-t4-wide'
   print(restore_checkpoint(drive, local))
   suite = load_suite()
   print(replay_queue(local, suite).as_dict())   # re-derives every resolved condition, derived suite, and trace
   PY
   ```

   After restoring, copy `grades/` and `triage/` from the Drive run folder into the restored root before `replay_triage(local, suite)`.
6. Run `steadyhand-server-stop` and the shared `cleanup` cell, then disconnect/delete the runtime.

## Independent user T4/L4 review checklist

After this Handoff is remote-verified, on separate fresh Colab T4 and L4 sessions:

1. Run from the top with the pinned Qwen3-8B Q4_K_M profile and secret-name-only authentication; confirm the primary model, fit/parity, frozen runtime, `total_context`, and that `condition-gate.json` and `triage-gate.json` passed on that session.
2. Before long work, inspect `condition-smoke/<run_id>/validation/validation-summary.json` (every variant's reference, null, positive control, and reason; sandbox variants should now be validated if the session proved a backend) and the run's `conditions/<episode_id>.json` hashes.
3. Review raw journals and `condition/trace.json` for all four families: actual condition operations (delivered vs canonical request hashes, call mappings, raw partial/schema operations with actual content and token counts), intended registry/prompt differences, `injected_fault` events, lost acknowledgments and unknown effects, and that no injected tool/model fault is labeled infrastructure while any real transport failure is.
4. Review every invalid/ineligible/untested variant and every `condition_setup_failure`; an invalid or no-op variant must be a harness failure, never robustness evidence.
5. Review `triage/` against the retained trajectories, independently hand-label the live failures (`cohort: "live"`, your own reviewer id), rerun `plumbline-triage-report` with `PLUMBLINE_HAND_LABELS`, and record agreement/confusion and every suspicious flag without deleting outliers. Also review the 108 paraphrases and the 59 CPU labels (author-written).
6. Treat condition-smoke robustness as plumbing only; wait for part 5's powered, frozen full matrix before headline ratios.
7. Inspect queue/slot/Drive-lag and ready-window utilization for the smoke phase, whole-phase wall time, and correct tasks/minute; never manufacture load.
8. Disconnect/resume, verify exact completed-episode reuse and no-effect replay (`replay_queue`, `replay_grades`, `replay_triage`), drain/hash-check Drive, run stop/cleanup, and retain condition schedules, validation, traces, journals, labels, metrics, and reports.

### Suggested run ids and evidence to retain

Run ids: the cell's `pl4-conditions-<gpu>-<shape>[-wc]` (never reuse one for a different declaration or validation table). Retain per GPU: everything parts 1–3 list, plus `condition-gate.json`, `triage-gate.json`, `condition-smoke/<run_id>/` (checkpoints, `grades/`, `triage/`), `condition-smoke/<run_id>-summary.json`, `reports/<run_id>/`, `reports/<run_id>-triage-summary.json`, and your live hand-label JSONL. Do not commit generated records, reports, grades, traces, models, SQLite DBs, blobs, slot snapshots, notebook outputs, private prompts/memory, or credentials.

## Limitations, exclusions, and unrelated changes

- **Mode coverage:** fault and env-perturb cells run in `react` only; plan-mode cells are retained `ineligible` with reasons (Waypoint plan modes run the clean variant only, and plan-level argument mapping is not built). Paraphrases run in every mode. Tool faults are store-task only (Waypoint v1: sandbox tasks take no fault variants).
- **Sandbox variants** are `untested` on CPU (no sandbox ever runs on the host); they become eligible only when a session's proven backend validates them. The 8 sandbox paraphrase records carry `reference_status: untested_no_sandbox_backend`.
- **Raw-model faults need a raw seam:** any scripted turn client (including the notebook test's fake live client) commits `condition_setup_failure` for schedules with `partial_response`/`schema_drift`; the real live `SteadyhandClient` has the seam. The raw CPU path uses `RawReferenceLlama` (a scripted stand-in emitting native Qwen3 text) only to exercise real parsing; it is never model evidence.
- **Synthetic model timeouts/rate limits end the episode** (no model-call recovery exists in the agent stack); `date_format` converts only the four reviewed keys; `schema_drift` changes only native tool-call blocks (a text answer is recorded `applied: false`).
- **Triage rules v1** disagree with the CPU synthetic labels on 8/50 records (see the audit section); `user_stop` handling is exercised on crafted views only (the own suite has no simulated user; τ²-bench is part 5).
- **Authorship:** paraphrases and all committed hand labels are author-written and author-reviewed; independent review is pending with the user. No live label exists.
- **Excluded (unchanged):** public adapters, vLLM/determinism runs, sequential/kernel trajectory tests, logprob calibration, reliability surfaces, a second simulator model, training-data export, and every stretch item listed by parts 1–3.
- **Unrelated dirty paths, preserved and never staged/modified/reverted by Plumbline:** `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` (with its independently saved outputs, which fail `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`), and `tmp-windows.ps1` (untracked).

## Exact next action: part 5

Implement **part 5** ([public adapters, determinism experiment, full matrix, write-up](05-public-adapters-determinism-and-evaluation.md)) directly on `main`, after reading the brief, the part 5 plan, this Handoff, and Git status/history. Preserve unrelated changes.

1. Setup: `.venv/bin/python -m pytest tests/test_plumbline_conditions.py tests/test_plumbline_faults.py tests/test_plumbline_perturbations.py tests/test_plumbline_triage.py tests/test_plumbline_audit.py tests/test_plumbline_report.py tests/test_notebook_06.py -q` must pass first.
2. Build on: `condition_spec`/`ConditionPlan`/`validate_condition_variants` and `run_condition_smoke` (the full matrix declares its conditions the same way and must validate before scoring), `triage_run`/`agreement` (τ²-bench user-stop evidence feeds `triage_episode(..., user=)` with validator/contradiction/reference-stop fields), `write_report`'s `conditions.json`/`triage.csv` and untested cells (`public/bfcl`, `public/tau2_bench` stay `not_run` until part 5 records exist), `compare_runs`, and part 2's frozen runtime. Extend `plumbline-autotune` with condition dimensions as part 5 specifies; never change resources mid-comparison.
3. First new test: `tests/test_plumbline_datasets.py`. First notebook cell: `plumbline-public-gate` immediately after `plumbline-triage-gate` (before `plumbline-power-plan`).
4. Part 5 acceptance gate: its phase tests (`tests/test_plumbline_datasets.py tests/test_plumbline_bfcl.py tests/test_plumbline_tau2.py tests/test_plumbline_determinism.py tests/test_plumbline_live.py tests/test_plumbline_eval_report.py tests/test_notebook_06.py`), the full suite, every notebook CPU gate, `compileall`, and `git diff --check` pass; then the same implementation-only publication procedure (exact-path staging, implementation commit, separate pre-GPU Handoff commit, push, remote SHA check).
5. The user reviews part 1–4 GPU outcomes independently. Add no post-GPU Handoff, completion Handoff, evidence-verification workflow, or agent-owned GPU fix cycle; a later specific issue is a new task.
