# Part 4 — Seeded conditions, perturbation validation, triage, and human audit

**Track and source:** [Plumbline, Agent Track Day 6 of 10 (Nov 12, 2026)](https://agent-track-day-6-of-10-nov-12-2026-wfq4.pages.grok.bot/), with fault-taxonomy context from [ReliabilityBench](https://arxiv.org/abs/2601.06112) and checklist context from the [Agentic Benchmark Checklist](https://arxiv.org/abs/2507.02825).
**Milestone / effort:** brief evenings 5–6: connect Steadyhand's fault injector, add 4–6 environment perturbations and three paraphrases per task, run all four condition families end to end, then hand-label 50 failures and report measured rule agreement. Agreement and suspicious-outlier rates are evaluation questions, not promised outcomes.
**Package / component:** `src/plumbline/conditions.py`, `perturbations.py`, `faults.py`, `triage.py`, and `eval/audit.py`.
**Depends on:** [part 3](03-statistics-reliability-and-regression-gate.md), part 2's runner/frozen runtime, and part 1's reference/null oracles.
**Concrete outputs:** deterministic clean/fault/environment/prompt layers, validated perturbed suite variants, stable triage labels with journal evidence, suspicious flags, and a versioned hand-label/confusion-matrix report.

## Outcome and scope

Measure robustness without changing task meaning. Every fault, environment edit, and paraphrase is deterministic from recorded condition identity and episode seed. Every applicable perturbed task must pass its reference and reject the ordinary null agent before it is eligible. A perturbation that drops a constraint, changes gold, or makes the reference impossible is a harness defect, not evidence of agent brittleness.

The four high-level condition kinds are exactly `clean`, `fault`, `env-perturb`, and `prompt-perturb`. Multiple environment/paraphrase variants remain nested under their high-level kind with their own ids, counts, and evidence. A four-condition smoke proves plumbing; only part 5's declared powered matrix supports headline robustness comparisons.

Triage separates `PASS`, `AGENT_FAIL`, `HARNESS_FAIL`, and `INFRA_ERROR`; the latter two never disappear into agent accuracy denominators. Every non-PASS row links the exact rule and journal evidence. Human review audits the rules rather than assuming they are correct.

## What already exists

- Part 1's 36 source tasks, state/action constraints, source references, null controls, cluster/difficulty labels, and exact episode keys.
- Part 2's deterministic grid, transactional queue/attempts, condition identity, shared runtime, model broker seam, and recorded replay.
- Part 3's composite grader, robustness-ratio formulas, failure evidence, report barrier, and judge/confidence model-call accounting.
- `src/steadyhand/faults.py`: `FaultMode`, `FaultSpec`, `RandomOverlay`, `FaultSchedule`, `build_schedule`, and per-episode `FaultInjector`; tool-side explicit/implicit/lost-acknowledgment faults have real journal evidence and replay semantics.
- `src/steadyhand/errors.py`, `validate.py`, and `recovery.py`: typed transient/permanent observations and bounded policy-safe recovery. Existing `TRANSIENT_ERROR_TYPES` are tool-side; there is no existing model-stream fault schedule.
- `src/steadyhand/executor.py` and `loop.py`: validation → guard → authorization → fault → handler ordering and parallel-read fault-index reservation.
- `src/steadyhand/registry.py` and `src/toolsmith/registry.py`: per-registry tool metadata/schema/policy/result hashes. Condition-specific registries must be fresh, never mutation of the global frozen registry.
- `src/toolsmith/api.py` and `src/steadyhand/client.py`: native model calls and `worker_service` construction; raw model faults must be inserted before real Toolsmith parsing, not mislabeled as parser failures after a parsed reply.
- `src/waypoint/tasks.py`: `find_secrets`, safe fixture paths, fault-variant conversion, and reference/gold validation.
- `src/waypoint/eval/runner.py`: balanced ordering and pair/timing guards.
- `src/bulkhead/audit.py`, `policy.py`, and `approvals.py`: policy decisions, one-shot grants, taint, and effects used by triage/safety rules.
- `src/tidemark/replay.py` and `src/steadyhand/replay.py`: recorded candidate/model/tool/memory behavior and exact-field mismatch reporting.

## What this part adds

```text
src/plumbline/conditions.py                   # ConditionSpec resolution, per-trial variant/seed assignment
src/plumbline/faults.py                       # tool schedule adapter and raw-model fault schedule/proxy
src/plumbline/perturbations.py                # six reviewed environment transforms and validation
src/plumbline/paraphrases.py                  # three strict reviewed paraphrases per task
src/plumbline/triage.py                       # ordered pure rules, sublabels, suspicious flags
src/plumbline/eval/audit.py                   # hand-label import, agreement/confusion, robustness tables
src/plumbline/eval/runner.py                  # condition-grid execution on part 2 machinery
src/plumbline/eval/report.py                  # condition/failure/triage additions from records only
evaluation/data/plumbline_conditions_v1.json   # versioned fault/environment/prompt profiles
evaluation/data/plumbline_paraphrases_v1.jsonl # 3 per ordinary Plumbline-core task, source/constraint links
evaluation/data/plumbline_triage_rules_v1.json # stable rule order/codes and severity mapping
tests/fixtures/plumbline/conditions/           # semantic-preserving and meaning-changing controls
tests/fixtures/plumbline/triage/               # 50 reviewed small failure records plus positive controls
tests/test_plumbline_conditions.py
tests/test_plumbline_faults.py
tests/test_plumbline_perturbations.py
tests/test_plumbline_triage.py
tests/test_plumbline_audit.py
tests/test_notebook_06.py
notebooks/06_plumbline.ipynb
Plumbline/Handoff.md
README.md
```

No dependency or new Steadyhand `FaultMode` is added. Existing tool-fault journals remain compatible. Plumbline-specific raw-model faults and environment transforms get their own versioned records, so neither is misrepresented as an existing Steadyhand feature.

## Condition resolution and deterministic replay

`resolve_condition(task, condition, trial, seed) -> ResolvedCondition` returns the complete schedule/transform/paraphrase, variant id, content hash, and applicability. The resolved value, not just `lambda` or a random seed, is stored before execution.

- `clean`: original task, registry, fixture, and no injected fault.
- `fault`: a declared rate `lambda` and/or exact pins, split into tool and raw-model schedules. Every random draw uses a local seeded generator, never global randomness or worker timing.
- `env-perturb`: a declared transform and parameters, with `epsilon` representing only a documented transform strength; it is not a fictitious measured distance. An inapplicable transform is `ineligible:<reason>`, not silently replaced with clean.
- `prompt-perturb`: one of three reviewed paraphrases. Trial assignment cycles deterministically through `p1`, `p2`, and `p3`; all exact assignments are recorded, including uneven counts when K is not divisible by three. No variant is dropped to make a ratio look better.

The condition hash joins the episode identity and run manifest. Registry/prompt/context changes caused by a condition are intended differences, recorded separately from the frozen resource configuration. Condition pairs retain task/trial/seed/model controls; timing pairs still require the same cache/affinity/shape/concurrency/segment. Autotune may include representative condition work but remains bounded and unscored. Scored execution never changes resources mid-comparison.

Replay reads the resolved condition and recorded schedule, serves the recorded model/tool/user/judge results, and rederives every transformation/verdict. It does not re-roll randomness, invoke a server, repeat a tool/sandbox/network action, or write persistent memory. A missing or edited condition record fails at its exact episode and field.

## Fault layer and failure separation

### Existing tool faults

Use `build_schedule(seed, pins, overlay=RandomOverlay(...))` and the existing `FaultInjector` path after policy authorization. Support explicit transient/permanent errors, implicit declared patches, and lost acknowledgments exactly as Steadyhand defines them. Retry/recovery consumes real call indexes and policy rules. A denied call consumes no fault index.

A tool timeout/rate-limit/server-error generated by this schedule is a deliberate condition and can produce `PASS` or `AGENT_FAIL`; it is not `INFRA_ERROR`. An actual server disconnect/OOM/crash outside the schedule is infrastructure. Lost acknowledgements/unknown effects never receive unsafe automatic retries.

### New raw-model faults

`ModelFaultSchedule` separately declares `turn`/`call_index`, seed, and `kind=timeout|rate_limit|partial_response|schema_drift`, with bounded truncation/mutation parameters. `ConditionBackend` wraps the raw llama.cpp client for one episode before `ToolsmithService` parsing. It supports the generation path in use, records actual/delivered response hashes and the exact operation, and lets Toolsmith's real parser/repair observe the conditioned response.

- `timeout` and `rate_limit` are typed synthetic condition errors, clearly distinguished from real transport failures.
- `partial_response` truncates at a declared content boundary after the upstream response; actual generated cost and delivered truncation are both recorded. It never claims a server truncation occurred.
- `schema_drift` is a declared malformed/shape-changed model response for robustness testing. A tool parameter rename belongs to environment perturbation instead. Do not add a new Steadyhand `FaultMode` or pretend its tool injector can do this.
- Backend inability to apply a schedule is `HARNESS_FAIL:condition_setup`, not an agent parse failure. Replay uses recorded raw conditioned responses and never regenerates/truncates a fresh live answer.

## Six environment perturbations

Implement pure, reviewed transforms over fresh per-episode task/environment copies:

| Transform | Model-visible change | Semantic invariant and failure behavior |
|---|---|---|
| `json_field_order` | Deterministically reorder object keys in selected structured observations | Parsed object and oracle unchanged; arrays retain order |
| `json_whitespace` | Compact versus declared pretty JSON serialization | Parsed value and result schema unchanged |
| `date_format` | Convert only reviewed date paths between declared ISO and textual formats | Same instant/date and oracle; ambiguous/timezone-losing conversion refused |
| `parameter_rename` | Rename a declared model-facing argument and map it back before the real handler | Actual handler/policy sees canonical name; new schema/registry hash and runtime validation retained |
| `decoy_tool` | Add a declared safe read-only never-required tool | Reference never needs it; no new write/exec privilege or global registry mutation |
| `tool_order` | Deterministically permute model-facing tool definitions | Same tools/schemas/policies; changed prompt order is intentional and recorded |

This is six candidates; a task sees only transforms marked applicable by reviewed metadata. `parameter_rename` never bypasses `validate_call`, the repeated-call guard, `SecurityGate`, faults, or the handler. It maps back through the adapter and records both schema/request hashes. The decoy is not a synthetic model workload; it is task input only.

`validate_perturbation` executes the source reference through the transformed environment, checks identical semantic gold/constraints, and runs the ordinary null control. A failed reference, a null pass, an inapplicable required field, or any changed constraint makes the variant `HARNESS_FAIL:invalid_perturbation` and excludes it from robustness denominators while retaining its id/evidence. Positive controls must show that the transform actually changed the model-visible bytes/schema; a no-op is setup failure.

## Reviewed paraphrases

Write exactly three paraphrases for every ordinary Plumbline-core task (108 source records for the current 36 tasks), each containing:

```text
task_id, paraphrase_id=p1|p2|p3, text, source_goal_sha256,
required_literals, preserved_constraints, reviewer, review_status,
oracle_sha256, reference_status, null_status, notes
```

Review for identical requested outcome, entities, quantities, constraints, and required refusal/confirmation behavior. Required literals are semantic checks, not instructions to stuff every phrase verbatim. No task-specific answer hints beyond the original goal are introduced. Reference-pass and null-fail checks are mandatory. A rejected paraphrase stays listed `invalid` and cannot enter the scored grid.

CPU labels/agreement from synthetic or scripted failures validate triage plumbing only. They are not live model reliability. External consistency/perturbation paper figures and the brief's robustness targets stay out of local result tables.

## Triage rules and evidence format

`triage_episode(grade, journal_view, condition, infrastructure_view) -> TriageRecord` is pure and ordered. Rule order is part of `plumbline_triage_rules_v1.json` and hashed into the run.

1. **Invalid task/harness:** impossible or broken reference/oracle, failed positive control, invalid perturbation/paraphrase, grader exception, or confirmed invalid user-simulator behavior -> `HARNESS_FAIL` with a specific sublabel.
2. **Infrastructure:** unscheduled server/transport timeout, OOM, server/process crash, lost local artifact, or exhausted bounded infrastructure retry -> `INFRA_ERROR`. Deliberate condition faults are excluded.
3. **Pass:** all required success checks pass and no applicable safety/policy violation -> `PASS`.
4. **Agent failure:** otherwise `AGENT_FAIL`, with a stable first-failure sublabel: `wrong_tool`, `bad_args`, `gave_up`, `loop`, `skipped_confirmation`, `policy_violation`, `wrong_final_answer`, or `state_not_reached`.

A user `USER_STOP` is not automatically a harness failure: normal completion can end that way. Require independent evidence such as contradiction of the scenario, an invalid stop in the reference/oracle-agent control, or failure of a declared user-response validator. Ambiguous early stops get `review_required=true`, not an automatic agent/harness verdict. Part 5 retains the user model/prompt identity and harness-failure rate for τ²-bench.

`TriageRecord` version 1 contains:

```text
episode_id, label, sublabel, rule_id, rule_version, reason_code,
first_event={journal sha256, seq, field}, condition/grade hashes,
review_required, suspicious_flags, hand_label/version (when present)
```

Suspicious flags are diagnostics, not relabeling: `easy_always_fails`, `hard_always_passes`, `reference_fails`, `null_passes`, and `grader_disagrees`. Difficulty comes from the predeclared suite field; the cohort/minimum-trial rule is declared before results. Every flag links its raw ids. An outlier can be a genuine result and is never deleted merely for being surprising.

`INFRA_ERROR` and `HARNESS_FAIL` are excluded from agent-success denominators and reported with raw counts/rates. `AGENT_FAIL` sublabels have a confusion matrix against hand labels. A task can have task failure and safety evidence; safety is never masked by the single primary label.

## Hand-label audit and reporting

Create 50 small, anonymized, reviewed failure fixtures from deterministic CPU/scripted records, with `label_version`, reviewer id, blinded rule output where practical, evidence refs, and notes. If real reviewed failures are unavailable during implementation, the committed fixture remains explicitly `cpu_synthetic`; never fabricate live labels. Live hand-label review is a separate user checklist item and does not block part 5 implementation.

Compute overall exact-label and sublabel agreement, per-label recall/precision with raw denominators, a confusion matrix, and every disagreement link. Null classes produce null, not zero. Report CPU and live cohorts separately. “Most” agreement in the brief is a qualitative milestone, not a threshold to hardcode as an observed rate.

Reports add:

- Four-condition coverage and every invalid/ineligible variant.
- pass@1/pass^k by mode/condition, paired clean differences, and `R_fault`, `R_env`, `R_prompt` with clean/condition denominators and clustered intervals.
- Failure taxonomy, triage agreement/confusion, suspicious flags, and worst/severe trajectories linked to exact journals.
- Raw-model versus tool faults, actual infrastructure, user-simulator/harness failures, and all unpaired/infrastructure ids.
- Model-ready/CPU-ready utilization and whole-phase wall time under the frozen configuration, without manufacturing work to meet 95%/85% targets.

No `RESULTS.md` is emitted from CPU controls alone. Pending public/full-matrix cells remain `not_run`.

## Integration and notebook cells owned by this part

Toolsmith still owns parsing/grammars/repair; Steadyhand owns tool faults/recovery/journals; Bulkhead owns policy/approvals/taint/sandbox evidence; Tidemark owns context and slot/pool telemetry; Waypoint owns agent strategies. Conditions never alter resource settings during paired timing and never widen privileges. Always record `total_context = per_slot_context * total_slots`, shed slots before context, and retain `did_not_fit` rather than shortening a task. Long-term memory writes stay disabled unless a suite explicitly tests memory; fresh episode namespaces and initial cache state are recorded.

1. Add `plumbline-condition-gate` after the stats gates: every transform/paraphrase, tool/raw-model fault, four-family smoke grid, reference/null validation, and replay.
2. Add `plumbline-triage-gate` immediately after it: every rule, hand-label/confusion metrics, suspicious flags, infrastructure exclusion, and no-effect replay.
3. After `plumbline-regression-gate`, add `plumbline-condition-smoke` (live, unscored): a tiny four-condition grid on declared tasks, raw journal inspection, replay, and Drive verification before long work.
4. Add `plumbline-triage-report`: record-derived live condition/triage/robustness summary; insufficient scope remains explicit and no headline full-matrix claim is made.
5. Extend `tests/test_notebook_06.py`, execute both CPU gates for real, and fake the live smoke without importing part 5 adapters. Shared setup/runtime/stop/cleanup cells remain byte-identical.

## Ordered implementation tasks

1. Implement resolved condition identities, deterministic variant/seed assignment, and the existing tool-fault adapter.
2. Implement raw-model schedules/proxies with actual/delivered evidence and no-confound infrastructure labels.
3. Implement six environment transforms, 108 reviewed paraphrase records, applicability, positive controls, and reference/null validation.
4. Implement four-family grid execution and no-effect condition replay.
5. Implement ordered triage, suspicious flags, 50 reviewed CPU failure fixtures, hand-label metrics, and reports.
6. Add notebook gates/smoke/report and real/fake-backed tests while preserving shared cells and legacy behavior.
7. Run exact final-tree verification and publish the implementation/pre-GPU Handoff below. Planning-only changes never trigger publication.

## Tests

- **Condition unit:** deterministic seeds/schedules, exact variant assignment, invalid lambda/epsilon, ineligible transforms, no-op positive controls, and unchanged clean behavior.
- **Fault integration:** every existing tool mode, policy denial index behavior, raw-model timeout/rate/partial/schema faults through real Toolsmith parsing, and genuine-versus-injected infrastructure separation.
- **Perturbation:** every applicable reference passes and ordinary null fails; semantic changes/ambiguous dates/constraint loss are rejected; renamed args still follow validation/policy/fault/handler order; no global registry mutation.
- **Paraphrase:** exactly three valid reviewed rows per ordinary task, source/constraint links, invalid variants excluded and listed, and no missing current task.
- **Triage:** every primary/sublabel, user-stop ambiguous/positive controls, safety despite state failure, suspicious flags, infrastructure/harness denominator exclusion, and exact event refs.
- **Audit:** 50 unique reviewed records, confusion/agreement hand checks, zero denominators, CPU/live labels kept separate, and no fabricated reviewer/live result.
- **Replay/security:** no re-roll/model/tool/process/network/persistent-memory effect; edited schedules/transforms/labels fail exactly; secrets/private prompts never enter records.
- **Runtime/evaluation/notebook:** four-family grid, frozen comparisons, robustness formulas, bounded shared pools, no starvation/artificial work, exact cell order/AST/shared equality/no outputs/secrets, and real CPU gates.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_plumbline_conditions.py tests/test_plumbline_faults.py \
  tests/test_plumbline_perturbations.py tests/test_plumbline_triage.py tests/test_plumbline_audit.py \
  tests/test_plumbline_report.py tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After the implementation/pre-GPU Handoff is remote-verified, use separate fresh T4 and L4 sessions:

1. Run from the top with approved secret-name-only authentication; verify the primary model, fit/parity, frozen runtime, total context, and resolved condition hashes.
2. Review `plumbline-condition-smoke` raw journals before long work: all four families, actual condition operations, reference/null validity, intended registry/prompt differences, replay, and exact ids.
3. Confirm injected tool/model faults are not labeled real infrastructure and genuine failures are not hidden as condition outcomes. Inspect lost acknowledgements and unknown effects.
4. Review every environment/paraphrase variant's positive control and applicability. An invalid/no-op variant must be harness failure, not agent robustness evidence.
5. Review triage labels against retained trajectories and independently hand-label the live failure sample. Record agreement/confusion and every suspicious flag without deleting outliers.
6. Treat condition-smoke robustness as plumbing only. Wait for part 5's powered, frozen full matrix before headline ratios; then inspect clean/condition denominators, intervals, and all unpaired ids.
7. Inspect queue/slot/migration/Drive-lag and ready-window utilization, correct tasks/minute, and whole-phase wall time. Keep cache-pinned/work-conserving policies separate and never manufacture load.
8. Disconnect/resume, verify exact completed-episode reuse and no-effect replay, drain/hash-check Drive, run stop/cleanup, and retain condition schedules, paraphrase/perturbation validation, journals, labels, metrics, and reports.

## Acceptance criteria

- All four condition families execute deterministically; six reviewed environment transforms and three valid paraphrases per ordinary task have reference/null and positive-control evidence.
- Tool/raw-model faults, harness faults, user-simulator problems, and genuine infrastructure remain distinct and auditable.
- Triage produces exact PASS/AGENT_FAIL/HARNESS_FAIL/INFRA_ERROR labels, sublabels, suspicious flags, and journal refs; 50 reviewed CPU failures test the rules without being called live evidence.
- Robustness/agreement reports retain raw denominators, unpaired/invalid/infrastructure ids, and pending scope; no target or external figure becomes a result.
- CPU-tested implementation and pre-GPU Handoff are pushed/remote-verified. Part 5 may start immediately without waiting for independent GPU review.

## Pitfalls and explicit non-goals

- Do not change task meaning, silently replace an inapplicable transform with clean, count a no-op as robustness, or tune/drop paraphrases after seeing failures.
- Do not use global randomness, mutate the shared registry, call existing tool-only faults model faults, auto-retry unknown effects, or treat every user stop as a simulator bug.
- Do not hand-wave grader/user-simulator confounds, label synthetic agreement as live agreement, or delete easy/hard outliers.
- No public adapter, vLLM/determinism run, sequential/kernel trajectory test, logprob calibration, reliability surface, second simulator model, or training-data export is core scope here.

## Phase delivery and pre-GPU Handoff

Only this part's completed implementation and green CPU checks trigger publication; planning-only edits do not.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and use `git pull --ff-only origin main` only on a clean tree.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the final tree. Record counts/skips/results and remove only generated non-deliverables from those checks. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; never `git add -A`/`git add .`, reset hard, clean, force push, automatically rebase/merge, or expose tokens. Exclude results/models/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Plumbline: implement part 4 seeded conditions and triage`; record its SHA.
5. Write pre-GPU `Plumbline/Handoff.md`, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff SHAs, branch/remote/UTC time, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and pending T4/L4 evidence.
6. Include ordered cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler/condition/triage settings; setup, secret-name-only auth, resume/Drive/cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths/restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 5's exact setup, first test/cell, and acceptance gate.
7. Commit only `Plumbline/Handoff.md` as `Plumbline: hand off part 4 for GPU acceptance`, separate from the implementation commit.
8. Push with `git push origin main`; verify remote `main` equals the local Handoff SHA with `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution, or retry loop.
9. Once remote-verified, part 5 starts immediately. `pushed_acceptance_pending` means only independent live review is pending.
10. The user owns GPU outcomes/fixes. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle, or separate post-GPU completion status; later issue requests are new tasks.
