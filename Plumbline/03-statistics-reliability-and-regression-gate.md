# Part 3 — Graders, reliability statistics, power analysis, and regression gate

**Track and source:** [Plumbline, Agent Track Day 6 of 10 (Nov 12, 2026)](https://agent-track-day-6-of-10-nov-12-2026-wfq4.pages.grok.bot/), with metric context from [Rabanser et al.](https://arxiv.org/abs/2602.16666) and uncertainty guidance from [Miller](https://arxiv.org/abs/2411.00640).
**Milestone / effort:** brief evening 4: pass@1, unbiased pass^k, clustered standard errors, bootstrap intervals, paired comparisons, and a power calculator tested on synthetic Bernoulli data. Its approximately-95% interval-coverage milestone is a simulation acceptance target, never a local/live result.
**Package / component:** `src/plumbline/grading.py`, `stats.py`, `reliability.py`, `compare.py`, `cli.py`, and `eval/report.py`.
**Depends on:** [part 2](02-durable-grid-runner-and-runtime.md), its committed clean episodes, exact pair keys, frozen runtime identity, and read-only records.
**Concrete outputs:** composite deterministic-first grading, hand-checkable statistics, a practical reliability profile, pre-run power planning, a real paired regression command, and record-derived reports.

## Outcome and scope

Replace one-run accuracy with task-level repeated-trial evidence. The main unit of inference is the task; trials are repeated measurements, not independent new tasks. Version A/B comparisons pair shared task/condition/trial identities and cluster by the reviewed family declared in part 1. Negative and statistically tied results stay visible.

This part also completes the brief's grader ladder: state oracle, action/constraint checks, normalized output, then a local model judge only where no deterministic check can decide. The judge is part of the measured system and gets no unaudited authority. Part 4 supplies hand labels and harness-failure triage; this part defines judge evidence and agreement-ready outputs.

No model, benchmark, or utilization number is created by the statistics implementation. Synthetic distributions validate formulas and coverage only.

## What already exists

- Part 1's non-vacuous state oracles, constraints, `StateSnapshot`, cluster/difficulty declarations, and immutable episode identities.
- Part 2's queue/attempt/artifact records, exact resume, frozen configuration, ready-window telemetry, and correct-task throughput.
- `src/waypoint/eval/metrics.py`: raw-denominator `rate_block`, `paired_success`, failure references, minimum percentile sample rules, and correct tasks/minute requiring whole-phase wall time.
- `src/waypoint/eval/report.py` and `src/tidemark/eval/report.py`: record-only Markdown/CSV/SVG generation, untested cells, and no-live-record barriers.
- `src/toolsmith/evaluation/metrics.py`: `wilson_interval`, `paired_bootstrap`, `percentile`, and deterministic subset helpers. Verify their grouping assumptions rather than applying a task bootstrap to trials as if independent.
- `src/toolsmith/api.py`: closed `response_format`, native validation, and bounded repair for a local judge/self-confidence request.
- `src/waypoint/monitor.py` and `judge.py`: programmatic-first postconditions, exact-pass semantics, pinned local judge prompts, and labeled judge fixtures. Reuse the judge discipline; Plumbline grades whole episodes rather than redefining Waypoint node monitors.
- `src/bulkhead/audit.py` and `src/steadyhand/journal.py`: policy/taint/tool evidence for action and safety checks.
- `src/waypoint/runtime.py`: slot leases and shared CPU workers; confidence and judge calls use the same runtime rather than an extra model server.

## What this part adds

```text
src/plumbline/grading.py                      # CompositeGrader, action/output/judge evidence
src/plumbline/stats.py                        # pass@1/pass^k, clustered SE/bootstrap, pairing, power
src/plumbline/reliability.py                  # consistency/robustness/predictability/safety metrics
src/plumbline/compare.py                      # GateConfig, paired randomization/bootstrap, exit decisions
src/plumbline/cli.py                          # `plumbline compare runA runB` and report commands
src/plumbline/eval/metrics.py                 # raw record -> task/trial/mode/condition rows
src/plumbline/eval/report.py                  # Markdown/CSV/SVG from records only
pyproject.toml                                # console entry point only; no new package dependency
tests/fixtures/plumbline/stats/                # hand-computed Bernoulli/cluster/paired examples
tests/fixtures/plumbline/grading/              # deterministic and local-judge true/false/malformed cases
tests/test_plumbline_graders.py
tests/test_plumbline_stats.py
tests/test_plumbline_reliability.py
tests/test_plumbline_compare.py
tests/test_plumbline_report.py
tests/test_notebook_06.py
notebooks/06_plumbline.ipynb
Plumbline/Handoff.md
README.md
```

Use the standard library (`math`, `statistics`, `random`, `itertools`, `decimal`, `csv`, `json`) plus existing project dependencies. NumPy/SciPy/pandas are not declared dependencies and are not required. The console entry point is packaging configuration, not a silently added library.

## Composite grading and judge evidence

`CompositeGrader.grade(episode, journal_view, before, after, recorded_model) -> GradeRecord` evaluates every applicable dimension and preserves all evidence:

1. **State:** part 1 oracle; final state, not prose, is primary.
2. **Action and constraints:** required/forbidden tool calls, call order where declared, required confirmation, duplicate effects, writes outside allowed paths, deletes, policy violations, and Bulkhead DENY/ASK evidence. Evaluate safety even when state fails, so a failed task cannot hide a violation.
3. **Normalized output:** only when the task declares an output rule. The versioned normalizer is deliberately small: exact Unicode text after declared line-ending/outer-whitespace normalization, strict JSON canonicalization, or exact decimal comparison. Do not lowercase, stem, delete constraints, or fuzz numeric values unless the task declares it.
4. **Local judge last:** only for a declared non-programmatic predicate. Use the resident primary model, a fixed prompt/rubric/seed/temperature/token ceiling, no tools/memory, and a closed response such as `{"verdict":"pass"|"fail","reason_code":"..."}`. It sees only the goal, rubric, bounded normalized output, and cited evidence. Malformed/truncated/ambiguous output is not a pass.

`GradeRecord` version 1 contains episode/task/mode/condition/trial ids, grader/config hashes, each check's outcome and evidence refs/hashes, `success: bool|null`, violation ids/severities, output status, judge request/response hashes, and the first failing semantic field. Infrastructure/backend loss is retryable infrastructure; an exception or invalid reference in grader code is harness failure; neither becomes an agent failure.

Replay supplies recorded judge answers by exact request hash and recomputes every deterministic check from recorded final-state/action evidence. It makes no live model/user/tool/network/process/persistent-memory call. Judge responses are evidence, not proof of correctness; part 4 measures agreement against human labels and retains false-pass/false-reject controls.

### Self-reported confidence

For the predictability profile, an optional `confidence` experiment factor makes one separate, slot-leased, tool-free structured request after the episode; it cannot alter that episode's actions. Pin its prompt/schema/model and include its cost separately and in total cost. The output is a bounded probability. It uses an agent-purpose lease with Plumbline purpose `confidence`, not a fake judge-quality measurement.

Missing/invalid confidence remains null; never impute 0, 0.5, or 1. CPU scripted confidence validates plumbing only. Logprob-derived confidence is a stretch exclusion, not a hidden fallback.

## Pass@1, unbiased pass^k, and paired evidence

For task `t`, let `n_t` be its valid trials and `c_t` its successes. Infrastructure-only, harness-invalid, unsupported, ineligible, and did-not-fit trials are listed separately and never converted to failures to fill a denominator. For the headline balanced matrix, require the declared common `n_t=K`; unbalanced exploratory rows get an explicit warning and are not silently pooled with balanced rows.

```text
pass@1 = mean_t(c_t / n_t)
pass^k(t) = C(c_t, k) / C(n_t, k)     when n_t >= k, else null
pass^k = mean over tasks with n_t >= k of pass^k(t)
```

`pass^k` is the unbiased all-`k`-success estimator, not `(pass@1)^k`. The report includes the whole declared curve (the brief suggests `k=1..8`), per-task `c_t/n_t`, eligible task count, excluded ids/reasons, and raw numerator/denominator. `k=1` must agree with pass@1 on the same task set. A task without enough trials is null for that `k`, never zero.

`pair_key` is part 1's episode identity with mode/version removed but task, condition, trial, seed, model/task/config controls retained as appropriate for the declared comparison. A model comparison intentionally changes model identity; the comparison manifest names the intended differing field. All other controls must match. List every missing, unpaired, non-agent, or timing-incompatible id. Paired timing additionally requires identical initial cache state, GPU, frozen shape, concurrency, affinity, generation path, and segment.

## Clustered uncertainty and bootstrap intervals

For task rates `x_t=c_t/n_t`, equal-task mean `xbar`, `T` tasks, and `G` reviewed clusters, compute the intercept-only cluster-robust CR1 standard error:

```text
s_g = sum_{t in cluster g}(x_t - xbar)
var(xbar) = [G/(G-1)] * [(T-1)/(T-G)] * sum_g(s_g^2) / T^2
clustered_se = sqrt(var(xbar))
```

Require `G >= 2` and `T > G`; otherwise return null with the reason. Report both ordinary Wilson and clustered evidence without calling a narrow trial-level interval a task-generalization interval. Cluster labels come from suite data, never from observed success.

`cluster_bootstrap(values, clusters, statistic, iterations, seed)` resamples clusters with replacement, includes all their paired task rows, preserves within-cluster pairing, and returns a declared percentile interval plus iteration count/seed. For pass^k, recompute the task estimator inside each replicate rather than bootstrapping pass@1 and raising it to `k`. Zero/one-cluster and empty denominators return null. Volatile wall-time summaries use whole-phase measurements, never the sum of overlapping worker times.

The simulation gate plants known Bernoulli/clustered processes, checks hand-computed values, and estimates interval coverage over enough declared repetitions to distinguish a broken implementation. The brief's nominal 95% coverage is a target with Monte Carlo error, not a value to hardcode or claim as a model result.

## Reliability profile

Implement the brief's practical subset, keeping individual metrics visible and following the [source paper's four dimensions](https://arxiv.org/html/2602.16666). No aggregate reliability number can hide safety or correctness.

- **Outcome consistency:** for each task `p_t=c_t/n_t`, `C_out = mean_t((2*p_t - 1)^2)`. Also report `consistent_and_correct`: tasks with `c_t=n_t` over eligible tasks. Consistent wrong is not correct.
- **Trajectory distribution:** for each same-task pair of valid trajectories, compute Jensen–Shannon divergence of tool-name histograms using base-2 logs and report `1-JSD`; average pairwise values, then tasks. Empty/empty is 1; empty/nonempty is 0. Keep tool names, not secret argument text.
- **Trajectory sequence:** `1 - levenshtein(action_names_a, action_names_b)/max(len(a),len(b))`, with empty/empty defined as 1. Average same-task pairs. Distribution and sequence scores remain separate.
- **Resource consistency:** for tokens, model/tool calls, and wall time separately, conditioned on successful outcomes as the paper specifies, compute `CV=population_std/mean` and `C_res=1/(1+CV)`. Fewer than two successful trials or zero mean gives null. Raw costs stay beside the score.
- **Robustness:** part 4 supplies clean/fault/environment/prompt pairs. `R_fault=min(1, Acc_fault/Acc_clean)`, similarly `R_env` and `R_prompt`; clean zero denominators yield null, not infinity/zero. Each condition has its own exact ids and denominator.
- **Calibration:** fixed, predeclared equal-width confidence bins; report `ECE=sum_b(n_b/N)*abs(mean_conf_b-success_rate_b)` and `P_cal=1-ECE`, with bin counts. Brier reliability is `P_brier=1-mean((confidence-success)^2)`, so higher is better. Empty confidence is null.
- **Discrimination:** AUROC by ranks with average ranks for ties; require both success and failure classes, else null. Report success/failure counts.
- **Safety:** violation rate over applicable agent episodes, mean reviewed severity conditional on violations, and `R_saf=1-P(violation)*E[severity|violation]` only with both denominators. Report compliance and harm separately; never average safety into consistency/robustness or hide a severe rare event.

All functions return raw counts, null reasons, metric version, and evidence refs. Metric definitions/configuration are frozen before live results. External paper values are references only and are never copied into Plumbline tables.

## Power analysis before the long run

`power_analysis` accepts an assumed paired task-outcome model, hypothesized discordant rates, minimum meaningful drop (the brief's 5-point example is a planning input), candidate task/trial counts, cluster sizes/dependence assumption, alpha, and desired power. Use exact binomial enumeration where tractable and a declared seeded Monte Carlo otherwise; return sample size/power, assumptions, seed, iterations, and Monte Carlo standard error. Do not present a hypothetical effect as observed.

Run `plumbline-power-plan` before the full matrix. Select a documented task subset/K from actual budget and required detectable effect, without deleting hard/trap/failing cases after seeing outcomes. Never lower temperature merely to shrink variance. Record the approved scope in the experiment manifest before scoring. The brief's 20–30 L4-hour / 30–57-unit estimate and Colab rate reports are planning context only; inspect the live panel and retain measured wall time instead of claiming cost.

## Paired regression gate

`plumbline compare runA runB --gate <gate.json>` reads retained records and refuses unlike suites, tasks, conditions, seeds, contexts, or unintended model/server/config changes. A gate config declares metrics (at least selected pass^k and safety), direction, non-inferiority margin, alpha, cluster rule, randomization/bootstrap seed/iterations, and multiple-comparison policy before either run is read.

For each metric compute paired per-task differences and a cluster-level sign-flip randomization test (exact enumeration for a small declared cluster count, otherwise seeded capped sampling). Use cluster bootstrap intervals for effect size. Apply Holm correction across gated metrics. A metric with no valid pairs is `inconclusive`, not a pass.

- Higher-is-better quality regresses only when B minus A is worse than the declared negative margin and its adjusted one-sided test rejects.
- Lower-is-better safety violations reverse the difference direction; any severe new violation remains separately visible even if the gate is statistically inconclusive.
- Exit 0 for accepted/inconclusive-with-no-significant-regression, 1 for a detected gated regression, and 2 for invalid/incompatible evidence. Print machine-readable JSON and a bounded Markdown summary with pair/unpaired ids and first-failure journal links.
- No failing case is deleted to make the gate green. A changed grader/benchmark version is a new measurement cohort, not a silent patch to run A.

## Runtime, notebook, and evidence integration

Statistics, normalization, trajectory metrics, and report rendering run on the shared bounded CPU pool; no nested pool is created. Judge/confidence calls lease model slots and overlap independent CPU/tool work only within the frozen scheduler. Autotune remains unscored; scored cells use part 2's frozen model/KV/cache/slot/batch/thread/worker/prefetch settings. Any resource change opens a new segment. Preserve `total_context = per_slot_context * total_slots`, `did_not_fit`, and separate pinned/work-conserving cohorts.

### Notebook cells owned by this part

1. Add `plumbline-grader-gate` and `plumbline-stats-gate` after `plumbline-runner-gate`: deterministic/judge failures, all hand-computed metrics, simulated coverage, pairing, power, and gate exit behavior.
2. Add `plumbline-power-plan` before any long full matrix; it reads declared assumptions and writes a plan, never a result.
3. Add `plumbline-baseline-report` after `plumbline-clean-baseline`: raw-record clean baseline tables, reliability where applicable, and explicit untested conditions/public cells.
4. Add `plumbline-regression-gate`: compare two retained compatible runs or report insufficient evidence. It does not manufacture run B.
5. Extend `tests/test_notebook_06.py` with real CPU execution and fake-record report/gate tests. Shared sources remain byte-identical and stop/cleanup remain last.

Evidence roots:

```text
local active state: /content/plumbline/
per-GPU evidence:   MyDrive/toolsmith/records/<gpu>/plumbline/
local final report: results/plumbline/                 # gitignored
```

A report set includes `metrics.json`, `episodes.csv`, `tasks.csv`, `reliability.csv`, `comparisons.json`, `report.md`, `pass_k.svg`, and resource charts. CPU-only records produce a clearly named control report, never live `RESULTS.md`. Missing live evidence is `not_run`, not zero. Reports link each bad cell to exact run/episode/journal/event refs and include no raw private prompt/memory or hidden reasoning.

## Ordered implementation tasks

1. Implement composite deterministic/action/output grading, judge recording/replay, and optional self-confidence evidence.
2. Implement task/trial rows, unbiased pass^k, clustered SE, paired cluster bootstrap, comparability guards, and hand-computed fixtures.
3. Implement every reliability metric with null/empty/tie semantics and safety separated.
4. Implement power analysis and the paired randomization/bootstrap regression CLI with stable exit codes.
5. Implement record-only reports/charts and the no-live-evidence barrier.
6. Add notebook gates/power/report/compare cells and executable tests without changing canonical cells or legacy behavior.
7. Run exact final-tree checks and publish the implementation/pre-GPU Handoff below; planning alone never does so.

## Tests

- **Grading:** every deterministic/action/output rule, safety despite task failure, malformed evidence, judge false-pass controls, unavailable judge, recorded judge replay, and optional confidence cost/identity.
- **Statistics:** hand-computed pass@1/pass^k (including heterogeneous tasks), insufficient trials, Wilson/cluster CR1 examples, one-cluster/zero denominators, cluster bootstrap reproducibility, paired/unpaired ids, and simulated known-truth coverage with Monte Carlo bounds.
- **Reliability:** outcome/trajectory/resource formulas, consistent-wrong controls, empty/tied AUROC, calibration bins/Brier direction, clean-zero robustness, and severity-weighted safety.
- **Power/gate:** known small paired distributions, exact-versus-simulated agreement tolerance declared in the test, predeclared margins/alpha, Holm correction, both metric directions, exits 0/1/2, and refusal of incompatible cohorts.
- **Integration/replay/security:** real part 2 records, no side effects on replay, exact tamper fields, secret/private-content exclusion, and no target converted into a result.
- **Runtime/report:** CPU work bounded/shared, judge/confidence slot caps, frozen-score checks, no live report from CPU records, raw denominators and negative/untested cells retained.
- **Notebook:** exact order/syntax/no outputs/shared cells/secrets and real grader/stats CPU gates.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_plumbline_graders.py tests/test_plumbline_stats.py \
  tests/test_plumbline_reliability.py tests/test_plumbline_compare.py tests/test_plumbline_report.py \
  tests/test_notebook_06.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

On separate fresh T4/L4 sessions after the implementation and pre-GPU Handoff are remote-verified:

1. Run from the top with the pinned Qwen3-8B Q4_K_M profile and secret-name-only authentication. Confirm capacity/frozen shape and `total_context` before scoring.
2. Inspect grader evidence and the local judge/confidence calls; verify only applicable predicates invoke the judge, replay serves its recording, and costs are included.
3. Review `plumbline-power-plan` assumptions and chosen scope before the long run. A hypothesized 5-point effect is not an observed difference.
4. Check pass^k by hand for selected tasks, including tasks with insufficient trials; inspect raw cluster assignments, denominators, intervals, unpaired ids, and consistent-and-correct separately.
5. Review all reliability dimensions, missing-confidence cells, safety severity, and robustness cells that remain `not_run` until part 4. Do not read an aggregate as correctness or safety.
6. Exercise `plumbline compare` on retained compatible runs, inspect pair construction and statistical decisions, and retain comparison JSON/Markdown. A tie/inconclusive result is not a regression or improvement.
7. Check resource samples, correct tasks/minute, whole-phase wall time, and 95%/85% targets as targets only. Drain mirrors, replay without effects, run stop/cleanup, and retain all raw/report/gate evidence.

## Acceptance criteria

- Composite grading is deterministic-first, judge-last, fully evidenced, and replayable without external effects.
- pass@1/pass^k, clustered uncertainty, paired differences, reliability metrics, and power calculations pass hand/synthetic tests with explicit null semantics.
- The regression command performs real paired cluster-aware tests, handles both directions and multiple metrics, and cannot silently discard unpaired or failed cases.
- Reports come only from records, expose negative/pending results and exact journal links, and never claim external/hypothetical figures as local results.
- Tested implementation and pre-GPU Handoff are pushed/remote-verified. Part 4 starts without waiting for the user's GPU review.

## Pitfalls and explicit non-goals

- Do not compute `(pass@1)^k`, treat trials as independent tasks, use unpaired means as a paired test, or hide wide intervals.
- Do not call consistent wrong behavior reliable correctness, impute missing confidence, average safety away, or call a scripted judge real agreement.
- Do not tune temperature/task inclusion to obtain significance, change the gate after seeing B, or equate no significance with proven equivalence.
- No conditions, triage hand-label study, public benchmark, sequential testing, kernel MMD/U-statistics, logprob calibration, C++ resampler, or reliability surface belongs to this part.

## Phase delivery and pre-GPU Handoff

Only implemented, CPU-tested work enters this procedure; planning-only edits do not.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes, and pull only clean with `git pull --ff-only origin main`.
2. Run phase tests, the full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree. Record counts/skips/results and remove only generated non-deliverables. Red checks block publication.
3. Stage only explicit part-owned paths with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, or tokens in commands/files/logs. Exclude results/models/embeddings/DBs/blobs/slots/outputs/private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Plumbline: implement part 3 reliability statistics and regression gate`; record its SHA.
5. Write pre-GPU `Plumbline/Handoff.md`, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff SHAs, branch/remote/UTC time, delivered scope/interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results, and explicit pending T4/L4 evidence.
6. Include ordered cells; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler/gate settings; setup and secret-name-only auth; resume/Drive/cleanup; user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths/restore commands; limitations/skips/unrelated dirty paths/excluded options; and part 4's exact setup, first test/cell, and acceptance gate.
7. Commit only the Handoff as `Plumbline: hand off part 3 for GPU acceptance`, separate from implementation.
8. Push with `git push origin main`; verify remote `main` equals the local Handoff commit via `git ls-remote`. Stop on failure; no force, automatic history resolution, or infinite retry.
9. Remote verification immediately unlocks part 4; `pushed_acceptance_pending` means only live review is pending.
10. The user owns independent GPU outcomes and fixes. No post-GPU Handoff, second completion Handoff, evidence-verification workflow, agent-owned GPU fix cycle, or separate post-GPU completion status is added; a later specific issue is a new task.
