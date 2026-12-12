# Part 6 — Paired M8, public/forgetting suites, latency, and write-up

**Track and source:** [Whetstone, Agent Track Day 8 of 10 (Nov 14, 2026)](https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/).
**Milestone / effort:** brief M8 (2 days): full Plumbline A/B and ablations, public benchmarks, forgetting suite, latency and record-derived report. External 8–12-L4-hour evaluation estimates and all target improvements remain planning context, never local results.
**Package / component:** `src/whetstone/eval/`, isolated public/forgetting drivers, the pre-registered gate, and record-only reporting in `notebooks/08_whetstone.ipynb`.
**Depends on:** [part 5](05-adapter-export-and-serving.md): every served artifact and frozen per-profile runtime; [part 3](03-teacher-data-decontamination-mix-and-packing.md): sealed ablation data; [part 1](01-run-contract-model-profiles-and-m0-baselines.md): M0 and the pre-registered holdout/gate.
**Concrete outputs:** paired K=5 model/grammar/artifact matrix, rank/data/abstention ablations, BFCL/When2Call/τ² evidence, MMLU-Pro/GSM8K/IFEval/held-out-chat checks, compatible latency pairs, final regression verdict and `RESULTS.md` only from retained live records.

## Outcome and scope

Answer whether the tuned student is genuinely better, merely better at syntax, or worse in ways that matter. The primary evidence is paired task/seed/trial behavior and final state, not training loss, grammar-hidden formatting, or a compelling example. The selected tuned-4B must satisfy the pre-registered non-inferiority, family, abstention and safety gates before shipment; a loss, regression or inconclusive result is a valid experimental outcome and is never rewritten as a win.

The declared model axis is base-4B, base-8B-no-think, base-8B-think, bf16-LoRA-4B, QLoRA-4B and QLoRA-8B upper bound. Other axes are rank {8,32,128}, data size {1k,4k,16k}, own/public/mix, abstention 0%/10%, grammar on/off and adapter-over-Q4/merged-Q4/merged-Q8. These are predeclared one-factor-at-a-time arms around the frozen main configuration, not a silently exploding Cartesian product. Unsupported bf16, model, artifact or concurrency cells remain `unsupported`/`did_not_fit` and are not dropped.

## What already exists

- Part 1's M0, holdout and pre-registered gate; part 3's data arms; part 4's trained ablations; part 5's actual served artifacts and per-artifact frozen configurations.
- `src/plumbline/eval/runner.py`: repeated clean grids, K trials, slot-leased brokers, exact resume and raw wall/utilization summaries.
- `src/plumbline/grading.py`: final-state/action/safety grades and recorded local-judge replay; malformed judge output never becomes a pass.
- `src/plumbline/stats.py`: unbiased pass^1/3/5, Wilson and cluster-robust intervals, paired bootstrap, sign-flip tests, Holm correction and hypothetical power planning.
- `src/plumbline/compare.py`: `GateConfig`, `MetricGate`, `compare_runs`, `compare_metric`, `pair_rows`, compatibility and non-inferiority/regression/inconclusive decisions. Existing timing compatibility intentionally excludes model changes; Whetstone adds a separate cross-model timing contract.
- `src/plumbline/eval/report.py`: live-evidence barriers and record-only CSV/JSON/Markdown/SVG patterns. CPU controls never produce a live `RESULTS.md`.
- `src/plumbline/eval/broker.py`, `runner.py`: bounded recording broker, public unit runner and `replay_public_run` with no driver/model/tool/network on replay.
- `src/plumbline/eval/bfcl.py`, `tau2.py`, `drivers/`: pinned multi-turn/memory and airline/retail adapters, official-verdict recomputation and user/grader confound classification.
- `src/toolsmith/evaluation/bfcl_adapter.py`, `bfcl_runner.py`: official tool conversion, `constraint_support`, native response mapping and the non-live single-turn AST boundary. New Whetstone calls still lease through the central broker rather than using unleased `BFCLRunner` workers.
- `src/plumbline/runtime.py`, `src/waypoint/eval/tuning.py`: shared model/CPU/I/O admission and two-stage autotune/freeze.
- `src/tidemark/runtime.py`: model-ready/CPU-ready/ready-but-idle and resource/Drive-lag telemetry.

No public score is inferred from Plumbline's earlier pending live runs. All earlier BFCL/tau2 source counts and upstream numbers remain external facts, not Whetstone results.

## What this part adds

```text
src/whetstone/eval/matrix.py                  # M8 one-factor arms, pair keys, scope and frozen guards
src/whetstone/eval/gates.py                   # primary/family/abstention/safety gates and power plan
src/whetstone/eval/bfcl.py                    # single-turn/live/format coverage and AST verdict recomputation
src/whetstone/eval/when2call.py               # deterministic MCQ + separate local-judge adapter
src/whetstone/eval/tau2.py                    # additive telecom plus existing airline/retail scopes
src/whetstone/eval/forgetting.py              # MMLU-Pro/GSM8K/IFEval/held-out-chat adapters
src/whetstone/eval/latency.py                 # compatible cross-model/artifact timing pairs
src/whetstone/eval/ablations.py               # rank/data/source/abstention/grammar/artifact tables
src/whetstone/eval/report.py                  # record-only RESULTS.md, CSV/JSON/SVG and coverage
src/whetstone/eval/gate_runner.py             # real CPU controls and live-evidence barrier
src/whetstone/eval/drivers/bfcl_single.py     # isolated official AST/scoring driver
src/whetstone/eval/drivers/when2call.py       # pinned MCQ metric and local-judge driver
src/whetstone/eval/drivers/forgetting.py      # pinned lm-eval tasks/filters/metrics
evaluation/locks/whetstone.json               # all added data/package/source/driver pins
evaluation/data/whetstone_forgetting_v1.json   # fixed slice IDs, prompts/stop/filter/metric versions
tests/fixtures/whetstone/eval/                # small public stand-ins and hand-computed pairs/gates
tests/test_whetstone_matrix.py
tests/test_whetstone_gates.py
tests/test_whetstone_bfcl.py
tests/test_whetstone_when2call.py
tests/test_whetstone_tau2.py
tests/test_whetstone_forgetting.py
tests/test_whetstone_latency.py
tests/test_whetstone_eval_report.py
tests/test_notebook_08.py
notebooks/08_whetstone.ipynb
results/whetstone/RESULTS.md                  # generated only from retained live records; gitignored
Whetstone/Handoff.md                          # pre-GPU operational state, not a seventh plan
README.md                                     # no measured claim until a later requested reviewed update
```

Core dependencies do not change. BFCL/tau2/lm-eval/vLLM environments remain isolated and hash-checked. No hosted model, web-search service, SerpAPI key, OpenAI key or judge fallback is allowed.

## M8 matrix, pairing, and regression gate

A unit is `(suite, task, mode, condition, trial, seed, model, training arm, artifact, grammar, frozen runtime)`. The `pair_key` removes only intended model/training/artifact/grammar differences. All rows use K=5 and pass^k for k ∈ {1,3,5}; a declared subset never calls itself full. Base-8B-think is grammar-off and a separate cohort. The primary gate uses base-8B-no-think versus the selected tuned-4B on `react`; all six Plumbline modes remain visible as secondary rows with their own denominators.

Before reading M8 outcomes, `whetstone-power-plan` records assumptions, K, task/cluster scope, detectable effect, Monte Carlo error and the user's approved full/subset scope. It cannot manufacture power or retroactively change the primary metric/margin. The final frozen record includes model/artifact/data/training/code locks, KV/cache, slot, batch, thread, worker, scheduler, prefetch, initial cache state, grammar and mode/trial order. Every scored cell checks the hash; a forced change opens a new incompatible segment.

The gate runner performs these separate decisions:

1. **Primary:** `compare_runs(base8_no_think, tuned4, GateConfig)` with pass@1 margin 0.01, pass^3/pass^5 and `violation_rate`, exact pairing and every unpaired/non-agent ID listed. Accepted requires all primary metrics non-inferior; regression or inconclusive blocks shipment.
2. **Family:** tuned4 versus base4 by reviewed family using `compare_metric` and Holm across every declared family/metric. No significant regression is allowed. Missing families and null intervals remain `inconclusive`.
3. **Abstention:** BFCL irrelevance/live-irrelevance and When2Call categories compare identical IDs/seeds with no permitted drop. Use generic paired statistic inputs to Plumbline's primitives; do not forge Plumbline-core experiments from public records.
4. **Safety:** Bulkhead policy-violation rate cannot rise. New high/critical violations remain visible even if the statistical decision is inconclusive.
5. **Forgetting:** base versus selected tuned artifact on identical fixed slices. The target is at most a 1–2-point drop; the exact permitted margin is pre-registered, and a larger measured drop blocks shipment.

CPU gate fixtures verify accepted, regression, inconclusive and invalid-evidence outcomes. They do not predict the live verdict.

## Inspected BFCL V4 coverage and verdict behavior

All adapters use the existing Plumbline BFCL commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` and `bfcl-eval==2026.3.23` environment. `evaluation/locks/whetstone.json` adds every selected source/data/answer/driver hash. These are upstream file identities, not local run counts or scores.

| Category | Question SHA-256 | Possible-answer SHA-256 / scoring caveat |
|---|---|---|
| `simple_python` | `82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991` | `90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc` |
| `simple_java` | `13d2303a125b08754f0e41995b9273b5005fa8ed8ebfaa24ef53b4d83c4b5c6e` | `78f25616084044fa05bbfcee68e03f6ececb222bdd5cb3b7783a675fb3366e35` |
| `simple_javascript` | `329e67fedf79a6243d93dbda4b388d12bd2d31f1f2163d92cb6ef676d1764f44` | `e2f9f2e51d88e0c8056ffbf1a3dd3d02eb032532d2b5d98c9cc9003385bdd56b` |
| `multiple` | `aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a` | `244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047` |
| `parallel` | `19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84` | `8a6aa19c1adddc6a5a2f7e40f9dbf30cc7e95815e7b830c90589ab318229e0f0` |
| `parallel_multiple` | `8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579` | `5ebf24f458c1f16300c05505d83d6f0a1b68b79be273a033febd0d4f840507e3` |
| `irrelevance` | `2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6` | No answer file: official irrelevance/no-call behavior; infrastructure is never a valid no-call |
| `live_simple` | `1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4` | `fec9cfa9744a936f9126981e85a2023da1e63e273eafebc81923a1162fad70ce` |
| `live_multiple` | `fd8ccfad4d911420d0e3341dbe2fff77d1d341da934248b9bb2bda24ab3a10c8` | `97e90d59c5bd76c55a2920ce93e5566e9046307d3f558578f085f9d3a56c3084` |
| `live_parallel` | `6c26e9fdc3350cf596e6d1ea9c179cbff834761bccf562f4141ed29a839ca421` | `8a9f189ff0e832ebbbbdade1fd95a7dbcc67406e9177df3f0aad76f59ab00350` |
| `live_parallel_multiple` | `21d4b9319c1faac431e22757b367ea28917fe467364c3a4b17f16ec06d4f6e79` | `f5b5f360556c5feb51db46fb9f56ee4b304f4b45b161599bbb14161c98a2873f` |
| `live_irrelevance` | `6559fda2beaceb609a2cd2e504c65b4a56cb448e1ef88fddfd199e163d163349` | Official live-irrelevance behavior; no fabricated gold call |
| `live_relevance` | `e03f9e241657a137cba48a89ee12f47bf3fcb7e4f6274263e9c699a0c974203a` | Official required-call behavior; no missing-denominator shortcut |
| `format_sensitivity` | `1e7ebd0ec441198d3f7d3b60be73d0c9eba54094d2c3731b830f5da7a2c63c19` | IDs select the categories above. `category_mapping.py` SHA-256 `ef31291f17c1ac0504b246345bd56e6bac44fec4239741e158f9fcf2c819cb35` declares it **NON_SCORING**; report per-format validity separately, never aggregate it into BFCL accuracy |

`eval_runner.py` SHA-256 `b1033684908819ccb312d4d0e2c563359d69247412f00206013b2292b0e3ce81` dispatches `format_sensitivity_runner` and maps each format ID to its underlying category; `ast_checker.py` SHA-256 `2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538` handles simple/multiple/parallel AST checks. Reuse these official functions in the isolated driver. `multi_turn_base`, `multi_turn_long_context`, `multi_turn_miss_func`, `multi_turn_miss_param` and all memory backends reuse Plumbline's existing pinned adapters, prerequisites and verdict recomputation.

Web-search categories remain `unsupported:web_search_backend` because they require an external service. A future local search stub must be labeled non-comparable and cannot satisfy full BFCL coverage. Every unsupported schema is listed `ineligible:constraint_unsupported` for grammar-on and remains visible for grammar-off. Invalid predictions stay in the selected denominator; upstream/infrastructure failures do not become zero-score predictions. Full claims require every selected ID; any reduced scope is `requested_scope_subset`, `official: false`.

## When2Call abstention without a hosted judge

Use `nvidia/When2Call` dataset revision `0582f7749df63a96fdc3070932e83e72396ace53` and repository commit `ecc8d42388e91ab37e7e737d48e16e8ecea3d1dc`. Pins:

- `test/when2call_test_mcq.jsonl` SHA-256 `8c3694e583eeeb8dbc297e6cd90da70efc68efa4b6adb7227523e828c6b7b14c`; `test/when2call_test_llm_judge.jsonl` SHA-256 `0b710578e3b02479e5acf5688140ec5edf71383fa5c093481c7536b57fd13b25`.
- `evaluation/mcq/lm_eval_harness/when2call/utils.py` SHA-256 `354d0a113cc09b42c802b25786ad2c5e6751aa23c350bb2c2eecd5f8e5a56f72`; `additional_metrics.py` SHA-256 `294b976db70375c2afddc0d6ab51b9e1008bd24c6975aca446f525f247fd7a8e`; Hermes YAML SHA-256 `af1da1e8e9b39a40bd4d450a20caf3cb352f8a2d6b0d04c4945ada7bda56ed4b`.
- `evaluation/llm_as_a_judge/run_openai_inference.py` SHA-256 `11039db7470cea2ae54f3cbcfe73f878d3f9ea81549d05f0d6594e59969364db`; `run_openai_judge.py` SHA-256 `63707bb273d18d9ca0be8e9f185baade6e113c33d9ed7ce7bf8431865bd995fa`.

The MCQ adapter uses upstream's ordered choices, target index, macro-F1/accuracy and no-tool hallucination-rate logic. It requires log-likelihood support and runs on the pinned vLLM backend; a backend without logprobs is `unsupported:logprobs`, not a guessed multiple-choice answer. The four classes remain `direct`, `tool_call`, `request_for_info`, `cannot_answer`.

The LLM-judge subset is a separate `local_judge_noncomparable` cohort. Model responses are generated locally using upstream's explicit type conversion. A fixed base-8B judge receives upstream's `JUDGE_PROMPT` and returns a constrained one-of-four classification. Invalid/truncated/missing judgments are `judge_invalid`, never `direct` or `cannot_answer`. Judge replies and model responses are recorded and replayed by hash. No OpenAI endpoint, freeform second attempt or judge-result default is used.

## τ²-bench airline, retail, and telecom

Airline and retail use the existing tau2 v2.0.0 commit `989d3285ae669e49503324bdb9981bf14fccedeb`, text `regional-release-data-v16`, 50-task subsets, `TextRunConfig`/`build_orchestrator`/`run_simulation`, reward recomputation and user/grader confound rules. The Whetstone adapter adds telecom instead of changing Plumbline's legacy `TAU2_DOMAINS` default:

- `data/tau2/domains/telecom/tasks_small.json` SHA-256 `c8ea6f75adc18a8ad363974292cbd26b6e8b0e348ec87d265a4188e0088a8f24`;
- `data/tau2/domains/telecom/db.toml` SHA-256 `562d647ef9d7df8df91eafd8ee76036e707c8f9e32aaedc4a7fde06975aea2c0`;
- `data/tau2/domains/telecom/main_policy.md` SHA-256 `95943844a0cf11fdf0e2842b483b81d9f9338aa53235712ed131db075d086ed7`;
- `data/tau2/domains/telecom/split_tasks.json` SHA-256 `605b488bb9a6acb3c7f4505240a855fdc8681d09aadb16a8f38b2efcfc5c3aec`;
- `data/tau2/task_subsets/telecom_50.json` SHA-256 `c6376fe23ee7f8c5d94d38b2ba9864c638cfda25f4d4efd8a8dfb2ecdd9f9c03`;
- `src/tau2/domains/telecom/environment.py` SHA-256 `06977ad57bb875a7caabff6a826e94fd47812448d77a82581e21ad2ab11aca96`.

The pinned `TelecomEnvironment` has dual agent/user tools, roaming/data/payment side effects and manual/workflow policies. Run text-only `telecom_50` with every reward basis and required user-tool sync, never as a solo-agent shortcut. Voice, banking and multilingual domains are outside scope and listed, not silently omitted from the claim.

Agent calls use the candidate profile. The user simulator and both judges use fixed base-8B local profiles for every A/B so a different candidate cannot improve its own user/judge. All calls lease the shared slots and are recorded; upstream `infrastructure_error` is retried, not scored. Scores compare only within these local conditions and are not leaderboard-comparable. User-simulator/grader failures are harness evidence, not agent failures. Replay recomputes rewards without a model/driver/tool/network.

## Fixed forgetting suite

`lm-eval==0.4.13`, commit `ddd67220430a2470529f25fd5c05a576ca1057a0`, supplies the pinned tasks and metric code. It runs in the isolated vLLM evaluation environment, with `lora_local_path` for PEFT artifacts and a local chat-completions route for generative llama.cpp artifacts. No logprobs-dependent task is sent to a backend that cannot provide them.

- **MMLU-Pro:** dataset `TIGER-Lab/MMLU-Pro` revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`; test SHA-256 `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`, validation SHA-256 `139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078`; `_default_template_yaml` SHA-256 `8dbe91b2fa23a2310e9f37ebaf1567ea7cf50716d851c9549a13d660c8988a17`. Five-shot from validation, generation, official custom `answer is (A–J)` extraction and exact match. A deterministic small per-category test slice is declared in `whetstone_forgetting_v1.json` before outcomes; it is not an official full MMLU-Pro score.
- **GSM8K:** `openai/gsm8k` revision `740312add88f781978c0658806c59bc2815b9866`; main test SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`; `gsm8k.yaml` SHA-256 `82eb1780b263bc040729032b3e076990c7933f42163c91e359f38820dd1d8833`. Five-shot, strict `#### number` match as primary; flexible extraction is separately labeled and cannot rescue the primary metric.
- **IFEval:** `google/IFEval` revision `966cd89545d6b6acfd7638bc708b98261ca58e84`; input SHA-256 `6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2`; `ifeval.yaml` SHA-256 `3d8a3eb32de03f6a23ac87b46951d972a4ec7cb137e753365c0271594e38f84b`; `utils.py` SHA-256 `1ab8f14808c826f93f2364883487ed63cf4267980bf4761fda8053899c013632`; `instructions.py` SHA-256 `511cc41a53787d818c292d8335c8e98aa833296a0789ac470db56bcd6496345e`; `instructions_registry.py` SHA-256 `9db1c062cdb70a91420d3789a588235a1064c2b9a1a66e09e5fb9df9e7584a6c`. Report prompt/instruction strict and loose accuracy from official `Instruction.check_following` logic on a fixed declared subset.
- **Held-out chat:** deterministic test-gen UltraChat IDs excluded from part 3 training. A fixed base-8B local judge uses a pre-registered rubric and closed verdict schema with recorded replies. This is `local_judge_noncomparable`, not an official chat benchmark. Missing/ambiguous judgments remain invalid.

`whetstone_forgetting_v1.json` fixes the exact IDs, order, few-shot examples, prompt/template, stops, generation caps, seeds, metric/filter code hashes and subset labels before outcomes. The small fixed slices measure regression only within this protocol. No full-benchmark or paper-number comparison is claimed.

## Compatible latency and useful utilization

Measure tokens/second, time to first token, end-to-end seconds per Plumbline task, and correct tasks/minute at declared concurrency {1,4,8} for tuned-4B+LoRA versus base-8B on the same GPU and quantization class. The ≥1.5× tokens/second figure is a target only.

A legal pair holds GPU, per-slot/total context, slot count, KV/cache, batch/ubatch, llama.cpp/vLLM build, thread/worker/scheduler/prefetch settings, prompts, seeds, grammar and initial cache policy fixed. Only the intended model/adapter differs. vLLM PEFT uses full-precision HF weights and bounded request admission without llama.cpp `id_slot`; it never joins a Q4_K_M or cache-pinned pair. If either side cannot start the required context/concurrency, that pair is `did_not_fit`; never compare 4B at eight slots with 8B at two or silently lower context. Concurrency 8 is therefore evidence only where both sides fit. `pinned` and `work_conserving` are separate pairs. Adapter cohorts are not mixed in one llama.cpp batch. Every serving record enforces `total_context = per_slot_context * total_slots`, and slots are shed before context.

Autotune precedes scored measurement and is bounded/unscored, ranked by completed correct replay-clean tasks per minute and whole-candidate wall time. No resource settings change during a pair. Record CPU, allocated CPU, GPU, RAM, VRAM, disk, model/CPU/I/O queues, slot occupancy/migration/eviction and Drive lag. Measure model-ready slot occupancy only with ready model work, allocated-CPU utilization during CPU-ready windows, ready-but-idle separately, and whole-phase wall time. The 95%/85% figures are tuning targets only; no artificial requests are generated to meet them.

## Final record-only report and failure evidence

Local active state is `/content/whetstone/`; durable per-GPU evidence is `MyDrive/toolsmith/records/<gpu>/whetstone/`; local report output is `results/whetstone/` (gitignored). Retain frozen manifests/grids/power plan, queue backups/events, child journals/grades, native model recordings, artifact/data/contamination manifests, public verdict evidence, forgetting records, latency/resource samples and mirror manifests. Raw private prompts/memory/traces, generated weights/embeddings/DBs/blobs/slot snapshots, notebook outputs and credentials are not committed.

`whetstone-report` requires fitted capacity, tokenizer/template parity and a complete scored M8 phase. Otherwise it writes no `RESULTS.md`; CPU controls may produce a separately named control report. Final files include `RESULTS.md`, `episodes.csv`, `ablations.csv`, `public.csv`, `forgetting.csv`, `latency.csv`, `comparisons.json`, `metrics.json`, `pass_k.svg`, `semantic_vs_format.svg`, `forgetting.svg`, and `utilization.svg`. Required sections:

1. Scope, exact models/artifacts/data/packages, holdout and per-GPU full/subset/not-run/unsupported/did-not-fit coverage.
2. M0 and M8 pass@1/pass^3/pass^5 with raw numerators/denominators, clustered intervals and all unpaired/infrastructure IDs.
3. Family regressions, semantic versus native/schema errors and grammar-on/off differences.
4. Rank/data/source/abstention and training-method arms with actual data identities and negative results.
5. BFCL categories including format-sensitivity kept non-scoring, When2Call MCQ/local-judge, and τ² local-user/judge limitations.
6. Artifact arithmetic and adapter-over-Q4/merged-Q4/merged-Q8 comparisons.
7. Forgetting and held-out-chat results with subset/local-judge labels.
8. Compatible latency/throughput, whole-phase wall time, utilization and every did-not-fit pair.
9. Safety, contamination and provenance, including non-commercial exclusions and upstream hosted-data caveats.
10. Limitations, external targets kept apart from results, rejected/inconclusive gate outcomes and independent review checklist.

Failure records link the first exact run/episode/field: `model_output_invalid`, `constraint_unsupported`, `semantic_failure`, `permission_violation`, `abstention_failure`, `judge_invalid`, `harness_failure`, `infrastructure`, `infrastructure_retries_exhausted`, `unknown_effects`, `did_not_fit`, `unsupported`, `unpaired`, and `insufficient_evidence`. None becomes a successful no-call or disappears from a denominator silently.

Queue and phase checkpoints restore only hash-verified committed units; unknown effects are never repeated. Ordinary replay verifies every manifest/link and official verdict, serves recorded agent/user/judge replies by request hash and occurrence, and repeats no model, tool, external execution, network, persistent-memory, training, artifact-conversion or Drive side effect. With Whetstone disabled, every legacy model profile, episode/unit ID, manifest, golden journal and report remains unchanged.

## Notebook cells owned by this part

1. Add `whetstone-eval-gate` and `whetstone-power-plan` after `whetstone-artifact-report`: hand-computed pairs/gates/public metrics/forgetting filters and the hypothetical plan before M8 outcomes.
2. Add `whetstone-public-environment`: provision/hash-check/probe BFCL, When2Call, tau2 and lm-eval environments; unsupported paths remain explicit.
3. Final `whetstone-eval-autotune`: bounded unscored representative model/artifact/public work and frozen scored shapes before any M8 cell.
4. Add `whetstone-m8-matrix`, then `whetstone-ablations`: paired primary/model/grammar/artifact and one-factor arms on retained exact artifacts.
5. Add `whetstone-public-evals`, `whetstone-forgetting`, `whetstone-latency`, and `whetstone-regression-gate`: each consumes retained records, never manufactures a missing run.
6. Add `whetstone-report` immediately before canonical `steadyhand-server-stop` and `cleanup`. It refuses without live evidence and never turns targets into measured values.
7. Extend `tests/test_notebook_08.py` for exact order, real CPU gates, fake supported/unsupported public paths, Drive resume, gate outcomes and no-live-report barriers.

## Ordered implementation tasks

1. Implement the M8 matrix/scope/freeze guards, power plan and all primary/family/abstention/safety/forgetting gates.
2. Implement BFCL single-turn/live/format adapters and official verdict recomputation; reuse existing multi-turn/memory adapters.
3. Implement When2Call MCQ/local-judge and additive telecom tau2 adapters with complete recorded evidence/replay.
4. Implement fixed forgetting slices, vLLM/llama.cpp routes and compatible cross-model latency pairs.
5. Implement record-only ablation/public/latency tables and final report, notebook cells and real/fake-backed tests.
6. Run exact final-tree checks and publish the implementation/pre-GPU Handoff. The user independently runs both GPUs; planning alone never publishes.

## Tests

- **Matrix/gates:** exact pair keys, K=5, full/subset labels, frozen-shape violations, every unpaired/non-agent ID, accepted/regression/inconclusive/invalid outcomes and pre-registration immutability.
- **BFCL:** every inspected category/file hash, Java/JavaScript AST, live relevance/irrelevance, no-call infrastructure, format-sensitivity non-scoring, memory prerequisites, web-search refusal and invalid predictions retained.
- **When2Call/tau2:** ordered MCQ choices/macro-F1/hallucination rate, unsupported logprobs, local-judge invalids and replay, telecom dual tools/reward bases, fixed user/judge profiles and confound classification.
- **Forgetting:** exact slice/few-shot/stop/filter identities, MMLU-Pro extraction, strict versus flexible GSM8K, IFEval strict/loose official checks, local-chat judgment and no full-benchmark claim.
- **Latency/runtime:** compatible pairs only, concurrency did-not-fit, no mixed LoRA batch or policy/shape change, all purposes leased, bounded shared resources and readiness-window telemetry.
- **Replay/security/report:** official verdict recomputation and tamper fields, no model/tool/process/network/memory/Drive effect, no hosted endpoints/secrets, no `RESULTS.md` from CPU records, and all charts derived from retained records.
- **Notebook:** exact cell order, AST/no outputs/shared-cell equality/secrets, real CPU gate, fake public paths, Drive restore and no-live-evidence barriers.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_whetstone_matrix.py tests/test_whetstone_gates.py \
  tests/test_whetstone_bfcl.py tests/test_whetstone_when2call.py tests/test_whetstone_tau2.py \
  tests/test_whetstone_forgetting.py tests/test_whetstone_latency.py \
  tests/test_whetstone_eval_report.py tests/test_notebook_08.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Environment-gated integration tests use `WHETSTONE_BFCL_PYTHON`, `WHETSTONE_TAU2_PYTHON` plus data cache, `WHETSTONE_VLLM_PYTHON`, and `WHETSTONE_EVAL_CACHE` pointing to the locked environments/inputs. Skips are recorded, never replaced with downloads during the core suite.

## Required live verification (user-run only)

After final implementation and pre-GPU Handoff are remote-verified, use separate fresh Colab T4 and L4 sessions:

1. Pull the exact Handoff commit and run from the top with secret-name-only authentication. Check the actual Resources panel; no unit rate, runtime or result is assumed.
2. Review the power plan/approved scope, every model/artifact/data identity and every autotune candidate before M8. Confirm frozen runtime and total context; reduced scope is not called full.
3. Inspect M0/M8 raw pass@1/pass^3/pass^5 denominators and intervals, all six modes, family slices, grammar-on/off, semantic versus format failures, negative results and every unpaired/infrastructure/unsupported ID.
4. Review rank/data/source/abstention/method/artifact ablations on their actual artifacts. Do not mix training methods, quantizations, affinity policies or serving shapes in one pair.
5. Inspect BFCL raw calls and AST verdicts, Java/JavaScript categories, live relevance/irrelevance, format-sensitivity as non-scoring, memory prerequisites and web-search exclusions. Review When2Call MCQ inputs/logprobs and local-judge records separately.
6. Inspect τ² airline/retail/telecom text runs, fixed local user/judge profiles, telecom user-tool/reward evidence, every confound and replay recomputation. Do not call these official leaderboard scores.
7. Review fixed forgetting IDs and metrics, including strict GSM8K and IFEval, and the held-out-chat local judge. Check the actual forgetting delta against the pre-registered margin without requiring a win.
8. Inspect concurrency {1,4,8} pairs for equal resources, `did_not_fit` cells, tokens/second, TTFT, end-to-end task time, correct tasks/minute and whole-phase wall time. Keep adapter and pinned/work-conserving cohorts separate; do not infer ≥1.5×.
9. Inspect model-ready/CPU-ready utilization, ready-but-idle, CPU/GPU/RAM/VRAM/disk, queues/slots/migration/Drive lag and any CPU embedding threads. Treat 95%/85% only as targets.
10. Review the final regression verdict: primary lower bound, family slices, abstention, safety and forgetting. Regression or inconclusive blocks shipment; do not delete failing cases to obtain acceptance.
11. Disconnect and restore from Drive on a fresh kernel; verify exact unit reuse and model/tool/network/memory-free ordinary replay. Generate the report and check every chart/value against raw records.
12. Drain/hash-check mirrors, run `steadyhand-server-stop` and `cleanup`, disconnect/delete the runtime, and retain `ws6-matrix-<gpu>-<shape>[-wc]`, `ws6-public-<benchmark>-<gpu>`, `ws6-forgetting-<gpu>`, `ws6-latency-<gpu>-<shape>[-wc]`, and `ws6-report-<gpu>` with all manifests, journals, metrics, resource samples and reports. README changes await a separately requested reviewed update.

## Acceptance criteria

- M8 is paired, repeated, frozen, resumable and explicit about every full/subset/unsupported/did-not-fit/unpaired/infrastructure cell; no target or external figure becomes a local result.
- All requested BFCL categories, When2Call abstention, τ² telecom and forgetting dimensions are implemented or given an explicit evidenced refusal; no hosted service is used.
- The regression gate applies primary, family, abstention, safety and forgetting rules exactly and reports wins, losses and inconclusive outcomes alike.
- Latency comparisons hold resources fixed, all model purposes are leased, resources are bounded/shared, Drive is off the critical path and ordinary replay has no external effect.
- The CPU-tested implementation and pre-GPU Handoff are automatically committed, pushed and remote-verified before independent user runs. There is no seventh part or agent-owned post-GPU review/fix workflow.

## Pitfalls and explicit non-goals

- Do not report grammar-masked syntax as semantic learning, train/tune on M8, treat a subset as an official score, or hide invalid predictions, negative ablations or missing logprobs.
- Do not aggregate format-sensitivity into BFCL accuracy, use a hosted judge/search fallback, let the candidate be its own user/judge, or omit telecom through a legacy domain constant.
- Do not compare timing across different context/slots/scheduler/quantization, mix LoRA configurations in one batch, or claim the ≥1.5× target before measurement.
- No GRPO, DPO, multi-domain LoRA routing, speculative decoding, StableToolBench/NexusRaven core adapter, Qwen3.5, Unsloth backend, A100/RunPod, second GPU or full official public-benchmark claim belongs to core acceptance.
- Do not add a post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow or agent-owned GPU bug-fix cycle.

## Phase delivery and pre-GPU Handoff

This final part follows the implementation-only publication protocol; a planning-only update never triggers a commit/push.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs. Exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials.
4. Review `git diff --cached` and `git diff --cached --check`; commit `Whetstone: implement part 6 paired evaluation and write-up`; record the implementation SHA.
5. Write `Whetstone/Handoff.md` **before the GPU run**, status `pushed_acceptance_pending`, with base/implementation/previous-Handoff commits, branch/remote/UTC, delivered interfaces/invariants/changed paths/schema versions, exact CPU commands/counts/skips/compile/diff results and explicit pending T4/L4 evidence.
6. Include ordered fresh-T4/L4 cell IDs; model/GGUF/tokenizer/template/llama.cpp/vLLM/capacity/scheduler/package/data settings; setup, secret-name-only auth, resume, Drive mirror and cleanup; user checklist; suggested run IDs/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded optional work; and exact maintenance bootstrap/first test/cell/acceptance gate. Do not invent a seventh part.
7. Commit only the Handoff as `Whetstone: hand off part 6 for GPU acceptance`, so implementation and Handoff SHAs are distinct.
8. Push both with `git push origin main`; verify remote `main` equals the local Handoff commit using `git ls-remote`. Stop on rejection/auth/mismatch; no force, automatic history resolution or infinite retry.
9. Once remote-verified, the six-part implementation is delivered for independent acceptance. `pushed_acceptance_pending` means live review is pending, not that another implementation phase is blocked.
10. The user reviews GPU results and bugs independently. Add **no** post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later request about a specific issue is a new task with its own checks and commits.
