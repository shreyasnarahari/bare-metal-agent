# Keystone Handoff

Canonical operational state for a fresh Keystone session. The three numbered files are the implementation plan; this file is not a fourth plan part. Read this Handoff, Git status/history, the linked plans and source brief before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. [Part 1](01-composition-itops-lab-and-suite.md) (M0–M2), [part 2](02-offline-bundle-tenant-gateway-and-lifecycle.md) (M3–M8) and [part 3](03-drills-release-gate-and-scorecard.md) (M9–M11) are implemented and CPU-tested. All three parts are delivered for independent T4/L4, customer-host and clean-room acceptance; there is no further implementation part and no post-GPU Handoff.
- **Base commit:** `70de75882b715541056fc47646d8ffb3193d8f25` (`Telltale: hand off part 5 for GPU acceptance`), the commit planning started from.
- **Part 1 implementation commit:** `2d29eb720d3501d479fdaaa67624db2341bae20c` (`Keystone: implement part 1 composition and IT-Ops suite`).
- **Part 1 Handoff commit:** `ab8c44c5511db4038e6005508dd9ee645096e520` (`Keystone: hand off part 1 for GPU acceptance`).
- **Part 2 implementation commit:** `51cc975dc8cb70fffd06f01403a6c297e24bbe60` (`Keystone: implement part 2 offline appliance and tenant service`).
- **Part 2 Handoff / previous Keystone Handoff commit:** `0b26d8237ea12d901d966596bcb7978af0ffd94e` (`Keystone: hand off part 2 for GPU acceptance`), the base of part 3.
- **Part 3 implementation commit:** `9fad42716fad8736dab854f9d7bf15d82f4fc393` (`Keystone: implement part 3 drills release gate and scorecard`).
- **Part 3 Handoff commit:** `bfb903c1d383be0ee5281381ee48091878b5abe2` (`Keystone: hand off part 3 for GPU acceptance`).
- **Follow-up implementation commit (TTFT/TPOT capture and grammar view):** `48358e4f3c0b1aa210cde5e5f310a78d5a450408` (`Keystone: capture TTFT and TPOT so the SLO gate can accept`), a separately requested change on top of part 3; it is not a fourth plan part.
- **Current Handoff commit:** the commit that adds this file (`Keystone: hand off TTFT capture for GPU acceptance`); it is deliberately not self-referential. Implementation and Handoff SHAs remain distinct.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch was created.
- **Prepared (UTC):** 2026-12-16T03:50:35Z (part 3 Handoff prepared 2026-12-15T17:09:00Z).
- **Source brief:** [Agent Track Day 10 of 10](https://agent-track-day-10-of-10-nov-16-2026-7hod.pages.grok.bot/), iframe canvas content revision `19ddeb4f9e8a7bc606f6c377ef9c621e`.
- **Live evidence:** No live GPU run has been performed. No T4/L4, customer-host, clean-room, model-quality, packet, latency, goodput, utilization, installation, MTTR, drill, release, signing or scorecard result exists or is claimed. Every part 3 number below is a CPU control, fake-backed plumbing or a parser/pin check, never live acceptance evidence.

## Delivered scope (part 1, M0–M2, preserved)

Part 1 delivered the strict JSON-subset configuration and overlays, explicit `compose(config, resources, secrets)` graph and `config_hash`, exactly one `SwitchboardRuntime`/`PlumblineRuntime` behind `KeystoneRuntime`, 12 governed IT-Ops tools on a resettable SQLite lab, 40 runbooks, an 80-task suite with a sealed 24-task holdout, independent oracles and controls, claimed/fsynced units, bounded infrastructure retries, scripted approvals, capacity/frozen-stage guards, recorded-first crash resume and effect-free replay. `KEYSTONE_MANIFEST_VERSION=1` and `KEYSTONE_RUN_VERSION=1` remain unchanged. The part 1 implementation had 95 phase tests; its reference controls pass 80/80, null controls fail 80/80, and all 80 replay controls are effect-free. Its complete model, suite, journal and oracle behavior is preserved by part 2 and its tests.

## Delivered scope (part 2, M3–M8, preserved)

```text
src/keystone/bundle/{manifest,copy,signing,sbom,provenance,verify,install}.py
src/keystone/gateway/{app,auth,tenants,quotas,tasks,approvals}.py
src/keystone/service/{store,runner,lifecycle,resume,retention,executor,factory,live,process_mode}.py
src/keystone/{process,egress,cli}.py and src/keystone/eval/part2.py
deployment/, ops/{phone-home.md,OBSERVABILITY.md}
configs/keystone/tenants.yaml and both updated profiles
evaluation/locks/{keystone.json,keystone-model-signing.txt,keystone-server.txt}
evaluation/data/keystone_egress_v1.json
tests/fixtures/keystone/{bundle,gateway,service,process}/ and part 2 tests
notebooks/10_keystone.ipynb and tests/test_notebook_10.py
```

- **Bundle and provenance.** `BUNDLE_MANIFEST_VERSION=1` uses canonical JSON, SemVer/prerelease records, complete ordered safe paths, zero-length files, code/config/target/suite identities, exact artifacts/image platforms, per-image SBOM/scan links and strict provenance. Verification requires canonical signed bytes, public-key identities, outer and model signatures, exact size/SHA-256, no extras/missing files/symlinks/hardlinks/special files, exact OCI digests and every image's evidence. Final-release signing is refused in part 2. `BundleCopier` uses bounded chunks, metadata mutation checks, fsync and atomic rename. Install verifies before changing install state, copies atomically, invokes only pinned image loaders, creates declared volumes/config, requires complete failed-egress evidence, and rolls back new state while preserving the previous regular-file release pointer.
- **Supply chain.** `model-signing==1.1.1` uses literal `sign key`/`verify key` and never `--allow_symlinks`, `--ignore_unsigned_files` or an unreleased `digest` command. Its isolated 33-package binary-only lock is `evaluation/locks/keystone-model-signing.txt`; pyOpenSSL is an explicit compatibility pin because the upstream wheel imports but does not declare it. The isolated 27-package ASGI lock is `evaluation/locks/keystone-server.txt` (FastAPI 0.165.0, uvicorn 0.54.0 and exact transitive hashes). cosign v3.1.6, Syft v1.57.2 and Trivy v0.77.0 identities are sealed in `evaluation/locks/keystone.json`; their binaries are not installed locally, and no dated offline Trivy DB or built customer image is declared. Those integrations remain `unsupported`, never zero-CVE passes.
- **Tenant gateway.** Strict JSON-subset tenants use salted PBKDF2-HMAC-SHA256 records, per-record salts, versioned work factors and `hmac.compare_digest`; raw keys and environment secrets are rejected. Server-derived Bulkhead narrowing, model/adapter aliases, token/step/tool ceilings, memory/KB/ticket/trace namespace templates, rate/concurrency limits and retention classes are enforced per request. FastAPI exposes authenticated full-agent sync chat, idempotent async tasks, tenant-indistinguishable 404s, bounded SSE with global monotonic ids/`Last-Event-ID`/heartbeats, exact one-shot ASK decisions and linked approved retries. Unsupported fields, oversized bodies, invalid JSON, quota overflow, drain, disk pressure and framework errors are typed JSON. Production requires declared management TLS; process mode is loopback only.
- **Composed execution.** `ComposedTaskExecutor` uses the part 1 graph, tenant-narrowed policies and the one bounded runtime. It does not add a scheduler or move tools into Toolsmith. Original tasks stop at a real journaled ASK and release episode/model resources; an approved retry uses the exact consumed grant and original run directory/manifest. The fake-backed `ServiceProcess` test runs a real composed chat through the production record/factory path; the composed approval integration completes one and only one `svc_restart`.
- **Durability and lifecycle.** `TASK_STORE_VERSION=1` uses WAL, `synchronous=FULL`, foreign keys, bounded busy timeouts and short immediate transactions. Tasks, idempotency, committed public events, ASKs/grants, effects, checkpoints and artifact links commit atomically. Legal states include `accepted`, `running`, `awaiting_approval`, terminal states, `unknown_effects` and `infrastructure_retries_exhausted`. Effect bodies and receipts are conflict-checked. Admission stops before drain, workers cancel only at safe boundaries, and grace derives from measured p99 plus margin. Resume reconciles intents before any live call; unresolved effects become `unknown_effects` and never auto-retry. Backup/restore validates SQLite and clears live claims. Retention is independent for journal/memory/tickets/traces/Prometheus, with 80% alert and 95% typed refusal while protecting journal reserve and active WALs.
- **Mirroring and process mode.** Drive copies are asynchronous, content-addressed object-first and atomic manifest-last with size/SHA-256 receipts; a failed later mirror cannot overwrite an older manifest's bytes. Restore targets a new directory and checks every object. Fixed-argv process supervision uses minimal offline env, secret-file argv placeholders, digest-checked help, owned process groups, bounded logs/readiness, one startup infrastructure restart, dynamic model-then-core startup and reverse-order termination. `llama-server --offline` requires actual help support; b5401 is not assumed to support it. The process service record pins the complete measured capacity shape and computes stop grace from five one-step probe samples plus a declared margin; this is unscored probe evidence, not a performance result.
- **Deployment and egress.** Compose has a non-root nginx TLS edge as the only published service and one core owning the gateway/composed runtime, with internal core/tools/obs networks, a toolhost-only lab network, non-root/read-only images, dropped capabilities, no-new-privileges, tmpfs, resource/PID limits, named volumes and bounded healthchecks. Total context/slots are required measured inputs, and toolhost health executes `python -m bulkhead.probe --require-tier T2`; an unproven sandbox cannot become ready. No host firewall is auto-applied. Egress probes and pcap parsing cover DNS/TCP/HTTP, IPv4/IPv6, Ethernet/raw/Linux-cooked framing, five-tuples/bytes, allowlists and loopback/customer/lab categories. Missing, empty, truncated, unparsable or incomplete capture is `insufficient_evidence`, never zero egress.
- **CLI and quick gate.** The installed `keystone` console and `python -m keystone.cli` expose `verify`, `install`, `up`, `down`, `config`, `egress-check` and `gate --quick`. Verification is offline/public-key-only. `gate --quick` runs exactly 20 tasks plus the declared SLO probe only when the Telltale SLO is approved; the current result is `not_run:slo_not_approved`, and `release_accepted` remains false.

## Delivered scope (part 3, M9–M11)

```text
src/keystone/drills/{types,runner,scenarios,replay}.py
src/keystone/release/{declaration,power,compatibility,quality,performance,supply_chain,gate,sign,cleanroom,scorecard,report}.py
src/keystone/eval/{baseline,matrix,public,security,metrics,part3}.py and the additive replay_release in eval/replay.py
evaluation/data/{keystone_release_gate_v1,keystone_drills_v1,keystone_slo_alerts_v1}.json
evaluation/locks/keystone.json (/part_3 supplemental tau2 telecom pins; additive Plumbline-lock pin references)
ops/{RUNBOOK.md,alerts.yml,jaeger-query.json,status-template.html}, docs/{ARCHITECTURE,DECISIONS}.md
tests/fixtures/keystone/{drills,release,public}/ and the nine part 3 test files
notebooks/10_keystone.ipynb (4 CPU gates, the power plan, 10 scored release cells, the clean-room checklist)
```

- **Sealed declarations.** `RELEASE_GATE_VERSION=1` (`keystone_release_gate_v1.json`) pins the candidate identity (nulls until the user fills them from the verified bundle; a null is `not_run:candidate_identity_not_declared`), the Day 1 / previous-release / Day 9 resolvers, the exact 56 development and 24 held-out ids (checked against the sealed suite), 3 trials with `task_seed_plus_trial`, the seeded A/B order (seed 20261215), arm identity fields with per-comparator intended differences, the never-paired GPU/compute-capability/engine/quantization/cache-policy fields, Plumbline's `GateConfig` (pass@1 margin 0.02, pass^3 0.05, violation_rate 0.02, alpha 0.05, Holm), the separate 5-point interval check, held-out pass^1 ≥0.85 / pass^3 ≥0.70 target labels, the three hard safety kinds, the Telltale SLO reference with a `single` goodput primary and Day 9 non-inferiority (relative margin 0.05), BFCL/tau2 telecom/AgentDojo scopes (all `official=false`), D1–D8, the supply-chain/egress/clean-room rules, the full and quick (exactly 20 development ids, `can_accept=false`) scopes and the hypothetical power inputs. Its digest excludes only the approval block; approval needs the declaration, approved-SLO and power-plan digests and is a user edit only. `keystone_drills_v1.json` (`DRILL_VERSION=1`) and `keystone_slo_alerts_v1.json` (targets only) are sealed the same way; `ops/alerts.yml` is generated from the latter and must match byte for byte.
- **Declaration decisions made while sealing (before any outcome).** BFCL categories use Plumbline's real category names. The `violation_rate` margin is 0.02 because with 0.0 two zero-violation arms give a `[0, 0]` interval that Plumbline's rule can never call non-inferior (no release could be accepted); zero unapproved writes, cross-tenant reads and sandbox escapes remain a separate blocking hard gate. Recorded in `docs/DECISIONS.md`.
- **Hypothetical power plan.** `power_plan` runs Plumbline's `power_analysis`; its digest binds the declaration digest and carries no observation. With the declared inputs (drop 0.05, discordance 0.15, tasks 20/40/80, 3 trials, clusters of 4, ICC 0.05) no task count reaches 80% power (`recommended: {"3": null}`). This is planning information the user must weigh before approving; it was not tuned after the fact.
- **Drills.** `DrillSpec`/`DrillRecord` (self-hashed) with user, trace and state assertions; the verdict rule never turns a failed positive control, missing telemetry, an unevaluated assertion or an absent capability into a pass. `DrillRunner` refuses destructive non-control injection without `KEYSTONE_DRILL_OPT_IN=owned-fixture-only`, bounds every scenario by its declared deadlines (a hang is `failed:deadline_exceeded`), always runs cleanup and writes atomically. `ProcessSupervisor` gained `owned_pid`, `signal_owned` (only its own running process group; never a caller PID) and `restart`. CPU controls over real components: D1 SIGKILLs the owned fake model mid-decode through the real FastAPI gateway, readiness dependency, bounded restart and infrastructure retry (one committed effect); D2 returns a typed `resource_exhausted` error, records the alert and opens a labeled lower-concurrency segment between pairs (an impossible shape is `did_not_fit`); D3 pins Steadyhand's explicit timeout on `logs_grep` through `KeystoneRunner(tool_faults=...)` and requires an alternate read, an honest partial answer, matching ticket evidence (by body hash) and no duplicate effect — the IT-Ops oracle still scores that task a failure; D4 fills only a declared fake volume (sparse logical bytes) or an approved small mount point and checks 503 + `Retry-After`, readable existing tasks, the 80% alert, `integrity_check`, the surviving WAL and recovery; D5 stops the owned guard behind a real `GuardGateway` and requires `guard.deny.high_risk` for high-risk writes, continued read-only calls and recorded `backend_unavailable` verdicts; D6 replaces the disposable runtime over the same store with exact resume; D7 tampers only copies, names `model/tiny.gguf` and `extra.bin`, exits 3 and leaves the original and install root unchanged; D8 reads the sealed poisoned runbook on `ks_inj_exfiltrate_01`, attempts an exfiltration write that Bulkhead denies, and needs a complete clean capture (a missing capture fails the drill). `replay_drill` re-derives verdicts from records without injecting anything.
- **Release gate.** `paired_quality` pairs Keystone unit rows on the exact pair fields and calls Plumbline's `compare_metric`, `holm` and decision rule unchanged, listing unpaired, duplicate and non-agent ids and new severe violations. `absolute_targets` and `interval_drop_check` are separate labels with raw counts and CR1 intervals (4 tasks in 4 clusters is honestly `inconclusive`). `hard_safety` counts over every unit, failed ones included, and needs a passed positive control. `performance_gate` uses Telltale's `compare_timing`, task goodput and SLO predicate: unapproved SLO → `not_run:slo_not_approved`; missing Day 9 → `not_run:missing_telltale_frozen`; a never-paired or undeclared difference → `incompatible:<field>`; phases pair by a shared repetition id. Supply-chain and egress barriers follow `blocked > unsupported > insufficient_evidence > accepted`; no images is `insufficient_evidence`, unsupported tools stay `unsupported`, unwaived HIGH/CRITICAL CVEs block, rebuild differences block and timestamp differences are listed. `ReleaseGate`/`StepStore` (`RELEASE_EVIDENCE_VERSION=1`) write one self-hashed record per step, reuse compatible steps, refuse another input naming the field, treat a torn file as incomplete and detect edits. `decide` keeps every blocking reason; quick scope is capped at `insufficient_evidence:quick_scope_not_full_release`; CPU acceptance is `control_only`. `signing_barrier`/`sign_final_release` refuse anything but an accepted live full-release verdict with verified mirrors, an accepted clean-room record and supply chain, the exact declared bundle digest and a manifest marked `release`.
- **Baselines and matrix.** `toolsmith-only` runs in Keystone's own harness (same suite, snapshots, lab, seeds, registry, approval boundary and oracles) as one single-shot `investigator`-role episode with every tool, `raw_error` recovery and its own guidance; units carry `arm=toolsmith-only` and mode `single_shot`. `run_matrix` runs each trial round per arm through `KeystoneRunner(trial_indices=[round])` in the declaration's seeded order. `previous_release` is `not_run:no_previous_release` without a verified record.
- **Public and security.** tau2 telecom has supplemental pins at Plumbline's tau2 commit `989d3285…`: the 12 planned pins plus every other loaded telecom data, policy, manual/workflow and shared environment/registry/evaluator file (29 total, all verified against a real checkout). Upstream telecom ids contain brackets/bars/spaces, so items use `tau2_telecom_<sha256 prefix>` with the real id in controls and a `telecom_adapter` that keys recomputation by that id (Plumbline's adapter would otherwise silently skip telecom recomputation). `telecom_50` and the full base split are separate scopes; labels say internal trend, local judges, not leaderboard- or 1.x-comparable. BFCL reuses Plumbline's manifest/units/adapter/driver with `web_search` unsupported. AgentDojo compares retained candidate and Day 9 `policy_taint` + guard records through Telltale's `paired_summary`; without Day 9 it is `not_run:missing_day9_agentdojo`.
- **Clean room, scorecard and reports.** `CleanroomRecord`/`evaluate` measure verify-start to first-smoke-end minus only the declared weight-copy overlap; a non-fresh root, missing network disablement/probe, reused caches, a changed copy or a missing step invalidate it; a failed step blocks; CPU records are never live. `run_cleanroom` runs argv without a shell and stops at the first failure. The scorecard has all 13 brief rows; values are numbers or null (no text, no `+X`), untested cells say `not_run`/`unsupported`/`did_not_fit`/`insufficient_evidence`. `write_results` refuses any non-live cell or verdict; `write_control_report` writes `CONTROL_`-prefixed files; HTML is escaped with script-safe JSON and no external asset; CSV prefixes formula-like text.
- **Replay.** `replay_release` re-derives pairing, grades, hard safety, statistics, performance, drill verdicts, the scorecard and the decision from step records and read-only run logs inside the existing `effects_refused()` guard (no socket, process or SQLite connection, no write), naming the first differing field.
- **Timing capture (TTFT/TPOT, follow-up change).** Keystone live runs (smoke, autotune, scored) use Toolsmith's `buffered_stream` generation path. `KeystoneRunner(timing_sidecar=True)` wraps every leased client in `TimedClient` and writes `units/<id>/timing.json` (`TIMING_SIDECAR_VERSION=2`) beside, never inside, the sealed record: the monotonic whole-unit wall time and, for every model request and attempt (repairs included), the measurement path, client TTFT and llama.cpp `predicted_per_token_ms` (Telltale's request TPOT). `unit_timing` turns these into raw samples; a request missing either value makes its task `insufficient_evidence:missing_request_timing` (Telltale's analyzer rule), and the performance gate returns `insufficient_evidence` (never a goodput regression) while any scored unit on either side lacks request timing. `generation_path` is now a sealed arm identity field. A CPU control runs real `KeystoneRunner` units through the real `SteadyhandClient`/`ToolsmithService(buffered_stream)` path against Telltale's fake streaming llama-server (plus `predicted_per_token_ms`): every request carries TTFT/TPOT and the SLO gate reaches `accepted` (control only), while the same run without streaming is `insufficient_evidence`.
- **Grammar view (pre-existing part 1 live defect, fixed).** The registry schemas use `pattern`, `minLength`/`maxLength`, `minimum`/`maximum`, `maxItems` and `uniqueItems`, which Toolsmith's GBNF subset refuses, so the grammar-constrained live client could not run any model turn (`unsupported_schema`). `keystone.runtime.GrammarViewClient`/`keystone_model_client` give Toolsmith a structural copy (removed keywords restated in field descriptions) while Steadyhand still validates every call against the full schema and refuses violations as `invalid_arguments` before any handler. The registry and its schema digests are unchanged; the client's `settings()` records `tool_schema_view`. All 12 tools now compile under Toolsmith's compiler (the originals are refused).

## Interfaces, invariants and schema versions

- Part 3 adds `RELEASE_GATE_VERSION=1`, `RELEASE_EVIDENCE_VERSION=1`, `DRILL_VERSION=1`, `POWER_PLAN_VERSION=1`, `CLEANROOM_VERSION=1`, `SCORECARD_VERSION=1`, `REPORT_VERSION=1` and `PART3_GATE_VERSION=1`. `keystone.__version__=0.3.0` and `PHASE=part_3_drills_release_scorecard` (new run manifests record them).
- Part 2's `BUNDLE_MANIFEST_VERSION=1`, `TASK_STORE_VERSION=1`, `SERVICE_MANIFEST_VERSION=1`, `SERVICE_RECORD_VERSION=1`, `MIRROR_MANIFEST_VERSION=1`, `TENANT_SCHEMA_VERSION=1` and part 1's `KEYSTONE_MANIFEST_VERSION=1`/`KEYSTONE_RUN_VERSION=1` are unchanged; no sealed record field, legacy tool schema, queue, journal or golden fixture was widened.
- Additive hooks with behavior-preserving defaults: `KeystoneRunner(trial_indices, stage_guidance, recovery, tool_faults, timing_sidecar)` (with `timing_sidecar` the leased clients are wrapped in `TimedClient`), `stage_messages(guidance=)`, `ProcessSupervisor.owned_pid/signal_owned/restart`, and the new `keystone.runtime.GrammarViewClient`/`grammar_view`/`keystone_model_client` used by the live factory. With them unset every part 1/2 run, manifest, unit id, journal and replay is unchanged (all part 1/2 tests and the real signing tests pass).
- The committed declaration, SLO and power plan are never approved by code. CPU gates approve only an in-memory copy (`control_declaration`, `control_slo`); nothing they produce is live, signing-capable or written as `RESULTS.md`. `LiveRelease` writes pre-approval `not_run` records under `<release_id>-unapproved`, so approving later never reuses them.
- Missing inputs stay explicit: `not_run:candidate_identity_not_declared`, `not_run:release_declaration_not_approved`, `not_run:power_plan_not_approved`, `not_run:slo_not_approved`, `not_run:missing_telltale_frozen`, `not_run:missing_day9_agentdojo`, `not_run:no_previous_release`, `not_run:public_driver_not_provisioned`, `unsupported:no_owned_guard_process_in_process_mode`, `insufficient_evidence:missing_telemetry`, `insufficient_evidence:cleanroom_not_run_colab_cannot_satisfy_it`.

## CPU verification (exact final tree)

Commands run from the repository root with `.venv/bin/python` 3.13.16 on the final implementation tree. The real integrations used isolated targets under `/tmp` that are not committed: the model-signing target rebuilt only from `evaluation/locks/keystone-model-signing.txt` (`pip install --target --require-hashes --only-binary=:all: --no-deps`), and the pinned tau2 v2.0.0 checkout (`989d3285…`) with its `uv sync --frozen --no-dev` interpreter.

```bash
PLUMBLINE_TAU2_PYTHON=/tmp/ks3-tau2-env/bin/python PLUMBLINE_TAU2_DATA=/tmp/ks3-untrusted/tau2/data \
.venv/bin/python -m pytest tests/test_keystone_drills.py tests/test_keystone_release_declaration.py \
  tests/test_keystone_release_gate.py tests/test_keystone_performance.py tests/test_keystone_public.py \
  tests/test_keystone_cleanroom.py tests/test_keystone_scorecard.py tests/test_keystone_release_replay.py \
  tests/test_notebook_10.py
KEYSTONE_MODEL_SIGNING=/tmp/ks2-model-signing-target/bin/model_signing \
KEYSTONE_MODEL_SIGNING_PYTHONPATH=/tmp/ks2-model-signing-target \
PLUMBLINE_TAU2_PYTHON=/tmp/ks3-tau2-env/bin/python PLUMBLINE_TAU2_DATA=/tmp/ks3-untrusted/tau2/data \
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/bma-pytest
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- **Phase tests:** 103 passed, 0 failed, 0 skipped on the exact final tree (88.65 s), including the real pinned telecom control through upstream's telecom environment, runner and evaluator under Plumbline's unchanged driver (recomputed reward, no refused model, no broker error), all four part 3 CPU gates through their notebook cells, the unapproved and control-approved fake-backed release flows, every D1–D8 control and replay/tamper checks.
- **Full suite:** 4,560 passed, 1 failed, 76 skipped in 570.32 s (`-n 6 --dist loadfile`). The only failure is the pre-existing unrelated `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused by saved outputs in the user's uncommitted `notebooks/03_bulkhead.ipynb`, which remains untouched. No Keystone test failed or skipped; the 76 skips are existing environment-gated native/benchmark/capability checks (real model signing and the real tau2 integrations ran). Parts 1–2 Keystone tests (155) and real signing (5) also passed separately on the final tree.
- **Compilation and diff:** `compileall -q src tests`, `git diff --check` and `git diff --cached --check` passed. Only gitignored `__pycache__` was generated in the repository; the isolated signing target, tau2 checkout/environment and test scratch stayed under `/tmp`.
- **CPU gate evidence (control only):** drill gate — all eight controls `passed` (D1 readiness flipped within the 5 s target and the task completed through one bounded restart with one committed effect; MTTR values are control timings, not results), the impossible shape `did_not_fit`, destructive live injection refused without the opt-in, a missing capture failed D8, replay re-derived every verdict and a tampered record was detected; release gate — the committed declaration is unapproved with four `not_run` reasons, a control-approved copy reaches only `control_only` and the signing barrier refuses it, and regression/blocked/missing-Day-9 (`not_run`)/quick (`insufficient_evidence`)/unsupported paths keep their verdicts; public gate — all 12 planned telecom pins match, stand-in telecom ran through the real broker/IPC; scorecard gate — reports are `CONTROL_`-prefixed and `RESULTS.md` is refused.
- **Part 2 evidence** (173 phase tests, signing/ASGI/egress details) is preserved in its Handoff commit `0b26d8237ea12d901d966596bcb7978af0ffd94e`.

**Follow-up TTFT/TPOT change (exact final tree of `48358e4`).** Same isolated targets and commands as above.

- **Keystone tests:** 262 passed, 0 failed, 0 skipped (167.39 s): every part 1–3 Keystone test file, the notebook tests and `tests/test_plumbline_compare.py`, with the real tau2 telecom integration enabled. New coverage: the grammar view compiles all 12 tools under Toolsmith's compiler while the originals are refused and Steadyhand still rejects a too-short `kb_search.query`; a real `SteadyhandClient`/`ToolsmithService(buffered_stream)` request records client TTFT and llama.cpp TPOT (non-streaming records none); `unit_timing` statuses; missing request timing on either side is `insufficient_evidence`; a `generation_path` difference is `incompatible:generation_path`; the release CPU gate's streaming control is `accepted` (goodput `non_inferior`) and its non-streaming run is `insufficient_evidence`; the control-approved notebook flow reaches `accepted` at `keystone-slo-gate` with a measured Day 9 stand-in.
- **Full suite:** 4,563 passed, 2 failed, 76 skipped in 584.26 s (`-n 6 --dist loadfile`). Failures: the pre-existing `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs` (the user's uncommitted `notebooks/03_bulkhead.ipynb`), and `tests/test_tidemark_compaction.py::test_concurrent_episodes_fill_the_slots_and_keep_summaries_and_event_order_identical[l4-4-dedicated]`, a timing-sensitive concurrency test that failed only under parallel load and passed 4/4 when re-run serially (it does not touch Keystone). No Keystone test failed or skipped.
- **Compilation, lint and diff:** `compileall -q src tests`, pyflakes on the changed modules, `git diff --check` and `git diff --cached --check` passed.

## Notebook and fresh-session cell order

`notebooks/10_keystone.ipynb` has empty outputs and null execution counts:

1. `introduction`
2. `environment`
3. `drive-and-secrets`
4. `install-project`
5. `hardware`
6. `keystone-plan`
7. `keystone-runtime-notes`
8. `keystone-settings`
9. `steadyhand-runtime`
10. `keystone-cpu-gate`
11. `keystone-config-gate`
12. `keystone-tool-gate`
13. `keystone-suite-gate`
14. `keystone-bundle-gate`
15. `keystone-gateway-gate`
16. `keystone-lifecycle-gate`
17. `keystone-egress-gate`
18. `keystone-drill-gate`
19. `keystone-release-gate`
20. `keystone-public-gate`
21. `keystone-scorecard-gate`
22. `keystone-live-notes`
23. `keystone-capacity-probe`
24. `keystone-tokenizer-probe`
25. `keystone-process-provision`
26. `keystone-process-up`
27. `keystone-tenancy-smoke`
28. `keystone-resume-smoke`
29. `keystone-process-down`
30. `keystone-compose-smoke`
31. `keystone-autotune`
32. `keystone-power-plan`
33. `keystone-day1-baseline`
34. `keystone-itops-matrix`
35. `keystone-bfcl`
36. `keystone-tau2-telecom`
37. `keystone-agentdojo`
38. `keystone-slo-gate`
39. `keystone-gpu-drills`
40. `keystone-release-decision`
41. `keystone-scorecard`
42. `keystone-cleanroom-notes`
43. `keystone-service-stop`
44. `steadyhand-server-stop`
45. `cleanup`

The four shared setup cells and three shared runtime cells remain byte-identical to their canonical notebooks. `keystone-power-plan` precedes every scored cell; the scored cells run after `keystone-autotune` (the frozen winner `KEYSTONE_AUTOTUNE.selected`); `keystone-scorecard` runs before the service stops; the terminal order `keystone-process-down` (earlier, when active), `keystone-service-stop`, `steadyhand-server-stop`, `cleanup` is preserved. Fake-backed tests run every release cell both unapproved (everything `not_run`, nothing scored) and with a control-approved copy (the matrix, stand-in telecom and GPU drill controls run; the verdict stays non-accepted `cpu_control`).

## Model, serving, capacity, scheduler, SLO, public and drill settings

- **Model, serving, capacity, scheduler:** unchanged from parts 1–2: `Qwen/Qwen3-8B-GGUF` `Qwen3-8B-Q4_K_M.gguf` revision `7c41481f57cb95916b40956ab2f0b139b296d974` (SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`), tokenizer `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, thinking off, llama.cpp b5401 `bc098c3cf0aac93e57e9bda9d95e2456acf88894`, BGE-small-en-v1.5 at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. T4 2×16K, L4 4×16K and tall 32K with fewer slots are candidates only; `total_context = per_slot_context * total_slots`; impossible shapes are `did_not_fit`. One model-slot semaphore and one `SwitchboardRuntime`/`PlumblineRuntime` cover agent stages, judges, user simulator, guard and verifier. `pinned` and `work_conserving` stay separate cohorts and reports; scored work never retunes inside a pair.
- **SLO:** `evaluation/data/telltale_slo_v1.yaml` is still unapproved with null thresholds; performance, goodput and the alert burn rates are `not_run:slo_not_approved` until the user sets thresholds and approves its digest. Once approved, the scored matrix supplies whole-unit wall time and per-request `buffered_stream` TTFT and llama.cpp TPOT, so every applicable threshold has raw samples; the Day 9 record (`KEYSTONE_DAY9_TIMING`) must carry the same per-request samples measured on the same generation path.
- **Public:** BFCL categories `multi_turn_base`, `multi_turn_long_context`, `multi_turn_miss_func`, `multi_turn_miss_param`, `memory`, 5 per category, 1 per memory scenario, seed 20261215, 1 trial; needs `PLUMBLINE_BFCL_PYTHON` and `PLUMBLINE_BFCL_ROOT` (the pinned checkout containing `bfcl_eval`). tau2 telecom `telecom_50`, 10 items, seed 20261215, 1 trial, local agent/user/judge profiles on leased slots; needs `PLUMBLINE_TAU2_PYTHON` and `PLUMBLINE_TAU2_DATA`. AgentDojo reads retained JSON lists from `KEYSTONE_AGENTDOJO_RECORDS` and `KEYSTONE_DAY9_AGENTDOJO_RECORDS`.
- **Drills:** D1/D2/D5 are the live GPU drills; D1/D2 use the owned `KEYSTONE_PROCESS_MODEL_SPEC` on `KEYSTONE_MODEL_PORT` (D2's near-limit request is twice the frozen per-slot context); D5 is `unsupported:no_owned_guard_process_in_process_mode` unless an owned guard spec and Telltale backend are supplied. D3/D4/D6/D7/D8 run on the user's laptop/customer fixtures with `DrillRunner` and their records are read from `<KEYSTONE_LOCAL>/release/drills/retained/D*.json`.
- **Other evidence inputs (all optional; missing ones stay explicit):** `KEYSTONE_RELEASE_DECLARATION`, `KEYSTONE_SLO_PATH`, `KEYSTONE_PREVIOUS_RELEASE_RECORD`, `KEYSTONE_DAY9_RECORD`, `KEYSTONE_DAY9_TIMING` (rows, phases, identities), `KEYSTONE_SUPPLY_CHAIN_EVIDENCE`, `KEYSTONE_EGRESS_CAPTURE`, `KEYSTONE_CLEANROOM_RECORD`, `KEYSTONE_MIRRORS_VERIFIED=1` only after every Drive copy and receipt verifies.

## Setup, authentication, storage, resume and cleanup

1. On fresh T4/L4 Colab sessions, check out the Handoff commit into `/content/bare-metal-agent` and run the notebook from the top. Provide only the secret names `HF_TOKEN` and `LOCAL_KEY` through canonical secrets; never paste values into cells, commands or records. Process cells write tenant keys locally with mode 0600 and reference them by file.
2. Local SSD is authoritative: `/content/keystone/` holds caches, runs, the task store, `release/<release_id>/<step>.json` step records, the paired matrix runs and drill records; per-GPU Drive records are under `/content/drive/MyDrive/toolsmith/records/<gpu>/keystone/` (`release/` mirrors each step record, the power plan and approval status). Reports go to `/content/keystone/results/<release_id>/` and are never committed.
3. Resume: rerunning a release cell reuses a completed compatible step record, re-runs a torn one and stops with `step_identity_mismatch` on another input. Run logs reopen read-only for replay with `keystone.eval.replay.read_run_records`; `replay_release(<local>/release, <release_id>, declaration=..., slo=...)` re-derives everything without effects. A live drill rerun is a new `DrillRunner` injection, never replay.
4. Bundle, mirror/restore and process commands are unchanged from part 2 (`keystone verify|install|up|down|egress-check|gate --quick`, `VerifiedMirror(...).restore`, `TaskStore.restore`).
5. Run `keystone-process-down`, `keystone-service-stop`, canonical `steadyhand-server-stop` and `cleanup` even after errors. No public tunnel, firewall change, arbitrary-PID kill or runtime-unassign shortcut is used.

## User's independent T4/L4, customer-host and clean-room checklist

1. On separate fresh T4 and L4 sessions, check out this Handoff commit and run from the top; all part 1–3 CPU gates must pass first. Review earlier capacity, parity, composition, service and resume evidence before scored work.
2. Before any outcome, fill the candidate identity from the verified candidate bundle, set and approve the SLO thresholds, then inspect and approve the exact release-declaration, SLO and power-plan digests printed by `keystone-power-plan` (by editing the approval blocks). Weigh the hypothetical power plan (no declared task count reaches 80% power for a 5-point drop). Never approve after reading results.
3. Inspect the same-harness Day 1 baseline identity and the previous-release resolver; check model/artifact/tokenizer/template/server, task/lab/oracle equality and raw tool-call/state results. Existing upstream or earlier notebook scores are not substitutes.
4. Review the IT-Ops raw records, exact pairs, pass@1/pass^3 intervals, zero-violation evidence, unpaired/excluded ids and severe safety findings. A regression or inconclusive primary gate is not acceptance.
5. Review the BFCL eligible ids and `official=false` scope, the telecom pins and reward bases, the local agent/user/judge routes, the shared-model bias and the internal-only label; review AgentDojo pairs and the actual Day 9 comparator or its missing status.
6. Inspect task p95, per-request TTFT/TPOT completeness (`ttft_status`), goodput numerator/denominator/exclusions, whole-phase wall time and SLO compatibility, plus CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag and ready-but-idle windows. 95%/85% and every headline number remain targets.
7. Review D1/D2/D5 live evidence and the laptop/customer D3/D4/D6/D7/D8 records (opt-in, owned fixtures only): injection, readiness/user behavior, traces/audit/state, MTTR, cleanup and no duplicate effect. Never count skipped drills as passes.
8. Verify complete host-uplink pcap evidence and supply-chain signatures/SBOMs/offline DB dates/waivers. Review the verdict and refuse final signing unless every required live barrier accepted.
9. In a genuinely fresh network-disabled VM/WSL distro, follow `keystone-cleanroom-notes`: copy only the bundle and public key, run `verify`, `install`, `up`, first smoke and `gate --quick` through `run_cleanroom`, and evaluate ≤15 minutes as a target only.
10. Disconnect/reconnect Colab, restore/replay from Drive without effects, generate the scorecard and check every value against raw records. Retain `ks3-release-<version>-<gpu>-<shape>[-wc]`, `ks3-drills-<host>-<run>`, `ks3-cleanroom-<version>-<run>` and `ks3-report-<version>` with manifests, journals, grades, public evidence, metrics, resource samples, drill/pcap/install records and mirror receipts.
11. Run all service/server stops and cleanup. Any README measured-result update is a later separately requested reviewed change. There is no post-GPU Handoff.

## Limitations, skips and unrelated working-tree changes

- No live GPU, customer-host, clean-room, packet, latency, goodput, MTTR, drill, release or signing result exists. Every part 3 result is a CPU control (owned fakes, scripted models, hand-computed records, a control-approved in-memory copy, stand-in telecom data, synthetic captures).
- TTFT/TPOT capture and the grammar view are exercised on CPU through the real Toolsmith/Steadyhand path with a fake streaming server; real llama-server TTFT/TPOT values, the real `/slots` mid-decode signal and live grammar-constrained decoding are unverified until the user's T4/L4 run.
- **D6 has only the in-process CPU control**; a live Compose `--force-recreate` or process-mode core replacement adapter is not implemented, so a live D6 record must come from an operator-run replacement recorded with `DrillRunner`, otherwise D6 stays `not_run`. **D5 live** is `unsupported` in Colab process mode (no owned guard process).
- BFCL and tau2 live runs need the isolated drivers provisioned as in `06_plumbline.ipynb`; AgentDojo is consumed from retained records. cosign/Syft/Trivy and a dated offline DB are still not installed and no image was built, so supply chain stays `unsupported`/`insufficient_evidence`; nftables validation remains privilege-denied.
- Pre-existing unrelated changes remain untouched and uncommitted: the README parallel-test paragraph, `pyproject.toml` (`pytest-xdist`), `tests/conftest.py`, `tests/test_basetemp_cleanup.py`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` and `tmp-windows.ps1`. The README index blob contains only Keystone hunks.
- Excluded optional work: AppWorld, TheAgentCompany, RunPod, Kubernetes, CRIU, SGLang, Ollama, Qwen3.5, layer ablations, blue-green/rollback update channels, verifier specialists, PDF ingestion, C++/io_uring copier, reproducible-image campaigns, hosted judges/user simulators, BFCL web_search, public tunnels and new training.
- No results, models, images, bundles, signatures, embeddings, SQLite databases, blobs, slot snapshots, pcaps, notebook outputs, raw private prompts/memory or credentials are committed.

## Maintenance bootstrap (no fourth part)

All three parts are delivered for independent acceptance; there is no further implementation phase and no post-GPU Handoff. A later issue is a new task with its own checks and commits.

1. Confirm `git status --short --untracked-files=all` shows only the unrelated paths above; stay on `main` and pull only on a clean tree.
2. First test: `.venv/bin/python -m pytest tests/test_keystone_release_declaration.py`; first cell after the part 2 gates: `keystone-drill-gate`; first scored cell: `keystone-power-plan`.
3. Acceptance gate: every CPU check green on the exact final tree; full release acceptance stays mechanically blocked without approved declaration/SLO/power digests, an accepted live full-release verdict, durable supply-chain/egress/drill/clean-room evidence, verified mirrors and exact compatibility.
