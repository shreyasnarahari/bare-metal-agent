# Keystone Handoff

Canonical operational state for a fresh Keystone session. The three numbered files are the implementation plan; this file is not a fourth plan part. Read this Handoff, Git status/history, the linked plans and source brief before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. [Part 1](01-composition-itops-lab-and-suite.md) (M0–M2) and [part 2](02-offline-bundle-tenant-gateway-and-lifecycle.md) (M3–M8) are implemented and CPU-tested; independent T4/L4, customer-host and clean-room review is pending and never blocks part 3. [Part 3](03-drills-release-gate-and-scorecard.md) is the next unfinished part.
- **Base commit:** `70de75882b715541056fc47646d8ffb3193d8f25` (`Telltale: hand off part 5 for GPU acceptance`), the commit planning started from.
- **Part 1 implementation commit:** `2d29eb720d3501d479fdaaa67624db2341bae20c` (`Keystone: implement part 1 composition and IT-Ops suite`).
- **Part 1 Handoff / previous Keystone Handoff commit:** `ab8c44c5511db4038e6005508dd9ee645096e520` (`Keystone: hand off part 1 for GPU acceptance`).
- **Part 2 implementation commit:** `51cc975dc8cb70fffd06f01403a6c297e24bbe60` (`Keystone: implement part 2 offline appliance and tenant service`).
- **Current Handoff commit:** the commit that adds this file (`Keystone: hand off part 2 for GPU acceptance`); it is deliberately not self-referential. Implementation and Handoff SHAs remain distinct.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch was created.
- **Prepared (UTC):** 2026-12-15T13:50:58Z.
- **Source brief:** [Agent Track Day 10 of 10](https://agent-track-day-10-of-10-nov-16-2026-7hod.pages.grok.bot/), iframe canvas content revision `19ddeb4f9e8a7bc606f6c377ef9c621e`.
- **Live evidence:** No live GPU run has been performed. No T4/L4, customer-host, clean-room, model-quality, packet, latency, goodput, utilization, installation, MTTR or release result exists or is claimed. All part 2 numbers below are CPU controls, fake-backed plumbing or parser checks, never live acceptance evidence.

## Delivered scope (part 1, M0–M2, preserved)

Part 1 delivered the strict JSON-subset configuration and overlays, explicit `compose(config, resources, secrets)` graph and `config_hash`, exactly one `SwitchboardRuntime`/`PlumblineRuntime` behind `KeystoneRuntime`, 12 governed IT-Ops tools on a resettable SQLite lab, 40 runbooks, an 80-task suite with a sealed 24-task holdout, independent oracles and controls, claimed/fsynced units, bounded infrastructure retries, scripted approvals, capacity/frozen-stage guards, recorded-first crash resume and effect-free replay. `KEYSTONE_MANIFEST_VERSION=1` and `KEYSTONE_RUN_VERSION=1` remain unchanged. The part 1 implementation had 95 phase tests; its reference controls pass 80/80, null controls fail 80/80, and all 80 replay controls are effect-free. Its complete model, suite, journal and oracle behavior is preserved by part 2 and its tests.

## Delivered scope (part 2, M3–M8)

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

## Interfaces, invariants and schema versions

- `BUNDLE_MANIFEST_VERSION=1`, `TASK_STORE_VERSION=1`, `SERVICE_MANIFEST_VERSION=1`, `SERVICE_RECORD_VERSION=1`, `MIRROR_MANIFEST_VERSION=1`, `TENANT_SCHEMA_VERSION=1`. `keystone.__version__=0.2.0` and `PHASE=part_2_offline_tenant_lifecycle`.
- Part 1's `KEYSTONE_MANIFEST_VERSION=1`, `KEYSTONE_RUN_VERSION=1`, config/snapshot/suite/KB/oracle/runtime versions and unit/episode identities are unchanged. No legacy tool schema, queue, journal, golden fixture or replay record was widened.
- `SERVICE_MANIFEST.json` links graph/config, tenant schema/key ids (not secrets), bundle/network/process identities, retention and storage schema. Service records link existing Steadyhand/Switchboard journals, Bulkhead audit and Tidemark checkpoints rather than duplicating them.
- Events and task approval views carry only pseudonymous ids, state, reason, ask id and exact request hash; raw prompts, API keys, tool arguments, memory and packet payload are excluded. Local private task/effect records are not public SSE data.
- Missing inputs stay `not_run:missing_whetstone_artifact`, `not_run:missing_telltale_frozen` and `not_run:slo_not_approved`. There is no `release_accepted` path in part 2 and no final production signature.

## CPU verification (exact final tree)

Commands run from the repository root with `.venv/bin/python` 3.13.16. The real signing integration used the isolated target generated only from `evaluation/locks/keystone-model-signing.txt`; disposable P-256 keys and tiny models stayed under `/tmp` and were not committed.

```bash
KEYSTONE_MODEL_SIGNING=/tmp/ks2-model-signing-target/bin/model_signing \
KEYSTONE_MODEL_SIGNING_PYTHONPATH=/tmp/ks2-model-signing-target \
.venv/bin/python -m pytest -q tests/test_keystone_config.py tests/test_keystone_composer.py \
  tests/test_keystone_runtime.py tests/test_keystone_tools.py tests/test_keystone_policy.py \
  tests/test_keystone_suite.py tests/test_keystone_runner.py tests/test_keystone_replay.py \
  tests/test_keystone_bundle.py tests/test_keystone_signing.py tests/test_keystone_install.py \
  tests/test_keystone_gateway.py tests/test_keystone_tenancy.py tests/test_keystone_service.py \
  tests/test_keystone_resume.py tests/test_keystone_process.py tests/test_keystone_egress.py \
  tests/test_notebook_10.py tests/test_plumbline_compare.py
KEYSTONE_MODEL_SIGNING=/tmp/ks2-model-signing-target/bin/model_signing \
KEYSTONE_MODEL_SIGNING_PYTHONPATH=/tmp/ks2-model-signing-target \
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/bma-pytest
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- **Phase tests:** 173 passed, 0 failed, 0 skipped on the exact final tree (161.30 s). This includes real model-signing clean verification and tamper refusal, FastAPI two-tenant/SSE/approval controls, real SQLite resume, owned process controls, the composed approved retry and all notebook gates.
- **Full suite:** 4,469 passed, 1 failed, 77 skipped in 669.01 s (`-n 6 --dist loadfile`). The only failure is the pre-existing unrelated `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused by saved outputs in the user's `notebooks/03_bulkhead.ipynb`, which remains untouched. No Keystone test failed. The 77 skips are existing environment-gated native/benchmark/capability checks; real Keystone signing was enabled and did not skip.
- **Compilation and diff:** `compileall -q src tests`, `git diff --check` and `git diff --cached --check` passed. No generated non-deliverables were added to the repository.
- **Deployment checks:** `docker compose ... config --quiet` passed for both laptop-cpu and onprem-gpu overlays using syntactically valid dummy digest values only for parsing; no image/container was pulled or started. `/usr/sbin/nft --check --file deployment/nftables/keystone.nft` reached netlink but was denied by host privilege, so no nftables validation or application is claimed.
- **CLI checks:** editable no-dependency installation succeeded; the installed `keystone config lint` worked, and `keystone gate --quick` returned exit 4 with `not_run:slo_not_approved` and `release_accepted: false`. The shipped tenant example parses and its read-only/operator boundaries were tested.
- **Real isolated signing:** `model_signing --help`, `--version`, `sign key --help` and `verify key --help` matched the inspected interface. A disposable P-256 tiny-model sign/verify passed and tampering was rejected. cosign, Syft and Trivy binaries were unavailable, so no cosign/SBOM/scan result is claimed.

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
18. `keystone-live-notes`
19. `keystone-capacity-probe`
20. `keystone-tokenizer-probe`
21. `keystone-process-provision`
22. `keystone-process-up`
23. `keystone-tenancy-smoke`
24. `keystone-resume-smoke`
25. `keystone-process-down`
26. `keystone-compose-smoke`
27. `keystone-autotune`
28. `keystone-service-stop`
29. `steadyhand-server-stop`
30. `cleanup`

The four shared setup cells and three shared runtime cells remain byte-identical to their canonical notebooks. Fake process tests cover bring-up, two-tenant controls, stop/restart, mirror/restore and exact stop order. No Docker, customer installer, firewall or public tunnel runs in Colab.

## Model, serving, capacity and scheduler settings

- **Primary model:** `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`; tokenizer `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, Qwen3 template with thinking off and the existing GBNF path. GGUF and tokenizer revisions remain distinct.
- **Serving:** llama.cpp b5401, commit `bc098c3cf0aac93e57e9bda9d95e2456acf88894`; Jinja, full GPU offload when fitted, exact measured context/parallel settings and capability-probed server arguments. vLLM stays the separate explicit 0.34.0 profile; Qwen3.5/newer llama.cpp/FP8/Qwen3-Embedding are not implicit substitutions. BGE-small-en-v1.5 remains at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` on CPU with capped threads.
- **Capacity candidates only:** T4 2×16K, L4 4×16K, tall 32K with fewer slots. Slots shrink before context and `total_context = per_slot_context * total_slots`; impossible required shapes are `did_not_fit`. One model-slot semaphore and one `SwitchboardRuntime`/`PlumblineRuntime` cover all stages. `pinned` and `work_conserving` stay separate. No T4/L4 result exists.
- **Process settings:** offline flags `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE`, `VLLM_NO_USAGE_STATS` and `DO_NOT_TRACK=1`; fixed argv and process groups, one startup restart, bounded logs/readiness and reverse stop. Model runs before core so five one-step samples can set the probe p99 before service admission. This p99 is a declared small-sample lifecycle probe, not an SLO or performance claim.

## Setup, authentication, storage, resume and cleanup

1. On fresh T4/L4 Colab sessions, check out the Handoff commit into `/content/bare-metal-agent` and run the notebook from the top. Provide only the secret names `HF_TOKEN` and `LOCAL_KEY` through canonical secrets. Process cells generate two tenant keys locally and write them with mode 0600 under `/content/keystone/process/secrets`; only file references enter service records. Never paste values into cells, commands or records.
2. Local SSD is authoritative: `/content/keystone/` holds caches, part 1 runs, `process/service-record.json`, `service/tasks.sqlite`, service runs and bounded process logs. Per-GPU Drive records are under `/content/drive/MyDrive/toolsmith/records/<gpu>/keystone/`; process mirrors use `service-mirror/`. No database, private prompt, raw key or pcap is committed to Git.
3. Bundle commands require explicit public driver records and never private customer keys: `keystone verify --bundle PATH --driver-config public-drivers.json`; `keystone install --bundle PATH --driver-config public-drivers.json --install-root ROOT --egress-evidence complete-evidence.json`. Missing tools/images/probes fail closed. `up` requires either a complete service/process record or locked Docker and five-task smoke records. `down` never deletes named volumes.
4. **Mirror/restore:** stop the core to flush the store, then `VerifiedMirror(MIRROR_ROOT).restore(NEW_DIRECTORY / 'objects')`; call `TaskStore.restore(NEW_DIRECTORY / 'objects' / 'tasks.sqlite', NEW_DIRECTORY / 'store')`. Inspect effects before `runner.recover_accepted()`. Ordinary `RecordedFirst` replay forbids live calls and does not reinstall, re-sign, rescan or touch Drive.
5. Run `keystone-process-down`, `keystone-service-stop`, canonical `steadyhand-server-stop` and `cleanup` even after errors. No public tunnel, keep-alive trick, firewall change, arbitrary-PID kill or runtime-unassign shortcut is used.

## User's independent T4/L4 and customer-host checklist

1. Run the exact committed notebook on fresh T4 and L4 sessions; all earlier part 1/2 CPU gates must pass before process provisioning. Inspect exact GGUF/tokenizer/template/server identities, fit attempts, `total_context`, frozen resources and every `did_not_fit`/`unsupported` row.
2. Inspect local-only process provisioning, locked isolated environments, offline cache-miss failures and loopback binding. Missing Whetstone/Telltale/SLO inputs stay missing. Colab is not air-gap certification.
3. Exercise two tenants, idempotency, cross-tenant task/ticket/memory/trace attempts, quotas, ASK resource release, exact approvals and SSE `Last-Event-ID`. Inspect that no approval broadens policy or taint and no SSE event exposes a prompt or tool arguments.
4. Interrupt owned model/core processes at declared points. Check intake refusal, safe checkpoints, readiness transitions, verified Drive restore and no duplicate ticket/remediation. Awaiting tasks must hold no model/worker lease.
5. Review all fit/resource/queue/slot/migration/Drive-lag records and whole-phase wall time without treating small-sample process probes, 95%/85% targets or unscored smoke tasks as performance or quality results. Keep GPU/engine/cache cohorts separate.
6. On a separate supported Linux customer host, verify a prerelease/test bundle offline, review SBOM/scan DB dates/waivers, load exact images, prove toolhost capabilities without `--privileged`, and save existing firewall state before any reviewed change. Images/SBOMs/scans are not built here.
7. Run every service's DNS/TCP/HTTP probes and capture the host uplink for the entire declared smoke. Inspect capture completeness, interface, IPv4/IPv6, five-tuples, allowlists and audit links. Empty/truncated/unparsable evidence is insufficient; zero non-allowlisted packets is a target, not a prewritten result.
8. Disconnect Colab, restore from verified Drive copies and replay without effects. Retain `ks2-bundle-<version>`, `ks2-service-<gpu>-<shape>[-wc]` and `ks2-egress-<host>-<run>` with manifests/inventories/public-key ids, stores/backups, journals/events/approvals/effects, readiness/process logs, redacted pcap summaries, resource samples and mirror receipts.
9. Run all stops in the documented order. No customer acceptance, final release signature or post-GPU Handoff is produced by this checklist.

## Limitations, skips and unrelated working-tree changes

- No live GPU, Docker customer deployment, real host packet capture, clean-room run, final SBOM/scan DB, customer image or production signature was produced. cosign/Syft/Trivy and the dated offline scan DB remain unsupported; nftables validation was privilege-denied. Compose checks are parser-only.
- Live cells are implemented but unrun. Fake-backed tests exercise the real control plane, service factory, composed runtime and process supervisor, never model quality. No full release gate or final acceptance is claimed.
- Pre-existing unrelated changes remain untouched and uncommitted: the README parallel-test paragraph, `pyproject.toml` (`pytest-xdist`), `tests/conftest.py`, `tests/test_basetemp_cleanup.py`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` and `tmp-windows.ps1`. The README and `pyproject.toml` index blobs contain only Keystone hunks.
- Excluded optional work: AppWorld, TheAgentCompany, RunPod, Kubernetes, CRIU, SGLang, Ollama, Qwen3.5, layer ablations, blue-green updates, verifier specialists, PDF ingestion, C++/io_uring copier and reproducible-image campaigns.
- No results, models, images, bundles, embeddings, SQLite databases, blobs, slot snapshots, pcaps, notebook outputs, raw private prompts/memory or credentials are committed.

## Next implementation phase bootstrap (part 3)

1. Confirm `git status --short --untracked-files=all` shows only the unrelated paths above; stay on `main` and pull only on a clean tree. Preserve part 1/2 SHAs and delivered scope.
2. Start [part 3](03-drills-release-gate-and-scorecard.md): seal `keystone_release_gate_v1.json`, drill/alert declarations, supplemental telecom lock and hypothetical power/approval checks before reading any outcome. Do not approve the current null SLO or infer Day 1/Day 9/Whetstone evidence.
3. First new test: `.venv/bin/python -m pytest tests/test_keystone_release_declaration.py`. First new cell after part 2's CPU gates: `keystone-drill-gate`, followed by `keystone-release-gate`, `keystone-public-gate` and `keystone-scorecard-gate`; add `keystone-power-plan` before any scored live cell.
4. Acceptance gate: D1–D8 and all CPU checks green on the exact final tree; full release acceptance remains mechanically blocked without an accepted live full-release verdict, approved declaration/SLO/power hashes, durable supply-chain/egress/drill/clean-room evidence and exact compatibility. Final production signing stays part 3 only.
5. After verification, use the exact-path implementation commit `Keystone: implement part 3 drills release gate and scorecard`, a separate pre-GPU Handoff commit, `git push origin main` and `git ls-remote` verification. There is no fourth part or post-GPU Handoff.
