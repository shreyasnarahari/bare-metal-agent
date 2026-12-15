# Part 2 — Offline bundle, tenant gateway, deployment and lifecycle

**Track and source:** [Keystone, Agent Track Day 10 of 10](https://agent-track-day-10-of-10-nov-16-2026-7hod.pages.grok.bot/), canvas content revision `19ddeb4f9e8a7bc606f6c377ef9c621e`, especially both deployment diagrams, bundle layout, serving caveats, M3–M8 and the operational pitfalls.
**Milestone / effort:** brief M3–M8 (1.5 + 1.5 + 0.5 + 1.5 + 1 + 1 = 7 working days): artifacts/bundle, Compose, egress proof, gateway/tenancy, lifecycle/resume and Colab process mode. Cold-start, install-time and packet targets are not local results.
**Package / component:** `src/keystone/{bundle,gateway,service,process}.py` and subpackages, `deployment/`, and the part 2 notebook cells.
**Depends on:** [part 1](01-composition-itops-lab-and-suite.md): strict config/component graph, 12 governed tools, IT-Ops state/oracles, one bounded runtime, manifests and replay.
**Concrete outputs:** exact-byte signed offline bundle, SBOM/scan/provenance evidence, verified atomic installer, least-privilege Compose and process-mode supervisors, packet-checked egress command, authenticated per-tenant sync/async API, approval/SSE flows, durable task store, graceful drain and exact resume.

## Outcome and scope

Turn the part 1 component graph into an operable appliance without weakening any agent/security boundary. The customer experience is:

```bash
./keystone verify
./keystone install
./keystone up --profile onprem-gpu
./keystone gate --quick
```

`verify` is offline and fail-closed. `install` verifies before changing installation state, loads only pinned images, creates declared volumes/configuration and runs egress probes whose external connections must fail. `up` waits for readiness and runs five declared smoke tasks. `gate --quick` is only the declared 20-task subset plus an SLO probe, never the full release gate. Every command has bounded timeouts, stable exit codes and redacted JSON evidence.

The Compose topology follows the brief:

```text
management NIC -> edge gateway (the only published service)
                     |
                internal core -> agent runtime -> model and guard
                     |              |
                     |          internal tools -> toolhost -> lab/customer allowlist
                     |
                internal obs -> collector / Jaeger / Prometheus

local volumes: journal, memory, tickets, traces, Prometheus
read-only bundle: exact models, images, schemas, grammars, prompts and evals
```

`internal: true` is not treated as proof. The gateway's published-port network can reach out, embedded DNS can leak, and offline flags only reduce hidden downloads. Host firewall rules plus DNS/TCP/HTTP probes and a host-uplink packet capture are required on a supported Linux customer host. Colab process mode has internet and therefore provides offline-miss/control evidence, not an air-gap certification.

## What already exists

- `src/toolsmith/provision.py`: shared Drive caches, validated llama.cpp builds/GGUFs, atomic local restore and managed health checks. Reuse model/build identity; do not introduce a second downloader or load models directly from Drive.
- `src/toolsmith/artifacts.py`: `is_gguf`, `copy_file_atomic`, whole-line `copy_snapshot` and `MirroredFile`. Reuse atomic semantics; the bundle verifier adds streaming SHA-256 and complete inventory checks.
- `src/whetstone/artifacts.py`, `profiles.py`, `serving.py`: `ArtifactManifest`, `verify_artifact`, exact adapter rows, vLLM 0.34.0 and llama.cpp b5401 pins. Sign and serve the exact selected artifact, not an assumed upstream equivalent.
- `evaluation/locks/telltale.json`, `src/telltale/profiles.py`, `src/telltale/guards/serving.py`: existing guard/model inventories and isolated serving probes. Reference them additively; no duplicate model cache.
- `src/telltale/telemetry.py`, `recording.py`, `backends.py`, `collector.py`, `jaeger.py`, `prometheus.py`: bounded content-free tracing and local observability lifecycle. Reuse loopback-only defaults and drain semantics.
- `src/telltale/slo.py`: approved-digest SLO contract. The current SLO is not approved; this part must not silently approve it or claim Day 9 defaults were measured.
- `src/steadyhand/replay.py`, `manifest.py`, `src/tidemark/session.py`, `memory_backup.py`: claimed resume, safe checkpoints, snapshot restore and recorded-first model/memory behavior. Compose these into process lifecycle rather than replacing them.
- `src/steadyhand/executor.py`: server-only idempotency keys and `execution_context`; external effects never run in-process without a backend.
- `src/bulkhead/probe.py`, `backends/`, `proxy.py`, `bridge.py`, `supervisor.py`: real sandbox tiers, per-call egress policy, governed processes and no host fallback. Toolhost capabilities must be proven inside the actual container.
- `src/bulkhead/policy.py`, `approvals.py`, `guardrails.py`: exact ASK/grant semantics and advisory guard degradation. Approval cannot launder taint or broaden tenant scope.
- `src/switchboard/runtime.py`, `checkpoint.py`, `replay.py`, `src/plumbline/runtime.py`: one physical scheduler, bounded workers/pools, checkpoints and no-effect replay. Part 2 owns service persistence, not another model scheduler.
- `src/plumbline/runner.py`: `copy_verified`, consistent checkpoint copies and restore validation. Use verified object-first/manifest-last Drive copies.
- `src/toolsmith/api.py`: OpenAI-compatible low-level shim, explicitly not a tool-executing front door. Keystone's gateway invokes the composed agent and never exposes the model server publicly.
- `pyproject.toml`: FastAPI/httpx/pydantic are core; uvicorn is a Colab extra. Use the installed ASGI stack and explicitly provision the locked production server; no aiohttp, Docker SDK, PyYAML or new core dependency.
- `evaluation/locks/{whetstone,telltale,plumbline}.json`: exact existing model, serving, guard, BFCL and tau2 identities. Keystone's lock references their file hashes/JSON pointers rather than mutating old run identities.
- `tests/exec_support.py`, `cgroup_fake.py`, existing notebook fake-server patterns: real control-plane/fake-backed test conventions for supervisors, resource limits and live wiring.

There is no existing Keystone auth, tenant task store, bundle format, Compose file, installer or process supervisor to reuse. Those are new here. There is also no existing live Whetstone export, Telltale frozen configuration or Day 9 accepted SLO in the repository; missing ones remain `not_run:missing_whetstone_artifact`, `not_run:missing_telltale_frozen` and `not_run:slo_not_approved` without inventing substitutes.

## What this part adds

```text
src/keystone/bundle/__init__.py
src/keystone/bundle/manifest.py                  # BUNDLE_MANIFEST_VERSION=1, complete safe inventory
src/keystone/bundle/copy.py                      # bounded streaming copy + SHA-256, atomic object install
src/keystone/bundle/signing.py                   # isolated model_signing/cosign drivers, key-file only
src/keystone/bundle/sbom.py                      # pinned Syft/Trivy isolated drivers and waiver records
src/keystone/bundle/provenance.py                # exact conversion/quantization/compiler/imatrix identity
src/keystone/bundle/verify.py                    # offline signatures, files, images, extra/tamper detection
src/keystone/bundle/install.py                   # transactional install, image load, volumes and rollback of partial setup
src/keystone/gateway/__init__.py
src/keystone/gateway/app.py                      # FastAPI front door, health/readiness and typed errors
src/keystone/gateway/auth.py                     # salted API-key hashes, constant-time verification and TLS policy
src/keystone/gateway/tenants.py                  # strict tenants.yaml, narrowed policies and namespaces
src/keystone/gateway/quotas.py                   # bounded token buckets/concurrency, backpressure and Retry-After
src/keystone/gateway/tasks.py                    # sync chat, async tasks, idempotency and SSE event views
src/keystone/gateway/approvals.py                # exact one-shot ASK decisions and linked approved retries
src/keystone/service/__init__.py
src/keystone/service/store.py                    # TASK_STORE_VERSION=1, SQLite tasks/events/approvals/effects
src/keystone/service/runner.py                   # accepted/running/awaiting_approval/terminal state machine
src/keystone/service/lifecycle.py                # intake close, SIGTERM drain, safe checkpoints and exit behavior
src/keystone/service/resume.py                   # recorded prefix, effect reconciliation and resource reacquisition
src/keystone/service/retention.py                # per-store retention, 80% alert and 95% typed admission refusal
src/keystone/process.py                          # fixed-argv process-mode supervisor and offline environment
src/keystone/egress.py                           # per-service DNS/TCP/HTTP probes and pcap verdict parser
src/keystone/cli.py                              # verify/install/up/down/config/egress-check/gate command surface
deployment/docker-compose.yml                    # edge/core/tools/obs, healthchecks, limits and stop grace
deployment/images/                               # non-root Dockerfiles and pinned base-digest lock references
deployment/nftables/keystone.nft                 # reviewed gateway-bridge outbound drop rules; never auto-applied blindly
deployment/systemd/keystone.service              # optional customer lifecycle wrapper, not Colab
configs/keystone/tenants.yaml                    # JSON-subset YAML example with salted hashes/file refs only
configs/keystone/profiles/onprem-gpu.yaml         # completed deployment overlay
configs/keystone/profiles/laptop-cpu.yaml         # completed Compose CPU overlay
ops/phone-home.md                                # required inventory of offline/telemetry flags and residual risks
ops/OBSERVABILITY.md                             # local-only UI/SSH-tunnel operations, no public tunnel
evaluation/locks/keystone.json                   # supply-chain binaries/packages, docs, image and environment pins
evaluation/data/keystone_egress_v1.json          # probe/allowlist/pcap evidence declaration
tests/fixtures/keystone/bundle/                  # tiny signed/test-key inventories and tamper/extra/path cases
tests/fixtures/keystone/gateway/                 # two-tenant auth/quota/approval/SSE controls
tests/fixtures/keystone/service/                 # drain/kill/unknown-effect/disk-pressure records
tests/fixtures/keystone/process/                 # fake servers, help output and offline-cache probes
tests/test_keystone_bundle.py
tests/test_keystone_signing.py
tests/test_keystone_install.py
tests/test_keystone_gateway.py
tests/test_keystone_tenancy.py
tests/test_keystone_service.py
tests/test_keystone_resume.py
tests/test_keystone_process.py
tests/test_keystone_egress.py
tests/test_notebook_10.py
notebooks/10_keystone.ipynb
Keystone/Handoff.md
```

The release gate and final production signature are part 3. Part 2 can create an explicitly labeled `prerelease` candidate with disposable test keys to test signing/verification. It can never set `release_accepted` or bypass the part 3 evidence barrier.

## Inspected external interfaces and dependency boundary

The following interfaces were inspected from their actual packages/sources before designing adapters. They are live/build-only isolated tools, not additions to core `pyproject.toml` dependencies.

- **`model-signing==1.1.1`**, Apache-2.0, Python >=3.9. Wheel `model_signing-1.1.1-py3-none-any.whl`, 73,280 bytes, SHA-256 `98eeb28bad960d7a3728045d0d3e424afcaba1740792c6d31a6afbc269bf28e7`; sdist SHA-256 `f8e0c1f81fe1bdc5c84f50e2db247f5283aa40ba5061b1d889196a1f8434dc5d`. The wheel's console entry point is `model_signing = model_signing._cli:main`. The inspected key commands use literal underscores: `model_signing sign key MODEL_PATH --private_key KEY --signature model.sig` and `model_signing verify key MODEL_PATH --public_key KEY --signature model.sig`. Do not use the unreleased `digest` command. Do not pass `--allow_symlinks` or `--ignore_unsigned_files`; signature paths are excluded by the library itself. Direct dependencies include `blake3`, `click`, `cryptography`, `in-toto-attestation`, `sigstore-models>=0.0.5` and `sigstore>=4.0`; the implementation lock must contain the complete isolated resolution and every wheel hash, not just these direct requirements.
- **cosign v3.1.6**, source commit `252f10a80ba871152a12e5ee324ad1e02c85d079`. Inspected Linux AMD64 asset SHA-256 `318a99ade4156a0c4113aa983b46c0a0830fa7896a096c63121ee47b610a94c6`. `doc/cosign_save.md` SHA-256 `60e6846b606d66fb284e15d700181ad10587de021ef1c18a6e4794d10d3e362c` confirms `cosign save --dir <path> <IMAGE>`. `doc/cosign_verify.md` SHA-256 `3120872d31010e43b5140f681afd49146d11c68da363f112cd87d564108be7c6` confirms `--local-image` and the documented `--insecure-ignore-tlog` trade-off: artifacts without a transparency-log entry cannot be publicly verified. Key-based blob verification uses the pinned v3 `--bundle ... --key ...` interface; `.sig` in the bundle tree denotes the Sigstore bundle bytes, not an assumed raw signature format.
- **Syft v1.57.2**, source commit `1a72047fd46c72e0a12ee77e24b23d2316753d08`, Linux AMD64 tar SHA-256 `ad92bd3ec1b94a3df01d4d0aec199afa9c42b72e86da436ff5f837914d32706b`. This is the inspected current patch release, rather than pretending the brief's v1.57.1 text is the local result. Generate SPDX JSON for every image in the isolated online build and hash it into the outer manifest.
- **Trivy v0.77.0**, source commit `4443afacf0ed5869ea54462418ba06d9aaecdc0d`. The pinned `docs/guide/advanced/air-gap.md` SHA-256 is `bd798aa64085993b5fff10968f4192d4b3fcd18eab85161032a44ae6c933a665`; it confirms `--offline-scan` and that both `--skip-version-check` and `--disable-telemetry` are required. The lock must also pin the selected Linux asset, offline vulnerability DB and its date. A scan with a missing/stale undeclared DB is `unsupported`, never a zero-CVE pass.

Docker 29.1.3, Compose 2.40.3, tcpdump 4.99.6 and nftables 1.1.6 are present on this development host, but those versions are environmental observations, not customer compatibility claims. The deployment lock pins customer image/digest/tool versions separately. No external binary is invoked until its path, version and digest match the lock.

## Detailed interfaces, data structures, configuration, and invariants

### Bundle inventory, signing and install

`MANIFEST.json` contains `BUNDLE_MANIFEST_VERSION=1`, SemVer/release/prerelease status, code/config/target/suite hashes, created-by identity, image/platform digests, model/artifact/provenance identities and an ordered `files` array of `{path,size,sha256,role}`. Paths are relative UTF-8 POSIX names with no absolute path, `..`, backslash ambiguity, duplicate normalized name, symlink, hardlink, device, socket or unknown role. Zero-length files are explicitly inventoried. Payload covers models actually served, tokenizers/templates, grammars/schemas/prompts, embeddings/index inputs, eval suites/oracles, images, SBOMs/scans and the CLI/runtime source or wheel.

The outer manifest lists `model.sig`, SBOM/scan evidence and every payload file, but excludes itself and `MANIFEST.json.sig` to avoid self-reference. `model.sig` covers the exact model directory with model-signing. `MANIFEST.json.sig` signs the canonical outer manifest, thereby signing the SBOMs and model signature as well. A signing failure leaves no complete marker. Verification checks public-key identity, manifest signature, model signature, exact image digests, every file hash/size and absence of extras before reporting `verified`.

`BundleCopier` hashes while copying in bounded chunks to a same-filesystem temporary file, fsyncs, checks the expected final digest/size and atomically renames. Source mutation, short copy, disk full, changed metadata or digest mismatch removes the temporary and names the path. Large-file parallelism is bounded by RAM/disk and never one process per shard. The standard-library implementation is core; the brief's C++/io_uring/Merkle idea is optional stretch work.

`keystone verify` emits `{status,release,bundle_sha256,checks,first_failure}` and exits nonzero on any failure. `install` uses a new versioned staging root and an atomic current-release pointer only after verification, image load, config/volume creation and failed-connect egress checks succeed. It never deletes the previous release as a side effect of a failed install. Private keys are online/build-only `*_file` inputs, never bundled or logged; customer verification needs only the pinned public key.

Provenance records exact source/model/adapter hashes, llama.cpp commit/build flags, converter/quantizer argv, compiler and imatrix bytes/hash. Merged LoRA, GGUF LoRA and PEFT runtime LoRA are different artifacts. Reproducibility claims apply only to artifacts actually rebuilt and compared in part 3.

### Tenant gateway and API contract

`tenants.yaml` is strict JSON-subset YAML. Each tenant record has a stable tenant id, salted password-hash record for a high-entropy API key, allowed model/adapter aliases, a narrowed Bulkhead `TaskPolicy`, token/step/tool ceilings, rate/concurrency limits, memory/KB/ticket/trace namespaces and retention class. Inline API keys are rejected. Use a reviewed standard-library KDF such as PBKDF2-HMAC-SHA256 with a per-record random salt and pinned work factor, plus `hmac.compare_digest`; iterations and algorithm are versioned. The API key is never a task id, journal field or trace attribute.

The server derives tenant scope from authenticated credentials on every request. Client-supplied tenant fields cannot widen it. A tenant's policy is intersected with the task ceiling through Bulkhead narrowing; widening fails closed. Model servers bind only to `core` or loopback. Production ingress requires TLS on the declared management address; Colab process mode binds loopback only and never creates a public tunnel.

Endpoints and failure behavior:

- `POST /v1/chat/completions`: authenticated full-agent synchronous task for model alias `keystone-itops`; unsupported OpenAI fields are typed 400 errors, not silently ignored.
- `POST /v1/tasks`: returns 202 with task id and event URL. A required `Idempotency-Key` is scoped to tenant+route; same key/body returns the original task, same key/different body returns 409.
- `GET /v1/tasks/{id}` and `/events`: return only the authenticated tenant's task. Unknown and cross-tenant ids are indistinguishable 404s. SSE is a bounded view of committed events, with monotonic event ids, replay from `Last-Event-ID`, heartbeat, disconnect handling and no private raw prompts.
- `POST /v1/tasks/{id}/approvals/{ask_id}`: accepts exactly `approve` or `deny`, the recorded request hash and an idempotency key. An expired/consumed/mismatched grant returns 409; approval creates the existing linked approved retry and never changes trust.
- `/healthz`: process liveness only. `/readyz`: intake, model/guard requirements, storage writability and critical dependencies. Failures use bounded reason codes without revealing internals.

Typed 401/403/404/409/413/422/429/503 responses never hang. Rate/concurrency overflow returns 429 with `Retry-After`; disk at 95%, drain or not-ready returns 503 with `Retry-After`. Request bodies, event queues and task counts are byte/count bounded. Model, approval and SSE waits release their HTTP/model worker resources according to the async lifecycle rather than holding a model slot.

### Durable task state, ASK and graceful lifecycle

`TaskStore` is a Keystone-owned service schema, because Plumbline's queue is evaluation-specific. SQLite uses local SSD/volumes, WAL, `synchronous=FULL`, foreign keys, bounded busy timeout and short `BEGIN IMMEDIATE` transactions. `TASK_STORE_VERSION=1` tables cover tasks, idempotency keys, committed events, ASKs/grants, effect intents/receipts, checkpoints and artifact links. Claims are not restored as live after a process replacement. Every commit writes state+event+artifact links atomically; a torn or unknown schema stops resume.

Task transitions are `accepted -> running -> awaiting_approval -> running -> done|failed|cancelled`, plus explicit `unknown_effects` and `infrastructure_retries_exhausted`. Illegal transitions and cross-tenant access are refused. An ASK commits the exact request and a safe Tidemark/Steadyhand checkpoint, then releases model slots, pinned contexts, Switchboard workers and episode preparation bytes. Approval reacquires resources through normal admission and resumes from the recorded prefix.

On SIGTERM/intake shutdown, the gateway stops new admissions and returns typed 503, existing requests observe cancellation at safe boundaries, and the runtime checkpoints whole steps, flushes journals/store/WAL and drains local/Drive copies within a configured grace period. `stop_grace_period` must be chosen from measured p99 step time plus a declared margin, not a fabricated fixed target. If the deadline expires, the supervisor terminates only owned processes; unresolved effects resume as `unknown_effects` and are never repeated automatically.

`EffectLedger` keys every write as in part 1. An intent without a receipt is reconciled against the tool's read-back/idempotency store; if it cannot be proved, the task pauses for review. Ordinary resume serves recorded model/tool/guard/memory turns before any live call. Retention is configured separately for journals, memory, tickets, traces and Prometheus. At 80% emit an alert; at 95% reject new tasks while preserving enough reserved journal space to finish/checkpoint running tasks. Never solve disk pressure by deleting the active WAL or silently truncating records.

### Compose, process mode and egress evidence

Compose services run as non-root with read-only root filesystems where possible, explicit tmpfs, no new privileges, dropped capabilities, resource/PID/memory/CPU limits and declared volumes. Only toolhost receives individually documented capabilities/seccomp allowances required by a successful Bulkhead probe; `--privileged`, host PID/network and broad host binds are forbidden. If the container cannot prove a required sandbox tier, external effects are `unsupported`/DENY, never host execution.

The process supervisor uses fixed argv (`shell=False`), minimal environment, owned process groups, readiness probes, one bounded restart attempt for infrastructure and complete stop/drain. It sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1` where applicable. `llama-server --offline` is passed only when the pinned binary's help/probe supports it; b5401 is not assumed to support the later v1.0.0 interface. Cache misses and dynamic code/download attempts fail loudly. `trust_remote_code` is off unless a separately reviewed local pin permits it.

vLLM remains the existing explicit 0.34.0 profile; the brief's 0.33.0/0.32.0 observations do not downgrade it. FP8 requires an actual supported compute capability and fit. Qwen3-8B Q4_K_M llama.cpp remains the primary comparison. T4/L4 settings come from measured resources, not model-name or GPU-name result branches.

`egress-check` executes declared DNS, TCP 80/443 and HTTP probes from every service/container and records expected failures with policy audit links. The host packet capture covers the complete declared run, uses a bounded ring/file size and parses five-tuples/bytes against an explicit allowlist. A missing capture, insufficient privilege, unknown interface, truncated pcap or unparsable packet is `insufficient_evidence`, never zero packets. The target is zero non-allowlisted packets; loopback and explicitly required customer/lab flows are shown separately. Firewall installation is a reviewed, user-approved host action with a saved prior rule set and rollback instructions, never an automatic destructive network change.

## Integration boundaries and compatibility

The gateway calls the composed runtime; it does not move handlers into Toolsmith. The model server is never the public API. Bulkhead remains the only ALLOW/DENY/ASK authority and toolhost the only effect path. Tidemark memory namespaces and cache/prefix placement are tenant-scoped by the server. Waypoint/Switchboard scheduling remains unchanged. Telltale guards still fail high-risk tools closed and permit flagged read-only degradation only through the existing policy. Whetstone artifact aliases are resolved only to verified exact bytes.

Tenant-specific memory must follow any shared immutable prefix. No llama.cpp slot snapshot, prefix cache, embedding/index, trace or artifact is shared across tenants unless its content is proven tenant-independent. A cache-salting flag is not invented; unsupported isolation is recorded and the safer separate-policy path is used. `pinned` and `work_conserving` runs remain separate, and tenant isolation tests inspect migrations/evictions.

No existing package starts a gateway, supervisor, firewall, container or installer merely by import. Every change to an existing interface is optional and default-off. With Keystone disabled, legacy model requests, ids, journals, manifests, queues, reports and replay remain byte-for-byte unchanged.

## Journal, manifest, checkpoint, replay, and compatibility behavior

Service records link, rather than duplicate, Steadyhand/Switchboard journals, Bulkhead audit, Tidemark checkpoints, Whetstone manifests and Telltale spans. `SERVICE_MANIFEST_VERSION=1` pins part 1 config/frozen identity plus tenant-policy schema hash, public-key id, bundle/image/model hashes, network/allowlist declaration, process/build versions, storage schema and retention settings. Secret file contents, raw API keys and private prompts are never included.

Every accepted task and state transition is committed locally before it is externally visible. Drive mirroring is object-first and manifest-last with size+SHA-256 verification, on bounded I/O threads; local SSD service progress never waits for Drive. A set is durable only after all required copies and the receipt verify. Restore targets a new directory, validates every object and store backup, and never resurrects live claims or forgotten memory.

Ordinary replay of service tasks verifies API decisions and state transitions from records, serves all model/tool/guard/memory/network results and repeats no external execution, network, persistent-memory, ticket/lab, filesystem-installation, firewall, container, trace-export or Drive side effect. It does not re-sign, re-scan or reinstall a bundle. Those are explicitly separate live commands. A changed request/grant/effect receipt names the first event and field.

Failure evidence includes stable outcome/exit code, task/tenant pseudonymous ids, first failing path/field, bounded redacted process logs, readiness transitions, pcap summary and artifact links. No raw private prompts/memory, secret values or unrestricted packet payload are committed.

## Maximum useful CPU/GPU utilization and T4/L4 support

Part 2 retains part 1's one model-slot semaphore and shared bounded runtime for agent, planner, compactor, judge, guard, user-simulator and other calls. Async HTTP/SSE/approval work does not lease a model slot while waiting. Bounded episode workers perform tools and CPU preparation; shared process/I/O pools are never nested or per task/tenant. Tenant rate limiting provides backpressure before queue growth, and arrival aging prevents large tenants from starving small ones.

Provisioning, image/model verification, offline indexing, source checks and CPU gates overlap independent generation only when their resource reservations fit. CPU-resident embeddings/PI classification are shared and batched with capped Torch/tokenizer/BLAS threads and no duplicate model per process. Active databases and journals use local SSD/local volumes; Drive is asynchronous and sampled for lag. Disk/network/service queues have count/byte bounds and required work takes priority over prefetch.

Capacity uses `toolsmith.hardware`, total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, actual model/KV configuration and measured pinned-server probes. T4 2x16K with small pools and L4 4x16K with larger bounded pools are candidates only; tall tries 32K with fewer slots. Reduce slots before context and record `total_context = per_slot_context * total_slots`. Required shapes that cannot fit are `did_not_fit`; no silent task truncation. The memory/reduced-context arm is separately declared.

Unscored bring-up/autotune and scored execution are distinct. Scored service/SLO work reuses the exact frozen model/KV/cache/slot/batch/thread/worker/scheduler/prefetch configuration. Resource settings never change during a paired timing comparison. Record CPU, allocated CPU, GPU, RAM, VRAM, disk, service/model/CPU/I/O queues, slots, migration/eviction and Drive lag. Model-ready occupancy, CPU-ready utilization and ready-but-idle windows are measured only with ready work; correct tasks/minute and whole-phase wall time remain primary. The 95%/85% utilization figures are targets only, with no artificial work.

## Notebook cells owned by this part

1. After part 1's `keystone-suite-gate`, add `keystone-bundle-gate`, `keystone-gateway-gate`, `keystone-lifecycle-gate` and `keystone-egress-gate`. Use tiny signed test bundles, two fake tenants, real FastAPI test requests, simulated kills/disk pressure and synthetic pcaps; these are CPU controls.
2. After part 1's capacity/parity probes, add `keystone-process-provision`, `keystone-process-up`, `keystone-tenancy-smoke`, `keystone-resume-smoke` and `keystone-process-down`. They use the same config/component graph and canonical local model caches.
3. `keystone-process-provision` resolves only verified local artifacts and locked isolated environments. `keystone-process-up` is loopback-only and records offline flags/cache-miss probes. It does not claim air-gap proof on Colab.
4. `keystone-tenancy-smoke` checks cross-tenant task/ticket/memory/trace refusal, quotas, ASK release/approval and idempotency. `keystone-resume-smoke` pauses/restarts owned processes and verifies no duplicate effect. Both are unscored plumbing.
5. Add `keystone-service-stop` before canonical `steadyhand-server-stop` and `cleanup`, and ensure every failure path can still run the stops. Do not apply firewall rules, install a customer bundle or run Docker in Colab.
6. Extend `tests/test_notebook_10.py` for fake-backed process bring-up, tenant isolation, restart/resume, missing-input statuses, secret handling and exact stop order.

## Ordered implementation tasks

1. Seal the additive supply-chain lock and isolated driver environments; verify exact binary/package/docs hashes and CLI help before implementing commands.
2. Implement bundle inventory/copy/provenance, prerelease key-based signing, offline verification and transactional install with exhaustive tamper/extra/path tests.
3. Add SBOM/offline scan evidence, pinned images, Compose topology, non-root/resource/sandbox probes and reviewed firewall/egress declarations.
4. Implement strict tenants/auth/quotas, FastAPI routes, task/idempotency/event/approval views and cross-tenant policy narrowing.
5. Implement the durable task/effect store, ASK resource release, SIGTERM drain, safe checkpoints, restart reconciliation, retention and verified Drive restore.
6. Implement process-mode lifecycle/offline environment, model/guard/observability integration and capability-probed serving profiles.
7. Implement per-service probes/pcap parsing, then add notebook CPU/live plumbing and fake-backed tests. Real customer firewall, clean-room and full release acceptance remain user-run/part 3 work.
8. Run all final-tree checks and publish only through the phase procedure below; stop after remote pre-GPU Handoff verification.

## Tests

- **Unit:** canonical manifest/inventory normalization, hash-copy failures, signature driver argv, auth/KDF/compare, quotas/idempotency, task transitions, retention thresholds, pcap parsing and typed API errors.
- **Integration:** real model-signing wheel in its isolated environment, tiny cosign/test-key fixtures when the pinned binary is available, FastAPI two-tenant tasks/SSE/approvals, real SQLite backup/restore and owned-process kill/restart.
- **Replay/resume:** every state transition re-derives from records; completed model/tool/approval/effect records are served first; no process/network/install/container/persistent-memory/Drive effect during ordinary replay; unknown effects stop retry.
- **Security:** missing/extra/tampered/zero-length/symlink/path-traversal files, wrong public key, unsigned SBOM/model/image, cross-tenant ids/caches/namespaces, grant substitution, DNS/IPv4/IPv6/allowlist bypass and secret redaction.
- **Deployment:** Compose config validation, image digest/non-root/read-only/capability assertions, no `--privileged`, Bulkhead probe inside toolhost, offline cache misses, readiness failure and bounded supervisor cleanup.
- **Runtime/evaluation:** fake T4/L4/tall/did-not-fit, tenant backpressure/starvation, ASK releases resources, frozen scored shape, separate cache policies and ready-window telemetry.
- **Notebook:** all structural/shared-cell/no-output/secret checks, real CPU gates, fake live lifecycle, no public listener, Drive restore and exact stop order.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_keystone_bundle.py tests/test_keystone_signing.py \
  tests/test_keystone_install.py tests/test_keystone_gateway.py tests/test_keystone_tenancy.py \
  tests/test_keystone_service.py tests/test_keystone_resume.py tests/test_keystone_process.py \
  tests/test_keystone_egress.py tests/test_notebook_10.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Real Linux deployment integration is separately opt-in and requires the pinned tools plus user-approved disposable Docker/network fixtures. It must never alter the host's default route or existing firewall without explicit approval. Unsupported tools/capabilities remain skipped or `unsupported`, not silent passes.

## Required live verification (user-run only)

After remote verification of the part 2 pre-GPU Handoff:

1. **Fresh T4 and L4:** run the notebook from the top with only `HF_TOKEN`/`LOCAL_KEY` in canonical secrets. Review detected capacity, exact model/artifact/tokenizer/template/server identities and all earlier CPU/live gates.
2. **Process provisioning:** inspect the isolated package/model locks, offline environment, local SSD caches and no-download probes. Missing Whetstone/Telltale inputs remain `not_run`; do not fabricate them.
3. **Service smoke:** verify loopback binding, auth, per-tenant policies/quotas/adapters/memory, task idempotency, SSE resume, exact approvals and typed budget/disk/not-ready errors. Attempt cross-tenant task/ticket/memory/trace/cache reads.
4. **Lifecycle:** interrupt owned runtime/model processes at declared points, inspect readiness and drain, restart and confirm recorded-first resume with no duplicate ticket/remediation. Verify ASK tasks hold no slot/worker while waiting.
5. **T4/L4 resources:** review all fit attempts, `total_context`, frozen shape, CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag telemetry and whole-phase wall time. Do not compare unlike GPU/engine/cache cohorts.
6. **Customer Linux, separately:** verify the prerelease/test bundle offline, inspect SBOM/scan DB dates/waivers, load exact images and prove sandbox capabilities without `--privileged`. Save existing firewall state before any reviewed rule change.
7. **Egress:** run every container's DNS/TCP/HTTP probes and capture the host uplink for the entire declared smoke. Inspect pcap completeness, allowlist, IPv4/IPv6 and audit records. Zero non-allowlisted packets is a target to evaluate, not a prewritten result.
8. **Resume/retain:** disconnect Colab, restore from verified Drive copies and replay without effects. Retain `ks2-bundle-<version>`, `ks2-service-<gpu>-<shape>[-wc]`, `ks2-egress-<host>-<run>` with manifests/inventories/public-key ids, task stores/backups, journals/events/approvals/effects, process/readiness logs, redacted pcaps/summaries, resource samples and mirror receipts.
9. Run `keystone-process-down`, `keystone-service-stop`, canonical server stop and cleanup. No customer acceptance, final release signature or post-GPU Handoff is produced by this checklist.

## Acceptance criteria

- Offline verification authenticates the exact served bytes and complete inventory, names tampered/extra files and never requires network, a private key or an unreleased model-signing command.
- Compose/process supervisors are bounded, non-public except the declared gateway, least-privilege and fail closed when model, sandbox or storage prerequisites are unavailable.
- Authenticated tenants cannot widen policies or read each other's tasks/tickets/memory/traces; async tasks, SSE and exact approvals have durable idempotent behavior.
- SIGTERM/replacement resumes at safe checkpoints without duplicate effects, while unresolved effects remain explicit. ASK waits release model/worker resources.
- Egress evidence includes actual probes and a complete validated capture; offline flags or `internal: true` alone never count as proof.
- T4/L4 process mode reuses one bounded/frozen runtime and reports no live quality/performance result before part 3.
- The implementation and separate pre-GPU Handoff are tested, committed, pushed and remote-verified; part 3 need not wait for independent user review.

## Pitfalls and explicit non-goals

- Never sign only upstream full-precision weights while serving a different GGUF/LoRA, silently ignore extra files, permit symlinks, expose private keys or claim transparency-log public verifiability offline.
- Never assume vLLM API-key protection covers non-`/v1` endpoints, grant the whole stack `--privileged`, auto-apply firewall changes or interpret an empty/truncated pcap as success.
- Never hold a slot while awaiting human approval, repeat an unknown write, restore live claims, delete active WALs or run Drive on the model-ready path.
- No final release gate, final production signing, clean-room scorecard or eight-drill acceptance is claimed in this part.
- CRIU initialized snapshots, Kubernetes, RunPod, bigger models, SGLang/Ollama, Qwen3.5, C++ copier, reproducible-image stretch and blue-green updates remain optional and disabled.
- No generated bundles/images/models/SBOM DBs/scans/SQLite databases/pcaps/private prompts/notebook outputs/credentials are committed.

## Phase delivery and pre-GPU Handoff

This implementation-only procedure never runs for planning documents alone.

1. Inspect `git status --short --untracked-files=all`; stay on `main`, preserve unrelated paths and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run phase tests, full suite, all notebook CPU gates, `compileall` and `git diff --check` on the exact final tree. Record counts/skips/compile/diff results and remove only generated non-deliverables created by the checks. Any red CPU check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, infinite retries or tokens in commands/files/logs. Exclude results/models/images/bundles/embeddings/SQLite databases/blobs/slot snapshots/pcaps/notebook outputs/raw private prompts/memory/credentials.
4. Review the staged diff and run `git diff --cached --check`; commit `Keystone: implement part 2 offline appliance and tenant service`; record the full implementation SHA.
5. Update `Keystone/Handoff.md` before GPU review with status `pushed_acceptance_pending`, preserving part 1 SHAs/scope and adding base/implementation/previous-Handoff ids, branch/remote/UTC, part 2 paths/interfaces/invariants/schema versions and exact verification evidence.
6. Include pending T4/L4 evidence, ordered cell ids, model/GGUF/tokenizer/template/server/capacity/scheduler/process settings, supply-chain pins, setup/secret-name-only auth, resume/Drive/cleanup/restore commands, user checklist, suggested run ids/artifacts, limitations/skips/unrelated dirty paths/optional exclusions and exact part 3 bootstrap/first test/cell/acceptance gate.
7. Commit only `Keystone/Handoff.md` as `Keystone: hand off part 2 for GPU acceptance`, keeping implementation and Handoff SHAs distinct.
8. Push both with `git push origin main`; verify the remote Handoff SHA with `git ls-remote`. Stop on rejection/auth/mismatch without force or automatic history resolution.
9. Part 3 may start immediately after remote verification. Independent GPU/customer-host review is not a blocker.
10. Add no post-GPU Handoff, second completion Handoff, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. Later issue requests are new tasks.
