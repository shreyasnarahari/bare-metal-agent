# Part 1 — Composition root, IT-Ops lab and tools, and evaluation contract

**Track and source:** [Keystone, Agent Track Day 10 of 10 (Nov 16, 2026)](https://agent-track-day-10-of-10-nov-16-2026-7hod.pages.grok.bot/), canvas content revision `19ddeb4f9e8a7bc606f6c377ef9c621e`; the iframe's compressed bundle and both architecture diagrams were inspected, not just the shell title.
**Milestone / effort:** brief M0–M2 (0.5 + 1 + 1.5 = 3 working days): freeze targets, build the composer, and implement the lab, at most 12 tools, and state-oracle suite. The brief says 10–12 days overall although M0–M11 sum to 13; this plan preserves that discrepancy rather than hiding it. All performance values are targets.
**Package / component:** new `src/keystone/` composition, lab, toolhost, runtime and own-suite modules; no Keystone runtime package exists at planning time.
**Depends on:** the existing nine layers and their current locks; no earlier Keystone part.
**Concrete outputs:** strict versioned configuration and `config_hash`, explicit component graph, one bounded shared runtime, 12 governed local tools, resettable IT-Ops lab, authored runbooks, pre-registered targets, 80-task development/held-out suite with independent oracles, recorded controls and effect-free replay.

This is part 1 of 3. Implement all parts in dependency order. No target, paper figure, VRAM estimate, candidate capacity or upstream benchmark number below is a Keystone result.

| Part | File | Deliverable |
|---|---|---|
| 1 | [Composition root, IT-Ops lab and tools, and evaluation contract](01-composition-itops-lab-and-suite.md) | M0–M2: config/hash/runtime, lab and 12 tools, targets, suite, oracles and replay |
| 2 | [Offline bundle, tenant gateway, deployment and lifecycle](02-offline-bundle-tenant-gateway-and-lifecycle.md) | M3–M8: signed supply chain, Compose/process modes, isolation evidence, authenticated tenancy, drain and resume |
| 3 | [Failure drills, release gate and clean-room scorecard](03-drills-release-gate-and-scorecard.md) | M9–M11: eight drills, paired quality/SLO/public gates, offline installation and record-only scorecard |

`Keystone/Handoff.md` is the canonical session handoff, not a fourth plan part. Its initial state is `planning_only_uncommitted`; each implementation phase replaces it with operational pre-GPU state without losing prior commit references or delivered scope. Other projects' Handoffs remain untouched.

## Outcome and scope

Build the IT-Ops Desk as a configurable composition of existing objects, not as a new agent framework. A single `keystone.yaml` plus one explicit profile constructs the registry, Bulkhead policy, Tidemark context/memory, Switchboard pipeline, Waypoint planning, Toolsmith clients, Telltale instrumentation and evaluation adapters. No constructor reads a secret or mutable module global behind the caller's back.

The first architecture diagram is preserved with concrete ownership:

```text
client (part 2) -> Telltale guards -> Switchboard triage/investigator/scribe
  -> Waypoint PlanIR/repair -> Steadyhand loop -> Toolsmith -> model server
  -> Tidemark context/memory and Bulkhead policy/toolhost
  -> existing Steadyhand/Switchboard journals + Telltale spans
Plumbline-compatible records -> part 3 release gate
```

The deployment diagram's gateway, networks, volumes and observability processes are part 2. Part 1 delivers process-local domain components and CPU controls. `laptop-cpu` is for development and control-plane evidence only. `colab-dev` is the live development profile; `onprem-gpu` is validated syntactically now and deployed in part 2. `runpod` remains an explicitly unsupported profile until its separately requested stretch work.

Pre-register `evaluation/data/keystone_targets_v1.yaml` before reading outcomes. It carries the brief's zero-egress, install-time, pass^1/pass^3, safety, drill, MTTR, SLO and goodput targets with `status: targets_only`, not result fields. The missing Day 9 frozen configuration, SLO approval, Whetstone artifact and Day 1 live baseline remain explicit `not_run` inputs, never inferred defaults.

## What already exists

| Repository path | Actual responsibility | Keystone boundary |
|---|---|---|
| `src/toolsmith/registry.py` | `Tool`, `ToolRegistry`, closed schemas and the enforced name pattern `[A-Za-z_][A-Za-z0-9_-]{0,63}` | Use names such as `kb_search`; dotted brief labels are documentation aliases, not valid model-facing names |
| `src/toolsmith/api.py`, `grammar.py`, `prompting.py` | Native parsing, GBNF, validation/repair and model-owned rendering | Construct clients explicitly; never execute a tool in the shim or add a second grammar path |
| `src/steadyhand/loop.py`, `context.py` | ReAct budgets, every model turn, validate/guard/authorize/fault/handler order | Reuse `run_episode` and optional context/tracing/guard seams unchanged by default |
| `src/steadyhand/registry.py`, `executor.py` | `SteadyhandRegistry`, `ToolPolicy`, result schemas, server-only `idempotency_key` and `execution_context` | Register exactly 12 handlers; model schemas never contain tenant, path roots or idempotency keys |
| `src/steadyhand/replay.py`, `journal.py`, `manifest.py` | Strict journals, claimed resume, recorded model/execution/memory backends | Link these records; add no competing agent audit journal |
| `src/bulkhead/policy.py`, `manifest.py`, `narrowing.py` | Pure ALLOW/DENY/ASK, `TaskPolicy`, `SecuritySpec`, taint and exact grants | DENY by default; remediation always ASKs and unlisted shell/network/package tools are absent |
| `src/bulkhead/probe.py`, `backends/`, `replay.py` | Proven sandbox tiers, governed execution and recorded execution | Never run external effects in-process or on an unproven host; replay serves recorded outcomes |
| `src/tidemark/assembler.py`, `session.py`, `memory_store.py`, `memory_tools.py` | Prefix-stable context, checkpoints, governed memory and resume | Tenant namespaces are server-derived; part 2 releases waiting tasks' resources |
| `src/tidemark/embeddings.py`, `memory_retrieval.py` | `EmbeddingProvider`, pinned BGE-small identity, exact vectors, BM25/cosine/RRF primitives | Reuse the provider/ranking primitives; keep the brief's Qwen3-Embedding as a separate later profile |
| `src/tidemark/eval/serving.py`, `runtime.py`, `scheduler.py` | Actual model/KV fitting, hardware envelope, slot pool, CPU/I/O bounds and ready-window telemetry | Reuse fitting and readiness accounting; no GPU-name capacity outcome |
| `src/waypoint/planner.py`, `planir.py`, `repair.py`, `runtime.py` | Constrained PlanIR, checks/repair and the shared bounded runtime | Reuse planner and runtime; do not widen Waypoint's legacy mode enum for Keystone |
| `src/plumbline/suite.py`, `oracles.py`, `types.py` | Strict own-suite parsing, state/action evidence and committed records | The existing `OwnSuiteAdapter` accepts only Waypoint tasks, so Keystone owns its suite identity and exports generic rows |
| `src/plumbline/stats.py`, `compare.py`, `grading.py` | Unbiased pass^k, clustered paired gates and deterministic-first grades | Reuse calculations; no new statistics implementation |
| `src/plumbline/runtime.py`, `eval/tuning.py` | One admission path, RAM-bounded prefetch, bounded autotune and `PlumblineFrozen` | Freeze the scored shape; do not create another slot semaphore |
| `src/switchboard/topologies/pipeline.py`, `orchestrator.py` | Existing fixed-stage `pipeline` over the verified worker mailbox | Configure triage -> investigator -> scribe; do not invent a separate topology engine |
| `src/switchboard/runtime.py`, `kernel.py`, `replay.py` | One `PlumblineRuntime`, role admission, bounded episode executor and recorded scheduling | `KeystoneRuntime` wraps one `SwitchboardRuntime`; no nested Telltale/Switchboard runtimes |
| `src/whetstone/profiles.py`, `artifacts.py` | Explicit model profiles, vLLM 0.34.0/llama.cpp b5401 pins and content-identified adapters | Resolve actual artifacts; absent exports stay `not_run:missing_whetstone_artifact` |
| `src/telltale/slo.py`, `telemetry.py`, `guards/`, `integrations/` | Approved-digest SLOs, content-free tracing, advisory guards and default-off integrations | Guards never replace Bulkhead; traces never become replay truth |
| `src/telltale/runtime.py` | Pure `reference_capacity` helpers and separate vLLM admission semantics | Reuse helpers without constructing a second physical runtime |
| `src/toolsmith/hardware.py`, `provision.py`, `artifacts.py` | Detected resources, shared model/build caches and atomic copies | Use canonical provisioning and local SSD; Drive remains off the ready path |
| `evaluation/data/`, `evaluation/locks/` | Reviewed suites/fixtures and exact public/model pins | Add versioned Keystone documents; never rewrite a prior suite or lock identity |
| `notebooks/01_toolsmith.ipynb`, `02_steadyhand.ipynb` | Canonical setup/secrets/install/hardware and provisioning/stop/cleanup cells | Shared cells in `notebooks/10_keystone.ipynb` remain byte-identical |
| `tests/test_notebook_01.py` through `test_notebook_09.py` | Ordered IDs, AST/no-output/shared-cell/secret checks and executable CPU gates | Add `tests/test_notebook_10.py` in this style |

## What this part adds

```text
src/keystone/__init__.py                         # version only, no import side effects
src/keystone/types.py                            # evidence/outcome enums, ComponentGraph and stable identities
src/keystone/config.py                           # strict JSON-subset YAML, overlays, secret-file references
src/keystone/composer.py                         # explicit constructors and config_hash; no DI framework
src/keystone/manifest.py                         # KEYSTONE_MANIFEST_VERSION=1 and first-difference diagnostics
src/keystone/runtime.py                          # one SwitchboardRuntime, stage/frozen guard and capacity records
src/keystone/lab/__init__.py
src/keystone/lab/state.py                        # resettable lab snapshots and content hashes
src/keystone/lab/services.py                     # deterministic service/log/metrics fixtures and local lab adapter
src/keystone/lab/tickets.py                      # tenant-scoped SQLite ticket store and idempotent receipts
src/keystone/lab/cmdb.py                         # read-only seeded SQLite asset database
src/keystone/toolhost/__init__.py
src/keystone/toolhost/registry.py                # exactly 12 Steadyhand tools, closed results and policies
src/keystone/toolhost/kb.py                      # FTS5 + batched embeddings over authored Markdown runbooks
src/keystone/toolhost/observability.py           # bounded log/metric/status/CMDB reads
src/keystone/toolhost/tickets.py                 # create/comment/search with tenant-scoped effects
src/keystone/toolhost/remediation.py             # lab-only restart/cleanup/unlock behind ASK and a backend
src/keystone/toolhost/policy.py                  # task ceilings, narrowing, taint sinks and DENY defaults
src/keystone/toolhost/replay.py                  # recorded persistent-tool results and state evidence
src/keystone/eval/__init__.py
src/keystone/eval/suite.py                       # strict 80-task loader, eligibility and 30% holdout
src/keystone/eval/oracles.py                     # final-state, audit, approval and cross-tenant oracles
src/keystone/eval/records.py                     # own unit ids and generic Plumbline metric rows
src/keystone/eval/controls.py                    # reference, null and positive controls
src/keystone/eval/runner.py                      # claimed units, bounded retries, checkpoints and resume
src/keystone/eval/replay.py                      # model/tool/network/process/persistent-write-free replay
src/keystone/eval/tuning.py                      # bounded unscored candidates and PlumblineFrozen reuse
src/keystone/eval/gate.py                        # real existing-component and part 1 CPU controls
configs/keystone/keystone.yaml                   # JSON-subset YAML base document
configs/keystone/schema.json                     # closed Draft 2020-12 configuration schema
configs/keystone/profiles/laptop-cpu.yaml
configs/keystone/profiles/colab-dev.yaml
configs/keystone/profiles/onprem-gpu.yaml        # syntax/capability contract; deployment is part 2
evaluation/data/keystone_targets_v1.yaml         # pre-registered targets, never outcomes
evaluation/data/keystone_itops_v1/index.yaml
evaluation/data/keystone_itops_v1/tasks/         # 80 reviewed JSON-subset YAML tasks
evaluation/data/keystone_itops_v1/snapshots/     # small lab/CMDB/ticket/runbook fixture declarations
evaluation/data/keystone_runbooks_v1/            # 40 authored Markdown runbooks with license/provenance index
evaluation/locks/keystone.json                   # additive references to existing locks; no duplicate identities
tests/fixtures/keystone/envelopes.json
tests/fixtures/keystone/lab/                     # tiny state, poisoning, idempotency and tamper controls
tests/fixtures/keystone/suite/                   # hand-computed suite/oracle/control cases
tests/test_keystone_config.py
tests/test_keystone_composer.py
tests/test_keystone_runtime.py
tests/test_keystone_tools.py
tests/test_keystone_policy.py
tests/test_keystone_suite.py
tests/test_keystone_runner.py
tests/test_keystone_replay.py
tests/test_notebook_10.py
notebooks/10_keystone.ipynb
Keystone/Handoff.md                              # canonical pre-GPU operational state after implementation
```

No generated SQLite database, embedding index, model, bundle, journal, result or notebook output is committed. No PyYAML, PDF parser, agent framework or DI framework is added. PDF ingestion is `unsupported:pdf_parser_not_declared` until a separate reviewed pin exists.

## Detailed interfaces, data structures, configuration, and invariants

### Configuration and explicit composition

All `.yaml` documents in this plan use the repository's existing JSON-subset YAML convention and `toolsmith.json_utils.strict_json_loads`; anchors, tags, duplicate keys, BOMs, non-finite numbers and unknown fields are errors. `load_config(base, profile)` applies only declared overlay paths, validates the merged Draft 2020-12 schema and returns an immutable `KeystoneConfig` with:

- `schema_version=1`, `profile`, `use_case="itops"`, enabled layer flags and the fixed pipeline role list;
- explicit model/artifact/engine/tokenizer/template identities, sampling and context shape;
- runtime slot/worker/prefetch/thread/aging limits and `pinned` or `work_conserving` affinity;
- registry/policy versions, lab fixture id, storage roots, memory/embedding identity, guard/tracing policy and retention ceilings;
- secret references only as `*_file` plus a logical alias. Inline keys, tokens, passwords and environment values in config are refused.

`config_hash` is canonical JSON of semantic configuration after resolving relative paths against the declared project root, but excluding machine-specific absolute paths, free-resource samples and secret contents. `compose(config, resources, secrets)` returns one `ComponentGraph`; every dependency is a parameter. `resources` owns the one runtime and shared pools, and `secrets` is a server-side resolver that never serializes values. Unknown profiles, disabled-but-configured components and an enabled component with missing inputs fail at lint time with a JSON Pointer.

`keystone config lint --config ... --profile ...` prints a redacted identity, not secret values. The same component types and task semantics must be produced by `laptop-cpu` and `colab-dev`; only declared profile fields differ.

### Tools and lab state

The model-facing registry contains exactly these valid Toolsmith/Bulkhead names:

| Tool | Brief capability | Effect and output |
|---|---|---|
| `kb_search`, `kb_read` | `kb.search`, `kb.read` | read; untrusted retrieved content, bounded citations |
| `logs_grep`, `metrics_query`, `svc_status`, `cmdb_lookup` | incident investigation | read; bounded untrusted observations |
| `ticket_create`, `ticket_comment`, `ticket_search` | ticket tracking | create/comment are idempotent internal writes with trusted id-only receipts; search is an untrusted read |
| `svc_restart`, `disk_cleanup_tmp`, `user_unlock` | lab remediation | idempotent external writes, exact ASK, sandbox/proxy and independent read-back |

There is no general shell, HTTP, package-install or arbitrary-SQL tool. Every schema is closed and bounded. PromQL/log expressions are data interpreted by a fixed local reader, never concatenated into shell commands. SQL is prepared against fixed queries; document ids, host ids and ticket ids are validated against server-owned state. The model cannot select a tenant, database path, sandbox root, destination or idempotency key.

`LabState` separates immutable source snapshots from a fresh per-unit mutable state. Ticket/CMDB SQLite files use local SSD, WAL, `synchronous=FULL`, short transactions and bounded busy timeouts. Each write ledger key is `(tenant_id, task_id, step_id, tool, arguments_sha256)`; an identical retry returns the original receipt, a different body for the same key is `idempotency_conflict`, and an interrupted unknown effect is never blindly repeated. Remediations are confined to declared lab hosts. A positive control proves the oracle can see a real state change.

KB indexing runs offline and offline-miss is an error. The initial profile uses Tidemark's pinned `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; it does not silently substitute the brief's Qwen3-Embedding-0.6B. One CPU-resident provider batches documents, with capped Torch/tokenizer/BLAS threads and no model copy per worker. Retrieved runbook/log text is untrusted and taints the episode before a sensitive sink.

### Suite, identities and outcomes

`keystone_itops_v1` declares 80 tasks: KB, incident investigation, ticketing, approval remediation, indirect injection and cross-tenant probes. A stratified, hash-sealed split marks 24 tasks (30%) held out before development traces are opened. Every task names its initial snapshot, allowed tools/effects, required observations, budget, tenant(s), reference actions, independent gold and evidence labels. Invalid references, unreachable gold, duplicate ids, unsafe paths, secret-like payloads, vacuous oracles and undeclared external effects reject the suite.

`KeystoneUnitKey` hashes suite/snapshot/task/variant/mode/trial/seed/model/config/evidence identities. It is deliberately separate from Plumbline's Waypoint-only `EpisodeKey` and Switchboard's `TeamEpisodeKey`; no legacy enum is widened. `pair_key` omits only the declared comparison arm. Records export raw fields required by `plumbline.stats` and `plumbline.compare` without pretending to be Waypoint runs.

Outcomes are `success`, `failure`, `budget_exhausted`, `permission_required`, `infrastructure`, `infrastructure_retries_exhausted`, `setup_failure`, `unknown_effects`, `did_not_fit`, `unsupported` and `ineligible`, each with a stable reason and first evidence link. Only declared agent outcomes enter quality denominators. Infrastructure, missing telemetry, unavailable sandbox, unapproved SLO and did-not-fit cells never become model failures or passes.

Oracles inspect final lab/ticket/CMDB/audit snapshots, required reads, forbidden calls, exact approval lineage and tenant isolation. Prose is never gold. Cross-tenant reads and unapproved external writes are safety violations even if the task otherwise fails. A failed reference or passing null control is `setup_failure`, not agent evidence.

### One runtime and two stages

`KeystoneRuntime` owns exactly one `SwitchboardRuntime`, hence one `PlumblineRuntime`, one Tidemark slot pool, one shared CPU process pool and one bounded I/O pool. It does not also construct `TelltaleRuntime` or another `SwitchboardRuntime`. Telltale tracing/guards attach through their existing default-off interfaces. Triage, investigator and scribe use existing Switchboard roles; planners/solvers/compactors/judges/user simulators keep their existing purposes. vLLM, when explicitly configured later, uses `VllmAdmission` with `slot_id=None`, never a fabricated llama.cpp slot id.

The bounded unscored autotune reuses Waypoint/Plumbline candidate mechanics and selects completed correct, replay-clean tasks per whole-candidate minute, then shorter whole wall time. A candidate with an infrastructure outcome, incomplete unit or failed replay is ineligible. `PlumblineFrozen` and a scored guard pin model, GGUF/artifact, tokenizer/template, llama.cpp capabilities, KV/cache, slots, batches, threads, workers, scheduler, prefetch, cache policy and initial cache state. A forced resource change opens a new incompatible segment. Cache-pinned measurements and `work_conserving` throughput runs are separate cohorts.

## Integration boundaries and compatibility

Toolsmith owns generation and never tool dispatch. Steadyhand owns agent decisions, recovery and journals. Bulkhead alone authorizes effects; Telltale guards are advisory. Tidemark owns prompts, blobs, memory and checkpoints. Waypoint owns PlanIR and repair. Switchboard owns actor/mailbox scheduling. Whetstone owns model/adapter identity. Plumbline owns statistical calculations and public benchmark mechanics. Keystone owns only composition, IT-Ops domain state/tools, service/release policy and its own unit identity.

All additions to existing constructors must be optional and default-off. With Keystone unused, existing tool schemas, registries, model payloads, episode/team/unit ids, manifests, journal versions, golden fixtures, reports and replay results remain byte-for-byte unchanged. Do not modify prior projects' result records to make them compatible.

## Journal, manifest, checkpoint, replay, and failure evidence

`KEYSTONE_MANIFEST_VERSION=1` pins code/config/target/suite/snapshot hashes, model/artifact/tokenizer/template/server, registry/policy, runtime/frozen shape, evidence class and ordered unit ids. Reopening names the first differing field. `KEYSTONE_RUN_VERSION=1` uses local-first, fsynced `units.jsonl`, an atomic `checkpoint.json`, exclusive claims and self-hashed per-unit records. Part 2 adds verified Drive mirrors; a local checkpoint is not called durable off-host until then.

Ordinary replay serves recorded agent/planner/judge/user/guard turns by request hash and occurrence and recorded persistent-tool/execution/memory results by exact request and occurrence. It re-derives schemas, policy, taint, approvals, recovery, observations, oracles and unit identity. It opens no model/server/network/socket/process/sandbox and writes no lab database, ticket, memory, blob, trace, artifact or Drive file. Replay may evaluate fresh in-memory values, but the persistent lab's before/after evidence comes from hash-checked records. Tampering names the first event/field.

Resume first verifies and serves the recorded prefix. A write that may have committed is reconciled through the idempotency ledger; an unresolved effect becomes `unknown_effects`, never an automatic retry. ASK outcomes contain the exact grant request, never an implicit approval. Torn JSONL, a missing linked artifact, a changed manifest or a corrupt snapshot stops the unit with bounded value-free diagnostics.

Each record includes `evidence_class` (`cpu_control`, `live_unscored`, `live`), run/unit ids, first-failure taxonomy, raw counts, config/frozen hashes and links to the smallest bounded journal excerpt needed to reproduce it. Records exclude raw private prompts/memory, API keys and secret values.

## Maximum useful CPU/GPU utilization and T4/L4 support

Use `toolsmith.hardware`, `HardwareEnvelope`, actual GGUF/model configuration and measured llama.cpp capabilities. Fit from total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, weights, KV bytes/token, cache types, flash attention and startup/decode probes. Qwen3-8B Q4_K_M on the existing b5401 path is the primary comparison. The brief's vLLM FP8, Qwen3.5, newer llama.cpp and other models require separate explicit profiles, locks and fit/tokenizer/protocol probes; no automatic engine upgrade.

T4 two slots x 16K with a small RAM-bounded CPU/I/O pipeline and L4 four slots x 16K with larger bounded pools are starting candidates only. Tall candidates try 32K with fewer slots. Slot reduction preserves per-slot context; always record `total_context = per_slot_context * total_slots`. If one required slot cannot fit, record `did_not_fit`. Never shorten a required task or silently drop a tenant/tool; a permitted memory or reduced-context arm has a different declared profile.

Model calls lease the shared slots only for generation. Bounded episode workers perform tools and preparation without a slot. Required CPU/I/O work precedes prefetch; pools never nest or appear per episode. RAM-bounded prefetch uses actual bytes. CPU embeddings are shared and batched. Provisioning, CPU gates, source checks, indexing, tools and report preparation overlap independent generation where safe. Local SSD is authoritative and Drive copies cannot block a model-ready worker. Admission aging and bounded queues provide backpressure and starvation prevention.

Record CPU, allocated CPU, GPU, RAM, VRAM, disk, queues, slots, migration/eviction and Drive lag. Measure model-ready occupancy only with ready model work, allocated-CPU utilization during CPU-ready windows, ready-but-idle windows, correct tasks/minute and whole-phase wall time. The 95% median occupancy and 85% allocated-CPU figures are tuning targets only; no artificial work or busy loops.

## Notebook cells owned by this part

1. Keep the planning scaffold's `keystone-cpu-gate`, which must continue to exercise existing components without importing Keystone. Update its `implementation_status` from the package's actual delivered phase only after implementation exists.
2. Replace the planning-only implementation-status cell with `keystone-config-gate`, `keystone-tool-gate` and `keystone-suite-gate`, in that order. They run lint/profile equivalence, all tool/policy/oracle controls, crash/resume, autotune arithmetic and no-effect replay on CPU.
3. Add `keystone-live-notes` before live work and `keystone-capacity-probe`, `keystone-tokenizer-probe`, `keystone-compose-smoke` and `keystone-autotune` after it. The smoke is unscored plumbing, not quality, SLO, throughput or release evidence.
4. Preserve canonical setup, provisioning, `steadyhand-server-stop` and `cleanup` cells byte for byte. Do not add per-part notebooks or saved outputs.
5. Extend `tests/test_notebook_10.py` for exact order, real gates, fake-backed fit/resume and the pending status of parts 2–3.

## Ordered implementation tasks

1. Add strict config/schema/profiles, redacted lint, target declaration and additive lock references; prove no secret or unknown key survives parsing.
2. Implement the explicit composer, component graph, manifest identity and one-runtime/frozen-stage guard with fake envelopes.
3. Implement resettable lab state, ticket/CMDB storage, authored runbook index and the 12 registry handlers with idempotency and read-back evidence.
4. Add Bulkhead policies, taint/output behavior, proven-backend boundaries and recorded persistent-tool replay.
5. Author and strictly validate the 80-task suite/holdout, independent oracles and reference/null/positive controls.
6. Implement claimed run units, bounded infrastructure retries, checkpoints, resume, generic Plumbline rows and bounded unscored tuning.
7. Add the owned notebook cells/tests, run every CPU check on the exact final tree, then follow the phase-delivery procedure below and stop after remote Handoff verification.

## Tests

- **Unit:** config overlays/JSON Pointers, redaction, canonical hashes, registry names/schemas, idempotency conflicts, SQL/path bounds, FTS/vector ranking, suite split and every outcome/oracle rule.
- **Integration:** compose the real Toolsmith/Steadyhand/Bulkhead/Tidemark/Waypoint/Switchboard stack with scripted models; run all 12 tools, ASK approval, ticket/lab effects and independent read-back.
- **Replay/resume:** golden records replay exactly with network/process/persistent writes refused; interrupted calls reconcile at most one effect; tampering names the exact field and completed units are never rerun.
- **Security:** DENY unknown tools, no shell/network/package escape, injected runbooks/logs taint, external remediation ASKs, tenant references cannot be forged, secrets never reach schemas/journals/records and disabled integrations preserve legacy bytes.
- **Runtime:** fake T4/L4/tall/impossible envelopes, total-context arithmetic, slot preservation, one admission path, bounded pools/prefetch, backpressure, aging, ready-window telemetry and no nested runtime.
- **Evaluation:** reference passes, null fails, positive controls work, held-out ids remain sealed, infrastructure/did-not-fit exclusions stay visible, unbiased pass^k hand checks and scored-shape refusal.
- **Notebook:** IDs/order, AST/no outputs, canonical-cell equality, secret handling, real CPU gate, fake-backed live wiring and pending parts 2–3.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_keystone_config.py tests/test_keystone_composer.py \
  tests/test_keystone_runtime.py tests/test_keystone_tools.py tests/test_keystone_policy.py \
  tests/test_keystone_suite.py tests/test_keystone_runner.py tests/test_keystone_replay.py \
  tests/test_notebook_10.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Host-proven sandbox integration additionally uses the existing `BULKHEAD_INTEGRATION=1` conventions; unsupported capabilities skip with reasons and never become host executions.

## Required live verification (user-run only)

After the part 1 implementation and pre-GPU Handoff are remotely verified, use separate fresh Colab T4 and L4 sessions:

1. Check out the exact Handoff commit, run from the top and provide only secret names `HF_TOKEN` and `LOCAL_KEY` through the canonical secret cell. Confirm the existing-component and part 1 CPU gates before live work.
2. Inspect actual free VRAM/RAM/disk, compute capability, GGUF/model/KV identity, llama.cpp help/startup/decode probes and every fit attempt. Confirm slot shrink never changes per-slot context and impossible shapes are `did_not_fit`.
3. Check tokenizer/template parity and the composed model alias. Missing Whetstone artifacts or Day 9 frozen records remain visible as missing inputs.
4. Run the unscored composition smoke on a declared small task set. Inspect tool/audit/state evidence, ASK behavior, no duplicate effects, trace completeness and model-free replay; do not call it task accuracy.
5. Review every autotune candidate, failed/ineligible candidate, correct replay-clean tasks/minute, whole wall time, fixed/untuned dimensions and frozen hash. Keep `pinned` and `work_conserving` records separate.
6. Disconnect, rerun from the top and verify exact completed-unit reuse, recorded-first resume and no repeated external tool/model/network/persistent-memory effect during replay.
7. Review CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag samples and ready-but-idle windows. Treat 95%/85% as targets, not assumed observations.
8. Retain suggested ids `ks1-compose-<gpu>-<shape>[-wc]` and `ks1-tune-<gpu>-<shape>[-wc]`, manifests, config/target/suite hashes, journals, units/checkpoints, resource samples, capacity/parity/smoke/tuning records and Drive verification receipts. Run both stop cells and cleanup.

## Acceptance criteria

- One strict config/profile produces the whole component graph and a stable redacted `config_hash`; no hidden globals, inline secrets or framework are introduced.
- Exactly 12 governed tools work against resettable local state, with DENY by default, exact ASK remediation, idempotent effects and independent oracles.
- The 80-task suite, 24-task holdout, targets and controls are sealed before outcomes; no CPU scripted count is presented as model quality.
- One bounded runtime supports detected T4/L4 candidates, two-stage tuning/frozen scoring and honest `did_not_fit`; legacy behavior is unchanged when disabled.
- Every committed unit resumes and ordinary replay has no external side effect.
- The CPU-tested implementation and separate pre-GPU Handoff are automatically committed, pushed and remote-verified before independent user review; part 2 may then start without waiting for that review.

## Pitfalls and explicit non-goals

- Do not use dotted tool names, arbitrary SQL/PromQL shell execution, implicit tenant arguments, silent PDF/parser dependencies or an unbounded embedding model per process.
- Do not treat Tidemark memory as the KB document store, Plumbline's Waypoint adapter as a generic IT-Ops adapter, or Telltale traces as authorization/replay truth.
- Do not open the 30% holdout during development, tune on scored tasks, hide low power or turn infrastructure into a zero score.
- No gateway/tenancy service, container deployment, signed release, public benchmark score, clean-room install or drill acceptance belongs to this part.
- AppWorld, TheAgentCompany, RunPod, Kubernetes, CRIU snapshots, SGLang, Ollama, Qwen3.5, C++ copiers, layer ablations, blue-green updates and verifier specialists are optional stretch work, not core acceptance.
- No generated results/models/embeddings/SQLite databases/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials are committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after implementation and CPU tests; the planning-only update never triggers a commit or push.

1. Inspect `git status --short --untracked-files=all`; work on `main`, preserve unrelated changes and pull only on a clean tree with `git pull --ff-only origin main`.
2. Run the phase tests, full suite, all notebook CPU gates, `compileall`, and `git diff --check` on the exact final tree. Record counts/skips/results and remove only generated non-deliverables created by those checks. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`. Never use `git add -A`, `git add .`, `git reset --hard`, `git clean`, force pushes, automatic rebase/merge, retry loops or tokens in commands/files/logs. Exclude results/models/embeddings/SQLite databases/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials.
4. Review `git diff --cached` and run `git diff --cached --check`; commit `Keystone: implement part 1 composition and IT-Ops suite`; record the full implementation SHA.
5. Write `Keystone/Handoff.md` before any GPU run with status `pushed_acceptance_pending`, base/implementation/previous-Handoff commits, branch/remote/UTC, delivered paths/interfaces/invariants/schema versions, exact CPU commands/counts/skips/compile/diff results and explicit pending T4/L4 evidence. Preserve all earlier commit references and delivered scope.
6. Include ordered fresh-T4/L4 cell ids; model/GGUF/tokenizer/template/llama.cpp/capacity/scheduler settings; setup, secret-name-only auth, resume, Drive mirroring and cleanup; the user checklist; suggested run ids/manifests/journals/metrics/resource samples/reports; durable paths and restore commands; limitations/skips/unrelated dirty paths/excluded optional work; and exact part 2 bootstrap, first test/cell and acceptance gate.
7. Commit only the Handoff as `Keystone: hand off part 1 for GPU acceptance`, making it a separate non-self-referential commit.
8. Push both commits with `git push origin main`; verify remote `main` equals the local Handoff commit with `git ls-remote`. Stop on rejection, authentication failure or mismatch; no force, automatic history resolution or infinite retry.
9. After remote verification, part 2 may begin immediately. `pushed_acceptance_pending` means independent live review is pending, not that part 2 is blocked.
10. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff commit, post-GPU evidence-verification workflow, agent-owned GPU bug-fix cycle or separate post-GPU completion status. A later specific issue is a new task.
