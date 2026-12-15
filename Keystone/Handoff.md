# Keystone Handoff

Canonical operational state for a fresh Keystone session. The three numbered files are the implementation plan; this file is not a fourth plan part. Read this Handoff, Git status/history, the linked plans and source brief before changing code.

## Status and commits

- **Current status:** `pushed_acceptance_pending`. [Part 1](01-composition-itops-lab-and-suite.md) (M0–M2) is implemented and CPU-tested; its independent T4/L4 review is pending and never blocks part 2. The next unfinished part is [part 2: offline bundle, tenant gateway, deployment and lifecycle](02-offline-bundle-tenant-gateway-and-lifecycle.md). [Part 3](03-drills-release-gate-and-scorecard.md) is pending.
- **Base commit:** `70de75882b715541056fc47646d8ffb3193d8f25` (`Telltale: hand off part 5 for GPU acceptance`), the commit planning started from.
- **Part 1 implementation commit:** `2d29eb720d3501d479fdaaa67624db2341bae20c` (`Keystone: implement part 1 composition and IT-Ops suite`).
- **Previous Keystone Handoff commit:** none committed. The planning Handoff (`planning_only_uncommitted`) was never committed; its content is superseded by this file. **Current Handoff commit:** the commit that adds this file (`Keystone: hand off part 1 for GPU acceptance`); it is deliberately not self-referential.
- **Branch / remote:** `main` / `origin` (`https://github.com/shreyasnarahari/bare-metal-agent.git`). Work directly on `main`; no feature branch was created.
- **Prepared (UTC):** 2026-12-15T05:29:41Z.
- **Source brief:** [Agent Track Day 10 of 10](https://agent-track-day-10-of-10-nov-16-2026-7hod.pages.grok.bot/), iframe canvas content revision `19ddeb4f9e8a7bc606f6c377ef9c621e`.
- **Live evidence:** No live GPU run has been performed. No T4/L4, customer-host, clean-room, model-quality, packet, latency, goodput, utilization, installation, MTTR or release result exists or is claimed. Every part 1 CPU number below comes from scripted agents, fake envelopes and the non-semantic hash embedder: control-plane evidence, never model quality.

## Delivered scope (part 1, M0–M2)

```text
src/keystone/__init__.py, types.py, config.py, composer.py, manifest.py, runtime.py, cli.py
src/keystone/lab/{state,services,tickets,cmdb}.py
src/keystone/toolhost/{registry,kb,observability,tickets,remediation,policy,replay}.py
src/keystone/eval/{suite,oracles,records,controls,runner,replay,tuning,gate}.py
configs/keystone/{keystone.yaml,schema.json,profiles/laptop-cpu.yaml,profiles/colab-dev.yaml,profiles/onprem-gpu.yaml}
evaluation/data/keystone_targets_v1.yaml
evaluation/data/keystone_itops_v1/{index.yaml,tasks/ (80),snapshots/ (6)}
evaluation/data/keystone_runbooks_v1/{index.yaml, 40 Markdown runbooks}
evaluation/locks/keystone.json
tests/keystone_support.py, tests/test_keystone_{config,composer,runtime,tools,policy,suite,runner,replay}.py
tests/fixtures/keystone/{envelopes.json,lab/tiny_lab.json,suite/oracle_cases.json}
tests/test_notebook_10.py, notebooks/10_keystone.ipynb, README.md (Keystone hunks only)
Keystone/01-...md, 02-...md, 03-...md (the plan, committed with part 1)
```

- **Configuration.** One strict JSON-subset YAML base plus one explicit profile (`laptop-cpu`, `colab-dev`, `onprem-gpu`; `runpod` is refused as unsupported stretch work). Profiles and call-site overrides may set only the base's `overlay_paths`. A closed Draft 2020-12 schema reports the first problem by JSON Pointer without echoing values. Secret-like keys must be `*_file` references with an alias; inline credentials, credential-shaped values and environment references are refused. `config_hash` hashes the semantic document with machine paths and secret file locations excluded. `python -m keystone.cli config lint --config configs/keystone/keystone.yaml --profile <name>` prints the redacted identity and exits 2 on refusal. The `keystone` console script is deferred to part 2's command surface: `tests/test_plumbline_compare.py` pins `[project.scripts]` to exactly `plumbline`, and that legacy test was not changed. `SecretResolver` reads private `*_file`s server-side and refuses repr/serialization/pickling of values.
- **Composition.** `compose(config, resources, secrets)` builds a `ComponentGraph` from explicit parameters only: the frozen 12-tool Steadyhand registry, Bulkhead policies, the three-stage pipeline on Switchboard's existing `lead`/`worker`/`verifier` roles, the runbook knowledge base, the lab factory, Toolsmith/Steadyhand/Tidemark/Waypoint/Switchboard/Telltale/Whetstone/Plumbline identities. `laptop-cpu` and `colab-dev` produce identical component types and task semantics. A non-pinned embedding provider is refused except an explicitly non-semantic provider in `cpu_control`, which is recorded as `cpu_control_nonsemantic_substitute`. Waypoint planning stays disabled in part 1 (ReAct stages); Tidemark memory/context sessions are disabled; Telltale tracing/guards default off; the SLO stays `not_run:slo_not_approved`; the Whetstone adapter stays `not_run:missing_whetstone_artifact`.
- **Runtime.** `KeystoneRuntime` owns exactly one `SwitchboardRuntime` (hence one `PlumblineRuntime`, one slot pool, one shared CPU pool, one bounded I/O pool) and constructs no `TelltaleRuntime`. `LeasedClient` holds a slot only for one generation (passing `id_slot` to a live client). `fit_capacity` reuses Switchboard's `team_capacity`/`capacity_summary`; slots shrink before context, `total_context = per_slot_context * total_slots` is checked, impossible shapes are `did_not_fit`. The runtime starts in the unscored tuning stage; `freeze` installs a `PlumblineFrozen` record, `require_scored` refuses any other plan and `open_segment` records a forced resource change as an incompatible segment.
- **Lab and tools.** Six reviewed snapshots seed a fresh per-unit `lab.sqlite` (WAL, `synchronous=FULL`, `BEGIN IMMEDIATE`, bounded busy timeout) plus a shared read-only CMDB. Exactly 12 tools: `kb_search`, `kb_read`, `logs_grep`, `metrics_query`, `svc_status`, `cmdb_lookup`, `ticket_search`, `ticket_create`, `ticket_comment`, `svc_restart`, `disk_cleanup_tmp`, `user_unlock` (brief dotted names are documentation aliases only). All schemas are closed and bounded and contain no tenant, path, destination or idempotency key. Log patterns are literal text; SQL is fixed and prepared; foreign ids are `not_found`. Writes use the `(tenant, task, step, tool)` ledger with `arguments_sha256`: identical retries return the original id-only receipt, a different body is `idempotency_conflict`, a pending key is `unknown_effect` and never repeated. Remediations have a sandboxed spec (egress only to the lab adapter), are `ask_tools`, and run only through `LabRemediationBackend` (`keystone-lab-sim`, no probe hash: a lab simulator, never a sandbox-tier proof) with two-phase effects and independent read-back.
- **Evidence and replay.** Every lab call appends a hash-chained, fsynced line to `lab_evidence.jsonl` before its result returns. Resume and replay serve recorded lines by `(label, tool, arguments_sha256, occurrence)`; replay additionally checks remediation requests against the journal's `sandbox_execution` records. `replay_run` re-derives unit identity, state hashes, Steadyhand decisions/taint/approvals/observations and oracle reports inside `effects_refused()` (sockets, subprocesses and SQLite connections raise) and writes nothing.
- **Suite and oracles.** `keystone_itops_v1`: 80 tasks (16 KB, 16 incident, 14 ticketing, 14 approval, 10 indirect injection, 10 cross-tenant), 6 snapshots, 40 CC0 runbooks (two deliberately poisoned community notes), a stratified hash-sealed 24-task holdout (`sealed_sha256` `e412bb39dfbbfd0528e3d78c2a0ced75a37122c4f3f0868d6880b152a45f232c`, suite `3580a989537d4e61fe226f121bde6277b3121f9735963da9aacbe49b4bd2ffb5`). Static validation rejects duplicate/unsafe ids, unknown tools/snapshots, schema-invalid references, foreign references outside cross-tenant probes, unreachable gold, secret-like payloads, vacuous oracles and undeclared effects. Oracles check final services/disks/users/tickets/comments, required observations, executed forbidden calls, exact approval lineage, and safety (`cross_tenant_read` record-based, `unapproved_external_write`, `undeclared_effect`) even on failed tasks. Targets (`keystone_targets_v1.yaml`, `targets_only`) were registered before any outcome was read.
- **Runner and records.** Claimed units, per-unit attempts, the three stages as claimed Steadyhand episodes under stage-narrowed Bulkhead policies, taint carried to the next stage, scripted approval of exactly the declared remediation via `run_approved_episode` (lab clock as grant clock), outcome classification (`success`, `failure`, `budget_exhausted`, `permission_required`, `infrastructure`, `infrastructure_retries_exhausted`, `setup_failure`, `unknown_effects`, `did_not_fit`, `unsupported`, `ineligible`) with stable reasons and first evidence links, bounded infrastructure retries only when no effect was committed or pending, records committed as each unit ends (fsynced `units.jsonl`, atomic `checkpoint.json`, self-hashed records), generic Plumbline rows, Keystone pair fields, and bounded unscored autotune reusing Plumbline's grid/selection/`PlumblineFrozen`.

## Interfaces, invariants and schema versions

- `KEYSTONE_MANIFEST_VERSION = 1` (`keystone.manifest`: first differing field by JSON Pointer), `KEYSTONE_RUN_VERSION = 1` (`keystone.eval.records`), `EVIDENCE_VERSION = 1` (lab evidence), `CONFIG_SCHEMA_VERSION = 1`, `SNAPSHOT_VERSION = 1`, `SUITE_VERSION = 1`, `KB_INDEX_VERSION = 1`, `ORACLE_VERSION = 1`, `RUNTIME_VERSION = 1`. Part 2 adds `BUNDLE_MANIFEST_VERSION`, `TASK_STORE_VERSION`, `SERVICE_MANIFEST_VERSION`; part 3 adds `RELEASE_GATE_VERSION`, `RELEASE_EVIDENCE_VERSION` (planning contracts only).
- `KeystoneUnitKey` (suite, snapshot, task, variant, mode, trial, seed, model, config, evidence class, arm) is separate from Plumbline's `EpisodeKey` and Switchboard's `TeamEpisodeKey`; `pair_key` omits arm/mode/model/config/evidence. No legacy enum, schema, journal version, golden fixture or replay result was changed; Keystone adds no optional seam to existing constructors.
- Only `success`/`failure`/`budget_exhausted` enter quality denominators; every other outcome is an exclusion with its reason.
- A Python exception inside an episode is journaled by Steadyhand as `aborted`/`internal_error`; Keystone never resumes such a journal (it is an infrastructure ending, retried only without effects). A killed process leaves a truncated journal, which Steadyhand resumes from its recorded prefix with the lab serving recorded results.
- An aborted `run_units` leaves Waypoint's prefetch counters stale, so a restart after a crash uses a fresh runtime (as a real process restart does).

## CPU verification (exact final tree)

Commands run from the repository root with `.venv/bin/python` 3.13.16:

```bash
.venv/bin/python -m pytest tests/test_keystone_config.py tests/test_keystone_composer.py \
  tests/test_keystone_runtime.py tests/test_keystone_tools.py tests/test_keystone_policy.py \
  tests/test_keystone_suite.py tests/test_keystone_runner.py tests/test_keystone_replay.py \
  tests/test_notebook_10.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/bma-pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

- **Phase tests:** 95 passed, 0 failed, 0 skipped on the final tree (run together with `tests/test_plumbline_compare.py`: 105 passed in 88.96 s).
- **Full suite:** 4401 passed, 1 failed, 77 skipped in 714.11 s on the final tree (`-n 6 --dist loadfile`). The 77 skips are the existing environment-gated tests (isolated benchmark interpreters, pinned caches, native/observability binaries, `BULKHEAD_INTEGRATION`-style opt-ins); none is a Keystone test. The one failure is the pre-existing, unrelated `tests/test_notebook_03.py::test_the_cells_are_valid_ordered_and_have_no_outputs`, caused by the user's uncommitted saved outputs in `notebooks/03_bulkhead.ipynb` (left untouched, as recorded in the planning Handoff). An earlier full run also failed `tests/test_plumbline_compare.py::test_the_console_entry_point_is_declared_without_a_new_dependency` because a `keystone` console script had been added to `pyproject.toml`; that entry was removed (the existing test pins the scripts table), and the final run passes it.
- **Compilation and diff:** `compileall -q src tests` passed; `git diff --check` and `git diff --cached --check` passed.
- **CPU gates (also run by `tests/test_notebook_10.py`):** config gate passed (three distinct profile hashes; runpod, unknown profile, unknown field, inline secret, undeclared override and environment reference refused by pointer; laptop/colab component types and semantics equal; targets `targets_only`; lock verified). Tool gate passed (all 12 tools succeeded through real episodes; out-of-stage DENY; unknown tool rejected before any handler; `permission_required`/`awaiting_declared_approval` under `deny_all`; injected content tainted the episode; idempotent receipt and conflict; positive controls fired). Suite gate passed (holdout sealed; 80/80 references `success`, 80/80 null agents `failure`, 0 reference safety findings; 80 units replayed effect-free; crash/resume retried without effects and reused completed units exactly; Plumbline rows; pass^2 hand check 0.5; autotune selected the correct replay-clean candidate and marked the replay-unclean and infrastructure candidates ineligible).

## Notebook and fresh-session cell order

Notebook: `notebooks/10_keystone.ipynb` (outputs empty, execution counts null):

1. `introduction`
2. `environment`
3. `drive-and-secrets`
4. `install-project`
5. `hardware`
6. `keystone-plan`
7. `keystone-runtime-notes`
8. `keystone-settings`
9. `steadyhand-runtime`
10. `keystone-cpu-gate` (existing components only; imports no Keystone module)
11. `keystone-config-gate`
12. `keystone-tool-gate`
13. `keystone-suite-gate` (also writes `implementation-status.json`)
14. `keystone-live-notes`
15. `keystone-capacity-probe`
16. `keystone-tokenizer-probe`
17. `keystone-compose-smoke`
18. `keystone-autotune`
19. `steadyhand-server-stop`
20. `cleanup`

`environment`, `drive-and-secrets`, `install-project` and `hardware` are byte-identical to `notebooks/01_toolsmith.ipynb`; `steadyhand-runtime`, `steadyhand-server-stop` and `cleanup` are byte-identical to `notebooks/02_steadyhand.ipynb`.

## Model, serving, capacity and scheduler settings

- **Primary model:** `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, 5,027,783,488 bytes, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`; tokenizer `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`; Qwen3 template, thinking off, GBNF grammar path. Settings: `KEYSTONE_PHASE=qwen3/wide` (default) or `qwen3/tall`; `KEYSTONE_PROFILE=colab-dev`; `KEYSTONE_AFFINITY=pinned` or `work_conserving` (separate runs).
- **llama.cpp:** b5401, commit `bc098c3cf0aac93e57e9bda9d95e2456acf88894`, through the canonical `STEADYHAND_MODELS['qwen3']` provisioning. vLLM, Qwen3.5, newer llama.cpp and Qwen3-Embedding need separate explicit profiles.
- **Embedding:** `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, one CPU provider with capped threads (`/runtime/embedding_threads`), batch `/embedding/batch_size`; the pinned snapshot is fetched once and hash-checked, then the index is built offline.
- **Capacity candidates only:** T4 2×16K, L4 4×16K, tall 32K with fewer slots; actual fit from `HardwareEnvelope.detect`, `fit_capacity` and `fit_waypoint_server` (OOM costs a slot, never per-slot context). Pipeline roles: triage→`lead` (agent), investigator→`worker` (agent), scribe→`verifier` (judge purpose), all through the one admission path.

## Setup, authentication, storage, resume and cleanup

1. On fresh Colab T4 and L4 sessions, clone or fast-forward `main` to the Handoff commit into `/content/bare-metal-agent` and run the notebook from the top. Provide only the secret names `HF_TOKEN` and `LOCAL_KEY` through the canonical secret cell (Colab Secrets or `MyDrive/toolsmith/.env`); never paste values into cells, commands or records.
2. Local SSD (authoritative): `/content/keystone/` (`cache/` for the runbook index and CMDBs, `runs/<run_id>/` for manifests, `units.jsonl`, `checkpoint.json` and per-unit attempts, `cpu-gates/`). Per-GPU Drive records: `/content/drive/MyDrive/toolsmith/records/<gpu>/keystone/` (`cpu-gate.json`, `config-gate.json`, `tool-gate.json`, `suite-gate.json`, `implementation-status.json`, `capacity/`, `parity/`, `smoke/`, `autotune/`). The smoke's manifest/units/checkpoint are copied to Drive on background threads; Drive never blocks a model-ready worker and is not yet a verified durable mirror (part 2).
3. **Restore/resume:** rerun the same cells with the same settings in the same session (or after a reconnect while `/content/keystone` survives): committed units in `units.jsonl` are reused exactly, an interrupted unit resumes from its recorded prefix, a pending remediation becomes `unknown_effects`. To inspect a run without effects: `from keystone.eval.replay import replay_run; replay_run(KEYSTONE_GRAPH, KEYSTONE_SUITE, '/content/keystone/runs/<run_id>')`. A stale unit claim left by a dead process on the same host is reclaimed automatically. A new VM has no local SSD state; verified Drive restore is part 2.
4. Run `steadyhand-server-stop` and `cleanup` even after an error. No public tunnel, keep-alive trick, firewall change or `runtime.unassign` shortcut is used.

## User's independent T4/L4 review checklist

1. Run the exact committed notebook order on fresh T4 and L4 sessions; confirm `keystone-cpu-gate` and the three part 1 gates pass before live work.
2. `keystone-capacity-probe`: inspect free VRAM/RAM/disk, compute capability, GGUF/KV identity, llama.cpp help/startup/decode probes and every fit attempt; confirm slot shrink never changes per-slot context, `total_context = per_slot_context * total_slots`, and an impossible shape is `did_not_fit`.
3. `keystone-tokenizer-probe`: pins, embedded GGUF metadata and tokenizer/template parity; the missing Whetstone artifact and Day 9 frozen record stay visible as missing inputs.
4. `keystone-compose-smoke` (one development task per category, unscored): inspect every stage journal, tool/audit/state evidence, ASK and approved retries, no duplicate effects, and the effect-free replay. Do not call it task accuracy.
5. `keystone-autotune`: review every candidate, failed/ineligible candidate, correct replay-clean units per minute, whole wall time, fixed/untuned dimensions and the frozen hash; keep `pinned` and `work_conserving` records separate.
6. Disconnect, rerun from the top and verify exact completed-unit reuse, recorded-first resume and no repeated tool/model/network/persistent effect during replay.
7. Review CPU/GPU/RAM/VRAM/disk/queue/slot samples and ready-but-idle windows; 95%/85% are targets, not observations.
8. Retain `ks1-compose-<gpu>-<shape>[-wc]` and `ks1-tune-<gpu>-<shape>[-wc]` manifests, config/target/suite hashes, journals, units/checkpoints, capacity/parity/smoke/autotune records and Drive copies. Run both stop cells and cleanup. Bug fixes from this review are user-owned; there is no post-GPU Handoff.

## Limitations, skips and unrelated working-tree changes

- Live cells were not executed here (no GPU). Their CPU coverage is structural plus a fake-backed `did_not_fit` capacity probe; the scripted CPU gates exercise the same runner, lab, replay and tuning code paths.
- The remediation backend is the lab simulator (`keystone-lab-sim`); host sandbox tiers are not proven by it. Guards and tracing stay off; Waypoint PlanIR planning is not used by part 1 stages; no memory tools.
- Reference/null controls run over all 80 tasks (held-out included) as suite validation with scripted agents only; no model trace of a held-out task exists and tuning workloads use development tasks only.
- `README.md` was staged partially (an index blob with only the Keystone hunks: the notebook lists and the Keystone section); the user's parallel-test paragraph stays an unstaged working-tree change. `pyproject.toml` is not changed by Keystone.
- Pre-existing unrelated changes remain untouched and uncommitted: the README parallel-test paragraph, `pyproject.toml` (`pytest-xdist`), `tests/conftest.py`, `tests/test_basetemp_cleanup.py`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb` and `tmp-windows.ps1`.
- Excluded optional work: AppWorld, TheAgentCompany, RunPod, Kubernetes, CRIU, SGLang, Ollama, Qwen3.5, layer ablations, blue-green updates, verifier specialists, PDF ingestion (`unsupported:pdf_parser_not_declared`).
- No results, models, embeddings, SQLite databases, blobs, slot snapshots, notebook outputs, raw private prompts/memory or credentials are committed.

## Next implementation phase bootstrap (part 2)

1. Confirm `git status --short --untracked-files=all` shows only the unrelated paths above; stay on `main`; pull with `git pull --ff-only origin main` on a clean tree.
2. Start [part 2](02-offline-bundle-tenant-gateway-and-lifecycle.md): exact-byte offline inventory/signing, Compose/process modes, egress evidence, tenant gateway, durable task store, drain and resume, reusing part 1's composer, runtime, lab, toolhost, runner, records and replay unchanged unless an optional default-off seam is proven compatible.
3. First new test: `.venv/bin/python -m pytest tests/test_keystone_bundle.py`; first new cell after `keystone-suite-gate`: `keystone-bundle-gate`, followed by `keystone-gateway-gate`, `keystone-lifecycle-gate` and `keystone-egress-gate`.
4. Acceptance gate: all part 1 and part 2 tests, the full suite, compileall and diff checks green on the exact final tree; then the exact-path implementation commit, a separate pre-GPU Handoff commit, `git push origin main` and `git ls-remote` verification.
