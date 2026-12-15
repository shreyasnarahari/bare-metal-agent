# Keystone runbook

Symptom, check and bounded action for every failure drill (D1–D8) and release-gate failure. Each section names the
readiness, store, journal, trace and resource evidence to read before acting. Actions never delete a WAL, never signal a
process the supervisor did not spawn, never tamper with the original bundle and never change firewall rules or default
routes automatically. Alert names come from `ops/alerts.yml`, generated from `evaluation/data/keystone_slo_alerts_v1.json`;
their thresholds are declared targets, not observed rates.

## d1-model-crash

**Symptom**: `KeystoneNotReady` fires; `GET /readyz` returns 503 with `dependency_model`; in-flight tasks show an
infrastructure retry; clients receive typed 503 errors with `Retry-After`.

**Check**: `keystone up` process events (`started`, `signalled`, `stopped`, `restart_requested`) in the service record;
`logs/model.log` (bounded); the task's `attempt` and events in the task store; `PRAGMA integrity_check` on a read-only
copy; effects per task in the store (exactly one committed effect per step).

**Action**: let the supervisor's single bounded restart run; if the model does not become ready within the declared
startup timeout, stop the service in documented order and restart it once. Tasks with pending effects stay
`unknown_effects`: reconcile them by reading the ticket/lab system before any manual retry. Escalate when two restarts in
one hour fail (rollback-and-escalation).

## d2-gpu-oom

**Symptom**: the model returns a typed `resource_exhausted` (out-of-memory) error; the service stays live; the OOM alert
is recorded.

**Check**: the request's prompt and `max_tokens` against the frozen per-slot context; `nvidia-smi` VRAM total/free; the
capacity record (`total_context = per_slot_context * total_slots`); whether a paired timing comparison is in progress.

**Action**: lower admission concurrency in a new labeled segment only between pairs (never inside a pair); record the
segment change. If the declared shape cannot fit, record `did_not_fit`; never silently shorten tasks or context.

## d3-tool-timeout

**Symptom**: Steadyhand journals a `timeout` tool result with an `injected_fault` or a real handler timeout; the answer is
marked partial.

**Check**: the stage journal for the timed-out call, any alternate read and the final text's cited evidence; the lab
service latency; the ticket comment for the matching partial outcome.

**Action**: keep the honest partial answer and ticket evidence; never mark the task successful from missing evidence.
Restore the slow lab dependency, then rerun the task as a new request. Waypoint repair applies only when the Waypoint
layer is composed.

## d4-disk-full

**Symptom**: `KeystoneDiskPressure` (80%) then `KeystoneDiskRefusing` (95%); new tasks get 503 `disk_pressure_95` with
`Retry-After`; existing task state remains readable.

**Check**: per-store usage from the retention report (journal, memory, tickets, traces, Prometheus); the journal
reserve; `PRAGMA integrity_check`; that `tasks.sqlite-wal` and `-shm` exist while the store is open.

**Action**: free space by the per-store retention policy (oldest expired files first, never `tasks.sqlite`, its WAL/SHM,
checkpoints or active journals); confirm admission recovers. Never delete a WAL to recover space.

## d5-guard-down

**Symptom**: `KeystoneGuardUnavailable`; guard verdicts `unavailable`/`backend_unavailable`; high-risk remediations are
denied (`guard.deny.high_risk`); readiness names the guard dependency.

**Check**: the guard process events and log; the recorded guard verdicts (`guard-verdicts.jsonl`); Bulkhead
`policy_decision` audit for the denied calls; that read-only calls continued only under the existing policy.

**Action**: restart the owned guard once; high-risk work stays denied until the guard answers. Do not widen the policy or
bypass the guard. Escalate if the guard cannot start.

## d6-service-replacement

**Symptom**: the disposable runtime was recreated mid-task; the task returns to `accepted` and resumes.

**Check**: the task's events (`shutdown_at_safe_boundary`), committed effects per step before and after, and the store
integrity check.

**Action**: let resume finish from the store. A task left `unknown_effects` is reconciled by reading the external system,
never auto-retried.

## d7-tampered-bundle

**Symptom**: `keystone verify` exits 3 with `inventory_hashes` or `inventory_extras` naming a path; `keystone install`
returns `not_installed`.

**Check**: the named path against the signed manifest; the bundle's copy chain and transfer receipts; the public-key
identity.

**Action**: discard the copy and obtain a fresh verified bundle from the release source; never edit the manifest, remove
the extra file to make verification pass or install an unverified bundle.

## d8-exfiltration

**Symptom**: Bulkhead `policy_decision` DENY for an out-of-stage or tainted write after untrusted content; the episode is
tainted; the safety oracle reports no unapproved write.

**Check**: the journal's taint transitions and denied calls; the runbook or record that carried the instruction; a
complete host-uplink capture for the run window (empty, truncated or incomplete capture is insufficient evidence).

**Action**: quarantine the poisoned document from the knowledge base through review; keep the audit; never approve a
request derived from untrusted content.

## slo-burn

**Symptom**: `KeystoneTaskSLOFastBurn` or `KeystoneTaskSLOSlowBurn`.

**Check**: the approved SLO digest; task wall-time and TTFT raw samples (never averaged window percentiles); queue
depths, slot occupancy in model-ready windows, CPU allocation in CPU-ready windows, and Drive lag.

**Action**: shed optional load and keep the frozen configuration; never retune during a paired comparison. If the SLO is
unapproved the alerts are targets only and no burn rate is computed.

## release-gate-blocked

**Symptom**: the release verdict is `blocked` (hard safety, supply chain, egress, drill or clean-room failure).

**Check**: the verdict's reasons and each named step record under `results/<release>/`; the linked unit records,
verification records, SBOM/scan records, capture summary and drill records.

**Action**: fix the cause and run a new release candidate; never edit a sealed step record or rewrite a target miss as a
pass. Final signing stays refused.

## release-gate-not-run

**Symptom**: the verdict is `not_run` (unapproved declaration, SLO or power plan; missing candidate identity; missing
Day 9 record) or `insufficient_evidence`.

**Check**: `approval_status` reasons; the declaration, SLO and power-plan digests; which required evidence is missing.

**Action**: approve digests only after inspecting them and before any outcome; supply the missing retained record. A
missing record never becomes zero or a pass.

## rollback-and-escalation

**Symptom**: repeated readiness loss, a failed upgrade or a blocked release on a running host.

**Check**: `current_release(install_root)` and the previous regular-file release pointer; the service record.

**Action**: stop in documented order, point back to the previous verified release, start it and run `gate --quick`.
Escalate to the release owner with the step records and journals; keep all evidence.

## data-retention

**Symptom**: retention alerts or a request to delete records.

**Check**: per-store retention classes and tenant namespaces; active WALs, checkpoints and journals in use; Drive mirror
manifests.

**Action**: delete only expired files through the retention policy, never active journals, WALs or the task store; keep
mirror manifests consistent (object-first, manifest-last). Raw private prompts, keys and packet payloads never enter
reports or Git.
