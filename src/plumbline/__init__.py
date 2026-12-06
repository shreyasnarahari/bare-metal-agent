"""Plumbline: an agent-reliability evaluation harness over Toolsmith, Steadyhand, Bulkhead, Tidemark, and Waypoint.

Part 1 delivers the versioned Plumbline-core suite (``plumbline.suite``), immutable
snapshot manifests and fresh-environment factories (``plumbline.snapshots``),
deterministic state oracles (``plumbline.oracles``), the environment and
whole-agent adapter seams over the existing Waypoint runners
(``plumbline.adapters``), experiment and episode identities with linked child
records (``plumbline.manifest``), read-only recorded-state oracle replay
(``plumbline.replay``), and reference/null/coin-flip controls
(``plumbline.eval.controls``). Controls are harness evidence, never model scores.

Part 2 adds deterministic, balanced grid expansion (``plumbline.grid``), the
transactional SQLite episode queue (``plumbline.queue``), the resumable parallel
episode runner with oracle and replay barriers and verified checkpoints
(``plumbline.runner``), the phase runtime with one admission path for every
model purpose (``plumbline.runtime``), model-free queue replay
(``plumbline.replay.replay_queue``), and the clean baseline, autotune/freeze,
and live helpers (``plumbline.eval.runner``, ``plumbline.eval.tuning``,
``plumbline.eval.live``).

Part 3 adds deterministic-first composite grading with judge-last evidence,
grade replay, and self-reported confidence (``plumbline.grading``), task-level
estimators, clustered uncertainty, pairing, randomization tests, and power
(``plumbline.stats``), the reliability profile (``plumbline.reliability``), the
paired regression gate (``plumbline.compare``) and its command line
(``plumbline.cli``), record-to-row metrics and record-only reports
(``plumbline.eval.metrics``, ``plumbline.eval.report``), and the notebook's CPU
gates and power plan (``plumbline.eval.gates``).

Part 4 adds seeded condition identities and deterministic resolution for all
four families (``plumbline.conditions``), Steadyhand tool-fault schedules and
Plumbline raw-model faults before Toolsmith parsing (``plumbline.faults``), six
reviewed model-facing environment transforms with replayable traces
(``plumbline.perturbations``), three reviewed paraphrases per task
(``plumbline.paraphrases``), ordered triage with journal evidence and
suspicious flags (``plumbline.triage``), the hand-label audit and condition
report tables (``plumbline.eval.audit``), and the condition/triage CPU gates.

Part 5 adds strict public/own manifests over the pinned lock
(``plumbline.eval.datasets``), the slot-leased recording model broker and
bounded driver IPC (``plumbline.eval.broker``), the BFCL V4 multi-turn/memory
and tau2-bench 2.0 adapters with isolated drivers and model-free verdict
recomputation (``plumbline.eval.bfcl``, ``plumbline.eval.tau2``,
``plumbline.eval.drivers``), the probe-gated vLLM determinism experiment
(``plumbline.eval.determinism``), the durable public unit runner and powered
full matrix (``plumbline.eval.runner``), public phases and environments
(``plumbline.eval.live``), the final record-only report
(``plumbline.eval.report``), and the public CPU gate. There is no part 6.

Importing this package has no side effects: it starts no thread, pool, server,
or sandbox, and reads no file. Submodules are imported explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
