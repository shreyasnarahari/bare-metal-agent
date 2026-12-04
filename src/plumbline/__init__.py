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

Importing this package has no side effects: it starts no thread, pool, server,
or sandbox, and reads no file. Submodules are imported explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
