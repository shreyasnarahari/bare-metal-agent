"""Whetstone: chat-template-exact, decontaminated tool-use LoRA/QLoRA measured by Plumbline.

Part 1 delivers the run contract every later part consumes: strict evidence classes, stable outcome labels, and
model/artifact/run identities (``whetstone.types``); the explicit student, teacher, and alternate model profiles with
their inspected pins, ``ModelSpec`` values, non-thinking renderer guard, M0 cohorts, and lock loading
(``whetstone.profiles``); the reviewed evaluation/schema holdout and the pre-registered comparison gate
(``whetstone.holdouts``); the immutable ``WHETSTONE_MANIFEST_VERSION = 1`` run manifest with first-field mismatch
diagnostics (``whetstone.manifest``); one ``WhetstoneRuntime`` around exactly one ``PlumblineRuntime`` with profile
capacity and frozen-shape enforcement (``whetstone.runtime``); run-link verification and no-effect replay
(``whetstone.replay``); and the M0 baseline declarations, cohort brokers, resumable runs, record-derived summaries,
bounded unscored autotune/freeze, and the CPU contract gate (``whetstone.eval``). CPU gates and scripted or
reference stand-ins are control-plane evidence, never model results. Part 2 adds journal discovery, policy and verdict verification, read-only
observation replay, exact template and label checks, and resumable corpus ledgers. Part 3 adds strict licensed public
adapters (``whetstone.public_data``), local-teacher rejection sampling (``whetstone.teacher``), three-layer
decontamination with the schema-family holdout (``whetstone.decontaminate``), deterministic no-upsampling mixes and the
data manifest (``whetstone.mix``), and over-context-safe packing with an unpacked fallback (``whetstone.packing``).
Part 4 adds isolated LoRA/QLoRA training (``whetstone.training``). Part 5 adds content-identified adapter artifacts
(``whetstone.artifacts``), PEFT/GGUF/merged/vLLM export (``whetstone.export``), LoRA-aware serving with explicit
aliases (``whetstone.serving``) and the per-artifact smoke (``whetstone.eval.artifact_smoke``). Part 6 adds the
paired M8 report.

Importing this package has no side effects: it starts no thread, pool, server, or process, and reads no file.
Submodules are imported explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
