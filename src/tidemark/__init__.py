"""Tidemark: context and memory management for the Steadyhand agent.

Part 1 provides the measurement baseline and the compatibility contract:

- ``tidemark.baseline.NaiveAppendTruncate``: append everything, drop the oldest
  complete turns only when the exact rendered prompt cannot fit the slot.
- ``tidemark.telemetry``: sanitized backend counts and the cache formulas.
- ``tidemark.tokenizer``: the tokenizer protocol and the llama-server parity probe.
- ``tidemark.runtime`` and ``tidemark.scheduler``: the hardware envelope, the
  resource sampler, and the shared slot-leased scheduler.
- ``tidemark.eval``: the long-horizon seed set, the resumable baseline runner,
  T4/L4 capacity plans and autotuning, and the raw-record report.

Part 2 adds the prefix-stable strategy (``tidemark.assembler``, ``budgets``,
``prefix_lint``, ``recitation``, ``segments``). Part 3 adds observation
shaping at arrival (``tidemark.observations``, ``reducers``), the immutable,
content-addressed blob store behind ``read_blob`` (``tidemark.blobs``), the
trusted execution resources handlers receive (``tidemark.resources``), and the
observation corpus, gate, and benchmark (``tidemark.eval.observations``).
Part 4 adds cited compaction (``tidemark.compaction``, ``source_check``,
``epochs``, ``summary_schema``, ``replay``). Part 5 adds long-term memory as a
library: the namespace-scoped SQLite/FTS5 store (``tidemark.memory_store``,
``memory_types``), pinned local embeddings (``tidemark.embeddings``), hybrid
time-aware retrieval (``tidemark.memory_retrieval``), snapshots and verified
restore (``tidemark.memory_backup``), the shared embedding and writer queues
(``tidemark.memory_service``), and retrieval metrics (``tidemark.eval.memory``,
``tidemark.eval.memory_metrics``). Part 6 puts memory behind Bulkhead and replay:
the server side of the ``memory_write``/``memory_search``/``memory_forget`` tools
and boundary retrieval (``tidemark.memory_tools``), recorded memory effects and
run-owned store recovery (``tidemark.memory_replay``), logical checkpoints and
validated resume (``tidemark.session``), the optional probed llama.cpp slot
save/restore path (``tidemark.slots``), and the security and session gates
(``tidemark.eval.sessions``). Part 7 adds the evaluation: the ``sliding_window``
strategy (``tidemark.baseline.SlidingWindow``), the own suite and memory dataset
(``tidemark.eval.suite_data``, ``datasets``), the paired seven-mode runner
(``tidemark.eval.runner``, ``ablation_live``), the CPU harness and gate
(``tidemark.eval.suite_agents``, ``ablation_gate``), metrics and record-only
reports (``tidemark.eval.metrics``, ``report``), and the LongMemEval and
needle adapters (``tidemark.eval.longmemeval``, ``context_rot``). Part 8 adds
the live-run orchestration (``tidemark.eval.live``: the phase map, the server
feature probe, the bounded autotune grid, the live manifest's identity and
segments, the utilization gate, the failure taxonomy, and mirror verification)
and the combined record-only ``RESULTS.md`` (``tidemark.eval.report.write_results``).

Nothing is enabled by installing the package. Steadyhand only uses Tidemark when
a caller passes a session as ``run_episode(context=...)``.
"""

__version__ = "0.1.0"

from .types import AttemptMetrics, ContextConfig, SegmentBudget, TurnMetrics

__all__ = ["AttemptMetrics", "ContextConfig", "SegmentBudget", "TurnMetrics", "__version__"]
