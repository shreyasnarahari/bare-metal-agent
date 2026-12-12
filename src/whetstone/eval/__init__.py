"""Whetstone evaluation: M0 declarations, cohort brokers, resumable cohort runs, and record-derived summaries
(``baselines``); the bounded unscored autotune and frozen per-profile shapes (``tuning``); and the CPU contract gate
over real existing components and fake envelopes (``contract_gate``). Part 5 adds the per-artifact 50-task smoke,
serving probes and autotune (``artifact_smoke``), the recorded vLLM broker (``vllm_broker``), the isolated conversion
driver (``drivers``) and its CPU gate (``export_gate``). CPU gates, scripted plan services, and the reference stand-in
model client are control-plane evidence, never model accuracy, throughput, or benchmark results."""
