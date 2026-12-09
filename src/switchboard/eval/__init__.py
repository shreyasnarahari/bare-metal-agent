"""Switchboard evaluation: the bounded unscored autotune and frozen scored shape (``tuning``), the CPU gates of parts
1-4, and part 5's scored layer: matrix declarations and record-only summaries (``matrix``), MAST crosswalk, local judge
and agreement (``mast``), pinned MARBLE adapters with an isolated driver and recording broker (``marble``,
``public_broker``, ``drivers``), the held-out rule router (``router``), failure tables (``failures``), the live phase map
and evidence barrier (``live``), the optional heterogeneous profile (``heterogeneous``), the record-only report
(``report``), and the part 5 CPU gates (``gates``). Scripted message counts, stand-ins, and CPU gates are control-plane
evidence, never model accuracy, model throughput, benchmark scores, or agreement on real traces."""
