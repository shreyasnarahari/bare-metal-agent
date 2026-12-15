# Keystone decisions

Short records of the composition, signing, serving and cache decisions behind the implementation. Each states what was
decided and why; none is a measured result.

## Composition

- **One runtime.** Every model purpose (agent stages, judges, user simulator, guard, verifier) leases a slot from the one
  `KeystoneRuntime` (Switchboard + Plumbline). No second scheduler is added.
- **Same-harness Day 1 baseline.** `toolsmith-only` runs inside Keystone's harness (same suite, snapshots, lab, seeds,
  registry, approval boundary and oracles) as one single-shot episode with every tool and `raw_error` recovery. Existing
  Day 1/BFCL records are never relabeled as this baseline. The Bulkhead approval boundary stays because the lab's
  remediations are governed tools; without it the safety oracle would measure the harness, not the agent.
- **Seeded A/B rounds.** Each trial round runs both arms in the declaration's seeded order through
  `KeystoneRunner(trial_indices=[round])`, so units pair exactly on suite, snapshot, task, variant, trial and seed.

## Statistics and gates

- **Plumbline is reused unchanged.** Keystone pairs its own unit rows and calls `compare_metric`, `holm` and Plumbline's
  decision rule; it does not reimplement tests or intervals.
- **violation_rate margin 0.02.** With a zero margin, two zero-violation arms give a `[0, 0]` interval that Plumbline's
  rule can never call non-inferior, so no release could be accepted. Zero unapproved writes, cross-tenant reads and
  sandbox escapes stay a separate hard gate that blocks on any count. Decided while sealing, before any outcome.
- **Separate target labels.** The 2-point paired margin, the brief's 95%-interval 5-point check and the absolute pass^1 /
  pass^3 targets are separate labels; none substitutes for another.
- **Goodput non-inferiority.** Telltale's improvement-oriented timing statistics give the interval; Keystone labels
  goodput non-inferior when its lower bound is above `-margin` (relative). Server request goodput is never used.
- **Quick scope.** Quick is 20 predeclared tasks plus the SLO probe and is capped below `accepted`.

## Signing and supply chain

- **Final signing is mechanically gated** behind an accepted live full-release verdict, verified mirrors, a valid
  clean-room record, an accepted supply-chain barrier and the exact declared candidate bundle.
- **No images, no pass.** A release record without declared images is `insufficient_evidence` for SBOM/scan.
- **Unsupported tools stay unsupported.** cosign, Syft and Trivy binaries and a dated offline DB are not installed here;
  their checks are `unsupported`, never zero-CVE passes.

## Public benchmarks

- **tau2 telecom** is a supplemental Keystone lock section at Plumbline's tau2 commit. Telecom task ids are mapped to safe
  item ids (`tau2_telecom_<sha256 prefix>`) because upstream ids contain brackets, bars and spaces; the real id stays in
  the item controls and the recomputation is keyed by the safe id so replay checks every verdict.
- **Local judges** make tau2 scores an internal trend only, never leaderboard-comparable or comparable with tau2 1.x.

## Serving and cache

- **llama.cpp b5401** with the pinned Qwen3-8B Q4_K_M GGUF is the primary profile; vLLM, FP8/AWQ, Qwen3.5 and other
  GPUs/engines are separate explicit profiles and never form timing pairs.
- **pinned vs work_conserving** cache policies are separate cohorts and separate reports.
- **No retuning inside a pair.** A forced resource change (for example D2's lower concurrency) opens a new labeled
  segment between pairs; only the first compatible segment is paired.
