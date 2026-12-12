# Part 2 — Verified traces, exact renderer, and assistant-only loss mask

**Track and source:** [Whetstone, Agent Track Day 8 of 10 (Nov 14, 2026)](https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/).
**Milestone / effort:** brief M2 (1.5 days) and M3 (2 days): shared render/mask parity on 200 random episodes, mask visualization, and a target of 1–3k verified own-episodes with categorized rejects. Those counts are future acceptance activities, not current results.
**Package / component:** `src/whetstone/harvest.py`, `normalize.py`, `verify.py`, `rendering.py`, `masks.py`, and CPU evidence gates.
**Depends on:** [part 1](01-run-contract-model-profiles-and-m0-baselines.md): model/template identities, holdout and run/replay contracts, and shared runtime.
**Concrete outputs:** canonical OpenAI-style conversations plus tools, provenance and reject ledgers, schema/policy verification, render-equivalent training template, exact `input_ids`/`labels`, and a local mask-visualization artifact.

## Outcome and scope

Turn existing journals into training conversations only when their recorded evidence supports them. The raw journal remains the source of truth for verdicts and effects; normalization is a deterministic projection, not a replay that can create new effects. Every accepted row is tied to its episode, event sequence, source hashes, canonical message hash, source-template hash, training-template hash and reject-rule version.

The default student is Qwen3-4B-Instruct-2507, whose inspected template has no thinking switch and no generation markers. Part 2 uses TRL's actual training-template machinery but independently proves that its rendered bytes match the canonical HF serving template. It never trains on system, user, tool-observation or hidden-reasoning tokens. Assistant content, native tool calls and the assistant turn-end token are the only trained spans.

The brief has two repaired-call caveats that need one conservative rule: the default `strict_verified` profile excludes any episode containing a Toolsmith-repaired or otherwise invalid model call. A final valid call may be used only when a fresh clean-room teacher trajectory reaches it without repair (part 3); the broken prefix and repair instruction are never reconstructed as an SFT prompt. This preserves “drops repaired calls” without teaching reliance on repair.

## What already exists

- `src/steadyhand/journal.py`: strict versioned events, `read_journal`, `model_turn.assistant_message`, initial messages, tool results, `repair_attempts`, and exact replay checks. Raw model output is not needed for SFT and can carry private reasoning.
- `src/steadyhand/replay.py`: claimed episode replay and recorded backends; ordinary replay repeats no tool, process, network or persistent-memory effect.
- `src/steadyhand/validate.py` and `src/toolsmith/validation.py`: actual native tool-call and JSON Schema validation.
- `src/bulkhead/policy.py` and `src/steadyhand/security.py`: `PolicyEngine.decide`, taint and authorization evidence. Denied calls are not executed and denied effects are not rewritten as successes.
- `src/plumbline/oracles.py`, `grading.py`, `replay.py`: three-valued state verdicts, composite grades and model-free re-derivation. `passed is None` is setup evidence, never a pass.
- `src/plumbline/eval/runner.py`: public-run and own-run record links, recorded replies first, `replay_public_run`, and infrastructure classification.
- `src/tidemark/observations.py`, `reducers.py`, `blobs.py`: frozen observation policies, shaped messages and namespace-authorized read-only blob verification. A missing shaped payload cannot be replaced by a silently truncated raw observation.
- `src/tidemark/assembler.py`: deterministic context history and render checks used to reconstruct the model-facing sequence when a session was enabled.
- `src/toolsmith/prompting.py`: `ChatPromptRenderer`, `normalize_history`, `request_tools`, and `render_with_token_spans`, including explicit `span_mapping_unavailable` behavior.
- `src/toolsmith/json_utils.py`, `src/toolsmith/evaluation/models.py`: strict JSON and canonical hashes for stable normalized rows.
- `src/waypoint/tasks.py`: secret-pattern screening used to quarantine credential-like content without recording the match.
- Part 1's `whetstone.profiles`, `holdouts`, `manifest`, `runtime`, and lock: exact student template, evaluation exclusions, immutable identity and bounded resources.
- `tests/fixtures/steadyhand_episodes/` and `tests/fixtures/plumbline/`: real golden journals, passing/failing controls and tamper cases for the CPU gate.

Upstream TRL 1.19.0 commit `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9` was inspected before choosing this boundary. `trl/trainer/sft_trainer.py` SHA-256 `b85b8f7ea6a077a7a28c310cc6f83e85bbd69e841b5bcdf5071fa1bdb098df62` calls `get_training_chat_template` when `assistant_only_loss=True`, requires conversational data and Transformers >=5.18, rejects an example with no assistant tokens, and checks whether the end-of-turn token is trained. `trl/chat_template_utils.py` SHA-256 `7c8dfa565ef9780a46c55374cf9a0098458ab38431797604bce8dc6f58b1369d` implements those helpers. These are pinned interfaces, not claims that the student's unmarked template works without a parity probe.

## What this part adds

```text
src/whetstone/harvest.py                      # journal/audit/queue discovery and linked-source index
src/whetstone/normalize.py                    # canonical messages/tools, stable placeholders and reject ledger
src/whetstone/verify.py                       # verdict, schema, policy, repair and message-chain checks
src/whetstone/rendering.py                    # canonical/training template identity and render parity
src/whetstone/masks.py                        # assistant spans, input_ids/labels and stop-token checks
src/whetstone/visualize.py                    # bounded HTML token/mask visualizer, no raw secret corpus
src/whetstone/eval/harvest_gate.py             # real journal normalization/verifier/replay gate
src/whetstone/eval/renderer_gate.py            # golden parity/mask gate and 200-row live-check driver
tests/fixtures/whetstone/harvest/             # minimal passing, denial, shaped, repaired and poisoned journals
tests/fixtures/whetstone/rendering/           # canonical messages, expected prompts, spans and labels
tests/test_whetstone_harvest.py
tests/test_whetstone_normalize.py
tests/test_whetstone_verify.py
tests/test_whetstone_rendering.py
tests/test_whetstone_masks.py
tests/test_notebook_08.py
notebooks/08_whetstone.ipynb
Whetstone/Handoff.md                          # updated before independent user review of this part
README.md                                     # actual CPU scope only
```

The training environment is not imported by core CPU tests. It is provisioned later from the lock: Python 3.12, Transformers 5.18.0 and TRL 1.19.0. Core code owns deterministic normalization and parity evidence; the isolated trainer consumes the resulting rows. No new special token, `modules_to_save`, hidden-reasoning loss or external teacher API is introduced.

## Harvest and canonical conversation contract

A `SourceEpisode` names `episode_id`, `source_kind` (`steadyhand`, `plumbline`, `switchboard`, or `public:<name>`), `task_id`, `suite_sha256`, `journal_path`/`record_path` and byte/prefix hashes, manifest hash, verdict evidence, tool-registry/policy hashes, and optional blob catalog references. Discovery is read-only and local-first. Drive is only a restore source and never a synchronous harvest dependency.

A `CanonicalSample` has:

```text
sample_version, sample_id, provenance, source_episode, source_event_ranges,
messages, tools, verdict_ref, normalization_sha256, source_template_sha256,
training_template_sha256, input_ids, labels, token_count, mask_count,
evidence_class, privacy_flags, reject_code=None
```

`sample_id` hashes the canonical messages/tools plus the template/render/profile identity. Provenance is `journal`, `rejection_sampled`, or `public:<name>`; later parts add the teacher run and data-shard identities. Reject records keep the same source ID and stable `reject_code`, first failing event/field and reason category, but omit private payloads. Counts by reject code are required evidence; accepted count alone is not.

Message rules:

1. `episode_started.messages` supplies only the declared initial system/user exchange. Every later `model_turn.assistant_message` becomes an assistant message with `content` and/or native `tool_calls`; `tool_result` becomes the matching `tool{tool_call_id, content}` message. IDs, steps and event order must form a complete chain.
2. Tool arguments are decoded with strict JSON and re-encoded canonical JSON with sorted keys and no insignificant whitespace. Tool names and argument types must match the source registry. No handler is moved into Toolsmith or executed during normalization.
3. Use `ObservationShaper` and the episode's frozen observation policy to reconstruct the exact model-facing observation. Open blobs read-only and verify recorded namespace, catalog revision, digest, bytes and ranges. Missing/corrupt shaped evidence is `unavailable:shaped_observation`, not a raw-truncation fallback.
4. Absolute paths, timestamps, PIDs and volatile host details are handled by a versioned placeholder policy with stable per-corpus assignments. Secrets and credential-like text cause quarantine; placeholders never make a real secret safe to train. IDs, dates, amounts and constraints needed for the task remain intact.
5. Do not copy `raw_output`, hidden reasoning, environment dumps, authorization headers, or raw private memory into the SFT row. Public observations already generated by hosted teachers keep their upstream provenance in the manifest.

Failure examples include `eval_task_excluded`, `verdict_not_passed`, `verdict_unavailable`, `repair_attempt`, `model_output_invalid`, `tool_schema_invalid`, `policy_mismatch`, `broken_message_chain`, `secret_like_content`, `unmapped_family`, `over_context`, `render_mismatch`, `mask_mapping_unavailable`, and `masked_empty`. The run fails closed when evidence required for the declared strict profile is missing.

## Verdict, schema, policy and repair verification

Accept only episodes with a passing Plumbline/state-oracle verdict or an explicitly equivalent reviewed verdict. `passed is None`, an impossible reference, a failed positive control, or missing final-state evidence is not a pass. Replay the source episode/read-only records to verify the journal, linked artifacts and final state before emitting a sample. Optional live sandbox re-execution is a separate user-run check, never part of ordinary replay.

For every assistant tool call:

- Re-run the actual Toolsmith parser/validator on the normalized call and its source schema. A schema-valid wrong tool remains a semantic issue and is handled by the verdict, not relabeled a syntax success.
- Re-derive the Bulkhead decision from the recorded policy, arguments, taint and grant. A DENY/ASK may be included only when that expected permission behavior is part of a passing trajectory and `handler_called` is false. An effect contradicting the decision is `policy_mismatch`.
- Require `repair_attempts == 0`, no model error code, and no malformed call chain. Recovery through an unrelated valid trajectory is not silently called an unrepaired original.
- Public datasets have no Bulkhead task policy by default. Verify their schema and reference/gold behavior instead; record `policy_check: not_applicable`, never invent an ALLOW verdict.

## Exact training template and loss-mask invariants

The canonical source is the part 1 HF `tokenizer_config.json` template. A `TemplateIdentity` records its raw bytes/hash, the derived training template/hash, tokenizer and special-token/EOS identities, TRL/Transformers commits, and a `render_parity_sha256` over the golden cases. The GGUF or prequantized repository cannot replace it.

`rendering.build_training_template` invokes the pinned TRL `get_training_chat_template` in the isolated environment and records whether it returned a stored patch or `None`. If TRL has no stored patch for this unmarked Instruct-2507 template, the local fallback is a versioned `qwen3_instruct_2507_assistant_v1` template that inserts `{% generation %}` around each complete assistant turn, including its `<|im_end|>`, without changing any other Jinja. If that transformation cannot be proven exact, stop with `mask_mapping_unavailable`; never fall back to full-sequence loss. The derived template may add only mask metadata; for every accepted conversation, rendering it without assistant-mask mode must produce exactly the same bytes as `ChatPromptRenderer` with the source template. Any altered history, empty think block, tool instruction, whitespace or stop token is `template_mismatch`.

`masks.build_labels` uses `apply_chat_template(..., tokenize=True, return_dict=True, return_assistant_tokens_mask=True)` plus independent `render_with_token_spans` evidence. It returns `input_ids`, `labels`, assistant spans and `status`. Invariants:

- System/user/tool tokens, tool outputs, reasoning and padding are `-100`; assistant prose, native tool-call markup/arguments and the assistant turn-end token retain their token IDs.
- Every accepted row has at least one trained token and at least one trained turn-end token. `is_chat_template_stop_token_trained` must be true; TRL's EOS supplement is recorded, not used to excuse an incorrect mask.
- No new special tokens are added and vocabulary size is unchanged. Tool observations are never trained even when they contain text that looks like an assistant instruction.
- Intermediate prefix/token disagreement returns `mask_mapping_unavailable`; it is never repaired by guessing character offsets. Empty masks are `masked_empty` and stop the training data build.
- `input_ids`, labels, raw prompt and token IDs remain on local SSD/Drive only when needed for training. Reports contain hashes, counts and bounded token visualizations from explicitly public fixtures, not private corpus text.

The M2 live parity check selects 200 random eligible episodes with a recorded seed before looking at their outputs. It requires zero prompt-byte differences, exact token/label agreement, and a public-fixture HTML mask visualization. A CPU fake proves plumbing only; only the real pinned tokenizer can satisfy M2.

## Resource, packing-boundary, and replay requirements

Harvesting and rendering use part 1's bounded shared CPU pool and RAM-bounded prefetch, with per-item byte ceilings and required-before-prefetch order. Tokenization may overlap independent source verification and Drive restores. Model calls are not needed in this part; any later semantic check must lease the same model-slot semaphore as every other purpose. I/O and blob verification use bounded threads and local SSD, and Drive lag cannot stall ready CPU work.

The serving identity continues to enforce `total_context = per_slot_context * total_slots`. Impossible required configurations are `did_not_fit`; `pinned` and `work_conserving` remain separate cohorts. Record model-ready slot occupancy, allocated-CPU utilization during CPU-ready windows, ready-but-idle, queue/slot/migration/Drive-lag and whole-phase wall time. The 95% median occupancy and 85% allocated-CPU figures are tuning targets only, never outcomes to manufacture.

Rendering never reduces the 16K/32K serving per-slot context. The later 8,192-token training ceiling is enforced on complete canonical samples after exact tokenization: oversized rows become `over_context` with actual/required counts. They are not truncated, split mid-turn, or allowed to change evaluation coverage. Position-ID-safe BFD packing is prepared in part 3 only after this part's labels are proven; no sample can cross an attention boundary.

Normalization artifacts have their own versioned JSONL manifests and hash-linked source ledgers. Safe-point corpus checkpoints record the source prefix, accepted/reject counts and blob catalog revisions; local fsync precedes asynchronous Drive copies and durability requires size/SHA verification. Re-opening a changed template, normalizer, policy, source hash or holdout refuses resume. Ordinary replay re-derives every canonical row, reject and mask from retained records and read-only blobs; it starts no trainer/server, makes no network or model call, spawns no process, writes no persistent memory, and repeats no tool or Drive effect. With Whetstone disabled all existing journals and serving prompts remain unchanged.

## Notebook cells owned by this part

1. Add `whetstone-harvest-gate` after `whetstone-contract-gate`: real golden journal normalization, verdict/schema/policy verification, shaped-blob replay and reject taxonomy.
2. Add `whetstone-renderer-gate` and `whetstone-mask-visualizer`: public-fixture render/label checks and bounded HTML. The visualizer never serializes a private corpus.
3. Add live `whetstone-template-parity` after the part 1 tokenizer probe and before teacher/training cells: real pinned-tokenizer zero-diff check on the declared 200 episodes, with no model generation required.
4. Add `whetstone-harvest-smoke`: bounded local/approved Drive sources, actual accepted/reject counts and full no-effect replay. This is unscored data-pipeline evidence, not M3's target or a model-quality result.
5. Extend `tests/test_notebook_08.py` for real gates, fake tokenizer failures, secret handling and cell order. Shared cells remain byte-identical.

## Ordered implementation tasks

1. Implement source discovery, canonical sample/reject records, message-chain normalization and placeholder/secret screening.
2. Implement verdict/schema/policy/repair verification and read-only Tidemark observation reconstruction.
3. Implement TRL training-template derivation, render parity, independent span/mask checks and stop-token invariants.
4. Implement the bounded public mask visualizer and strict manifests/replay.
5. Add CPU harvest/renderer gates and the live 200-episode parity/smoke drivers.
6. Extend notebook/tests, run final-tree verification and publish only through the implementation-phase procedure.

## Tests

- **Unit:** canonical JSON, complete message chains, stable placeholders, every reject code, passing/None verdicts, repaired and invalid calls, expected DENY/ASK, and public `policy_check: not_applicable`.
- **Integration:** real golden episodes, secured approvals, shaped observations, source/record hash links, strict accepted/reject ledgers, and complete no-effect source replay.
- **Renderer/mask:** byte-identical source/training renders, exact `input_ids`/`labels`, no user/tool/reasoning loss, trained turn end, unchanged vocabulary, ambiguous spans and empty-mask failures.
- **Replay/security:** read-only blobs, tampered catalog/payload/policy/verdict detection at exact fields, no process/model/network/memory/tool/training side effect, and no secret/private text in reports or HTML.
- **Evaluation:** deterministic 200-row selection for live use, CPU fixtures never counted toward M2's real-tokenizer zero-diff acceptance, and no accepted own-episode target asserted before harvest.
- **Notebook/runtime:** ordered cells, canonical shared sources, no unimplemented imports, AST/no outputs, fake-backed failure states, bounded pools/prefetch and real CPU gates.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_whetstone_harvest.py tests/test_whetstone_normalize.py \
  tests/test_whetstone_verify.py tests/test_whetstone_rendering.py tests/test_whetstone_masks.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

## Required live verification (user-run only)

After part 2's remote-verified pre-GPU Handoff, on fresh T4 and L4 sessions as applicable:

1. Run from the top with secret-name-only authentication and part 1's verified M0 records. Confirm no server remains active before large CPU tokenization work; reuse bounded pools and local SSD.
2. Review `whetstone-harvest-gate` and `whetstone-harvest-smoke`: source/verdict/policy/blob links, accepted count, every reject category and the strict repaired-call rule. The 1–3k own-episode figure is a target, not a quota to fill with weak rows.
3. Run `whetstone-template-parity` with the pinned real tokenizer. Require exactly zero prompt-byte diffs on the selected 200 episodes, exact assistant labels and trained turn-end tokens. Inspect the public mask HTML manually.
4. Check that no evaluation episode, held-out family, repaired prefix, hidden reasoning, secret, absolute host detail or tool-observation loss entered the corpus. Investigate `unavailable:shaped_observation` instead of truncating raw output.
5. Verify over-ceiling rows are `over_context`, required evaluation tasks remain covered, and no trainer/packing process starts before part 3's boundary checks.
6. Restore from Drive on a fresh kernel and re-derive identical canonical rows/rejects with no external effects. Drain/hash-check mirrors and retain `ws2-harvest-<gpu>` and `ws2-renderer-<gpu>` manifests, source/reject ledgers, template/mask hashes, parity evidence and public visualization.

## Acceptance criteria

- Every accepted own-episode has a passing independent verdict, valid unrepaired calls, consistent policy evidence and complete canonical messages; every rejection has a stable reason.
- Training and serving prompt bytes match exactly, assistant-only labels include turn end and exclude every other token class, and the real 200-episode check has zero diffs.
- Shaped observations and blobs are restored read-only; over-context and missing evidence fail closed without affecting evaluation coverage.
- CPU/replay/security/notebook checks pass, legacy behavior remains unchanged, and the implementation/pre-GPU Handoff are pushed and remote-verified before independent review. Part 3 need not wait for it.

## Pitfalls and explicit non-goals

- Do not train on raw hidden reasoning, repaired prefixes, invalid calls, tool observations or newly added special tokens; do not use full-sequence loss to bypass a mask failure.
- Do not use the prequantized template in place of the canonical source, guess spans from character offsets, or regard a healthy loss value as evidence of correct masking.
- No teacher generation, public dataset mixing, near-duplicate scoring, training, export, benchmark score, GRPO or DPO belongs to this part.
- No raw private corpus, generated token shard, model weight, SQLite DB, blob, notebook output or credential is committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes on `main`, pulling only clean with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/private prompts/memory/credentials. Never use broad add, destructive reset/clean, force push, automatic history resolution, retry loops or embedded tokens.
4. Review the staged diff and `git diff --cached --check`; commit `Whetstone: implement part 2 verified traces and template masking` and record its SHA.
5. Update `Whetstone/Handoff.md` before GPU review with `pushed_acceptance_pending`, base/implementation/previous-Handoff SHAs, branch/remote/UTC, delivered paths/interfaces/invariants/schema versions, exact CPU commands/counts/skips/compile/diff results and pending T4/L4 evidence.
6. Include ordered cells, model/template/training-environment/capacity/scheduler settings, secret-name-only setup/resume/Drive/cleanup, user checklist, run IDs/artifacts to retain, durable paths and restore commands, limitations/skips/dirty paths/exclusions, and part 3's exact first test/cell and acceptance gate.
7. Commit only the Handoff as `Whetstone: hand off part 2 for GPU acceptance`; push both with `git push origin main`; require `git ls-remote origin refs/heads/main` to equal the local Handoff SHA. Stop on failure without force, automatic rebase/merge or retries.
8. Part 3 may begin immediately after remote verification. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, evidence-verification workflow, agent-owned GPU fix cycle or separate post-GPU status.
