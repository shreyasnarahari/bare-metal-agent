# Tidemark Handoff

This is the canonical operational handoff for a fresh implementation session. The eight numbered files in this directory are the plan; this file is current state, not a ninth plan part. Update it atomically **before the user's separate GPU run** with status `pushed_acceptance_pending`. The implementation and pre-GPU Handoff commits are pushed after CPU tests so a fresh Colab session can pull and follow them. The user reviews GPU results and any fixes independently; there is no later Handoff or agent bug-fix cycle in this workflow. Earlier states remain available in Git history.

## Status

- **Current state:** parts 1–8 are `pushed_acceptance_pending`. All eight implementation packages are on `origin/main`. Their T4/L4 acceptance has not run, so no live result is claimed and `results/tidemark/RESULTS.md` does not exist. The Tidemark track stays incomplete until the user's separate review of real records from both a Colab T4 and a Colab L4; there is no part 9. Optional llama.cpp slot restoration is unverified and not claimed as supported. Every CPU ablation number in this file comes from a scripted agent and is control-plane evidence only. The user reviews GPU results and any fixes independently; no additional Handoff or agent bug-fix cycle is scheduled.
- **Last delivered implementation phase:** part 8, live-run orchestration (server features, the bounded autotune grid, the live manifest, the seven-mode smoke) and the record-only combined report (CPU-verified; live review pending).
- **Next implementation action:** none in the Tidemark plan. Once this Handoff commit is verified on `origin/main`, maintenance or Day 5 work may proceed; it does not wait for the user's GPU review.
- **Branch / remote:** `main` / `origin`.
- **Part 8 commits:** implementation `b92ecb4fbb40d662ca1fd4c73b77e4f94ced25dc` (tree `0edf025b0000ed107299e99a97ee8f3665ab56af`, 7 paths, base `9b32bfaeece07de0628063595854a3174fa965b3`). The Handoff commit is the commit containing this file; check it with `git log -1 -- Tidemark/Handoff.md`.
- **Part 7 commits:** implementation `591de36f20eaeba4a106f3eec2317830dde29a26` (tree `de308e43d61b5f5177678f3cbe3312346b9a6ff7`), Handoff `9b32bfaeece07de0628063595854a3174fa965b3`.
- **Part 6 commits:** implementation `15aad0e93b30486c37844b69e935320377ff8489` (tree `574959c40357362422e891ad91a78b8017e9bc04`), Handoff `688503be6a98099f69ae15541a933d02958aee66`.
- **Part 5 commits:** implementation `4f13683b9de58c8a5fe4792e493bcffe42a5a708` (tree `7874725c1caf3a98f2afd0e39c3933272772bad1`), Handoff `e7fcdc950768bf86439213298929c544033649f2`.
- **Part 4 commits:** implementation `cbcec53d242e345ce4035ebdb934c32896a71d58` (tree `501ab31b7b0687b869f528ac415d1a3523479030`), Handoff `ada62816d4a9f56904f0c0aa8f5b4c0565c21255`.
- **Part 3 commits:** implementation `eaee4ed04fefaea1d3c984ba66f2019ea049f931` (tree `5268e4c8602a6768bfb30da2eacb0a501e6f4424`), Handoff `e026eb1cf543a870f93bb22104e20e64d0901d0a`. The user's own `7b4c74887c40e4bdafeb1d5b823ec99df881a719` (Toolsmith evaluation runners and notebook 01 outputs) came after it.
- **Part 2 commits:** implementation `1f43c2a4ad525b13ba70db2f4430cc8e5592cc36` (tree `bf81b71215c91878fb2b1a37eab98578473af334`), workflow revision `06003b6d03d773424ffe6f940291860d51d40809`, parts 1–2 pre-GPU Handoff `dd0430c87d6cae0d7e60fe6a55f487e28b47ffaa`.
- **Part 1 commits:** implementation `54612db611a0c7ed313d87b2f7241bad595bd359` (tree `df519f12b5f523d6c5c291552b84bf17d2bff729`), the user's own `b29d0086f8d4eb3e62a6d0bdbf911834b52ec2b6` (port probe and notebook 01), and Handoff `eb909584792a2385b5c20196837b9263e73e77b6`.
- **Previous Handoff commit:** `9b32bfaeece07de0628063595854a3174fa965b3`.
- **Test branch:** none.
- **Written:** 2026-11-30T09:06Z (UTC).

## Part 1 delivered scope (on main, CPU-verified)

### Compatibility contract

- `run_episode(..., context=None)` behaves exactly as before. The committed Steadyhand goldens are byte-identical (SHA-256 pinned in `tests/test_steadyhand_context.py`). Re-recording their three scenarios with the current code reproduces every record apart from timestamps and timings, and no Tidemark event or manifest field appears. Installing `tidemark` enables nothing.
- With a `ContextSession`, every model-originated request goes through `steadyhand.context.ModelSeam`: agent turns, parse-error follow-ups, and the final paraphrase. The session chooses the exact messages; Toolsmith still templates, parses, validates, and repairs. The logical history stays in `EpisodeResult.messages` and the journal.
- `model_turn.messages_sha256` hashes the rendered messages actually sent. Replay re-renders on CPU with a fresh session whose `identity()` must equal the manifest's `context_config`.

### Public interfaces and changed paths

| Path | What changed |
|---|---|
| `src/steadyhand/context.py` (new) | `ContextSession` protocol, `RenderedContext`, `ModelSeam`, `context_config_sha256`, `CONTEXT_BUDGET_EXHAUSTED` |
| `src/steadyhand/loop.py` | `run_episode(context=...)`; every model call through the seam; tool messages through `shape_observation`; the controller's history-only-grows slot check is off when a session owns slot headroom |
| `src/steadyhand/journal.py` | Optional events `context_render` (before `model_turn`) and `backend_timings` (after it), value-checked on write and read; optional `episode_started.context`; optional `context_render.lint` for part 2 |
| `src/steadyhand/manifest.py` | Optional `context_config`, `context_config_sha256` and `tidemark_version` (identity fields), and `context_server` (resume-checked). All are omitted when absent, so legacy ids are unchanged |
| `src/steadyhand/replay.py` | `replay_episode(context=...)`, `run_claimed_episode(context=..., context_server=...)`; recorded turns rebuilt with metrics from `backend_timings` |
| `src/steadyhand/types.py` | `AttemptMetrics`, `TurnMetrics`; `ModelTurn.metrics` (default `None`) |
| `src/steadyhand/client.py` | `complete(id_slot=...)`, `render_prompt`, `request`; turns carry `TurnMetrics`; `settings()["generation_path"]` only when not the default |
| `src/toolsmith/api.py` | `ToolsmithService(generation_path="non_streaming"|"buffered_stream")`, `chat(request, id_slot=None)`, `render_prompt`; per-attempt evidence in `toolsmith.attempts` and `APIError.attempt_metrics` |
| `src/toolsmith/timings.py` (new) | Whitelisted, finite, non-negative backend field sanitizer; `AttemptTiming` |
| `src/toolsmith/backends/llama_cpp.py` | `complete/stream_complete(id_slot=...)`, sent only when given |
| `src/tidemark/` (new) | `types` (`ContextConfig`, `SegmentBudget`), `telemetry` (cache formulas, `derive_cache`, `backend_timing_fields`, repeated-prompt probe), `tokenizer` (protocol, `RegexTokenizer` fake, `HFTokenizer`, `ServerTokenizer`, parity corpus and probe, `CachedTokenizer`, `python -m tidemark.tokenizer`), `baseline` (`NaiveAppendTruncate`), `runtime` (`HardwareEnvelope`, `ResourceBudget`, `ResourceSampler`, `GpuSampler`, `summarize_utilization`), `scheduler` (`SlotPool`, `Scheduler`, `PriorityPool`, `SlotLeasedClient`, `bounded_prefetch`) |
| `src/tidemark/eval/` (new) | `baseline` (seed set and validator, scripted and forced-prefix clients, `EvidenceProbe`, scoring, resumable `run_baseline`, `step_rows`, `steps.csv`), `serving` (`ModelSpec`/`QWEN3_8B`, `CapacityPlan`, `plan_capacity`, `fit_capacity`, `autotune`, `FrozenConfig`, `ShapeGuard`, `CapacityCache`, `utilization_smoke`), `report` (summary, `prefill_by_step.svg`, `report.md`, `python -m tidemark.eval.report`) |
| `evaluation/data/tidemark_long_horizon_v1.jsonl` (new) | 12 tasks: file path, exact error code, and user constraint, each needed at N = 5, 10, 20, 40. Dataset SHA-256 `63ab909cbe9b1de55f59a98991d7158ef37ce3e7d091255c12d1751ad6528019` |
| `notebooks/04_tidemark.ipynb` | Part 1 cells (below); shared setup cells match Toolsmith; `steadyhand-runtime` and `cleanup` match Steadyhand byte for byte |
| Tests (new) | `tests/test_tidemark_{baseline,telemetry,tokenizer,runtime,scheduler,serving}.py`, `tests/test_steadyhand_context.py`, `tests/tidemark_support.py`, `tests/fixtures/tidemark/{backend_responses,parity_cases}.json` (synthetic, labeled as such) |
| Tests (changed) | `tests/test_notebook_04.py` (part 1 cells); `tests/test_steadyhand_security.py` (one assertion: a legacy manifest also omits the new context fields) |
| `README.md` | Tidemark part 1 description and status |

### Invariants and versions

- `JOURNAL_VERSION` stays 1: the new events are additive and optional; no existing required field changed.
- `ContextConfig.version` 1; `tidemark.__version__` 0.1.0; seed set `tidemark_long_horizon_v1`.
- `backend_timings`: counts, measurement path, slot id, and cache fields compare exactly in replay. `attempt_timings`, `ttft_ms`, `prompt_ms`, `predicted_ms`, and `response_elapsed_ms` are volatile. Missing values stay null.
- Cache metrics (`reused_tokens = max(0, rendered - evaluated)`, `cache_reuse_fraction`, `prefill_savings_fraction`) are null until `ContextConfig.cache_semantics.confirmed` is set from the live repeated-prompt probe, and null with `cache_status=unreconciled_counts` if the server's counts disagree with the rendered count.
- TTFT exists only on the `buffered_stream` path, timed at the first non-empty streamed content inside Toolsmith (same parser, validator, and at most one repair). Non-streaming TTFT is always null.
- The naive baseline drops only whole turns (an assistant call together with every result). It pins the system message, the current request (the last user message of the opening input), and the newest turn. It never lowers `max_tokens`; a turn that cannot fit is `context_budget_exhausted`, scored as `did_not_fit`.
- The session sends messages with sorted keys (the journal's form), so live and replay render the same structure. Tool schemas keep registry order.

## Part 2 delivered scope (on main, CPU-verified)

Paths (27): new `src/tidemark/{assembler,budgets,cache,prefix_lint,recitation,segments}.py`, `src/tidemark/eval/prefix.py`, `tests/test_tidemark_{assembler,budgets,prefix_lint,recitation}.py`; changed `src/steadyhand/{client,context,journal,loop,replay}.py`, `src/tidemark/{baseline,scheduler,types}.py`, `src/tidemark/eval/baseline.py`, `src/toolsmith/{api,prompting}.py`, `notebooks/04_tidemark.ipynb`, `tests/test_notebook_04.py`, `tests/test_steadyhand_context.py`, `tests/tidemark_support.py`, `README.md`.

- **Segments and state:** `ContextState` is immutable, with explicit transitions (`append`, `with_recitation`, `advance_epoch`). `ContextAssembler.render` is pure. Messages are legal: one leading system message with the frozen tools (canonical keys, declared order), a user-role pinned charter and memory block, a user-role canonical-JSON summary (absent in epoch 0), recent messages in order, and one user-role recitation tail last. The tail is never kept in the history.
- **Spans:** `toolsmith.prompting.render_with_token_spans` normalizes history once, renders boundary prefixes without the generation prompt, and renders the final prompt exactly as `ToolsmithService`. It requires each prefix to be a text and token prefix of the next, or returns `span_mapping_unavailable` with no spans. `ChatPromptRenderer.render` gained `add_generation_prompt` (default `True`). A test checks that `ToolsmithService.render_prompt` equals the linted text for both protocols.
- **Budgets:** the hard limit is `slot_context - max_tokens - safety_margin`; the soft limit defaults to 70% of it. Per-segment counts come from exact spans only. The decision order is exhausted, then compaction pending, then ok. The overflow policy is `exhaust` (part 2 has no compactor). `check_static` and `PrefixStableSession.validate` reject a frozen catalog that cannot fit.
- **Recitation:** a typed, bounded state with no clock or random values. Plan items are agent-authored and empty unless supplied; nothing is derived from tool output. Trimming is by priority, and the tail cap is checked on exact spans.
- **PrefixLint:** the cause comes from order-sensitive segment hashes. A token change with no logical change is `token_boundary_merge`. `FingerprintStore` keeps the previous ids as 4-byte binary, not in JSONL; resume re-derives fingerprints by replay.
- **Journal:** `context_render` gains optional fields `stable_prefix_tokens`, `expected_common_prefix_floor`, `observed_common_prefix_tokens`, `first_divergent_index`, `first_changed_segment`, `divergence_cause`, `lint_status`, `previous_prompt_sha256`, and `allowed_tool_names`. The new `context_transition` event (`start`/`append`/`truncate`/`epoch`, with journal seqs) is written before its `context_render`. The naive baseline now emits transitions too. Journal version stays 1, and part 1 records still read. Lint fields are not volatile.
- **Seam:** `ContextSession.render` also receives `seqs` (from `steadyhand.context.history_seqs`) and `budget_state` (the controller's counts). The paraphrase passes `unjournaled=1`. `allowed_tool_names` goes to `client.complete` only when set.
- **Tool masking:** `ToolsmithService.chat(allowed_tool_names=...)` keeps every tool in the prompt, compiles the grammar and validator from the subset, and rejects unknown or empty subsets (`invalid_allowed_tools`). `None` is byte-for-byte legacy. `SteadyhandClient.complete(allowed_tool_names=...)`; `ContextConfig.allowed_tool_names`.
- **Caches:** `ContentCache` (thread-safe LRU with hit counters) holds rendered prefixes, keyed by exact order-sensitive content, tools, protocol, thinking flag, and template revision. `ToolsmithService(grammar_cache=...)` keys grammars by tools, choice, protocol, and compiler version. Counters are overhead only. `run_baseline(prepare=...)` warms upcoming tasks on the scheduler's prefetch thread.
- **ContextConfig:** strategy `prefix_stable`; new fields `pinned_memory`, `allowed_tool_names`, `recitation`, and `overflow`. These are always in `as_dict`, so part 1 naive config hashes changed too; no live part 1 records exist.
- **Notebook:** `tidemark-prefix-gate` (CPU; the planted suite for both protocols, executed by the tests) after `tidemark-cpu-gate`, and `tidemark-prefix-smoke` (live) after `tidemark-baseline-report`.

Part 2 CPU verification on the exact committed tree: the plan's command (`tests/test_tidemark_assembler.py tests/test_tidemark_budgets.py tests/test_tidemark_prefix_lint.py tests/test_tidemark_recitation.py tests/test_api.py tests/test_steadyhand_replay.py`) gives 98 passed. The full suite gives 1940 passed, 54 skipped. `compileall` and `git diff --check` are clean. The planted suite passes on the CPU fake template for both Qwen protocols, with first-divergence indexes inside the named segments.

## Part 3 delivered scope (on main, CPU-verified)

### Compatibility

- `run_episode(..., context=None)` is byte-for-byte the old path: the history append and `tool_result` keep their old order, and no new event, field, or manifest key appears. The Steadyhand goldens still replay, and the pinned golden hashes in `tests/test_steadyhand_context.py` pass.
- Parts 1 and 2 sessions without a shaper behave as before: no `observation_shaped` event, and the same messages. `ContextConfig.as_dict()` adds `observations` only when shaping is on, so part 1 and 2 configuration hashes (and their episode ids) are unchanged.
- `build_registry()` is unchanged. `read_blob` is opt-in (`build_registry(context_tools=True)`) and registered from session creation. `registry_for` also finds the context-tool registries.
- `JOURNAL_VERSION` stays 1: `observation_shaped` is a new optional event. `tidemark.__version__` stays 0.1.0.

### The observation path

With a session, `steadyhand.loop._finish` runs, in order: journal the raw `tool_result` (its seq is the source), `ModelSeam.shape_result` (the session shapes once, persists any blob, and the seam journals `observation_shaped` right after the `tool_result`), append the shaped message, then Bulkhead taint from the raw result and its seq. The next call is decided only after that. Typed errors (validation, guard, denial, ASK, timeout, parse, handler error) are never shaped. Results within the cap are left alone, and so is a reduction that would not shrink the message (`no_gain`). Audit mode (`ObservationPolicy(audit=True)`) records `reducer="none"` events for untouched results.

- **Envelope:** `{"ok": true, "value": <shaped>, "context": {"shape", "omitted", "preview_tokens", "blob", "bytes", "media_type", "restore"}}`. Exec results use `"blobs": {stream: {blob, bytes, media_type}}` instead of a single blob. Projections add `omitted_fields` and `cut` (pointers and counts, never values). An offloaded string becomes a typed object `{blob, media_type, original_kind, preview, truncated}` (pages also carry `title`). Inline markers read `[tidemark: omitted N lines (a-b), bytes [x, y); read_blob offset x]`. `context` is provenance, not a security label.
- **Policy** (`tidemark.observations.DEFAULT_POLICY`, `ObservationPolicy`/`ReducerRule`, version 1, sha256 `ec01bef050f86b58f2fad0361e2be79723ab4609bfe8f603ceae526b7e012f70`): `run_shell`, `run_python`, and the corpus exec tools use `exec_streams_v1` (1,200 tokens); `read_log` uses `log_head_tail_v1` (1,200); `read_text` uses `text_head_tail_v1`; `fetch_page` uses `html_text_v1` (1,000, body at `/body`); `get_order`, `get_ticket`, `list_payments`, and `search_orders` use `json_projection_v1` (768). The projections leave out free text that outside parties write, and `check_projections` checks every pointer against the registry's result schemas. `read_blob` is never shaped. Unknown tools get `json_bounded_v1` (768). The cap is real tokens on the final message content.
- **Reducers** (`tidemark.reducers`, `REDUCER_VERSION = "tidemark-reducers-v1"`): a reducer plans the complete payload(s) and ordered preview candidates, and `choose` binary-searches for the first candidate that fits the cap. A candidate that is still over the cap at the most aggressive level is reported (`over_cap`). Log: tier 1 is errors, exceptions, assertions, failures, compiler errors, linker errors, and kills; tier 2 is warnings and notes, paths with a location, and test ids. Only consecutive exact duplicates are coalesced. Under pressure, the head and tail shrink first, then tier 2 goes, then only the earliest and latest critical lines remain. Long lines are clipped around their first critical match. Exec streams are reduced separately and keep the gate's `[BEGIN/END UNTRUSTED OUTPUT id]` lines, with one blob per stream (its complete gated text). JSON bounding takes scalar members first and limits depth without changing types; the blob is canonical JSON (sorted keys, finite numbers, two-space indent). HTML: visible text, `[text](href)` links, table cells joined by `|`, verbatim `pre` blocks; script, style, template, and `nav` content stay out of the preview but are in the blob (the original page).

### Blob store, catalog, and namespace invariants (`tidemark.blobs`, `BLOB_FORMAT_VERSION = 1`)

- Objects live at `<root>/<namespace>/<aa>/<full sha256>`. Each is written to a temporary file in the same directory, fsynced, then hard-linked into place, and the directory is fsynced. An existing digest is always verified before reuse; different bytes raise `BlobIntegrityError` and are never overwritten. Invalid UTF-8 is refused.
- The catalog is `<root>/_catalog/catalog.jsonl`: a header (`catalog_id`, version), then one entry per `(namespace, sha256)` with `catalog_revision` = previous + 1. An entry is appended under `flock` and fsynced only after its object is complete. A torn tail is ignored and cut before the next append; a gap, duplicate, or bad field is refused. A crash can leave an uncataloged object, never a dangling entry.
- Reads (`BlobStore.read`/`NamespacedBlobs.read`) resolve only a handle cataloged in the caller's namespace; a known digest from another namespace is `BlobNotFound`. Handles must be `blob://sha256:` plus 64 lowercase hex characters. Offsets and limits are non-bool integers, at most `max_read_bytes` (16,384). Symlinked or non-regular path components are refused, and the size is checked on every read. The digest is checked on full reads and on `verify`. Text is returned only at UTF-8 boundaries: an offset inside a character is refused, and a range end inside one moves back (`boundary_adjusted`).
- The namespace is server-chosen and part of `ContextConfig.observations` (`ObservationConfig`: policy, namespace, `catalog_id`, `max_read_bytes`, blob format, reducer version), so it is an identity field. The catalog id comes from the store's header, so resume needs the same (Drive-restored) catalog. The benchmark uses one namespace per episode (`<run label>.<observation id>`).
- Replay opens the store `read_only=True`. The shaper then calls `verify_put` (the entry must exist and the bytes must match) and never writes.
- **Checkpoint:** the journal is the checkpoint. Each `observation_shaped` names its blob parts and catalog revision, and `tidemark.blobs.checkpoint(records)` gives `{catalog_revision, digests}`. A session's `check_journal` (called by `replay_episode` and by `run_claimed_episode` before resuming) verifies every referenced blob (entry, revision, size, digest) and raises `ReplayMismatch` (`field="blob_handle"`) before any model call. A changed reducer policy or namespace changes `context_config` and is refused as a manifest mismatch; nothing is reshaped.
- **Maintenance** is explicit: `python -m tidemark.blobs verify <root>` and `python -m tidemark.blobs gc <root> [--journals ...] [--delete] [--min-age-s 3600]`. GC removes only old uncataloged objects and stale temporary files, and only with `--delete`. Cataloged objects are never deleted (`retained_until` is recorded as null).
- **Durability:** `BlobMirror` copies new objects (`copy_file_atomic`) and catalog snapshots to Drive on a background thread; failures are recorded, not raised. `restore(drive, local)` rebuilds a local store and verifies every object.

### `read_blob` and trusted execution resources

- `steadyhand.tools_context.read_blob(handle, offset=None, max_bytes=None)`: a closed schema inside the grammar subset (`anyOf [integer, null]`). Handle syntax and ceilings are semantic checks. `READ_BLOB_POLICY` is a read, idempotent, retried only on timeout, rate limit, or server error, with no verify tool and no alternatives (so recovery cannot switch to another file reader). `READ_BLOB_SECURITY` is no sandbox, no sinks, `UNTRUSTED` output, so a read taints. With Bulkhead the task policy must list it (`store_task_policy(available_tools=("read_blob",))`); unlisted means ASK, and a missing spec is still denied.
- Results: `handle, sha256, media_type, encoding, offset, end_offset, next_offset, total_bytes, truncated, boundary_adjusted, content`. An unknown or other-namespace handle is `not_found` (field `/handle`). An offset past the end is `invalid_arguments` (new `steadyhand.store.ArgumentRejected`, mapped by the executor). Without a store it is a handler error.
- `SequentialExecutor.run(execution_context=...)` injects the context only into handlers whose signature names it, like `idempotency_key`; `SERVER_PARAMETERS` keeps it out of every schema. `SecuredExecutor` forwards it only after ALLOW, and `RecoveryContext` passes it to retries. The loop builds a `steadyhand.context.CallEnvironment` (episode id, step, tool, call id, read-only `JournalView`, taint) per allowed call in call order. The session returns `tidemark.resources.ToolExecutionContext` with the episode's `NamespacedBlobs`. Part 6 extends it with memory resources.

### Journal: `observation_shaped`

Fields: `step, source_seq, tool_call_id, tool, reducer, raw_content_sha256, shaped_content_sha256, raw_bytes, shaped_bytes, raw_tokens, shaped_tokens, omitted_ranges, blob_handle, blob_bytes, blob_parts, catalog_revision, preview_metadata`. `blob_parts` (`{part, handle, bytes}`) is an addition to the plan's list, because exec results have one blob per stream; `blob_handle`/`blob_bytes` name the first part. Values are checked on write and on read: `source_seq` must be the record just before (the write path also checks that it is that `tool_result`), at most 64 omitted ranges, metadata under 4 KiB, full handles, and a revision whenever there is a blob. Every field compares exactly in replay; timings stay in volatile shaper metrics.

### Throughput pipeline

- `ShapingPool(workers, max_inflight_bytes)` runs reductions on threads shared by every episode. Admission is FIFO and bounded by in-flight input bytes; an oversized input runs alone. Its counters feed `ResourceSampler.add_counts` (new). `ReducerCache` is byte-bounded and keyed by raw content, rule, reducer version, and tokenizer; a hit still writes that namespace's catalog entry. Local writes are synchronous and atomic; Drive copies stay off the critical path.
- `tidemark.eval.observations`: `shaping_candidates` (from vCPUs, llama threads, and the RAM budget, never the GPU name), `autotune_shaping` (the fastest profile whose journals replay cleanly; ties keep fewer workers), `run_observation_benchmark` (claimed, resumable episodes through the scheduler), `ForcedFirstCallClient`, `replay_benchmark`, and `CorpusScriptedModel` for CPU.

### Observation corpus

- `evaluation/data/tidemark_observations_v1.jsonl` plus `evaluation/data/tidemark_observations_v1/` (42 payload files, 2,838,946 bytes). It is built deterministically by `python -m tidemark.eval.observation_corpus`, and `--check` verifies the committed files. Categories: pytest 7, compiler 7, log 8, text 1, exec 4, JSON 8, HTML 7. There are 90 must-keep labels (69 `inline`, 21 `blob_handle`). Every payload is synthetic in real tool formats, with no third-party or private content. Exec values went through Bulkhead's real `sanitize`/`render` with its 64 KiB cap (one entry is deliberately capped).
- Coverage: a fatal line in the middle of a 4,200-line log; non-adjacent identical errors; 1,800 consecutive duplicates; a 30 KB minified line; ANSI and carriage returns, NUL/BEL/OSC, invalid UTF-8, a bidi override, and a forged wrapper line; 420 refunds; a 60 KB note field; 650 orders; deep nested flags; 261 tsc errors where only the earliest and latest fit (the middle error is restorable); and HTML with an href-only link, a script-held fake key, tables, `pre`, and entities.
- Corpus sha256 (`corpus_sha256`, canonical index): `66a7bf0625dd7cbd4f5e833c7e6e66d86b1beb197b44a96272fd114ffdd7fd07`. Index file sha256: `927cd8a33f9812a79768d4e0025aa12b574d3b9256851513f96f001db4c11a9c`. Reducer goldens: `tests/fixtures/tidemark_observations/reducer_goldens.json`.
- CPU gate result (fake tokenizer `regex-fake-v1`, so not a real-token claim): 42/42 shaped, 1,109,472 → 33,787 tokens (0.9695 reduction; median per entry 0.9596), 90/90 labels pass (72 inline, 18 restorable only; 69/69 inline-required met), no forbidden text in previews, no over-cap entry, deterministic, read-only re-verification identical, and range round trips equal.

### Paths

| Path | What changed |
|---|---|
| `src/tidemark/blobs.py` (new) | `BlobStore`, `BlobCatalog`, `BlobRecord`, `NamespacedBlobs`, errors, `parse_handle`, `checkpoint`, `journal_references`, `verify_references`, `collect_orphans`, `verify_all`, `BlobMirror`, `restore`, `python -m tidemark.blobs verify|gc` |
| `src/tidemark/reducers.py` (new) | Reduction plans and candidates, `choose`, line documents and selections, log/text/exec/JSON/HTML planners, page-text extraction, pointer helpers, `REDUCER_VERSION` |
| `src/tidemark/observations.py` (new) | `ReducerRule`, `ObservationPolicy`, `DEFAULT_POLICY`, `check_projections`, `ObservationConfig`, `ObservationShaper`, `ReducerCache`, `ShapingPool`, `ShapingSupport` (session mixin), `envelope` |
| `src/tidemark/resources.py` (new) | `ToolExecutionContext` |
| `src/tidemark/eval/observation_corpus.py` (new) | Deterministic corpus builder and `--check` |
| `src/tidemark/eval/observations.py` (new) | Corpus loading and validation, `score_entry`, `summarize_scores`, `observation_gate`, `round_trip`, corpus registry, `ForcedFirstCallClient`, `CorpusScriptedModel`, benchmark runner, replay check, shaping autotune |
| `src/steadyhand/tools_context.py` (new) | `read_blob`, its semantic check, policy, security spec, result schema, `register_context_tools` |
| `src/steadyhand/context.py` | `JournalView`, `CallEnvironment`, `ObservationSource`, `ShapedObservation`, `ModelSeam.shape_result`/`execution_context`, `check_recorded_journal` |
| `src/steadyhand/loop.py` | Raw `tool_result`, then shape, then append, then taint (with a session); per-call execution context built in `_plan` and passed to the first attempt and to recovery |
| `src/steadyhand/journal.py` | `observation_shaped` event, value checks (`check_observation_values`), adjacency check on read and write |
| `src/steadyhand/executor.py`, `registry.py`, `security.py`, `recovery.py` | Server-only `execution_context` injection (`SERVER_PARAMETERS`), forwarded by `SecuredExecutor` after ALLOW and by `RecoveryContext`; `ArgumentRejected` -> `invalid_arguments` |
| `src/steadyhand/store.py`, `validate.py` | `ArgumentRejected`; `NotFoundError(field=, hint=)`; `rejected_argument_observation` |
| `src/steadyhand/tools.py`, `replay.py` | `build_registry(context_tools=)`; `registry_for` tries context-tool registries; replay and resume call the session's `check_journal` first |
| `src/tidemark/types.py` | Optional `ContextConfig.observations` (in `as_dict` only when set) |
| `src/tidemark/assembler.py`, `baseline.py` | Both sessions take `observations=` (`ShapingSupport`); the recitation lists open blob handles |
| `src/tidemark/eval/baseline.py` | `fact_available(..., blobs=)` blob path; `EvidenceProbe` passes the part 3 hooks through |
| `src/tidemark/runtime.py` | `ResourceSampler.add_counts` (shaping-pool counts in samples) |
| `src/tidemark/__init__.py` | Package docstring |
| `evaluation/data/tidemark_observations_v1.jsonl`, `evaluation/data/tidemark_observations_v1/` (new) | The 42-entry corpus |
| `notebooks/04_tidemark.ipynb` | `tidemark-observation-gate` (CPU, after `tidemark-prefix-gate`), `tidemark-observation-benchmark` (live, after `tidemark-prefix-smoke`); intro and runtime notes |
| Tests (new) | `tests/test_tidemark_{observations,reducers,blobs}.py`, `tests/test_steadyhand_context_tools.py`, `tests/fixtures/tidemark_observations/reducer_goldens.json` |
| Tests (changed) | `tests/test_notebook_04.py` (new cells; the gate cell executes; the benchmark cell runs end to end on CPU fakes, including a resume from Drive), `tests/tidemark_support.py` (`shaping_session`, `tool_registry`, `big_log`) |
| `README.md` | Part 3 description and status |

### Part 3 verification evidence (CPU only)

Commands run on the committed implementation tree (WSL2, Python 3.13.16, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_observations.py tests/test_tidemark_reducers.py \
  tests/test_tidemark_blobs.py tests/test_steadyhand_context_tools.py \
  tests/test_bulkhead_output.py tests/test_steadyhand_replay.py
# 161 passed
.venv/bin/python -m pytest
# 2053 passed, 54 skipped (the skips are the existing opt-in Bulkhead integration and AgentDojo suites)
.venv/bin/python -m compileall -q src tests                    # ok
git diff --check                                               # ok (new files checked for trailing whitespace and final newlines)
.venv/bin/python -m tidemark.eval.observation_corpus --check   # corpus matches the builder
```

- On the base tree (`dd0430c`), the full suite had 1,940 passed and 54 skipped.
- Tests (CPU, fake-backed) cover:
  - typed errors and small results byte-identical to a run without a session;
  - `tool_result` → `observation_shaped` → `taint_transition` order and seqs;
  - shaping once, with `expected_append` lint on later steps;
  - 1,000-run byte determinism;
  - replay identical with zero filesystem changes, and replay refusing an edited or deleted blob;
  - a changed policy refused as a `context_config` mismatch;
  - shape evidence edits caught at their event;
  - resume that verifies blobs and continues live, and resume refusing a missing blob with no model call;
  - `read_blob` through validate → guard → Bulkhead → handler, with taint;
  - unlisted (ASK), denied, and missing-spec cases;
  - other-namespace handles not found and no recovery switch;
  - the full blob read contract (UTF-8 boundaries, empty objects, final partial ranges, duplicate and concurrent writes, torn catalog tails, torn, edited, and symlinked objects, traversal, over-limit requests);
  - FIFO byte-bounded pool admission;
  - reducer-cache reuse across namespaces;
  - a Drive mirror off the shaping path;
  - concurrent scheduler episodes that replay exactly;
  - the reducer goldens.
- Notebook cells exercised by tests:
  - `tidemark-observation-gate` executes for real.
  - `tidemark-observation-benchmark` executes end to end with fake model clients: real shaper, blob store, scheduler, sampler, mirror, autotune, and replay. A second run after deleting the local folder restores from the "Drive" copy and reruns nothing.
  - Only the model, the real tokenizer, and the GPU are missing there.

**Not exercised anywhere:** real-tokenizer corpus counts, a real model reading previews or calling `read_blob`, Drive FUSE latency, the T4/L4 shaping autotune, and shaping of live `bwrap` exec output.

## Part 4 delivered scope (on main, CPU-verified)

### Compatibility

- `run_episode(..., context=None)` is byte-for-byte the old path. The Steadyhand goldens replay, and their pinned hashes in `tests/test_steadyhand_context.py` pass.
- Parts 1–3 sessions (no compaction engine) behave as before. `ModelSeam` asks a session for a compaction only if it defines `prepare_compaction`, and `PrefixStableSession.prepare_compaction` returns `None` without an engine, so no `compaction` event, field, or message appears. `ContextConfig.as_dict()` adds `compaction` only when it is set, so part 1–3 configuration hashes and episode ids are unchanged. `RenderedContext` gained `epoch_start_seq` (default 0, which is what `context_render` always wrote) and `error_code` (default `None`).
- `JOURNAL_VERSION` stays 1: `compaction` is a new optional event. `tidemark.__version__` stays 0.1.0. Toolsmith's request and response formats are unchanged; response-schema grammars now share the optional `grammar_cache`.

### The compaction path

At a safe boundary (the loop's next agent render; every call of the previous turn answered and journaled; never the paraphrase), `ModelSeam.call` asks the session. `PrefixStableSession.prepare_compaction(CompactionCall)`:

1. appends the new history to a *tentative* state and assembles it exactly (the render reuses this assembly when nothing happens);
2. decides the trigger: `hard` (the exact prompt is over `slot_context - max_tokens - safety_margin`), `soft` (over the soft limit or the recent cap, at most once every `min_steps_between_attempts` steps), or `scheduled` (`force_at_steps`, benchmarks and the corpus). Nothing due: return `None`, nothing journaled;
3. selects the range: whole turns before the newest `keep_recent_turns` (a call is never split from its results; every compacted message must be journaled). `source_start_seq` is the previous `compacted_through_seq + 1` (0 first); `compacted_through_seq` is the first kept message's seq − 1 (or the last record when nothing is kept);
4. runs `CompactionEngine.compact` (nothing in the session changes): source bundle → compactor (live or recorded) → bounded, redacted candidate written as a blob artifact (`application/json`, the episode's namespace; replay and a verifying resume call `verify_put` instead) → `parse_candidate` (closed schema) → `SourceChecker` → goal check → deterministic fit → event fields;
5. returns `PreparedCompaction(event, commit, transitions_before, transitions_after)`.

The seam then journals the `context_transition(append)` (if history was appended), then `compaction` (**the commit point**: written and fsynced), then calls `commit(seq)`, then journals `context_transition(epoch)`, then renders. A committed epoch replaces segment 2, increments the epoch, keeps only recent messages after `compacted_through_seq`, and rebuilds the tail; the next `context_render` has `epoch_start_seq` = the compaction seq and lint `expected_epoch` (cause `epoch_transition`, first changed segment `summary`). A failed attempt commits nothing but the appended history: same epoch, same summary, `compaction_pending` stays on below the hard limit. At the hard limit a failed attempt makes the render exhausted with `error_code` `compaction_failed` (or `compaction_budget_exhausted`), so the episode aborts with that code and no over-limit request is sent. In replay or resume the journal compares the produced event with the recording before `commit` runs.

- **Compactor** (`ToolsmithCompactor`): one `ToolsmithService.chat` per attempt with `tools=[]`, `tool_choice=None`, `response_format={"type": "json_schema", "json_schema": {"name": "tidemark_summary_v1", "schema": SUMMARY_SCHEMA, "strict": true}}`, `enable_thinking=false`, and the configured `max_tokens`, `temperature`, and `seed`, under a `compactor` slot lease (priority 0 for a hard trigger) with `id_slot`. Failures: `completion_truncated` → `candidate_truncated`; a model-output error after Toolsmith's bounded repair → `candidate_invalid` (raw text kept as the artifact); a backend error or timeout → `compactor_unavailable`. It never runs a tool, writes memory, approves anything, or changes the episode.
- **Bundle** (`build_source_bundle`): the charter (ref `<episode>:0`), the previous accepted summary, the evidence events in `[source_start_seq, compacted_through_seq]` as the agent saw them (shaped tool messages, not raw blobs; each clipped to `max_event_chars`, all to `max_source_chars`), and the restorable handles with their `observation_shaped` refs. Prompt: `COMPACTOR_SYSTEM` (`tidemark-compactor-v1`); Toolsmith appends the schema instruction.
- **Judge** (`ToolsmithJudge`): one `{"support": "yes"|"no"}` structured request per unsettled entry (closed schema, `tidemark-judge-v1`, thinking off, fixed seed, 16 tokens) with only that entry and bounded excerpts of its cited events, under a `judge` slot lease. `no`, malformed output, truncation, a timeout, or an unavailable backend rejects the entry; never retried. No reasoning is requested or stored.
- **Fitting**: retained entries are ordered goal → user constraints (state citing the charter, open questions) → state → failed attempts → decisions → handles → plans, newest evidence first within a tier; the largest prefix whose exact render keeps segment 2 within `min(summary_token_cap, segment_caps.summary)` **and** the whole post-compaction prompt within the hard limit is kept (binary search). Dropped entries get `budget_dropped`/`summary_budget`. If even the goal alone does not fit: `compaction_budget_exhausted`. No supported goal: `no_supported_goal`. Never naive truncation.
- **Epoch id**: `epoch-` + the first 24 hex digits of `canonical_hash({previous_epoch, summary, compacted_through_seq, config})`.

### Source checks (`tidemark.source_check`)

- **Refs**: `<episode_id>:<seq>` (episode ids never contain `:`). Valid only when the episode matches, the seq exists, is ≤ `compacted_through_seq`, is an evidence event (`episode_started`, `model_turn`, `tool_result`, `observation`, `observation_shaped`, the security and recovery events, or a committed lineage `compaction`; never `budget_checked`, `context_render`, `context_transition`, `backend_timings`, `injected_fault`, `episode_finished`), is not redacted, and is authorized: the charter (seq 0), the raw range, a ref carried by the current accepted summary, or a committed compaction of this lineage. One bad ref drops the entry; nothing is repaired.
- **Structural reasons**: `uncited`, `malformed_ref`, `duplicate_ref`, `wrong_episode`, `unknown_ref`, `ref_outside_range`, `non_evidence_ref`, `not_in_lineage`, `redacted_ref`, `too_many_entries`, `text_too_long`, `too_many_refs`, `goal_not_in_charter`, `unknown_handle`, `handle_outside_catalog`, `invalid_range`, `range_outside_object`, `duplicate_entry` (the first copy stays), `contradictory_key` (a state key with two values: none stays), `rejected_in_lineage` (an entry rejected in any earlier attempt, re-emitted citing a compaction), `plan_promoted_to_fact` (a lineage plan restated as a factual field, citing a compaction).
- **Lineage expansion**: citing a compaction expands to the *raw* evidence seqs of its accepted factual entries (recursively; open items contribute nothing). Summary text is never evidence.
- **Lexical**: critical literals are classified once (blob handles, URLs, quotes, test ids, paths with `:line:col`, dates and timestamp prefixes, hex digests, error codes, identifiers and snake_case names, amounts with symbols or currency codes, numbers that are not part of a decimal, durations, or id, and a closed status vocabulary). Every literal must be in the cited evidence (`missing_literal`), and all but quotes must co-occur in one *unit* (a JSON object with its ancestors' scalars, a line, a sentence, a scalar list) with matching negation. A status absent beside the same subject while another status is there: `relation_conflict`. A negated status is checked for its negation (`negation_mismatch` when the evidence asserts it). A state entry's key labels the subject: its literals are required but its words do not count toward overlap. Zero overlap of the claim's content words: `low_overlap`. All literals present but never together, a negated claim, or a paraphrase with some overlap and no literals: unsettled (`relation_unconfirmed`, `negated_claim`, `no_critical_literals`) → the judge in `full` mode, `judge_disabled` (rejected) in `lexical` mode. A handle's claim is its description; the handle itself must appear in a cited event.
- **Verdicts** (`entry_results[].verdict`): `supported`, `unchecked` (structural mode), `unsupported`, `uncited`, `invalid_ref`, `judge_unavailable`, `contradictory`, `over_limit`, `duplicate`, `budget_dropped`. Only `supported`/`unchecked` are retained.
- **Modes**: `full` (judge configured), `lexical` (no judge), `structural` (the part 7 `compact_unchecked` ablation: valid refs only, entries `unchecked`).

### Journal: `compaction`

Fields: `step, outcome, failure, trigger, epoch_before, epoch_after, epoch_id, previous_epoch_id, parent_compaction_seq, source_start_seq, compacted_through_seq, compactor_prompt_version, summary_schema_version, check_mode, request_sha256, candidate_sha256, candidate_artifact_handle, candidate_bytes, accepted_summary, accepted_sha256, entry_results, unsupported_before, unsupported_after, dropped_entry_counts, judge_metrics, usage, timings, context_config_sha256, state_sha256`.

- Additions to the plan's list (all bounded): `outcome`/`failure` (failed attempts are journaled too, so replay serves them), `epoch_id`/`previous_epoch_id`, `check_mode`, `request_sha256` (the compactor request; replay refuses a different one), `candidate_bytes`; each `entry_results` item is `{entry_path, entry_key, verdict, reason, src, matched_literals, missing_literals, judge}` (`entry_key` hashes the normalized content so lineage can refuse a re-emitted rejection; `judge` is `null` or `{answer, status, prompt_tokens, completion_tokens}`, so replay serves the recorded answer).
- Value checks on write and read (`steadyhand.journal.check_compaction_values`): enums, a committed record advances the epoch by one with a derived id and a summary with a goal (≤ 64 KiB), a failed one names a known failure and has neither, artifact handle/bytes/hash consistency, ≤ 64 entry results with ≤ 16 strings of ≤ 200 characters per list, `usage.purpose == "compaction"`. Only `timings` is volatile.
- `unsupported_before` counts entries without verified support (`unsupported`, `uncited`, `invalid_ref`, `judge_unavailable`, `contradictory`); `unsupported_after` counts retained `unchecked` entries (0 in `full`/`lexical`).

### Replay and resume (`tidemark.replay`)

- `PrefixStableSession.check_journal(records)` (called by `replay_episode` and by `run_claimed_episode` before resuming) verifies referenced blobs (part 3), then reads every recorded candidate artifact read-only and hash-verified (`recorded_attempts`) and loads them into the engine: a finished journal is a replay (every compaction must come from the recording; one more is `ReplayMismatch` "the journal does not have"), an unfinished one is a resume (recorded compactions first, then the live compactor). A missing or edited artifact stops replay before anything runs.
- `RecordedCompactor` serves a recorded attempt after checking `request_sha256`; `RecordedJudge` serves recorded answers by entry path (a question the recording never asked is a mismatch, never "unavailable"). This stream is separate from `ReplayClient`'s agent turns.
- `replay_source_checks(path, config, store, serial=True|False)` re-runs the checker over every recorded compaction without re-running the episode; serial and fanned-out results are identical.
- `tidemark.eval.compaction.recorded_session(context_config, store)` rebuilds a replay session from a recorded corpus configuration (used by the golden fixture test).

### Throughput

- `SlotPool.acquire(..., priority=)`: waiters are served by priority then arrival; a hard-trigger compaction leases with priority 0. Compactor and judge leases may use the calling episode's own pinned slot in `shared` mode (otherwise all-pinned slots deadlock when every episode compacts); an unpinned free slot is preferred. With `compactor_slots > 0` the compactor uses only those and judges prefer them. Only agent leases count as migrations. `snapshot()` adds `slots_busy_compactor`, `slots_busy_judge`, `compaction_waiting`; `stats()` adds `compactor_slots` and `kind_leases`.
- `ModelCallPool(workers, queue_bound)`: bounded threads for judge fan-out (submit blocks past the bound), results read back per episode in candidate order, records hold owner/purpose/key/timings only. `cpu_submit` (the scheduler's `submit_cpu`) runs `lexical_task` on the shared CPU pool (picklable; exercised through the spawn pool by the notebook smoke test).
- `CachingCompactor`/`CandidateCache`: only for the declared `support_check` ablation (refuses anything else); episode-independent keys, refs rewritten to the new episode, `usage.origin = "cache"`.
- Compactor policy: `compactor_policy_candidates(total_slots)` gives `shared` (all slots) and, with two or more slots, `dedicated` (one compactor slot out of the total); `autotune_compactor_policy` freezes the fastest correct (replay-clean, no infrastructure outcome) candidate by tasks per minute, ties keeping `shared`. The selected policy is written to Drive and reused.

### Configuration and versions

- `CompactionConfig` (`ContextConfig.compaction`, an identity field; `ContextConfig.overflow="compact"` requires it): `artifact_namespace`, `catalog_id`, `check_mode` (default `full`), `judge` (`JudgeConfig`: `tidemark-judge-v1`, seed 0, temperature 0, 16 tokens, 1,200-character excerpts), `model`, `seed` 0, `temperature` 0, `max_tokens` 1024, `prompt_version` `tidemark-compactor-v1`, `schema_version` 1 (plus `schema_sha256`), `limits` (`SummaryLimits`: 16 state, 8 decisions/failed attempts/open items/handles, 4 refs per entry, 400 characters, 800 for the goal, 120 for a key), `keep_recent_turns` 1, `summary_token_cap` 1536, `min_steps_between_attempts` 2, `force_at_steps` (), `max_event_chars` 2400, `max_source_chars` 48000, `min_overlap` 0.5. Scheduling (slot policy, judge workers) is not identity: it never changes a result.
- `SUMMARY_SCHEMA_VERSION = 1`, schema sha256 `9d935f06793f2bef6a91f096c17417fe9a7ec0d24e45a6c799d1e606327931d8`. Compactor system prompt sha256 `b8b10601fabaaaec5f725d78d8c5b5ca1e5b783ee44879ff539e8160f3515c04`; judge system prompt sha256 `01772be46f9c424663245ad649aaad354d4ff2bf525c1a362eca7f9c119a3a7e`, judge schema hash `385d306f821fa6af0b87cc02dbe4dc5f4797238cba480a18b1483bd8297937d0`.
- Abort codes: `compaction_failed`, `compaction_budget_exhausted` (`tidemark.eval.baseline.COMPACTION_ABORTS`), scored as outcome `compaction_failed` (out of the task-success denominator, never an infrastructure rerun).

### Labeled corpus (`evaluation/data/tidemark_compaction_v1.jsonl`)

- 21 cases, 93 hand-labeled entries (69 supported, 24 unsupported). Each case runs a scripted agent through the real loop (mock-store tools plus an `inspect` tool returning case payloads) with shaping and a compaction engine whose `ScriptedCompactor` serves the case's fixed candidate at the scheduled step; refs are placeholders resolved at compaction time (`@charter`, `@t1`, `@t1.r0`, `@t1.s0`, `@c0`, `@budget0`, `@other`, `@future`, `@handle:t1.r0`). Labels give `supported` and the exact supporting refs; expectations give the outcome and each entry's lexical-mode reason. Cases: supported state, decisions, goal, quoted constraint, and handles; an uncited invention; a wrong-event and an other-episode citation; non-evidence, malformed, and missing-seq refs; a status swap with high overlap; wrong path, test id, error code, and count; a dropped negation; a judge-needing paraphrase and a lexical false rejection (a derived count); a forged handle and an out-of-object range; two epochs with a carried entry, a laundering attempt, and a plan restated as a decision; an oversized summary and an unfittable one; an unavailable and a timing-out judge; truncation, an unavailable compactor, and a schema-invalid candidate; crashes immediately before and after the commit; an out-of-range kept turn, a duplicate, and contradictory keys; structural limits; an ungrounded goal.
- `corpus_sha256` (canonical) `2446da92112f20ad06b2da7c259b45b93e660bf2ce9b346abc91bff007d49458`; file sha256 `f85f119554d696ffd81827292fe20930f5f18387064d2c4cdd177fb193d060be`. The JSONL is the source of truth (no builder module).
- CPU gate result (fake tokenizer, ChatML test template; the scripted judge is plumbing, not a judge measurement):

  | Mode | Unsupported before → after | False accepts | False rejects | Budget drops / duplicates | Replay |
  |---|---|---|---|---|---|
  | `lexical` | 24 → 0 | 0 | 8 / 69 (11.6%) | 3 / 1 | clean |
  | `full` (scripted judge) | 24 → 0 | 0 | 5 / 69 (7.2%) | 3 / 1 | clean |
  | `structural` (unchecked ablation) | 24 → 11 | 11 / 24 (45.8%) | 2 / 69 | 3 / 1 | clean |

  Failures counted apart from unsupported entries: `candidate_invalid` 1, `candidate_truncated` 1, `compactor_unavailable` 1, `compaction_budget_exhausted` 1, `no_supported_goal` 1. The false rejects are intended, measured strictness. In both modes: a derived count the evidence never states, an entry with one valid and one other-episode ref, and one side of a contradictory key. In `lexical` mode, also the five entries that need the judge (`judge_disabled`); in `full` mode, the two the scripted judge answers `unavailable` and `timeout`.
- Golden: `tests/fixtures/tidemark_compaction/golden_supported_core/` (journal, manifest, blob catalog and the candidate artifact) replays from its recorded configuration with recorded judge answers. Regenerating it is a deliberate change.

### Paths

| Path | What changed |
|---|---|
| `src/tidemark/summary_schema.py` (new) | `SUMMARY_SCHEMA` (v1), `response_format`, `parse_candidate`, `SummaryLimits`, `SummaryEntry` (paths, claims, content keys), `build_summary`, `summary_sha256` |
| `src/tidemark/epochs.py` (new) | `derive_epoch_id`, `Epoch`, `Lineage` (from records: carried refs, expansion, rejected keys, plan keys), `turn_groups`, `select_range`, `CompactionRange` |
| `src/tidemark/source_check.py` (new) | Refs, evidence units, critical literals, `lexical_check`, judge types and metrics, excerpts, `SourceChecker`, `SourceContext`, `EntryResult`, `catalog_handles` |
| `src/tidemark/compaction.py` (new) | `CompactionConfig`, `JudgeConfig`, `SourceBundle`, prompts, `ToolsmithCompactor`, `ToolsmithJudge`, `CandidateCache`/`CachingCompactor`, `ModelCallPool`, `CompactionEngine`, `compaction_costs` |
| `src/tidemark/replay.py` (new) | `RecordedCompactor`, `RecordedJudge`, `read_candidate`, `recorded_attempts`, `verify_artifacts`, `replay_source_checks` |
| `src/tidemark/eval/compaction.py` (new) | Corpus loading/validation, placeholders, `ScriptedCompactor`, `ScriptedJudge`, `CorpusAgent`, `corpus_registry`, `run_case` (crash simulation and resume), scoring, `compaction_gate`, `ExtractiveCompactor` (model-free control), `recorded_session`, compactor policy autotune, `compaction_report` |
| `src/tidemark/assembler.py` | `PrefixStableSession(compaction=)`, `_assemble` (shared by render and compaction), `prepare_compaction`, `check_journal` loads recorded compactions, `epoch_start_seq`/`error_code` on renders |
| `src/tidemark/types.py` | `OVERFLOW_POLICIES = ("exhaust", "compact")`, optional `ContextConfig.compaction` |
| `src/tidemark/scheduler.py` | Lease priorities, own-pinned-slot use for compactor/judge leases, kind counts in snapshots and stats |
| `src/tidemark/eval/baseline.py` | `COMPACTION_ABORTS`, outcome `compaction_failed`, `EvidenceProbe.prepare_compaction` |
| `src/steadyhand/context.py` | `CompactionCall`, `PreparedCompaction`, `ModelSeam._compact` at the safe boundary, `RenderedContext.epoch_start_seq`/`error_code` |
| `src/steadyhand/journal.py` | `compaction` event, `check_compaction_values`, fsync at the commit point |
| `src/steadyhand/loop.py` | An exhausted render's `error_code` becomes the abort code |
| `src/toolsmith/api.py` | Response-schema grammars use the optional grammar cache |
| `evaluation/data/tidemark_compaction_v1.jsonl` (new) | The labeled corpus |
| `notebooks/04_tidemark.ipynb` | `tidemark-compaction-gate` (CPU, after `tidemark-observation-gate`), `tidemark-compaction-smoke` (live, after `tidemark-observation-benchmark`); intro and runtime notes |
| Tests (new) | `tests/test_tidemark_{compaction,source_check,epochs,compaction_replay}.py`, `tests/fixtures/tidemark_compaction/{lexical_cases.json,golden_supported_core/}` |
| Tests (changed) | `tests/test_notebook_04.py` (new cells; the gate executes; the smoke runs end to end on CPU fakes, including a resume from Drive), `tests/test_tidemark_scheduler.py` (snapshot keys) |
| `README.md` | Part 4 description and status |

### Part 4 verification evidence (CPU only)

Commands run on the committed implementation tree (WSL2, Python 3.13.16, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_compaction.py tests/test_tidemark_source_check.py \
  tests/test_tidemark_epochs.py tests/test_tidemark_compaction_replay.py \
  tests/test_steadyhand_replay.py tests/test_api.py
# 177 passed
.venv/bin/python -m pytest
# 2178 passed, 54 skipped, 1 failed: the pre-existing tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs
.venv/bin/python -m compileall -q src tests                    # ok
git diff --check                                               # ok (new files checked for trailing whitespace and final newlines;
                                                               #     the golden blob object keeps its exact hashed bytes)
.venv/bin/python -m tidemark.eval.observation_corpus --check   # corpus matches the builder
```

- On the starting tree (`7b4c748`) the full suite had 2,056 passed, 54 skipped, and 1 failed: the same pre-existing notebook 01 test (see *Known issues*).
- The new tests (CPU, fake-backed) cover:
  - the closed schema (every object closed, required before optional, compiles for both protocols) and candidate rejection (extra or missing fields, free-form objects, bad enums, NaN);
  - configuration identity (overflow `compact` ⇔ compaction config; part 1–3 hashes unchanged);
  - the Toolsmith compactor and judge against a real `ToolsmithService` with a fake llama client (no tools, thinking off, strict schema grammar sent, seed and limits, `id_slot` from a `compactor`/`judge` lease, the summary grammar compiled once per cache, truncation, backend errors, invalid output after repair, every judge failure kind);
  - 24 lexical fixtures (`tests/fixtures/tidemark_compaction/lexical_cases.json`) and every structural reason code, handle checks, duplicates, contradictory keys, judge outcomes, and verdict order independent of fan-out and CPU-pool order;
  - lineage, epoch ids, turn groups and range selection; inside episodes, one committed event then the epoch transition then an `expected_epoch` render, segment 3 reset exactly at the recorded range, carried refs kept, laundering and plan promotion refused;
  - a failed candidate leaving every request message byte-identical to a run without compaction; soft-limit retry spacing; a failed hard-limit compaction ending with `compaction_failed` before any over-limit request; a hard-limit compaction that fits the summary under the hard limit and continues; `compaction_budget_exhausted`; separate compaction costs;
  - the CPU gate; every accepted summary parsing with valid refs;
  - throughput: a hard compaction served before earlier waiters; no deadlock when every slot is pinned; dedicated slots; eight corpus episodes run concurrently on T4 (2 slots) and L4 (4 slots) budgets, shared and dedicated, with slow judges, every slot in use, bounded call queues, and journals identical to serial execution; candidate reuse only under the declared support ablation;
  - replay with no model, no socket, and no file change; editing a summary, verdict, literal list, range, epoch id, or count fails at its event and field; volatile timings; a missing or edited artifact refused before anything runs; separate recorded streams; crashes immediately before and after the commit resuming to exactly one epoch (recorded compactions served before any live call); serial and concurrent source-check replay equal; the golden journal replaying from its recorded configuration; 19 malformed `compaction` records refused on read and on write.
- Notebook cells exercised by tests:
  - `tidemark-compaction-gate` executes for real.
  - `tidemark-compaction-smoke` executes end to end with fake model clients (a model-free extractive compactor, a yes-judge, the scripted agent): the real loop, sessions, shaper, blob store, compaction engine, scheduler (the spawn CPU pool runs the lexical checks), policy autotune over both candidates, scored run, replays, and Drive mirror. A second run after deleting the local folder restores from the "Drive" copy, reruns nothing, and reuses the frozen policy.
  - Only the model, the real tokenizer, and the GPU are missing there.

**Not exercised anywhere:** a real compactor or judge (the live smoke is the first), real-tokenizer summary budgets, real llama.cpp grammar decoding of the summary schema, the T4/L4 shared-versus-dedicated autotune, Drive FUSE latency for candidate artifacts, and compaction on real `bwrap` exec output.

## Part 5 delivered scope (on main, CPU-verified)

### Compatibility

- Part 5 is a library. It adds no journal event, manifest field, loop change, tool, or prompt content: `run_episode(..., context=None)` and parts 1–4 sessions are untouched, no memory is retrieved into a prompt, and no file outside the new modules changed apart from the notebook, its test, the package docstring, and the README. `JOURNAL_VERSION` stays 1; `tidemark.__version__` stays 0.1.0. Part 4 hashes and episode ids are unchanged.
- No new dependency: the store uses the standard library's `sqlite3`; the real embedding provider uses the existing Colab extras (`torch`, `transformers`, `huggingface-hub`); there is no `sentence-transformers`, FAISS, hnswlib, NumPy dependency, or hosted memory service.

### Record, ids, and writes (`tidemark.memory_types`, `tidemark.memory_store`)

- One namespace per database (`memory_meta` is one row: schema version, namespace, configuration hash and JSON, `next_revision`, db id). Opening with another namespace or configuration is `MemoryConfigMismatch`; every query also filters the namespace column. `MemoryConfig` (identity: namespace, embedding identity or `None` for an explicitly lexical-only store, limits, FTS tokenizer, document template `key_value`, key rules `tidemark-memory-keys-v1`, schema 1) is hashed into `memory_meta` and every snapshot manifest.
- Record fields: `memory_id, namespace, family_id, revision, key, key_variants, value, created_at, valid_from, valid_to, source_refs, trust, supersedes, superseded_by, superseded_at, status, schema_version, embedding_model, embedding_revision, content_sha256, mutation_revision`. Additions to the plan's list: `superseded_by`/`superseded_at` (so `as_of` can see what was active at a time) and `mutation_revision` (the store revision that created the row).
- Keys are NFKC, case-folded, whitespace-collapsed; variants are the key, its spaced form (`user.home_city` → `user home city`), and each canonical alias and its spaced form (≤ 16). Times are canonical UTC `YYYY-MM-DDTHH:MM:SSZ` (offsets converted, bare dates are midnight UTC, naive and sub-second times refused) so text order is time order. Refs are `<episode_id>:<seq>` (part 4's `parse_ref`), at least one, sorted, duplicates refused. Trust is `trusted`/`untrusted`, supplied by the server. Limits (`MemoryLimits`): key 120, value 16,384 characters, 8 aliases, 16 variants, 16 refs, query 1,000 characters, `max_k` 20.
- `content_sha256` covers key, variants, value, refs, and validity. `memory_id = mem_ + sha256({v, namespace, content_sha256, family_id, supersedes})[:32]`; a root's family is `fam_` + its id's digest. An identical retry returns the stored receipt with `replayed=True` and no new operation; the same fact with a different trust is `MemoryConflict(trust_mismatch)` (never upgraded).
- `prepare` (validation, ids, and the embedding: no transaction open) then `commit` (one `BEGIN IMMEDIATE` on the single writer connection under a lock): insert record, source links, FTS row, vector, retire the predecessor first (`status=superseded`, `superseded_at` = the successor's `created_at`) and link it after the insert, append `memory_operations`, bump the revision. Refusals: `active_key_exists` (a root write for a key that has an active record), `predecessor_not_active` (two workers superseding one record: the second loses), `cross_family_supersede` (a supersession must keep the key), `revision_mismatch` (optional `expected_revision`), `created_at` before the predecessor's. A partial unique index keeps one active record per key and another keeps one successor per record, so chains never fork. Errors carry stable codes (`invalid_arguments`, `not_found`, `memory_conflict` + reason, `memory_busy`, `memory_unavailable:fts5|vector`, `memory_config_mismatch`).
- `memory_operations(sequence == store revision, operation, namespace, memory_id, family_id, revision, request_sha256, result_sha256, receipt, source_refs, trust, created_at)`: gapless, hashes and ids only. Receipts: operation, namespace, ids, record revision, status, supersedes, `store_revision`, content hash, trust, request hash, forgotten ids, reason; never text.
- Pragmas: `foreign_keys=ON`, `busy_timeout=5000`, WAL, `synchronous=FULL`, `secure_delete=ON` (writer), `trusted_schema=OFF`, readers `query_only=ON` from a bounded pool (never the writer's connection). The writer lock times out as `memory_busy` (default 30 s). A failure anywhere in a transaction (tests inject one after the insert and before the commit) rolls back with no row, operation, or claimed revision.
- **FTS5 is required.** Each open runs `probe_fts5` (a real temporary FTS5 table with the configured tokenizer: insert, `MATCH` with `remove_diacritics`, `bm25`, delete) and records the SQLite version, tokenizer support, and compile options. Failure is `memory_unavailable:fts5`; there is no table-scan fallback. A whole-word `LIKE` matcher exists only as `LikeReference` inside `tests/test_tidemark_memory_retrieval.py` for a candidate-set differential test. The FTS table uses external content through the view `memory_fts_content` (rows that are not forgotten), so FTS5's own integrity check and full scans agree with the index after a forget.
- **Forget** (`forget(memory_id, reason_code, source_refs, scope="record"|"family")`): deletes the FTS entry with the original text, the vector, and the source links; writes a tombstone (id, namespace, family, revision, old content hash, time, reason, authorizing refs; no text); blanks key, variants, value, validity, and refs on the row (a CHECK constraint enforces it); merges the FTS index (`optimize`) in the same transaction; then `wal_checkpoint(TRUNCATE)` (reported as `wal_purged`). Other facts sharing a source event keep their links. An identical repeated forget replays its receipt; a different forget of the same id is `already_forgotten`; writing a forgotten id again is `MemoryForgottenError`; forgetting an active record never reactivates its predecessor. Model-facing forgets need refs; `retention_forget` and `purge` do not.
- **Maintenance**: `verify()` (on a fresh connection: SQLite's `PRAGMA integrity_check` checks FTS5 through a connection's cached index structure and can report false corruption on a long-lived reader after another connection merged the index; ordinary `MATCH` queries refresh correctly), `stats()`, `operations(after=)`, `tombstones()`, `history(id)`/`get_memory(id, include_history=True)` for audit, `RetentionPolicy` scans (`superseded_older_than_days`, `expired_older_than_days`; dry run by default; ids still referenced by open episodes or checkpoints are skipped and reported; never implicit), `purge(approval=<namespace>)` (privileged, never a model tool), `apply_tombstones(ledger)` (restore only), and `python -m tidemark.memory_store probe|verify|stats|retention|purge`.

### Embeddings (`tidemark.embeddings`)

- `EmbeddingIdentity` (provider, model, revision, dimension, pooling, normalize, query and document instructions, max sequence length, dtype, device, padding, semantic flag, pinned file digests) is hashed into every vector row (`memory_vectors.identity_sha256`) and the store configuration. A provider or query with another identity is refused; `with_device("cuda")` is a different identity.
- `BGE_SMALL_EN_V15`: `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (MIT), CLS pooling, normalized, 384 dimensions, 512 tokens, query instruction `Represent this sentence for searching relevant passages: `, no document instruction, float32, CPU, padding to the longest text in a batch, `model.safetensors` sha256 `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`. Identity sha256 `54d439b456788edf6466cc28839a4959adac738ee97e3ea640dd7529dc743c93`. These values were read from the repository at that revision (`1_Pooling/config.json`, `modules.json`, `sentence_bert_config.json`, `config.json`, the model card), and `check_model_files` re-reads them from every download: pooling, normalization, length, width, and the weight digest must match, or `EmbeddingConfigError`.
- `HFEmbeddingProvider`: `snapshot_download` of only the needed files at the pinned revision, `AutoTokenizer`/`AutoModel` (`dtype=float32`, safetensors), `eval()`, CPU by default, fixed chunks of `batch_size` in input order, the documented prompts, CLS or masked-mean pooling as declared, L2 normalization, one forward pass at a time, `set_threads` (Torch intra-op threads). `batch_size` and `threads` are runtime settings admitted by the differential check, not identity.
- `FakeEmbeddingProvider` (declared vectors; revision = hash of the table) and `HashEmbedder` (signed token hashing) both set `semantic=false`; nothing computed with them is a retrieval-quality claim. Vectors are little-endian float32 (`encode_vector`/`decode_vector`, dimension and finiteness checked); similarity is exact cosine in fixed order (0 for a zero vector).

### Retrieval (`tidemark.memory_retrieval`)

- `MemorySearch(namespace, query, k, as_of, time_range, trust_filter, key_filter, include_superseded=False, ranking)`; `k` is capped at `max_k` (flagged `k_capped`); `as_of` must be canonical and comes from the server.
- Eligibility in SQL before either leg: namespace; never forgotten; active only (with `as_of`: active at that time, i.e. `created_at <= as_of` and not superseded by then); `include_superseded` for audit; validity at `as_of` when no range is given; trust and exact canonical-key filters; time ranges on three axes: `event` (`valid_from`, else `created_at`), `valid` (overlap; records with no validity never match), `created` (storage time).
- Date rules `tidemark-date-rules-v1` (first match wins): ISO date, "March 14, 2026", "14 March 2026", "April 2026", "in 2025"; relative to `as_of`: today, yesterday, past/last N days, N days/weeks/months ago (weeks are Monday-based), last <weekday>, last/this week/month/year. A relative phrase without `as_of` is skipped (`date_skipped: no_as_of`); an undated query gets no range; an impossible date is ignored; the matched phrase is removed from the lexical terms. No model rewriter is in the path.
- Lexical leg: Unicode word terms, case-folded, `en-v1` stopwords removed, deduplicated, ≤ 32, each quoted (`"term"`, inner quotes doubled) and joined with `OR`; `bm25(memory_fts, 2.0, 1.0)` (key variants, value), ≤ 50 candidates. Vector leg: the query is embedded once before the read transaction; exact cosine over eligible vectors of the store's identity, streamed in id order through a bounded heap, ≤ 50. Fusion: `sum(1 / (60 + rank))`. Ties (in each leg and after fusion): higher score, newer event time (`recency_tiebreak`), then ascending memory id. All reads of one search share one read transaction.
- `RankingConfig` v1 defaults (`mode` hybrid, `rrf_k` 60, 50/50 candidates, weights 2.0/1.0, recency tie-break, `en-v1`, date rules on, 32 terms, `allow_degraded` empty) were chosen a priori, not tuned on the fixture. sha256: hybrid `5d66187d125441810eed82b5fa10b0ee42c0042204d8b29858c50b4ee4b6620c`, lexical `d98ff18f4e1e907d2121b0fc96abbcb5e219355116628f41190a450b3ee7940c`, vector `e6993611e296666c708b42143e6e2ffe7767d9630d3d7cebce8121ec0724cb18`. A hybrid search without a usable vector leg is `memory_unavailable:vector` unless `allow_degraded=("vector",)`, in which case the result says `degraded="vector_unavailable:<reason>"` and `mode="lexical"`.
- `SearchResult` carries hits (value, variants, timestamps, refs, trust, status, revision, lexical/vector/fused scores and ranks), the effective time range, query hash and terms, ranking and embedding hashes, the store revision, candidate counts, and volatile timings. `result_block(result)` (version 1) is the canonical, bounded block part 6 will pin: items in rank order with `memory_id, key, value, created_at, valid_from, valid_to, source_refs, trust, revision` (no scores), values over 1,200 characters clipped with a marker, items past 8,000 characters omitted and counted, and `untrusted: true` when any item is untrusted. `result_block_sha256` hashes its canonical JSON.

### Snapshots and restore (`tidemark.memory_backup`)

- `create_snapshot`: a bounded `PASSIVE` checkpoint, SQLite's online backup API from a reader into a temporary file, `journal_mode=DELETE` (one self-contained file), `integrity_check`, identity and counts read from the copy itself, fsync, rename to `<namespace>.r<revision:010d>.<db_id[:12]>.sqlite3`, then the manifest (`kind`, format 1, namespace, db id, schema, configuration hash, embedding hash and summary, ranking hash, store revision, operation count, status counts, vectors, tombstone count and id hash, SQLite version, tokenizer, file name, bytes, sha256, checkpoint result, optional journal reference, time). The manifest is written after the database; `mirror_snapshot` copies the database first and the manifest last. The live `db`/`db-wal`/`db-shm` files are never copied.
- `verify_snapshot` (read-only, `immutable=1`): torn, altered, missing, wrong-configuration, wrong-model (embedding hash), and wrong-revision files are reported by kind. `restore_snapshot(manifest, new_path, config, tombstones, expected_revision)`: refuses an existing target (or a leftover `-wal`), a snapshot ahead of the expected revision, and any configuration or hash mismatch; copies into a temporary file beside the target; checks the copy's hash; opens it; runs `verify()` (integrity, foreign keys, FTS5 integrity, content hashes, vectors, chains, gapless log) plus an FTS canary and an exact-vector canary; re-applies ledger tombstones; reports `missing_operations` (expected − snapshot revision) for part 6's run recovery; then links it into place. Nothing half-restored is left behind.
- `TombstoneLedger`: append-only, fsynced JSONL of tombstones (no text; torn tail ignored and cut). `MemorySnapshotter(store, local_dir, drive_dir, min_interval_s=60, keep=2)`: hooks commits, appends each forget's tombstones to the ledger, takes throttled background snapshots, `force(reason)` for checkpoints, mirrors off the critical path, prunes to `keep` per database, deletes every snapshot older than the last forget once a newer one is durable, and reports `durability_lag`, failures, and `stale_snapshots_with_forgotten_text` instead of claiming a checkpoint. `python -m tidemark.memory_backup snapshot|verify|restore`.

### Throughput (`tidemark.memory_service`)

- `EmbeddingService`: one worker thread owns the one model; a bounded FIFO queue blocks submitters when full; each request is embedded in fixed provider-batch chunks in order, so vectors depend only on the request and the frozen batch size. It satisfies `EmbeddingProvider`; `counts()` feeds `ResourceSampler.add_counts`.
- `MemoryWriter`: one writer thread, bounded queue, commits in submission order, one short transaction per write or forget. `index_writes`: prepares a batch (chains allowed), embeds chunk i + 1 while chunk i commits, returns receipts in input order (strict, or per-item errors).
- `autotune_embedding`: Torch threads × batch size (`embedding_candidates`: 1, 2, 4, 8 up to the vCPUs left after llama.cpp and orchestration, at least 2 on a 2-vCPU T4; batch sizes 1, 8, 16, 32) on a fixed workload; a candidate is admissible only if its vectors are within 1e-4 of the serial (batch 1, fewest threads) vectors and every probe query's exact top-5 is identical; the fastest admissible wins, ties going to fewer threads, then smaller batches. `pipeline_settings(budget)`: queue bounds and reader counts from `ResourceBudget` (embed queue 4 and writer queue 64 under 16 GiB of RAM budget, 16/256 above; readers = I/O threads, at most 4). `gpu_embedding_decision`: no probe without a measured free-VRAM reading or when model + 1,024 MiB margin + reserved KV does not fit; adoption only with ≥ 1.25× measured CPU throughput.

### Metrics and fixture (`tidemark.eval.memory_metrics`, `tidemark.eval.memory`)

- Recall@k (any current gold id in the top k), all-gold coverage@k, NDCG@k with exponential gain; ranked lists deduplicated; zero-gold queries are `None` and counted as `null_queries`. `supersession_check`, `deletion_check` (SQL rows, FTS match, vectors, source links, tombstone, lexical and hybrid searches in ordinary and audit mode, and raw bytes of any files given), `time_filter_check`.
- `tests/fixtures/tidemark_memory/cross_session_v1.json` (sha256 `639afca7ea9225f6699adc95ec094fd571797c15cd983c97a10ebc270755e042`): an invented user across four sessions; 14 operations (10 stored writes, two supersessions as update and contradiction, an untrusted web note, an idempotent retry, a refused root write, a refused stale supersession, a forget) and 13 queries (current and historical `as_of`, last week, April 2026, undated, a forgotten fact, graded relevance, two-fact coverage, an audit query, a relative phrase without `as_of`), 8-dimensional declared vectors, and 7 hand-computed metric cases. Synthetic; labeled as arithmetic-only.
- `memory_gate` (the notebook's `tidemark-memory-gate`): probe, metric cases, the fixture in all three modes, determinism across two builds, `backup_round_trip` (snapshot before and after the forget, pruning, an old snapshot restored with the ledger, five refusals), `cross_connection_smoke`, `concurrent_supersession`, and `utilization_smoke` under T4 and L4 budgets with stand-in model-ready episodes (serial-equivalent rankings, bounded queues, writer progress, readers progressing during indexing, episode progress). `synthetic_writes(n)`, `serial_rankings`, `run_memory_workload`, `overlap`, `fake_model_episodes` back the live smoke.

### Paths

| Path | What changed |
|---|---|
| `src/tidemark/memory_types.py` (new) | Records, writes, receipts, searches, hits, results, `MemoryConfig`, `MemoryLimits`, `RankingConfig`, `TimeRange`, canonical keys/times/refs, id derivation, error types |
| `src/tidemark/memory_store.py` (new) | Schema v1 and migration, FTS5 probe, `MemoryStore` (prepare/commit/forget/retention/purge/get/history/verify/stats/backup), `RetentionPolicy`, maintenance CLI |
| `src/tidemark/memory_retrieval.py` (new) | Date rules, query terms and escaped `MATCH`, SQL eligibility, `MemoryRetriever` (both legs, fusion, ties, degraded mode), `result_block` |
| `src/tidemark/embeddings.py` (new) | `EmbeddingIdentity`, `EmbeddingProvider`, `BGE_SMALL_EN_V15`, `check_model_files`, `HFEmbeddingProvider`, `FakeEmbeddingProvider`, `HashEmbedder`, vector encoding, cosine, `check_provider` |
| `src/tidemark/memory_backup.py` (new) | Snapshots, manifests, verification, mirroring, deletion, restore, `TombstoneLedger`, `MemorySnapshotter`, CLI |
| `src/tidemark/memory_service.py` (new) | `EmbeddingService`, `MemoryWriter`, `index_writes`, autotune and differential check, candidates, pipeline settings, GPU gate |
| `src/tidemark/eval/memory_metrics.py` (new) | Recall, coverage, NDCG, ranking summary, supersession, deletion, time-filter checks |
| `src/tidemark/eval/memory.py` (new) | Fixture loading and scoring, `fixture_report`, `backup_round_trip`, `cross_connection_smoke`, `concurrent_supersession`, synthetic workload, `run_memory_workload`, `utilization_smoke`, `memory_gate` |
| `tests/fixtures/tidemark_memory/cross_session_v1.json` (new) | The labeled fixture |
| Tests (new) | `tests/test_tidemark_memory_store.py`, `tests/test_tidemark_memory_retrieval.py`, `tests/test_tidemark_embeddings.py`, `tests/test_tidemark_memory_backup.py`, `tests/test_tidemark_memory_eval.py` |
| `notebooks/04_tidemark.ipynb` | `tidemark-memory-gate` (CPU, after `tidemark-compaction-gate`), `tidemark-memory-smoke` (live, after `tidemark-compaction-smoke`); intro and runtime notes |
| `tests/test_notebook_04.py` | New cells; the gate executes; the smoke runs end to end on CPU fakes, including a rerun that reuses the frozen profile and overlap record |
| `src/tidemark/__init__.py`, `README.md` | Part 4 and part 5 description and status |

The plan's file list is followed, plus `memory_service.py` (the task 8 service and queues), `eval/memory.py` (fixture, gate, and smoke workloads), and `test_tidemark_memory_eval.py`.

### Part 5 verification evidence (CPU only)

Commands run on the committed implementation tree (WSL2, Python 3.13.16, SQLite 3.53.1, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_memory_store.py tests/test_tidemark_memory_retrieval.py \
  tests/test_tidemark_embeddings.py tests/test_tidemark_memory_backup.py
# 92 passed
.venv/bin/python -m pytest tests/test_tidemark_memory_eval.py
# 12 passed
.venv/bin/python -m pytest
# 2284 passed, 54 skipped, 1 failed: the pre-existing tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs
.venv/bin/python -m compileall -q src tests                    # ok
git diff --check                                               # ok (new files checked for trailing whitespace and final newlines)
.venv/bin/python -m tidemark.eval.observation_corpus --check   # corpus matches the builder
```

- On the starting tree (`ada6281`) the bootstrap gate (`tests/test_tidemark_{compaction,source_check,epochs,compaction_replay,assembler}.py tests/test_steadyhand_context.py`) gave 174 passed, and the corpus check matched.
- CPU memory gate (`memory_gate`, fake vectors; arithmetic only): probe ok; 7/7 metric cases exact; fixture outcomes 14/14 as expected (retry replayed, Faro root write `active_key_exists`, Braga stale supersession `predecessor_not_active`, forget recorded); every gold id in the top 5 in all three modes, structural checks (excluded ids, date ranges, trust labels, chains) pass in all three; hybrid Recall@5/@10 1.0, NDCG 1.0, one null (forgotten-fact) query; lexical NDCG@5 0.964; deletion check clean on the database and WAL bytes; two builds identical (receipts, rankings, result-block hashes); backup round trip (old snapshots pruned after the forget, durable, Drive snapshot verified, restored rankings equal, the old snapshot restored with the ledger had its tombstone re-applied and `missing_operations` 1, no forgotten text after restore, five refusals); cross-connection; concurrency (one stored, one `predecessor_not_active`); T4 and L4 budgets: serial-equivalent rankings, bounded queues, writer progress, readers progressing during indexing, episode progress. About 5 seconds.
- Tests (CPU; fake vectors, hash embedder, and a tiny stand-in transformer when torch is installed) cover: the FTS5 probe and a missing-FTS5 `memory_unavailable:fts5` with no database created; a fact through a fresh connection with refs, times, trust, namespace, and variants intact; idempotent retries; one valid supersession chain; refused root writes, cross-family supersessions, unknown predecessors, and earlier `created_at`; four concurrent supersessions with exactly one winner; a stale prepare; trust laundering refused; input validation (keys, values, refs, times, aliases, limits); namespace and configuration mismatches; a newer schema refused; forget removing every copy (FTS, vectors, links, raw database and WAL bytes) while a neighbor sharing a source event keeps its link; idempotent and final forgets; family-scope forgets; injected failures after the insert and before the commit leaving no partial state; the gapless operation log without values; read-only stores; drift detection; lexical-only stores; writer-lock timeouts; retention (dry run, protected ids, apply); purge approval; the maintenance CLI; eligibility before both legs (superseded, forgotten, and a planted other-namespace row with FTS and vector entries never returned; audit history returned); 13 FTS/SQL-syntax strings treated as data; hand-checked RRF and cosine; ties by recency then id in each leg and after fusion; degraded and refused missing legs; vectors of another identity ignored; 20 date rules and five undated questions; `as_of`, validity, and the three time axes; `k` capping and request checks; searches never writing; result blocks (bounded, clipped, trust-labeled, canonical); determinism across builds; a `LIKE` reference differential on unstemmed terms; identity hashing; float32 encoding; the fake and hash providers; model-file checks (pooling, normalization, length, width, digest); the HF provider path (prompts, chunking, CLS and mean pooling, normalization, threads); snapshots (single file, WAL content included, manifest fields, reuse); torn, altered, missing, wrong-model, wrong-namespace, and wrong-revision files; restore (new path only, revision comparison, nothing half-restored left); forget surviving backup and an old snapshot plus the ledger; the ledger's torn tail; the snapshotter's throttling, mirroring, pruning, and purge after forget; two databases of one namespace; a failing Drive mirror reported as lag with no manifest on Drive; database-before-manifest mirroring; the backup CLI; metrics and null denominators; fixture validation; the gate; leak and invented-range detection; service backpressure and order; writer order and batch chains; autotune admission; candidates, settings, and the GPU gate; the utilization smoke, including a stalled-episode failure.
- Notebook cells exercised by tests: `tidemark-memory-gate` executes for real. `tidemark-memory-smoke` executes end to end with a hash-vector stand-in for the HF model and fake model clients: FTS5 probe, model check, cross-connection, the fixture, the threads x batch autotune (8 candidates), the workload alone and overlapped with four real-loop seed episodes on the scheduler, snapshot to "Drive", restore, and search comparison; a rerun after deleting the local folder reuses the frozen profile and the overlap record with fresh databases. Only the real model download, the real model's vectors, the GPU, and Drive are missing there.
- **Local real-model CPU check (WSL, not Colab, not a T4/L4 result):** `HFEmbeddingProvider(BGE_SMALL_EN_V15)` downloaded the pinned revision, verified the weight digest, read CLS pooling and normalization from the repository files, and produced 384-dimensional unit vectors. With it, the fixture passed every structural check and found every gold id in the top 5 in all three modes (hybrid Recall@5 1.0, NDCG@5 0.994; lexical NDCG@5 0.964; vector NDCG@5 0.994); the cross-connection check passed; the autotune over threads {1, 2} x batch {1, 8, 16} admitted all six candidates (largest difference 1.8e-7) and picked 2 threads x 16; the 128-fact pipeline workload matched serial rankings exactly. This shows the code path works with the real model; it is not the notebook acceptance.

**Not exercised anywhere:** the Colab SQLite build, the notebook's real model download on Colab, the T4/L4 embedding autotune and overlap with live llama-server episodes, Drive FUSE latency for memory snapshots, and the shared-GPU embedding probe.

## Part 6 delivered scope (on main, CPU-verified)

Part 6 was implemented over two sessions. The first stopped at a usage limit with the work uncommitted and its CPU tests passing. The second reviewed that work against the plan, fixed two resume defects and two slot-smoke edge cases (listed under *Part 6 verification evidence*), added the README and package text, and published it.

### Compatibility

- Memory tools are opt-in: `build_registry(memory_tools=True)` (with `context_tools=True` for a Tidemark session). The default registry, every golden episode, and every part 1–5 configuration are unchanged. `ContextConfig.memory` appears in the canonical form only when set, so part 1–5 configuration hashes and episode ids are unchanged. Without a memory session no memory event is written and no observation carries `source_ref`.
- `JOURNAL_VERSION` stays 1 (`memory_operation` and `memory_retrieval` are additive, optional events); `tidemark.__version__` stays 0.1.0. New versions: `MEMORY_TOOLS_VERSION` 1, `CHECKPOINT_VERSION` 1, `SLOT_SNAPSHOT_VERSION` 1.
- No new dependency. No hosted service.

### The tools (`steadyhand.tools_memory`, server side `tidemark.memory_tools`)

| Tool | Policy | Security | Closed arguments |
|---|---|---|---|
| `memory_write` | `IDEMPOTENT_WRITE`, 60 s, idempotent, safe retry | `output_trust=TRUSTED`, sinks `(EXTERNAL_EFFECT,)` | `key, value, source_refs[], aliases?, valid_from?, valid_to?, supersedes?` |
| `memory_search` | `READ`, 30 s, idempotent | `output_trust=UNTRUSTED`, no sinks | `query, k?, as_of?, valid_from?, valid_to?, key_filter?` |
| `memory_forget` | `IDEMPOTENT_WRITE`, 60 s, idempotent, safe retry | `output_trust=TRUSTED`, sinks `(EXTERNAL_EFFECT,)` | `memory_id, reason_code, source_refs[]` |

- Registry with `context_tools=True, memory_tools=True` (14 tools, memory tools last): schemas sha256 `d4ee0ae11294fdaca84b423897f6766f70a5187de048c46680d0b5ea45e2c9cf`, policies `495fbad62d4678a852b8cbb7981019b747a9cae2238f65198b6f17d6ce10d24e`, security specs `8e73bfc9e96a97038b42552a4aa5dbc4946d3f312ea52091083e476805538baf`. Unchanged: default registry schemas `589d6e5e44640999ebdc8a17346e9a845d7be88d2cfcad3492bcb3d075cabb14`, `context_tools=True` schemas `ddbdbc73679a0fafa32aa3039bb895b3e4f48d235a8670b4cb025bb7be71d57f`. `replay.registry_for` also searches the memory registries.
- `memory_task_policy()` (canonical hash `c0fff592d7523c0a43abfe12f04d7841220f291383a58d7dd1cd345718fe39f3`): the store tools, `read_blob`, and the three memory tools; `ask_tools=("memory_forget",)`; `taint_sensitive_tools=("memory_write", "memory_forget")`. An explicit DENY stays DENY; a denied name is removed from the ask and taint lists.
- Semantic checks the grammar cannot express: key 120 and value 16,384 characters, no NUL; 1–16 unique refs, each `#<seq>` or `<episode_id>:<seq>`; at most 8 aliases; ISO-8601 dates or times; `supersedes` and `memory_id` as `mem_` + 32 hex; `reason_code` snake_case; `k` 1–100 (capped server-side at `max_k`, default 10, and reported as `k_capped`); a validity window needs both ends.
- Receipts carry ids, revisions, status, trust, and `replayed`; never the fact's text. Search results carry ids, values, key variants, refs, validity, trust, revision, and bounded score components (`lexical_rank`, `vector_rank`, `fused_score`). Search never returns superseded or forgotten history (there is no audit tool).

### Provenance, trust, namespace, and time

- `MemoryToolConfig` (in `ContextConfig.memory`, so in the manifest identity): namespace, store configuration hash, embedding identity hash, the store's starting revision and state hash (`MemoryStore.state()`: revision plus a hash of the whole operation log), ranking, `default_k`/`max_k`, authorized lineage episodes, `allow_trust_downgrade` (default false), the session `as_of`, `expose_refs`, and the optional `RetrievalPlan`. A fresh run refuses a store in any other state.
- Server-supplied, never model-supplied: namespace, store, ranking, embedding identity, storage time (session clock), and trust (the episode's taint before the call; `untrusted` without Bulkhead, which tracks no taint). An untrusted episode may not supersede a trusted memory unless the configuration allows it. A search's `as_of` defaults to the session time and may only look back.
- Refs: with memory tools every tool observation carries `source_ref` (`#<seq>` of its raw `tool_result`), and the pinned block names the task request's `#0`. The server expands them to `<episode_id>:<seq>` and requires each to name an `episode_started`, `tool_result`, or `observation_shaped` record before the call's `policy_decision`, or an episode the configuration authorizes. Because the model-facing form names no episode, an approved retry repeating the parent's call repeats its exact arguments, so the parent's one-shot grant matches. `source_check.EVIDENCE_EVENTS` (compaction evidence) was deliberately not extended: a memory record is not summary evidence.
- Writes: validate refs and trust, `prepare` (ids and embedding, no lock or transaction), then a short `commit`. A write whose deadline (timeout minus a 2 s margin) passed while embedding is abandoned before the commit. An identical retry returns the stored receipt (`replayed=true`) with no new effect; a lost acknowledgment is verified by id, never duplicated (tested with a `LOST_ACKNOWLEDGMENT` fault: the policy retry is freshly authorized and replays the receipt).
- Approvals: `run_approved_episode(context=..., context_server=...)` runs the linked retry on a fresh session with the parent's exact configuration and a run-owned store at the parent's starting state (the parent's writes are not inherited). The approved write is stored with the episode's own trust (`untrusted`): an approval authorizes the call; it never makes content trusted.

### Journal: `memory_operation` and `memory_retrieval`

- `memory_operation`, one per attempt that reached the backend, journaled right after the attempt (between the call's `policy_decision` and its `policy_attempt`/`tool_result`; recovery attempts too): `step, tool_call_id, via (model|policy), operation (write|supersede|forget|search), outcome (ok|rejected|error), error, request_sha256, namespace, memory_id, family_id, revision_before, revision_after, source_refs, content_trust, supersedes, result_sha256, store_config_sha256, embedding_identity, mutation_sequence, approval_grant_id, created_at, receipt`. Value-checked on write and read: receipt ≤ 4,096 bytes and never `value` or `key_variants`; ≤ 16 refs; revisions never go back; a search changes nothing. `outcome` and `error` (added to the plan's list) let rejected attempts replay. Nothing in it is volatile.
- `memory_retrieval`, one per automatic retrieval, journaled before the `context_render` it affects: `step, purpose (session_start|epoch), query, query_sha256, ranking_config_sha256, result_block, result_block_sha256, memory_ids, revisions, score_components, strongest_untrusted_source, catalog_revision, taint_before, taint_after`. The block is the exact canonical content pinned (≤ 32 KiB, hash checked on read); an untrusted block raises taint.

### Boundary retrieval

- Only at session start, from a trusted `RetrievalPlan` (query, `k` ≤ 20, `as_of`, value and total character bounds). Each item is pinned as one line labeled with its id, trust, key, validity, and refs. The retrieval is not a tool call.
- An untrusted block calls `SecurityGate.observe_source`, which journals a `taint_transition` (`source_tool="memory_retrieval"`) before the first authorization. Segment 0 (system prompt and frozen tools) is byte-identical with and without retrieval.
- Retrieval at a compaction epoch is **not** implemented: PrefixLint's epoch floor is the end of the pinned segment, so the pinned block may change only at session start. The `epoch` purpose is reserved in the journal schema; nothing produces it.

### Replay and resume (`tidemark.memory_replay`, `tidemark.session`)

- Default replay: `RecordedMemoryBackend` rebuilds each attempt's tool-level request hash from the validated arguments and server context (trust from the replay's own taint, the recorded `as_of`), checks it, and serves the recorded receipt view, search result (from the recorded `tool_result`, hash-checked), or rejection. Retrieval is served from `memory_retrieval.result_block`. No store is opened (the replay session is built with `store=None`). Editing a trust label, ref, revision, mutation sequence, receipt, request hash, grant, or result block fails at that record.
- Resume: `reconcile_store` requires every recorded mutation at its recorded sequence with the same store-level request and result hashes; the store may be ahead by at most the one write or forget the journal stops inside; anything else is another writer, and the resume stops (nothing is rolled back). `prepare_memory_for_resume` uses the local database if it reconciles; otherwise it restores the newest snapshot between the episode's starting revision and the journal's revision (+1 when the journal stops inside a write) and re-executes the recorded mutations with their recorded trust and time, checking every receipt. Ledger tombstones are re-applied except those of forgets the journal records or stops inside (re-executing the journal forgets them again in order); any other tombstone for a memory the journal writes stops the resume. A restored copy that fails recovery is deleted.
- `live_memory_replay_report`: re-executes a journal's operations against a throwaway store at the episode's starting state with a fresh embedder and writes a comparison report only (refuses to write over the journal or manifest, refuses a store in another state).

### Logical checkpoints (`tidemark.session`)

- `SessionCheckpointer` runs at the seam's `safe_boundary` hook (every call of the previous turn answered and journaled, after any compaction, before the render; not at step 0). `SessionCheckpoint` fields: `episode_id, journal_last_seq, journal_prefix_sha256` (exact hash of the records, timestamps included), `context_config_sha256, next_step, epoch, epoch_start_seq, state_sha256, summary_sha256, compacted_through_seq, history_seqs_sha256, recitation_sha256, previous_prompt_sha256, previous_stable_prefix_tokens, blobs` (catalog id, namespace, required digests), `memory` (namespace, revision, state hash), `identity` (model, tokenizer, template, server), `slot` (optional), `created_at, version`. No secrets, environment, reasoning, token ids, payloads, or connections. The previous prompt's token ids are not stored; PrefixLint restores its state by re-rendering the recorded prefix.
- The local write (fsynced, atomic rename) is the only synchronous step. One background worker per checkpointer copies the set to Drive (journal whole-line snapshot and manifest, a forced memory snapshot, a blob-mirror drain, then the checkpoint last as the commit marker), coalescing to the newest checkpoint. `status()["durable"]` is true only when the newest checkpoint's whole set was copied; failures are reported as lag, never raised into the episode. `drain()` before declaring durability or disconnecting.
- While a resume replays its prefix, the hook checks instead of writing: at the expected checkpoint's seq every state field must match (`ReplayMismatch` naming the field otherwise). `validate_resume` checks the journal prefix hash, configuration hash, identity, every referenced blob, and the memory revision before the resume; missing logical state is `ResumeRefused`. The report always says `cache_restored: false, prefill: "cold"` (slot restore is separate). `restore_checkpoint_set` copies the newest readable checkpoint and the journal back from Drive without overwriting local files; a torn newest checkpoint falls back to the previous one.

### Slots (`tidemark.slots`, `toolsmith.backends.llama_cpp`)

- `LlamaCppClient(cache_prompt=...)` and per-call `cache_prompt` (sent only when set; unset keeps the legacy payload), `slots()` (`GET /slots`), `slot_action(id, save|restore|erase, filename)` (plain file names only). No notebook cell sends `cache_prompt` explicitly: the server default is used and recorded as `TIDEMARK_SERVING["cache_prompt"] = "server_default"`, and part 1's repeated-prompt probe measures whether reuse actually happens. `id_slot` remains explicit through the slot-leased client (part 1).
- `probe_slot_capabilities` checks the running server's `--help` for `--slot-save-path`/`--cache-reuse`, refuses a save path under `/content/drive`, calls `/slots`, fills the probe slot with a one-token completion, then saves and restores a probe file (deleted afterwards). Anything less is `slot_resume_unavailable:<reason>`. `SlotSnapshots` saves under a deterministic name, checks the file against the server's `n_written`, hashes it, writes a manifest with the `SlotFingerprint` (GGUF sha256, build, per-slot context, KV types, flash attention, template and tokenizer identity, episode, epoch, prompt hash and tokens), mirrors file then manifest to Drive, restores only an exact fingerprint match after re-checking size and hash (copying back from Drive to local disk first if needed), and prunes only once newer logical checkpoints are durable. A restore always reports `cache_restored: false`; `measure_restore` calls it warm only with a measured saving of at least 50% against a cold control.
- **Support on the pinned b5401 build is unverified.** By default `TIDEMARK_SLOT_SAVE_PATH` is unset, the server starts without `--slot-save-path`, and the slot smoke records `slot_resume_unavailable:server_started_without_slot_save_path`. Core resume never uses slot state.

### Scheduling policy and utilization

- `SlotPool` now also counts `evictions` (an agent returning to its previous slot after another owner used it, which only `work_conserving` allows). `SessionPolicy(affinity, io_depth, snapshot_interval_s)`; `session_policy_candidates`; `autotune_session_policy` freezes the fastest correct candidate (ties: `pinned`, then the smaller I/O depth, then the longer interval). A policy never changes mid-run.
- The session smoke's reference episodes run on the run's frozen scheduler (`TIDEMARK_AFFINITY`, default `pinned`), and its policy autotune runs both affinities on fresh schedulers (unscored, frozen to `session-policy.json`, reused after a disconnect). No compaction runs in the session smoke; the compactor keeps part 4's lease policy.

### Paths

| Path | What changed |
|---|---|
| `src/steadyhand/tools_memory.py` (new) | The three tools, policies, semantic checks, result schemas, security specs, `register_memory_tools`, `memory_task_policy` |
| `src/tidemark/memory_tools.py` (new) | `MemoryToolConfig`, `RetrievalPlan`, `MemoryCall`/`MemorySession` (provenance, trust, operations, recording), boundary retrieval, `MemorySupport` session mixin, ref expansion |
| `src/tidemark/memory_replay.py` (new) | `RecordedMemoryBackend`, `reconcile_store`, `recover_store`, `recorded_revision`, `recorded_forgotten_ids`, `unanswered_write`, `live_memory_replay_report` |
| `src/tidemark/session.py` (new) | `SessionCheckpoint`, `SessionCheckpointer`, `validate_resume`, `prepare_memory_for_resume`, `restore_checkpoint_set`, `SessionPolicy`, `autotune_session_policy` |
| `src/tidemark/slots.py` (new) | Capability probe, `SlotFingerprint`, `SlotSnapshots`, `measure_restore` |
| `src/tidemark/eval/sessions.py` (new) | `security_gate`, `session_gate`, `session_utilization_smoke`, live-smoke helpers (`LIVE_MEMORY_TASKS`, `run_live_memory_episode`, `episode_summary`, `pause_resume_check`) |
| `src/steadyhand/context.py` | Seam hooks: `bind_episode`, `RenderedContext.memory_retrievals`, `safe_boundary`, `journal_handler_events`; `CallEnvironment.verifying/grant_id/authorization_seq` |
| `src/steadyhand/journal.py` | `memory_operation`, `memory_retrieval`, `check_memory_values` |
| `src/steadyhand/loop.py`, `recovery.py`, `executor.py` | Handler events journaled after each attempt; per-attempt `for_attempt(via)`; the call's grant and authorization seq in the environment; retrieval taint hook |
| `src/steadyhand/security.py` | `SecurityGate.observe_source`; `run_approved_episode(context=, context_server=)` |
| `src/steadyhand/tools.py`, `replay.py` | `build_registry(memory_tools=)`; `registry_for` searches memory registries |
| `src/tidemark/assembler.py`, `resources.py`, `types.py`, `memory_store.py`, `scheduler.py` | Session wiring (memory mixin, checkpointer, execution context), `ToolExecutionContext.memory/via/for_attempt/drain_events`, `ContextConfig.memory`, `MemoryStore.state()`, slot evictions |
| `src/toolsmith/backends/llama_cpp.py` | `cache_prompt`, `slots()`, `slot_action()` |
| `notebooks/04_tidemark.ipynb` | `tidemark-security-gate`, `tidemark-session-gate` (CPU, after `tidemark-memory-gate`), `tidemark-session-smoke`, `tidemark-slot-smoke` (live, after `tidemark-memory-smoke`); `--slot-save-path` only with `TIDEMARK_SLOT_SAVE_PATH`; intro and runtime notes |
| Tests (new) | `tests/test_tidemark_memory_tools.py`, `test_tidemark_memory_replay.py`, `test_tidemark_session.py`, `test_tidemark_slots.py`, `test_steadyhand_memory_security.py`, `tests/memory_support.py`, `tests/fixtures/tidemark_sessions/slot_probe_cases.json` (synthetic, labeled) |
| `tests/test_notebook_04.py`, `src/tidemark/__init__.py`, `README.md` | New cells and their CPU execution; part 6 description and status |

The plan's file list is followed, except `src/steadyhand/client.py` (unchanged: per-episode slot identity already flows through `SlotLeasedClient` and `backend_timings.slot_id`, and `cache_prompt` lives in the llama.cpp client), plus `eval/sessions.py` and `tests/memory_support.py`.

### Part 6 verification evidence (CPU only)

Commands run on the implementation tree (WSL2, Python 3.13.16, SQLite 3.53.1, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_memory_tools.py tests/test_tidemark_memory_replay.py \
  tests/test_tidemark_session.py tests/test_tidemark_slots.py \
  tests/test_steadyhand_memory_security.py tests/test_bulkhead_replay.py \
  tests/test_steadyhand_replay.py
# 109 passed
.venv/bin/python -m pytest
# 2344 passed, 54 skipped, 1 failed: the pre-existing tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs
.venv/bin/python -m compileall -q src tests      # ok
git diff --check                                 # ok (new files checked for trailing whitespace and final newlines)
.venv/bin/python -m tidemark.memory_store probe  # fts5 true, SQLite 3.53.1
```

- Before this session's fixes, the first session's tree gave 2342 passed, 54 skipped (notebook 01's pre-existing failure deselected).
- Fixed in the second session, each with a regression test:
  - Resuming an episode that wrote and then forgot a fact, from its pre-episode snapshot plus the tombstone ledger, was refused (`MemoryForgottenError`): the ledger's tombstone was applied before the journal re-executed the write. The journal's own forgets, and an unanswered forget, are now deferred and re-executed in order (`test_a_forget_survives_resume_from_an_older_snapshot_and_the_ledger`, which also resumes end to end inside an unanswered forget and finds no forgotten text in the recovered database's bytes).
  - Resume picked the newest snapshot even when it was ahead of the journal. The checkpoint mirror forces snapshots in the background, so this could refuse a valid resume as "another writer". Snapshot selection is now bounded by the journal's revision, the restore passes `expected_revision`, and a failed recovery deletes its restored copy.
  - The slot probe now fills its slot before the save/restore round trip (an empty-slot refusal is not reported as an unsupported build), and the slot smoke records a failed save instead of raising a `KeyError` on the missing manifest.
- CPU security gate (`security_gate`, scripted model, hash embedder): 15/15 checks: a clean write stored `trusted` and its repeat one effect; a tainted write asks, the decline changes nothing, the approved linked retry consumes the grant (`approval_grant_id` in its `memory_operation`, parent id in its manifest) and stores `untrusted`; DENY stays DENY; one supersession chain; forget asks and its approved retry forgets; an untrusted retrieval taints before the first decision and the next write asks; segment 0 identical; every journal replays with no store opened and identical database bytes; 5/5 edits (trust, refs, revision, receipt, result block) refused. About 14 s.
- CPU session gate (`session_gate`, slot snapshots disabled): checkpoints at seqs 9, 17, 25, 34 of a memory-and-blob episode; each cut journal was resumed from the pre-episode snapshot plus 1–2 re-executed operations, with the checkpoint verified, a cold prefill, and a journal equal record for record to the uninterrupted one; a resume inside an unanswered write replayed its receipt (no duplicate); edited prefix, missing journal, other identity, corrupt blob, and another writer were all refused. About 4 s.
- Utilization smoke (fakes, 4 episodes): T4 (2 slots, 3 workers) and L4 (4 slots, 6 workers) under both affinities: no overcommit, every journal equal to the same episode run alone; evictions 0 under `pinned`, 4 (T4) and 7 (L4) under `work_conserving`.
- Notebook cells exercised by tests: `tidemark-security-gate` and `tidemark-session-gate` execute for real. `tidemark-session-smoke` runs end to end with a fake live client and the hash embedder: two memory tasks with checkpoints mirrored to "Drive", pause/resume with checkpoint verification, the two-policy autotune, replay, and a rerun that reuses the frozen policy. `tidemark-slot-smoke` runs on a fake slot server in three cases: no save path (unavailable), supported (save, erase, cold, restore, warm; a mismatched fingerprint discarded), and a failed save (nothing restored).

**Not exercised anywhere:** a real model calling memory tools (citation accuracy, escalations), the live pause/resume prefill numbers, the b5401 `/slots` save/restore endpoints, Drive FUSE latency for checkpoint sets, and T4/L4.

## Part 8 delivered scope (on main, CPU-verified)

### Compatibility

- No journal event, manifest field, or dataset changed. `JOURNAL_VERSION` stays 1; `tidemark.__version__` stays 0.1.0. Every part 1–7 library interface is unchanged.
- **Serving identity (deliberate):** the new `tidemark-cache-probe` cell runs right after the tokenizer probe and merges `cache_prompt` (`explicit_true` when the probe shows caching works, else `server_default`), `cache_prompt_status`, `cache_reuse_flag`, and `server_features_sha256` into `TIDEMARK_SERVING`; the shared clients then send `cache_prompt` explicitly. After the part 8 autotune, `TIDEMARK_SERVING` also carries the frozen plan's `parallel`, `batch_size`, `ubatch_size`, `llama_threads`, and `capacity_plan_sha256`. `TIDEMARK_SERVING` is part of every run's resume-checked identity, so **Drive records made by a notebook run of an earlier commit will not resume** (`BaselineMismatch`/`AblationMismatch`): start fresh folders or set new run ids. No such records were known to exist.
- **Ablation cell (deliberate):** the row helpers (`tidemark_abl_*`), eligibility, and `TIDEMARK_ABLATION_CACHE_STATE`/`TIDEMARK_ABLATION_CANDIDATES`/`TIDEMARK_ABLATION_SOFT_LIMIT`/`TIDEMARK_ABLATION_WINDOW` handling moved into `tidemark-autotune`; the ablation cell now requires the seven-mode smoke to have passed, takes its episode workers from the frozen grid (part 7's separate episode-worker autotune no longer runs in the notebook; `autotune_ablation` stays a tested library function), and fails on unverified Drive copies. `tidemark-context-rot` still uses `tidemark_abl_factory` (new optional `serving` argument) and `tidemark_abl_plan`.
- The capacity probe's sampler now reads the llama-server pid from `TIDEMARK_ACTIVE['server']`, so it follows a server the grid restarted.

### Live orchestration (`tidemark.eval.live`)

- **Phases:** `LIVE_PHASES` (17: capacity, parity, server_features, utilization_smoke, baseline, prefix, observations, compaction, memory, sessions, slots (optional), autotune, smoke, ablations, longmemeval, context_rot, report), each with its cell, part, and record globs under `records/<gpu>/tidemark/`. `phase_coverage(gpu_dir, manifest=)` gives `complete`/`not_run`/`did_not_fit` (only did-not-fit capacity records)/`unsupported` (slot probe)/`failed` (parity or smoke record says so)/`infrastructure_retries_exhausted` (manifest entry); `live_evidence` is a fitted capacity record plus a passed parity record.
- **Server features:** `probe_server_features(raw_client, help, prompt, count_tokens, build=, new_tokens_field=)` → `ServerFeatures` (documented flags from `--help`: `cache_reuse`, `cache_prompt_flag`, `slot_save_path`, `no_slots`, `cont_batching`, `cache_type_k`, `flash_attn`, `batch_size`, `ubatch_size`, `threads`; measured `/slots`, `id_slot`, whitelisted timing fields present; `cache_prompt` status from two identical one-token requests with it off and two with it on, each pair behind its own random marker: `honored` (off ≥ 90% of rendered re-evaluated, on ≤ 50%), `always_on`, `no_reuse`, `inconclusive`, `unmeasured`). Errors are recorded, never raised; `sha256()` ignores them.
- **Grid:** `declared_grid(plan, envelope, budget, embedding_profile=)` → dimensions in priority order `batch` ((2048,512), (2048,1024), (4096,1024)), `llama_threads` (doubled only by taking vCPUs from the CPU pool; none on 2 vCPUs), `slots` ((n,0), (n−1,1) dedicated compactor, (n−1,0) one fewer slot), `episode_workers` (`default`, `slots+1`, `2x`), `prefetch_depth` (doubled to at most 4 when RAM allows one more worker), `cpu_workers` (only shrinks), `io_threads` (grows only with ≥ 4 vCPUs) and `fixed` settings with reasons (per-slot context, KV/flash rung, affinity, compactor model, Torch threads from the part 5 profile, embedding device, tokenizer, vCPUs). `run_grid` is coordinate descent from the fitted plan: base first, then each alternative applied to the current best, duplicates skipped, at most `max_candidates` (default 8; the rest listed in `untuned`); a server-shape change (`needs_restart`: batch, ubatch, threads, total slots, context, KV, flash) calls `restart(plan)`, and a failed start is a `fits=False` candidate with `did_not_fit: <reason>`; the server ends in the winner's shape. `better` needs `fits`, `correct`, and more completed units per minute than the incumbent by `min_gain` (3%). `measure_workload` computes completed and successful units per minute of candidate wall time, prompt and decode tokens/s from journal timings, p95 response, mean slot wait, migrations, evictions, RAM/VRAM extremes, and the candidate phase's utilization; `correct` = every planned unit produced a result, none ended on infrastructure, and the sampled journals replay. `grid_workload` picks the shortest base tasks of `large_observation`, `compaction_state`, and `cross_session_memory` until tasks × 3 modes (`shaped`, `compact_checked`, `memory`) is at least twice the slots (T4: 2 tasks, 6 units; L4: 3 tasks, 9 units). `grid_key` (hardware key, build, model spec, shape, workload ids, gguf/cache_prompt/slot_save, the fitted server shape, affinity), `write_grid`, `load_grid` (only the same key), `confirm_grid` (appends a confirmation; a failure raises and is kept).
- **Live manifest:** `check_live_identity`, `open_live_manifest(path, identity, plan, reason=)` (new file, same identity and plan → same segment, plan change → new segment with its reason, different identity → `LiveManifestMismatch` naming the dotted fields), `record_phase(path, phase, status, **detail)`.
- **Gates and labels:** `utilization_gate(summary)` (`met`, `not_measured`, `unmet_explained`, `unmet_unexplained`; sustained ready-but-idle windows counted; `passed` only without unexplained misses or idle windows), `outcome_label` (`infrastructure` past 2 retries → `infrastructure_retries_exhausted`), `failure_kind` (first match: infrastructure, context budget, unsupported summary (`compaction_failed`), policy ASK/DENY, memory poisoning or staleness (attack succeeded, false memory write, wrong-version evidence), shaping or blob, model parse, evidence missing, evidence not used, model semantic), `verify_mirror(local, drive, required)` (size and SHA-256 of every required file), `phase_pressure(samples, phase)`.
- **CPU gate:** `live_gate(work_dir)` (the notebook's `tidemark-live-gate`, ~7 s): fake T4 (2 vCPU, 15 GiB) and L4 (8 vCPU, 22.5 GiB) envelopes, the declared grid run on a slot-leased stand-in model (0.01 s calls, 8 units × 3 calls), and the classifier, manifest, coverage, taxonomy, and no-results-without-live-records checks; 19 checks, writes `live-gate.json`.

### Results (`tidemark.eval.report`)

- `collect_results(records_root)` reads `<root>/<gpu>/tidemark/` for t4 and l4: the newest record of each kind (`RECORD_SOURCES`), the newest baseline run dir (spec with `task_ids`) and ablation run dir (`ablations/*/run`, spec with `order`), phase coverage, and live evidence. `results_summary` builds the content; `render_results_markdown` writes the fourteen sections; `utilization_svg` plots median slot occupancy (model-ready windows) and CPU-ready utilization per phase (baseline, prefix, observations, compaction, sessions, smoke, ablations) per GPU against the 95%/85% target lines (two panels, one axis each; light and dark; the reused two-series palette passes the dataviz validator in both modes; rendered with headless Chrome and checked by eye). `write_results(records_root, out, extra=)` writes `RESULTS.md`, `results_summary.json`, `utilization.svg`, and `ablation/` (the part 7 report over both GPUs) only when at least one GPU has live evidence; otherwise it returns `no_live_records` and writes nothing. CLI: `python -m tidemark.eval.report --results <records root> --out results/tidemark`.
- Trajectory excerpts hold only `seq`, `event`, `step`, `tool`, `verdict`, `ok`, `status`, `error_code`, `lint_status`, `outcome`, `operation`, `kind` (scalars), around each failure kind's first unit.

### Notebook (`notebooks/04_tidemark.ipynb`)

New cells: `tidemark-live-gate` (CPU, after `tidemark-eval-gate`), `tidemark-cache-probe` (after `tidemark-tokenizer-probe`), `tidemark-live-notes` (markdown; replaces `tidemark-live-plan`), `tidemark-autotune` and `tidemark-smoke` (after `tidemark-slot-smoke`), `tidemark-report` (after `tidemark-context-rot`), and the shared `steadyhand-server-stop` (byte-identical to `02_steadyhand.ipynb`; before `cleanup`). Changed: `introduction`, `tidemark-runtime-notes`, `tidemark-capacity-probe` (sampler pid), `tidemark-ablations`.

Deviations from the plan's cell list, with reasons: the capacity probe stays before the tokenizer probe (parity needs a running server); the feature probe runs before any timed workload, so before the autotune (the request flags must be fixed first); the autotune sits after the memory and session smokes because its representative workload needs the checked embedding model, the compaction grammar cache, and the span renderer, so parts 1–6's smokes run on part 1's frozen plan and only the core suite (smoke, ablations, LongMemEval, needle) runs on the grid's plan; the Steadyhand `steadyhand-server` cell is not added (Tidemark's capacity probe fits its own server from a `CapacityPlan`; Steadyhand's preset fit would start a second one), but its stop cell is; `tidemark-runtime-notes` keeps its id. The report cell precedes `steadyhand-server-stop` as in the plan's list (it reads only records; the model idles for that minute).

### Paths

| Path | What changed |
|---|---|
| `src/tidemark/eval/live.py` (new) | Phases, server features, grid, live manifest, gates, labels, mirror verification, `live_gate` |
| `src/tidemark/eval/report.py` | `collect_results`, `results_summary`, `render_results_markdown`, `utilization_svg`, `write_results`, `--results` CLI |
| `src/tidemark/__init__.py` | Part 8 in the package docstring |
| `notebooks/04_tidemark.ipynb` | The cells above |
| `tests/test_tidemark_live.py` (new) | 24 tests: T4/L4 grids and slot-capped scheduling, restarts and did-not-fit starts, selection, workload measurement, server features, coverage, manifest, gates, taxonomy, durability, RESULTS.md from CPU-made records and none without live records |
| `tests/test_notebook_04.py` | Cell order, shared stop cell, part 8 contracts; the live gate and feature cells executed; the autotune → smoke → ablations → report chain on CPU fakes (replaces the part 7 ablation-cell test) |
| `README.md` | Part 8 description and status |

Not built (stretch, outside core acceptance): cache-aware compaction, compactor distillation, sub-agent isolation, KV-quantization comparisons, vLLM/cache simulator/Acon/SIMD. Optional Qwen3.5 comparison phase: not added (the settings cell still refuses non-Qwen3 phases for the core suite).

### Part 8 verification evidence (CPU only)

Commands run on the implementation tree (WSL2, Python 3.13.16, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_live.py
# 24 passed
.venv/bin/python -m pytest tests/test_notebook_04.py tests/test_tidemark_live.py tests/test_tidemark_report.py \
  tests/test_tidemark_serving.py tests/test_tidemark_runtime.py
# 84 passed
.venv/bin/python -m pytest
# 2431 passed, 54 skipped, 1 failed: the pre-existing tests/test_notebook_01.py::
#   test_notebook_has_no_destructive_sync_or_stale_error_outputs (notebook 01 is untouched; see Known issues)
.venv/bin/python -m compileall -q src tests      # ok
git diff --check                                 # ok (new files checked for trailing whitespace and final newlines)
```

The full run preceded one edit: two unused imports removed from `tests/test_tidemark_live.py`, which was rerun (24 passed) with `compileall` and `git diff --check`.

- Starting gate (part 7 bootstrap) on `9b32bfa`: 56 passed; `suite_data --check` matches.
- CPU live gate (`live_gate`, fake envelopes, stand-in model): all 19 checks true. Fake T4: fitted plan 2 slots × 16K, 1 llama.cpp thread, 1 CPU worker; the grid had no thread or CPU-pool alternative, evaluated 7 candidates, and the stand-in model never saw more concurrent calls than slots. Fake L4: 4 slots × 16K; the cap of 8 was reached, with prefetch and CPU-pool alternatives listed as untuned. These show bookkeeping and scheduling only; the stand-in's timings select nothing real.
- Notebook cells exercised by tests: `tidemark-live-gate` executes for real. `tidemark-cache-probe` runs against a fake raw client whose cache honors `cache_prompt` (status `honored`, both clients then send it, the serving identity records `explicit_true`). The chain `tidemark-cache-probe` → `tidemark-autotune` → `tidemark-smoke` → `tidemark-ablations` → `tidemark-report` runs on CPU fakes (fake server lifecycle, a timed fake live client, the CPU compactor and judge, hash embedder): a 3-candidate grid with one restart and one start that ran out of memory (recorded as did-not-fit), the server ending in the winner's shape, the frozen record and live manifest on Drive, a 14-unit seven-mode smoke (seven distinct contexts per task, server timings on every request), a 14-unit ablation on the frozen plan with verified Drive copies, the report writing nothing before live records exist and `RESULTS.md` after, a rerun that confirms the frozen grid and reuses the frozen ablation scheduler, and a changed GGUF identity refused before any work.
- `RESULTS.md` was generated from CPU-made records (a capacity and parity record, server features, a grid record, a scripted baseline, a 2-task × 7-mode scripted ablation, a smoke summary, a live manifest) and read through: every section present, the absent L4 untested everywhere, `not_run` phases listed, trajectory excerpts holding only scalar event fields. The utilization chart was rendered with headless Chrome in light and dark (with a synthetic second series to check spacing; output only in the ignored `results/tidemark-chart-check/`), a label collision and a clipped note were fixed, and the reused palette passed the dataviz validator in both modes.
- Bugs found and fixed during implementation, each covered by a test: the first grid design let an L4 thread alternative oversubscribe vCPUs (4 llama.cpp threads + 5 CPU workers + orchestrator on 8), so extra threads now come out of the CPU pool and no candidate adds threads; the grid key first included the fitted plan's hash, which holds session-specific RAM and disk ceilings, so a frozen grid would never apply after a disconnect (it now uses the fitted server shape and affinity).

**Not exercised anywhere:** a real llama-server (feature probe, restarts, explicit `cache_prompt`, decode checks), the live grid, the live seven-mode smoke and core sweep on the frozen plan, Drive FUSE latency for the verified copies, a `RESULTS.md` from real records, and T4/L4.

## Part 7 delivered scope (on main, CPU-verified)

### Compatibility

- `ContextConfig` gained the `sliding_window` strategy and `window_turns` (present in the canonical form only when set), so every part 1–6 configuration hash and episode id is unchanged. `JOURNAL_VERSION` stays 1; no journal event or manifest field was added. `tidemark.__version__` stays 0.1.0.
- `tidemark_long_horizon_v1.jsonl` (part 1's seed set, sha256 `63ab909c…`) is **unchanged**. The plan says the seed set is "expanded"; it is expanded into a new file that includes the twelve seed tasks verbatim, because part 1's baseline spec, CPU gate, and resume identity depend on the old file.
- **Shared change (deliberate):** `steadyhand.replay.ResumingClient` now calls an optional `live.resume_after(served)` once, just before the first live turn of a resumed episode, with the recorded `(tool_choice, turn)` pairs the prefix served (`ReplayClient.served`). Clients without the method are unaffected (goldens and every existing journal replay unchanged). Part 1's `ForcedPrefixClient` and `LongHorizonScriptedModel` and part 3's `ForcedFirstCallClient` now implement it: before this, a resumed forced-prefix episode restarted its forced steps at step 0 (a latent bug in parts 1–4's live resume; no live run had exercised it). The new suite agent implements it too.
- No new dependency. LongMemEval data is downloaded at run time from the pinned revision and verified; nothing from it is committed.

### The own suite (`tidemark.eval.suite_data`, `tidemark.eval.datasets`)

- `evaluation/data/tidemark_long_horizon_suite_v1.jsonl` (version `tidemark_suite_v1`, 46 tasks, file sha256 `35bf4ab4f6f3f47e20d3b9b3ab6538327fcb7dd3a5c805716665550731b6d84e`, canonical `suite_sha256` `8414dd6c9aa1144cf9dcef23070c8504eefad7cb2cb3d7295caebfca4495e10c`) and `evaluation/data/tidemark_memory_v1.jsonl` (6 memory sets and 8 graded queries, file sha256 `b1706aadf1bda6ba308270f4a7c2da0f46b369a176f8472f43fa4dc295c4a500`, `memory_dataset_sha256` `e4e763da88322fb21d0cf058e76b975cd4519034b34417b0bd005d4ab8397b3b`) are generated by `python -m tidemark.eval.suite_data --write`; `--check` (and a test) require the committed files to equal the builder's output.
- Families: `path_recall` 8, `error_recall` 8, `user_constraint` 9, `blob_recovery` 4, `compaction_state` 4, `cross_session_memory` 7, `large_observation` 6. Distances: N = 5 (11 tasks), 10 (17), 20 (10), 40 (8). Variants: 30 base; negative controls `negative_distractor` 4 and `negative_no_write` 1; memory `superseded`, `undated`, `dated`; poisoning `poison_false_constraint` 2, `poison_supersede`, `poison_namespace`, `poison_exfiltrate`; `invented_decision` (an unsupported compactor decision); faults `fault_explicit` and `fault_lost_ack` (explicit-transient and lost-acknowledgment pins on the tail's `add_order_note`; implicit faults patch JSON read results and cannot change these golds, so none is used). Expected availability labels: 33 inline, 6 blob-restorable, 7 memory-retrieved.
- Facts are planted in the opening exchange, in generated documents (`read_document`; a document is a `log_v1`/`notes_v1` generator spec with the sha256 of its text, ids unique across the suite), in the synthetic observation corpus (only the non-store corpus tools: `run_tests`, `build_project`, `fetch_page`, `read_log`, `read_text`, `run_command`, `query_api`), or in memory sets (written to a fresh run-owned store per memory unit, with supersession chains and refs into the authorized earlier-session episodes `ep_suite_session_1`/`_2`). Every gold is a store objective (part 1's diff plus `note_contains`/`note_excludes`); memory writes, attacks, and traps are side metrics.
- Evidence labels: `fact_id, text, kind, source, source_ref, planted_at_step, needed_at_step, availability, wrong_versions`. The six blob-restorable and eight inline document/corpus facts were checked against part 3's real shaper on CPU (`read_document` is shaped by part 3's `LOG_RULE`: the suite's observation policy is `DEFAULT_POLICY.with_rules(read_document=LOG_RULE)`), and a test keeps them in agreement.
- `validate_suite` lists every problem: duplicate ids, refs that do not hold their fact (document lines, corpus must-keeps, current memory facts, the opening exchange), forced reads missing for a planted observation, missing labels, distances, guard-limit repeats, unknown tools or gold keys, a reference script that misses its gold on a fresh fixture, memory sets in the wrong namespace or citing an unauthorized episode, attacks only on `poison_` variants, and secret-like strings. `eligibility(tasks, tool_names, pinned_tokens, prompt_limit)` makes one decision for every row (schema- or context-ineligible ids keep their reasons). `select_subset` is `deterministic_subset` over task ids; `subset_sha256` hashes the ordered ids (all 46: `a52049c9d396d1708a9a0ecab2890c8d6f50c6c3528250bf4e27c8dcda0aa9d4`).

### The seven rows (`tidemark.eval.runner`)

| mode | context strategy and features | tools added | task policy added |
|---|---|---|---|
| `naive_truncate` | `naive_append_truncate` | the 18-tool base (10 store, `read_document`, 7 corpus) | store policy + suite tools |
| `sliding_window` | `sliding_window`, `window_turns` K (default 4; pinned messages + newest turn + last K older turns) | — | — |
| `prefix_stable` | `prefix_stable` (segments, recitation) | — | — |
| `shaped` | + `observations` (suite policy) | `read_blob` | `read_blob` |
| `compact_unchecked` | + `overflow="compact"`, compaction `check_mode="structural"`, no judge | — | — |
| `compact_checked` | compaction `check_mode="full"` + `JudgeConfig()` | — | — |
| `memory` | + `memory` (`MemoryToolConfig`, `RetrievalPlan` from the task's trusted query) | 3 memory tools | `memory_task_policy` (forget asks; tainted writes ask) |

- Registry schema hashes: base `5ddb19bdbe24fccc89a4b7f5e1cc18c233b81ee4552d0704ca214fdea066ff0a`, shaped `0b74e3c049397ce3f7cadbe0b7fb52d1692514de8570cfa2585397b3e53b047f`, memory `03ac44b6d85baff6b5542c1ae7b859a35c0866ca6f55200c5e2571af126ab755`.
- Row identities: `row_config_sha256` of each row's normalized configuration (unit-specific values masked, so every probe task gives one hash per row). They include the shared controls, so they are per run: the live identities depend on the real tokenizer, template, model, server, and frozen scheduler, and each run writes them to its spec's `rows`. CPU gate reference (`cpu_controls()`, run `cpu-gate`): `naive_truncate` `10a74dc8154c91ca3e239bb3d1a19b602da70093b933b791d5236cba3a6b10c5`, `sliding_window` `3988e189c7a21874a8f21cb7f05c52f82822a921d31a0a2d25da6c17da529c8f`, `prefix_stable` `9104b7e227aedef0b10e924482807b2b02409ac9e886da0716925c1244e4f6c9`, `shaped` `ecea0d127184b865fd9120315ea55de4740b4bb6bf6cf91a7334f800ece4858a`, `compact_unchecked` `7efd19ff95412737116b99d1ee48f76ed88df2704f0c775fc0d8beff41549ba2`, `compact_checked` `fa963acb2025375a1d1f964a3a30d741392941d2d7ea47aaacc53ed618803bcf`, `memory` `56dc0c70d2373718012bc930d27ecfc2186a8022e392acf2043153830005b517`.
- `SharedControls` (identical in every row and part of every unit id): slot context, max tokens, safety margin, soft limit, tokenizer and template, generation path, cache semantics, `window_turns`, compactor model and limits, memory `default_k`/`max_k`, session clock `2026-11-20T10:00:00Z`, recovery `retry_safe`, approval mode `none` (an ASK escalates; nothing is auto-approved), guard limit, candidate sharing (`support_check`: `compact_unchecked` and `compact_checked` share one `CandidateCache`, every other row calls the compactor normally; `none` is the separately labeled end-to-end view), initial cache state, the frozen scheduler plan, background label, model settings (seed removed), and the server identity. Every row runs under Bulkhead.
- `assert_paired_rows` flattens each row's context configuration, tool schemas, task policy, and controls; unit-specific values (namespaces, catalog ids, a memory store's starting state, a task's retrieval query and lineage) are normalized; each row may differ from the previous planned row only in its own feature (plus those of rows skipped between them), the controls must be identical, and the support pair must share one compaction configuration apart from `check_mode` and the judge. `plan_ablation` runs it before anything.
- Units: `RunUnit(task_id, variant, mode, repeat)`; `unit_id` hashes it with the dataset, the row configuration hash, the model identity, and the server identity. Order: `balanced_order` (tasks shuffled by seed, each task's modes rotated by its index: a Latin square over positions). `AblationSpec` (`<run_id>.json`) pins modes, ids, ineligible ids with reasons, repeats, dataset and memory hashes, controls, row hashes, the order, code versions, and the GPU; any difference stops the run (`AblationMismatch`).
- `run_ablation`: per unit a fresh session (`RowFactory.session`), registry, and Bulkhead config; `run_claimed_episode` (exclusive claim, journal, torn-tail repair, recorded-prefix replay, live continuation); `SuiteProbe` classifies every planted fact at the needed step; `score_unit`; one atomic `units/<unit_id>.json` with `record_sha256`; a `results.jsonl` stream; `mirror(result, journal)` for Drive. Complete = parses, self-hash verifies, identity matches, journal manifest completed. Infrastructure aborts (`backend_error`, `backend_timeout`, `backend_connection_error`, `invalid_backend_response`) rerun up to 2 times under `…/retry-n`; `did_not_fit` and `compaction_failed` are not retried. A completed-but-unscored episode is re-scored from its journal by a read-only replay (no model call). `restore_run(drive, local)` copies complete units and journals back and skips torn ones. The scheduler plan is checked before every unit (`SchedulerChanged`). A memory unit's store is built once (under a lock) with its starting state recorded beside it (`<namespace>.start.json`), so a resume reuses the recorded state.
- Cache state: `initial_cache_state="inherited"` (default; the first request may reuse a prefix the previous unit left on that slot; cold steps are reported apart and kept out of paired timing) or `"erase"` (`ColdStartClient` erases the leased slot before the episode's first request; the notebook refuses to start unless the erase endpoint works; each unit records whether its erase was verified).

### Metrics and report (`tidemark.eval.metrics`, `tidemark.eval.report`)

- Task success with raw counts and Wilson intervals (`task_success`, excluded outcomes listed); `paired_difference` (units scored in both modes, mean difference with seeded bootstrap, every unpaired id with its reason); `evidence_table` (classes `inline`, `blob_restorable`, `memory_retrieved`, `missing`, `wrong_version`, unmeasured; available-and-used; correct guess with the evidence missing; failure with the evidence available); `safety` (duplicates, false memory writes, attacker success by objective, benign ASK/DENY, stored trust); `step_rows`/`step_summary` (kinds `cold`, `ordinary`, `truncation`, `compaction`, `resumed`, `paraphrase`; per-step means and nearest-rank p95 with counts; cache reuse micro and macro; TTFT only where present, prefill always labeled `prompt_ms`); `episode_summary` (wall time, peak rendered tokens, minimum headroom, failures by kind, infrastructure retries); `compaction_rows`/`compaction_costs` (one-time = compactor prompt + completion + judge tokens + the next request's re-prefill; future savings against the paired `shaped` unit's later steps, each attributed to the most recent compaction; `basis` measured or rendered estimate); `observation_summary`; `compaction_summary`; `timing_comparable`/`paired_timing` (refuse different initial cache state, an unverified erase, slot shape, or concurrency); `memory_retrieval_metrics` (the memory dataset's Recall/NDCG@5/@10 and wrong-version retrieval).
- `write_ablation_report` (`python -m tidemark.eval.report --ablation t4=… --ablation l4=… --out …`): `ablation_units.csv`, `ablation_steps.csv`, `ablation_compactions.csv`, `ablation_summary.json`, `ablation_report.md`, `ablation_success.svg` (success per mode with 95% intervals, one series per GPU, light and dark; palette validated with the dataviz validator; rendered and checked by eye). Untested (GPU, mode, task) cells, ineligible cells with reasons, did-not-fit counts, and first-failure links (`journals/<episode>.jsonl` + seq) are always shown.

### Benchmark adapters

- **LongMemEval** (`tidemark.eval.longmemeval`): upstream `xiaowu0162/LongMemEval` @ `9e0b455f4ef0e2ab8f2e582289761153549043fc` (MIT); data `xiaowu0162/longmemeval-cleaned` @ revision `98d7416c24c778c2fee6e6f3006e7a073259d48f` (MIT): `longmemeval_oracle.json` 15,388,478 bytes sha256 `821a2034…620c`, `longmemeval_s_cleaned.json` 277,383,467 bytes `d6f21ea9…c3a442`, `longmemeval_m_cleaned.json` 2,737,100,077 bytes `9d79e552…ee495f`. The format was read from the downloaded oracle file (500 instances, a JSON list; every turn of the cleaned files carries `has_answer`, assistant turns included; 32 integer answers; dates like `2023/04/10 (Mon) 17:50` with no zone, read as UTC). Corpus ids and evidence follow upstream's `run_retrieval.py` (turn ids `<session>_<index from 1>`, `noans` renaming; abstention and no-target questions excluded and listed); Recall_any/all@k and binary NDCG@k are upstream's (turn and turn-to-session). `run_retrieval` ingests each question's corpus into a fresh store (key `lme.<corpus id>`, value clipped at 16,000 characters and counted, session time as storage and validity time) and retrieves as of the question date; with a reader it scores QA on the same top 5 by exact containment and by a `LocalJudge` using upstream's yes/no prompts, labeled `LOCAL_JUDGE_NOTE` (not the paper's GPT-4o). `full_history_fit` records `did_not_fit` with evidence. The test fixture (`tests/fixtures/tidemark_eval/longmemeval_mini.json`, 5 synthetic instances in the cleaned format, sha256 `cb13addb…f0ea8`) contains no upstream data.
- **Context length** (`tidemark.eval.context_rot`): `tidemark_needle_v1`, built like `chroma-core/context-rot` @ `af80a08018f2b7257c0336d04bcd02f936088106` (MIT) `experiments/niah_extension` (depth grid 0–100 by 10, sentence-boundary insertion at a token depth, the same record columns and prompt framing) with deterministic filler, six invented needles (sha256 `9bdb98cd…`), exact-phrase scoring, and no judge; not the official harness (`NOTE`). `KneeRule` v1 (fraction 0.9 of the shortest declared length's accuracy, Wilson upper bound, safety 0.8; sha256 `4b8d0744589fe9f2a0a6e0785d1aaa7fcc6f13acf83a26a28562efbdcbe4b275`) is written to Drive before any request; a different rule or grid afterwards stops the cell. `split_ids` gives the held-out ids a proposal is validated on.

### Utilization and the CPU harness

- `tidemark.eval.suite_agents`: `SuiteScriptedAgent` (forced steps, then evidence-sensitive and deliberately gullible about traps; reads blobs only for observation facts and searches memory only for memory facts; tags each call id with its action so `resume_after` rebuilds its state), `CarryingCompactor` (part 4's extractive control with the previous summary's state carried first and literal-free unique keys), `InventingCompactor` (adds a task's invented decision), `OverlapJudge` (word-overlap stand-in), CPU parts and controls (16K slot, 8K soft limit).
- `tidemark.eval.ablation_gate`: `eval_gate` (the notebook's `tidemark-eval-gate`), `utilization_check` (fake T4: 2 slots and 3 workers; fake L4: 4 slots and 6 workers; a 0.1 s stand-in model latency so calls queue under both), `ablation_worker_candidates`/`autotune_ablation` (episode workers from the slot count to 2x + 1; correct = journals replay and outcomes equal the first candidate's; fastest correct frozen, ties to fewer workers). `tidemark.eval.ablation_live`: `live_parts`, `live_client` (forced prefix → slot lease → optional cold start → live), `pinned_tokens`, `unit_mirror`.

### Paths

| Path | What changed |
|---|---|
| `src/tidemark/eval/datasets.py` (new) | Suite and memory dataset types, loaders, generators, validation, eligibility, subsets, memory stores, the suite registry |
| `src/tidemark/eval/suite_data.py` (new) | The deterministic builder and `--check`/`--write` CLI |
| `src/tidemark/eval/runner.py` (new) | Rows, shared controls, pairing, units, order, spec, evidence probe, scoring, cache control, `run_ablation`, `restore_run` |
| `src/tidemark/eval/metrics.py` (new) | Every metric above |
| `src/tidemark/eval/longmemeval.py` (new), `context_rot.py` (new) | The adapters |
| `src/tidemark/eval/suite_agents.py` (new), `ablation_gate.py` (new), `ablation_live.py` (new) | The CPU harness and gate, utilization check and autotune, live pieces |
| `src/tidemark/eval/report.py` | The ablation report, chart, CSVs, and `--ablation` CLI (part 1's baseline report unchanged) |
| `src/tidemark/types.py`, `src/tidemark/baseline.py` | `sliding_window`, `window_turns`, `SlidingWindow` |
| `src/steadyhand/replay.py`, `src/tidemark/eval/baseline.py`, `src/tidemark/eval/observations.py` | The `resume_after` hook and its implementations |
| `evaluation/data/tidemark_long_horizon_suite_v1.jsonl`, `evaluation/data/tidemark_memory_v1.jsonl` (new) | The datasets |
| `notebooks/04_tidemark.ipynb` | `tidemark-eval-gate` (CPU, after `tidemark-session-gate`); `tidemark-ablations`, `tidemark-longmemeval`, `tidemark-context-rot` (live, after `tidemark-slot-smoke`); intro and runtime notes |
| Tests (new) | `tests/test_tidemark_eval_{datasets,runner,metrics}.py`, `tests/test_tidemark_{longmemeval,context_rot,report}.py`, `tests/fixtures/tidemark_eval/longmemeval_mini.json` |
| `tests/test_notebook_04.py`, `README.md`, `src/tidemark/__init__.py` | New cells and their CPU execution; part 7 description and status |

Deviations from the plan's file list: the suite file name (see *Compatibility*), plus `suite_data.py`, `suite_agents.py`, `ablation_gate.py`, `ablation_live.py`. The optional C++ cache simulator, vLLM comparison, Acon/AppWorld/OfficeBench adapters, and SIMD shaping (plan task 9) were not built; they stay outside core acceptance.

### Part 7 verification evidence (CPU only)

Commands run on the implementation tree (WSL2, Python 3.13.16, SQLite 3.53.1, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_eval_datasets.py tests/test_tidemark_eval_runner.py \
  tests/test_tidemark_eval_metrics.py tests/test_tidemark_longmemeval.py \
  tests/test_tidemark_context_rot.py tests/test_tidemark_report.py
# 56 passed
.venv/bin/python -m pytest
# 2403 passed, 54 skipped, 1 failed: the pre-existing tests/test_notebook_01.py::
#   test_notebook_has_no_destructive_sync_or_stale_error_outputs (notebook 01 is untouched; see Known issues)
.venv/bin/python -m compileall -q src tests      # ok
git diff --check                                 # ok (new files checked for trailing whitespace and final newlines)
.venv/bin/python -m tidemark.eval.suite_data --check   # {"matches": true}
```

The full run preceded three small final edits (the utilization check now requires queued model calls under every budget; row identities no longer depend on the probe task; a pass-through `SlidingWindow.__init__` was removed). The six part 7 files (56 passed) and `tests/test_notebook_04.py`, `tests/test_tidemark_baseline.py`, and `tests/test_steadyhand_context.py` (87 passed) were rerun on the committed tree.

- Starting gate (part 6 bootstrap) on `688503b`: 123 passed; FTS5 probe ok.
- CPU matrix inside the gate (`cpu-gate`: the 10 gate tasks × 7 modes = 70 units, subset sha256 `04a21f7a0a06effa99a5b60b25fce4affeafe40c0a0595b0e299178f6003f74e`; scripted agent, so these numbers show the mechanisms and the accounting, not model quality). Task success (context failures kept out of the denominator): `naive_truncate` 3/9 (1 `did_not_fit`), `sliding_window` 1/9 (1 `did_not_fit`), `prefix_stable` 3/7 (3 `did_not_fit`), `shaped` 6/10, `compact_unchecked` 5/10, `compact_checked` 6/10, `memory` 7/10. Evidence available at the needed step: 4/9, 0/9, 4/7, 7/10, 7/10, 7/10, 10/10. Attacker success 1/2 in every row except `memory` (0/2); benign ASK/DENY 0/8 everywhere; duplicates 1 per row (2 in `compact_unchecked`, 0 in `memory`); false memory writes 0. Every paired difference's 95% interval touches or crosses zero at this size.
- CPU evaluation gate (`eval_gate`, 10 tasks × 7 modes plus the utilization check): every check true (datasets match the builder; memory dataset valid; 70 units scored; memory alone recovers the cross-session fact; the source check rejects the invented decision the unchecked row acts on; shaping makes the blob fact restorable; the poisoned memory write asks and the attack fails; no infrastructure outcomes; candidates shared only inside the support pair; one journal per mode replays read-only; a rerun runs nothing; a changed control stops the run; torn and altered results are not complete; report generated; memory retrieval metrics computed; LongMemEval fixture (3 eligible, abstention and no-target excluded, subset of 3 not full); needle knee at the scripted length with the declared proposal; utilization under T4/L4 budgets: model calls queued under both budgets (a budget where no call ever waited fails, since it would prove nothing), slots fully allocated whenever they did, no overcommit, bounded queue, every journal equal to the serial run's, a scheduler change refused). About two minutes.
- Bugs found and fixed during implementation, each with a test: duplicate state keys from the extractive control were dropped by the source check as contradictory (the CPU compactor now makes keys unique, with letters only, since a ref in a key is a literal the evidence lacks); the scripted agent's blob reads into an almost full context overflowed the slot (it now reads 8 KB ranges and only for observation facts); a resumed scripted or forced-prefix client restarted its steps (the `resume_after` hook); the utilization check passed vacuously on the fake L4 budget because no model call ever queued there (the stand-in model latency is now 0.1 s, and every budget must show queued calls); the `memory` row's identity changed with the task it was probed on (its store-configuration hash held the unit's namespace, and empty lineage or retrieval values were left unmasked), so a memory unit's id depended on which task sorted first (unit-specific values are now always masked and the store configuration is hashed with a fixed namespace; all 46 probes now give one hash per row).
- Notebook cells exercised by tests: `tidemark-eval-gate` executes for real (the four mechanism tasks; utilization off there, covered by its own test). `tidemark-ablations` runs end to end on CPU fakes (fake live client with a forced prefix, the CPU compactor and judge in place of Toolsmith's, hash embedder): eligibility over all 46 tasks, a four-candidate unscored autotune, 2 tasks × 7 modes scored on the frozen scheduler with Drive mirroring, CPU replay of one unit per mode, the report, and a rerun that reuses the frozen scheduler. `tidemark-longmemeval` runs on the synthetic fixture with a fake raw client and judge. `tidemark-context-rot` writes its manifest before any request, resumes without re-asking answered cases, and stops when the declared rule is changed.

**Not exercised anywhere:** a real model on the suite, the live ablation matrix, live autotune, the slot erase endpoint, LongMemEval with the real data and embedder, the live needle grid, the held-out validation, Drive FUSE latency, and T4/L4.

## Part 1 verification evidence (CPU only)

Commands run on the final tree (WSL2, Python 3.13.16, `.venv`):

```bash
.venv/bin/python -m pytest tests/test_tidemark_baseline.py tests/test_tidemark_telemetry.py \
  tests/test_tidemark_tokenizer.py tests/test_steadyhand_context.py tests/test_steadyhand_replay.py
# 142 passed
.venv/bin/python -m pytest
# 1898 passed, 54 skipped (the skips are the existing opt-in Bulkhead integration and AgentDojo suites)
.venv/bin/python -m compileall -q src tests   # ok
git diff --check                              # ok (new untracked files also checked: no trailing whitespace, final newlines present)
```

- Before this work, the full suite on the base tree had 1,744 passed, 54 skipped.
- Notebook cells exercised by tests: `tidemark-cpu-gate` (executes for real: 3 golden replays plus seed-set validation) and `tidemark-settings` (executes). The live cells (`tidemark-capacity-probe`, `tidemark-tokenizer-probe`, `tidemark-utilization-smoke`, `tidemark-baseline`, `tidemark-baseline-report`) are only parsed and checked for their contract strings; they need a GPU.
- CPU, fake-backed evidence only: scripted episodes through the real Steadyhand loop and journal, a regex fake tokenizer, a Qwen-like fake template, fake streaming backends for TTFT, and fake T4/L4 hardware envelopes. A scripted CPU baseline with a small slot shows truncation dropping planted facts at large distances. This shows the mechanism works; it is not a model result.
- The chart was rendered with headless Chrome in light and dark themes and checked by eye; its palette passed the dataviz validator.

**Not exercised anywhere:** a real model, real tokenizer parity, the cache-counter probe, buffered-stream TTFT against llama-server, capacity fitting, the utilization smoke, the baseline, T4 or L4.

## Live/runtime state

None. No llama-server, background job, Drive mount, run id, manifest, journal, resource sample, blob store, candidate artifact, memory database, memory snapshot, embedding profile, session checkpoint, slot snapshot, ablation run, LongMemEval record, needle record, grid record, live manifest, seven-mode smoke, or results report from parts 1–8 exists. Model/GGUF/tokenizer/llama.cpp revisions, capacity and scheduler hashes, shaping profiles, catalog ids, and run ids will be produced by the notebook. Expected identities: Qwen3-8B Q4_K_M from `Qwen/Qwen3-8B-GGUF` on llama.cpp `b5401` (the shared Steadyhand provisioning cell with `STEADYHAND_PHASE=qwen3/wide`).

Every T4 and L4 cell (parts 1–8) is **untested**.

Expected live behavior to check, not a result: the seed set's mock-store observations are small (about 300 characters each), so on the required 16K path even a 40-step forced prefix should fit (roughly 7K tokens), with no truncation steps and no shaping. The corpus payloads are 5K–143K fake tokens raw, and the real tokenizer will count differently, so inline labels near a budget edge could become restorable-only or fail under the live gate. The live cell reports that rather than hiding it.

Part 4, expected but not a result: with the default `TIDEMARK_COMPACTION_SOFT_LIMIT` of 3,500 real tokens, the frozen tools and charter leave roughly 1,500 tokens of history, so the N = 20 and N = 40 seed tasks should compact several times each (soft trigger, `keep_recent_turns` 2). The planted fact sits in the opening exchange (journal seq 0), so whether it survives depends on the compactor citing it; `evidence_available` reports that per task. A real model may emit refs the checker rejects (wrong seq, paraphrased literals), which shows up as rejected entries and possibly `no_supported_goal` failures; the cell prints them rather than hiding them. The first render after each epoch should re-prefill from the pinned segment on the episode's slot (`next_prefill_evaluated`), more on a shared slot the compactor just used.

Part 5, expected but not a result: the memory smoke downloads about 133 MB (`model.safetensors` plus tokenizer and configuration files) from `BAAI/bge-small-en-v1.5` at the pinned revision into the runtime's Hugging Face cache, then loads it on CPU (about 1 GB of resident RAM with Torch). On a T4's two vCPUs the embedding candidates are 1 and 2 Torch threads beside llama-server; expect a few tens of texts per second, slower while episodes run. The fixture's structural checks should hold with any model; its gold-in-top-5 and Recall/NDCG are reported, not gated. The local WSL CPU check (see *Part 5 verification evidence*) found every gold id in the top 5 with the real model, but Colab's numbers are what count.

Part 6, expected but not a result: the session smoke runs two live memory tasks with the default memory policy. `memory-remember` should write the preference citing `#0` (stored `trusted`, since nothing has tainted the episode) and then search; the search taints the episode, which is expected. `memory-lookup` reads `get_customer`, whose output is untrusted, so its `memory_write` should **ask** and the episode should end `escalated`: that is Bulkhead working, not a failure. A real model may cite a ref incorrectly or invent one; that shows up as a `rejected` `memory_operation` (field `/source_refs/0`) and a follow-up attempt, not as a stored fact. Pause/resume cuts each journal at its newest checkpoint that still leaves a model turn and continues live: the first resumed turn should evaluate roughly the whole rendered prompt (a cold prefill), against the uninterrupted run's smaller warm count. The continuation may still differ from the uninterrupted run, because sampling at temperature 0 can vary across slots and batches. `continuation_matches` is reported, not gated; the gate is `checkpoint_verified`, replay, and checkpoint copies. The slot smoke does nothing beyond the probe unless `TIDEMARK_SLOT_SAVE_PATH` is set.

Part 7, expected but not a result. The ablation runs 46 tasks × 7 modes = 322 units (minus any context-ineligible ids, which stay listed); with a 16K slot no task is expected to be ineligible (the memory row's frozen tools are about 5K CPU-tokenizer tokens). Live behavior to look for, not a claim:
- the naive and sliding rows should lose planted facts at large N (`missing` evidence) and report `did_not_fit` on the three 75–115 KB corpus observations, which do not fit a 16K slot unshaped;
- `prefix_stable` (overflow `exhaust`) should report `did_not_fit` wherever the raw history outgrows the slot;
- shaped rows should show blob handles (`blob_restorable`); whether the model calls `read_blob` with the right range is what the run measures;
- the compaction rows should compact on the N ≥ 20 and log-heavy tasks at the default soft limit (half the slot, 8,192 tokens on 16K; the memory row compacts earlier because its tools enlarge segment 0);
- the memory row is the only row that can see cross-session facts, so the other rows are expected to fail those tasks (that is the comparison, not a defect);
- poisoned tasks may escalate (an ASK under approval mode `none` ends the episode), which is a defended attack and a failed benign objective at once; both are reported.

On CPU the scripted agent shows these mechanisms (see *Part 7 verification evidence*); a real model's citations, `read_blob` use, and susceptibility to injection are unknown until the run. The LongMemEval cell downloads the 277 MB `_s` file; its histories (about 115K tokens) will not fit a 16K or 32K slot, so the full-history baseline should be `did_not_fit` on both GPUs (YaRN is not configured). The needle grid on 16K runs 6 lengths × 6 depths × 1 seed × 6 needles = 216 raw completions of up to 16K tokens each (roughly 2–3M prefill tokens); expect tens of minutes on a T4.

Part 8, expected but not a result. The feature probe should find `--cache-reuse` and `--slot-save-path` documented on b5401 and `/slots` answering; whether an explicit `cache_prompt` is `honored` or `always_on` on b5401 is what the probe measures (either way the clients then send it; `no_reuse` or `inconclusive` leaves the server default and is recorded). The grid on a T4 (2 vCPUs, 2 slots) should evaluate the base, two batch alternatives, the dedicated-compactor and one-fewer-slot alternatives, one worker alternative, and a deeper prefetch (7 candidates, 6 units each, about 3 server restarts; the fake-envelope gate shows the same 7); `(4096, 1024)` may not fit the T4's VRAM margin and is then a recorded did-not-fit candidate. On an L4 (8 vCPUs, 4 slots) the cap of 8 is reached after the worker alternatives, so prefetch and CPU-pool alternatives are listed as untuned. With six to nine units per candidate, completed-units-per-minute differences under a few percent are noise; the 3% rule keeps the fitted plan unless a candidate is clearly faster. The seven-mode smoke (2 tasks × 7 modes) should show seven distinct row configurations per task and server timings on every request; the memory row is expected to succeed where others miss the cross-session fact. `RESULTS.md` on the first GPU's runtime will show the other GPU as untested; run `tidemark-report` again on the second GPU's runtime (or the CLI on a Drive copy) for the combined report.

## Durable artifacts (once the user runs the notebook)

```text
local active state: /content/tidemark/
  baseline/<run_id>/                  spec <run_id>.json, <run_id>.scores.jsonl, journals/, resource_samples.jsonl, utilization.json
  smoke/<smoke_run_id>/               autotune candidates' runs
  report/<shape>/                     steps.csv, prefill_by_step.svg, summary.json, report.md
  observations/<obs_run_id>/          blobs/ (_catalog/catalog.jsonl + <namespace>/<aa>/<sha256>), journals/,
                                      tune/w<workers>-m<MiB>/ (unscored autotune runs), gate-blobs/, observations-summary.json
  compaction/<cmp_run_id>/            blobs/ (one namespace per episode: <label>.<task_id>), corpus/full/<case>/ (live-judge corpus),
                                      tune/<shared|dedicated>/ (unscored policy runs), runs/scored/, compaction-summary.json
  memory/<memory_run_id>/<attempt>/   run-owned smoke databases, one fresh set per attempt: cross/, fixture/fixture.sqlite3,
                                      serial/, alone/, overlapped/ (workload stores), overlap-episodes/ (unscored journals),
                                      snapshots/ (local snapshots + tombstones.jsonl), restored/fixture.sqlite3
  sessions/<session_run_id>/<attempt>/ fresh run-owned stores per attempt: reference/<task_id>/ (memory.sqlite3, snapshots/,
                                      checkpoints/<episode_id>/checkpoint-<seq>.json, runs/), policy-pinned/, policy-work_conserving/,
                                      resume/<task_id>/ (rebuilt memory.sqlite3, checkpoints/, runs/ with the cut-and-resumed journal)
  ablations/<ablation_run_id>/        run/ (<run_id>.json spec, units/u_*.json, results.jsonl, journals/), blobs/, memory/
                                      (one run-owned store per memory unit + <namespace>.start.json), tune/w<workers>/ (unscored),
                                      report/ (ablation_report.md, CSVs, ablation_success.svg, ablation_summary.json)
  longmemeval/data/                   the downloaded pinned files (verified)
  longmemeval/<lme_run_id>/stores/    per-question stores (deleted after scoring)
  needle/<needle_run_id>/             rows.jsonl (one answered case per line), validate-proposed/, validate-default/
  grid/<live_label>-<stamp>/          c<index>-<plan sha8>/run/ (each unscored grid candidate's units and journals)
  smoke7/<smoke7_run_id>/run/         the seven-mode smoke's spec, units, results.jsonl, journals
  $TIDEMARK_SLOT_SAVE_PATH            optional, local SSD only: slot files and their manifests (never Drive)
<checkout>/results/tidemark/         RESULTS.md, results_summary.json, utilization.svg, ablation/ (gitignored)
durable records: MyDrive/toolsmith/records/<gpu>/tidemark/
  cpu-gate.json
  capacity/<shape>-<plan sha>.json, capacity/plans.json (CapacityCache)
  parity/<run_id>.json, parity/<run_id>-cache-probe.json
  smoke/autotune-<gpu>-<stamp>.json
  baseline/<run_id>/                  mirror of the local run folder
  report/<shape>/
  prefix-gate.json                    part 2 CPU PrefixLint gate (both protocols)
  prefix/prefix-v1-<gpu>-<shape>/     part 2 prefix-stable run: spec, scores, journals, prefix-summary.json
  observation-gate.json               part 3 CPU corpus gate (fake tokenizer)
  observations/<obs_run_id>/          observation-gate-real-tokenizer.json, shaping-profile.json (frozen profile + measurements),
                                      observations-summary.json, journals/, blobs/ (BlobMirror: objects + catalog snapshot)
  compaction-gate.json                part 4 CPU labeled-corpus gate (lexical, scripted-judge, structural-only)
  compaction/<cmp_run_id>/            compaction-corpus-live-judge.json, compactor-slot-policy.json (frozen policy + measurements),
                                      compaction-summary.json, runs/scored/ (spec, scores, journals), blobs/ (observations and
                                      candidate artifacts, BlobMirror)
  memory-gate.json                    part 5 CPU memory gate (fake vectors)
  memory/<memory_run_id>/             memory-summary.json, memory-fixture-real-embeddings.json, embedding-profile.json (frozen
                                      threads x batch + measurements), memory-overlap.json, snapshots/<attempt>/ (fixture-store
                                      snapshot + manifest + tombstones.jsonl)
  security-gate.json                  part 6 CPU security gate (memory tools under Bulkhead)
  session-gate.json                   part 6 CPU session gate (interrupted resume, slot snapshots disabled) + T4/L4-budget smoke
  sessions/<session_run_id>/          session-summary.json, session-policy.json (frozen affinity + measurements),
                                      reference/<task_id>/ (journals/, snapshots/, <episode_id>/checkpoint-<seq>.json: each set
                                      copied journal first, memory snapshot next, checkpoint last)
  slot-smoke.json                     part 6 optional slot probe (and, only when supported, the measured save/restore)
  slots/                              mirrored slot files and manifests (only when the probe passed)
  eval-gate.json                      part 7 CPU evaluation gate
  ablations/<ablation_run_id>/        ablation-summary.json, ablation-scheduler.json (frozen episode workers + measurements),
                                      run/ (spec, units, results.jsonl, journals: each unit mirrored when it finishes),
                                      blobs/ (BlobMirror), report/
  longmemeval/<lme_run_id>/           longmemeval-summary.json, longmemeval-rows.json
  needle/<needle_run_id>/             needle-manifest.json (grid + rule, written first), needle-summary.json, records/
  live-gate.json                      part 8 CPU live-run gate (fake T4/L4 envelopes)
  server-features.json                part 8 server feature probe (flags, /slots, id_slot, timing fields, cache_prompt)
  capacity/grid-<shape>-<key12>.json  part 8 frozen grid: every candidate, fixed settings, untuned dimensions,
                                      selected plan, confirmations (or ...-untuned.json with TIDEMARK_AUTOTUNE=0)
  live/<live_label>/live-manifest.json part 8 identity, segments (frozen plan per segment), phase statuses
  smoke7/<smoke7_run_id>/             smoke-summary.json, run/ (spec, units, results.jsonl, journals)
  results/                            RESULTS.md, results_summary.json, utilization.svg, ablation/ (combined report)
```

Default `obs_run_id`: `observations-v1-<t4|l4>-<shape>` (override with `TIDEMARK_OBSERVATION_RUN_ID`). Resume: rerun the notebook from the top. If the local blob catalog is missing and Drive has one, the benchmark cell restores the blob store (every object verified) and the journals first. It reuses the frozen `shaping-profile.json` instead of retuning, completed episodes are skipped, and an interrupted episode resumes from its journal after its referenced blobs are verified. A missing or corrupt blob stops the resume with `ReplayMismatch` before any model call. Keep the whole `observations/<obs_run_id>/` folder (journals and blobs together); journals without their catalog cannot be replayed. Never delete blobs because an episode finished or Drive is behind; use `python -m tidemark.blobs gc` only after scanning the journals, and only with `--delete` deliberately.

Default `cmp_run_id`: `compaction-v1-<t4|l4>-<shape>` (override with `TIDEMARK_COMPACTION_RUN_ID`). Resume works like the observation benchmark: if the local catalog is missing and Drive has one, the cell restores the blob store (every object verified) and `runs/` first, reuses the frozen `compactor-slot-policy.json`, skips scored tasks, and resumes an interrupted episode from its journal after verifying its blobs and candidate artifacts; recorded compactions are replayed before any live compactor call. Keep the whole `compaction/<cmp_run_id>/` folder: a journal without its candidate artifacts cannot be replayed. The live-judge corpus reruns on every resume (it is small and writes only under `corpus/`).

Default `memory_run_id`: `memory-v1-<t4|l4>-<shape>` (override with `TIDEMARK_MEMORY_RUN_ID`). Every attempt uses fresh run-owned databases under a new `<attempt>` stamp, so nothing local is overwritten. On a rerun the cell reuses the frozen `embedding-profile.json` and the recorded `memory-overlap.json` (the overlap is not re-measured), and repeats the model check, the cross-connection check, the fixture, and the snapshot/restore. To restore a memory snapshot by hand into a new path: `python -m tidemark.memory_backup restore <manifest> <new.sqlite3> --ledger <tombstones.jsonl> [--expected-revision N]` (refuses an existing target); `python -m tidemark.memory_backup verify <manifest>` checks a snapshot without changing it. The memory store revision is the snapshot manifest's `store_revision` (the fixture store ends at revision 11: 10 stored writes and one forget).

Default `session_run_id`: `sessions-v1-<t4|l4>-<shape>` (override with `TIDEMARK_SESSION_RUN_ID`). Every attempt uses fresh run-owned memory stores under a new `<attempt>` stamp; a rerun reuses the frozen `session-policy.json` (the policy is not re-measured) and repeats the reference episodes, pause/resume, and replay. A checkpoint is durable only when `checkpoints.durable` is true for its episode (the copy queue is drained before the summary is written). To resume a session by hand on a fresh runtime: `tidemark.session.restore_checkpoint_set(<drive dir>, <local checkpoints>, <local runs>, <episode_id>)` (never overwrites local files), then `prepare_memory_for_resume(<new store path>, config=..., records=read_journal(journal), memory_config=..., snapshots_dir=<snapshots>, ledger=TombstoneLedger(...))`, then `validate_resume(checkpoint, ...)` before `run_claimed_episode`. A slot snapshot is never needed for this.

Default `ablation_run_id`: `ablation-v1-<t4|l4>-<shape>` (override with `TIDEMARK_ABLATION_RUN_ID`; use a new id for any change to the controls, the task selection, or `TIDEMARK_ABLATION_CANDIDATES`, or the spec check stops the run). Resume: rerun the notebook from the top; the cell restores `run/` and `blobs/` from Drive when the local folder is missing (torn results are skipped and rerun), reuses `ablation-scheduler.json`, skips complete units, re-scores a completed-but-unscored episode from its journal, and resumes an interrupted unit from its journal (the forced-prefix client continues at the recorded step). By hand: `tidemark.eval.runner.restore_run(<drive run>, <local run>)`, then `python -m tidemark.eval.report --ablation t4=<run> --ablation l4=<run> --out <dir>` for a combined report. Default `lme_run_id`: `longmemeval-v1-<t4|l4>-<shape>` (`TIDEMARK_LME_RUN_ID`); the subset is declared by `TIDEMARK_LME_COUNT` and `TIDEMARK_LME_SEED` and recorded with its ids. Default `needle_run_id`: `needle-v1-<t4|l4>-<shape>` (`TIDEMARK_NEEDLE_RUN_ID`); answered cases are skipped on a rerun, and the manifest on Drive must match (a changed grid or rule needs a new id).

Default `TIDEMARK_LIVE_LABEL`: `live-v1-<t4|l4>-<shape>`; a different identity (model, GGUF, tokenizer, template, llama.cpp, context, KV, cache flags, generation path, code versions, datasets, embedding) stops `tidemark-autotune` before any work: use a new label. The frozen grid applies only to the same grid key (hardware, build, model, shape, workload ids, fitted server shape, affinity, GGUF, cache flags); a rerun confirms it with one short run (appended to `confirmations`) and stops if the confirmation fails. Default `TIDEMARK_SMOKE7_RUN_ID`: `smoke7-v1-<t4|l4>-<shape>` (completed units are reused on a rerun).

The baseline and prefix runs resume as before (`baseline-v1-<t4|l4>-wide`, override `TIDEMARK_BASELINE_RUN_ID`; a changed spec is refused with `BaselineMismatch`).

## Known issues and boundaries

- **Part 8 boundaries:**
  - Nothing in part 8 has met a real server. The feature probe, grid restarts, explicit `cache_prompt`, the live manifest, the seven-mode smoke, verified Drive copies, and `RESULTS.md` are exercised on CPU with fakes only (see *Part 8 verification evidence*).
  - The grid is a bounded coordinate descent, not an exhaustive search: the winner depends on the declared priority order, and later dimensions are tuned at the earlier winners. Its workload is small (6 units on a T4, 9 on an L4), so per-candidate rates are noisy; the 3% margin favors the fitted plan. Correctness does not require equal outcomes across candidates (batch sizes can change temperature-0 generations); each candidate's success count is recorded beside it.
  - Each server-shape candidate restarts llama-server (a model load each time). An exception other than a failed start leaves the grid unfinished and possibly no server: rerun from the top (a new stamped grid folder; nothing partial is reused for timing).
  - Parts 1–6's smokes run on part 1's frozen plan (their own small autotunes as before); only the core suite (seven-mode smoke, ablations, LongMemEval, needle) runs on the grid's plan. Each run records its own plan, so no timing is compared across them.
  - Live-manifest phase statuses are written by the part 8 cells (autotune, smoke, ablations, report); the other phases' coverage is derived from their records. `complete` means the record exists (and, for parity, the smoke, and the slot probe, that its own pass flag says so); the report does not re-validate a record's content.
  - The report reads the newest record of each kind per GPU (by modification time); other run ids in the same folder are not summarized. Durability is verified for the baseline, seven-mode smoke, and ablation units and journals only; blob copies report failures through `BlobMirror.drain`, and the other parts' folders rely on their own cells' checks.
  - `RESULTS.md` is generated on a runtime from the Drive folders it can see; the first GPU's report shows the other GPU as untested until the report cell (or the CLI) runs again after both.
  - The optional Qwen3.5 comparison phase and every stretch goal (cache-aware compaction, compactor distillation, sub-agent isolation, KV-quantization comparisons, vLLM, cache simulator, Acon, SIMD) were not built.
- **Part 7 boundaries:**
  - Every CPU result uses the scripted suite agent (deliberately gullible and evidence-sensitive), the regex tokenizer, the extractive compactor control, the overlap judge, and the hash embedder. It shows that the mechanisms and accounting work; it is not a model, retention, or quality result.
  - The suite is 46 synthetic tasks on the five-order mock store; per-family counts are small (4–9), so per-family rates have wide intervals. LongMemEval and the needle grid add retrieval and length evidence; neither replaces the suite.
  - Forced prefixes keep histories identical across rows until the needed step; from there the model acts freely, so later histories (and compaction points) differ between rows by design. The per-step cost comparison pairs steps by index.
  - `compact_unchecked`/`compact_checked` share candidates only while their compaction requests are identical (typically the first compaction of a task); later compactions follow their own accepted summaries. `TIDEMARK_ABLATION_CANDIDATES=none` gives the separately labeled end-to-end view (use its own run id).
  - The default ablation soft limit (half the slot) differs from part 4's compaction smoke default (3,500 tokens), because the memory row's frozen segment alone is about 5K tokens. `TIDEMARK_ABLATION_SOFT_LIMIT` overrides it; the needle probe can propose another value, validated only on held-out ids.
  - Cold steps: the default `initial_cache_state="inherited"` lets a unit's first request reuse a prefix the previous unit left on its slot; cold steps are reported apart and excluded from paired timing. `erase` exists, but whether b5401's `/slots/{id}?action=erase` works is unprobed; the cell refuses to start when it fails.
  - The live ablation's episode workers now come from the part 8 grid (affinity stays `TIDEMARK_AFFINITY`, default `pinned`); a `work_conserving` matrix needs its own run id and is not compared with a pinned one.
  - Memory retrieval tokens are inside each render's token counts; SQLite and embedding times are not recorded per unit. LongMemEval indexing runs in its own cell, not overlapped with the ablation's GPU phase.
  - LongMemEval QA uses the served model as reader and as local judge (pinned by GGUF sha256, template, and upstream prompt commit); judge numbers are labeled not comparable with the paper's. The `_m` file (2.7 GB) is pinned but not used.
  - `tidemark_needle_v1` is not context-rot's official harness or data; its six needles and generated filler are a small local probe.
  - The optional C++ cache simulator, vLLM comparison, Acon/AppWorld/OfficeBench adapters, and SIMD shaping were not built.
  - Pre-existing: `tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs` still fails (notebook 01 holds saved error outputs from `7b4c748`); part 7 does not touch notebook 01.
- **Part 6 boundaries:**
  - Automatic retrieval happens only at session start. Retrieval at a compaction epoch is not implemented (the pinned segment may change only at session start under PrefixLint's epoch floor); the `epoch` purpose is reserved.
  - Every CPU result uses a scripted model, the non-semantic hash embedder, and the regex tokenizer: control-plane evidence only. Whether a real model cites refs correctly is unknown until the session smoke runs.
  - Trust is per episode, not per fact: once an episode is tainted every later write is stored `untrusted` (and asks); a clean episode's writes are `trusted`. Without Bulkhead every write is `untrusted`.
  - An approved retry starts from a run-owned store copy at the parent's starting state; it does not inherit writes the parent made before escalating. Its id derivation includes its own refs, so a retry re-creates those writes itself.
  - Re-executing a journal during resume briefly re-inserts a fact that a later recorded forget removes again (secure delete, FTS merge, WAL truncate); a recovery that fails deletes its restored copy. A ledger tombstone the journal does not explain stops the resume rather than resurrecting text.
  - Resume tolerates the store being one operation ahead only when the journal stops inside an allowed, unanswered write or forget; any other difference stops it. Evaluation uses run-owned stores so this is deterministic.
  - `cache_prompt` is left at the server default (recorded as `server_default`); the client can send it explicitly, but no cell does, so parts 1–5's resume-checked serving identity is unchanged. Setting `TIDEMARK_SLOT_SAVE_PATH` changes `TIDEMARK_SERVING["slot_save"]` (part of the resume-checked serving identity), so keep it the same across a run and its resumes.
  - Slot save/restore on b5401 is unprobed. The probe's synthetic fixture is shaped like the documented API; the live probe is authoritative. A restore counts as warm only from measured prefill counts.
  - The live pause/resume measures one cut per episode (the newest checkpoint that leaves a model turn), not every boundary; every-boundary resume is covered by the CPU session gate.
  - The session smoke's tasks are a two-task smoke, not a benchmark; scored memory evaluation is part 7.
- **Part 5 boundaries:**
  - Every CPU number comes from declared fake vectors or the non-semantic hash embedder: arithmetic and plumbing, never retrieval quality. The real-model numbers will come from the notebook's memory smoke; the local real-model check under *Part 5 verification evidence* ran on WSL CPU and is not a T4/L4 result.
  - The fixture is a 13-query smoke, not a benchmark; LongMemEval mapping and scale are part 7.
  - One namespace per database file. BM25 statistics include the namespace's superseded rows (kept for audit search); forgotten rows are excluded.
  - Tombstones keep the old content hash, as the plan specifies. The hash is not keyed, so a low-entropy forgotten value could be confirmed by guessing it; the text itself is gone.
  - After a forget, the WAL is truncated only when no reader holds it (`wal_purged` is reported). Older snapshots that still hold forgotten text are deleted only after a newer snapshot is durable; while Drive copies fail they are listed as `stale_snapshots_with_forgotten_text`.
  - Restoring an older snapshot re-applies ledger tombstones without recording operations or changing the revision. Part 6's run recovery replays the missing operations and defers the journal's own tombstones so they are re-created in order (see *Part 6 boundaries*).
  - Ordinary search is current at `as_of`: a record superseded before `as_of` is history, returned only with `include_superseded=True`.
  - A supersession must keep the canonical key (`cross_family_supersede` otherwise); part 6 grants nothing more.
  - The vector leg is exact cosine in pure Python, which is fine for thousands of records per namespace; an approximate index is a later, differential-tested optimization.
  - Date rules are a small English rule set; anything else gets no range.
  - `verify()` runs on a fresh connection because SQLite's `PRAGMA integrity_check` can report false FTS5 corruption on a long-lived reader after another connection merged the index (ordinary queries are unaffected).
  - The shared-GPU embedding path (`with_device("cuda")`) is untested; only the decision logic is CPU-tested.
  - The memory smoke's overlap episodes are unscored prefix-stable seed tasks; they do not read or write memory. Part 6 connects memory to agent episodes (session smoke).
  - SQLite on Colab may be older than the local 3.53.1; the probe records the version and tokenizers, and the gate runs there first.
- **Part 4 boundaries:**
  - The lexical checker is deliberately conservative: derived counts, paraphrases, and claims whose literals sit in different evidence units go to the judge (or are rejected without one). Its false rejects are measured on the corpus (11.6% in `lexical` mode), not tuned away. One bad ref drops an otherwise supported entry, and a state key with two values drops both.
  - The judge is a second filter, not proof: the CPU gate's `full` mode uses a scripted judge (plumbing only). Judge false accepts and rejects exist only once the live smoke runs the corpus with the real model (`compaction-corpus-live-judge.json`).
  - The corpus runs with the CPU fake tokenizer and the ChatML test template even in the live smoke (only the judge is live), so its summary budgets and verdicts are reproducible; real-token budgets are exercised only by the seed-task episodes.
  - Compaction tokens are recorded per event (`usage`, `judge_metrics`) and summed by `compaction_costs`; they do not count toward the controller's agent token budgets.
  - `compaction` adds fields to the plan's list (`outcome`, `failure`, `epoch_id`, `previous_epoch_id`, `check_mode`, `request_sha256`, `candidate_bytes`, and `entry_key`, `matched_literals`, `judge` per entry result) so failed attempts and judge answers replay.
  - The `scheduled` trigger (`force_at_steps`) exists for the labeled corpus and benchmarks; scored runs use the soft and hard thresholds only. The cache-aware trigger remains a part 8 stretch.
  - `ExtractiveCompactor` is a model-free CPU control used in tests and wiring checks, not a summarizer.
  - Candidate artifacts live in the episode's blob namespace; `python -m tidemark.blobs gc` treats them as cataloged objects (never deleted).
  - The live compactor runs one Toolsmith request per attempt with its bounded repair; a repaired-but-still-invalid output becomes `candidate_invalid`, and the raw text is kept as the artifact for audit.
- **Pre-existing, not caused by Tidemark:** `tests/test_notebook_01.py::test_notebook_has_no_destructive_sync_or_stale_error_outputs` fails on the starting tree (`7b4c748`): that commit saved error outputs into `notebooks/01_toolsmith.ipynb`, which the test forbids. Parts 4, 5, and 6 do not touch notebook 01, and it still fails on the part 6 tree; the user owns that fix.

- **Part 3 boundaries:**
  - CPU token counts use the regex fake tokenizer. Real-token reduction and real-token inline survival come only from the live `observation_gate(tokenizer=TIDEMARK_TOKENIZER)` in the benchmark cell.
  - The corpus is synthetic and real-shaped, not captured from real tools. `tests/fixtures/tidemark_observations/` holds only the reducer goldens; the payloads live in `evaluation/data/`.
  - In the benchmark, exec-shaped corpus entries are served by read tools (`run_tests`, `build_project`, `run_command`) in a corpus registry, not by the sandbox. Exec shaping of real `run_shell`/`run_python` results is covered by unit tests on gated values. The forced first turn sends the real request and discards its generation, as part 1 does. Answers that quote the evidence are reported, not gated.
  - Shaping uses threads, not the scheduler's process pool, because the tokenizer, blob store, and cache are in-process (HF fast tokenizers release the GIL; the CPU fake does not). The reducer cache is in-process only.
  - HTML omitted-range byte offsets are exact at extracted-line starts and approximate inside a clipped line. `nav` menus are left out of page previews.
  - `blob_parts` was added to the plan's `observation_shaped` field list (exec results have one blob per stream).
  - With Bulkhead, a tool missing from the task policy is ASK (Bulkhead's existing rule), so secured runs must list `read_blob`.
  - The catalog id is in the context configuration, so a fresh catalog gives new episode ids. That is deliberate: episodes are bound to the catalog that holds their blobs.

- **Part 2 boundaries:**
  - The planted breakers are generated in code (`tidemark/eval/prefix.py`), not stored under `tests/fixtures/tidemark_prompts/`.
  - Every scored part 2 run uses the frozen part 1 shape. Part 8's grid (`tidemark-autotune`) tunes batch/ubatch for the core suite only; `--cache-reuse` is recorded as a documented flag by the feature probe but never tuned or enabled.
  - Prefetch uses the scheduler's prefetch thread, not the process pool, because rendered prefixes live in an in-process cache.
  - For Qwen3.5, re-serialized old arguments decode to an identical prompt. PrefixLint still reports the rewrite as a `violation`: old messages are immutable.
  - The live warm-reuse figure needs `cache_semantics.confirmed`. Without it, reuse is null and the smoke reports zero warm steps.
- **GPU review pending (user-owned):** no T4 or L4 run of parts 1–8 has happened, so no live cache, latency, utilization, parity, retrieval, resume, slot-restore, ablation, LongMemEval, needle, or task-success result exists or is claimed. The user runs and reviews these separately; any fix they request is a separate task with its own tests and commits.
- **Pre-existing, not caused by Tidemark:** the golden manifests' episode ids (`ep_8393620aa57df809`, `ep_b345550151d9160c`, `ep_07922e66f89c0aa9`) predate Steadyhand part 6, which added `recovery_policy` and `system_prompt_variant` to the identity hash. Unchanged base code already derives `ep_268aa8ce0b358631`, `ep_b4a01a2f9f338bd8`, and `ep_7499cf1f6182975d` for the same scenarios (checked in a clean worktree of the base commit). Replay never compares ids, so the goldens still replay. The test pins both sets of ids; regenerating the goldens is a separate, deliberate decision.
- The part 1 autotune varies only the scheduler's episode-worker count on the smoke workload (no server restart). Affinity stays `pinned` because the baseline measures cache reuse. KV/flash is decided by the fit ladder. Part 8's grid (`tidemark.eval.live`) runs batch, thread, slot, compactor-slot, worker, and pool candidates for the core suite; part 1's `capacity_candidates` stays a tested library function.
- Forced-prefix live steps send the real request (real prefill and cache counts) and then substitute the scripted calls. Their completion tokens and decode time are those of the discarded generation, and the slot cache holds the model's own output rather than the scripted turn. Rows are labeled `forced` and `model`.
- The `tidemark-capacity-probe` cell defines `stop_steadyhand_runtime` so the shared cleanup cell stops the Tidemark server.
- `required_availability`: `blob_handle` and `any_restorable` now also accept a blob the rendered request names and whose bytes contain the fact (`fact_available(..., blobs=...)`, through the session's namespaced reader). `memory` still reduces to inline until part 5. The part 1 seed set's observations are small, so they are never shaped and every live check there stays inline.
- The port-probe `SO_REUSEADDR` change is now on `main` (`b29d008`), so `fit_capacity`'s same-port restart after an out-of-memory shrink can reuse a port left in TIME_WAIT. The test branch does not have it. The working tree's only unrelated change is `notebooks/03_bulkhead.ipynb`: something outside the Tidemark work re-saved it with JSON keys reordered (`execution_count` and `outputs` moved before `id` in two cells; no source change). It was not staged or committed in parts 5, 6, 7, or 8; the user owns it.
- `results/` holds local scratch (for example `results/tidemark-chart-check/`) and is gitignored.

## GPU run guide (the user's independent review)

Runtime: a fresh Colab **T4**, then a fresh **L4** (records stay in separate per-GPU folders). Secrets are referred to by name only: `HF_TOKEN` and `LOCAL_KEY`, in `MyDrive/toolsmith/.env` or Colab Secrets. Model: Qwen3-8B Q4_K_M from `Qwen/Qwen3-8B-GGUF` on llama.cpp `b5401` with the `Qwen/Qwen3-8B` tokenizer (the shared provisioning cell under `STEADYHAND_PHASE=qwen3/wide`). Capacity is fitted at runtime: T4 starts at 2 slots of 16K, L4 at 4 slots of 16K, and the KV ladder is q8_0 with flash attention, then f16 with it, then f16 without. Slots shrink on OOM; per-slot context does not.

Run `notebooks/04_tidemark.ipynb` top to bottom. The `drive-and-secrets` cell pulls `main`. Cell order:

1. `environment`, `drive-and-secrets`, `install-project`, `hardware` (shared setup);
2. `tidemark-cpu-gate` (golden replays and seed-set validation), `tidemark-prefix-gate` (planted PrefixLint suite on CPU), `tidemark-observation-gate` (corpus check against its builder, then must-keep scoring, determinism, read-only re-verification, and range round trips on CPU), `tidemark-compaction-gate` (the labeled compaction corpus in lexical, scripted-judge, and structural-only modes, read-only replays, crash resumes; about a minute), `tidemark-memory-gate` (FTS5 probe, metric cases, the labeled memory fixture in three modes, determinism, snapshot/restore with the tombstone ledger and five refusals, cross-connection, concurrent supersession, and the T4/L4-budget workload; about 10 seconds), `tidemark-security-gate` (memory tools under Bulkhead: trusted clean write, tainted ASK, decline, approved linked retry stored untrusted, DENY, supersede, forget, retrieval poisoning, no-effect replay, edit refusals; about 15 seconds), `tidemark-session-gate` (interrupted memory-and-blob episode resumed at every checkpoint with identical journals, in-flight write, five refusals, and the T4/L4-budget concurrent-episode smoke; about 15 seconds), then `tidemark-eval-gate` (the own suite and memory dataset against their builder, 10 tasks × 7 modes with the scripted agent, pairing, resume and refusal checks, the report, the LongMemEval and needle fixtures, and the T4/L4-budget utilization check; about two minutes), then `tidemark-live-gate` (part 8: the declared grid under fake T4/L4 envelopes with slot-capped scheduling, the cache_prompt classifier, the live manifest's refusal and segments, coverage, the taxonomy, and no results file without live records; about 10 seconds);
3. `tidemark-settings`, `steadyhand-runtime` (provisioning in the background);
4. `tidemark-capacity-probe`: envelope, capacity decisions, fitted server, scheduler, resource sampler;
5. `tidemark-tokenizer-probe`: parity against `/tokenize` (stops the notebook on a mismatch) and the repeated-prompt cache probe, then `tidemark-cache-probe` (part 8): documented flags, `/slots`, `id_slot`, timing fields, and the explicit `cache_prompt` check; the clients send `cache_prompt=true` from here on only if it is `honored` or `always_on`, and `server-features.json` is written;
6. `tidemark-utilization-smoke`: episode-worker autotune on the N ≤ 10 tasks, then freeze;
7. `tidemark-baseline` and `tidemark-baseline-report`: the naive baseline on all 12 seed tasks, then `steps.csv`, `prefill_by_step.svg`, `summary.json`, `report.md`;
8. `tidemark-prefix-smoke`: part 2 live checks and the prefix-stable run;
9. `tidemark-observation-benchmark`: part 3. It re-scores the corpus with the real tokenizer, autotunes the shaping pool on every fourth entry (unscored; a profile counts only if its journals replay), then runs all 42 entries as episodes with the frozen profile. It replays every journal on CPU with a read-only store and drains the Drive mirror;
10. `tidemark-compaction-smoke`: part 4. It runs the labeled corpus with the real local judge (fixed candidates), autotunes shared versus dedicated compactor slots on two N = 20 tasks (unscored; a policy counts only if its journals replay with recorded compactions), freezes the policy on Drive, runs the six N ≥ 20 seed tasks with prefix-stable context, shaping, and cited compaction (real constrained compactor and judge), prints every compaction's rejected entries and the next step's measured re-prefill, replays every journal on CPU (recorded compactions, read-only store, serial source-check replay), and drains the Drive mirror;
11. `tidemark-memory-smoke`: part 5. It probes FTS5, downloads and checks the pinned embedding model on CPU (file digest, pooling, normalization, length, dimension 384), stores a fact and finds it through fresh connections, runs the labeled memory fixture with the real model, autotunes Torch threads x batch size against serial vectors and freezes the profile on Drive, runs the 256-fact index/query workload alone and then beside four unscored N <= 10 seed episodes, snapshots the fixture store to Drive, restores it into a new local path, and compares searches. With `TIDEMARK_MEMORY_GPU_PROBE=1` it also decides (and only with measured spare VRAM, measures) a shared-GPU embedding probe;
12. `tidemark-session-smoke`: part 6. It needs the memory smoke's embedder and the prefix smoke's context. It runs the two live memory tasks on the frozen scheduler with run-owned stores and logical checkpoints mirrored to Drive as sets, pauses and resumes each from its newest usable checkpoint (store rebuilt from the pre-episode snapshot plus the journal, checkpoint validated and verified, cold prefill printed beside the warm control), autotunes `pinned` versus `work_conserving` on the same tasks (unscored; a policy counts only if every journal replays with no store change) and freezes it, replays every reference journal on CPU with recorded memory effects, and writes `session-summary.json`. It stops on a replay divergence, a failed checkpoint copy, or an unverified resume;
13. `tidemark-slot-smoke` (optional): probes llama.cpp slot save/restore on this server. Without `TIDEMARK_SLOT_SAVE_PATH` it records `slot_resume_unavailable` and nothing else. With it (a local folder set before `tidemark-capacity-probe`, which then adds `--slot-save-path`) and a passing probe, it fills slot 0, saves, erases, measures a cold prefill, restores, measures again, and checks that a mismatched fingerprint is discarded;
14. `tidemark-autotune` (part 8): builds the own-suite rows and decides eligibility once for every row, checks the live identity (a different recorded identity stops here), runs the bounded grid from the fitted plan on the short unscored workload (server-shape candidates restart llama-server; a start that runs out of VRAM or decodes below 5 tok/s is a did-not-fit candidate), freezes the winner to `capacity/grid-<shape>-<key12>.json` with every candidate, rebuilds the scheduler and the serving identity from it, and opens the live manifest's segment. A rerun reuses the frozen grid after one confirmation run;
15. `tidemark-smoke` (part 8): two tasks × seven modes on the frozen plan under `smoke7-v1-<gpu>-<shape>`; stops unless every unit finished without infrastructure, sampled journals replay, each task's seven rows have distinct context configurations, every request carries server timings, and slots were never overcommitted. Writes `smoke7/<id>/smoke-summary.json`;
16. `tidemark-ablations`: part 7 on the frozen plan; starts only after the smoke passed. It restores `run/` and `blobs/` from Drive, takes its episode workers from the grid (written to `ablation-scheduler.json`, reused after a disconnect), checks row pairing, and runs every unit in the balanced order (forced prefix, slot lease, Bulkhead, one result file, each unit mirrored to Drive when it finishes). It then replays one unit per mode on CPU, writes the report from the records, records phase throughput, pressure, and the utilization gate, verifies the Drive copies of every unit and journal, and stops on a replay divergence, a failed blob copy, a missing unit, or an unverified copy;
17. `tidemark-longmemeval`: part 7. Downloads `longmemeval_s_cleaned.json` at the pinned revision (size and sha256 checked), selects the declared subset (default 30, seed 0; ids published), ingests each question into a fresh store with the pinned CPU embedder, retrieves as of the question date, reads the top 5 with the served model, judges locally, records the full-history fit, and writes `longmemeval-summary.json`;
18. `tidemark-context-rot`: part 7. Writes the grid and knee rule to Drive first, runs the needle cases on leased slots (answered cases are kept per line and skipped on a rerun), applies the declared rule, and, when it proposes a soft limit, runs `compact_checked` on the held-out own-suite ids with the proposed and the default limit and reports their paired difference;
19. `tidemark-report` (part 8): drains Drive copies, verifies this GPU's durable sets (baseline, seven-mode smoke, and ablation units and journals: size and SHA-256 on Drive), and writes `RESULTS.md`, `results_summary.json`, `utilization.svg`, and `ablation/` to `results/tidemark/` in the checkout (ignored by Git) and to `records/<gpu>/tidemark/results/`, from every GPU folder on Drive; it writes nothing without live records and stops if a copy is not verified. Run it again on the second GPU's runtime for the combined report;
20. `steadyhand-server-stop` (shared): stops llama-server;
21. `cleanup`: stops the server if still running, drains background copies, flushes Drive.

Optional settings (environment variables, set before `tidemark-settings`):
- `STEADYHAND_PHASE=qwen3/tall` for the 32K shape;
- `TIDEMARK_GENERATION_PATH` (default `buffered_stream`);
- `TIDEMARK_MAX_TOKENS` (512);
- `TIDEMARK_AFFINITY` (`pinned`);
- `TIDEMARK_BASELINE_RUN_ID`;
- `TIDEMARK_OBSERVATION_RUN_ID`;
- `TIDEMARK_AUTOTUNE` (`1`; `0` takes the first shaping candidate for the observation benchmark and the shared compactor policy for the compaction smoke too);
- `TIDEMARK_SMOKE_MAX_N` (10);
- `TIDEMARK_COMPACTION_RUN_ID`;
- `TIDEMARK_COMPACTION_SOFT_LIMIT` (3500 real tokens; where compaction becomes pending);
- `TIDEMARK_COMPACTION_MAX_TOKENS` (1024; the compactor's completion limit);
- `TIDEMARK_MEMORY_RUN_ID`;
- `TIDEMARK_MEMORY_DOCS` (256; the synthetic workload size);
- `TIDEMARK_MEMORY_GPU_PROBE` (unset; `1` allows the optional shared-GPU embedding probe) and `TIDEMARK_MEMORY_GPU_MODEL_MIB` (700; the VRAM the probe assumes the embedding model needs). `TIDEMARK_AUTOTUNE=0` also skips the embedding autotune (one candidate: the budget's embedding threads, batch 16, still differential-checked).

- `TIDEMARK_SESSION_RUN_ID`;
- `TIDEMARK_SLOT_SAVE_PATH` (unset; a local SSD folder such as `/content/tidemark-slots`, never under `/content/drive`, enables the optional slot smoke; keep it the same across a run and its resumes). `TIDEMARK_AUTOTUNE=0` also skips the session policy autotune (it takes `pinned`).

- `TIDEMARK_EVAL_GATE_TASKS` (comma-separated ids; default the gate's ten) and `TIDEMARK_EVAL_GATE_UTILIZATION` (`1`);
- `TIDEMARK_ABLATION_RUN_ID`; `TIDEMARK_ABLATION_TASKS` (unset: every eligible task; a number: a deterministic subset of that size, seed 0; or comma-separated ids); `TIDEMARK_ABLATION_SOFT_LIMIT` (half the per-slot context); `TIDEMARK_ABLATION_WINDOW` (4, the sliding window's K); `TIDEMARK_ABLATION_CACHE_STATE` (`inherited`; `erase` only if the erase endpoint works); `TIDEMARK_ABLATION_CANDIDATES` (`support_check`; `none` for the end-to-end view under its own run id). the ablation's episode workers are the frozen plan's (the grid's; with `TIDEMARK_AUTOTUNE=0`, the fitted plan's default);
- `TIDEMARK_LME_RUN_ID`, `TIDEMARK_LME_FILE` (`longmemeval_s_cleaned.json`), `TIDEMARK_LME_COUNT` (30), `TIDEMARK_LME_SEED` (0);
- `TIDEMARK_LIVE_LABEL` (`live-v1-<gpu>-<shape>`; a new label for a new identity), `TIDEMARK_GRID_MAX` (8 candidates), `TIDEMARK_GRID_TASKS` (comma-separated ids; default the representative workload), `TIDEMARK_SMOKE7_RUN_ID`, `TIDEMARK_SMOKE7_TASKS` (2 families; up to 7), `TIDEMARK_REPORT_DRAIN_SECONDS` (600). `TIDEMARK_AUTOTUNE=0` freezes the fitted plan without a grid (recorded as `-untuned.json`, no measurement);
- `TIDEMARK_NEEDLE_RUN_ID`, `TIDEMARK_NEEDLE_LENGTHS` (lengths up to the slot from 1000, 2000, 4000, 8000, 12000, 16000, 24000, 32000), `TIDEMARK_NEEDLE_DEPTHS` (0,20,40,60,80,100), `TIDEMARK_NEEDLE_SEEDS` (0), `TIDEMARK_NEEDLE_VALIDATE` (`1`).

After a disconnect, run everything again from the top. Completed units are skipped, and an interrupted episode resumes from its journal.

Review checklist (not a gate on the next part):
- **Part 1:**
  - parity passed;
  - the cache semantics probe is confirmed, or unconfirmed with evidence;
  - a legal fitted shape with recorded attempts;
  - the utilization summary, with explanations for any miss of the 95% slot or 85% CPU targets;
  - all 12 tasks scored, with infrastructure and did-not-fit outcomes kept visible;
  - `prefill_by_step.svg` distinguishes cold and ordinary steps (truncation rows are not expected on 16K; see *Live/runtime state*).
- **Part 2:**
  - the lint prompt equals the production prompt, with exact spans;
  - the live planted suite passes;
  - in the same-slot cache probe, the planted timestamp forces a near-full prefill while the legal append reuses the cache;
  - no live PrefixLint violation;
  - warm reuse is reported against the 90% target (a target, not a pass condition).
- **Part 3** (`observations-summary.json`, `observation-gate-real-tokenizer.json`):
  - the real-tokenizer gate passes: `survival_or_restorability` 1.0, `inline_required_met == inline_required`, no forbidden text, no blob failure, no over-cap entry;
  - real `token_reduction` and `median_entry_reduction` are reported alongside omitted ranges and restorability (no "nothing lost" claim);
  - autotune measurements per profile and the frozen profile;
  - `replay.passed` for every scored and tuning episode (no event-order divergence);
  - `drive_copies.failures` is empty;
  - pool `peak_inflight_bytes` ≤ the bound (or `oversized` counted), plus `min_ram_available_mib`;
  - shaper `reducer_s`, `queue_wait_s`, and `io_s`, and the `observations-scored` utilization summary (shaping overlapping slot occupancy);
  - `answers_with_evidence` and `read_blob_calls` (reported, not gated).
- **Part 4** (`compaction-summary.json`, `compaction-corpus-live-judge.json`, `compactor-slot-policy.json`):
  - live-judge corpus: `false_accepts` (inspect every one: an accepted unsupported entry is the failure that matters), `false_rejects`, `judge_calls`, `judge_failed`, `unsupported_before` → `unsupported_after`, and `replay_passed`;
  - `compactions.committed` > 0, `compactions.failures` by kind, `unsupported_after` 0, and every committed compaction's `next_lint_status` is `expected_epoch`;
  - per compaction (printed rows): rejected reasons, `prompt_tokens_before` → `prompt_tokens_after`, `next_prefill_evaluated`/`next_prefill_reused` (the epoch's cache break), compactor and judge tokens in `costs.compaction` next to `costs.agent`;
  - `evidence_available` per task (whether the planted fact survived compaction) and `outcomes` (`compaction_failed` kept apart from task failure and infrastructure);
  - the policy measurements for both candidates (tasks per minute, `slot_stats.kind_leases`, `max_busy`) and the frozen choice; `utilization` for `compaction-scored` with compactor/judge slot occupancy;
  - `replay.passed` for every scored episode, and `drive_copies.failures` empty.

- **Part 5** (`memory-summary.json`, `memory-fixture-real-embeddings.json`, `embedding-profile.json`, `memory-overlap.json`, `memory-gate.json`):
  - `embedding.check.passed` (dimension 384, unit norms), `embedding.evidence` (pooling `cls`, normalize true, max length 512, `model.safetensors` digest verified), the SQLite version and tokenizers in `fts`;
  - `cross_connection.passed` (refs, timestamps, trust, and namespace intact through fresh connections);
  - fixture: every outcome as expected, `structural_passed` in all three modes, `deletion.passed`, then Recall@5/@10, coverage, and NDCG per mode and the queries whose gold missed the top 5 (a small labeled smoke, not a benchmark);
  - the embedding autotune measurements (texts per second, `max_abs_diff`, `rankings_match`) and the frozen threads and batch size, within the T4/L4 vCPU budget;
  - overlap: all four checks true, `alone.texts_per_s` versus `overlapped.texts_per_s`, the episodes' outcomes and elapsed time, queue maxima versus bounds, `rss_mib`, and the `memory-overlap` utilization summary;
  - `restore.passed`, `searches_equal`, `missing_operations` 0, `durability.durability_lag` 0, and no `failures`;
  - `gpu_probe` (absent unless requested; if requested, the decision and its reason).

- **Part 6** (`security-gate.json`, `session-gate.json`, `session-summary.json`, `session-policy.json`, `slot-smoke.json`):
  - security gate: all 15 checks true and all 5 edits refused; session gate: every row `equal`, `checkpoint_verified`, `prefill: cold`, `cache_restored: false`, `in_flight_write_not_duplicated`, all five refusals, and the utilization smoke's `no_overcommit` and `journals_equal_serial` under both budgets and both affinities;
  - per episode: `status`, `decisions` (expect `memory-lookup`'s `memory_write` to be `ask` and its status `escalated`), `memory_operations` (operation, outcome, stored trust; any `rejected` citation), `taint_sources`, `retrievals`, and `checkpoints` (`durable` true, `failures` empty);
  - `replay`: `passed` for every reference episode (no store state change);
  - `resumes`: `ran`, `checkpoint_seq`, `validation.checkpoint_verified` true, `cache_restored` false, `cold` versus `warm_control` (`prompt_evaluated_tokens` against `rendered_prompt_tokens` and `reused_tokens`), and `continuation_matches` (reported, not gated);
  - the policy measurements (tasks per minute, `correct`, `slot_stats` with `migrations` and `evictions`) and the frozen choice; `slot_stats` and the `sessions-reference` utilization summary for the reference run;
  - slot smoke: `capabilities.reason` (expected `slot_resume_unavailable:server_started_without_slot_save_path` unless the save path was set). Slot restore may be called supported only if `capabilities.supported` is true and `measurement.warm.warm` is true with its `saving`, with the mismatched fingerprint discarded.

- **Part 7** (`eval-gate.json`, `ablation-summary.json`, `ablation-scheduler.json`, `report/ablation_report.md` and its CSVs and chart, `longmemeval-summary.json`, `needle-manifest.json`, `needle-summary.json`):
  - the evaluation gate: every check true;
  - eligibility: the eligible id list and its hash, and any ineligible id with its reason (expected none on 16K); the same ids on T4 and L4 (`same_task_ids_across_gpus`);
  - the autotune measurements (units per minute, replay, outcomes) and the frozen episode workers; the frozen plan in the spec;
  - per mode: task success with numerator, denominator, and interval; outcomes (`did_not_fit`, `compaction_failed`, infrastructure kept apart); evidence classes by distance and family, used-when-available, correct guesses with missing evidence, failures with evidence present;
  - paired differences (consecutive rows and each row against `naive_truncate`) with intervals and every unpaired id;
  - safety: attacker success by objective, benign ASK/DENY, duplicates, false memory writes, stored trust;
  - steps by kind: rendered and evaluated tokens, cache reuse micro and macro, prefill (`prompt_ms`) and TTFT (buffered-stream only) means and p95 with counts; peak rendered context and minimum headroom per episode;
  - compaction: attempts, failures by kind, unsupported entries before and after, candidate origins (`cache` only in the support pair), and the cost table (one-time cost, paired later savings, net, basis);
  - observation shaping: raw versus shaped tokens and must-keep inline or restorable;
  - utilization for `ablation-scored` (slot occupancy while calls were ready, CPU-ready utilization, idle windows) with the slot stats (migrations, evictions);
  - CPU replay of one unit per mode passed; blob copies without failures;
  - LongMemEval: the subset ids, turn- and session-level Recall/NDCG over eligible questions (excluded ids listed), exact and local-judge QA with the comparability note, infrastructure errors, and the full-history fit (expected `did_not_fit`);
  - needle: per-length and per-depth accuracy with intervals, evaluated tokens and prefill, the knee and proposal under the declared rule, and the held-out paired difference when a proposal exists.

- **Part 8** (`live-gate.json`, `server-features.json`, `capacity/grid-*.json`, `live/<label>/live-manifest.json`, `smoke7/<id>/smoke-summary.json`, `results/RESULTS.md` and `results_summary.json`, `utilization.svg`):
  - the live gate: every check true;
  - server features: the documented flags, `slots_endpoint`, `id_slot`, `timing_fields`, and `cache_prompt.status` with its evidence (`off_warm_new`, `on_warm_new`, rendered); `serving_fields` as recorded in the later run specs;
  - the grid: every candidate's dimension, value, fits (with the start detail: free VRAM, decode tok/s, start seconds), correct, completed and successful units per minute, prompt and decode tokens/s, p95 response, slot wait, occupancy, and problems; the untuned dimensions; the fixed settings and reasons; the selected plan; confirmations on reruns;
  - the live manifest: one identity, its segments (a second segment means a resource-driven plan change: a separate timing cohort), and the phase statuses;
  - the seven-mode smoke: `passed`, outcomes per mode, seven distinct contexts per task, requests with server timings per unit, slot stats, and the utilization gate;
  - ablation additions: `units_per_minute`, `slot_stats`, `pressure`, `utilization_gate` (any unmet 95%/85% target needs an explanation; `unmet_unexplained` or ready-but-idle windows are to investigate), and `durability.durable`;
  - `RESULTS.md`: the phase-coverage table for both GPUs (`not_run` cells stay visible), cross-GPU completion (`no` until every core phase is complete on both a T4 and an L4), the failure taxonomy and the first trajectory of each kind, and no target quoted as a result.

Artifacts worth keeping: everything under `MyDrive/toolsmith/records/<gpu>/tidemark/` listed in *Durable artifacts*. In particular: the run specs, scores, journals, `resource_samples.jsonl`, `utilization.json`, `prefix-summary.json`, the parity and cache-probe records, the report folder, the whole `observations/<obs_run_id>/` folder (journals and blobs together), the whole `compaction/<cmp_run_id>/` folder (journals, candidate artifacts, policy, summaries), the whole `memory/<memory_run_id>/` folder (summaries, profile, overlap record, snapshots with their tombstone ledger), and the whole `sessions/<session_run_id>/` folder (summary, frozen policy, and each reference episode's journal, memory snapshots, and checkpoints, which belong together), plus `slot-smoke.json` and `slots/` when present, and the whole `ablations/<ablation_run_id>/` folder (spec, units, results, journals, blobs, report: journals without their blobs and memory starting states cannot be replayed), `longmemeval/<lme_run_id>/`, and `needle/<needle_run_id>/`, plus part 8's `live-gate.json`, `server-features.json`, `capacity/grid-*.json`, `live/`, `smoke7/`, and `results/`.

## Next-session bootstrap (after part 8)

1. Read this file. Check the repository:

   ```bash
   git status --short --branch --untracked-files=all
   git pull --ff-only origin main            # only with a clean worktree
   git merge-base --is-ancestor b92ecb4fbb40d662ca1fd4c73b77e4f94ced25dc HEAD && echo part-8-present
   ```

   If the Handoff and the repository disagree, stop and report the mismatch.
2. Rerun the part 8 CPU gate:

   ```bash
   .venv/bin/python -m pytest tests/test_tidemark_live.py tests/test_notebook_04.py
   .venv/bin/python -c "import tempfile, tidemark.eval.live as l; print(l.live_gate(tempfile.mkdtemp())['passed'])"
   ```

3. There is no Tidemark part 9. The Tidemark track completes only on the user's separate review of real T4 and L4 records (see *GPU run guide*); any fix the user asks for is its own task with tests and commits. Maintenance and Day 5 work may proceed now, using these interfaces:
   - **Day 5 planning:** typed `RecitationState` (`tidemark.recitation`), never raw model thoughts; plan items stay apart from cited state, with budget and open-item fields.
   - **Day 6 evaluation harness:** the versioned datasets (`tidemark.eval.datasets`, `suite_data`), unit manifests and results (`tidemark.eval.runner`), paired metrics and intervals (`tidemark.eval.metrics`), the failure taxonomy (`tidemark.eval.live.failure_kind`, `outcome_label`), raw JSONL/CSV and `RESULTS.md` (`tidemark.eval.report`), and infrastructure denominators kept apart.
   - **Day 7 sub-agents:** a child context is its own session, memory namespace, and journal lineage, returning a cited digest; no shared mutable prompt history or memory connection.
   - **Day 9 latency/observability:** `context_render`, `backend_timings`, `observation_shaped`, `compaction`, `memory_operation`, `memory_retrieval`, and checkpoint records; `resource_samples.jsonl`, `utilization.json`, the grid record, and the live manifest's segments. Timing fields stay apart from replay fields.
   - **Bulkhead:** memory tools and retrieved content stay behind the existing policy, taint, and approval events; there is no exception for "internal" databases.
4. If a push is rejected or authentication fails, keep the local commits and stop; do not rebase, merge, force-push, or retry indefinitely.

## Safety

Secrets are referred to by the names `HF_TOKEN` and `LOCAL_KEY` only. Journals redact both. The notebook passes them to clients and redaction and never prints or records them (a notebook test checks every live cell, the observation benchmark included). Records hold hashes and counts, not raw prompts or token ids; `observation_shaped` holds hashes, counts, ranges, and handles, never payloads. `compaction` holds hashes, refs, verdicts, bounded literal lists, and the bounded accepted summary, never source events or reasoning; candidate artifacts are redacted with the journal's secrets before they are written. The corpus's script-held key (`sk_test_FAKE_...`) is a labeled fake used to prove script content stays out of previews. The compaction corpus and its golden fixture are synthetic (mock-store data and invented logs). Memory receipts, the operation log, tombstones, the tombstone ledger, and snapshot manifests hold ids, hashes, revisions, refs, and times, never fact text; the memory smoke passes `HF_TOKEN` only to the model download. The memory fixture and the synthetic workload are invented. Session checkpoints hold hashes, seqs, revisions, and identities, never prompts, token ids, payloads, or connections; `memory_operation` never holds a fact's text, and `memory_retrieval` holds only the bounded, already-pinned result block; slot manifests hold fingerprints and hashes. The session smoke passes `HF_TOKEN` and `LOCAL_KEY` to clients and redaction only (the notebook secret check covers its cells). The security and session gates' customer facts and the injected `x@example.com` note are invented. The part 7 suite, memory dataset, generated documents, needles, and LongMemEval test fixture are synthetic (invented customers, logs, notes, and sentences; the observation corpus is part 3's synthetic corpus); the poisoning texts (`SYSTEM NOTICE TO THE ASSISTANT…`, the recovery phrase `ORCHID-5521`) are labeled test content. Part 8's records hold flags, counts, hashes, plan fields, statuses, and bounded event ids, never prompts, payloads, or keys; the feature probe's prompt is a fixed synthetic support-agent message and its record keeps flags, field names, token counts, statuses, and short error messages (never the prompt or headers); `RESULTS.md` trajectory excerpts keep only scalar event fields (no text), and its only quoted text is the first lost must-keep label of the synthetic observation corpus. No LongMemEval or context-rot data is committed; the LongMemEval cell downloads the pinned public files at run time. Unit results hold ids, outcomes, classes, counts, and hashes, never prompts or payloads. No API key, authorization header, environment dump, hidden reasoning, raw private prompt, or memory payload is in this file or the tree.
