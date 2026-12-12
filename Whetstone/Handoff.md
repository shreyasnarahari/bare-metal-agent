# Whetstone Part 2 pre-GPU handoff

**pushed_acceptance_pending** · [Verified traces, renderer and loss mask](02-verified-traces-renderer-and-loss-mask.md) · 2026-12-12 12:09 UTC

No live T4 or L4 run has been performed. M0, real 200-episode M2 parity, the 1–3k verified own-episode M3 target, training and all model-quality results remain pending.

## Publication

- Branch `main` on `origin` at `https://github.com/shreyasnarahari/bare-metal-agent.git`. Verify the published handoff with `git ls-remote origin refs/heads/main` against `git rev-parse HEAD`.
- Original base and previous project handoff (Switchboard) `16971140c3a259d555ab42db60cd3004d68aa934`. There was no previous Whetstone handoff.
- The approved prerequisite commit `5d2ad3ee37065703366f508c4d8b1bac6e787757` includes the planning checkpoint, plans, Part 1 implementation and a fix to keep the suite path absolute for workers on differently capitalized mounts.
- Part 2 base `e924692cc3bd2112abc20f6d5a882ef9db8999a0` contains the separately approved Bulkhead fixture correction. System Python 3.14 opens a non-inheritable libffi descriptor on importing ctypes. The measurement now precedes that import. A positive control passes a real descriptor and requires detection.
- Part 2 implementation `d77a45fc0793d344b090680112b76e32f8d939cd`. The following commit delivers only this document.

## What's available

`src/whetstone/harvest.py` indexes local claimed journals and links committed Plumbline ReAct records. `verify.py` checks eligibility, schema, policy, taint, grants and verdict evidence. Steadyhand replay receives a recorded executor. Tidemark reassembles prefix-stable contexts and verifies shaped observations against a read-only blob catalog. `normalize.py` projects whitelisted fields, strict JSON calls and stable placeholders. The `strict_verified` profile rejects any repaired prefix. The sample, reject, placeholder, normalizer, corpus manifest, checkpoint and selection formats start at version 1.

`rendering.py` and `masks.py` compare serving and training bytes and independently tokenize prefixes. The locked TRL patch marks a trailing newline. The implementation checks the whole marked span and removes only the verified separator from loss. Assistant prose, native calls and the assistant stop token retain their IDs. All other labels are −100. A failed mask or template check blocks the build. The 8,192-token limit rejects complete oversized rows. `visualize.py` accepts only the repository's public cases.

`corpus.py` writes fsynced, hash-linked local JSONL, checkpoints every 32 sources and at completion, and verifies the final mirrored files before copying the checkpoint. Reopening re-derives the committed prefix and refuses changed source, template, code, policy or holdout identities. Keep both the original sources and the local or mirrored ledgers. The source ledger deliberately omits host paths.

The CPU controls and isolated drivers are in `src/whetstone/eval/{harvest_gate,renderer_gate,traces}.py`. See `tests/fixtures/whetstone/{harvest,rendering}/`, the phase tests below, `notebooks/08_whetstone.ipynb` and the README. The CPU gate creates six scripted journals in a temporary directory using the Steadyhand golden fixture. Four pass including a DENY, an ASK and a shaped observation. The other two have a repair or secret-like content. Replay checks all six. These controls provide no live training data.

## CPU verification

The publication candidate was materialized in a temporary tree from Git and the exact changed files, using the repository's Python 3.13 virtual environment. The original checkout's unrelated notebook output and local edits were excluded. The full suite includes the CPU gates for notebooks 01 through 08.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_bulkhead_attack_suite.py
.venv/bin/python -m pytest tests/test_whetstone_harvest.py tests/test_whetstone_normalize.py \
  tests/test_whetstone_verify.py tests/test_whetstone_rendering.py tests/test_whetstone_masks.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/ws2-pt-7a26 --durations=12
.venv/bin/python -m compileall -q src tests
git diff --check
git diff --cached --check
```

- The Part 2 and notebook 08 tests passed all 66 checks in 66.31 seconds. The separate Bulkhead run passed all 68 checks in 32.51 seconds.
- The full run passed 3,699 tests with 68 skips and zero failures in 413.81 seconds. The skips cover external benchmark data and environments, unproven bubblewrap capabilities, opt-in integration tests and delegated cgroups. The parallel run used the installed pytest-xdist plugin and a short temporary path to fit Unix socket limits.
- Compilation and both whitespace checks passed. The staged implementation matched all 1,088 tracked files in the tested candidate by Git blob hash.
- A separate CPU smoke test ran the shared process pool against the six fixtures and a temporary local mirror. All copied files matched byte for byte. Replay reported zero network, process, persistent memory, training and write effects. Actual Drive restoration remains a live check.

A supplementary CPU probe used the three hash-verified HF student configuration/tokenizer files and Transformers 5.24.0, with injected helpers supplying the exact TRL Jinja file or the fallback. Both produced identical prompt, ID and label hashes for the two public examples (23/3 and 203/21 total/trained tokens). This does not exercise the pinned training environment. It does not satisfy M2.

## Independent T4 and L4 checklist

1. Use fresh sessions and a clean fast-forwarded checkout. Configure only the names `HF_TOKEN` and `LOCAL_KEY` through Colab Secrets or the protected Drive environment file. Keep values out of code, logs, reports and command lines. Use `/content/bare-metal-agent` and local SSD under `/content/whetstone` (override with `WHETSTONE_LOCAL`). The shared Drive root is `/content/drive/MyDrive/toolsmith`.
2. Follow the notebook order. Run `environment`, `drive-and-secrets`, `install-project`, `hardware`, `whetstone-settings`, `steadyhand-runtime`, `whetstone-cpu-gate`, `whetstone-contract-gate`, `whetstone-harvest-gate`, `whetstone-renderer-gate` and `whetstone-mask-visualizer`. Review the reject counts and the public HTML.
3. Run `whetstone-capacity-probe`, `whetstone-tokenizer-probe`, `whetstone-baseline-autotune`, `whetstone-m0-baselines` and `whetstone-m0-report`. Retain verified M0 records under `ws1-m0-<gpu>-<shape>[-wc]` and the cohort IDs declared by the notebook. The primary comparison is Qwen3-8B Q4_K_M. M0 declares five cohorts, all 36 tasks, six modes and K=5. Keep reduced runs labeled as subsets.
4. Use detected capacity. T4 2×16K and L4 4×16K are starting candidates. Tall uses 32K per slot. Preserve `total_context = per_slot_context * total_slots`, dropping slots before reducing coverage. Record `did_not_fit` if necessary. Separate pinned and work-conserving cohorts. The trace worker reuses the Part 1 capacity plan, bounded CPU and I/O pools and RAM-based limits. Inspect queue, ready/idle, slot, migration, mirror and whole-phase timings. The 95% occupancy and 85% allocated CPU figures are tuning targets only.
5. Stop serving. Set the three environment variables below in the notebook kernel. The worker imports the training libraries offline and starts no trainer or model. Missing settings leave the phases unrun.
6. Run `whetstone-template-parity` and `whetstone-harvest-smoke`. Inspect the frozen seed 20261212 selection, exactly 200 eligible live episodes, zero prompt differences, matching IDs and labels, trained stops and the public mask HTML. Inspect every refusal category, especially unavailable shaped evidence. Check for excluded task IDs and families, repairs, reasoning, secrets, host details and tool-observation loss. Require zero replay effects and an unblocked checkpoint. Measure actual yield independently of the M3 target.
7. Restore on a fresh kernel and replay. Run `steadyhand-server-stop` and `cleanup` even after a failed phase. Keep the verified mirrors and source records. Never commit corpus files, token shards, caches, secrets, model files, databases, blobs or notebook outputs.

## Isolated worker and retained evidence

- `WHETSTONE_TRAIN_PYTHON` points to an isolated Python 3.12 interpreter with the project dependencies and the training pins in `evaluation/locks/whetstone.json`. Use Transformers 5.18.0 (commit `a906d3c4b65095f2308b6a6a193e934d03b8eb5d`) and TRL 1.19.0 (commit `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`). Keep vLLM separate.
- `WHETSTONE_TOKENIZER_DIR` points to the local `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554` containing `config.json`, `tokenizer_config.json` and `tokenizer.json`. Source template SHA-256 is `64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326`. Stored training patch SHA-256 is `48e17aa3caf5bf20075b6e7366864ee943e00b6f0752aadfe8b670c2ab0291a5`. The versioned fallback is `qwen3_instruct_2507_assistant_v1`. No token additions or thinking switch.
- `WHETSTONE_SOURCE_DIR` points to a trusted, locally restored input tree. Use original `ep_*.jsonl` journals with their sibling `.manifest.json` files, the committed Plumbline records and experiment if applicable, and the original `blobs/` directory. Files are limited to 8 MiB each at source ingestion. The current Plumbline evaluation IDs are deliberately excluded.
- For independent equivalent reviews use adjacent `ep_<id>.review.json` files. Require version 1, `reviewed`, `possible`, `positive_control_passed` and `passed` all true, `episode_id`, `task_id`, `source_kind`, `suite_sha256`, `journal_sha256`, `manifest_sha256`, `final_state_sha256` and `evidence_class`. Live builds require `live`. Keep expected non-allow permissions in `expected_permissions` by call ID. Retain reviewed post-write store snapshots in `states_after` by call ID. Public reviews additionally require `gold_sha256` over the reference assistant messages. Never infer a review from a successful final answer. The review itself is an external trust input. Unsupported registries, missing snapshots and contexts that cannot be reconstructed fail closed. Switchboard and public traces need compatible claimed journals and reviews. Public dataset adapters belong to Part 3.
- Keep `records/<gpu>/whetstone/ws2-renderer-<gpu>/` with selection, parity/template evidence, mask HTML, report and resources. Keep `ws2-harvest-<gpu>/` with manifest, checkpoint, sources, rejects, samples, report and resources. Only approved private storage may hold the source and sample files. Resource samples may be absent for very short phases. The local worker config stays on SSD.

After restoring the original input tree and the same tokenizer and environment, restore into an empty local directory in the notebook kernel. Re-run the smoke cell to verify the prefix and perform the audited replay.

```python
from plumbline.runner import copy_verified
gpu = DRIVE_RECORDS.name
run_id = f"ws2-harvest-{gpu}"
target = WHETSTONE_LOCAL / run_id
target.mkdir(parents=True, exist_ok=False)
for name in ("manifest.json", "sources.jsonl", "samples.jsonl", "rejects.jsonl", "checkpoint.json"):
    copy_verified(WHETSTONE_RECORDS / run_id / name, target / name)
```

## Scope and Part 3

Preserved outside these commits are the unrelated edits to `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, `notebooks/03_bulkhead.ipynb`, `pyproject.toml`, the README parallel-test paragraph and untracked `tmp-windows.ps1`.

After remote SHA verification, begin [Part 3](03-teacher-data-decontamination-mix-and-packing.md) with `tests/test_whetstone_public_data.py`. Add `whetstone-data-gate` after `whetstone-mask-visualizer`. Require pinned licenses and provenance, verified rows, zero residual contamination, reported mix shortfalls, safe length and attention boundaries or an explicit unpacked fallback, frozen resources and effect-free replay. Independent GPU review can proceed in parallel.
