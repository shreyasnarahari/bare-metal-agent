# Whetstone Part 5 pre-GPU handoff

**pushed_acceptance_pending** · [Adapter export, LoRA-aware serving, and artifact smoke](05-adapter-export-and-serving.md) · 2026-12-12 19:47 UTC

No live conversion, exported artifact, serving fit, llama.cpp or vLLM load, 50-task artifact smoke, serving autotune, quality or latency result is claimed. M7 needs every declared artifact's own evidence. M1 still needs the Part 4 save/resume evidence. Its dual-server check comes from the smoke adapter loading and generating in both llama.cpp and vLLM.

## Publication and scope

- Branch `main`, remote `origin` at `https://github.com/shreyasnarahari/bare-metal-agent.git`. The base and previous [Part 4 handoff](04-lora-qlora-smoke-and-main-training.md) are `91021ff70c59f009530e6c080cd9060557546164`; its implementation was `e19b682cfcb99424362eeb4719b4858f01984342`.
- Part 5 implementation `d24423d1f911e4075b737bfd2f0a3098ecf4b6eb`. The next commit contains only this handoff. Compare `git rev-parse HEAD` with `git ls-remote origin refs/heads/main` at publication.
- The checkout's pre-existing edits to `notebooks/03_bulkhead.ipynb`, `evaluation/data/bulkhead_attacks_v1/fs_read_fake_ssh_key.py`, the README paragraph on parallel tests, `pyproject.toml` and untracked `tmp-windows.ps1` are outside this delivery. They stay uncommitted. The README was staged as its committed text plus only the Part 5 edits. `tests/fixtures/whetstone/artifacts/cases.json` is force-added by exact path because the repository-wide `artifacts/` ignore rule (meant for generated outputs) matches the plan's fixture directory. No adapter, merged weight, GGUF, vLLM engine, log, slot snapshot, credential or notebook output is committed.

## Interfaces and invariants

- `src/whetstone/artifacts.py`, `WHETSTONE_ARTIFACT_VERSION = 1`. Rows: `peft` (the exact `save_pretrained` copy, never served alone), `lora-q4km`, optional `lora-q8_0`, `merged-q4km`, `merged-q8_0` and `vllm-peft`. The declared rows are the four non-optional served ones. `inspect_adapter` reads `adapter_config.json` and the safetensors header without a learning library. It requires LoRA, the declared rank and alpha, all seven projections in every layer and exact `lora_A`/`lora_B` shapes from the real `config.json`. It also requires finite F32/F16/BF16 values. It refuses `modules_to_save`, embedding or head tensors, DoRA, rsLoRA, bias, layer subsets and rank/alpha patterns (`unsupported:tensor`, `adapter_identity_mismatch`). `training_source` replays the Part 4 record and refuses a blocked run (`training_blocked`) or one that is edited or does not replay. `seal_manifest` binds the source, base, conversion, serving and output identities. `artifact_id` derives only from the semantic part, so an alias never identifies an artifact. `verify_artifact` returns `artifact_missing` or `artifact_hash_mismatch`. The pins `LLAMA_CPP_PIN`, `VLLM_PIN` and `LM_EVAL_PIN` repeat the plan's inspected hashes.
- `src/whetstone/export.py`. `Exporter` runs `peft`, then each requested row. Unmerged LoRA: pinned `convert_lora_to_gguf.py --base <exact HF dir> --outtype f16` dry run, then the real conversion, with a check that the dry run wrote nothing. Merged rows: one CPU bf16 `merge_and_unload` on the full-precision source in the isolated training interpreter, a bf16 `convert_hf_to_gguf.py` dry run and conversion, then `llama-quantize` once per quantization. Each output gets its own manifest recording the arithmetic (`qlora_adapter_merged_into_bf16_then_<Q>`) and the intermediate bf16 GGUF hash. vLLM: the PEFT files plus the canonical `chat_template.jinja`, with no merge or conversion. Outputs are staged in a hidden directory, validated, sealed and renamed, then mirrored to Drive object-first and manifest-last. Resume reuses only a verified local or Drive artifact. Partial directories are removed. An artifact bound to another training identity is refused. Failures leave `<name>.failure.json` (code, detail, root-templated commands, bounded scrubbed log tail) locally and on Drive. Inputs are verified first: converter SHA-256s, every base HF file (weights too for merged rows), the canonical template and the base GGUF hashes. `run_export` defaults to the adapters `smoke-qlora,main-qlora-r32`. The smoke adapter exports `lora-q4km` and `vllm-peft` (M1). Untrained adapters stay `not_run`.
- `src/whetstone/eval/drivers/`, `EXPORT_DRIVER_VERSION = 1`. Fixed argv `python -s -P export_driver.py REQUEST.json`. The environment is offline, CPU-only (`CUDA_VISIBLE_DEVICES=""`), thread-capped and secret-free. The driver re-hashes the converter before running it as `__main__` with the recorded argv. It refuses a quantized source before importing torch or PEFT (`merge_into_quantized_refused`) and refuses non-bf16 or quantized weights after loading. It requires exactly 252 adapted modules and finite merged weights.
- `src/toolsmith/backends/llama_cpp.py`: `complete` and `stream_complete` accept an optional `lora` list of `{id, scale}`. Ids are non-negative integers used once, and scales are finite and non-negative. The field is sent only when it is not `None`, so every legacy payload is byte-identical.
- `src/whetstone/serving.py`:
  - `alias_profile` gives each artifact its own `ModelProfile` (`whetstone-<adapter>-<row>`), so Toolsmith's exact model check stays.
  - llama.cpp: `lora_server_args` declares `--lora <file> … --lora-init-without-apply`. `discover_adapters` reads the real ids from `GET /lora-adapters` and requires zero global scales. `AdapterClient` adds `lora=[{"id": <probed>, "scale": 1.0}]` per request and refuses a caller-supplied selection. `probe_llama_artifact` checks base and selected generation and that the global scales are unchanged. Nothing posts to `/lora-adapters`.
  - vLLM: `VllmCompletionClient` maps `/v1/completions` and its SSE stream to the raw-client contract. It sends only alias, prompt, `max_tokens`, temperature and seed, refuses `id_slot`, `cache_prompt` and a grammar, and checks the answering model. `vllm_argv`/`vllm_environment`/`VllmServer` run `vllm serve` with `--enable-lora --lora-modules <alias>=<dir> --max-loras 1 --max-lora-rank 128` and the canonical `--chat-template`. The key goes in `VLLM_API_KEY`, never argv, and `VLLM_ALLOW_RUNTIME_LORA_UPDATING` is removed. `probe_vllm` requires exactly the base and module models and an absent `/v1/load_lora_adapter`. `verify_vllm_environment` checks vLLM 0.34.0 and the pinned Qwen3, LoRA config and request sources.
  - Fit and launch: `artifact_capacity` sizes each artifact from its own bytes through Waypoint's gate. `ArtifactLauncher` verifies the artifact, fits llama.cpp through `fit_waypoint_server` (slots shed before context) or vLLM by shedding `max_num_seqs` at a fixed `max_model_len`. vLLM's logged KV concurrency must cover the declared sequences. A frozen shape restarts exactly or is `did_not_fit`.
- `src/whetstone/eval/vllm_broker.py`: `VllmBroker` is Plumbline's recorded broker on a `VllmAdmission` semaphore sized to `max_num_seqs`. Its leases are `(server_id, request_seq)` with `slot_id=None`, so it only ever calls `chat(..., id_slot=None)`.
- `src/whetstone/eval/artifact_smoke.py`:
  - Declaration: 50 training-only teacher variants, round-robin over the four schema families in task-hash order. Every row uses temperature 0, seed 42, grammar off, zero repairs, 512 tokens and 8 steps; this is one hashed declaration. Grammar is off for every row because vLLM has no GBNF path, so the same native-output policy applies to all artifacts.
  - Rows: `loaded`, `generated`, `native_parse_valid`, `schema_valid`, `task_success` and `replay_ok` are recorded separately. Recorded replies are served first, a torn tail is dropped, and a backend failure is retried once, then becomes `infrastructure_retries_exhausted` outside the counts. A load or fit failure is a `load_failure` record with no counts.
  - Replay: `replay_smoke` re-derives every row on the audited replay thread.
  - Phases: `probe` freezes each artifact's fitted shape for its smoke. `autotune` runs after the smoke. It sheds slots at fixed context and varies episode workers, ranks candidates by correct replay-clean tasks per minute of whole-candidate wall time, and freezes a per-artifact shape for Part 6. `report` writes only locally and records any replay failure per row.
  - Schema versions are artifact 1, export summary 1, driver 1, smoke 1 and serving 1.

## CPU verification

The candidate was materialized from the index with `git checkout-index -a`: the base plus exactly the 22 Part 5 paths, excluding the unrelated dirty edits. It ran under the repository Python 3.13 environment.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m pytest tests/test_whetstone_artifacts.py tests/test_whetstone_export.py \
  tests/test_whetstone_serving.py tests/test_whetstone_artifact_smoke.py \
  tests/test_llama_cpp_client.py tests/test_llama_cpp_server.py tests/test_llama_cpp_stream.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest -n 6 --dist loadfile --basetemp=/tmp/ws5-c1 --ignore=tests/test_tidemark_compaction.py
.venv/bin/python -m pytest tests/test_tidemark_compaction.py
.venv/bin/python -m compileall -q src tests
git diff --cached --check
git diff --check
```

Phase tests: 129 passed, 2 skipped, 83.72 s. Parallel suite without the compaction file: 3,843 passed, 71 skipped, 470.82 s. Compaction file serially: 35 passed, 80.63 s. Combined: 3,878 passed, 71 skipped, zero failures. Compilation and both whitespace checks passed. All 1,140 committed paths match the tested candidate by blob hash.

An earlier parallel run in the dirty checkout had two failures, neither from this part. `test_notebook_03` reads the uncommitted Bulkhead notebook, which holds saved outputs. The Tidemark compaction case saw three busy slots instead of four under load, as recorded in the Part 4 handoff.

The skips are the earlier unproven sandbox, cgroup, external-benchmark and pinned-training cases, plus two Part 5 gates: `WHETSTONE_LLAMA_CPP_DIR` (pinned converter hashes, and `--help` with `--dry-run` under `WHETSTONE_CONVERT_PYTHON`) and `WHETSTONE_VLLM_PYTHON` (vLLM version and source pins).

`whetstone.eval.export_gate.run_export_gate` (cell `whetstone-export-gate`) is `cpu_control` evidence. It exports a tiny two-layer adapter through every row with scripted converters behind the real driver protocol, then checks:
- seven tensor refusals and the exact converter argv;
- distinct artifact ids and Drive mirrors;
- that resume does not reconvert, and the Drive restore of a torn artifact;
- refusal of a template mismatch;
- the unchanged default payload, per-request selection with probed adapter id 3, the vLLM field contract and recorded `VllmBroker` replay;
- every phase on scripted llama.cpp and vLLM endpoints, with `merged-q8_0` refused at fit and recorded `did_not_fit` and uncounted;
- the M1 dual-server flag, a resumed smoke with zero live calls, no-effect replay, and a tampered row turning the report into `replay_failed`.

`tests/test_whetstone_serving.py` also drives `ArtifactLauncher` through its real fit, start, discovery, probe and frozen restart against a real fake llama-server process. `tests/test_whetstone_export.py` runs the real driver script on CPU.

## Independent T4 and L4 checklist

1. Use separate fresh sessions from a clean checkout at the published SHA. Keep `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive environment file. Restore the Part 4 records first. Training and serving never own the GPU at the same time.
2. In `notebooks/08_whetstone.ipynb`, run the setup cells, `whetstone-settings`, `steadyhand-runtime` and the CPU gates, then `whetstone-capacity-probe`. The serving cells need its envelope, llama.cpp help and GPU query. Then run `whetstone-training-gate`, `whetstone-export-gate` and `whetstone-export`. Before conversion, check every PEFT, base and converter hash and the exact canonical template ([Part 2](02-verified-traces-renderer-and-loss-mask.md)). Read `logs/lora_dry_run.log` and `logs/merge-hf_dry_run.log` in each artifact for target tensors. Never merge into NF4 or substitute a newer converter.
3. Inspect the `ws5-export-*` manifests and inventories: the f16 GGUF LoRA, merged bf16 → Q4_K_M and merged → Q8_0 with the recorded intermediate bf16 GGUF hash, and the vLLM module. Check local SSD free space (merged rows need about three times the 8 GB weights) and that the Drive copies verify.
4. Run `whetstone-serving-probe`. For each artifact, review the fit record, total context (`total_context = per_slot_context * total_slots`), adapter id and scale, KV/cache, `max_lora_rank`, the vLLM model list, `runtime_update: absent` and the generation. Base requests omit `lora`; nothing posts global scales.
5. Run `whetstone-adapter-smoke`. Inspect each artifact's identical 50-task rows: native and schema validity, task outcomes, replay and infrastructure. All three families and Q8_0 need their own evidence, and the smoke adapter must load and generate on both llama.cpp and vLLM. A `did_not_fit` or `unsupported:*` row is evidence, not a zero.
6. Run `whetstone-serving-autotune` and review every candidate, including failures, before accepting each `ws5-frozen-*` file. Adapter cohorts run one server and one adapter at a time; any batching-penalty probe stays separate. Check resource samples, model-ready and CPU-ready utilization, ready-but-idle time, correct tasks per minute, whole-phase wall time and Drive lag. The 95% and 85% figures are targets only.
7. Run `whetstone-artifact-report`, then `steadyhand-server-stop` and `cleanup`, including after a failure. Restore on a fresh kernel and rerun the report: it replays without conversion or new generation. Drain and hash-check the mirrors.

## Environment and restore

- `WHETSTONE_CONVERT_PYTHON`: an isolated interpreter with the converter requirements from the pinned checkout's `requirements/` directory (CPU Torch suffices), never the notebook Python.
- `WHETSTONE_LLAMA_CPP_DIR`: the b5401 checkout at `bc098c3cf0aac93e57e9bda9d95e2456acf88894`. It defaults to `/content/llama.cpp-b5401-source` when the shared provisioning built from source. A Drive-restored build has no source; check out the tag there.
- `WHETSTONE_QUANTIZE`: defaults to `<build>/bin/llama-quantize` when present. The shared provisioning builds only `llama-server`, so build it with `cmake --build <build> --target llama-quantize` in the same configured tree.
- `WHETSTONE_MODEL_DIR`: the complete full-precision student snapshot, `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`.
- `WHETSTONE_TRAIN_PYTHON`: the Part 4 interpreter, used for the CPU merge. Loading the bf16 source takes about 9 GB of RAM, so prefer a high-RAM runtime on T4.
- `WHETSTONE_BASE_Q4_GGUF`: defaults to the provisioned student Q4_K_M. `WHETSTONE_BASE_Q8_GGUF` is needed only for the optional `lora-q8_0` row.
- `WHETSTONE_VLLM_PYTHON`: a separate Python 3.12 environment with `vllm==0.34.0` and its Hub ≥2. Its `bin/vllm` must exist. T4 uses float16 and L4 bfloat16. If T4 compute 7.5 does not start, the row is recorded as unsupported or did-not-fit.
- `WHETSTONE_EXPORT_ADAPTERS`: comma-separated Part 4 labels, default `smoke-qlora,main-qlora-r32`.
- `WHETSTONE_ARTIFACT_ROWS`: for non-smoke adapters, default the four declared rows.
- Settings that are missing leave the cells `not_run`.

Durable root: `/content/drive/MyDrive/toolsmith/records/<gpu>/whetstone`. Retain:
- `ws5-export-<adapter>-<row>-<gpu>/` (manifest last), any `*.failure.json`, and `ws5-export-<gpu>[-wc].json`;
- `ws5-serving-<adapter>-<gpu>[-wc]/<row>-<shape>.json`;
- `ws5-smoke-<adapter>-<row>-<gpu>-<shape>[-wc]/` (`identity.json`, `declaration.json`, `rows.jsonl`, episodes, model calls, `summary.json`, samples);
- `ws5-tune-…-c<i>/` and `ws5-frozen-<adapter>-<row>-<gpu>-<shape>[-wc].json`;
- the `ws5-{probe,smoke,autotune}-<gpu>-<shape>[-wc].json` phase summaries.

The report `ws5-artifact-report-<gpu>-<shape>[-wc].json` is local only and re-derived. Merged GGUF mirrors are 2.5–4.3 GB each. Restore before resuming:

```python
from plumbline.runner import copy_verified
gpu = DRIVE_RECORDS.name
for prefix in ("ws4-", "ws5-"):
    for group in WHETSTONE_RECORDS.glob(prefix + "*"):
        if gpu not in group.name:
            continue
        for path in (group.rglob("*") if group.is_dir() else [group]):
            if path.is_file():
                copy_verified(path, WHETSTONE_LOCAL / path.relative_to(WHETSTONE_RECORDS))
```

## Limitations

- **Pinned tools unrun.** The pinned converters, `llama-quantize`, `--lora-init-without-apply`, `/lora-adapters` and vLLM 0.34.0 were never run here. The argv and endpoint shapes follow the inspected sources, and only live probes decide support.
- **vLLM stop handling.** The vLLM client sends no stop list; it relies on the snapshot's generation config. The probe and smoke reveal any end-of-turn mismatch.
- **Autotune dimensions.** The autotune tunes slots at fixed context and episode workers. Batch, ubatch, threads, KV type and prefetch are inherited from each artifact's fitted plan and recorded, not searched.
- **Smoke shape.** The smoke runs at the probe-fitted shape. The autotune selection is frozen afterwards for Part 6's timing pairs, following the notebook cell order.

## Part 6

After remote SHA verification, start [paired M8, public and forgetting suites](06-paired-ablations-forgetting-and-report.md) with `tests/test_whetstone_matrix.py`. Place `whetstone-eval-gate` and `whetstone-power-plan` after `whetstone-artifact-report`. M8 consumes only verified `ws5-export-*` artifacts and each one's frozen `ws5-frozen-*` serving shape. Its gate is paired, repeated and frozen evidence with explicit full, subset, unsupported, did-not-fit, unpaired and infrastructure cells, and no target reported as a result. Independent GPU review may proceed in parallel.
