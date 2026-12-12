# Part 5 — Adapter export, LoRA-aware serving, and artifact smoke

**Track and source:** [Whetstone, Agent Track Day 8 of 10 (Nov 14, 2026)](https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/).
**Milestone / effort:** brief M7 (1 day), and completion of M1's dual-server acceptance: f16 GGUF LoRA over Q4_K_M/Q8_0, merged-bf16→GGUF quantization, vLLM LoRA module, model-ID routing and a 50-task smoke for every declared serving artifact.
**Package / component:** `src/whetstone/export.py`, `artifacts.py`, `serving.py`, isolated conversion drivers, and `src/toolsmith/backends/llama_cpp.py` optional LoRA forwarding.
**Depends on:** [part 4](04-lora-qlora-smoke-and-main-training.md): sealed PEFT adapters and training/checkpoint identities; [part 1](01-run-contract-model-profiles-and-m0-baselines.md): base GGUF/profile/runtime; [part 2](02-verified-traces-renderer-and-loss-mask.md): canonical template parity.
**Concrete outputs:** verified PEFT, GGUF-LoRA, merged/requantized GGUF and vLLM artifacts; explicit local model aliases; measured llama.cpp/vLLM load probes; resumable artifact manifests and unscored 50-task artifact records.

## Outcome and scope

Export every artifact that will actually be served and evaluate that exact artifact, not a convenient stand-in. The three serving families are unmerged GGUF LoRA, merged/requantized GGUF and PEFT/vLLM. The declared artifact rows are adapter-over-Q4_K_M, merged-bf16→Q4_K_M, merged→Q8_0, and PEFT/vLLM; M7's “all three” means those families, not permission to omit the Q8 ablation.

Never merge into the 4-bit training base. An unmerged f16 GGUF adapter over a quantized base remains a separate comparison arm from a merged full-precision model that is converted and quantized again. NF4 training, GGUF Q4_K_M serving and merged requantization can all change arithmetic and quality; every difference stays in the manifest and evaluation.

## What already exists

- Part 4's exact PEFT `save_pretrained` output, target-module/tensor/rank/alpha identities, training and data manifests, and verified checkpoints.
- Part 1's base-4B Q4_K_M/Q8_0 pins, base-8B Q4_K_M primary comparison, canonical HF template and shared llama.cpp build/provisioning.
- `src/toolsmith/api.py`: `ToolsmithService` accepts only `request.model == self.profile.model`; separate `ModelProfile` aliases therefore provide explicit model IDs without weakening that check.
- `src/toolsmith/backends/llama_cpp_server.py`: `LlamaCppServer` accepts `extra_args`; `src/toolsmith/backends/llama_cpp.py` raw `/completion` payload currently supports prompt, `n_predict`, temperature, stream, grammar, seed, `id_slot`, and `cache_prompt`, but no LoRA field.
- `src/toolsmith/provision.py`, `src/tidemark/eval/serving.py`, `src/tidemark/runtime.py`: build/model caches, measured server fit, slot and resource probes.
- `src/plumbline/eval/runner.py`, `src/plumbline/runtime.py`: per-profile brokers and slot-leased, replay-clean 50-task smoke execution.
- `src/plumbline/eval/datasets.py`: environment/file/driver hash validation and explicit unsupported behavior.
- `src/plumbline/eval/broker.py`: bounded isolated driver and local-profile allowlist patterns; no hosted defaults or secret transport.
- `notebooks/02_steadyhand.ipynb`: canonical server stop/cleanup; training and serving never own the GPU simultaneously.

No llama.cpp conversion is run during planning or ordinary replay. Generated adapters, merged weights, GGUFs, vLLM engines, logs and slot snapshots remain outside Git.

## Inspected conversion and serving interfaces

Pins were checked on 2026-12-12. Conversion/load support is still a measured live gate, not inferred from documentation.

| Interface | Exact inspected identity | Actual boundary |
|---|---|---|
| llama.cpp | `b5401`, commit `bc098c3cf0aac93e57e9bda9d95e2456acf88894` | Reuse the existing build if its probes pass; otherwise record `unsupported:llama_lora`, do not silently switch tags |
| GGUF LoRA converter | `convert_lora_to_gguf.py` SHA-256 `18fda45ef8797da12114c6824f3094d80a74ced6ad962073e3c1bb41bf3eb21f` | Command: `convert_lora_to_gguf.py --base <exact_hf_dir> --outtype f16 --outfile <adapter.gguf> <peft_adapter_dir>`. `--base` needs exact config/tokenizer, not the 4-bit weights. Run `--dry-run` validation before writing |
| HF-to-GGUF converter | `convert_hf_to_gguf.py` SHA-256 `3ffd496fd27688ee10c29e566b4eba86fbdaaf9890cdf2bf14fea8328469f234`; registers `Qwen3ForCausalLM` | Command: `convert_hf_to_gguf.py <merged_bf16_dir> --outtype bf16 --outfile <merged.bf16.gguf>`, then the pinned `llama-quantize <input> <output> Q4_K_M` or `Q8_0`. Record tensor/template metadata and actual output hash |
| llama-server LoRA | `tools/server/README.md` SHA-256 `111df91e859ec61efb75da85a8272a42e878bdcfa8b016cf63cc769da6ba6e53` | Start with repeated `--lora <artifact>` and `--lora-init-without-apply`; `GET /lora-adapters` returns actual `{id,path,scale}`. A request's `lora` list overrides global scales. Different LoRA configurations are not batched together |
| LoRA endpoint semantics | same README | `POST /lora-adapters` changes global scale, but scored runs use only per-request selection so concurrent profiles cannot mutate one another. Base requests omit `lora`; selected requests include only the actual adapter ID and scale 1.0 |
| vLLM | `vllm==0.34.0`, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; `docs/features/lora.md` SHA-256 `990b564b6b7d19d81d056f1b97d0df7716c373e754ec7391735c45a5bd8a5441` | Separate environment: `vllm serve <exact_base> --enable-lora --lora-modules <alias>=<peft_dir> --max-loras 1 --max-lora-rank 128 --max-cpu-loras <fitted>` with explicit canonical `--chat-template` |
| vLLM model support | `vllm/model_executor/models/qwen3.py` SHA-256 `cd70c0de4ae6364ea3ebc560c023d340adff93639967b4952ff9fced91021261`; `vllm/config/lora.py` SHA-256 `db9b7b86db17664a06bd67bdf125dc7217c5ac62d85ed6489591c7b75741f79b` | Qwen3 implements `SupportsLoRA`; supported ranks include 8/32/128. Startup verifies actual target tensors and rank. No Qwen3.5 support is inferred |
| Offline evaluation | `lm-eval` commit `ddd67220430a2470529f25fd5c05a576ca1057a0`; `lm_eval/models/vllm_causallms.py` SHA-256 `a8552f4e522175f422ad2229813a8a725c0504ad7b8e758c504e3e09911e5c89`; `vllm/lora/request.py` SHA-256 `1e5eb1b371f4850da6c31c526d980511283ad801927695a187b268b7a5513faa` | Part 6 can pass `pretrained`, `lora_local_path`, `max_lora_rank=128` to the actual vLLM harness. `LoRARequest` IDs start at 1 |
| Runtime loading | vLLM LoRA documentation | `/v1/load_lora_adapter` requires `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` and is excluded from core. Use startup declarations only; no production runtime-update endpoint or hosted fallback |

## What this part adds

```text
src/whetstone/artifacts.py                    # ArtifactManifest v1, tensor/file/hash identity and validation
src/whetstone/export.py                       # PEFT/GGUF/merge/quantize orchestration and resume
src/whetstone/serving.py                      # profile aliases, AdapterClient, VllmCompletionClient, capability/load probes
src/whetstone/eval/artifact_smoke.py           # 50-task per-artifact unscored smoke and raw records
src/whetstone/eval/vllm_broker.py              # recorded vLLM broker without llama.cpp id_slot forwarding
src/whetstone/eval/export_gate.py              # fake conversion/manifest/probe/replay CPU gate
src/whetstone/eval/drivers/__init__.py         # isolated driver version and fixed-argv contract
src/whetstone/eval/drivers/export_driver.py    # isolated pinned llama.cpp conversion commands
src/toolsmith/backends/llama_cpp.py           # optional lora argument forwarded only when explicitly supplied
tests/fixtures/whetstone/artifacts/           # tiny fake PEFT/config/tensor inventories and server replies
tests/test_whetstone_artifacts.py
tests/test_whetstone_export.py
tests/test_whetstone_serving.py
tests/test_whetstone_artifact_smoke.py
tests/test_notebook_08.py
tests/test_llama_cpp_client.py                # default payload unchanged plus opt-in LoRA cases
tests/test_llama_cpp_server.py                # existing lifecycle compatibility
tests/test_llama_cpp_stream.py                # default and opt-in streaming compatibility
notebooks/08_whetstone.ipynb
Whetstone/Handoff.md                          # pre-GPU operational state for this phase
README.md                                     # actual CPU scope only
```

No core package dependency changes. Conversion uses the pinned llama.cpp checkout and its own declared Python requirements in an isolated environment. vLLM remains separate from the training environment because of the Hub conflict documented in part 4.

## Artifact identity and export invariants

`WHETSTONE_ARTIFACT_VERSION = 1` binds:

- source training/checkpoint/data/template/package hashes, PEFT `adapter_config.json`, every adapter tensor name/shape/dtype/rank/alpha and safetensors hash;
- exact base HF repo/revision/config/tokenizer/template and base GGUF repo/revision/file/hash/quantization;
- artifact kind, merge dtype, conversion script/build hashes, command argv (no secrets), output file inventory and SHA-256s;
- model alias, adapter ID, scale, serving engine, target modules, maximum rank, context/KV/cache and measured fit identity;
- evidence class (`cpu_control`, `live_unscored`, or `live`), conversion/load/smoke status and every failure reason.

Validate adapter keys and tensor dimensions before conversion. No `modules_to_save`, unexpected embedding/lm-head tensor, missing all-linear target, non-finite tensor or changed source-training hash is accepted. Artifact IDs derive from semantic content and configuration, not a user-chosen alias alone.

Export steps:

1. **PEFT:** retain the exact `save_pretrained` directory and metadata; do not rewrite tensors merely to produce a cleaner report.
2. **Unmerged GGUF LoRA:** run the pinned converter with exact HF config/tokenizer and `--outtype f16`; dry-run first, then write/hash the adapter. It is applied only to the explicitly fitted Q4_K_M or Q8_0 base.
3. **Merged:** load the full-precision source, apply the adapter and call PEFT `merge_and_unload` only there. Never call it on the NF4/4-bit model. Convert the merged bf16 directory to bf16 GGUF, then quantize to Q4_K_M/Q8_0 and evaluate each output separately. Merging QLoRA into dequantized full precision is an explicit arithmetic change, not “free accuracy.”
4. **vLLM:** use the PEFT directory directly with startup `--lora-modules`, exact base and canonical chat-template file. Do not merge or convert for this arm.

Each output is written locally to a temporary path, fsynced, validated and atomically renamed, then mirrored object-first/manifest-last to Drive. Resume verifies complete outputs; a partial conversion is never treated as a finished artifact.

## LoRA-aware Toolsmith integration and model aliases

`whetstone.serving.AdapterClient` wraps the raw `LlamaCppClient` for one explicit alias and forwards a per-request `lora=[{"id": <probed_id>, "scale": 1.0}]`. `LlamaCppClient.complete` and `stream_complete` gain an optional `lora` parameter; `_completion_payload` includes the field only when it is not `None`. With no wrapper or `lora=None`, request kwargs and JSON bytes are exactly the legacy behavior. Existing callers and tests need no adapter argument.

`AdapterClient` also forwards health, slots, close and context-manager behavior. A separate Whetstone `ModelProfile` uses the alias as `profile.model`, so `ToolsmithService` keeps its exact model check and existing renderer/parser/validation/repair. The alias is bound to the artifact SHA in the manifest. There is no model-name substring inference, dynamic remote adapter loading or tool execution in the shim.

At llama-server startup, all declared adapters use `--lora-init-without-apply`, so base requests see scale zero. `GET /lora-adapters` determines real IDs; do not assume ID 0. Adapter requests name only the selected ID. Do not call `POST /lora-adapters` during a scored phase: per-request fields avoid shared global mutation and make replay deterministic.

Different LoRA configurations are not batched together by llama.cpp. Primary A/B therefore runs adapter cohorts sequentially under otherwise identical serving settings or uses separately labeled single-adapter batches. It never mixes adapter IDs in one batch and claims ordinary batching throughput. A dedicated batching-penalty probe is separate evidence, not a hidden component of the headline speed comparison.

vLLM serves only startup-declared aliases. `VLLM_ALLOW_RUNTIME_LORA_UPDATING` is unset and `/v1/load_lora_adapter` is not used. `max_lora_rank=128` covers the rank ablation; `max_loras=1` is the primary configuration. Any multi-domain/multi-LoRA experiment is stretch-only and gets a new scheduler/batching identity. The vLLM PEFT arm uses the exact full-precision HF base, not the Q4_K_M GGUF; its dtype/quantization cohort is never compared directly with llama.cpp Q4 latency.

`whetstone.serving.VllmCompletionClient` adapts vLLM's raw `/v1/completions` response and SSE stream to the same Toolsmith render/parse/validate boundary. It sends the declared model alias, prompt, sampling and stop settings only; it does not send llama.cpp `id_slot`, `cache_prompt`, `/slots`, or GGUF-only fields. `whetstone.eval.VllmBroker` composes the existing `BrokerRecorder` but calls `ToolsmithService.chat(..., id_slot=None)` under a separate bounded vLLM request semaphore keyed by `(server_id, request_seq)` and fitted `max_num_seqs`. Existing Plumbline llama.cpp brokers are not reused where they would forward an `id_slot`. Cache-pinned affinity is not claimed for vLLM; work-conserving vLLM execution is its own cohort. Actual startup/decode probes decide support, with unsupported compute capability or engine behavior recorded rather than bypassed.

## Fit, serving stages, and utilization

Each artifact gets its own measured fit because adapter size, merged size, base quantization, engine overhead and KV needs differ. Use total/free VRAM, vCPUs, total/free RAM, local disk, compute capability, actual model/artifact configuration, llama.cpp help and measured `/lora-adapters`, `/slots`, `id_slot`, generation and vLLM `/models` probes. T4 2×16K and L4 4×16K are starting candidates only; tall tries 32K with fewer slots. Always record:

```text
total_context = per_slot_context * total_slots
```

OOM sheds slots at unchanged per-slot context. Required one-slot failure is `did_not_fit`; no 50-task smoke or evaluation task is shortened. Artifact-specific memory-based/shaped execution is separately labeled. Qwen3.5 and other models need separate profiles and probes.

One model-slot semaphore covers every agent/teacher/planner/compactor/judge/user-simulator call. Bounded episode workers perform tools and preparation outside the lease. Shared bounded CPU process pools handle conversion metadata, hashing and reports; bounded I/O threads handle large GGUF copies and Drive. Conversion uses local SSD and RAM/disk ceilings; Drive cannot block a model-ready worker. CPU embeddings, if needed, remain single-instance/batched/thread-capped.

A bounded unscored serving autotune measures slot-at-fixed-context, batch/ubatch, threads, episode workers, scheduler, prefetch and adapter/CPU-cache settings using completed correct replay-clean tasks per minute and whole-candidate wall time. Then freeze model/artifact/tokenizer/template/engine, KV/cache, slots, batch, threads, workers, scheduler and prefetch before artifact smoke or paired timing. `pinned` and `work_conserving` are separate. Record CPU/GPU/RAM/VRAM/disk/queue/slot/migration/Drive-lag, model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute and whole-phase wall time. The 95%/85% figures are targets only; no artificial generation is used to meet them.

## Artifact smoke, replay, and failure behavior

The M7 smoke uses the same declared 50 training-only-but-representative tasks for every artifact, with fixed seeds, grammar policy, token/call budgets and frozen serving configuration. These are unscored compatibility checks, not the M8 benchmark. M1 additionally loads the smoke PEFT adapter in both llama.cpp and vLLM and records measured startup/generation/peak-memory evidence. Every artifact row reports `loaded`, `generated`, `native_parse_valid`, `schema_valid`, `task_success`, `replay_ok`, and infrastructure/failure classes independently. A load failure is not a zero score.

Failures include `unsupported:llama_lora`, `unsupported:vllm_lora`, `unsupported:tensor`, `adapter_identity_mismatch`, `merge_into_quantized_refused`, `template_mismatch`, `did_not_fit`, `infrastructure`, `infrastructure_retries_exhausted`, `artifact_missing`, and `artifact_hash_mismatch`. Preserve converter stderr without secrets and a bounded bounded diagnostic record with the exact command, file/tensor and first failed probe.

Ordinary replay verifies artifact inventories/hashes and serves recorded model responses, conversion dry-run evidence and smoke episodes. It never reruns conversion, loads a model/engine, calls a tool/network, writes persistent memory or copies Drive. Default raw completion payload and every legacy profile remain unchanged when Whetstone is disabled.

## Notebook cells owned by this part

1. Add `whetstone-export-gate` after `whetstone-training-report`: fake tensor/artifact validation, exact conversion argv, default payload compatibility, LoRA selection and no-effect replay.
2. Add `whetstone-export`: dry-run and actual pinned conversions for smoke/main/declared ablation adapters, atomic manifests and Drive mirrors.
3. Add `whetstone-serving-probe`: per-artifact fit, llama.cpp adapter discovery/per-request scale, vLLM startup model list, canonical template and a minimal generation. No mixed-adapter batch by default.
4. Add `whetstone-adapter-smoke`: the same 50-task unscored suite for every loadable artifact, with raw per-artifact evidence. This completes M1's dual-server check and M7's smoke requirement.
5. Add `whetstone-serving-autotune` and `whetstone-artifact-report`: bounded unscored tuning, frozen artifact-specific serving identity and record-derived report before M8.
6. Extend `tests/test_notebook_08.py` with fake converter/server endpoints, all artifact rows, did-not-fit states, default payload compatibility, Drive resume and secret handling.

## Ordered implementation tasks

1. Implement strict artifact/tensor/manifest validation and isolated exact conversion drivers.
2. Implement unmerged, merged/requantized and vLLM export paths with atomic resume/mirrors.
3. Implement optional raw-client LoRA forwarding, aliases, adapter discovery and measured llama.cpp/vLLM probes.
4. Implement per-artifact fit/autotune/freeze and the unscored 50-task smoke with linked replay.
5. Add notebook export/serving cells and real/fake-backed tests, including default payload and legacy golden checks.
6. Run final-tree checks and publish only through the implementation-phase procedure.

## Tests

- **Unit/artifact:** tensor/target/rank/dtype/hash validation, forbidden quantized merge, exact converter argv, output identity, torn artifacts and changed training/base/template refusal.
- **Serving:** optional payload field absent by default, real adapter ID forwarding, base scale zero, no global POST, exact alias check, startup-only vLLM modules, rank 128 and runtime-update refusal; vLLM requests never forward `id_slot`/`cache_prompt`, use bounded request admission, and remain a separate dtype/cache cohort.
- **Integration/conversion (environment-gated):** dry-run/actual PEFT→GGUF, merged bf16→Q4/Q8, llama.cpp load/per-request scale, vLLM load/generation, and both M1 server families.
- **Security/smoke/replay:** identical 50-task declaration, load failure not a score, recorded replies resume, no conversion/model/tool/network/memory/Drive effect during replay, and no secret/private prompt in logs.
- **Runtime/evaluation:** artifact-specific fake fits, slots before context, `did_not_fit`, no mixed-adapter throughput claim, frozen serving, correct replay-clean selection and all utilization fields.
- **Notebook:** real export gate, fake converters/servers, all artifact cells in order, AST/no outputs/shared cells and existing llama.cpp client/server/stream compatibility.

Exact local verification:

```bash
.venv/bin/python -m pytest tests/test_whetstone_artifacts.py tests/test_whetstone_export.py \
  tests/test_whetstone_serving.py tests/test_whetstone_artifact_smoke.py \
  tests/test_llama_cpp_client.py tests/test_llama_cpp_server.py tests/test_llama_cpp_stream.py \
  tests/test_notebook_08.py
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

Environment-gated conversion/serving tests use `WHETSTONE_CONVERT_PYTHON`, `WHETSTONE_VLLM_PYTHON`, and hash-checked artifact/cache roots. The default suite records skips without fetching models or converters.

## Required live verification (user-run only)

After part 5's remote-verified pre-GPU Handoff, on separate fresh T4 and L4 sessions:

1. Verify every PEFT/base/converter hash and the exact canonical template before conversion. Review dry-run output and target tensors. Never merge into NF4/4-bit weights or substitute a newer converter.
2. Inspect unmerged f16 GGUF, merged bf16→Q4_K_M, merged→Q8_0 and vLLM artifact inventories/hashes. Check local SSD free space and verified object-first/manifest-last Drive copies.
3. Review each artifact's fit and startup logs: total context, adapter IDs/scales, KV/cache, `max_lora_rank`, model list and actual generation. Base requests omit `lora`; selected requests use per-request scale only; no runtime-update endpoint is enabled.
4. Inspect the identical 50-task smoke per artifact, including native/schema validity, task outcomes, replay and infrastructure. All three serving families and Q8 must have their own evidence; M1 must load in both llama.cpp and vLLM.
5. Review unscored serving autotune and the frozen artifact-specific shape. Confirm different LoRA configurations are not mixed in one timed batch; keep any batching-penalty result separate.
6. Check model-ready/CPU-ready utilization, ready-but-idle, correct tasks/minute, whole-phase wall time and all resource/queue/migration/Drive-lag samples. Targets are not results.
7. Restore artifacts and records on a fresh kernel, replay without conversion or new generation, drain/hash-check mirrors and retain `ws5-export-<adapter>-<kind>-<gpu>`, `ws5-smoke-<adapter>-<kind>-<gpu>-<shape>[-wc]` and `ws5-serving-<adapter>-<gpu>` with all manifests, conversion logs, server probes, smoke journals and resource samples.

## Acceptance criteria

- Every declared artifact is content-identified, exported only from the correct full-precision/unmerged path, loaded through the pinned backend and evaluated on the identical 50-task smoke.
- Toolsmith's default request and behavior are unchanged; LoRA selection is explicit, per-request, replayable and free of shared global scale mutation or hosted/runtime-update paths.
- Artifact-specific fitting/autotune/freeze preserves context and separates cache/throughput policies, with no mixed-adapter batching claim.
- The CPU-tested implementation and pre-GPU Handoff are pushed and remote-verified. Part 6 may begin without waiting for independent review.

## Pitfalls and explicit non-goals

- Do not merge into a 4-bit base, hide the second quantization, serve one artifact while reporting another, or call validation on a different artifact sufficient.
- Do not assume adapter ID 0, mutate global scales during scoring, enable vLLM runtime updates, mix LoRA configurations in a throughput batch, or infer Qwen3.5 support.
- No M8 score, latency improvement claim, multi-domain LoRA, speculative decoding, GRPO, DPO, Unsloth backend, Qwen3.5, A100 or RunPod run belongs to this phase.
- No generated adapter/merged weight/GGUF/vLLM engine, SQLite DB, blob, slot snapshot, notebook output, raw private prompt/memory or credential is committed.

## Phase delivery and pre-GPU Handoff

This procedure runs only after implementation and CPU checks, never for a planning-only update.

1. Inspect `git status --short --untracked-files=all`; preserve unrelated changes on `main`, pulling only clean with `git pull --ff-only origin main`.
2. Run phase tests, full suite, every notebook CPU gate, `compileall`, and `git diff --check` on the exact final tree; record counts/skips/results and remove only generated non-deliverables. A red check blocks publication.
3. Stage exact part-owned paths with `git add -- <paths>`; exclude results/models/adapters/embeddings/SQLite DBs/blobs/slot snapshots/notebook outputs/raw private prompts/memory/credentials. Never use broad add, destructive reset/clean, force push, automatic history resolution, retry loops or embedded tokens.
4. Review the staged diff and `git diff --cached --check`; commit `Whetstone: implement part 5 adapter export and serving` and record its SHA.
5. Update `Whetstone/Handoff.md` before GPU review with `pushed_acceptance_pending`, base/implementation/previous-Handoff SHAs, branch/remote/UTC, delivered paths/interfaces/invariants/schema versions, exact CPU commands/counts/skips/compile/diff results and pending T4/L4 evidence.
6. Include ordered cells, model/GGUF/tokenizer/template/converter/vLLM/capacity/scheduler settings, secret-name-only setup/resume/Drive/cleanup, user checklist, run IDs/artifact manifests/conversion logs/smoke journals/metrics/resource samples/reports, durable paths and restore commands, limitations/skips/dirty paths/exclusions, and part 6's exact first test/cell and acceptance gate.
7. Commit only the Handoff as `Whetstone: hand off part 5 for GPU acceptance`; push both with `git push origin main`; require `git ls-remote origin refs/heads/main` to equal the local Handoff SHA. Stop on failure without force, automatic rebase/merge or retries.
8. Part 6 may begin immediately after remote verification. The user reviews GPU results and bugs independently. Add no post-GPU Handoff, second completion Handoff, evidence-verification workflow, agent-owned GPU fix cycle or separate post-GPU status.
