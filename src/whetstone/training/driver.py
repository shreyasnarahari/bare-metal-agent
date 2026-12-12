"""Isolated -s -P worker. All learning libraries are imported only inside worker functions."""
from __future__ import annotations

import math
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from plumbline.runner import copy_verified, write_json_durably
from toolsmith.evaluation.models import canonical_hash

from ..holdouts import load_holdout
from ..profiles import load_lock
from ..rendering import build_training_template, load_student
from .capacity import TrainingFit, choose_dtype
from .checkpoints import latest, publish, restore
from .config import TrainingConfig, checked, digest, read, require, targets
from .data import prepare
from .environment import probe
from .replay import replay, summarize
from .validation import nll


def task_smoke(model, tokenizer, root, runtime):
    """Fixed training-only tasks with the recorded Toolsmith client and in-memory replay."""
    from steadyhand import SteadyhandClient
    from steadyhand.client import worker_service
    from steadyhand.replay import replay_episode
    from toolsmith.prompting import ChatPromptRenderer
    from ..profiles import STUDENT_PROFILE
    from ..replay import RecordedLlamaClient
    from ..teacher import load_teacher, expand_variants, run_episode
    from ..verify import RecordedResults

    class Local:
        def complete(self, prompt, **kwargs):
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            size = inputs.input_ids.shape[1]
            require(size + 256 <= 16384, "did_not_fit")
            with runtime.leased("fit"):
                output = model.generate(**inputs, max_new_tokens=256, do_sample=False)[0, size:]
            return dict(content=tokenizer.decode(output, skip_special_tokens=True), tokens_evaluated=size,
                        tokens_predicted=len(output), stop=True)

    tasks = expand_variants(load_teacher(), load_holdout())[:4]
    passed = 0
    for task in tasks:
        path = root / task.variant_id
        path.mkdir(parents=True, exist_ok=True)
        service = worker_service(RecordedLlamaClient(Local(), path / "calls.jsonl"),
                                 ChatPromptRenderer(tokenizer), STUDENT_PROFILE, use_grammars=False)
        client = SteadyhandClient(service, max_tokens=256, temperature=0, seed=42, enable_thinking=False)
        result = run_episode(path, task, client, max_steps=8, run_label="fit-" + task.variant_id)
        replay_episode(result["journal"], executor=RecordedResults(result["records"], result["states"]))
        passed += int(result["score"].task_success is True)
    runtime.end_owner("fit")
    return {"correct": passed, "tasks": len(tasks), "replay_clean": True,
            "workload": canonical_hash([t.task_sha256 for t in tasks])}


def load_model(path, config, dtype, torch):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    quant = config["method"] == "qlora"
    options = {}
    if quant:
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype, device_map={"": 0}, local_files_only=True,
                                                attn_implementation=config["attention"], **options)
    base.config.use_cache = False
    names = targets([n for n, layer in base.named_modules() if isinstance(layer, torch.nn.Linear)],
                    base.config.num_hidden_layers)
    if quant:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=config["rank"], lora_alpha=32,
                                            lora_dropout=0.0, use_rslora=False, target_modules="all-linear", bias="none"))
    actual = [n for n, p in model.named_parameters() if p.requires_grad]
    require(len(actual) == 2*len(names) and all(".lora_" in n and "embed" not in n and "lm_head" not in n
                                                for n in actual), "target_modules")
    require(all(any(f".{name}.lora_A." in n for n in actual) for name in names), "target_modules")
    return model, names


def train(job, env, root, drive, started):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from tidemark.scheduler import SchedulerPlan
    from ..runtime import WhetstoneRuntime

    spec = TrainingConfig(**job["spec"])
    cfg = spec.record()
    require(spec.run_id == root.name and spec.gpu != "cpu")
    require(env == job["environment"], "unsupported:environment")
    choose_dtype(env["probes"][cfg["method"]], spec.dtype)
    require(not spec.packed or env["flash"], "unsafe_packing")
    set_seed(spec.seed)
    local, weights = Path(job["local"]), Path(job["weights"])
    tokenizer = load_student(Path(job["tokenizer"]))
    template = build_training_template(tokenizer)
    manifest = checked(read(local / f"ws3-packing-{spec.gpu}/data-manifest.json"))
    train_rows, validation = prepare(local, spec.gpu, manifest, cfg, tokenizer, template)
    pin = load_lock().source(cfg["profile"])
    weight_files = {f for f in pin["files"] if f.endswith(".safetensors")}
    require({p.name for p in weights.glob("*.safetensors")} == weight_files)
    for name in sorted(weight_files | {"config.json", "model.safetensors.index.json", "generation_config.json"}):
        expected = pin["files"][name]
        require((weights / name).stat().st_size == expected["bytes"] and digest(weights / name) == expected["sha256"])
    fit = TrainingFit.estimate(read(weights / "config.json"), cfg, torch.cuda.mem_get_info()[0])
    import resource
    write_json_durably(root / "estimate.json", dict(vars(fit), disk_free=shutil.disk_usage(root).free,
                       host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    torch.cuda.reset_peak_memory_stats()
    model, modules = load_model(weights, cfg, torch.bfloat16 if spec.dtype == "bf16" else torch.float16, torch)
    # A full-length forward/backward admission probe cannot shorten a row to fit.
    state = torch.cuda.get_rng_state()
    model.train()
    probe_ids = torch.full((spec.batch, 8192), tokenizer.eos_token_id, dtype=torch.long, device="cuda")
    probe_loss = model(input_ids=probe_ids, labels=probe_ids).loss
    require(torch.isfinite(probe_loss).item(), "non_finite_loss")
    probe_loss.backward()
    require(all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None), "non_finite_loss")
    model.zero_grad(set_to_none=True)
    del probe_loss, probe_ids
    torch.cuda.set_rng_state(state)
    fit_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    steps = cfg["max_steps"] if cfg["max_steps"] > 0 else math.ceil(len(train_rows)/16)*2
    identity = dict(config=cfg, run_id=root.name, model=pin, modules=modules, environment=env, template=template.record(),
                    manifest=manifest["sha256"], holdout=manifest["holdout"], shards=manifest["shards"],
                    contamination=manifest["decontamination"]["sha256"], held_out=list(load_holdout().held_out),
                    order=canonical_hash([canonical_hash([r["input_ids"], r["labels"], r.get("seq_lengths")])
                                          for r in train_rows]), validation=canonical_hash([r["sample_id"] for r in validation]),
                    samples=cfg["size"], steps=steps, frozen=job.get("frozen"))
    if spec.phase == "main":
        frozen = checked(read(local / job["freeze_name"]))
        selection = frozen["selected"]
        require(frozen["sha256"] == identity["frozen"] and selection["manifest"] == identity["manifest"]
                and selection["environment"] == env and selection["template"] == identity["template"])
        require(all(selection["config"][k] == cfg[k] for k in ("batch", "workers", "affinity", "seed", "packed")))
    for directory in (root, drive):
        if (directory / "identity.json").exists():
            require(read(directory / "identity.json") == identity)
    current = restore(root, drive, identity)
    if current and not (root / "report.json").exists() and (drive / "report.json").exists():
        for name in ("identity.json", "evidence.json", "report.json"):
            copy_verified(drive / name, root / name)
    if (root / "report.json").exists():
        return replay(root, identity)
    require(current or not any((d / "started.json").exists() for d in (root, drive)), "checkpoint_invalid")
    write_json_durably(root / "identity.json", identity)
    copy_verified(root / "identity.json", drive / "identity.json")
    write_json_durably(root / "started.json", {"identity": canonical_hash(identity)})
    copy_verified(root / "started.json", drive / "started.json")

    # The prepared labels and seq_lengths are authoritative. Never let TRL repack or truncate.
    columns = {"input_ids": [r["input_ids"] for r in train_rows], "labels": [r["labels"] for r in train_rows],
               "messages": [[{k: m.get(k) for k in ("role", "content")} for m in r["messages"]] for r in train_rows]}
    if spec.packed:
        columns["seq_lengths"] = [r["seq_lengths"] for r in train_rows]
    dataset = Dataset.from_dict(columns)
    history = read(current / "progress.json") if current else dict(tokens=0, examples=0, resumed=[], elapsed=0, peak=0)
    tokenizer.chat_template = template.training
    plan = SchedulerPlan(agent_slots=1, cpu_workers=max(1, spec.workers), io_threads=2, affinity=spec.affinity)
    with WhetstoneRuntime(plan, sampler_path=root / "samples.jsonl", disk_path=str(root)) as runtime, \
            ThreadPoolExecutor(1) as mirror, tempfile.TemporaryDirectory(dir=root) as temp:
        runtime.set_phase("report")
        pending = []
        drive_wait = []
        initial = history["elapsed"]

        class CountingTrainer(SFTTrainer):
            def compute_loss(self, model, inputs, **kwargs):
                loss = super().compute_loss(model, inputs, **kwargs)
                require(torch.isfinite(loss).all().item(), "non_finite_loss")
                mask = inputs.get("attention_mask")
                history["tokens"] += int(mask.sum()) if mask is not None else inputs["input_ids"].numel()
                history["examples"] += (int((inputs["position_ids"] == 0).sum()) if spec.packed
                                        else inputs["input_ids"].shape[0])
                return loss

        class Snapshot(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == state.max_steps:
                    control.should_save = True
                if spec.phase == "smoke" and state.global_step == 25:
                    control.should_save = control.should_training_stop = True

            def on_save(self, args, state, control, **kwargs):
                step = state.global_step
                folder = Path(temp) / f"checkpoint-{step}"
                history.update(elapsed=initial + time.monotonic()-started,
                               peak=max(history["peak"], torch.cuda.max_memory_allocated()))
                write_json_durably(folder / "progress.json", history)
                if pending:
                    drive_wait.append(pending.pop().result())
                snapshot = publish(folder, root, identity, step)
                queued = time.monotonic()

                def mirror_step():
                    publish(snapshot, drive, identity, step, restore=True)
                    return time.monotonic() - queued

                pending.append(mirror.submit(mirror_step))

        args = SFTConfig(output_dir=temp, assistant_only_loss=True, dataset_kwargs={"skip_prepare_dataset": True},
                         max_length=8192, packing=spec.packed, packing_strategy="bfd", padding_free=spec.packed,
                         per_device_train_batch_size=spec.batch, gradient_accumulation_steps=cfg["accumulation"],
                         learning_rate=cfg["lr"], lr_scheduler_type="cosine", warmup_steps=math.ceil(steps*0.03),
                         weight_decay=cfg["weight_decay"], max_grad_norm=1.0, optim=cfg["optimizer"],
                         gradient_checkpointing=True, num_train_epochs=2, max_steps=cfg["max_steps"],
                         bf16=spec.dtype == "bf16", fp16=spec.dtype == "fp16", seed=spec.seed, data_seed=spec.seed,
                         save_steps=cfg["save_steps"], save_total_limit=2, logging_steps=1, logging_nan_inf_filter=False,
                         report_to="none", dataloader_num_workers=spec.workers, dataloader_prefetch_factor=cfg["prefetch"],
                         skip_memory_metrics=True)
        trainer = CountingTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                                  callbacks=[Snapshot()])
        example = dataset[0]
        batch = trainer.data_collator([example])
        require(batch["labels"].flatten().tolist() == example["labels"], "masked_empty")
        if spec.packed:
            require(batch["position_ids"].flatten().tolist() == train_rows[0]["position_ids"], "unsafe_packing")
        step = 0
        if current:
            step = read(current / "seal.json")["step"]
            shutil.copytree(current, Path(temp) / f"checkpoint-{step}")
            if step == steps:
                from peft import set_peft_model_state_dict
                from safetensors.torch import load_file
                set_peft_model_state_dict(model, load_file(str(current / "adapter_model.safetensors")))
        while step < steps:
            if step:
                history["resumed"].append(step)
            trainer.train(resume_from_checkpoint=True if step else None)
            drive_wait.append(pending.pop().result())
            checkpoint = latest(root, identity)
            new = read(checkpoint / "seal.json")["step"]
            require(step < new <= steps, "checkpoint_invalid")
            step = new
        model.eval()
        tokenizer.chat_template = template.source
        evidence = dict(tokens=history["tokens"], examples=history["examples"], resumed=history["resumed"],
                        peak_bytes=history["peak"], validation=[])
        for row in validation:
            with model.disable_adapter():
                base = nll(model, row, torch)
            evidence["validation"].append(dict(id=row["sample_id"], split=row["split"], family=row["family"],
                                               source=row["provenance"], base=base, adapter=nll(model, row, torch)))
        if spec.phase == "tune":
            evidence["tasks"] = task_smoke(model, tokenizer, root / "tasks", runtime)
        evidence.update(measured_fit_peak=fit_peak, mirror_seconds=drive_wait,
                        peak_ram_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        seconds=initial + time.monotonic()-started, resources=runtime.stats(),
                        utilization=runtime.utilization(("report",), warmup_s=0))
    seal = read(latest(root, identity) / "seal.json")
    report = summarize(identity, seal, evidence)
    write_json_durably(root / "evidence.json", evidence)
    write_json_durably(root / "report.json", dict(report, sha256=canonical_hash(report)))
    return replay(root, identity)


def main(path):
    started = time.monotonic()
    job = read(path)
    root = path.parent
    drive = Path(job["drive"])
    env = probe()
    if job["mode"] == "environment":
        write_json_durably(root / "environment.json", env)
        copy_verified(root / "environment.json", drive / "environment.json")
    else:
        train(job, env, root, drive, started)
        for name in ("estimate.json", "samples.jsonl", "evidence.json", "report.json"):
            if (root / name).exists():
                copy_verified(root / name, drive / name)


if __name__ == "__main__":
    request = Path(sys.argv[1])
    try:
        main(request)
    except Exception as error:
        reason = str(error)
        if "out of memory" in reason.lower():
            reason = "did_not_fit"
        allowed = {"did_not_fit", "unsupported:environment", "unsupported:bf16", "unsafe_packing", "checkpoint_invalid",
                   "data_identity_mismatch", "masked_empty", "non_finite_loss", "validation_missing", "insufficient_data",
                   "target_modules", "validation_leakage"}
        write_json_durably(request.parent / "failure.json", {"status": reason if reason in allowed else "infrastructure",
                                                           "type": type(error).__name__})
        sys.exit(2)
