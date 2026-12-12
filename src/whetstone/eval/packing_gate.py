"""The part 3 CPU packing gate and the isolated corpus/packing worker.

``run_packing_gate`` executes, on CPU only (never training evidence):

1. **Render and over-context.** The two-sample boundary fixtures and the decontamination-kept fixture rows are
   rendered through part 2's exact template path with the CPU fixture tokenizer; the planted overlength
   conversation is ``over_context`` with its actual length and never packed.
2. **Bins.** Deterministic BFD bins over whole samples; ``check_bins`` proves no token was lost or reordered, positions
   restart at every sample, ``cu_seq_lens`` are exact and each sample's first label is ``-100``; tampered bins are
   caught at the exact invariant.
3. **Attention.** With Torch available, a tiny boundary-aware attention model passes the two-sample isolation probe
   and a deliberately leaky one fails it; the CPU decision is always the explicit unpacked fallback because no
   FlashAttention probe ran (``unsafe_packing:attention_probe_not_run``), while a fake passing probe plus TRL check
   would freeze a packed decision with its bin hash.
4. **Shards.** Raw and packed shards are written and verified; a changed byte is refused.

``launch`` runs the live ``corpus`` (render, over-context ledger, arms) or ``packing`` (TRL pack check, live attention
probe, packed or unpacked shards) phase offline in the isolated Python 3.12 environment, like part 2's trace worker.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..holdouts import ROOT

GATE_EVIDENCE = "cpu_control_not_a_training_result"
FIXTURES = ROOT / "tests" / "fixtures" / "whetstone" / "packing"


def boundary_records() -> list[dict[str, Any]]:
    return json.loads((FIXTURES / "boundary.json").read_text(encoding="utf-8"))["records"]


def toy_forward(torch: Any, *, vocab: int = 97, width: int = 16, leaky: bool = False, seed: int = 7) -> Any:
    """A one-layer causal attention model whose mask restarts at every position-id reset (``leaky`` ignores resets)."""
    generator = torch.Generator().manual_seed(seed)
    embed = torch.randn(vocab, width, generator=generator, requires_grad=True)
    query, key, value, out = (torch.randn(width, width, generator=generator) for _ in range(4))
    head = torch.randn(width, vocab, generator=generator)

    def forward(input_ids: Any, positions: Any) -> Any:
        hidden = embed[input_ids[0]]
        length = hidden.shape[0]
        segment = torch.cumsum((positions[0] == 0).long(), dim=0)
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool))
        mask = causal if leaky else causal & (segment[:, None] == segment[None, :])
        scores = (hidden @ query) @ (hidden @ key).T / width ** 0.5
        scores = scores.masked_fill(~mask, float("-inf"))
        mixed = torch.softmax(scores, dim=-1) @ (hidden @ value)
        return ((mixed @ out + hidden) @ head)[None]

    return forward


def attention_gate() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"status": "not_run", "reason": "torch_unavailable"}
    from ..packing import isolation_probe

    a, b = [3, 14, 15, 92, 65, 35], [89, 79, 32, 38, 46]
    safe = isolation_probe(toy_forward(torch), a, b, torch=torch, vocab=97)
    leaky = isolation_probe(toy_forward(torch, leaky=True), a, b, torch=torch, vocab=97)
    if not safe["safe"] or leaky["safe"]:
        raise ValueError("the isolation probe did not separate the boundary-aware and leaky models")
    return {"status": "checked", "boundary_aware": safe, "leaky": leaky, "backend": "cpu_reference_attention"}


def run_packing_gate(records: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    from ..decontaminate import load_mix
    from ..packing import (
        PackingConfig, PackingError, check_bins, over_context, pack, packing_decision, render_samples, verify_shards,
        write_shards,
    )
    from .renderer_gate import cpu_pair

    declaration = load_mix()
    config = PackingConfig.from_declaration(declaration)
    tokenizer, identity = cpu_pair()
    rows = [*boundary_records(), *records]
    rendered = list(render_samples(rows, tokenizer, identity, limit=config.max_seq_length))
    samples = [row for row in rendered if not row.get("ledger")]
    ledger = [row for row in rendered if row.get("ledger") == "over_context"]
    rejects = [row for row in rendered if row.get("ledger") == "render_reject"]
    if [row["source_id"] for row in ledger] != ["overlength"] or ledger[0]["token_count"] <= config.max_seq_length:
        raise ValueError("the planted overlength conversation was not recorded as over_context")
    kept, extra = over_context(samples, config)
    if extra:
        raise ValueError("an over-context sample survived rendering")
    bins, evidence = pack(kept, config)
    problems = check_bins(bins, kept, config)
    if problems:
        raise ValueError(f"packing invariants failed: {problems[0]}")
    tampered = {}
    for name, edit in (("token_loss", lambda item: item["input_ids"].pop()),
                       ("position_reset", lambda item: item["position_ids"].__setitem__(item["seq_lengths"][0], 99)),
                       ("trained_boundary", lambda item: item["labels"].__setitem__(0, item["input_ids"][0]))):
        copy = json.loads(json.dumps(bins))
        target = next(item for item in copy if len(item["seq_lengths"]) > 1)
        edit(target)
        tampered[name] = bool(check_bins(copy, kept, config))
    if not all(tampered.values()):
        raise ValueError(f"a tampered bin passed: {tampered}")
    attention = attention_gate()
    fallback = packing_decision(config, probe=None, trl=None, bins=evidence, micro_batch=1, gradient_accumulation=16)
    passing = packing_decision(config, probe={"safe": True, "backend": "flash_attention_2"}, trl={"ok": True},
                               bins=evidence, micro_batch=1, gradient_accumulation=16)
    if fallback["packed"] or fallback["reason"] != "unsafe_packing:attention_probe_not_run" or not passing["packed"]:
        raise ValueError("the packing decision did not fall back to unpacked without a live probe")
    with TemporaryDirectory() as tmp:
        shards = write_shards(tmp, "ws3-cpu-gate", kept, passing, config)
        verify_shards(tmp, shards)
        path = Path(tmp) / shards["packed"]["path"]
        data = bytearray(path.read_bytes())
        data[10] = (data[10] + 1) % 256
        path.write_bytes(bytes(data))
        try:
            verify_shards(tmp, shards)
            shard_tamper = "accepted"
        except PackingError:
            shard_tamper = "refused"
    if shard_tamper != "refused":
        raise ValueError("a tampered shard was accepted")
    return {"passed": True, "evidence": GATE_EVIDENCE, "live_results": "not_run", "config_sha256": config.sha256,
            "samples": len(kept), "render_rejects": len(rejects),
            "over_context": [{key: row[key] for key in ("source_id", "token_count", "limit")} for row in ledger],
            "bins": {key: evidence[key] for key in ("bins", "samples", "tokens", "padding_waste", "bin_sha256")},
            "tampered_detected": tampered, "attention": attention, "decision": {
                key: fallback[key] for key in ("packed", "reason", "fallback")},
            "packed_decision_with_fake_probe": passing["packed"], "shard_tamper": shard_tamper}


# The isolated live worker


ENV_KEYS = ("WHETSTONE_TRAIN_PYTHON", "WHETSTONE_TOKENIZER_DIR")


def launch(mode: str, *, local: str | Path, records: str | Path, gpu: str, inputs: Sequence[str | Path] = (),
           corpus: str | Path | None = None, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run ``corpus`` or ``packing`` offline in the isolated environment; missing settings leave it ``not_run``."""
    env = os.environ if env is None else env
    missing = [key for key in ENV_KEYS if not env.get(key)]
    if missing:
        return {"status": "not_run", "missing": missing}
    if mode not in ("corpus", "packing"):
        raise ValueError("mode is corpus or packing")
    run_id = f"ws3-{mode}-{gpu}"
    root = Path(local) / run_id
    config = {"version": 1, "mode": mode, "run_id": run_id, "tokenizer": env["WHETSTONE_TOKENIZER_DIR"],
              "inputs": [str(path) for path in inputs], "corpus": str(corpus) if corpus else None,
              "mirror": str(Path(records) / run_id)}
    from plumbline.runner import write_json_durably

    write_json_durably(root / "local-config.json", config)
    worker_env = {key: env[key] for key in ("HOME", "PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if key in env}
    worker_env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), HF_HUB_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    result = subprocess.run([env["WHETSTONE_TRAIN_PYTHON"], "-m", __name__, str(root)], env=worker_env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if result.returncode == 2 and (root / "failure.json").exists():
        return {"status": "failed", "reason": json.loads((root / "failure.json").read_text())["reason"]}
    if result.returncode:
        raise RuntimeError(f"{run_id} failed. Check the isolated environment and local inputs.")
    return json.loads((root / "report.json").read_text(encoding="utf-8"))


def run_corpus(root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """Render every kept record with the live student template, write the over-context ledger and every declared arm."""
    from ..decontaminate import load_mix
    from ..mix import declared_arms, select
    from ..packing import render_samples
    from ..public_data import read_records
    from ..rendering import build_training_template, load_student

    tokenizer = load_student(Path(config["tokenizer"]))
    identity = build_training_template(tokenizer)
    declaration = load_mix()
    records = [record for path in config["inputs"] for record in read_records(path)]
    samples, ledgers = [], {"over_context": [], "render_reject": []}
    with (root / "samples.jsonl").open("x", encoding="utf-8") as handle:
        for row in render_samples(records, tokenizer, identity):
            if row.get("ledger"):
                ledgers[row["ledger"]].append(row)
                continue
            handle.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
            samples.append({key: row[key] for key in ("sample_id", "source", "source_id", "category", "label", "split",
                                                      "provenance", "row_sha256", "token_count")})
    for name, rows in ledgers.items():
        (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    arms = []
    for arm in declared_arms(declaration):
        selected, manifest = select(samples, arm)
        (root / f"{manifest['label']}.ids.json").write_text(json.dumps([row["sample_id"] for row in selected]) + "\n")
        arms.append(manifest)
    (root / "arms.json").write_text(json.dumps(arms, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"samples": len(samples), "over_context": len(ledgers["over_context"]),
            "render_rejects": len(ledgers["render_reject"]), "template": identity.record(),
            "arms": {item["label"]: {"status": item["status"], "actual": item["actual"], "targets": item["targets"]}
                     for item in arms}, "files": ("samples.jsonl", "over_context.jsonl", "render_reject.jsonl", "arms.json")}


def live_probe(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The live FlashAttention isolation probe on a tiny randomly initialized model of the student architecture."""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        return {"status": "unavailable", "reason": f"import_{type(exc).__name__.lower()}"}
    if not torch.cuda.is_available():
        return {"status": "unavailable", "reason": "cuda_unavailable"}
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 0):
        return {"status": "unavailable", "reason": f"compute_capability_{major}{minor}_below_80", "backend": None}
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return {"status": "unavailable", "reason": "flash_attention_not_installed"}
    from ..packing import isolation_probe

    config = AutoConfig.from_pretrained(os.environ["WHETSTONE_TOKENIZER_DIR"], local_files_only=True)
    config.num_hidden_layers, config.hidden_size, config.intermediate_size = 2, 256, 512
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 64
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="flash_attention_2",
                                             torch_dtype=torch.bfloat16).cuda()

    def forward(input_ids: Any, positions: Any) -> Any:
        return model(input_ids=input_ids.cuda(), position_ids=positions.cuda()).logits.float().cpu()

    a, b = [list(item["input_ids"][:96]) for item in samples[:2]]
    result = isolation_probe(forward, a, b, torch=torch, vocab=config.vocab_size, tolerance=5e-2)
    return {"status": "checked", "backend": "flash_attention_2", "capability": f"{major}.{minor}", **result}


def run_packing(root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """TRL's pack check and the live probe decide packed or unpacked; the main arm's shards are written."""
    import trl.data_utils as data_utils

    from ..decontaminate import load_mix
    from ..mix import MixConfig
    from ..packing import PackingConfig, over_context, packing_decision, plan_bins, trl_pack_check, write_shards

    declaration = load_mix()
    packing = PackingConfig.from_declaration(declaration)
    corpus = Path(config["corpus"])
    main = MixConfig.main(declaration)
    ids = set(json.loads((corpus / f"{main.label}.ids.json").read_text(encoding="utf-8")))
    samples = [row for row in map(json.loads, (corpus / "samples.jsonl").read_text(encoding="utf-8").splitlines())
               if row["sample_id"] in ids]
    kept, ledger = over_context(samples, packing)
    if ledger:
        raise ValueError("over-context samples reached packing")
    _, evidence = plan_bins(kept, packing)
    reference = {"seq_lengths": evidence.pop("seq_lengths")}
    trl = trl_pack_check(data_utils, kept, packing, reference)
    probe = live_probe(kept)
    decision = packing_decision(packing, probe=probe, trl=trl, bins=evidence, micro_batch=1, gradient_accumulation=16)
    (root / "decision.json").write_text(json.dumps(decision, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    shards = write_shards(root, main.label, kept, decision, packing)
    (root / "shards.json").write_text(json.dumps(shards, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"decision": {key: decision[key] for key in ("packed", "reason", "fallback", "attention_implementation",
                                                        "bin_sha256", "sha256")},
            "trl": trl, "probe": probe, "shards": {key: shards[key] for key in ("raw", "packed", "sha256")},
            "files": ("decision.json", "shards.json", shards["raw"]["path"]) + ((shards["packed"]["path"],)
                                                                                 if shards.get("packed") else ())}


def run(root: Path) -> None:
    from plumbline.runner import copy_verified, write_json_durably

    started = time.monotonic()
    config = json.loads((root / "local-config.json").read_text(encoding="utf-8"))
    evidence = run_corpus(root, config) if config["mode"] == "corpus" else run_packing(root, config)
    mirror = Path(config["mirror"])
    for name in evidence.pop("files"):
        if (root / name).is_file():
            copy_verified(root / name, mirror / name)
    report = dict(evidence, run_id=config["run_id"], status="passed", scored=False, phase_wall_s=time.monotonic() - started,
                  evidence="live")
    report["sha256"] = canonical_hash({key: value for key, value in report.items() if key != "phase_wall_s"})
    write_json_durably(root / "report.json", report)
    copy_verified(root / "report.json", mirror / "report.json")


if __name__ == "__main__":
    import sys

    from ..normalize import Rejected
    from ..rendering import RenderError

    directory = Path(sys.argv[1])
    try:
        run(directory)
    except (Rejected, RenderError) as exc:
        from plumbline.runner import write_json_durably

        write_json_durably(directory / "failure.json", {"reason": exc.code})
        sys.exit(2)
