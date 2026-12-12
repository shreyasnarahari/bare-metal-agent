"""Whetstone part 5 export: PEFT, unmerged GGUF LoRA, full-precision merge and requantization, and the vLLM module.

**Source.** ``export_adapter`` re-derives one sealed part 4 run (``artifacts.training_source``), validates the adapter
against the exact HF config (``artifacts.inspect_adapter``) and exports the requested rows in a fixed order: ``peft``
(the exact ``save_pretrained`` files, byte-for-byte, never rewritten), then each GGUF LoRA, merged and vLLM row.

**Paths.** ``lora-*`` runs the pinned ``convert_lora_to_gguf.py --base <exact HF dir> --outtype f16`` dry run, then
the real conversion; the output is only ever applied to the explicitly fitted Q4_K_M/Q8_0 base. ``merged-*`` merges in
the isolated training environment on the full-precision bf16 source (never the NF4/4-bit training base), converts the
merged directory to bf16 GGUF (dry run first) and quantizes it again with the pinned ``llama-quantize``; each
quantization is its own artifact and the second quantization is recorded. ``vllm-peft`` keeps the PEFT files and the
canonical chat template for a startup ``--lora-modules`` declaration: no merge, no conversion.

**Atomicity and resume.** Every output is written to a hidden staging directory, fsynced, validated, sealed with its
manifest and renamed into place; then mirrored to Drive object-first, manifest-last. Resume reuses only a verified
local or durable artifact; a staging directory or a final directory without a manifest is a partial conversion and
is removed, never finished. An existing artifact bound to a different training identity is refused
(``adapter_identity_mismatch``). Every failure keeps its code, the exact (root-templated) command, the first failed
file/tensor/probe and a bounded, secret-scrubbed log tail.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumbline.runner import copy_verified, write_json_durably
from toolsmith.evaluation.models import canonical_hash

from .artifacts import (ADAPTER_FILES, DECLARED_ROWS, GGUF_FILE_TYPES, LLAMA_CPP_PIN, MANIFEST, ROWS, SERVED_ROWS,
                        VLLM_PIN, ArtifactError, adapter_label, export_name, fail_unless, file_inventory,
                        inspect_adapter, seal_manifest, source_identity, training_source, verify_artifact)
from .eval.drivers import EXPORT_DRIVER_VERSION, converter_argv, driver_argv, driver_environment, quantize_argv
from .training.config import TARGETS, digest, read

EXPORT_VERSION = 1
HF_META = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
TOKENIZER_COPY = ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
SMOKE_ROWS = ("lora-q4km", "vllm-peft")
DRIVER_CODES = ("unsupported:converter", "conversion_failed", "merge_into_quantized_refused", "unsupported:tensor",
                "did_not_fit")
LOG_TAIL = 4000


@dataclass(frozen=True)
class Toolchain:
    """The isolated conversion toolchain and the exact inputs (module docstring)."""

    convert_python: Path
    llama_cpp: Path
    model_dir: Path
    quantize: Path | None = None
    merge_python: Path | None = None
    base_ggufs: Mapping[str, Path] = field(default_factory=dict)
    pins: Mapping[str, str] = field(default_factory=lambda: dict(LLAMA_CPP_PIN))
    threads: int = 4
    evidence_class: str = "live_unscored"
    secrets: tuple[str, ...] = ()


def base_pins(lock: Any, profile: str = "base4b") -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The exact HF source pin (every file) and the Q4_K_M/Q8_0 GGUF pins of ``profile``."""
    entry, gguf = lock.source(profile), lock.gguf(profile)
    source = {"repo": entry["repo"], "revision": entry["revision"], "files": dict(entry["files"]),
              "weights": list(entry["weights"]), "template": dict(entry["template"]), "config": dict(entry["config"])}
    files = {gguf["quantization"]: gguf["serving_file"], **dict(gguf.get("alternates") or {})}
    ggufs = {quant: {"repo": gguf["repo"], "revision": gguf["revision"], "file": name, "quantization": quant,
                     "bytes": gguf["files"][name]["bytes"], "sha256": gguf["files"][name]["sha256"]}
             for quant, name in files.items()}
    return source, ggufs


def run_command(argv: Sequence[str], *, log: Path, env: Mapping[str, str], cwd: Path) -> int:
    """One isolated command; stdout and stderr go to ``log`` and never to the notebook."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as handle:
        return subprocess.run(list(argv), env=dict(env), cwd=cwd, stdin=subprocess.DEVNULL, stdout=handle,
                              stderr=subprocess.STDOUT, check=False).returncode


def _scrub(path: Path, secrets: Sequence[str]) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    clean = text
    for secret in secrets:
        if secret:
            clean = clean.replace(secret, "[REDACTED]")
    if clean != text:
        path.write_text(clean, encoding="utf-8")
    return clean[-LOG_TAIL:]


def _template(argv: Sequence[str], roots: Mapping[str, Path]) -> list[str]:
    out = []
    for item in argv:
        for name, root in sorted(roots.items(), key=lambda kv: -len(str(kv[1]))):
            item = item.replace(str(root), "{" + name + "}")
        out.append(item)
    return out


class Exporter:
    """One adapter's export (module docstring). ``runner`` executes isolated commands (tests inject fakes)."""

    def __init__(self, run_root: Path, *, local: Path, records: Path, gpu: str, tools: Toolchain,
                 source_pin: Mapping[str, Any], gguf_pins: Mapping[str, Mapping[str, Any]],
                 runner: Callable[..., int] = run_command, mirror: bool = True) -> None:
        self.local, self.records, self.gpu, self.tools = Path(local), Path(records), gpu, tools
        self.source_pin, self.gguf_pins, self.runner, self.mirror = dict(source_pin), dict(gguf_pins), runner, mirror
        self.source = training_source(run_root)
        self.label = adapter_label(Path(run_root).name, gpu)
        fail_unless(self.source["profile"] == "base4b", "adapter_identity_mismatch",
                    f"{self.source['profile']} needs its own export profile")
        self.commands: list[list[str]] = []
        self._merged: dict[str, Any] | None = None
        self._mirrors: list[Any] = []

    # Inputs

    def verify_inputs(self, rows: Sequence[str]) -> dict[str, Any]:
        tools, pins = self.tools, self.tools.pins
        needed = {"convert_lora_to_gguf.py"} if any(ROWS[r]["family"] == "gguf_lora" for r in rows) else set()
        merged = any(ROWS[r]["family"] == "merged_gguf" for r in rows)
        if merged:
            needed.add("convert_hf_to_gguf.py")
            fail_unless(tools.quantize is not None and Path(tools.quantize).is_file(), "unsupported:converter",
                        "llama-quantize binary")
            fail_unless(tools.merge_python is not None, "unsupported:converter", "isolated merge interpreter")
        for name in sorted(needed):
            path = Path(tools.llama_cpp) / name
            fail_unless(path.is_file() and digest(path) == pins[name], "unsupported:converter",
                        f"{name} differs from the pinned SHA-256")
        names = list(HF_META) + (list(self.source_pin["weights"]) + ["model.safetensors.index.json"] if merged else [])
        for name in names:
            expected, path = self.source_pin["files"][name], Path(tools.model_dir) / name
            fail_unless(path.is_file(), "artifact_missing", f"base {name}")
            fail_unless(path.stat().st_size == expected["bytes"] and digest(path) == expected["sha256"],
                        "adapter_identity_mismatch", f"base {name} differs from the pin")
        text = read(Path(tools.model_dir) / "tokenizer_config.json").get("chat_template")
        from .profiles import template_identity

        fail_unless(isinstance(text, str) and template_identity(text)["sha256"] == self.source_pin["template"]["sha256"],
                    "template_mismatch", "tokenizer_config.json#chat_template")
        for row in rows:
            quant = ROWS[row].get("base_quantization")
            if quant:
                pin, path = self.gguf_pins[quant], tools.base_ggufs.get(quant)
                fail_unless(path is not None and Path(path).is_file(), "artifact_missing", f"base {quant} GGUF")
                fail_unless(Path(path).stat().st_size == pin["bytes"] and digest(path) == pin["sha256"],
                            "artifact_hash_mismatch", f"base {quant} GGUF differs from the pin")
        self.config = read(Path(tools.model_dir) / "config.json")
        self.inventory = inspect_adapter(Path(self.source["checkpoint"]), self.config, rank=self.source["rank"],
                                         alpha=self.source["alpha"])
        self.identity = source_identity(self.source, self.inventory)
        return {"converters": {name: pins[name] for name in sorted(needed)}, "llama_cpp": {
            "ref": pins["ref"], "commit": pins["commit"]}, "quantize_sha256": digest(tools.quantize) if merged else None,
            "base_files": sorted(names), "adapter": self.identity["adapter"]}

    def hf_identity(self) -> dict[str, Any]:
        pin = self.source_pin
        return {"repo": pin["repo"], "revision": pin["revision"], "precision": "bf16_full",
                "files": {name: pin["files"][name]["sha256"] for name in HF_META},
                "template_sha256": pin["template"]["sha256"]}

    # Execution

    def roots(self, staging: Path | None = None) -> dict[str, Path]:
        roots = {"hf": Path(self.tools.model_dir), "llama_cpp": Path(self.tools.llama_cpp), "local": self.local}
        if self.tools.quantize is not None:
            roots["quantize"] = Path(self.tools.quantize)
        if staging is not None:
            roots["artifact"] = staging
        return roots

    def env(self, home: Path) -> dict[str, str]:
        return driver_environment(home=home, threads=self.tools.threads)

    def driver(self, python: Path, step: str, payload: Mapping[str, Any], *, work: Path, staging: Path | None = None
               ) -> dict[str, Any]:
        result, request = work / f"{step}.result.json", work / f"{step}.request.json"
        result.unlink(missing_ok=True)
        write_json_durably(request, {"version": EXPORT_DRIVER_VERSION, "step": step, "result": str(result), **payload})
        argv = driver_argv(python, request)
        self.commands.append(_template(payload.get("argv") or argv, self.roots(staging)))
        log = work / "logs" / f"{step}.log"
        code = self.runner(argv, log=log, env=self.env(work), cwd=work)
        tail = _scrub(log, self.tools.secrets)
        outcome = read(result) if result.is_file() else {"status": "infrastructure"}
        if code != 0 or outcome.get("status") != "completed":
            status = outcome.get("status")
            raise ArtifactError(status if status in DRIVER_CODES else "infrastructure",
                                f"{step}: {outcome.get('detail') or outcome.get('type') or 'exit ' + str(code)}; "
                                f"log: {tail[-600:]}")
        return outcome

    def converter(self, step: str, script: str, *, work: Path, out: Path, staging: Path | None = None,
                  **paths: Path) -> dict[str, Any]:
        path = Path(self.tools.llama_cpp) / script
        argv = converter_argv(step, script=path, out=out, **paths)
        outcome = self.driver(Path(self.tools.convert_python), step,
                              {"script": str(path), "script_sha256": self.tools.pins[script], "argv": argv},
                              work=work, staging=staging)
        if step.endswith("dry_run"):
            fail_unless(not out.exists(), "conversion_failed", f"{step} wrote {out.name}")
        return outcome

    def gguf(self, path: Path, *, adapter: bool, file_type: int | None = None) -> dict[str, Any]:
        from .profiles import GgufFormatError, gguf_summary, read_gguf_metadata

        try:
            metadata = read_gguf_metadata(path)
        except (OSError, GgufFormatError) as exc:
            raise ArtifactError("conversion_failed", f"{path.name}: not a readable GGUF") from exc
        layers = self.config["num_hidden_layers"]
        fail_unless(metadata.get("general.architecture") == "qwen3", "conversion_failed", f"{path.name}: architecture")
        if adapter:
            fail_unless(metadata.get("general.type") == "adapter" and metadata.get("adapter.type") == "lora",
                        "conversion_failed", f"{path.name}: not a LoRA adapter GGUF")
            fail_unless(metadata.get("gguf.tensor_count") == 2 * layers * len(TARGETS), "unsupported:tensor",
                        f"{path.name}: {metadata.get('gguf.tensor_count')} tensors")
            alpha = metadata.get("adapter.lora.alpha")
            fail_unless(alpha is None or float(alpha) == float(self.source["alpha"]), "adapter_identity_mismatch",
                        f"{path.name}: alpha {alpha}")
            return {"type": "lora", "tensors": metadata["gguf.tensor_count"], "alpha": alpha}
        summary = gguf_summary(metadata)
        fail_unless(summary["block_count"] == layers and summary["file_type"] == file_type, "conversion_failed",
                    f"{path.name}: block_count {summary['block_count']} file_type {summary['file_type']}")
        return {**summary, "template_policy": "canonical Hugging Face template; the embedded one is metadata only"}

    # Rows

    def peft_dir(self) -> Path:
        return self.local / export_name(self.label, "peft", self.gpu)

    def build(self, row: str, staging: Path) -> tuple[dict, dict, dict | None, dict | None]:
        family, source = ROWS[row]["family"], Path(self.source["checkpoint"])
        if family == "peft":
            for name in ADAPTER_FILES:
                copy_verified(source / name, staging / name)
                fail_unless(digest(staging / name) == self.source["files"][name][1], "adapter_identity_mismatch", name)
            return self.hf_identity(), {"kind": "save_pretrained_copy", "rewritten": False}, None, None
        peft = verify_artifact(self.peft_dir())
        derived = {"row": "peft", "artifact_id": peft["artifact_id"], "sha256": peft["sha256"]}
        if family == "gguf_lora":
            out = staging / "adapter.f16.gguf"
            for step in ("lora_dry_run", "lora"):
                self.converter(step, "convert_lora_to_gguf.py", work=staging, out=out, staging=staging,
                               base=Path(self.tools.model_dir), peft=self.peft_dir())
            facts = self.gguf(out, adapter=True)
            quant = ROWS[row]["base_quantization"]
            base = {"hf": self.hf_identity(), "gguf": self.gguf_pins[quant]}
            conversion = {"kind": "gguf_lora", "script": "convert_lora_to_gguf.py",
                          "script_sha256": self.tools.pins["convert_lora_to_gguf.py"], "outtype": "f16",
                          "llama_cpp": {k: self.tools.pins[k] for k in ("ref", "commit")}, "gguf": facts,
                          "driver_version": EXPORT_DRIVER_VERSION, "applied_to": quant}
            return base, conversion, None, derived
        if family == "merged_gguf":
            merged = self.merged()
            quant = ROWS[row]["quantization"]
            out = staging / f"model.{quant}.gguf"
            argv = quantize_argv(self.tools.quantize, merged["gguf"], out, quant)
            self.commands.append(_template(argv, {**self.roots(staging), "scratch": merged["scratch"]}))
            code = self.runner(argv, log=staging / "logs" / "quantize.log", env=self.env(staging), cwd=staging)
            tail = _scrub(staging / "logs" / "quantize.log", self.tools.secrets)
            fail_unless(code == 0 and out.is_file(), "conversion_failed", f"llama-quantize {quant}: {tail[-600:]}")
            for name in merged["logs"]:
                copy_verified(merged["scratch"] / "logs" / name, staging / "logs" / f"merge-{name}")
            conversion = {"kind": "merged_gguf", "merge": "peft.merge_and_unload on the full-precision bf16 source",
                          "merge_dtype": "bf16", "merge_device": "cpu", "quantization": quant,
                          "arithmetic": f"{self.source['method']}_adapter_merged_into_bf16_then_{quant}",
                          "script": "convert_hf_to_gguf.py", "script_sha256": self.tools.pins["convert_hf_to_gguf.py"],
                          "quantize_sha256": digest(self.tools.quantize), "gguf": self.gguf(
                              out, adapter=False, file_type=GGUF_FILE_TYPES[quant]),
                          "llama_cpp": {k: self.tools.pins[k] for k in ("ref", "commit")},
                          "driver_version": EXPORT_DRIVER_VERSION}
            return self.hf_identity(), conversion, merged["record"], derived
        from .profiles import template_identity

        text = read(Path(self.tools.model_dir) / "tokenizer_config.json")["chat_template"]
        identity = template_identity(text)
        fail_unless(identity["sha256"] == self.source_pin["template"]["sha256"], "template_mismatch", "chat_template")
        (staging / "chat_template.jinja").write_text(text, encoding="utf-8")
        for name in ADAPTER_FILES:
            copy_verified(self.peft_dir() / name, staging / name)
        conversion = {"kind": "peft_startup_module", "merged": False, "converted": False,
                      "chat_template_sha256": identity["sha256"], "max_lora_rank": ROWS[row]["max_lora_rank"],
                      "max_loras": ROWS[row]["max_loras"], "runtime_lora_updating": False,
                      "vllm": {k: VLLM_PIN[k] for k in ("package", "version", "commit")}}
        return self.hf_identity(), conversion, None, derived

    def merged(self) -> dict[str, Any]:
        """The merged bf16 HF directory and its bf16 GGUF, built once per export in local scratch."""
        if self._merged is not None:
            return self._merged
        scratch = self.local / f"ws5-scratch-{self.label}-{self.gpu}"
        if scratch.exists():
            shutil.rmtree(scratch)  # never finish a partial merge
        (scratch / "logs").mkdir(parents=True)
        weights = sum(self.source_pin["files"][name]["bytes"] for name in self.source_pin["weights"])
        fail_unless(shutil.disk_usage(self.local).free >= 3 * weights, "did_not_fit",
                    f"local disk below {3 * weights} bytes for merge, bf16 GGUF and quantization")
        out = scratch / "merged-bf16"
        result = self.driver(Path(self.tools.merge_python), "merge", {
            "base": str(self.tools.model_dir), "peft": str(self.peft_dir()), "out": str(out),
            "copy": list(TOKENIZER_COPY), "expected_modules": self.config["num_hidden_layers"] * len(TARGETS)},
            work=scratch)
        config = read(out / "config.json")
        fail_unless(not config.get("quantization_config"), "merge_into_quantized_refused", "merged config")
        fail_unless((config.get("dtype") or config.get("torch_dtype")) == "bfloat16"
                    and config.get("architectures") == ["Qwen3ForCausalLM"], "conversion_failed", "merged config dtype")
        fail_unless(digest(out / "tokenizer_config.json") == self.source_pin["files"]["tokenizer_config.json"]["sha256"],
                    "template_mismatch", "merged tokenizer_config.json")
        gguf = scratch / "merged.bf16.gguf"
        for step in ("hf_dry_run", "hf"):
            self.converter(step, "convert_hf_to_gguf.py", work=scratch, out=gguf, merged=out)
        facts = self.gguf(gguf, adapter=False, file_type=GGUF_FILE_TYPES["BF16"])
        names = [p.name for p in out.iterdir() if p.is_file()]
        record = {"merge": {k: result[k] for k in ("adapted_modules", "dtype", "device", "packages") if k in result},
                  "merged_files": file_inventory(out, names), "bf16_gguf": [gguf.stat().st_size, digest(gguf)],
                  "bf16_gguf_facts": facts}
        self._merged = {"scratch": scratch, "gguf": gguf, "record": record,
                        "logs": sorted(p.name for p in (scratch / "logs").iterdir())}
        return self._merged

    # Publication and resume

    def mirror_artifact(self, final: Path, manifest: Mapping[str, Any]) -> None:
        durable = self.records / final.name
        for name in sorted(manifest["files"]):
            copy_verified(final / name, durable / name)
        copy_verified(final / MANIFEST, durable / MANIFEST)  # manifest last
        verify_artifact(durable)

    def resume(self, row: str) -> dict[str, Any] | None:
        name = export_name(self.label, row, self.gpu)
        final, durable = self.local / name, self.records / name
        stale = self.local / f".{name}.partial"
        if stale.exists():
            shutil.rmtree(stale)  # an interrupted conversion is never finished
        if (final / MANIFEST).is_file():
            manifest = verify_artifact(final)
            if self.mirror and not (durable / MANIFEST).is_file():
                self.mirror_artifact(final, manifest)
            return manifest
        if final.exists():
            shutil.rmtree(final)  # a directory without its manifest never finished
        if (durable / MANIFEST).is_file():
            manifest = verify_artifact(durable)
            staging = self.stage(name)
            for file in sorted(manifest["files"]):
                copy_verified(durable / file, staging / file)
            copy_verified(durable / MANIFEST, staging / MANIFEST)
            verify_artifact(staging)
            os.replace(staging, final)
            return manifest
        return None

    def stage(self, name: str) -> Path:
        staging = self.local / f".{name}.partial"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        return staging

    def export(self, row: str) -> dict[str, Any]:
        name = export_name(self.label, row, self.gpu)
        existing = self.resume(row)
        if existing is not None:
            fail_unless(existing["semantic"]["source"] == self.identity, "adapter_identity_mismatch",
                        f"{name} was exported from a different training identity")
            return existing
        staging = self.stage(name)
        start = len(self.commands)
        try:
            base, conversion, intermediate, derived = self.build(row, staging)
            names = [str(p.relative_to(staging)) for p in staging.rglob("*") if p.is_file()
                     and not p.name.endswith((".request.json", ".result.json"))]
            for path in staging.glob("*.json"):
                if path.name.endswith((".request.json", ".result.json")):
                    path.unlink()
            manifest = seal_manifest(row=row, label=self.label, gpu=self.gpu, source=self.identity, base=base,
                                     conversion=conversion, files=file_inventory(staging, names),
                                     evidence_class=self.tools.evidence_class, commands=self.commands[start:],
                                     intermediate=intermediate, derived_from=derived)
            write_json_durably(staging / MANIFEST, manifest)
            verify_artifact(staging)
            os.replace(staging, self.local / name)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return manifest

    def run(self, rows: Sequence[str]) -> dict[str, Any]:
        rows = [row for row in rows if row != "peft"]
        fail_unless(set(rows) <= set(SERVED_ROWS), "adapter_identity_mismatch", f"rows {rows}")
        outcomes: dict[str, Any] = {}
        with ThreadPoolExecutor(1) as mirrors:
            try:
                inputs = self.verify_inputs(rows)
            except ArtifactError as error:
                return {"label": self.label, "status": "blocked", "source": self.source["run_id"],
                        "failure": {"code": error.code, "detail": error.detail}, "rows": {}}
            for row in ("peft", *rows):
                try:
                    manifest = self.export(row)
                except ArtifactError as error:
                    failure = {"row": row, "code": error.code, "detail": error.detail,
                               "commands": self.commands[-2:], "evidence_class": self.tools.evidence_class}
                    path = self.local / f"{export_name(self.label, row, self.gpu)}.failure.json"
                    write_json_durably(path, failure)
                    if self.mirror:
                        copy_verified(path, self.records / path.name)
                    outcomes[row] = {"status": error.code, "detail": error.detail}
                    if row == "peft":
                        break
                    continue
                if self.mirror and not (self.records / export_name(self.label, row, self.gpu) / MANIFEST).is_file():
                    self._mirrors.append(mirrors.submit(self.mirror_artifact, self.local / export_name(
                        self.label, row, self.gpu), manifest))
                outcomes[row] = {"status": "exported", "artifact_id": manifest["artifact_id"],
                                 "sha256": manifest["sha256"], "alias": (manifest["serving"] or {}).get("alias"),
                                 "files": manifest["files"]}
            for future in self._mirrors:
                future.result()
        if self._merged is not None:
            shutil.rmtree(self._merged["scratch"], ignore_errors=True)
        exported = all(v["status"] == "exported" for v in outcomes.values()) and len(outcomes) == len(rows) + 1
        return {"label": self.label, "status": "exported" if exported else "blocked", "source": self.source["run_id"],
                "inputs": inputs, "rows": outcomes}


def toolchain_from_env(env: Mapping[str, str], *, defaults: Mapping[str, Any] | None = None,
                       secrets: Sequence[str] = ()) -> Toolchain | str:
    """The toolchain from ``WHETSTONE_*`` settings, or the reason the export is not run."""
    values = {**(defaults or {}), **{k: v for k, v in env.items() if k.startswith("WHETSTONE_") and v}}
    for name in ("WHETSTONE_CONVERT_PYTHON", "WHETSTONE_LLAMA_CPP_DIR", "WHETSTONE_MODEL_DIR"):
        if not values.get(name):
            return f"{name} required"
    if Path(values["WHETSTONE_CONVERT_PYTHON"]).absolute() == Path(sys.executable).absolute():
        return "WHETSTONE_CONVERT_PYTHON must be an isolated interpreter"
    ggufs = {quant: Path(values[key]) for quant, key in (("Q4_K_M", "WHETSTONE_BASE_Q4_GGUF"),
                                                          ("Q8_0", "WHETSTONE_BASE_Q8_GGUF")) if values.get(key)}
    secrets = tuple(item for item in (*secrets, *(env.get(name) for name in ("HF_TOKEN", "LOCAL_KEY"))) if item)
    return Toolchain(convert_python=Path(values["WHETSTONE_CONVERT_PYTHON"]), llama_cpp=Path(values["WHETSTONE_LLAMA_CPP_DIR"]),
                     model_dir=Path(values["WHETSTONE_MODEL_DIR"]),
                     quantize=Path(values["WHETSTONE_QUANTIZE"]) if values.get("WHETSTONE_QUANTIZE") else None,
                     merge_python=Path(values["WHETSTONE_TRAIN_PYTHON"]) if values.get("WHETSTONE_TRAIN_PYTHON") else None,
                     base_ggufs=ggufs, threads=max(1, min(8, os.cpu_count() or 1)), secrets=secrets)


def rows_for(label: str, env: Mapping[str, str]) -> tuple[str, ...]:
    if label.startswith("smoke-"):
        return SMOKE_ROWS  # M1: the smoke adapter on both server families
    rows = tuple(item for item in env.get("WHETSTONE_ARTIFACT_ROWS", ",".join(DECLARED_ROWS)).split(",") if item)
    fail_unless(rows and set(rows) <= set(SERVED_ROWS) and len(set(rows)) == len(rows), "adapter_identity_mismatch",
                f"WHETSTONE_ARTIFACT_ROWS {rows}")
    return rows


def run_export(*, local: Path, records: Path, gpu: str, affinity: str, env: Mapping[str, str], lock: Any = None,
               defaults: Mapping[str, Any] | None = None, runner: Callable[..., int] = run_command,
               serving: bool = False, secrets: Sequence[str] = ()) -> dict[str, Any]:
    """The ``whetstone-export`` phase: every declared adapter and row, resumable, with one retained summary."""
    fail_unless(not serving, "serving_active", "stop every model server before conversion")
    fail_unless(gpu in ("t4", "l4") and affinity in ("pinned", "work_conserving"), "adapter_identity_mismatch", gpu)
    tools = toolchain_from_env(env, defaults=defaults, secrets=secrets)
    if isinstance(tools, str):
        return {"status": "not_run", "reason": tools}
    if lock is None:
        from .profiles import load_lock

        lock = load_lock()
    source_pin, gguf_pins = base_pins(lock)
    suffix = "-wc" if affinity == "work_conserving" else ""
    labels = [item for item in env.get("WHETSTONE_EXPORT_ADAPTERS", "smoke-qlora,main-qlora-r32").split(",") if item]
    results = {}
    for label in labels:
        root = Path(local) / f"ws4-{label}-{gpu}{suffix}"
        if not (root / "report.json").is_file():
            results[label] = {"status": "not_run", "reason": "training_report_required"}
            continue
        try:
            exporter = Exporter(root, local=Path(local), records=Path(records), gpu=gpu, tools=tools,
                                source_pin=source_pin, gguf_pins=gguf_pins, runner=runner)
            results[label] = exporter.run(rows_for(label, env))
        except ArtifactError as error:
            results[label] = {"status": "blocked", "failure": {"code": error.code, "detail": error.detail}}
    summary = {"version": EXPORT_VERSION, "phase": "export", "scored": False, "gpu": gpu, "affinity": affinity,
               "evidence_class": tools.evidence_class, "adapters": results}
    summary["sha256"] = canonical_hash(summary)
    path = Path(local) / f"ws5-export-{gpu}{suffix}.json"
    write_json_durably(path, summary)
    copy_verified(path, Path(records) / path.name)
    statuses = {result["status"] for result in results.values()}
    # An adapter that was never trained stays not_run beside the exported ones; any failure blocks.
    status = "blocked" if statuses - {"exported", "not_run"} else "exported" if "exported" in statuses else "not_run"
    return {"status": status, "adapters": {label: {k: v for k, v in result.items() if k in (
        "status", "reason", "failure", "rows")} for label, result in results.items()}}


__all__ = ["EXPORT_VERSION", "Exporter", "SMOKE_ROWS", "Toolchain", "base_pins", "rows_for", "run_command",
           "run_export", "toolchain_from_env"]
