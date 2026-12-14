"""Live dependencies, immutable Drive checkpoints and record-only analysis."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from plumbline.runner import copy_verified, write_json_durably

from ..analyzer import ClockEvidence, analyze
from ..backends import Backends
from ..environment import environment
from ..jaeger import Jaeger
from ..manifest import manifest_sha256
from ..nvml import Sampler
from ..processes import digest
from ..prometheus import query_range
from ..recording import OtlpJsonExporter, read_spans
from ..trace_store import TraceStore
from ..waterfall import report

PHASES = (
    "observability-provision",
    "vllm-capability-probe",
    "serving-bringup",
    "m0-baseline",
    "analyzer-smoke",
)


def publish(source, destination):
    source, destination = Path(source), Path(destination)
    entries = {}
    for p in sorted(source.rglob("*")):
        if not p.is_file():
            continue
        if p.is_symlink() or p.name.endswith(".partial"):
            raise ValueError("unsafe checkpoint")
        sha = digest(p)
        entries[p.relative_to(source).as_posix()] = {"sha256": sha, "bytes": p.stat().st_size}
        obj = destination / "objects" / sha
        copy_verified(p, obj)
        if digest(obj) != sha:
            raise ValueError("changed checkpoint")
    manifest = destination / "checkpoint.json"
    write_json_durably(manifest, {"version": 1, "entries": entries})
    return digest(manifest)


def restore(source, destination, expected):
    source, destination = Path(source), Path(destination)
    manifest = source / "checkpoint.json"
    if digest(manifest) != expected or destination.exists():
        raise ValueError("checkpoint identity or active destination")
    data = json.loads(manifest.read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "snapshot"
        for name, entry in data["entries"].items():
            sha = entry["sha256"]
            if not (root / name).resolve().is_relative_to(root) or Path(sha).name != sha:
                raise ValueError("checkpoint path")
            obj = source / "objects" / sha
            if obj.stat().st_size != entry["bytes"] or digest(obj) != sha:
                raise ValueError(f"checkpoint/{name}")
            copy_verified(obj, root / name)
        root.rename(destination)


def require_live(manifest, smoke, records):
    if (
        manifest["evidence_class"] != "live"
        or smoke["evidence"] != "live"
        or not smoke["passed"]
        or smoke["run_id"] != manifest["run_id"]
        or not records
        or len(records) != smoke["spans"]
        or any(
            r["resource"].get("telltale.evidence") != "live"
            or r["source"]["run_id"] != manifest["run_id"]
            or r["clock_quality"] == "manual"
            for r in records
        )
    ):
        raise ValueError("live evidence required")


def load_nvml(site):
    # nvidia-ml-py registers dynamic exception classes via sys.modules[__name__].
    # Keep the kernel's own pynvml import independent of the pinned sampler.
    spec = importlib.util.spec_from_file_location("_telltale_pynvml", site / "pynvml.py")
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    try:
        spec.loader.exec_module(api)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return api


class Session:
    def __init__(self, root, llama_port):
        self.root = Path(root)
        self.targets = {"llama": llama_port}
        self.sampler = self.api = self.backends = None
        self.gaps = []

    def start(self):
        self.python, site = environment("obs", self.root / "env", os.getenv("TELLTALE_OBSERVABILITY_PYTHON"))
        try:
            api = load_nvml(site)
            api.nvmlInit()
            self.api = api
            self.device = api.nvmlDeviceGetHandleByIndex(0)
            self.sampler = Sampler(api, self.device)
            self.targets["nvml"] = self.sampler.start()
        except Exception as exc:
            self.gaps.append("nvml:" + type(exc).__name__)
            self.sampler = None
        try:
            from toolsmith.provision import free_port

            self.targets["agent"] = free_port(preferred=8000)
            self.targets["guard"] = free_port(preferred=self.targets["agent"] + 1)
            self.backends = Backends(self.root, self.targets).start()
            self.proof = self.backends.probe()
            return self.identity()
        except BaseException:
            self.stop()
            raise

    def identity(self):
        return dict(
            version=1,
            configs=self.backends.configs,
            ports=self.backends.ports,
            targets=self.targets,
            sampling={"head": 1, "tail_remainder": 0.1},
            scrape_s=1,
            nvml_hz=10,
            egress="unverified:host_egress",
            synthetic_spans=len(self.proof),
            gaps=self.gaps,
        )

    def retain_logs(self, destination, secrets):
        from ..recording import check_redaction

        destination = Path(destination)
        for path in [*self.root.glob("*/service.log"), *self.root.glob("logs/*/*.log")]:
            if path.is_symlink():
                raise ValueError("unexpected log link")
            # Retain bounded startup and shutdown evidence only after checking the content.
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 2**20))
                text = f.read().decode(errors="replace")
            check_redaction({"log": text}, secrets)
            target = destination / path.relative_to(self.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)

    def stop(self):
        try:
            if self.backends:
                self.backends.stop()
        finally:
            if self.sampler:
                self.sampler.stop()
                self.sampler = None
            if self.api:
                self.api.nvmlShutdown()
                self.api = None

    def capabilities(self, envelope, shape, key):
        from ..serving import probe_profile

        keys = ("qwen3-8b-fp8", "qwen3-8b-awq", "qwen3-4b-instruct-2507-fp8")
        root = os.getenv("TELLTALE_MODEL_ROOT")
        adapter = os.getenv("TELLTALE_WHETSTONE_ARTIFACT")
        guard = Path(root) / "qwen3guard-gen-0.6b" if root else None
        results = {}

        def probe(name, label, **kwargs):
            if not root or not (Path(root) / name).is_dir():
                return {"status": "not_run:missing_model"}
            if not self.sampler:
                return {"status": "unsupported:nvml"}
            try:
                python, _ = environment("vllm", self.root / "env", os.getenv("TELLTALE_VLLM_PYTHON"))
                return probe_profile(
                    name,
                    Path(root) / name,
                    python,
                    key,
                    self.root / "logs" / label,
                    envelope,
                    shape,
                    self.backends.ports["grpc"],
                    lambda: self.api.nvmlDeviceGetMemoryInfo(self.device).free,
                    targets=self.targets,
                    backends=self.backends,
                    **kwargs,
                )
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, httpx.HTTPError) as exc:
                return {"status": "unsupported:identity_or_environment_mismatch", "error": type(exc).__name__}

        for name in keys:
            results[name] = probe(name, name)
            if guard and guard.is_dir():
                label = name + "-guard"
                results[label] = probe(name, label, guard_dir=guard)
        if not guard or not guard.is_dir():
            results["cohost"] = {"status": "not_run:missing_guard_model"}
        label = "qwen3-4b-fp8-whetstone-lora"
        results[label] = (
            probe(keys[2], label, adapter_dir=adapter)
            if adapter
            else {"status": "not_run:missing_whetstone_artifact"}
        )
        return results

    def collect(self, records):
        root = next(r for r in records if not r["parent_span_id"])
        start, end = root["start_wall_ns"], root["end_wall_ns"]
        issues = list(self.gaps)
        gpu = [s for s in self.sampler.snapshot() if start <= s["time_ns"] <= end] if self.sampler else []
        if (
            not gpu
            or any(s["gaps"] for s in gpu)
            or max(
                b - a
                for a, b in zip([start] + [s["time_ns"] for s in gpu], [s["time_ns"] for s in gpu] + [end])
            )
            > 250_000_000
        ):
            issues.append("nvml_gap")
        exporter = OtlpJsonExporter(self.backends.url("http"))
        jaeger = {}
        try:
            exporter.export(records)
            jaeger = Jaeger(self.backends.url("query")).wait(records)
        except TimeoutError:
            issues.append("sampled_out_or_missing")
        except (httpx.HTTPError, RuntimeError):
            issues.append("telemetry_degraded:otlp")
        finally:
            exporter.close()
        samples = []
        for name in ("llamacpp:requests_processing", "telltale_gpu_sm_percent"):
            try:
                series = query_range(self.backends.url("metrics"), name, start / 1e9, end / 1e9)
            except httpx.HTTPError:
                issues.append("telemetry_degraded:prometheus")
                continue
            if not series:
                issues.append("missing:" + name)
            samples.extend(series)
        return dict(
            gpu=gpu,
            metrics=samples,
            jaeger=jaeger,
            problems=issues,
            sampling=dict(head=1, tail_remainder=0.1, submitted=len(records), observed=len(jaeger)),
            windows=[dict(category=None, start_ns=start, end_ns=end)] if samples else [],
        )


def replay(path, manifest):
    records, windows, join = TraceStore(path).read(manifest_sha256(manifest))
    return analyze(
        records,
        windows=windows,
        clocks=[ClockEvidence(**c) for c in join["clocks"]],
        timings=join["timings"],
        problems=join["problems"],
    )


def smoke_export(session, run, drive, plan):
    from ..runtime import TelltaleRuntime

    run, drive = Path(run), Path(drive)
    manifest = json.loads((run / "manifest.json").read_text())
    records = read_spans(run / "spans.jsonl")
    require_live(manifest, json.loads((run / "smoke.json").read_text()), records)
    output = run.parent / (run.name + "-analysis")
    receipt = drive / "receipt.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["manifest"] != manifest_sha256(manifest) or saved["source"] != digest(run / "spans.jsonl"):
            raise ValueError("changed manifest or source")
        if digest(drive / "checkpoint.json") != saved["checkpoint"]:
            raise ValueError("changed checkpoint")
        if not output.exists():
            restore(drive, output, saved["checkpoint"])
        for name, entry in json.loads((drive / "checkpoint.json").read_text())["entries"].items():
            path = output / name
            if not path.resolve().is_relative_to(output.resolve()) or digest(path) != entry["sha256"]:
                raise ValueError("changed analysis artifact")
        if digest(output / "traces.sqlite") != saved["sqlite"]:
            raise ValueError("changed SQLite")
        return replay(output / "traces.sqlite", manifest)
    join = session.collect(records)
    join.update(json.loads((run / "request-timings.json").read_text()))
    windows = join.pop("windows")
    with (
        tempfile.TemporaryDirectory(dir=run.parent) as tmp,
        TelltaleRuntime.from_capacity(plan, stage="report") as runtime,
    ):
        staging = Path(tmp) / "analysis"
        staging.mkdir()
        store = TraceStore(staging / "traces.sqlite")
        source = digest(run / "spans.jsonl")
        store.ingest(
            run / "spans.jsonl",
            run_id=manifest["run_id"],
            manifest_sha256=manifest_sha256(manifest),
            source_sha256=source,
            windows=windows,
            join=join,
        )
        parquet = runtime.submit_io(store.export, staging / "traces.parquet", 64 * 1024**2, session.python)
        result = runtime.submit_cpu(replay, store.path, manifest).result()
        report(staging, records, result)
        write_json_durably(
            staging / "evidence.json", dict(parquet=parquet.result(), manifest=manifest, **join)
        )
        checkpoint = runtime.submit_io(publish, staging, drive).result()
        write_json_durably(
            receipt,
            dict(
                checkpoint=checkpoint,
                manifest=manifest_sha256(manifest),
                source=source,
                sqlite=digest(store.path),
            ),
        )
        staging.rename(output)
    return result


def load_phase(name, ns):
    """Run only explicitly enabled local phases. Missing inputs stay visible."""
    from .load import ReferenceLoad, checkpoint, repeatability
    from ..load import ArrivalSpec, TranscriptTrafficDriver, guidellm
    from ..load.arrivals import levels
    from ..load.journals import JournalWorkload
    from ..slo import load_slo
    from ..tuning import GRID, TelltaleFrozen

    pending = dict(version=1, status="not_run:load_disabled", stage="unscored")
    if os.getenv("TELLTALE_LOAD") != "1":
        return pending
    load = ReferenceLoad(ns, load_slo())
    phase = "overhead" if name == "overhead-study" else "load" if name.startswith("load-") else "tuning"
    root, drive = load.paths(phase)

    def retain(filename, identity, execute):
        return checkpoint(root / filename, drive / filename, dict(load.identity, inputs=identity), execute)

    if name == "load-smoke":
        source = os.getenv("TELLTALE_TRAFFIC")
        agent = load.run("load", "smoke", 1, GRID["seeds"][0], trials=1)
        if not source:
            return dict(pending, status="ineligible:missing_rendered_prompt", agent=agent)
        declaration = Path(source).resolve()
        data = json.loads(declaration.read_text())
        workload = JournalWorkload.read(
            declaration.parent / data["journal"],
            approved_root=declaration.parent,
            journal_sha256=data["journal_sha256"],
            manifest_sha256=data["manifest_sha256"],
            rendered=data["rendered"],
        )

        def send():
            server = ns["telltale_activate"](load.plan)
            driver = TranscriptTrafficDriver(
                server.base_url, phase="transcript", model=load.model["repo"], key=ns["LOCAL_KEY"]
            )
            return driver.run([workload], ArrivalSpec(1, 1, 1))

        transcript = retain("transcript.json", digest(declaration), send)
        ready = agent["complete"] and all(r["status"] == "ok" for r in transcript["rows"])
        return dict(
            version=1,
            status="ok" if ready else "infrastructure",
            scope="declared_subset",
            agent=agent,
            transcript=transcript,
            requests_per_task=len(workload.prompts),
        )
    smoke = ns["TELLTALE_LOAD_SMOKE"]
    if smoke["status"] != "ok":
        return dict(pending, status="not_run:load_smoke")
    if name == "load-autotune":
        python = os.getenv("TELLTALE_GUIDELLM_PYTHON")
        if not python:
            return dict(pending, status="unsupported:guidellm")
        if not os.getenv("TELLTALE_LOAD_TOKENIZER"):
            return dict(pending, status="unsupported:tokenizer")

        def sweep():
            server = ns["telltale_activate"](load.plan)
            tokenizer = os.getenv("TELLTALE_LOAD_TOKENIZER")
            if not tokenizer:
                return dict(pending, status="unsupported:tokenizer")
            rows = guidellm.run(python, server.base_url, key=ns["LOCAL_KEY"], tokenizer=tokenizer)
            try:
                rates = levels(rows, requests_per_task=smoke["requests_per_task"])
            except ValueError:
                return dict(pending, status="insufficient_evidence", sweep=rows)
            return dict(version=1, status="ok", sweep=rows, loads=rates, stage="unscored")

        result = retain("loads.json", smoke["requests_per_task"], sweep)
        if result["status"] == "ok":
            repeats = [
                load.run("load", f"repeat-{i}", result["loads"]["medium"], GRID["seeds"][0]) for i in range(3)
            ]
            result.update(repeats=repeats, repeatability=repeatability(repeats, load.slo))
        return result
    levels_record = ns["TELLTALE_LOAD_AUTOTUNE"]
    if levels_record["status"] != "ok":
        return dict(pending, status="not_run:loads")
    rates = levels_record["loads"]
    if name == "autotune":
        matrix = retain("matrix.json", rates, lambda: load.matrix(rates))
        if not matrix["selected"]:
            return dict(pending, status="insufficient_evidence", goodput_winner=matrix["goodput_winner"])
        frozen = retain("frozen.json", matrix["selected"], lambda: load.freeze(matrix, rates).as_dict())
        confirmation = {"status": "pending:fresh_session"}
        if frozen["identity"]["session"] != load.session:
            confirmation = retain(
                "confirmation-" + load.session + ".json",
                frozen["sha256"],
                lambda: load.confirm(TelltaleFrozen.from_dict(frozen)),
            )
        return dict(
            version=1,
            status="ok",
            stage="unscored",
            frozen=frozen,
            confirmation=confirmation,
            goodput_winner=matrix["goodput_winner"],
        )
    if name == "tuning-matrix":
        return retain("matrix.json", rates, lambda: load.matrix(rates))
    if name != "overhead-study":
        raise ValueError("invalid_workload:phase")
    winner = ns["TELLTALE_AUTOTUNE"]
    if winner["status"] != "ok":
        return dict(pending, status="not_run:no_frozen_candidate")
    frozen = TelltaleFrozen.from_dict(winner["frozen"])
    return retain("overhead.json", winner["frozen"]["sha256"], lambda: load.overhead(frozen))
