"""Pinned local releases. Only the named regular member is ever copied."""

import json
import shutil
import tarfile
from pathlib import Path

from . import collector
from .locks import load_lock
from .processes import ServiceSpec, ServiceSupervisor, available, digest


def provision(directory, name, asset):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    executable = directory / name
    if not executable.exists():
        archive = directory / asset["url"].split("/")[-1]
        if not archive.exists():
            import httpx

            with httpx.stream(
                "GET", asset["url"], follow_redirects=True, timeout=120, trust_env=False
            ) as response:
                response.raise_for_status()
                temporary = archive.with_suffix(".partial")
                with temporary.open("wb") as out:
                    for chunk in response.iter_bytes():
                        out.write(chunk)
                        if out.tell() > asset["size"]:
                            raise ValueError("archive/size")
                if digest(temporary) != asset["sha256"]:
                    raise ValueError("archive/sha256")
                temporary.replace(archive)
        if archive.stat().st_size != asset["size"] or digest(archive) != asset["sha256"]:
            raise ValueError("archive/sha256")
        with tarfile.open(archive) as tar:
            member = tar.getmember(asset["member"])
            if not member.isfile():
                raise ValueError("archive/member")
            with tar.extractfile(member) as src, executable.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    if digest(executable) != asset["executable_sha256"]:
        raise ValueError("executable/sha256")
    executable.chmod(0o755)
    return executable


class Backends:
    def __init__(self, root, targets, *, assets=None):
        self.root = Path(root).resolve()
        self.assets = assets or load_lock().document["observability"]["assets"]
        self.supervisor = ServiceSupervisor()
        self.targets = targets
        self.ports = {}
        self.configs = {}
        for key, preferred in dict(
            query=16686, storage=14317, query_grpc=16685, metrics=9090, health=13133, grpc=4317, http=4318
        ).items():
            for port in range(preferred, preferred + 50):
                if port in self.ports.values() or port in targets.values():
                    continue
                try:
                    self.ports[key] = available(port)
                    break
                except OSError:
                    continue
            else:
                raise OSError("no available port")

    def url(self, name):
        return "http://" + collector.endpoint(self.ports[name])

    def start(self):
        p = self.ports
        specs = [
            (
                "jaeger",
                ("query", "storage", "query_grpc"),
                collector.jaeger(p["query"], p["storage"], self.root / "badger", p["query_grpc"]),
                "/api/v3/services",
                '"services"',
                (),
            ),
            (
                "prometheus",
                ("metrics",),
                collector.prometheus(self.targets),
                "/-/ready",
                "Ready",
                ("--web.listen-address=" + collector.endpoint(p["metrics"]), "--storage.tsdb.retention.time=6h"),
            ),
            (
                "otelcol-contrib",
                ("health", "grpc", "http"),
                collector.collector(p["health"], p["grpc"], p["http"], p["storage"]),
                "/",
                "available",
                (),
            ),
        ]
        try:
            for name, keys, config, path, expected, extra in specs:
                asset = self.assets[name]
                binary = provision(self.root / "bin", name, asset)
                directory = self.root / name
                directory.mkdir(exist_ok=True)
                file = directory / "config.yaml"
                file.write_text(json.dumps(config, indent=2))
                self.configs[name] = digest(file)
                flag = "--config.file=" if name == "prometheus" else "--config="
                self.supervisor.start(
                    ServiceSpec(
                        name,
                        binary,
                        asset["executable_sha256"],
                        (flag + str(file), *extra),
                        tuple(p[k] for k in keys),
                        path,
                        expected,
                        directory,
                    )
                )
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self):
        self.supervisor.stop()

    def probe(self):
        from .jaeger import Jaeger
        from .recording import OtlpJsonExporter
        from .telemetry import OtelTelemetry

        telemetry = OtelTelemetry(keep_spans=True)
        with telemetry.span("invoke_agent") as span:
            with telemetry.span("chat"):
                span.error("probe")
        exporter = OtlpJsonExporter(self.url("http"))
        try:
            exporter.export(telemetry.spans)
            return Jaeger(self.url("query")).wait(telemetry.spans)
        finally:
            exporter.close()
