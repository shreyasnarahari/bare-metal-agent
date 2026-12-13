"""Generate JSON-subset YAML for the locked distributions."""

import json

from . import semconv
from .locks import ROOT
from .processes import HOST

POLICY = ROOT / "evaluation/data/telltale_collector_v1.yaml"


def endpoint(port):
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("port")
    return f"{HOST}:{port}"


def collector(health, grpc, http, storage):
    sampling = json.loads(POLICY.read_text())
    sampling.pop("version")

    def redact(scope, keys):
        return {
            "context": scope,
            "statements": [
                f"keep_keys(attributes, {json.dumps(sorted(keys))})",
                f"truncate_all(attributes, {semconv.MAX_STRING})",
            ],
        }

    processors = {
        "transform": {
            "error_mode": "propagate",
            "trace_statements": [
                redact("resource", semconv.RESOURCE_ATTRIBUTES),
                redact("span", semconv.ATTRIBUTES),
                redact("spanevent", semconv.ATTRIBUTES),
            ],
        },
        "tail_sampling": sampling,
        "batch": {"timeout": "200ms", "send_batch_size": 256, "send_batch_max_size": 512},
    }
    return {
        "extensions": {"health_check": {"endpoint": endpoint(health)}},
        "receivers": {
            "otlp": {"protocols": {"grpc": {"endpoint": endpoint(grpc)}, "http": {"endpoint": endpoint(http)}}}
        },
        "processors": processors,
        "exporters": {
            "otlp_grpc": {
                "endpoint": endpoint(storage),
                "tls": {"insecure": True},
                "sending_queue": {"queue_size": 128, "num_consumers": 2},
            }
        },
        "service": {
            "extensions": ["health_check"],
            "telemetry": {"metrics": {"level": "none"}},
            "pipelines": {
                "traces": {"receivers": ["otlp"], "processors": list(processors), "exporters": ["otlp_grpc"]}
            },
        },
    }


def jaeger(query, storage, directory, query_grpc):
    return {
        "extensions": {
            "jaeger_storage": {
                "backends": {
                    "local": {
                        "badger": {
                            "ephemeral": False,
                            "directories": {k: str(directory / k) for k in ("keys", "values")},
                        }
                    }
                }
            },
            "jaeger_query": {
                "storage": {"traces": "local"},
                "http": {"endpoint": endpoint(query)},
                "grpc": {"endpoint": endpoint(query_grpc)},
            },
        },
        "receivers": {"otlp": {"protocols": {"grpc": {"endpoint": endpoint(storage)}}}},
        "exporters": {"jaeger_storage_exporter": {"trace_storage": "local"}},
        "service": {
            "extensions": ["jaeger_storage", "jaeger_query"],
            "telemetry": {"metrics": {"level": "none"}},
            "pipelines": {"traces": {"receivers": ["otlp"], "exporters": ["jaeger_storage_exporter"]}},
        },
    }


def prometheus(targets):
    return {
        "global": {"scrape_interval": "1s", "scrape_timeout": "900ms"},
        "scrape_configs": [
            {"job_name": name, "follow_redirects": False, "static_configs": [{"targets": [endpoint(port)]}]}
            for name, port in targets.items()
        ],
    }
