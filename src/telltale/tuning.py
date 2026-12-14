"""Predeclared unscored search and exact runtime identity."""

import itertools
import json
from dataclasses import dataclass

from plumbline.eval.tuning import PlumblineFrozen
from toolsmith.evaluation.models import canonical_hash

from .locks import ROOT

GRID = json.loads((ROOT / "evaluation/data/telltale_tuning_grid_v1.json").read_text())
AXES = GRID["axes"]
REFERENCE = dict(
    weights="Qwen3-8B-Q4_K_M",
    max_num_seqs=None,
    max_num_batched_tokens=None,
    prefix_caching=None,
    kv_cache_dtype=None,
    speculation="off",
    compile=None,
    structure="sequential",
    guards="off",
)


@dataclass(frozen=True)
class TuneCandidate:
    settings: tuple
    stage: str

    @classmethod
    def make(cls, settings, stage="one_factor"):
        if set(settings) != set(AXES) or any(
            not any(type(v) == type(x) and v == x for x in [*AXES[k], REFERENCE[k]])
            for k, v in settings.items()
        ):
            raise ValueError("invalid_workload:axes")
        return cls(tuple(sorted(settings.items())), stage)

    @property
    def sha256(self):
        return canonical_hash(dict(self.settings))


def one_factor(default):
    result = [TuneCandidate.make(default, "baseline")]
    for key, values in AXES.items():
        result.extend(TuneCandidate.make({**default, key: v}) for v in values if v != default[key])
    if len(result) > GRID["max_candidates"]:
        raise ValueError("candidate cap")
    return result


def factorial(default, top):
    """Cross each winning level with its M0 control. Single changes already ran."""
    if not 2 <= len(top) <= GRID["factorial_axes"] or any(default[k] == v for k, v in top.items()):
        raise ValueError("factorial axes")
    result = []
    for n in range(2, len(top) + 1):
        for subset in itertools.combinations(top, n):
            result.append(TuneCandidate.make({**default, **{k: top[k] for k in subset}}, "factorial"))
    if len(result) + len(one_factor(default)) > GRID["max_candidates"]:
        raise ValueError("candidate cap")
    return result


def vllm_flags(candidate, *, eagle=None, probes=()):
    cfg = dict(candidate.settings)
    if any(
        cfg[k] is None
        for k in ("compile", "prefix_caching", "max_num_batched_tokens", "max_num_seqs", "kv_cache_dtype")
    ):
        raise ValueError("unsupported:engine")
    flags = [
        "--max-num-seqs",
        str(cfg["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(cfg["max_num_batched_tokens"]),
        "--enable-prefix-caching" if cfg["prefix_caching"] else "--no-enable-prefix-caching",
        "--kv-cache-dtype",
        cfg["kv_cache_dtype"],
        cfg["compile"],
    ]
    method, _, k = cfg["speculation"].partition(":")
    if method != "off":
        if not {"fit", "grammar", "tool_json", "target", "structured_output"}.issubset(probes):
            raise ValueError("unsupported:speculation")
        spec = dict(method=method, num_speculative_tokens=int(k or 3))
        if method == "eagle3":
            from .locks import load_lock
            from .processes import digest

            pin = load_lock().document["benchmarks"]["eagle3"]
            if (
                not eagle
                or not cfg["weights"].startswith("Qwen3-8B")
                or digest(eagle / "config.json") != pin["config"]
                or digest(eagle / "model.safetensors") != pin["weight"]
            ):
                raise ValueError("unsupported:eagle3")
            spec["model"] = str(eagle)
        flags += ["--speculative-config", json.dumps(spec, sort_keys=True)]
    return flags


IDENTITY = {
    "engine",
    "argv",
    "environment",
    "model",
    "artifact",
    "guard",
    "threshold",
    "tracing",
    "sampling",
    "backend",
    "loads",
    "analyzer",
    "cache_policy",
    "candidate",
    "slo",
    "workload",
    "session",
}


@dataclass(frozen=True)
class TelltaleFrozen:
    plumbline: PlumblineFrozen
    serialized: str

    @classmethod
    def freeze(cls, frozen, identity):
        if set(identity) != IDENTITY or any(v is None for v in identity.values()):
            raise ValueError("configuration_changed:identity")
        if identity["engine"] == "vllm":
            if (
                identity["cache_policy"] != "engine"
                or not identity["argv"]
                or "id_slot" in str(identity["argv"])
            ):
                raise ValueError("configuration_changed:slot")
        elif identity["engine"] != "llama.cpp" or identity["cache_policy"] not in (
            "pinned",
            "work_conserving",
        ):
            raise ValueError("configuration_changed:engine")
        if identity["engine"] == "llama.cpp" and identity["cache_policy"] != frozen.policy:
            raise ValueError("configuration_changed:cache_policy")
        return cls(frozen, json.dumps(identity, sort_keys=True, allow_nan=False))

    def as_dict(self):
        record = dict(version=1, plumbline=self.plumbline.as_dict(), identity=json.loads(self.serialized))
        return dict(record, sha256=canonical_hash(record))

    @classmethod
    def from_dict(cls, record):
        frozen = cls.freeze(PlumblineFrozen.from_dict(record["plumbline"]), record["identity"])
        if canonical_hash(frozen.as_dict()) != canonical_hash(record):
            raise ValueError("configuration_changed:sha256")
        return frozen

    def require(self, plan, identity, *, force=False):
        self.plumbline.require(plan)
        expected = json.loads(self.serialized)
        for key in sorted(set(identity) | IDENTITY):
            if key != "session" and canonical_hash(identity.get(key)) != canonical_hash(expected.get(key)):
                if force:
                    return dict(compatible=False, segment=canonical_hash(identity), field=key)
                raise ValueError("configuration_changed:" + key)
        return dict(compatible=True)


def confirm_frozen(frozen, plan, identity, evaluate):
    from plumbline.eval.tuning import confirm_frozen as confirm

    if not identity.get("session") or identity["session"] == json.loads(frozen.serialized)["session"]:
        raise ValueError("configuration_changed:fresh_session")
    frozen.require(plan, identity)
    return dict(
        confirm(frozen.plumbline, evaluate, plan),
        session=identity["session"],
        telltale_sha256=frozen.as_dict()["sha256"],
    )
