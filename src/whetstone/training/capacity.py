"""Estimates are admission hints. Only completed probes establish support."""

from dataclasses import dataclass

from .config import PINS, require


def environment(packages, python):
    require(python == "3.12" and "vllm" not in packages and
            all(packages.get(k, "").split("+")[0] == v for k, v in PINS.items())
            and packages.get("huggingface-hub", "").startswith("1.")
            and int(packages.get("pyarrow", "0").split(".")[0]) >= 21, "unsupported:environment")
    return packages.get("flash-attn") == "2.8.3.post2"


def choose_dtype(probes, requested=None):
    for dtype in ([requested] if requested else ["bf16", "fp16"]):
        if probes.get(dtype) is True:
            return dtype
    raise ValueError("unsupported:bf16" if requested == "bf16" else "did_not_fit")


@dataclass(frozen=True)
class TrainingFit:
    estimated_bytes: dict
    free_bytes: int
    measured_peak: int | None = None

    @classmethod
    def estimate(cls, model, config, free):
        h, layers, vocab = (model[k] for k in ("hidden_size", "num_hidden_layers", "vocab_size"))
        intermediate = model.get("intermediate_size", 3*h)
        kv = model["num_key_value_heads"] * model["head_dim"]
        linear = layers * (2*h*h + 2*h*kv + 3*h*intermediate)
        adapter = layers * config["rank"] * (9*h + 2*kv + 3*intermediate)
        tokens = config["batch"] * 8192
        nf4 = config["method"] == "qlora"
        return cls(dict(weights=int(linear*(0.55 if nf4 else 2))+4*vocab*h, adapters=4*adapter,
                        gradients=4*adapter, optimizer=(2 if nf4 else 8)*adapter, activations=2*tokens*h*layers,
                        logits=4*tokens*vocab, attention=8*tokens*h, cuda=1<<30, margin=1<<30), free)


def probe(torch, bnb, dtype, quantized):
    """Exercise finite input gradients through the requested arithmetic."""
    layer = (bnb.nn.Linear4bit(64, 64, compute_dtype=dtype, compress_statistics=True, quant_type="nf4")
             if quantized else torch.nn.Linear(64, 64, dtype=dtype)).cuda()
    x = torch.randn(4, 64, requires_grad=True, device="cuda", dtype=dtype)
    loss = layer(x).float().square().mean()
    loss.backward()
    return bool(torch.isfinite(loss) and torch.isfinite(x.grad).all())
