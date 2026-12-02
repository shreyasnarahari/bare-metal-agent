"""WorfBench evaluator driver: the pinned upstream parser and scorers, one CPU embedding model, batched.

Usage (isolated interpreter only)::

    python -s -P worfbench_eval.py REQUEST.json RESPONSE.json

The request names the pinned upstream source directory, the local embedding
model directory (or, for CPU plumbing tests only, ``fake_vectors``), the match
threshold the pinned code must declare, the thread cap, the evaluation types,
and the items (``item_id``, gold text, predicted text or null). For each item the
driver parses both texts with upstream ``node_eval.workflow_to_graph_list`` and
scores the prediction with upstream ``t_eval_nodes`` / ``t_eval_graph``.

Reviewed shims (and nothing else):

* ``LLM.localLLM`` is replaced by a stub that raises, so importing ``node_eval``
  can make no model or network call.
* The SentenceTransformer is wrapped so each unique node string is encoded once,
  in batches, by the one model instance; upstream then receives exactly the
  vectors the same model produced. ``fake_vectors`` replaces the model with
  declared vectors and a NumPy cosine (plumbing evidence, never semantic).

An item whose prediction upstream parses to ``[]`` is ``invalid_prediction``
(upstream's aggregate skips it but keeps it in the denominator). Any exception
from upstream scoring is recorded per item as ``evaluator_error`` with its type,
instead of aborting the whole evaluation as upstream would.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import sys
import types

DRIVER_VERSION = 1


def _install_llm_stub() -> None:
    stub = types.ModuleType("LLM.localLLM")

    def localLLM(*args, **kwargs):  # noqa: N802 - upstream's name
        raise RuntimeError("the WorfBench evaluator driver makes no model call")

    stub.localLLM = localLLM
    package = types.ModuleType("LLM")
    package.localLLM = stub
    package.__path__ = []
    sys.modules["LLM"] = package
    sys.modules["LLM.localLLM"] = stub


def _install_fake_sentence_transformers(vectors: dict) -> None:
    import numpy as np

    module = types.ModuleType("sentence_transformers")

    class FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=float)

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class SentenceTransformer:
        def __init__(self, *args, **kwargs):
            self.vectors = vectors

        def encode(self, sentences, convert_to_tensor=False, **kwargs):
            missing = [text for text in sentences if text not in self.vectors]
            if missing:
                raise KeyError(f"no declared fake vector for {missing[0]!r}")
            array = np.asarray([self.vectors[text] for text in sentences], dtype=float).reshape(len(sentences), -1)
            return FakeTensor(array) if convert_to_tensor else array

    def cos_sim(a, b):
        a = a.array if isinstance(a, FakeTensor) else np.asarray(a, dtype=float)
        b = b.array if isinstance(b, FakeTensor) else np.asarray(b, dtype=float)
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        return FakeTensor(a @ b.T)

    module.SentenceTransformer = SentenceTransformer
    module.util = types.SimpleNamespace(cos_sim=cos_sim)
    sys.modules["sentence_transformers"] = module


class CachedEncoder:
    """One model instance; every unique string is encoded once (batched) and served from the cache."""

    def __init__(self, model, batch_size: int) -> None:
        self.model, self.batch_size, self.cache, self.encoded = model, batch_size, {}, 0

    def prime(self, texts) -> None:
        pending = sorted({text for text in texts if text not in self.cache})
        if not pending:
            return
        rows = self.model.encode(pending, convert_to_tensor=True, batch_size=self.batch_size, show_progress_bar=False)
        for text, row in zip(pending, rows):
            self.cache[text] = row
        self.encoded += len(pending)

    def encode(self, sentences, convert_to_tensor=False, **kwargs):
        import torch

        self.prime(sentences)
        stacked = torch.stack([self.cache[text] for text in sentences]) if sentences else torch.zeros((0, 768))
        return stacked if convert_to_tensor else stacked.cpu().numpy()


def _quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def _graph(value):
    if value == [] or value is None:
        return None
    return {"nodes": list(value["nodes"]), "edges": [list(edge) for edge in value["edges"]]}


def main(argv) -> int:
    request_path, response_path = argv[1], argv[2]
    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)
    threads = int(request.get("threads") or 1)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _install_llm_stub()
    fake = request.get("fake_vectors")
    if fake is not None:
        _install_fake_sentence_transformers(fake)
    sys.path.insert(0, request["source_dir"])
    node_eval = __import__("node_eval")
    graph_evaluator = __import__("evaluator.graph_evaluator", fromlist=["t_eval_nodes", "t_eval_graph", "match_node"])
    declared = inspect.signature(graph_evaluator.match_node).parameters["match_threshold"].default
    if declared != request["threshold"]:
        raise SystemExit(f"pinned match_node threshold {declared!r} differs from the declared {request['threshold']!r}")
    if fake is not None:
        model = sys.modules["sentence_transformers"].SentenceTransformer()
        encoder = model
        model_identity = {"kind": "fake_vectors", "count": len(fake)}
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(threads)
        model = SentenceTransformer(request["model_dir"], device="cpu")
        encoder = CachedEncoder(model, int(request.get("batch_size") or 64))
        model_identity = {"kind": "sentence_transformer", "device": "cpu", "threads": threads}
    parsed = []
    for item in request["items"]:
        gold = _quiet(node_eval.workflow_to_graph_list, item["gold"])
        pred = _quiet(node_eval.workflow_to_graph_list, item["pred"]) if item.get("pred") is not None else []
        parsed.append((item, gold, pred))
    if isinstance(encoder, CachedEncoder):
        encoder.prime([text for _, gold, pred in parsed for graph in (gold, pred) if graph for text in graph["nodes"]])
    results = []
    for item, gold, pred in parsed:
        entry = {"item_id": item["item_id"], "gold_graph": _graph(gold), "pred_graph": _graph(pred)}
        if gold == []:
            entry["status"] = "gold_unparseable"
        elif pred == []:
            entry["status"] = "invalid_prediction"
        else:
            entry["status"] = "scored"
            for eval_type in request["eval_types"]:
                scorer = graph_evaluator.t_eval_nodes if eval_type == "node" else graph_evaluator.t_eval_graph
                try:
                    score = _quiet(scorer, pred, gold, encoder)
                    entry[eval_type] = {key: float(score[key]) for key in ("precision", "recall", "f1_score")}
                except Exception as exc:  # noqa: BLE001 - recorded per item instead of aborting the evaluation
                    entry[eval_type] = None
                    entry.setdefault("errors", {})[eval_type] = type(exc).__name__
            if entry.get("errors"):
                entry["status"] = "evaluator_error"
        results.append(entry)
    response = {"driver_version": DRIVER_VERSION, "threshold": declared, "model": model_identity,
                "encoded_strings": getattr(encoder, "encoded", None), "items": results}
    with open(response_path, "w", encoding="utf-8") as handle:
        json.dump(response, handle, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
