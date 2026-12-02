"""WorfBench: PlanIR-style graphs to upstream ``Node:``/``Edge:`` text, pinned gold, and the isolated evaluator.

**Representation.** ``workflow_text`` numbers a graph's nodes in plan order
(dependencies before dependents) and writes upstream's text form::

    Node:
    1: <goal>
    2: <goal>
    Edge: (START,1) (1,2) (2,END)

A node without dependencies gets an edge from ``START``; a node nothing depends
on gets an edge to ``END``. ``plan_to_workflow`` accepts a ``waypoint.planir.Plan``
or any mapping with ``nodes`` of ``{id, goal, deps}``. ``parse_workflow`` is a
line-for-line port of the pinned ``node_eval.workflow_to_graph_list`` (same
regular expressions, ``START``/``END`` insertion, and ``END`` index); it returns
``None`` where upstream returns ``[]``. The port is used in the core process
for eligibility; the evaluator driver parses again with the pinned upstream
function and the two must agree (``check_parse_agreement``).

**Model output.** A WorfBench unit asks the model for a closed JSON graph
(``GRAPH_SCHEMA``: 1-``MAX_NODES`` nodes, ids ``n1``..., dependencies only on
earlier nodes) under a grammar; ``parse_graph_answer`` validates it strictly and
the text form is derived from it, so no free-text conversion call exists. A
reply that does not validate is an ``invalid_prediction`` with its reason, kept
in the denominator with zero contribution, exactly as upstream's aggregate
treats an unparseable prediction.

**Evaluation.** ``run_evaluator`` runs ``drivers/worfbench_eval.py`` in the
isolated interpreter with the pinned source and all-mpnet-base-v2 on CPU (one
model instance, batched unique-string encoding, capped threads, no GPU copy).
``aggregate`` reproduces upstream ``eval_workflow``'s averaging: the sum of
per-item precision/recall/F1 over every selected item, so invalid predictions
and evaluator errors contribute zero; their ids are listed. Node and graph
evaluation are reported separately and are graph-quality scores, never
execution success. Fake-vector runs are labeled ``fake_vectors`` and are
plumbing evidence only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..tasks import find_secrets
from .drivers import DRIVER_FLAGS

NODE_PATTERN = re.compile(r"\d+[:.] (.+)")
EDGE_PATTERN = re.compile(r"\(\s*(\d+|START)\s*,\s*(\d+|END)\s*\)")
EVAL_TYPES = ("node", "graph")
MATCH_THRESHOLD = 0.6
MAX_NODES = 24
MAX_GOAL_CHARS = 300
DRIVER = Path(__file__).resolve().parent / "drivers" / "worfbench_eval.py"
_NODE_ID = re.compile(r"n[1-9][0-9]{0,2}")
GRAPH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["nodes"],
    "properties": {
        "nodes": {
            "type": "array", "minItems": 1, "maxItems": MAX_NODES,
            "items": {
                "type": "object", "additionalProperties": False, "required": ["id", "goal", "deps"],
                "properties": {
                    "id": {"type": "string", "pattern": "^n[1-9][0-9]{0,2}$"},
                    "goal": {"type": "string", "minLength": 1, "maxLength": MAX_GOAL_CHARS},
                    "deps": {"type": "array", "maxItems": MAX_NODES, "items": {"type": "string", "pattern": "^n[1-9][0-9]{0,2}$"}},
                },
            },
        },
    },
}
GRAPH_INSTRUCTION = (
    "Answer with a JSON object {\"nodes\": [...]}: one node per subtask with id n1, n2, ... in execution order, a short "
    "goal, and deps listing the ids of earlier nodes it needs. Nodes that can run in parallel do not depend on each other."
)


class WorfBenchError(ValueError):
    """A WorfBench input, prediction, or evaluator response breaks a rule."""


def parse_workflow(text: str) -> dict[str, Any] | None:
    """Port of pinned ``node_eval.workflow_to_graph_list``: ``{"nodes", "edges"}`` or ``None`` for upstream ``[]``."""
    if not isinstance(text, str) or "Node" not in text:
        return None
    nodes = [match.strip() for match in NODE_PATTERN.findall(text)]
    nodes.insert(0, "START")
    nodes.append("END")
    edges = []
    for left, right in EDGE_PATTERN.findall(text):
        pair = [left, right]
        if "START" in pair:
            pair[pair.index("START")] = "0"
        if "END" in pair:
            pair[pair.index("END")] = str(len(nodes) - 1)
        edges.append((int(pair[0]), int(pair[1])))
    if not edges:
        return None
    return {"nodes": nodes, "edges": edges}


def gold_problems(graph: Mapping[str, Any] | None) -> list[str]:
    """Why upstream scoring could not run on this gold graph (pinned upstream would crash on each)."""
    if graph is None:
        return ["gold_unparseable"]
    count = len(graph["nodes"])
    problems = []
    if any(not (0 <= a < count and 0 <= b < count) for a, b in graph["edges"]):
        problems.append("gold_edge_out_of_range")
    else:
        incoming = Counter(b for _, b in set(graph["edges"]))
        outgoing = defaultdict(set)
        for a, b in set(graph["edges"]):
            outgoing[a].add(b)
        ready = [node for node in range(count) if incoming[node] == 0]
        seen = 0
        while ready:
            node = ready.pop()
            seen += 1
            for child in outgoing[node]:
                incoming[child] -= 1
                if incoming[child] == 0:
                    ready.append(child)
        if seen != count:
            problems.append("gold_cycle")
    return problems


def _graph_nodes(plan: Any) -> list[tuple[str, str, tuple[str, ...]]]:
    nodes = plan.nodes if hasattr(plan, "nodes") else plan["nodes"]
    out = []
    for node in nodes:
        if isinstance(node, Mapping):
            out.append((str(node["id"]), str(node["goal"]), tuple(node.get("deps") or ())))
        else:
            out.append((node.id, node.goal, tuple(node.deps)))
    return out


def workflow_text(nodes: Sequence[tuple[str, str, Sequence[str]]]) -> str:
    """Upstream's ``Node:``/``Edge:`` text for nodes in plan order (every dependency must name an earlier node)."""
    if not nodes:
        raise WorfBenchError("a workflow needs at least one node")
    index: dict[str, int] = {}
    for position, (node_id, goal, deps) in enumerate(nodes, start=1):
        if node_id in index:
            raise WorfBenchError(f"duplicate node id {node_id!r}")
        if any(dep not in index for dep in deps):
            raise WorfBenchError(f"node {node_id!r} depends on a node that is not earlier in the plan")
        if "\n" in goal or not goal.strip():
            raise WorfBenchError(f"node {node_id!r} needs a one-line goal")
        index[node_id] = position
    depended = {dep for _, _, deps in nodes for dep in deps}
    edges = []
    for node_id, _, deps in nodes:
        if not deps:
            edges.append(f"(START,{index[node_id]})")
        edges.extend(f"({index[dep]},{index[node_id]})" for dep in dict.fromkeys(deps))
    edges.extend(f"({index[node_id]},END)" for node_id, _, _ in nodes if node_id not in depended)
    lines = ["Node:"] + [f"{index[node_id]}: {goal.strip()}" for node_id, goal, _ in nodes]
    return "\n".join(lines) + "\nEdge: " + " ".join(edges)


def plan_to_workflow(plan: Any) -> str:
    """A ``Plan`` (goals and dependencies only) or a ``{"nodes": [{id, goal, deps}]}`` mapping as upstream text."""
    return workflow_text(_graph_nodes(plan))


def parse_graph_answer(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """A model reply as a validated graph, or ``(None, reason)`` (an ``invalid_prediction``)."""
    import jsonschema

    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None, "invalid_prediction:not_json"
    try:
        jsonschema.validate(value, GRAPH_SCHEMA)
    except jsonschema.ValidationError:
        return None, "invalid_prediction:schema"
    seen: set[str] = set()
    for node in value["nodes"]:
        if node["id"] in seen:
            return None, "invalid_prediction:duplicate_id"
        if any(dep not in seen for dep in node["deps"]):
            return None, "invalid_prediction:forward_or_unknown_dep"
        if "\n" in node["goal"] or not node["goal"].strip():
            return None, "invalid_prediction:goal"
        if find_secrets(node["goal"]):
            return None, "invalid_prediction:secret_like"
        seen.add(node["id"])
    return value, None


def item_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """The item's own system and user turns (preserved verbatim) plus the closed output instruction."""
    turns = list(row["conversations"])[:-1]
    if not turns or turns[0].get("role") != "system":
        raise WorfBenchError(f"{row.get('id')}: the conversation must start with its system turn")
    messages = [{"role": turn["role"], "content": turn["content"]} for turn in turns]
    messages.append({"role": "user", "content": GRAPH_INSTRUCTION})
    return messages


def conversation_sha256(row: Mapping[str, Any]) -> str:
    return canonical_hash(list(row["conversations"]))


# Evaluation through the isolated driver


@dataclass(frozen=True)
class EvalItem:
    item_id: str
    source: str
    gold: str
    pred: str | None  # None: no valid prediction (the reason is in ``invalid_reason``)
    invalid_reason: str | None = None

    def as_request(self) -> dict[str, Any]:
        return {"item_id": self.item_id, "gold": self.gold, "pred": self.pred}


def driver_sha256() -> str:
    return hashlib.sha256(DRIVER.read_bytes()).hexdigest()


def evaluator_environment(threads: int) -> dict[str, str]:
    """A minimal environment for the driver: no secrets, offline Hub, capped threads, fixed hash seed."""
    keep = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "TMPDIR", "HF_HOME") if name in os.environ}
    return {**keep, "PYTHONHASHSEED": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
            "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": ""}


def run_evaluator(items: Sequence[EvalItem], *, python: str | Path, source_dir: str | Path, model_dir: str | Path | None,
                  eval_types: Sequence[str] = EVAL_TYPES, threads: int = 2, batch_size: int = 64,
                  fake_vectors: Mapping[str, Sequence[float]] | None = None, timeout_s: float = 3600.0,
                  work_dir: str | Path | None = None) -> dict[str, Any]:
    """Score ``items`` with the pinned upstream evaluator in one isolated process; the response is checked strictly."""
    if (model_dir is None) == (fake_vectors is None):
        raise ValueError("give exactly one of model_dir (the pinned model) or fake_vectors (plumbing tests)")
    if any(t not in EVAL_TYPES for t in eval_types) or not eval_types:
        raise ValueError(f"eval_types are among {EVAL_TYPES}")
    ids = [item.item_id for item in items]
    if len(set(ids)) != len(ids):
        raise WorfBenchError("duplicate item ids in an evaluator request")
    request = {"source_dir": str(Path(source_dir).resolve()),
               "model_dir": str(Path(model_dir).resolve()) if model_dir is not None else None,
               "fake_vectors": {k: list(v) for k, v in fake_vectors.items()} if fake_vectors is not None else None,
               "threshold": MATCH_THRESHOLD, "threads": threads, "batch_size": batch_size, "eval_types": list(eval_types),
               "items": [item.as_request() for item in items]}
    with tempfile.TemporaryDirectory(dir=work_dir) as scratch:
        request_path, response_path = Path(scratch) / "request.json", Path(scratch) / "response.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        completed = subprocess.run([str(python), *DRIVER_FLAGS, str(DRIVER), str(request_path), str(response_path)],
                                   env=evaluator_environment(threads), cwd=scratch, capture_output=True, text=True,
                                   timeout=timeout_s, check=False)
        if completed.returncode != 0 or not response_path.exists():
            tail = (completed.stderr or completed.stdout or "")[-600:]
            raise WorfBenchError(f"the evaluator driver failed (exit {completed.returncode}): {tail}")
        response = json.loads(response_path.read_text(encoding="utf-8"))
    if [entry["item_id"] for entry in response["items"]] != ids:
        raise WorfBenchError("the evaluator response does not echo the request's item ids in order")
    if response["threshold"] != MATCH_THRESHOLD:
        raise WorfBenchError("the evaluator ran with another match threshold")
    response["request_sha256"] = canonical_hash(request)
    response["driver_sha256"] = driver_sha256()
    response["evidence"] = "fake_vectors_plumbing_only" if fake_vectors is not None else "pinned_embedding_model"
    return response


def check_parse_agreement(items: Sequence[EvalItem], response: Mapping[str, Any]) -> list[str]:
    """Item ids whose gold or prediction the core port parses differently from the pinned upstream parser."""
    by_id = {entry["item_id"]: entry for entry in response["items"]}
    differ = []
    for item in items:
        entry = by_id[item.item_id]
        for text, recorded in ((item.gold, entry["gold_graph"]), (item.pred, entry["pred_graph"])):
            ours = parse_workflow(text) if text is not None else None
            ours = None if ours is None else {"nodes": ours["nodes"], "edges": [list(e) for e in ours["edges"]]}
            if ours != recorded:
                differ.append(item.item_id)
                break
    return differ


def aggregate(items: Sequence[EvalItem], response: Mapping[str, Any]) -> dict[str, Any]:
    """Upstream's averaging over every selected item, per evaluation type, overall and per source; ids by status."""
    by_id = {entry["item_id"]: entry for entry in response["items"]}
    eval_types = [t for t in EVAL_TYPES if any(t in entry for entry in response["items"])] or list(EVAL_TYPES)

    def block(group: Sequence[EvalItem]) -> dict[str, Any]:
        out: dict[str, Any] = {"items": len(group)}
        statuses: dict[str, list[str]] = defaultdict(list)
        for item in group:
            entry = by_id[item.item_id]
            status = "invalid_prediction" if item.pred is None else entry["status"]
            statuses[status].append(item.item_id)
        out["status_ids"] = {key: sorted(value) for key, value in sorted(statuses.items())}
        for eval_type in eval_types:
            totals = {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
            scored = 0
            for item in group:
                score = by_id[item.item_id].get(eval_type) if item.pred is not None else None
                if score is not None:
                    scored += 1
                    for key in totals:
                        totals[key] += float(score[key])
            out[eval_type] = {"denominator": len(group), "scored": scored,
                              **{key: (value / len(group) if group else None) for key, value in totals.items()}}
        return out

    sources: dict[str, list[EvalItem]] = defaultdict(list)
    for item in items:
        sources[item.source].append(item)
    return {"evidence": response.get("evidence"), "threshold": response.get("threshold"), "eval_types": eval_types,
            "all": block(items), "sources": {source: block(group) for source, group in sorted(sources.items())},
            "invalid_reasons": dict(sorted(Counter(item.invalid_reason for item in items if item.pred is None
                                                   and item.invalid_reason).items())),
            "execution_success": "not_applicable: graph quality only"}


__all__ = [
    "DRIVER",
    "EVAL_TYPES",
    "EvalItem",
    "GRAPH_INSTRUCTION",
    "GRAPH_SCHEMA",
    "MATCH_THRESHOLD",
    "WorfBenchError",
    "aggregate",
    "check_parse_agreement",
    "conversation_sha256",
    "driver_sha256",
    "gold_problems",
    "item_messages",
    "parse_graph_answer",
    "parse_workflow",
    "plan_to_workflow",
    "run_evaluator",
    "workflow_text",
]
