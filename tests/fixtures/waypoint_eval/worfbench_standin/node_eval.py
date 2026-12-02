"""Synthetic stand-in with the pinned parser name; imports LLM.localLLM at module top like the pinned module."""

import re

from LLM.localLLM import localLLM  # noqa: F401 - the driver supplies a stub that raises if called


def workflow_to_graph_list(workflow):
    if "Node" not in workflow:
        return []
    nodes = ["START"] + [m.strip() for m in re.findall(r"\d+[:.] (.+)", workflow)] + ["END"]
    edges = []
    for a, b in re.findall(r"\(\s*(\d+|START)\s*,\s*(\d+|END)\s*\)", workflow):
        edges.append((0 if a == "START" else int(a), len(nodes) - 1 if b == "END" else int(b)))
    if not edges:
        return []
    return {"nodes": nodes, "edges": edges}
