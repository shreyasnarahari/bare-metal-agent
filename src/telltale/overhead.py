"""Pre-registered overhead arms, fixed resources and exact task pairs."""

import json

from .locks import ROOT

STUDY = json.loads((ROOT / "evaluation/data/telltale_overhead_v1.json").read_text())


def pairs(control, treatment):
    group = control["group"]
    if (
        group not in ("tracing", "guards")
        or treatment["group"] != group
        or control["arm"] != "off"
        or treatment["arm"] not in STUDY[group][1:]
        or not control["frozen_sha256"]
        or control["frozen_sha256"] != treatment["frozen_sha256"]
        or control["resources"] != treatment["resources"]
        or control["evidence_class"] != treatment["evidence_class"]
    ):
        raise ValueError("configuration_changed")
    if treatment["arm"] == "content" and treatment.get("store") != "bulkhead_redacted":
        raise ValueError("unsupported:content")

    def index(phase):
        result = {}
        for item in phase["rows"]:
            key = tuple(item[k] for k in ("task", "mode", "trial", "seed", "condition", "repeat", "load"))
            if key in result:
                raise ValueError("duplicate pair")
            result[key] = item
        return result

    left, right = index(control), index(treatment)
    if not left or left.keys() != right.keys():
        raise ValueError("insufficient_evidence")
    return [(left[k], right[k]) for k in sorted(left)]
