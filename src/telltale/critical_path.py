"""Causal DAG. Parent containers establish ancestry but do not also charge their children's wall."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from .types import check_span_record


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if start > end:
            raise ValueError("negative interval")
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return tuple(result)


def duration(intervals):
    return sum(end - start for start, end in union(intervals))


@dataclass(frozen=True)
class CriticalPath:
    duration_ns: int
    witness: tuple[str, ...]


def graph(records):
    rows = {}
    edges = {}
    containers = set()
    for i, row in enumerate(records):
        issue = check_span_record(row)
        if issue:
            raise ValueError(f"/spans/{i}/{issue[0]}: {issue[1]}")
        key = row["trace_id"], row["span_id"]
        if key in rows:
            raise ValueError(f"/spans/{i}/span_id")
        rows[key] = row
    for i, (key, row) in enumerate(rows.items()):
        refs = {f"links/{j}": (link["trace_id"], link["span_id"]) for j, link in enumerate(row["links"])}
        if row["parent_span_id"]:
            parent = (key[0], row["parent_span_id"])
            containers.add(parent)
            refs["parent_span_id"] = parent
        for field, ref in refs.items():
            if ref not in rows:
                raise ValueError(f"/spans/{i}/{field}: dangling")
        edges[key] = set(refs.values())
    try:
        order = list(TopologicalSorter(edges).static_order())
    except CycleError as error:
        raise ValueError(f"/spans/{error.args[1][0][1]}: cycle") from None
    return rows, edges, containers, order


def longest(records):
    rows, edges, containers, order = graph(records)
    # Keep distinct covered intervals at fan-in. A shorter prefix can win after overlap.
    states = {}
    best = CriticalPath(0, ())
    for key in order:
        row = rows[key]
        work = [] if key in containers else [(row["start_wall_ns"], row["end_wall_ns"])]
        paths = {}
        for previous in sorted(edges[key]) or [None]:
            for covered, path in states.get(previous, {(): ()}).items():
                intervals = union((*covered, *work))
                witness = path + (key[1],)
                paths.setdefault(intervals, witness)
                if len(paths) > 4096:
                    raise ValueError("critical path frontier exceeds capacity")
                cost = duration(intervals)
                if cost > best.duration_ns or (cost == best.duration_ns and len(witness) > len(best.witness)):
                    best = CriticalPath(cost, witness)
        states[key] = paths
    return best
