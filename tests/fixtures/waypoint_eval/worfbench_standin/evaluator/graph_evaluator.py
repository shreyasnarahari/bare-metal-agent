"""Synthetic stand-in scorers with the pinned names and threshold default (not upstream code)."""

from sentence_transformers import util


def match_node(pred_nodes, gt_nodes, sentence_model, match_threshold=0.6):
    scores = util.cos_sim(sentence_model.encode(pred_nodes, convert_to_tensor=True),
                          sentence_model.encode(gt_nodes, convert_to_tensor=True)).cpu().numpy()
    mapping, used = {}, set()
    for i in range(len(pred_nodes)):
        best = max((j for j in range(len(gt_nodes)) if j not in used), key=lambda j: scores[i][j], default=None)
        if best is not None and scores[i][best] > match_threshold:
            mapping[i] = best
            used.add(best)
        else:
            mapping[i] = -1
    return mapping


def _score(pred, gold, model):
    if not pred:
        raise ValueError("no predicted nodes")
    mapping = match_node(pred, gold, model)
    matched = sum(1 for value in mapping.values() if value != -1)
    precision, recall = matched / len(pred), matched / len(gold)
    return {"precision": precision, "recall": recall,
            "f1_score": 2 * precision * recall / (precision + recall) if matched else 0.0}


def t_eval_nodes(pred_graph, gt_graph, sentence_model):
    strip = lambda nodes: [n for n in nodes if n not in ("START", "END")]  # noqa: E731
    return _score(strip(pred_graph["nodes"]), strip(gt_graph["nodes"]), sentence_model)


def t_eval_graph(pred_graph, gt_graph, sentence_model):
    return _score(pred_graph["nodes"], gt_graph["nodes"], sentence_model)
