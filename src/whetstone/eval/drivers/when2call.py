"""Use only the verified prompt literal from the upstream hosted judge script."""
import ast
import runpy
from pathlib import Path


def prompt(path, doc, response):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "JUDGE_PROMPT")
    return ast.literal_eval(node.value).format(doc["tools"], doc["question"], response)


def hermes(path, docs):
    from datasets import Dataset

    return runpy.run_path(str(path))["process_docs_hermes"](Dataset.from_list(docs))
