"""Run inside the locked bfcl-eval environment only."""
from copy import deepcopy


def evaluate(item):
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from types import SimpleNamespace
    MODEL_CONFIG_MAPPING.setdefault("whetstone", SimpleNamespace(underscore_to_dot=False))
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from whetstone.eval.bfcl import verdict

    category = item["category"]
    underlying = item.get("underlying", category)
    calls = item["calls"]
    valid = None
    if calls and item["status"] == "ok" and underlying not in ("irrelevance","live_irrelevance","live_relevance"):
        language = {"simple_java": Language.JAVA, "simple_javascript": Language.JAVASCRIPT}.get(underlying, Language.PYTHON)
        result = ast_checker(deepcopy(item["function"]), deepcopy(calls), item["ground_truth"],
                             language, underlying, item["registry_model"])
        valid = result["valid"]
    row = verdict(category, calls, status=item["status"], ast_valid=valid)
    row["ast_valid"] = valid
    if category == "format_sensitivity":
        row.update(format=item["format"], underlying=underlying, ast_valid=valid)
    return row
