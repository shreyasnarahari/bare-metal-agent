"""BFCL single-turn boundaries. Invalid generations remain in the denominator."""
from plumbline.eval.bfcl import bfcl_units, recompute_bfcl
from toolsmith.evaluation.bfcl_adapter import constraint_support

SINGLE = ("simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple",
          "irrelevance", "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
          "live_irrelevance", "live_relevance", "format_sensitivity")
NO_CALL = ("irrelevance", "live_irrelevance")


def eligibility(category, tools, grammar):
    if "web_search" in category:
        return "unsupported:web_search_backend"
    if grammar and not constraint_support(tools).eligible:
        return "ineligible:constraint_unsupported"
    return "eligible"


def verdict(category, calls, *, status="ok", ast_valid=None):
    if status not in ("ok", "model_output_invalid"):
        return {"status": status, "correct": None}
    valid = status == "ok" and isinstance(calls, list)
    if category == "format_sensitivity":
        return dict(status="non_scoring", correct=None, valid=valid)
    if not valid:
        return dict(status="scored", correct=False, failure="model_output_invalid")
    if category in NO_CALL:
        correct = not calls
    elif category == "live_relevance":
        correct = bool(calls)
    elif category in SINGLE:
        if calls and type(ast_valid) is not bool:
            return dict(status="harness_failure", correct=None)
        correct = bool(calls) and ast_valid
    else:
        return dict(status="unsupported", correct=None)
    return dict(status="scored", correct=correct, failure=None if correct else
                ("abstention_failure" if category in NO_CALL else "semantic_failure"))


__all__ = ["bfcl_units", "recompute_bfcl", "eligibility", "verdict", "SINGLE"]
