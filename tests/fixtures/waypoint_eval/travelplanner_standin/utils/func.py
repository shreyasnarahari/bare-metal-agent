"""Synthetic stand-in: imports gradio at module top, like the pinned utils/func.py, so the driver's stub is exercised."""

import gradio as gr  # noqa: F401 - the driver supplies a stub module


def extract_before_parenthesis(text):
    return text.split("(")[0]
