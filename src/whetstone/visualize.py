"""Bounded visualization. There is deliberately no sample or corpus argument."""

import html
import json
from pathlib import Path

from .masks import build_labels

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/whetstone/rendering"


def public_cases():
    return json.loads((FIXTURES / "public.json").read_text(encoding="utf-8"))


def mask_html(tokenizer, identity):
    parts = ['<!doctype html><meta charset="utf-8"><title>Assistant loss</title>',
             '<style>pre{white-space:pre-wrap}mark{background:#adeac9}</style>',
             '<h1>Public examples</h1><p><mark>Trained</mark> · Plain text is ignored (−100).</p>']
    for case in public_cases():
        result = build_labels(tokenizer, identity, case["messages"], case["tools"])
        parts.append("<pre>")
        for token, label in list(zip(result.input_ids, result.labels))[:512]:
            text = html.escape(tokenizer.decode([token])[:64])
            parts.append(text if label == -100 else f"<mark>{text}</mark>")
        parts.append("</pre>")
    return "".join(parts)
