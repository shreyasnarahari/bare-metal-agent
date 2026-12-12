"""Deterministic CPU controls and seeded preselection for the isolated live run."""

import json
import random
from pathlib import Path

from toolsmith.evaluation.models import canonical_hash

from ..masks import build_labels
from ..rendering import STOP, build_training_template
from ..visualize import FIXTURES, mask_html, public_cases


class FixtureTokenizer:
    """A character tokenizer with one indivisible stop id. No Transformers dependency."""
    chat_template = r"{{- '<|im_start|>' + message.role + '\n' + content }}{{- '<|im_end|>\n' }}"
    eos_token_id = 0
    special_tokens_map = {"eos_token": STOP}

    def __len__(self):
        return 0x110001

    def get_added_vocab(self):
        return {STOP: 0}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = []
        for i, part in enumerate(text.split(STOP)):
            if i:
                ids.append(0)
            ids.extend(ord(c) + 1 for c in part)
        return ids

    def decode(self, ids):
        return "".join(STOP if i == 0 else chr(i - 1) for i in ids)

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, chat_template=None,
                            return_dict=False, return_assistant_tokens_mask=False):
        text = ""
        mask = []

        def append(value, trained=False):
            nonlocal text
            text += value
            mask.extend([int(trained)] * len(self.encode(value, add_special_tokens=False)))

        if tools:
            append("tools " + json.dumps(tools, ensure_ascii=False) + "\n")
        for message in messages:
            role = message["role"]
            append(f"<|im_start|>{role}\n")
            trained = role == "assistant" and "generation" in (chat_template or "")
            append(message.get("content") or "", trained)
            for call in message.get("tool_calls", []):
                function = call["function"]
                append('<tool_call>\n{"name": "' + function["name"] + '", "arguments": ' +
                       function["arguments"] + '}\n</tool_call>', trained)
            append(STOP, trained)
            append("\n", trained and chat_template == "stored generation")
        if add_generation_prompt:
            append("<|im_start|>assistant\n")
        if not tokenize:
            return text
        assert return_dict and return_assistant_tokens_mask
        return {"input_ids": self.encode(text, add_special_tokens=False), "assistant_masks": mask}


class FixtureHelpers:
    @staticmethod
    def get_training_chat_template(tokenizer, **kwargs):
        return None

    @staticmethod
    def is_chat_template_stop_token_trained(tokenizer, **kwargs):
        return True

    @staticmethod
    def get_chat_template_end_of_turn_token_id(tokenizer, **kwargs):
        return tokenizer.eos_token_id


def cpu_pair():
    tokenizer = FixtureTokenizer()
    return tokenizer, build_training_template(tokenizer, helpers=FixtureHelpers)


def golden_results(tokenizer, identity):
    results = []
    for case in public_cases():
        result = build_labels(tokenizer, identity, **case)
        results.append({"text": tokenizer.decode(result.input_ids), "spans": [list(s) for s in result.assistant_spans],
                        **result.evidence()})
    return results


def run_renderer_gate():
    tokenizer, identity = cpu_pair()
    cases = golden_results(tokenizer, identity)
    if cases != json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8")):
        raise ValueError("renderer golden mismatch")
    return {"passed": True, "evidence": "cpu_fixture", "m2": "not_run", "cases": len(cases),
            "identity": identity.record(), "golden_sha256": canonical_hash(cases)}


def write_visualization(path: Path, tokenizer, identity):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mask_html(tokenizer, identity), encoding="utf-8")
    return path


def select_episodes(eligible_ids, seed: int):
    population = sorted(set(eligible_ids))
    if len(population) < 200:
        raise ValueError("M2 requires 200 distinct eligible episodes")
    return random.Random(seed).sample(population, 200)


def run_parity(sources, tokenizer, identity, *, runtime, root, seed, suite=None):
    """Freeze the sample before examining any candidate's render, mask or length."""
    from plumbline.runner import write_json_durably
    from ..corpus import verified
    from ..harvest import document
    from ..holdouts import load_holdout
    from ..normalize import check
    from ..rendering import RenderError
    from ..verify import verify

    holdout = load_holdout()
    candidates = {}
    for source, value in verified(sources, tokenizer, holdout, runtime, suite):
        if not isinstance(value, dict) and value.evidence_class == "live":
            check(source.episode_id not in candidates, "source_mismatch", "episode_id")
            candidates[source.episode_id] = source
    if len(candidates) < 200:
        raise RenderError("insufficient_episodes", "eligible")
    ids = select_episodes(candidates, seed)
    selection = {"version": 1, "seed": seed, "selected": ids, "holdout": holdout.sha256,
                 "population_sha256": canonical_hash([candidates[k].identity() for k in sorted(candidates)])}
    path = root / "selection.json"
    if path.exists():
        check(document(path) == selection, "source_mismatch", "selection")
    else:
        write_json_durably(path, selection)
    rows = []
    for key in ids:
        row = verify(candidates[key], tokenizer=tokenizer, holdout=holdout, suite=suite)
        try:
            evidence = build_labels(tokenizer, identity, row.messages, row.tools).evidence()
        except RenderError as exc:
            evidence = {"error": exc.code, "field": exc.field}
        rows.append(evidence)
    failures = sum("error" in row for row in rows)
    report = {"version": 1, "selection_sha256": canonical_hash(selection), "template": identity.record(),
              "seed": seed, "checked": len(rows), "failed": failures, "rows": rows,
              "prompt_diffs": sum(row.get("error") == "template_mismatch" for row in rows),
              "m2": "passed" if identity.live and not failures else "failed" if identity.live else "not_run"}
    write_visualization(root / "mask.html", tokenizer, identity)
    write_json_durably(root / "parity.json", report)
    return {key: value for key, value in report.items() if key != "rows"}
