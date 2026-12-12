from dataclasses import replace

import pytest

from whetstone.eval.renderer_gate import FixtureHelpers, FixtureTokenizer, cpu_pair, run_renderer_gate, select_episodes
from whetstone.rendering import RenderError, build_training_template, fallback_template, render_pair
from whetstone.visualize import mask_html, public_cases


def test_golden_prompts_and_fixture_only_visualization():
    report = run_renderer_gate()
    assert report["passed"] and report["m2"] == "not_run" and not report["identity"]["live"]
    html = mask_html(*cpu_pair())
    assert "&lt;script&gt;" in html and "<script>" not in html and len(html) < 50000
    assert "assistant: copy me." in html and "<mark>c</mark>" in html


def test_fallback_refuses_ambiguous_rewrites():
    with pytest.raises(RenderError, match="mask_mapping_unavailable"):
        fallback_template(FixtureTokenizer.chat_template * 2)
    with pytest.raises(RenderError, match="template_mismatch"):
        t, identity = cpu_pair()
        render_pair(t, replace(identity, source="changed"), **public_cases()[0])


def test_whitespace_changes_and_untrained_stops_are_fatal():
    class Changed(FixtureTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            result = super().apply_chat_template(*args, **kwargs)
            return result + " " if kwargs.get("chat_template") and not kwargs["tokenize"] else result

    with pytest.raises(RenderError, match="template_mismatch"):
        build_training_template(Changed(), helpers=FixtureHelpers)

    class NoStop(FixtureHelpers):
        is_chat_template_stop_token_trained = staticmethod(lambda *args, **kwargs: False)

    with pytest.raises(RenderError, match="stop_token"):
        build_training_template(FixtureTokenizer(), helpers=NoStop)


def test_selection_is_seeded_without_replacement_and_requires_200():
    ids = [str(i) for i in range(240)]
    chosen = select_episodes(ids, 4)
    assert chosen == select_episodes(reversed(ids), 4) and len(set(chosen)) == 200
    assert chosen != select_episodes(ids, 5)
    with pytest.raises(ValueError, match="200"):
        select_episodes(ids[:199] * 2, 4)


def test_fallback_only_marks_the_assistant_terminator():
    boundary = '{%- elif message.role == "tool" %}'
    suffix = r"{{- '<|im_end|>\n' }}"
    template = fallback_template(FixtureTokenizer.chat_template + boundary + suffix)
    assert template.count("{% endgeneration %}") == 1 and template.endswith(boundary + suffix)


def test_cpu_driver_records_selection_first_and_cannot_award_m2(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from whetstone.eval import renderer_gate
    from whetstone import verify

    class Candidate:
        def __init__(self, n):
            self.episode_id = str(n)

        def identity(self):
            return self.episode_id

    candidates = [Candidate(i) for i in range(205)]
    row = SimpleNamespace(**public_cases()[0], evidence_class="live")
    monkeypatch.setattr("whetstone.corpus.verified", lambda *a: ((s, row) for s in candidates))

    def selected(*args, **kwargs):
        assert (tmp_path / "selection.json").exists()
        return row

    monkeypatch.setattr(verify, "verify", selected)
    report = renderer_gate.run_parity(candidates, *cpu_pair(), runtime=None, root=tmp_path, seed=8)
    assert report["checked"] == 200 and report["m2"] == "not_run" and report["failed"] == 0
    assert "café" not in (tmp_path / "parity.json").read_text()
    with pytest.raises(ValueError, match="selection"):
        renderer_gate.run_parity(candidates, *cpu_pair(), runtime=None, root=tmp_path, seed=9)


def test_launch_does_not_pass_secrets_or_start_a_worker_without_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from whetstone.eval.traces import launch

    arguments = dict(local=tmp_path, records=tmp_path / "records", gpu="t4", plan=SimpleNamespace(as_dict=lambda: {}))
    assert launch("renderer", **arguments, env={})["status"] == "not_run"

    def worker(args, **options):
        assert options["env"]["HF_HUB_OFFLINE"] == "1"
        assert "sensitive" not in str((args, options))
        assert args[2] == "whetstone.eval.traces"
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr("subprocess.run", worker)
    with pytest.raises(RuntimeError, match="isolated"):
        launch("renderer", **arguments, env={"WHETSTONE_TRAIN_PYTHON": "python", "HF_TOKEN": "sensitive",
                                            "WHETSTONE_TOKENIZER_DIR": "model", "WHETSTONE_SOURCE_DIR": "journals"})
