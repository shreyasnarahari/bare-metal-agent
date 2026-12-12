"""Profiles and pins: the inspected lock (complete inventories, exact plan pins), ModelSpec arithmetic, canonical templates,
the non-thinking student guard, M0 cohorts and their refusals, and the bounded GGUF metadata reader."""

from __future__ import annotations

import copy
import json
import shutil
import struct
from pathlib import Path

import pytest

from whetstone.profiles import (
    COHORTS,
    HYBRID_4B_PROFILE,
    M0_COHORTS,
    STUDENT_PROFILE,
    TEACHER_PROFILE,
    Cohort,
    GgufFormatError,
    Lock,
    LockError,
    NonThinkingRenderer,
    ProfileCatalog,
    ThinkingUnsupported,
    check_gguf_metadata,
    cohort,
    cohorts_for,
    load_lock,
    read_gguf_metadata,
    renderer_for,
    template_identity,
    verify_lock_sources,
    verify_template,
)
from whetstone.types import ConfigurationError, IdentityMismatch, ModelIdentity, TemplateMismatch, check_name

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "whetstone" / "contract"
LOCK = load_lock()


def test_the_lock_pins_the_inspected_identities_from_the_plan():
    student = LOCK.source_pin("base4b")
    assert student["repo"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert student["revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert student["config_sha256"] == "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"
    assert student["tokenizer_sha256"] == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    assert student["tokenizer_config_sha256"] == "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"
    assert student["config"] == {"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 36, "num_key_value_heads": 8,
                                 "head_dim": 128, "hidden_size": 2560, "vocab_size": 151936,
                                 "max_position_embeddings": 262144, "torch_dtype": "bfloat16"}
    assert student["template"]["chars"] == 2630 and not student["template"]["enable_thinking_switch"]
    assert not student["template"]["generation_markers"]
    weights = {name: item["sha256"] for name, item in LOCK.entry("student_hf")["files"].items() if name.endswith(".safetensors")}
    assert sorted(weights.values()) == sorted([
        "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
        "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
        "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"])
    gguf = LOCK.gguf_pin("base4b")
    assert gguf == {"repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF", "revision": "a06e946bb6b655725eafa393f4a9745d460374c9",
                    "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "bytes": 2497281120,
                    "sha256": "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597", "quantization": "Q4_K_M",
                    "llama_cpp": "b5401"}
    q8 = LOCK.entry("student_gguf")["files"]["Qwen3-4B-Instruct-2507-Q8_0.gguf"]
    assert q8 == {"bytes": 4280405600, "sha256": "391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068"}
    prequantized = LOCK.entry("student_prequantized")
    assert prequantized["revision"] == "7744afa8566e264af1a92a806d8d9aae00cc7c78" and prequantized["default"] is False
    assert prequantized["files"]["model.safetensors"]["sha256"] == \
        "bcd75cba3491304d5aad317661dbd9201a25d40f135a2adefcd5d040da8078dc"
    assert prequantized["template"]["sha256"] == "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541"
    assert prequantized["template"]["chars"] == 4040
    teacher = LOCK.gguf_pin("base8b")
    assert teacher["revision"] == "7c41481f57cb95916b40956ab2f0b139b296d974" and teacher["bytes"] == 5027783488
    assert teacher["sha256"] == "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
    assert LOCK.source_pin("base8b")["template"]["enable_thinking_switch"] is True
    alternate = LOCK.entry("alternate_hybrid_4b")
    assert alternate["hf"]["revision"] == "1cfa9a7208912126459214e8b04321603b3df60c"
    assert alternate["gguf"]["sha256"] == "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"


def test_every_repository_pins_a_full_commit_and_its_complete_inventory():
    for name in ("student_hf", "student_gguf", "student_prequantized", "teacher_hf", "teacher_gguf"):
        entry = LOCK.entry(name)
        assert len(entry["revision"]) == 40 and entry["files"]
        assert all(len(item["sha256"]) == 64 and item["bytes"] >= 0 for item in entry["files"].values())
    assert {".gitattributes", "config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
            "model.safetensors.index.json", "generation_config.json"} <= set(LOCK.entry("student_hf")["files"])
    assert len(LOCK.entry("student_gguf")["files"]) > 20  # every quantization of the repository, not just the key files
    assert verify_lock_sources(LOCK)["passed"]


def test_lock_tampering_and_source_drift_are_identity_mismatches(tmp_path):
    document = copy.deepcopy(dict(LOCK.document))
    document["models"]["student_hf"]["revision"] = "main"
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(document))
    with pytest.raises(LockError, match="full 40-character commit"):
        load_lock(path)
    document = copy.deepcopy(dict(LOCK.document))
    document["models"]["student_hf"]["template"]["enable_thinking_switch"] = True
    path.write_text(json.dumps(document))
    with pytest.raises(LockError, match="no thinking switch"):
        load_lock(path)
    document = copy.deepcopy(dict(LOCK.document))
    document["models"]["student_prequantized"]["default"] = True
    path.write_text(json.dumps(document))
    with pytest.raises(LockError, match="parity required"):
        load_lock(path)
    tree = tmp_path / "tree"
    for relative in ("evaluation/data/whetstone_holdout_v1.json", "evaluation/data/whetstone_gate_v1.json",
                     "evaluation/locks/plumbline.json"):
        (tree / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, tree / relative)
    shutil.copytree(ROOT / "evaluation" / "data" / "plumbline_core_v1", tree / "evaluation" / "data" / "plumbline_core_v1")
    (tree / "evaluation/data/whetstone_holdout_v1.json").write_text("{}\n")
    with pytest.raises(IdentityMismatch, match="data.holdout.file_sha256"):
        verify_lock_sources(LOCK, root=tree)


def test_profiles_are_explicit_and_the_student_is_never_the_hybrid_model():
    assert STUDENT_PROFILE.name == "qwen3-4b-instruct-2507" and STUDENT_PROFILE.model == "Qwen/Qwen3-4B-Instruct-2507"
    assert STUDENT_PROFILE.tokenizer == STUDENT_PROFILE.model and STUDENT_PROFILE.protocol.value == "qwen3"
    assert STUDENT_PROFILE.thinking_by_default is False
    assert TEACHER_PROFILE.name == "qwen3" and TEACHER_PROFILE.model == "Qwen/Qwen3-8B"
    assert HYBRID_4B_PROFILE.model == "Qwen/Qwen3-4B" and HYBRID_4B_PROFILE.name != STUDENT_PROFILE.name
    catalog = ProfileCatalog(LOCK).describe()
    assert catalog["base4b"]["role"] == "student" and catalog["base8b"]["role"] == "teacher"
    assert catalog["base4b"]["cohorts"] == ["base4b-grammar", "base4b-nogrammar"]
    assert catalog["base8b"]["cohorts"] == ["base8b-nothink-grammar", "base8b-nothink-nogrammar", "base8b-think-nogrammar"]


def test_model_specs_come_from_the_config_and_the_actual_gguf_bytes():
    student = LOCK.model_spec("base4b")
    assert (student.n_layer, student.n_kv_head, student.head_dim) == (36, 8, 128)
    assert student.weights_mib == -(-2497281120 // (1024 * 1024)) == 2382
    assert student.profile == "qwen3-4b-instruct-2507"
    assert student.kv_bytes_per_token("q8_0") == int(round(2 * 36 * 8 * 128 * 34 / 32))
    teacher = LOCK.model_spec("base8b")
    assert teacher.weights_mib == -(-5027783488 // (1024 * 1024)) and teacher.profile == "qwen3"
    with pytest.raises(IdentityMismatch, match="student_gguf.bytes"):
        LOCK.model_spec("base4b", gguf_bytes=2497281119)
    gguf = LOCK.gguf_file("base4b")
    assert (gguf.repo, gguf.revision, gguf.size) == ("unsloth/Qwen3-4B-Instruct-2507-GGUF",
                                                     "a06e946bb6b655725eafa393f4a9745d460374c9", 2497281120)
    assert LOCK.drive_name("base8b") == "Qwen3-8B-Q4_K_M.gguf"  # the shared Drive cache name is unchanged
    assert LOCK.drive_name("base4b") == "a06e946bb6b6-Qwen3-4B-Instruct-2507-Q4_K_M.gguf"


def test_model_identities_refuse_branches_and_a_shared_training_serving_quantization():
    identity = LOCK.model_identity("base4b")
    assert identity.gguf_sha256 == "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
    assert ModelIdentity.from_dict(identity.as_dict()) == identity
    assert LOCK.model_identity("base4b", training_quantization="nf4").sha256 != identity.sha256
    with pytest.raises(ValueError, match="full 40-character commit"):
        ModelIdentity(**{**identity.as_dict(), "hf_revision": "main"})
    with pytest.raises(ValueError, match="different arithmetic paths"):
        ModelIdentity(**{**identity.as_dict(), "training_quantization": "Q4_K_M"})
    with pytest.raises(ValueError, match="exactly"):
        ModelIdentity.from_dict({**identity.as_dict(), "alias": "small"})


def test_templates_must_equal_their_pins_exactly():
    text = "{% for message in messages %}{{ message.content }}{% endfor %}"
    fake = dict(copy.deepcopy(dict(LOCK.document)))
    fake["models"]["student_hf"]["template"] = {"source": "test", **template_identity(text)}
    lock = Lock(fake, LOCK.file_sha256)
    assert verify_template("base4b", text, lock)["matches"]
    with pytest.raises(TemplateMismatch, match="student_hf.template.sha256") as raised:
        verify_template("base4b", text + " ", lock)
    assert raised.value.reason_code == "template_mismatch"
    identity = template_identity("{% if enable_thinking %}{% generation %}x{% endgeneration %}{% endif %}")
    assert identity["enable_thinking_switch"] and identity["generation_markers"]


def test_m0_cohorts_and_every_declared_refusal():
    assert [item.cohort_id for item in M0_COHORTS] == list(COHORTS) == [
        "base4b-grammar", "base4b-nogrammar", "base8b-nothink-grammar", "base8b-nothink-nogrammar",
        "base8b-think-nogrammar"]
    assert [item.cohort_id for item in cohorts_for("base8b", ["base4b-grammar", "base8b-think-nogrammar"])] == [
        "base8b-think-nogrammar"]
    refusals = json.loads((FIXTURES / "refusals.json").read_text())
    errors = {"ThinkingUnsupported": ThinkingUnsupported, "ConfigurationError": ConfigurationError}
    for case in refusals["cohorts"]:
        with pytest.raises(errors[case["error"]], match=case["match"]):
            Cohort(case["cohort_id"], case["profile"], case["grammar"], case["thinking"])
    for name in refusals["aliases"]:
        with pytest.raises(ValueError, match="alias"):
            check_name(name, "cohort")
    with pytest.raises(ConfigurationError, match="not declared"):
        cohort("base4b-think-nogrammar")
    assert cohort("base8b-think-nogrammar").pairing_group == "think/nogrammar"


def test_grammar_matched_cohorts_share_decoding_and_thinking_is_a_distinct_identity():
    grammar_4b = cohort("base4b-grammar").generation(max_tokens=512)
    grammar_8b = cohort("base8b-nothink-grammar").generation(max_tokens=512)
    assert grammar_4b == grammar_8b and grammar_4b["agent"]["use_grammars"] is True
    assert grammar_4b["agent"]["enable_thinking"] is False
    nogrammar = cohort("base8b-nothink-nogrammar").generation(max_tokens=512)
    think = cohort("base8b-think-nogrammar").generation(max_tokens=2048)
    assert nogrammar != grammar_8b and think != nogrammar and think["agent"]["enable_thinking"] is True
    assert think["agent"]["use_grammars"] is False


class Recorder:
    tokenizer = "tok"

    def __init__(self):
        self.calls = []

    def render(self, messages, tools=(), **kwargs):
        self.calls.append(kwargs)
        return "prompt"


def test_the_student_renderer_never_forwards_enable_thinking_and_refuses_thinking():
    inner = Recorder()
    guard = renderer_for("base4b", inner)
    assert isinstance(guard, NonThinkingRenderer) and guard.tokenizer == "tok"
    assert guard.render([], [], enable_thinking=False) == "prompt" and guard.render([], []) == "prompt"
    guard.render([], [], add_generation_prompt=False)
    assert inner.calls == [{}, {}, {"add_generation_prompt": False}]
    with pytest.raises(ThinkingUnsupported, match="no enable_thinking switch"):
        guard.render([], [], enable_thinking=True)
    assert NonThinkingRenderer(guard).inner is inner  # never double-wrapped
    assert renderer_for("base8b", inner) is inner


def gguf(entries, *, version=3):
    out = bytearray(b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", 7, len(entries)))
    for key, kind, value in entries:
        out += struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", kind)
        if kind == 8:
            out += struct.pack("<Q", len(value.encode())) + value.encode()
        elif kind == 4:
            out += struct.pack("<I", value)
        elif kind == 9:
            element, items = value
            out += struct.pack("<IQ", element, len(items))
            for item in items:
                out += struct.pack("<Q", len(item.encode())) + item.encode() if element == 8 else struct.pack("<f", item)
    return bytes(out)


def student_header(**overrides):
    values = {"general.architecture": "qwen3", "qwen3.block_count": 36, "qwen3.attention.head_count_kv": 8,
              "qwen3.attention.key_length": 128, "qwen3.embedding_length": 2560, "qwen3.context_length": 262144}
    values.update(overrides)
    entries = [(key, 8 if isinstance(value, str) else 4, value) for key, value in values.items()]
    entries.append(("tokenizer.ggml.tokens", 9, (8, ["a"] * 151936)))
    entries.append(("tokenizer.ggml.scores", 9, (6, [0.0, 1.0])))
    return gguf(entries)


def test_the_gguf_reader_is_bounded_and_checks_embedded_architecture(tmp_path):
    metadata = read_gguf_metadata(student_header())
    assert metadata["gguf.tensor_count"] == 7 and metadata["tokenizer.ggml.tokens"] == {"array": "string", "count": 151936}
    lock = Lock({**copy.deepcopy(dict(LOCK.document))}, LOCK.file_sha256)
    lock.document["models"]["student_gguf"]["embedded"] = {"context_length": 262144, "vocab": 151936}
    result = check_gguf_metadata("base4b", metadata, lock)
    assert result["matches"] and result["template_policy"].startswith("canonical")
    with pytest.raises(IdentityMismatch, match="student_gguf.embedded.block_count"):
        check_gguf_metadata("base4b", read_gguf_metadata(student_header(**{"qwen3.block_count": 28})), lock)
    with pytest.raises(IdentityMismatch, match="embedded.context_length"):
        check_gguf_metadata("base4b", read_gguf_metadata(student_header(**{"qwen3.context_length": 40960})), lock)
    path = tmp_path / "header.gguf"
    path.write_bytes(student_header())
    assert read_gguf_metadata(path)["qwen3.block_count"] == 36
    with pytest.raises(GgufFormatError, match="truncated"):
        read_gguf_metadata(student_header()[:40])
    with pytest.raises(GgufFormatError, match="magic"):
        read_gguf_metadata(b"GGML" + student_header()[4:])
    with pytest.raises(GgufFormatError, match="element bound"):
        read_gguf_metadata(student_header(), max_array=10)
    with pytest.raises(GgufFormatError, match="version"):
        read_gguf_metadata(gguf([], version=9))


def test_the_recorded_gguf_facts_match_the_pinned_configs():
    for key, entry in (("base4b", "student_gguf"), ("base8b", "teacher_gguf")):
        embedded, config = LOCK.entry(entry)["embedded"], LOCK.source_pin(key)["config"]
        assert embedded["block_count"] == config["num_hidden_layers"]
        assert embedded["head_count_kv"] == config["num_key_value_heads"] and embedded["key_length"] == config["head_dim"]
        assert embedded["context_length"] == config["max_position_embeddings"]
        assert embedded["vocab"] == config["vocab_size"]
    # The student GGUF embeds its own (different) template; the canonical HF template is what renders.
    assert LOCK.entry("student_gguf")["embedded"]["embedded_template_chars"] != LOCK.source_pin("base4b")["template"]["chars"]
