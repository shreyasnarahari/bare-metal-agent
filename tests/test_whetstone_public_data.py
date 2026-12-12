"""Part 3 public adapters: inspected row shapes, the reviewed type mapping, refusals, hash gates, licenses, families.
No test touches the network: downloads and tree listings use an in-memory HTTP stand-in."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from whetstone.decontaminate import load_mix
from whetstone.holdouts import UNMAPPED, load_holdout
from whetstone.normalize import Rejected
from whetstone.profiles import load_lock, verify_lock_sources
from whetstone.public_data import (
    ADAPTERS, NO_TOOLS, PublicDataError, PublicRow, PublicSource, adapt_rows, build_public, category_for,
    compile_tools, download_file, function_parameters, iter_json_array, json_schema, license_manifest, load_sources,
    operation_class, public_family, public_split, read_records, resolve_files, verify_file, xlam_parameters,
)

ROOT = Path(__file__).parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "whetstone" / "public_data"
ROWS = json.loads((FIXTURES / "rows.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
SOURCES = {"xlam": "xlam_fc_60k", "xlam_irrelevance": "xlam_irrelevance", "toolace": "toolace", "hermes": "hermes_fc_v1",
           "glaive": "glaive_fc_v2", "when2call": "when2call_train", "ultrachat": "ultrachat_200k"}


@pytest.fixture(scope="module")
def holdout():
    return load_holdout()


@pytest.fixture(scope="module")
def screen(holdout):
    return load_mix(holdout=holdout).section("decontamination")["public_screen"]


def outcome(adapter, row):
    try:
        result = ADAPTERS[adapter](row, adapter)
    except Rejected as exc:
        return f"{exc.code}:{exc.field}"
    return result


@pytest.mark.parametrize("adapter", sorted(SOURCES))
def test_every_inspected_row_shape_adapts_or_is_rejected_with_its_stable_code(adapter):
    accepted, rejects = 0, {}
    for row in ROWS[adapter]:
        result = outcome(adapter, row)
        if isinstance(result, PublicRow):
            accepted += 1
            assert result.messages[-1]["role"] == "assistant" and result.label in EXPECTED["adapters"][adapter]["labels"]
            for message in result.messages:
                for call in message.get("tool_calls") or []:
                    assert call["type"] == "function" and json.loads(call["function"]["arguments"]) is not None
        else:
            rejects[result] = rejects.get(result, 0) + 1
    assert accepted == EXPECTED["adapters"][adapter]["accepted"]
    assert rejects == EXPECTED["adapters"][adapter]["rejects"]


def test_the_reviewed_type_mapping_normalizes_source_types_and_refuses_rather_than_weakens():
    params = xlam_parameters({"name": {"type": "str", "description": "A name."}, "count": {"type": "int", "default": 3},
                              "ratio": {"type": "float, optional"}, "flag": {"type": "bool"},
                              "ids": {"type": "List[int]"}, "pair": {"type": "Tuple[str]"}})
    assert params["required"] == ["name", "flag", "ids", "pair"] and params["additionalProperties"] is False
    assert {name: spec["type"] for name, spec in params["properties"].items()} == {
        "name": "string", "count": "integer", "ratio": "number", "flag": "boolean", "ids": "array", "pair": "array"}
    assert params["properties"]["ids"]["items"] == {"type": "integer"}
    schema = json_schema({"type": "dict", "properties": {"when": {"type": "tuple", "items": {"type": "str"}},
                                                         "mode": {"type": "string", "enum": ["a", "b"]}},
                          "required": ["when"]})
    assert schema["type"] == "object" and schema["properties"]["when"] == {"type": "array", "items": {"type": "string"}}
    assert function_parameters({"type": "dict", "properties": {}}) == {"type": "object", "properties": {},
                                                                       "additionalProperties": False}
    for bad, field in ((lambda: xlam_parameters({"x": {"type": "Dict[str, Any]"}}), "parameters.x.type"),
                       (lambda: xlam_parameters({"x": {"type": "List"}}), "parameters.x.items"),
                       (lambda: xlam_parameters({"x": {"type": "Callable"}}), "parameters.properties.x.type"),
                       (lambda: json_schema({"type": "object"}), "parameters.properties"),
                       (lambda: json_schema({"type": ["string", "null"]}), "parameters.type"),
                       (lambda: json_schema({"type": "string", "anyOf": []}), "parameters.keys"),
                       (lambda: json_schema({"type": "object", "properties": {"a": {"type": "any"}}}), "parameters.properties.a.type"),
                       (lambda: json_schema({"type": "object", "properties": {"a": {"type": "string"}},
                                             "additionalProperties": True}), "parameters.additionalProperties")):
        with pytest.raises(Rejected) as caught:
            bad()
        assert (caught.value.code, caught.value.field) == ("constraint_unsupported", field)
    with pytest.raises(Rejected, match="constraint_unsupported"):
        compile_tools([{"type": "function", "function": {"name": "a", "description": "", "parameters": {"type": "object"}}}])


def test_malformed_rows_are_rejected_never_repaired_and_strict_formats_are_accepted():
    hermes = json.loads(json.dumps(ROWS["hermes"][0]))
    hermes["conversations"][2]["value"] = "<tool_call>\n{\"arguments\": {\"order_number\": \"99812\"}, \"name\": \"get_order\"}\n</tool_call>"
    assert isinstance(outcome("hermes", hermes), PublicRow)  # JSON and the declared Python-literal block both parse
    hermes["conversations"][2]["value"] = "<tool_call>\n{'arguments': {'order_number': __import__('os')}, 'name': 'get_order'}\n</tool_call>"
    assert outcome("hermes", hermes) == "malformed:tool_call"
    glaive = json.loads(json.dumps(ROWS["glaive"][0]))
    glaive["chat"] = glaive["chat"].replace("<functioncall>", "Sure! <functioncall>", 1)
    assert outcome("glaive", glaive) == "malformed:chat"
    toolace = json.loads(json.dumps(ROWS["toolace"][0]))
    toolace["conversations"].insert(2, {"from": "user", "value": "still there?"})
    assert outcome("toolace", toolace) == "malformed:observation"
    single = {"uuid": "u1", "tools": ROWS["when2call"][1]["tools"], "messages": ROWS["when2call"][1]["messages"],
              "answer_type": "tool_call"}
    row = outcome("when2call", single)
    assert isinstance(row, PublicRow) and row.messages[-1]["tool_calls"] and row.upstream_ids == ("u1",)
    mislabeled = dict(single, answer_type="cannot_answer")
    assert outcome("when2call", mislabeled) == "malformed:label"
    unknown = dict(single, tools=[{"name": "get_order_status", "parameters": {"type": "object", "properties": {
        "order_id": {"type": "string"}}, "required": ["order_id"]}}],
                   messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [
                       {"type": "function", "function": {"name": "other_tool", "arguments": "{}"}}]}])
    assert outcome("when2call", unknown) == "tool_schema_invalid:tool_calls.name"


def test_the_incremental_json_reader_is_strict_and_bounded(tmp_path):
    path = tmp_path / "rows.json"
    rows = [{"id": index, "text": "x" * (index * 7)} for index in range(40)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert list(iter_json_array(path, chunk=13)) == rows
    for text, match in (('[{"a": 1, "a": 2}]', "duplicate"), ('[{"a": NaN}]', "non-finite"), ('[{"a": 1}', "truncated"),
                        ('{"a": 1}', "not a JSON array"), ('[1] 2', "trailing")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            list(iter_json_array(path, chunk=4))


class Response:
    def __init__(self, status, body=b"", payload=None):
        self.status_code, self.body, self.payload = status, body, payload

    def iter_bytes(self, size):
        for index in range(0, len(self.body), 5):
            yield self.body[index:index + 5]

    def json(self):
        return self.payload


class FakeHttp:
    """An in-memory Hub: ``files`` by URL suffix, a tree listing, and the authorization each URL needs."""

    def __init__(self, files=None, tree=None, gated=()):
        self.files, self.tree, self.gated, self.headers = files or {}, tree or [], set(gated), []

    @contextmanager
    def stream(self, method, url, headers):
        self.headers.append(dict(headers))
        name = url.split("/resolve/", 1)[1].split("/", 1)[1]
        if name in self.gated and "Authorization" not in headers:
            yield Response(401)
        elif name in self.files:
            yield Response(200, self.files[name])
        else:
            yield Response(404)

    def get(self, url, headers):
        return Response(200, payload=self.tree)


def source(**files):
    return PublicSource("fixture_set", "example/fixture-set", "a" * 40, "apache-2.0", "no", "train", "public_function_calling",
                        "xlam", "fixture", files=files)


def test_downloads_are_hash_checked_into_an_isolated_cache_and_gated_or_mismatched_files_are_refused(tmp_path):
    body = b"[" + b'{"id": 1}' + b"]"
    digest = hashlib.sha256(body).hexdigest()
    pin = {"bytes": len(body), "sha256": digest, "hash_policy": "pinned"}
    http = FakeHttp({"rows.json": body}, gated={"rows.json"})
    with pytest.raises(PublicDataError, match="authorization required"):
        download_file(source(**{"rows.json": pin}), "rows.json", pin, tmp_path / "cache", token=None, http=http)
    record = download_file(source(**{"rows.json": pin}), "rows.json", pin, tmp_path / "cache", token="secret-token", http=http)
    assert record["sha256"] == digest and record["hash_source"] == "pinned" and not record["reused"]
    assert http.headers[-1] == {"Authorization": "Bearer secret-token"} and "secret-token" not in json.dumps(record)
    again = download_file(source(**{"rows.json": pin}), "rows.json", pin, tmp_path / "cache", token=None, http=FakeHttp())
    assert again["reused"] and again["sha256"] == digest
    wrong = {**pin, "sha256": "0" * 64}
    with pytest.raises(PublicDataError, match="sha256"):
        download_file(source(**{"other.json": wrong}), "other.json", wrong, tmp_path / "cache", http=FakeHttp({"other.json": body}))
    assert not list((tmp_path / "cache").rglob("other.json*"))
    small = {**pin, "bytes": 4, "sha256": None, "hash_policy": "authorized_live_download"}
    with pytest.raises(PublicDataError, match="exceeds its pinned size"):
        download_file(source(**{"big.json": small}), "big.json", small, tmp_path / "cache", http=FakeHttp({"big.json": body}))
    live = {"bytes": len(body), "sha256": None, "hash_policy": "authorized_live_download"}
    observed = download_file(source(**{"gated.json": live}), "gated.json", live, tmp_path / "cache", http=FakeHttp({"gated.json": body}))
    assert observed["hash_source"] == "authorized_live_download" and observed["sha256"] == digest
    with pytest.raises(PublicDataError, match="missing hash is never a hash"):
        verify_file(observed["path"], live)
    assert verify_file(observed["path"], live, observed["sha256"])["sha256"] == digest
    with pytest.raises(PublicDataError, match="differs"):
        verify_file(observed["path"], live, "f" * 64)


def test_pattern_files_are_resolved_from_the_pinned_tree_and_matched_by_lfs_hash():
    tree = [{"type": "file", "path": "data/train_sft-00000-of-00002-a.parquet", "lfs": {"oid": "1" * 64, "size": 10}},
            {"type": "file", "path": "data/train_sft-00001-of-00002-b.parquet", "lfs": {"oid": "2" * 64, "size": 11}},
            {"type": "file", "path": "data/test_sft-00000-of-00001-c.parquet", "lfs": {"oid": "3" * 64, "size": 12}}]
    pinned = PublicSource("chat", "example/chat", "b" * 40, "mit", "no", "train", "general_replay", "ultrachat", "",
                          resolve={"directory": "data", "pattern": "data/train_sft-.*\\.parquet", "sha256": ["1" * 64, "2" * 64]})
    files = resolve_files(pinned, http=FakeHttp(tree=tree))
    assert sorted(files) == [item["path"] for item in tree[:2]] and all(pin["hash_policy"] == "pinned" for pin in files.values())
    missing = PublicSource("chat", "example/chat", "b" * 40, "mit", "no", "train", "general_replay", "ultrachat", "",
                           resolve={"directory": "data", "pattern": "data/train_sft-.*\\.parquet", "sha256": ["1" * 64, "9" * 64]})
    with pytest.raises(PublicDataError, match="exactly the pinned shards"):
        resolve_files(missing, http=FakeHttp(tree=tree))
    live = PublicSource("chat_test", "example/chat", "b" * 40, "mit", "no", "eval_only", None, "ultrachat", "",
                        resolve={"directory": "data", "pattern": "data/test_.*\\.parquet"})
    assert resolve_files(live, http=FakeHttp(tree=tree)) == {tree[2]["path"]: {
        "bytes": None, "sha256": None, "hash_policy": "authorized_live_download"}}


def test_the_lock_pins_every_inspected_source_license_and_refusal():
    lock = load_lock()
    assert verify_lock_sources(lock)["passed"] is True
    assert {"teacher", "mix"} <= set(lock.document["data"])
    sources = load_sources(lock)
    assert sources["xlam_fc_60k"].files["xlam_function_calling_60k.json"] == {
        "bytes": 96116570, "sha256": None, "hash_policy": "authorized_live_download"}
    assert sources["xlam_fc_60k"].gated == "auto" and "not self-generated" in sources["xlam_fc_60k"].provenance
    assert sources["toolace"].files["data.json"]["sha256"] == "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"
    assert sorted(sources["hermes_fc_v1"].files) == ["func-calling-singleturn.json", "func-calling.json"]
    assert "hosted Mixtral" in sources["when2call_train"].provenance
    assert len(sources["ultrachat_200k"].resolve["sha256"]) == 3
    eligibility = {key: value.eligibility() for key, value in sources.items()}
    assert eligibility["apigen_mt_5k"] == ("excluded", "ineligible:license_non_commercial")
    assert eligibility["nexusraven_eval"] == ("eval_only", "ineligible:license_undeclared")
    assert eligibility["when2call_test"][0] == eligibility["ultrachat_test"][0] == "eval_only"
    assert {key for key, value in eligibility.items() if value[0] == "train"} == set(SOURCES.values())
    manifest = license_manifest(sources)
    assert manifest["sources"]["apigen_mt_5k"]["eligible_role"] == "excluded" and manifest["sha256"]
    with pytest.raises(PublicDataError, match="pinned file has a SHA-256"):
        PublicSource("bad", "x/y", "c" * 40, "mit", "no", "train", "general_replay", "ultrachat", "",
                     files={"f.json": {"bytes": 1, "sha256": None, "hash_policy": "pinned"}})
    with pytest.raises(PublicDataError, match="full 40-character commit"):
        PublicSource("bad", "x/y", "main", "mit", "no", "train", "general_replay", "ultrachat", "")


def test_families_come_from_reviewed_operation_rules_on_original_names_and_unknowns_are_quarantined(holdout, screen):
    rules = screen["operation_rules"]
    assert operation_class("track_order_status", rules) == "order.read"
    assert operation_class("searchOrders", rules) == "order.search"
    assert operation_class("process_refund", rules) == "payment.refund"
    assert operation_class("run_sql_query", rules) == "database.query"
    assert operation_class("live_giveaways_by_type", rules) is None

    def row(name, query="Check it.", description="Do it."):
        tool = {"type": "function", "function": {"name": name, "description": description, "parameters": {
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": False}}}
        messages = [{"role": "user", "content": query},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "pc0", "type": "function",
                                                                          "function": {"name": name, "arguments": "{\"id\":\"1\"}"}}]}]
        return PublicRow("fixture", f"id-{name}-{query}", "tool_call", messages, [tool])

    assert public_family(row("get_order_details"), holdout, screen) == "store.no_write_checks"
    assert public_family(row("get_order_details", "Then refund it."), holdout, screen) == UNMAPPED
    assert public_family(row("get_weather"), holdout, screen) == UNMAPPED
    refund = row("issue_refund")
    assert public_family(refund, holdout, screen) == "store.refunds"
    roles = {public_split(PublicRow("fixture", f"r{index}", "tool_call", refund.messages, refund.tools), "store.refunds", holdout)
             for index in range(60)}
    assert roles == {"validation", "test"}  # a held-out family is never train
    chat = PublicRow("fixture", "chat-1", "general_replay", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}], [])
    assert public_family(chat, holdout, screen) == NO_TOOLS and public_split(chat, NO_TOOLS, holdout) in ("train", "validation", "test")
    assert category_for("tool_call") == "public_function_calling" and category_for("cannot_answer") == "abstention"
    assert category_for("general_replay") == "general_replay"


def test_build_public_writes_adapted_records_and_a_manifest_and_refuses_unverified_or_excluded_sources(tmp_path, holdout, screen):
    sources = load_sources()
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(ROWS["hermes"]), encoding="utf-8")
    files = {"hermes_fc_v1": {"rows.json": {"path": str(path), "bytes": path.stat().st_size,
                                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "hash_source": "cpu_fixture"}}}
    chosen = {key: sources[key] for key in ("hermes_fc_v1", "toolace", "apigen_mt_5k")}
    manifest = build_public(chosen, files, tmp_path / "out", holdout=holdout, screen=screen, evidence_class="cpu_control")
    assert manifest["sources"]["toolace"] == {"status": "not_run", "reason": "not_run:file_unverified"}
    assert manifest["sources"]["apigen_mt_5k"]["reason"] == "ineligible:license_non_commercial"
    records = list(read_records(tmp_path / "out" / "hermes_fc_v1.jsonl"))
    accepted = [record for record in records if not record["reject_code"]]
    assert len(accepted) == 1 and accepted[0]["provenance"] == "public:hermes_fc_v1"
    assert accepted[0]["policy_check"] == "not_applicable" and accepted[0]["evidence_class"] == "cpu_control"
    assert accepted[0]["source_id"] == "hermes-0001" and accepted[0]["category"] == "public_function_calling"
    rejected = [record for record in records if record["reject_code"]]
    assert rejected == [{"source": "hermes_fc_v1", "index": 1, "reject_code": "malformed", "field": "observation"}]
    parquet = tmp_path / "train.parquet"
    parquet.write_bytes(b"PAR1 not readable without pyarrow")
    broken = {"ultrachat_200k": {"train.parquet": {"path": str(parquet), "bytes": 1, "sha256": "0" * 64, "hash_source": "cpu_fixture"}}}
    isolated = build_public({"ultrachat_200k": sources["ultrachat_200k"], "hermes_fc_v1": sources["hermes_fc_v1"]},
                            {**broken, **files}, tmp_path / "isolated", holdout=holdout, screen=screen, evidence_class="cpu_control")
    assert isolated["sources"]["ultrachat_200k"]["status"] == "failed" and not (tmp_path / "isolated" / "ultrachat_200k.jsonl").exists()
    assert isolated["sources"]["hermes_fc_v1"]["status"] == "adapted"  # one unreadable source never blocks another
    duplicate = list(adapt_rows(sources["hermes_fc_v1"], [ROWS["hermes"][0], ROWS["hermes"][0]], holdout=holdout,
                                screen=screen, file_sha256="0" * 64))
    assert duplicate[1]["field"] == "duplicate_source_id"
