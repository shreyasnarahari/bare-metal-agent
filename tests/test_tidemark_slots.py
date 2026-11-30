"""Optional llama.cpp slot snapshots: the capability probe, save/validate/restore/discard, and the client endpoints."""

import json
from pathlib import Path

import httpx
import pytest

from tidemark.slots import (
    UNAVAILABLE,
    SlotFingerprint,
    SlotSnapshots,
    measure_restore,
    parse_help,
    probe_slot_capabilities,
)
from toolsmith.backends.llama_cpp import LlamaCppClient, LlamaCppResponseError

CASES = json.loads((Path(__file__).parent / "fixtures" / "tidemark_sessions" / "slot_probe_cases.json").read_text())


class FakeServer:
    """Answers /slots and slot actions like a server started with --slot-save-path, writing real files."""

    def __init__(self, save_dir, *, slots_error=None, save_error=None, written_delta=0, restored=812):
        self.save_dir = Path(save_dir)
        self.slots_error = slots_error
        self.save_error = save_error
        self.written_delta = written_delta
        self.restored = restored
        self.calls = []

    def slots(self):
        self.calls.append(("slots",))
        if self.slots_error:
            raise self.slots_error
        return CASES["slots"]

    def slot_action(self, slot, action, filename=None):
        self.calls.append((action, slot, filename))
        if action == "save":
            if self.save_error:
                raise self.save_error
            payload = b"KV" * 2048
            (self.save_dir / filename).write_bytes(payload)
            return {**CASES["save"], "filename": filename, "n_written": len(payload) + self.written_delta}
        return {**CASES["restore"], "filename": filename, "n_restored": self.restored}


def fingerprint(**overrides):
    values = dict(model_sha256="a" * 64, build="b5401", slot_context=16384, cache_type_k="q8_0", cache_type_v="q8_0",
                  flash_attn=True, template_sha256="t" * 64, tokenizer_sha256="k" * 64, episode_id="ep_abc", epoch=0,
                  prompt_sha256="p" * 64, prompt_tokens=812)
    values.update(overrides)
    return SlotFingerprint(**values)


def test_help_flags_are_parsed_not_assumed():
    assert parse_help(CASES["help"]["with_slot_flags"]) == {"slot_save_path": True, "cache_reuse": True, "no_slots": True,
                                                             "cache_type_k": True}
    assert parse_help(CASES["help"]["without_slot_flags"])["slot_save_path"] is False


@pytest.mark.parametrize("case, kwargs, server_kwargs, reason", [
    ("without_slot_flags", {"slot_save_path": "SAVE"}, {}, "no_slot_save_path_flag"),
    ("with_slot_flags", {"slot_save_path": None}, {}, "server_started_without_slot_save_path"),
    ("with_slot_flags", {"slot_save_path": "/content/drive/MyDrive/slots"}, {}, "slot_save_path_on_drive"),
    ("with_slot_flags", {"slot_save_path": "SAVE"}, {"slots_error": LlamaCppResponseError("501", status_code=501)}, "slots_endpoint"),
    ("with_slot_flags", {"slot_save_path": "SAVE"}, {"save_error": LlamaCppResponseError("400", status_code=400)}, "save_restore"),
])
def test_unsupported_builds_are_reported_never_faked(tmp_path, case, kwargs, server_kwargs, reason):
    path = kwargs["slot_save_path"]
    kwargs = {**kwargs, "slot_save_path": tmp_path if path == "SAVE" else path}
    capabilities = probe_slot_capabilities(FakeServer(tmp_path, **server_kwargs), CASES["help"][case], build="b5401", **kwargs)
    assert not capabilities.supported and capabilities.reason == f"{UNAVAILABLE}:{reason}"
    snapshots = SlotSnapshots(FakeServer(tmp_path), capabilities)
    assert snapshots.save(0, fingerprint(), seq=4)["status"] == UNAVAILABLE
    assert snapshots.restore(0, fingerprint(), tmp_path / "x.json")["cache_restored"] is False
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("tidemark-probe-")]


def test_a_supported_server_saves_mirrors_and_restores_only_a_matching_snapshot(tmp_path):
    save_dir, drive = tmp_path / "slots", tmp_path / "drive"
    save_dir.mkdir()
    server = FakeServer(save_dir)
    capabilities = probe_slot_capabilities(server, CASES["help"]["with_slot_flags"], build="b5401", slot_save_path=save_dir)
    assert capabilities.supported and capabilities.slots_endpoint and capabilities.as_dict()["supported"]
    assert not list(save_dir.glob("tidemark-probe-*"))  # the probe file is removed
    snapshots = SlotSnapshots(server, capabilities, drive_dir=drive, clock=lambda: "2026-03-20T10:00:00Z")
    saved = snapshots.save(1, fingerprint(), seq=17)
    assert saved["status"] == "saved" and saved["bytes"] == 4096 and saved["n_saved"] == 812
    assert (drive / saved["name"]).exists() and (drive / Path(saved["manifest_path"]).name).exists()
    restored = snapshots.restore(1, fingerprint(), saved["manifest_path"])
    assert restored["status"] == "restored" and restored["n_restored"] == 812
    assert restored["cache_restored"] is False  # a restore is not a cache hit until timings show one
    for field, value in (("model_sha256", "b" * 64), ("cache_type_k", "f16"), ("slot_context", 32768),
                         ("prompt_sha256", "q" * 64), ("epoch", 1), ("template_sha256", None), ("build", "b8233")):
        discarded = snapshots.restore(1, fingerprint(**{field: value}), saved["manifest_path"])
        assert discarded == {"status": "discarded", "reason": f"fingerprint_mismatch:{field}", "cache_restored": False}


def test_the_probe_fills_its_slot_before_the_round_trip(tmp_path):
    """An empty slot is filled by a one-token completion first (it stops at its limit), so a build that refuses to
    save or restore an empty slot is not reported as unsupported; a client without ``complete`` is probed as is."""
    from toolsmith.backends.llama_cpp import CompletionTruncatedError

    class Completing(FakeServer):
        def complete(self, prompt, **options):
            self.calls.append(("complete", options.get("id_slot"), options.get("max_tokens")))
            raise CompletionTruncatedError({"content": "O", "stop_type": "limit"})

    server = Completing(tmp_path)
    capabilities = probe_slot_capabilities(server, CASES["help"]["with_slot_flags"], build="b5401", slot_save_path=tmp_path,
                                           probe_slot=1)
    assert capabilities.supported and capabilities.detail["primed"] is True
    assert [call[0] for call in server.calls] == ["slots", "complete", "save", "restore"] and server.calls[1] == ("complete", 1, 1)
    plain = probe_slot_capabilities(FakeServer(tmp_path), CASES["help"]["with_slot_flags"], build="b5401",
                                    slot_save_path=tmp_path)
    assert plain.supported and plain.detail["primed"] is False


def test_partial_altered_or_missing_files_are_discarded_and_drive_copies_come_back_locally(tmp_path):
    save_dir, drive = tmp_path / "slots", tmp_path / "drive"
    save_dir.mkdir()
    server = FakeServer(save_dir)
    capabilities = probe_slot_capabilities(server, CASES["help"]["with_slot_flags"], build="b5401", slot_save_path=save_dir)
    snapshots = SlotSnapshots(server, capabilities, drive_dir=drive)
    saved = snapshots.save(0, fingerprint(), seq=9)
    local = save_dir / saved["name"]
    local.unlink()
    assert snapshots.restore(0, fingerprint(), saved["manifest_path"])["status"] == "restored"  # copied back from Drive
    local.write_bytes(local.read_bytes()[:-10])
    assert snapshots.restore(0, fingerprint(), saved["manifest_path"])["reason"] == "partial_or_altered_file"
    local.write_bytes(b"X" * 4096)
    assert snapshots.restore(0, fingerprint(), saved["manifest_path"])["reason"] == "partial_or_altered_file"
    short = SlotSnapshots(FakeServer(save_dir, written_delta=5), capabilities)
    assert short.save(0, fingerprint(), seq=10)["status"] == "save_failed"
    empty = SlotSnapshots(FakeServer(save_dir, restored=0), capabilities, drive_dir=drive)
    fresh = empty.save(0, fingerprint(), seq=11)
    assert empty.restore(0, fingerprint(), fresh["manifest_path"])["reason"] == "the server restored no tokens"
    (tmp_path / "bad.json").write_text("{not json")
    assert snapshots.restore(0, fingerprint(), tmp_path / "bad.json")["status"] == "discarded"


def test_pruning_waits_for_durable_logical_checkpoints(tmp_path):
    save_dir = tmp_path / "slots"
    save_dir.mkdir()
    server = FakeServer(save_dir)
    capabilities = probe_slot_capabilities(server, CASES["help"]["with_slot_flags"], build="b5401", slot_save_path=save_dir)
    snapshots = SlotSnapshots(server, capabilities, drive_dir=tmp_path / "drive")
    old = snapshots.save(0, fingerprint(), seq=1)
    new = snapshots.save(0, fingerprint(prompt_sha256="n" * 64), seq=2)
    assert snapshots.prune([new["name"]], durable=False) == []
    removed = snapshots.prune([new["name"]], durable=True)
    assert sorted(removed) == sorted([f"slots/{old['name']}", f"drive/{old['name']}"])
    assert (save_dir / new["name"]).exists() and not (save_dir / old["name"]).exists()


def test_only_a_measured_saving_is_a_warm_resume():
    assert measure_restore(restored_evaluated=40, cold_evaluated=800, rendered=812)["warm"] is True
    assert measure_restore(restored_evaluated=790, cold_evaluated=800, rendered=812)["warm"] is False
    assert measure_restore(restored_evaluated=None, cold_evaluated=800, rendered=812)["warm"] is None


def test_the_client_sends_cache_prompt_and_calls_slot_endpoints():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, dict(request.url.params), request.content))
        if request.url.path == "/slots":
            return httpx.Response(200, json=CASES["slots"])
        if request.url.path.startswith("/slots/"):
            return httpx.Response(200, json=CASES["save"])
        return httpx.Response(200, json={"content": "ok", "stop": True, "truncated": False})

    client = LlamaCppClient("http://server", "key", transport=httpx.MockTransport(handler), cache_prompt=True)
    client.complete("hi", max_tokens=4, id_slot=1)
    client.complete("hi", max_tokens=4, cache_prompt=False)
    assert json.loads(seen[0][3])["cache_prompt"] is True and json.loads(seen[0][3])["id_slot"] == 1
    assert json.loads(seen[1][3])["cache_prompt"] is False
    plain = LlamaCppClient("http://server", "key", transport=httpx.MockTransport(handler))
    plain.complete("hi", max_tokens=4)
    assert "cache_prompt" not in json.loads(seen[2][3])  # unset means not sent: the legacy payload
    assert client.slots() == CASES["slots"]
    client.slot_action(0, "save", "ep-1.bin")
    client.slot_action(0, "erase")
    assert seen[-2][:3] == ("POST", "/slots/0", {"action": "save"}) and json.loads(seen[-2][3]) == {"filename": "ep-1.bin"}
    assert seen[-1][:3] == ("POST", "/slots/0", {"action": "erase"})
    for bad in (("../x", "save"), ("x/y.bin", "restore"), (".hidden", "save")):
        with pytest.raises(ValueError):
            client.slot_action(0, bad[1], bad[0])
    with pytest.raises(ValueError):
        client.slot_action(-1, "erase")
    with pytest.raises(ValueError):
        client.slot_action(0, "delete")
    with pytest.raises(ValueError):
        LlamaCppClient("http://server", "key", cache_prompt="yes")
