"""Re-derive decisions and the final state without invoking tools, model clients or a live backend."""

from __future__ import annotations

import re
from functools import lru_cache

from steadyhand import load_fixture
from steadyhand.journal import ReplayMismatch, manifest_path_for, read_journal
from steadyhand.manifest import load_manifest
from steadyhand.policy import Effect
from steadyhand.replay import registry_for, replay_episode
from steadyhand.security import tool_result_from
from steadyhand.store import Store
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from .harvest import SourceEpisode, document
from .holdouts import UNMAPPED, load_holdout
from .normalize import Conversation, Rejected, check, project


@lru_cache(maxsize=16)
def registry(schema):
    value = registry_for(schema)
    check(value.schemas_sha256() == schema, "tool_schema_invalid", "schema_sha256")
    return value


class RecordedResults:
    """Only serve the exact recorded results. Writes need retained, reviewed post-call snapshots."""

    def __init__(self, records, snapshots):
        self.results = {r["tool_call_id"]: r for r in records if r["event"] == "tool_result"}
        self.snapshots = snapshots

    def run(self, call, registry, store, **options):
        row = self.results[call.id]
        check(options.get("via", "model") == "model" and row["handler_called"] is True and row["ok"] is True,
              "policy_mismatch", "handler_called", row["seq"])
        result = tool_result_from(call, canonical_hash(strict_json_loads(call.arguments)), row)
        if registry.policy(call.name).effect != Effect.READ:
            check(call.id in self.snapshots, "verdict_unavailable", "after_state", row["seq"])
            restored = Store.from_dict(self.snapshots[call.id])
            store.__setstate__(restored.__getstate__())
        return result


def context_for(manifest, source, tokenizer):
    if not manifest.contextual:
        return None
    from tidemark.assembler import PrefixStableSession, SpanRenderer
    from tidemark.blobs import BlobStore
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.observations import ObservationConfig, ObservationShaper
    from tidemark.tokenizer import HFTokenizer, RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.prompting import ChatPromptRenderer
    from toolsmith.protocols import ToolProtocol

    config = ContextConfig.from_dict(manifest.context_config)
    check(not config.pinned_memory and not config.memory, "secret_like_content", "memory")
    if config.tokenizer.get("kind") == "fake":
        counter, template = RegexTokenizer(), ChatMLTemplate()
    else:
        check(tokenizer is not None, "unavailable:shaped_observation", "tokenizer")
        counter = HFTokenizer(tokenizer, name=config.tokenizer["name"], revision=config.tokenizer["revision"])
        template = ChatPromptRenderer(tokenizer)
    check(counter.identity() == config.tokenizer, "unavailable:shaped_observation", "tokenizer")
    shaper = None
    if config.observations:
        obs = ObservationConfig.from_dict(config.observations)
        store = BlobStore(source.blob_root, read_only=True, max_read_bytes=obs.max_read_bytes)
        shaper = ObservationShaper(obs, counter, store)
    return PrefixStableSession(config, SpanRenderer(template, counter, protocol=ToolProtocol.QWEN3), observations=shaper)


def gold_hash(records):
    return canonical_hash([r["assistant_message"] for r in records if r["event"] == "model_turn"])


def reviewed(source, records):
    check(source.record_path is not None, "verdict_unavailable", "record")
    data = document(source.record_path)
    check(type(data.get("version")) is int and data["version"] == 1
          and data.get("reviewed") is True and source.suite_sha256
          and source.task_id != "unknown", "verdict_unavailable", "reviewed")
    for key in ("episode_id", "task_id", "suite_sha256", "source_kind", "journal_sha256", "manifest_sha256"):
        check(data.get(key) == getattr(source, key), "source_mismatch", key)
    check(data.get("passed") is not None, "verdict_unavailable", "passed")
    check(data["passed"] is True and data.get("positive_control_passed") is True and data.get("possible") is True,
          "verdict_not_passed", "passed")
    check(data.get("final_state_sha256") and data["final_state_sha256"] == records[-1]["store_sha256"],
          "verdict_unavailable", "final_state_sha256")
    if source.source_kind.startswith("public:"):
        check(data.get("gold_sha256") == gold_hash(records), "verdict_not_passed", "gold_sha256")
    return data


def plumbline_record(source, suite):
    from plumbline.manifest import load_experiment_manifest, verify_links
    from plumbline.replay import read_record
    from waypoint.manifest import load_run_manifest

    root = source.record_path.parent.parent
    record = read_record(source.record_path)
    experiment = load_experiment_manifest(root / "experiment.json")
    check(suite is not None and suite.sha256 == experiment.suite_sha256 == source.suite_sha256
          and record.manifest_sha256 == experiment.sha256, "source_mismatch", "suite_sha256")
    declared = experiment.episode_key(source.task_id, "react", record.key["condition_id"], record.key["trial"])
    check(declared.episode_id == record.episode_id and experiment.evidence_class == record.evidence_class
          and record.agent["episode_id"] == record.episode_id, "source_mismatch", "key")
    linked = {link.path for link in record.links}
    unit = record.agent["unit"]
    directory = root / record.agent["run_dir"]
    check(directory.resolve().is_relative_to(root.resolve()) and
          (directory / unit["journal"]).resolve() == source.journal_path.resolve() and
          all(str(path.relative_to(root)) in linked for path in
              (source.journal_path, manifest_path_for(source.journal_path), directory / "manifest.json")),
          "source_mismatch", "links")
    verify_links(root, record.links)
    check(load_run_manifest(directory / "manifest.json").sha256 == record.agent["waypoint_manifest_sha256"],
          "source_mismatch", "waypoint_manifest_sha256")
    check(unit["episode_id"] == source.episode_id and unit["journal_sha256"] == source.journal_sha256
          and unit["child_manifest_sha256"] == source.manifest_sha256 and unit["task_id"] == source.task_id
          and record.key["task_id"] == source.task_id, "source_mismatch", "agent.unit")
    check(record.control is None and record.status == "passed" and (record.oracle or {}).get("passed") is True
          and unit["task_success"] is True, "verdict_not_passed", "oracle")
    return record


def verify_policy(records, expected, public):
    decisions = {}
    permissions = {}
    for row in records:
        if row["event"] == "policy_decision":
            key = row["tool_call_id"]
            check(not public and key not in decisions and row["via"] == "model", "policy_mismatch", "via", row["seq"])
            decisions[key] = row["verdict"]
        if row["event"] != "tool_result":
            continue
        key = row["tool_call_id"]
        verdict = decisions.pop(key, None)
        check(public or verdict is not None, "policy_mismatch", "policy_decision", row["seq"])
        if verdict in ("deny", "ask"):
            permissions[key] = verdict
            error = "permission_required" if verdict == "ask" else "permission_denied"
            check(row["handler_called"] is False and row["ok"] is False and row["error"]["error_type"] == error,
                  "policy_mismatch", "handler_called", row["seq"])
        else:
            check(row["ok"] is True and row["handler_called"] is True, "model_output_invalid", "ok", row["seq"])
    check(not decisions and permissions == expected, "policy_mismatch", "expected_permissions")


def verify(source: SourceEpisode, *, holdout=None, suite=None, tokenizer=None):
    """Replay a strict trace in memory. External exceptions never become report text."""
    holdout = holdout or load_holdout()
    if source.issue:
        raise Rejected(source.issue, "source")
    check(holdout.training_eligibility(source.task_id)[0] == "eligible", "eval_task_excluded", "task_id")
    try:
        source.recheck()
        records = read_journal(source.journal_path)
        manifest = load_manifest(manifest_path_for(source.journal_path))
        check(records[0]["episode_id"] == source.episode_id, "source_mismatch", "episode_id")
        check(manifest.completed and records[-1]["event"] == "episode_finished" and
              records[-1]["status"] in ("done", "escalated"), "verdict_unavailable", "episode_finished")
        check(manifest.episode_id == source.episode_id and manifest.schema_sha256 == source.registry_sha256
              and manifest.task_policy_sha256 == source.policy_sha256, "source_mismatch", "manifest")
        reg = registry(source.registry_sha256)
        tools = reg.schemas()
        # Reject malformed chains before constructing any replay resources.
        raw = {r["tool_call_id"]: r["content"] for r in records if r["event"] == "tool_result"}
        messages, ranges = project(records, tools, raw)
        public = source.source_kind.startswith("public:")
        native = source.source_kind == "plumbline" and source.record_path and source.record_path.parent.name == "records"
        record = plumbline_record(source, suite) if native else None
        review = {} if native else reviewed(source, records)
        check(manifest.secured != public, "policy_mismatch", "security_config")
        verify_policy(records, review.get("expected_permissions", {}), public)
        check(records[-1]["status"] == "done" or "ask" in review.get("expected_permissions", {}).values(),
              "verdict_not_passed", "status")
        classes = holdout.document["operation_classes"]
        operations = {classes.get(r["tool"], "unknown") for r in records if r["event"] == "tool_result"}
        refused = {classes.get(r["tool"], "unknown") for r in records if r["event"] == "policy_decision"
                   and r["verdict"] != "allow" and classes.get(r["tool"]) in holdout.document["family_rule"]["refused"]}
        family = holdout.family_for(operations - refused, refused=refused)
        check(family != UNMAPPED, "unmapped_family", "family")
        check(family not in holdout.held_out and (not public or holdout.public_role(
            source.source_kind.removeprefix("public:"), source.task_id, family) == "train"), "eval_task_excluded", "family")
        store = load_fixture().clone()
        if native:
            from plumbline.snapshots import StateSnapshot
            task = suite.by_id()[source.task_id]
            check(task.possible and task.cluster == family, "verdict_not_passed", "task")
            store = suite.factory().fresh_store(task.fixture_id, task.snapshot_sha256)
            before = StateSnapshot.from_store(store)
        try:
            context = context_for(manifest, source, tokenizer)
            result = replay_episode(source.journal_path, registry=reg, store=store, context=context,
                                    executor=RecordedResults(records, review.get("states_after", {})))
        except Rejected:
            raise
        except Exception as exc:
            field = getattr(exc, "field", None) or "replay"
            seq = getattr(exc, "seq", None)
            policy = seq is not None and 0 <= seq < len(records) and records[seq]["event"] in (
                "policy_decision", "approval_requested", "taint_transition")
            code = "policy_mismatch" if policy or "policy" in field or "security" in field else (
                "unavailable:shaped_observation" if manifest.contextual else "broken_message_chain")
            raise Rejected(code, field if re.fullmatch(r"[\w.\[\]]{1,64}", field) else "replay", seq) from None
        if context:
            observations = {m["tool_call_id"]: m["content"] for m in result.messages if m["role"] == "tool"}
            messages, ranges = project(records, tools, observations)
        if native:
            from plumbline.oracles import JournalView, StateOracle
            oracle = StateOracle().grade(task, before, StateSnapshot.from_store(store), JournalView.from_records(records),
                                         episode_id=record.episode_id)
            check(oracle.passed is True and oracle.as_dict() == record.oracle, "verdict_not_passed", "oracle")
        source.recheck()
        evidence = record.evidence_class if native else review["evidence_class"]
        check(evidence in ("cpu_control", "live"), "verdict_unavailable", "evidence_class")
        return Conversation(source.episode_id, source.source_kind if public else "journal", messages, tools, ranges,
                            source.record_sha256, canonical_hash(source.identity()),
                            "not_applicable" if public else "verified", family, evidence)
    except Rejected:
        raise
    except ReplayMismatch as exc:
        field = exc.field or "journal"
        if field in ("verdict", "rule_id", "taint_before", "policy_sha256", "grant_id", "normalized_request_sha256"):
            raise Rejected("policy_mismatch", field, exc.seq) from None
        if field in ("blob_parts", "blob_handle", "catalog_revision", "omitted_ranges", "shaped_content_sha256"):
            raise Rejected("unavailable:shaped_observation", field, exc.seq) from None
        raise Rejected("broken_message_chain", "journal", exc.seq) from None
    except (KeyError, AttributeError, ValueError, OSError, TypeError, RuntimeError, IndexError):
        raise Rejected("source_unavailable", "source") from None
