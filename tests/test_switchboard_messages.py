"""Switchboard part 1 unit tests: identities, envelopes and their bounds, idempotent ids, mailboxes, and the agent
table's transition table."""

import pytest

from switchboard.agents import AgentBudget, AgentTable, BlockedOn
from switchboard.mailbox import (
    ACCEPTED,
    CONFLICT,
    DUPLICATE,
    FULL,
    OVERSIZED,
    Entry,
    Mailbox,
    MailboxBounds,
    PostOffice,
)
from switchboard.messages import (
    ENVELOPE_FIELDS,
    MAX_PAYLOAD_BYTES,
    MessageEnvelope,
    MessageError,
    ack_for,
    build_message,
    check_payload,
)
from switchboard.types import (
    TERMINAL_STATES,
    TRANSITIONS,
    ActorState,
    Lane,
    SwitchboardError,
    TeamEpisodeKey,
    TeamOutcome,
    TransitionError,
    Unsupported,
    check_transition,
    denominator,
    lane_for,
)

TEAM = "team_" + "a" * 24
SHA = "b" * 64


def message(sender="w1", recipient="w2", kind="brief", payload=None, seq=0, **options):
    return build_message(TEAM, sender, recipient, kind, payload if payload is not None else {"x": 1}, sender_seq=seq,
                         **options)


def test_the_envelope_has_exactly_the_contract_fields_and_a_derived_idempotent_id():
    first = message(seq=3)
    assert tuple(first.as_dict()) == ENVELOPE_FIELDS == (
        "version", "message_id", "team_id", "sender", "recipient", "kind", "correlation_id", "causation_id",
        "parent_message_id", "attempt", "sender_seq", "ledger_version", "trust", "payload", "payload_sha256")
    retry = message(seq=3)
    assert retry.message_id == first.message_id and retry.sha256 == first.sha256  # a transport retry is the same message
    assert message(seq=4).message_id != first.message_id
    assert message(seq=3, payload={"x": 2}).message_id != first.message_id
    assert message(seq=3, kind="question").message_id != first.message_id
    assert message(seq=3, attempt=1).message_id != first.message_id
    assert MessageEnvelope.from_dict(first.as_dict()) == first


def test_tampered_envelopes_fail_at_the_exact_field():
    good = message().as_dict()
    for field, value in (("message_id", "msg_" + "0" * 32), ("payload_sha256", SHA), ("version", 2),
                         ("team_id", "team_short"), ("kind", "gossip"), ("trust", "maybe"), ("attempt", -1),
                         ("correlation_id", "bad id with spaces"), ("causation_id", "not-a-message")):
        with pytest.raises(SwitchboardError) as error:
            MessageEnvelope.from_dict({**good, field: value})
        assert error.value.field == field
    with pytest.raises(MessageError, match="exactly the fields"):
        MessageEnvelope.from_dict({**good, "extra": 1})
    with pytest.raises(MessageError, match="messages itself"):
        message(sender="w1", recipient="w1")
    with pytest.raises(MessageError, match="only an ack"):
        message(recipient="kernel")


def test_payload_caps_cannot_be_bypassed():
    big = {"blob": "x" * (MAX_PAYLOAD_BYTES + 1)}
    with pytest.raises(MessageError, match="cap"):
        message(payload=big)
    with pytest.raises(MessageError, match="payload cap"):
        message(payload={"x": 1}, payload_limit=MAX_PAYLOAD_BYTES + 1)
    with pytest.raises(MessageError, match="cap is 8"):
        message(payload={"x": "123456789"}, payload_limit=8)
    smuggled = {**message().as_dict(), "payload": big}
    with pytest.raises(MessageError):
        MessageEnvelope.from_dict(smuggled)  # re-validated on every construction, not only by build_message
    deep = {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": {"i": 1}}}}}}}}}
    with pytest.raises(MessageError, match="deeper"):
        check_payload(deep)
    with pytest.raises(MessageError, match="JSON object"):
        check_payload(["not", "an", "object"])
    with pytest.raises(MessageError, match="canonical JSON"):
        message(payload={"x": float("nan")})


def test_secrets_prompts_and_reasoning_never_enter_a_message():
    for payload in ({"prompt": "hi"}, {"nested": {"reasoning_content": "..."}}, {"headers": {}}, {"api_key": "x"},
                    {"env": {}}, {"messages": []}):
        with pytest.raises(MessageError, match="forbidden key"):
            message(payload=payload)
    for value in ("hf_" + "A" * 24, "token=abcdef123456", "Authorization: Bearer xyz", "sk-" + "a" * 20):
        with pytest.raises(MessageError, match="secret"):
            message(payload={"note": value})


def test_control_payloads_are_closed_and_acks_name_the_accepted_message_hash():
    with pytest.raises(MessageError, match="cancel payload"):
        message(kind="cancel", payload={"reason": "stop", "extra": 1})
    with pytest.raises(MessageError, match="failure code"):
        message(kind="failure", payload={"agent_id": "w1", "code": "made_up", "reason": None})
    assert message(kind="failure", payload={"agent_id": "w1", "code": "timeout", "reason": None}).lane is Lane.CONTROL
    original = message()
    ack = ack_for(original, sender_seq=0)
    assert ack.kind == "ack" and ack.sender == original.recipient and ack.recipient == original.sender
    assert ack.payload == {"acked_message_id": original.message_id, "acked_sha256": original.sha256,
                           "disposition": "handled"}
    assert ack.causation_id == original.message_id and ack.trust == "trusted" and ack.lane is Lane.ACK
    with pytest.raises(MessageError, match="causation_id"):
        build_message(TEAM, "w2", "w1", "ack", dict(ack.payload), sender_seq=1, trust="trusted")
    with pytest.raises(MessageError, match="trusted"):
        build_message(TEAM, "w2", "w1", "ack", dict(ack.payload), sender_seq=1, causation_id=original.message_id)
    assert {lane_for(kind) for kind in ("brief", "result", "question", "decision_proposed", "decision_committed")} == {
        Lane.ORDINARY}


def test_every_documented_transition_is_allowed_and_nothing_else():
    states = list(ActorState)
    for current in states:
        for target in states:
            if target in TRANSITIONS[current]:
                assert check_transition(current, target) is target
            else:
                with pytest.raises(TransitionError):
                    check_transition(current, target)
    assert all(not TRANSITIONS[state] for state in TERMINAL_STATES)


def test_the_agent_table_enforces_parents_roots_records_and_blocks():
    table = AgentTable()
    table.register("lead", role="lead", parent_id=None, manifest_sha256=SHA, budget=AgentBudget())
    with pytest.raises(SwitchboardError, match="exactly one root"):
        table.register("other", role="lead", parent_id=None, manifest_sha256=SHA, budget=AgentBudget())
    with pytest.raises(SwitchboardError, match="not registered"):
        table.register("w1", role="worker", parent_id="ghost", manifest_sha256=SHA, budget=AgentBudget())
    with pytest.raises(SwitchboardError, match="already registered"):
        table.register("lead", role="lead", parent_id=None, manifest_sha256=SHA, budget=AgentBudget())
    with pytest.raises(SwitchboardError):
        table.register("kernel", role="worker", parent_id="lead", manifest_sha256=SHA, budget=AgentBudget())
    table.register("w1", role="worker", parent_id="lead", manifest_sha256=SHA, budget=AgentBudget())
    record = table.get("w1")
    assert set(record.as_dict()) == {"agent_id", "role", "parent_id", "state", "attempt", "manifest_sha256",
                                     "mailbox_id", "budget", "blocked_on", "terminal_failure"}
    table.transition("w1", ActorState.WAITING, blocked_on=BlockedOn("dependency", ("lead",)))
    with pytest.raises(SwitchboardError, match="only a waiting agent"):
        table.transition("w1", ActorState.RUNNABLE, blocked_on=BlockedOn("dependency", ("lead",)))
    with pytest.raises(SwitchboardError, match="names its failure code"):
        table.transition("w1", ActorState.FAILED)
    table.transition("w1", ActorState.FAILED, terminal_failure="timeout")
    with pytest.raises(TransitionError):
        table.transition("w1", ActorState.RUNNABLE)
    with pytest.raises(SwitchboardError, match="terminal"):
        table.register("w2", role="worker", parent_id="w1", manifest_sha256=SHA, budget=AgentBudget())
    with pytest.raises(SwitchboardError, match="mailbox block"):
        BlockedOn("mailbox", ("w1",))
    with pytest.raises(SwitchboardError):
        BlockedOn("mood", ("w1",))
    assert AgentTable.restore(table.snapshot()).snapshot() == table.snapshot()


def test_mailboxes_enforce_count_and_byte_bounds_before_enqueue_and_keep_control_separate():
    one = message(recipient="w2")
    bounds = MailboxBounds(max_messages=2, max_bytes=one.size * 2, control_messages=1, control_bytes=4096)
    office = PostOffice(bounds, ["w1", "w2"])
    assert office.offer(message(seq=0), step=0).status == ACCEPTED
    assert office.offer(message(seq=1), step=0).status == ACCEPTED
    assert office.offer(message(seq=2), step=0).status == FULL  # count bound, checked before acceptance
    assert len(office.mailboxes["w2"]) == 2 and office.pending and message(seq=2).message_id not in office.accepted
    failure = message(kind="failure", seq=9, payload={"agent_id": "w1", "code": "failure", "reason": None})
    assert office.offer(failure, step=0).status == ACCEPTED  # a full ordinary lane never blocks control
    second_failure = message(kind="failure", seq=10, payload={"agent_id": "w1", "code": "timeout", "reason": None})
    assert office.offer(second_failure, step=0).status == FULL  # the control lane is bounded too
    cancel = message(sender="w1", kind="cancel", seq=11, payload={"reason": "stop"})
    assert office.offer(cancel, step=0).status == ACCEPTED  # one reserved place for a single queued cancel
    assert office.offer(message(sender="w1", kind="cancel", seq=12, payload={"reason": "again"}), step=0).status == FULL
    head = office.mailboxes["w2"].head()
    assert head.envelope.kind == "cancel"  # a queued cancel is delivered first
    entry, overtakes = office.deliver("w2", step=1)
    assert entry.envelope.message_id == cancel.message_id and overtakes == 3
    byte_bound = PostOffice(MailboxBounds(max_messages=10, max_bytes=one.size + 10, control_messages=1,
                                          control_bytes=1024), ["w1", "w2"])
    assert byte_bound.offer(message(seq=0), step=0).status == ACCEPTED
    assert byte_bound.offer(message(seq=1), step=0).status == FULL  # byte bound
    huge = message(seq=5, payload={"blob": "y" * 4000})
    assert byte_bound.offer(huge, step=0).status == OVERSIZED  # can never fit: refused, never queued forever


def test_acceptance_is_idempotent_and_conflicts_are_refused():
    office = PostOffice(MailboxBounds(), ["w1", "w2", "w3"])
    first = message(seq=0)
    assert office.offer(first, step=0).status == ACCEPTED
    retry = office.offer(message(seq=0), step=0)
    assert retry.status == DUPLICATE and retry.original_enqueue_seq == 0 and len(office.mailboxes["w2"]) == 1
    same_id_other_recipient = message(seq=0, recipient="w3")
    assert same_id_other_recipient.message_id == first.message_id
    assert office.offer(same_id_other_recipient, step=0).status == CONFLICT
    entry, _ = office.deliver("w2", step=1)
    assert office.pending[first.message_id] == "delivered"
    office.acknowledge(first.message_id)
    assert not office.pending
    with pytest.raises(SwitchboardError):
        office.acknowledge(first.message_id)
    assert office.offer(message(seq=0), step=2).status == DUPLICATE  # never delivered to the actor again
    restored = PostOffice.restore(MailboxBounds(), office.snapshot())
    assert restored.accepted == office.accepted and restored.duplicates == office.duplicates


def test_mailbox_restore_refuses_misfiled_or_unaccepted_messages():
    office = PostOffice(MailboxBounds(), ["w1", "w2"])
    office.offer(message(seq=0), step=0)
    snapshot = office.snapshot()
    snapshot["pending"] = {}
    with pytest.raises(SwitchboardError, match="pending"):
        PostOffice.restore(MailboxBounds(), snapshot)
    box = Mailbox("w1", MailboxBounds())
    with pytest.raises(SwitchboardError, match="sits in"):
        Mailbox.restore("w1", MailboxBounds(), {"control": [], "ordinary": [Entry(message(), 0, 0).as_dict()],
                                                 "peaks": {"messages": 0, "bytes": 0, "control": 0}})
    assert len(box) == 0


def test_the_episode_key_admits_only_kernel_control_and_outcomes_keep_exclusions_out_of_denominators():
    key = TeamEpisodeKey(SHA, "kernel_flow", "kernel_control", 0, 0, SHA, SHA)
    assert key.team_id.startswith("team_") and len(key.team_id) == 29
    assert TeamEpisodeKey.from_dict(key.as_dict()) == key
    assert TeamEpisodeKey(SHA, "kernel_flow", "orchestrator", 0, 0, SHA, SHA).topology == "orchestrator"
    for topology in ("sas", "sas_roles", "pipeline", "ensemble"):
        with pytest.raises(Unsupported, match="not enabled"):
            TeamEpisodeKey(SHA, "kernel_flow", topology, 0, 0, SHA, SHA)
    with pytest.raises(SwitchboardError, match="unknown topology"):
        TeamEpisodeKey(SHA, "kernel_flow", "react", 0, 0, SHA, SHA)
    rows = [{"team_id": "a", "outcome": "success"}, {"team_id": "b", "outcome": "deadlock"},
            {"team_id": "c", "outcome": "timeout"}, {"team_id": "d", "outcome": "infrastructure", "reason": "oom"},
            {"team_id": "e", "outcome": "did_not_fit", "reason": "one slot"}, {"team_id": "f", "outcome": "cancelled"}]
    split = denominator(rows)
    assert split["denominator"] == 3 and split["successes"] == 1 and split["failures"] == 2
    assert [item["id"] for item in split["excluded"]] == ["d", "e", "f"]
    assert split["excluded"][0]["reason"] == "oom"
    assert len(TeamOutcome) == 13
