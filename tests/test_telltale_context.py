"""W3C context and semantic conventions: strict traceparent/tracestate, the propagation allowlist, derived span ids,
fan-in links, the canonical OTel propagator adapter, every span category, attribute bounds, and the content default."""

from __future__ import annotations

import pytest

from telltale import semconv
from telltale.context import (
    MAX_TRACESTATE_MEMBERS,
    ContextError,
    SpanContext,
    W3CPropagator,
    derive_span_id,
    extract,
    fan_in_links,
    format_tracestate,
    inject,
    new_trace_id,
    otel_available,
    outbound_headers,
    parse_traceparent,
    parse_tracestate,
)

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
SPAN = "00f067aa0ba902b7"
GOOD = f"00-{TRACE}-{SPAN}-01"


def test_a_valid_traceparent_round_trips():
    context = parse_traceparent(GOOD)
    assert (context.trace_id, context.span_id, context.trace_flags, context.remote) == (TRACE, SPAN, "01", True)
    assert context.sampled and context.traceparent() == GOOD
    assert parse_traceparent(f"00-{TRACE}-{SPAN}-00").sampled is False
    assert context.correlation() == {"trace_id": TRACE, "span_id": SPAN}


@pytest.mark.parametrize("value", [
    f"00-{TRACE.upper()}-{SPAN}-01",       # upper-case hex
    f"00-{'0' * 32}-{SPAN}-01",            # zero trace id
    f"00-{TRACE}-{'0' * 16}-01",           # zero parent id
    f"01-{TRACE}-{SPAN}-01",               # unknown version
    f"ff-{TRACE}-{SPAN}-01",
    f"00-{TRACE}-{SPAN}-02",               # unknown flags
    f"00-{TRACE}-{SPAN}-01-extra",         # extra field
    f"00-{TRACE[:-1]}-{SPAN}-01",          # short trace id
    f"00-{TRACE}-{SPAN}",                  # missing flags
    f" {GOOD}",
    "",
    None,
    42,
])
def test_invalid_traceparents_are_refused_never_repaired(value):
    with pytest.raises(ContextError):
        parse_traceparent(value)


def test_tracestate_bounds_keys_values_and_duplicates():
    assert parse_tracestate(None) == () and parse_tracestate("") == ()
    assert parse_tracestate("rojo=00f067aa0ba902b7,congo=t61rcWkgMzE") == (
        ("rojo", "00f067aa0ba902b7"), ("congo", "t61rcWkgMzE"))
    assert parse_tracestate("tenant@vendor=value") == (("tenant@vendor", "value"),)
    assert format_tracestate((("a", "1"), ("b", "2"))) == "a=1,b=2" and format_tracestate(()) is None
    for bad in ("novalue", "Upper=1", "a=1,a=2", "a=x,y", "a=bad\x01char", "a=has=equals", "1bad@=x",
                ",".join(f"k{i}=v" for i in range(MAX_TRACESTATE_MEMBERS + 1)), "a=" + "x" * 600):
        with pytest.raises(ContextError):
            parse_tracestate(bad)


def test_inject_and_extract_carry_only_the_two_w3c_headers():
    context = SpanContext(TRACE, SPAN, "01", (("telltale", "x1"),))
    headers = inject(context)
    assert headers == {"traceparent": GOOD, "tracestate": "telltale=x1"}
    assert inject(None) == {}
    assert extract({"TraceParent": GOOD, "TRACESTATE": "telltale=x1", "Authorization": "Bearer k"}) == SpanContext(
        TRACE, SPAN, "01", (("telltale", "x1"),), remote=True)
    assert extract({}) is None and extract(None) is None and extract({"other": "x"}) is None
    with pytest.raises(ContextError):
        extract({"traceparent": "garbage"})
    assert extract({"traceparent": "garbage"}, strict=False) is None
    assert extract({"traceparent": GOOD, "tracestate": "bad"}, strict=False) is None


def test_outbound_headers_are_allowlisted_and_validated():
    assert outbound_headers(None) is None
    assert outbound_headers({"traceparent": GOOD}) == {"traceparent": GOOD}
    for bad in ({"traceparent": GOOD, "authorization": "Bearer x"}, {"tracestate": "a=1"}, {"traceparent": "x"},
                {"traceparent": GOOD, "tracestate": "A=1"}, ["traceparent"]):
        with pytest.raises(ContextError):
            outbound_headers(bad)


def test_span_ids_are_derived_from_trace_parent_and_key_and_never_zero():
    a = derive_span_id(TRACE, None, "invoke_agent")
    assert a == derive_span_id(TRACE, None, "invoke_agent") and len(a) == 16 and a != "0" * 16
    assert derive_span_id(TRACE, a, "chat:step=0") != derive_span_id(TRACE, a, "chat:step=1")
    assert derive_span_id(TRACE, a, "x") != derive_span_id(TRACE, SPAN, "x")
    assert derive_span_id(new_trace_id(), None, "invoke_agent") != a
    for bad in ((TRACE, None, ""), (TRACE, None, "has space"), ("0" * 32, None, "x"), (TRACE, "0" * 16, "x")):
        with pytest.raises(ContextError):
            derive_span_id(*bad)
    trace = new_trace_id()
    assert len(trace) == 32 and trace != "0" * 32 and int(trace, 16) >= 0


def test_fan_in_links_are_unique_ordered_and_bounded():
    a, b = SpanContext(TRACE, SPAN), SpanContext(TRACE, "1" * 16)
    links = fan_in_links([a, None, b, a])
    assert [link.context for link in links] == [a, b]
    assert len(fan_in_links([SpanContext(TRACE, f"{i + 1:016x}") for i in range(40)], limit=32)) == 32
    assert links[0].as_dict() == {"trace_id": TRACE, "span_id": SPAN, "attributes": {}}


def test_the_builtin_propagator_matches_the_strict_codec():
    builtin = W3CPropagator(prefer_otel=False)
    context = SpanContext(TRACE, SPAN, "01", (("telltale", "x1"),))
    assert builtin.engine == "builtin" and builtin.inject(context) == inject(context)
    assert builtin.extract(inject(context)) == extract(inject(context))


@pytest.mark.skipif(not otel_available(), reason="opentelemetry-api is not installed in this environment")
def test_the_canonical_otel_propagator_agrees_with_the_strict_codec_both_ways():
    otel = W3CPropagator(prefer_otel=True)
    assert otel.engine == "otel"
    for context in (SpanContext(TRACE, SPAN, "01"), SpanContext(TRACE, SPAN, "00", (("a", "1"), ("b", "2")))):
        headers = otel.inject(context)
        assert headers == inject(context)
        assert otel.extract(headers) == extract(headers)
    with pytest.raises(ContextError):
        otel.extract({"traceparent": f"00-{TRACE.upper()}-{SPAN}-01"})


def test_every_operation_has_exactly_one_category_and_server_chat_is_server():
    assert semconv.category_for("invoke_agent") == "agent"
    assert semconv.category_for("invoke_workflow") == "workflow"
    assert semconv.category_for("plan") == "planning"
    assert semconv.category_for("chat", "client") == "model"
    assert semconv.category_for("chat", "server") == "server"
    assert semconv.category_for("execute_tool") == "tool"
    for name in ("search_memory", "create_memory", "update_memory", "upsert_memory", "delete_memory"):
        assert semconv.category_for(name) == "memory"
    assert semconv.category_for("telltale.policy") == "policy" and semconv.category_for("telltale.guard") == "guard"
    assert set(semconv.OPERATIONS.values()) | {"server"} == set(semconv.CATEGORIES)
    for operation, kind in (("unknown", "internal"), ("chat", "sideways")):
        with pytest.raises(semconv.SemconvError):
            semconv.category_for(operation, kind)
    assert semconv.MEMORY_OPERATIONS == {"write": "create_memory", "supersede": "update_memory",
                                         "forget": "delete_memory", "search": "search_memory",
                                         "upsert": "upsert_memory"}


def test_attributes_are_allowlisted_typed_and_bounded():
    assert semconv.check_value("gen_ai.request.model", "Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    assert semconv.check_value("gen_ai.response.finish_reasons", ("stop",)) == ["stop"]
    assert semconv.check_value("telltale.client_ttft_ms", 12.34567) == 12.346
    for name, value in (("gen_ai.request.model", 3), ("gen_ai.usage.input_tokens", -1), ("telltale.step", True),
                        ("telltale.client_ttft_ms", float("nan")), ("gen_ai.request.model", "x" * 300),
                        ("gen_ai.request.model", "line\nbreak"), ("gen_ai.response.finish_reasons", "stop"),
                        ("gen_ai.response.finish_reasons", ["x"] * 17), ("unknown.attribute", "x"),
                        ("authorization", "Bearer x"), ("telltale.handler_called", "yes")):
        with pytest.raises(semconv.SemconvError) as error:
            semconv.check_value(name, value)
        assert error.value.field == name
    for name in sorted(semconv.CONTENT_ATTRIBUTES):
        with pytest.raises(semconv.SemconvError, match="content"):
            semconv.check_value(name, "text")
    with pytest.raises(semconv.SemconvError):
        semconv.check_attributes({f"telltale.step{i}": 1 for i in range(60)})
    assert semconv.check_event("telltale.retry", {"telltale.attempt": 1, "telltale.via": "policy"})
    with pytest.raises(semconv.SemconvError):
        semconv.check_event("telltale.retry", {"gen_ai.request.model": "x"})
    with pytest.raises(semconv.SemconvError):
        semconv.check_event("free_text", {})
    assert semconv.is_code("tool:timeout") and not semconv.is_code("Tool Timeout") and not semconv.is_code("")
    assert not semconv.METRIC_LABELS & {"task_id", "episode_id", "trace_id", "span_id", "prompt_sha256"}


def test_content_capture_defaults_to_no_content_and_spans_never_carry_content():
    assert semconv.content_capture_mode({}) == {"effective": "NO_CONTENT", "requested": "NO_CONTENT",
                                               "invalid_fell_back": False, "telltale_capture_content": "0",
                                               "spans_carry_content": False}
    bogus = semconv.content_capture_mode({"OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "everything"})
    assert bogus["effective"] == "NO_CONTENT" and bogus["requested"] == "NO_CONTENT" and bogus["invalid_fell_back"]
    asked = semconv.content_capture_mode({"OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "span_and_event"})
    assert asked["requested"] == "SPAN_AND_EVENT" and asked["effective"] == "NO_CONTENT"
    for value in ("1", "true", "yes"):
        with pytest.raises(semconv.SemconvError, match="content_store_not_declared"):
            semconv.content_capture_mode({"TELLTALE_CAPTURE_CONTENT": value})
    identity = semconv.identity()
    assert identity["genai_commit"] == "203e363943bd35b0f1d32cc9ba8bc17bb64b181d"
    assert identity["stability"] == "development" and identity["content_default"] == "NO_CONTENT"
