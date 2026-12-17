"""Phase 3: every LLM call is traced, and traces carry no email content or secrets."""

from __future__ import annotations

from typing import Any

import pytest

from agent.llm import AnthropicAdapter, LLMRefusalError, LLMRouter
from agent.prompt_loader import load_prompt, render_email
from agent.schemas import Classification
from agent.tracing import (
    TRACE_FIELDS,
    LangfuseTracer,
    NoopTracer,
    RecordingTracer,
    _drop_payload,
    _only_our_spans,
    email_ref,
    get_tracer,
    tracing_configured,
)
from tests.conftest import message_response

GOOD = {"label": "interview", "confidence": 0.92, "suspected_scam": False, "rationale": "Invite."}


def _router(settings, client, tracer) -> LLMRouter:
    adapters = {"anthropic": AnthropicAdapter(settings.llm, client)}
    return LLMRouter(settings, adapters=adapters, tracer=tracer)


def _prompt(email):
    return load_prompt("classify").render(email=render_email(email))


def _assert_no_content(blob: str, email) -> None:
    for secretish in (email.body, email.subject, email.sender, "sk-ant"):
        assert secretish not in blob
    for line in email.body.splitlines():
        if len(line.strip()) > 20:
            assert line.strip() not in blob


def test_successful_call_is_traced_with_usage_only(settings, mock_anthropic, email) -> None:
    usage = {"input_tokens": 1200, "output_tokens": 80}
    client, _ = mock_anthropic(message_response(GOOD, usage=usage))
    tracer = RecordingTracer()
    _router(settings, client, tracer).structured("classify", Classification, _prompt(email))

    assert len(tracer.records) == 1
    rec = tracer.records[0]
    assert rec["name"] == "llm.classify"
    assert rec["input_tokens"] == 1200 and rec["output_tokens"] == 80
    assert rec["cost_usd"] is not None and rec["cost_usd"] > 0
    assert rec["latency_ms"] >= 0
    assert set(rec) <= {"name", "model", "error", *TRACE_FIELDS}
    _assert_no_content(repr(tracer.records), email)


def test_failed_call_is_traced_with_error_class(settings, mock_anthropic, email) -> None:
    body = message_response(None, stop_reason="refusal",
                            stop_details={"type": "refusal", "category": "cyber",
                                          "explanation": "x"})  # fmt: skip
    client, _ = mock_anthropic(body)
    tracer = RecordingTracer()
    with pytest.raises(LLMRefusalError):
        _router(settings, client, tracer).structured("classify", Classification, _prompt(email))
    assert tracer.records[0]["error"] == "LLMRefusalError"
    assert tracer.records[0]["stop_reason"] == "refusal"
    _assert_no_content(repr(tracer.records), email)


class _FakeObservation:
    def __init__(self, sink: list) -> None:
        self.sink = sink

    def update(self, **kw: Any) -> None:
        self.sink.append(("update", kw))

    def end(self) -> None:
        self.sink.append(("end", {}))


class _FakeLangfuse:
    def __init__(self) -> None:
        self.calls: list = []

    def start_observation(self, **kw: Any) -> _FakeObservation:
        self.calls.append(("start", kw))
        return _FakeObservation(self.calls)

    def flush(self) -> None:
        self.calls.append(("flush", {}))


def test_langfuse_exports_metadata_never_payloads(settings, mock_anthropic, email) -> None:
    client, _ = mock_anthropic(message_response(GOOD, usage={"input_tokens": 10,
                                                             "output_tokens": 5}))  # fmt: skip
    fake = _FakeLangfuse()
    router = _router(settings, client, LangfuseTracer(client=fake))
    router.structured("classify", Classification, _prompt(email))

    kinds = [k for k, _ in fake.calls]
    assert kinds == ["start", "update", "end"]
    start, update = fake.calls[0][1], fake.calls[1][1]
    assert start["as_type"] == "generation"
    for kw in (start, update):
        assert "input" not in kw and "output" not in kw
    assert update["usage_details"]["input"] == 10
    assert update["cost_details"]["total"] > 0
    _assert_no_content(repr(fake.calls), email)


def test_mask_drops_any_payload() -> None:
    assert _drop_payload(data={"body": "hello"}) is None


def test_email_ref_is_not_reversible() -> None:
    ref = email_ref("18c2f0a9b7d1e3f4")
    assert len(ref) == 16 and "18c2f0a9" not in ref


def test_tracing_off_in_tests_and_without_keys(monkeypatch) -> None:
    assert not tracing_configured()
    assert isinstance(get_tracer(), NoopTracer)
    monkeypatch.setenv("HUNT_TRACING", "on")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr("agent.tracing.load_dotenv", lambda: None)
    assert not tracing_configured()


def test_only_our_spans_are_exported() -> None:
    """Third-party OTel spans (e.g. the Anthropic SDK's) bypass the field allowlist: drop them."""
    from types import SimpleNamespace as NS

    ours = NS(instrumentation_scope=NS(name="langfuse-sdk"))
    sdk = NS(instrumentation_scope=NS(name="com.anthropic.sdk.python"))
    http = NS(instrumentation_scope=None)
    assert _only_our_spans(ours)
    assert not _only_our_spans(sdk)
    assert not _only_our_spans(http)
