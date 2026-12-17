"""Shared fixtures. Everything here is offline: no network, no API key."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic import DefaultHttpxClient

from agent.config import Settings, get_settings
from agent.schemas import EmailRecord


@pytest.fixture(autouse=True)
def _no_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never export traces, even if a developer's .env has Langfuse keys."""
    from agent.tracing import get_tracer

    monkeypatch.setenv("HUNT_TRACING", "off")
    get_tracer.cache_clear()


@pytest.fixture
def settings() -> Settings:
    return get_settings()


@pytest.fixture
def email() -> EmailRecord:
    return EmailRecord.model_validate(
        {
            "id": "t-1",
            "from": "mei.tan@acmerobotics.example",
            "to": "sam.tan@mail.example",
            "subject": "Interview invitation - AI Engineer Intern",
            "body": "Hi Sam,\n\nInterview on 5 March 2026 at 3:00 PM SGT.\n\nMei Tan",
            "received_at": "2026-03-02T09:15:00+08:00",
        }
    )


def message_response(
    payload: dict | None,
    *,
    model: str = "claude-haiku-5-5",
    stop_reason: str = "end_turn",
    usage: dict | None = None,
    **extra: Any,
) -> dict:
    """A Messages API response body whose single text block is `payload` as JSON."""
    content = [] if payload is None else [{"type": "text", "text": json.dumps(payload)}]
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 100, "output_tokens": 20},
        **extra,
    }


class RecordingTransport:
    """httpx2 transport that records requests and replies with a canned response."""

    def __init__(self, reply: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.reply = reply
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.reply(request)

    @property
    def last_body(self) -> dict:
        return json.loads(self.requests[-1].content)


@pytest.fixture
def mock_anthropic() -> Callable[..., tuple[anthropic.Anthropic, RecordingTransport]]:
    """Real SDK client wired to a fake HTTP transport."""

    def make(
        body: dict | None = None, status: int = 200
    ) -> tuple[anthropic.Anthropic, RecordingTransport]:
        transport = RecordingTransport(lambda _req: httpx2.Response(status, json=body or {}))
        client = anthropic.Anthropic(
            api_key="test-key",
            max_retries=0,
            http_client=DefaultHttpxClient(transport=httpx2.MockTransport(transport)),
        )
        return client, transport

    return make


# --- Phase 2: database + workflow fixtures -----------------------------------------------------


@dataclass
class WorkflowEnv:
    sf: Any
    gmail: Any
    calendar: Any
    executor: Any
    svc: Any
    graph: Any
    llm: Any


@pytest.fixture
def session_factory(tmp_path):
    from db.models import Base
    from db.session import make_engine, make_session_factory

    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    yield make_session_factory(engine)
    engine.dispose()


@pytest.fixture
def make_env(session_factory, settings):
    """Build a workflow environment; pass `llm=` to script the model (defaults to baseline)."""
    from agent.baseline import baseline_llm
    from agent.checkpoint import memory_checkpointer
    from agent.executor import Executor
    from agent.workflow import Services, build_workflow
    from mcp_server.backends import MockCalendar, MockGmail

    def make(llm=None) -> WorkflowEnv:
        gmail, calendar = MockGmail(session_factory), MockCalendar(session_factory)
        executor = Executor(
            session_factory, gmail, calendar, settings.executor, sleep=lambda s: None
        )
        llm = llm or baseline_llm()
        svc = Services(session_factory, executor, llm, settings)
        graph = build_workflow(svc, memory_checkpointer())
        return WorkflowEnv(session_factory, gmail, calendar, executor, svc, graph, llm)

    return make
