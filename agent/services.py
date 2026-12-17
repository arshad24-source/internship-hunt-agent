"""Wire up DB, backends, LLM, executor and graph from configuration."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass

from agent.baseline import baseline_llm
from agent.checkpoint import memory_checkpointer, postgres_checkpointer
from agent.config import get_settings
from agent.executor import Executor
from agent.llm import LLMClient, LLMRouter
from agent.mode import Mode, current_mode
from agent.workflow import Services, build_workflow
from db.session import database_url, make_engine, make_session_factory
from mcp_server.backends import CalendarBackend, GmailBackend, MockCalendar, MockGmail


@dataclass
class App:
    services: Services
    gmail: GmailBackend
    calendar: CalendarBackend
    graph: object


def use_google_backends() -> bool:
    """Real Google only in personal mode, and only unless HUNT_BACKEND=mock is set."""
    return current_mode() is Mode.PERSONAL and os.getenv("HUNT_BACKEND", "google") != "mock"


@contextmanager
def open_app(*, fake_llm: bool = False, url: str | None = None, llm: LLMClient | None = None,
             backends: tuple[GmailBackend, CalendarBackend] | None = None):  # fmt: skip
    """Build everything. Postgres gets a persistent checkpointer; SQLite gets an in-memory one
    (fine for tests, but approvals then have to happen in the same process).

    Backends: explicit `backends` win; otherwise real Google in personal mode (see
    `use_google_backends`), and the DB-backed mocks everywhere else, including demo mode.
    """
    settings = get_settings()
    url = url or database_url()
    engine = make_engine(url)
    sf = make_session_factory(engine)
    if backends is not None:
        gmail, calendar = backends
    elif use_google_backends():
        from mcp_server.google_backends import build_google_backends

        gmail, calendar = build_google_backends(settings.personal)
    else:
        gmail, calendar = MockGmail(sf), MockCalendar(sf)
    executor = Executor(sf, gmail, calendar, settings.executor)
    llm = llm or (baseline_llm() if fake_llm else LLMRouter(settings))
    svc = Services(session_factory=sf, executor=executor, llm=llm, settings=settings)
    conn = None
    if url.startswith("postgresql"):
        checkpointer, conn = postgres_checkpointer(url)
    else:
        checkpointer = memory_checkpointer()
    try:
        yield App(svc, gmail, calendar, build_workflow(svc, checkpointer))
    finally:
        if conn is not None:
            conn.close()
        engine.dispose()
