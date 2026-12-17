"""Process-wide runtime for the API: mode, database, backends, LLM, graph, and their guards.

Demo isolation is enforced here, not in the UI:
- demo mode uses its own database (DEMO_DATABASE_URL, default a local SQLite file) and refuses to
  start if that URL is the personal DATABASE_URL;
- demo mode only ever builds the mock Gmail/Calendar backends, which read and write the demo DB;
- demo mode never reads OAuth credentials; real Google backends call `require_personal_mode()`
  and refuse to exist in demo mode;
- demo LLM spend is capped per UTC day (see agent/spend.py).
"""

from __future__ import annotations

import os
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from dotenv import load_dotenv

from agent.baseline import baseline_llm
from agent.config import REPO_ROOT, Settings, get_settings
from agent.llm import LLMClient, LLMRouter
from agent.services import App, open_app
from agent.spend import SpendCappedLLM, SpendLedger
from db.models import Base
from db.session import database_url, make_engine
from mcp_server.backends import MockCalendar, MockGmail, seed_mock_inbox

DEFAULT_DEMO_DB = REPO_ROOT / "data" / "demo" / "demo.db"


class Mode(StrEnum):
    DEMO = "demo"
    PERSONAL = "personal"


class DemoIsolationError(RuntimeError):
    """Demo mode tried to touch a personal resource."""


def current_mode() -> Mode:
    load_dotenv()
    raw = os.getenv("HUNT_MODE", "demo").strip().lower()
    try:
        return Mode(raw)
    except ValueError:
        raise SystemExit(f"HUNT_MODE must be 'demo' or 'personal', not {raw!r}") from None


def require_personal_mode(resource: str) -> None:
    """Call before touching any real account, credential or personal database."""
    if current_mode() is not Mode.PERSONAL:
        raise DemoIsolationError(f"{resource} is not available in demo mode")


def demo_database_url() -> str:
    load_dotenv()
    url = os.getenv("DEMO_DATABASE_URL") or f"sqlite:///{DEFAULT_DEMO_DB.as_posix()}"
    personal = os.getenv("DATABASE_URL")
    if personal and url.strip() == personal.strip():
        raise DemoIsolationError("DEMO_DATABASE_URL must not point at the personal database")
    return url


def _demo_llm_live() -> bool:
    """Live model calls in the demo only when explicitly enabled and credentials exist."""
    return os.getenv("HUNT_DEMO_LLM", "baseline").lower() == "live" and bool(
        os.getenv("ANTHROPIC_API_KEY")
    )


class _Delegate:
    """Forwards LLM calls to whatever client the runtime currently holds."""

    def __init__(self, runtime: Runtime) -> None:
        self._rt = runtime

    def structured(self, node, schema, prompt):
        if self._rt.llm is None:
            raise RuntimeError("runtime LLM not initialised")
        return self._rt.llm.structured(node, schema, prompt)


@dataclass
class Runtime:
    mode: Mode
    settings: Settings
    db_url: str
    lock: threading.RLock = field(default_factory=threading.RLock)
    app: App | None = None
    ledger: SpendLedger | None = None
    llm: LLMClient | None = None
    llm_kind: str = "baseline"
    _stack: ExitStack | None = None

    # --- lifecycle ---------------------------------------------------------------------------

    @classmethod
    def from_env(cls, mode: Mode | None = None, db_url: str | None = None) -> Runtime:
        mode = mode or current_mode()
        settings = get_settings()
        if mode is Mode.DEMO:
            url = db_url or demo_database_url()
        else:
            if not os.getenv("HUNT_API_TOKEN"):
                raise SystemExit("personal mode needs HUNT_API_TOKEN set (see .env.example)")
            url = db_url or database_url()
        return cls(mode=mode, settings=settings, db_url=url)

    def start(self) -> None:
        with self.lock:
            if self.db_url.startswith("sqlite:///"):
                Path(self.db_url.removeprefix("sqlite:///")).parent.mkdir(parents=True,
                                                                         exist_ok=True)  # fmt: skip
            if self.mode is Mode.DEMO:
                engine = make_engine(self.db_url)
                Base.metadata.create_all(engine)  # demo DB is disposable; no migrations needed
                engine.dispose()
            self._stack = ExitStack()
            # The graph gets a delegate: the real client needs the app's DB (spend ledger) first.
            self.app = self._stack.enter_context(open_app(url=self.db_url, llm=_Delegate(self)))
            self._check_isolation()
            self.ledger = SpendLedger(self.app.services.session_factory)
            self.llm = self._build_llm()
            if self.mode is Mode.DEMO:
                self.seed_demo_inbox()

    def stop(self) -> None:
        with self.lock:
            if self._stack is not None:
                self._stack.close()
            self._stack, self.app = None, None

    def reset_demo(self) -> None:
        if self.mode is not Mode.DEMO:
            raise DemoIsolationError("reset is only available in demo mode")
        with self.lock:
            self.stop()
            engine = make_engine(self.db_url)
            Base.metadata.drop_all(engine)
            engine.dispose()
            self.start()

    # --- pieces ------------------------------------------------------------------------------

    def _build_llm(self) -> LLMClient:
        if self.mode is Mode.DEMO:
            if _demo_llm_live() and self.settings.demo.daily_spend_cap_usd > 0:
                self.llm_kind = "live (capped)"
                assert self.ledger is not None
                return SpendCappedLLM(LLMRouter(self.settings), baseline_llm(), self.ledger,
                                      self.settings.demo.daily_spend_cap_usd)  # fmt: skip
            self.llm_kind = "baseline"
            return baseline_llm()
        if os.getenv("HUNT_PERSONAL_LLM", "live").lower() == "baseline":
            self.llm_kind = "baseline"
            return baseline_llm()
        self.llm_kind = "live"
        return LLMRouter(self.settings)

    def _check_isolation(self) -> None:
        assert self.app is not None
        if self.mode is Mode.DEMO:
            if not isinstance(self.app.gmail, MockGmail) or not isinstance(
                self.app.calendar, MockCalendar
            ):
                raise DemoIsolationError("demo mode may only use the mock Gmail/Calendar")

    def seed_demo_inbox(self) -> int:
        from agent.__main__ import load_emails

        assert self.app is not None
        records = load_emails(REPO_ROOT / self.settings.demo.dataset,
                              limit=self.settings.demo.inbox_size)  # fmt: skip
        return seed_mock_inbox(self.app.services.session_factory, records)

    @property
    def decided_by(self) -> str:
        return "demo-visitor" if self.mode is Mode.DEMO else "owner"
