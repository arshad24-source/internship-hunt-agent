"""Phase 5: real Gmail/Calendar backends against a fake Google service (offline, no account)."""

from __future__ import annotations

import base64
import email
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httplib2
import pytest
from googleapiclient.errors import HttpError

from agent.mode import DemoIsolationError
from mcp_server import google_auth
from mcp_server.backends import (
    ToolError,
    TransientToolError,
    UncertainOutcomeError,
    event_id_for,
    message_id_for,
)
from mcp_server.google_backends import (
    GoogleCalendar,
    GoogleGmail,
    extract_body,
    html_to_text,
)


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def http_error(status: int) -> HttpError:
    return HttpError(resp=httplib2.Response({"status": status}), content=b"{}")


class Req:
    def __init__(self, fn):
        self.fn = fn

    def execute(self, num_retries: int = 0) -> Any:
        return self.fn()


class FakeGoogle:
    """Just enough of the googleapiclient surface. Records every call by name."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.inbox: dict[str, dict] = {}
        self.sent_raw: list[dict] = []
        self.draft_store: list[dict] = []
        self.event_store: dict[str, dict] = {}
        self.fail: dict[str, BaseException] = {}  # method name -> exception to raise once

    def _req(self, name: str, kw: dict, fn) -> Req:
        self.calls.append((name, kw))

        def run():
            if name in self.fail:
                raise self.fail.pop(name)
            return fn()

        return Req(run)

    # users().messages() / users().drafts() / events()
    def users(self):
        return self

    def messages(self):
        return _Messages(self)

    def drafts(self):
        return _Drafts(self)

    def events(self):
        return _Events(self)

    def _msgid_of(self, raw: dict) -> str:
        msg = email.message_from_bytes(base64.urlsafe_b64decode(raw["raw"]))
        return msg["Message-ID"]

    def search(self, q: str, pool: list[dict]) -> list[dict]:
        m = re.match(r"rfc822msgid:(.+)", q)
        if not m:
            return []
        return [r for r in pool if self._msgid_of(r).strip("<>") == m.group(1)]


class _Messages:
    def __init__(self, g: FakeGoogle) -> None:
        self.g = g

    def list(self, **kw):
        def fn():
            q = kw.get("q", "")
            if q.startswith("rfc822msgid:"):
                return {"messages": [{"id": "x"} for _ in self.g.search(q, self.g.sent_raw)]}
            return {"messages": [{"id": i} for i in self.g.inbox]}

        return self.g._req("messages.list", kw, fn)

    def get(self, **kw):
        return self.g._req("messages.get", kw, lambda: self.g.inbox[kw["id"]])

    def send(self, **kw):
        return self.g._req("messages.send", kw, lambda: self.g.sent_raw.append(kw["body"]) or {})


class _Drafts:
    def __init__(self, g: FakeGoogle) -> None:
        self.g = g

    def create(self, **kw):
        store = self.g.draft_store
        return self.g._req("drafts.create", kw, lambda: store.append(kw["body"]["message"]) or {})

    def list(self, **kw):
        store = self.g.draft_store
        return self.g._req("drafts.list", kw, lambda: {"drafts": self.g.search(kw["q"], store)})


class _Events:
    def __init__(self, g: FakeGoogle) -> None:
        self.g = g

    def insert(self, **kw):
        def fn():
            eid = kw["body"]["id"]
            if eid in self.g.event_store:
                raise http_error(409)
            self.g.event_store[eid] = kw["body"]
            return kw["body"]

        return self.g._req("events.insert", kw, fn)

    def get(self, **kw):
        def fn():
            if kw["eventId"] not in self.g.event_store:
                raise http_error(404)
            return self.g.event_store[kw["eventId"]]

        return self.g._req("events.get", kw, fn)

    def list(self, **kw):
        return self.g._req("events.list", kw, lambda: {"items": list(self.g.event_store.values())})


ORIGINAL = {
    "id": "g1",
    "threadId": "t1",
    "internalDate": "1767225600000",
    "payload": {
        "mimeType": "multipart/alternative",
        "headers": [
            {"name": "From", "value": "Mei Tan <mei@acme.example>"},
            {"name": "To", "value": "me@mail.example"},
            {"name": "Subject", "value": "Interview invitation"},
            {"name": "Date", "value": "Mon, 05 Jan 2026 10:00:00 +0800"},
            {"name": "Message-ID", "value": "<orig-123@acme.example>"},
        ],
        "parts": [
            {
                "mimeType": "text/html",
                "body": {
                    "data": b64("<p>Hi</p><p>Join <a href='https://meet.example/j/1'>here</a></p>")
                },
            },  # noqa: E501
            {"mimeType": "text/plain", "body": {"data": b64("Hi Sam,\r\nInterview on Friday.")}},
            {"mimeType": "application/pdf", "filename": "offer.pdf", "body": {"attachmentId": "a"}},
        ],
    },
}


@pytest.fixture
def personal(monkeypatch):
    monkeypatch.setenv("HUNT_MODE", "personal")


@pytest.fixture
def g() -> FakeGoogle:
    fake = FakeGoogle()
    fake.inbox["g1"] = ORIGINAL
    return fake


def _gmail(g, settings, mode="draft") -> GoogleGmail:
    cfg = settings.personal.model_copy(update={"reply_mode": mode})
    return GoogleGmail(g, cfg, "me@mail.example")


def _send(gm: GoogleGmail, key="act-1-v1") -> str:
    return gm.send(to="Mei Tan <mei@acme.example>", subject="Re: Interview invitation",
                   body="Thanks, confirmed.\n\nSam", in_reply_to="g1", thread_id=None,
                   idempotency_key=key)  # fmt: skip


class TestParsing:
    def test_get_message_prefers_plain_text_and_skips_attachments(self, personal, g, settings):
        rec = _gmail(g, settings).get_message("g1")
        assert rec.sender == "Mei Tan <mei@acme.example>"
        assert rec.subject == "Interview invitation"
        assert rec.body == "Hi Sam,\nInterview on Friday."
        assert rec.received_at == datetime(2026, 1, 5, 2, 0, tzinfo=UTC)

    def test_html_only_body_keeps_links(self) -> None:
        payload = {
            "mimeType": "text/html",
            "body": {
                "data": b64(
                    "<style>.x{}</style><div>Interview</div><a href='https://meet.example/j/9'>Join</a>"
                )
            },
        }
        text = extract_body(payload, 1000)
        assert "Interview" in text and "https://meet.example/j/9" in text and ".x{}" not in text

    def test_truncation(self) -> None:
        payload = {"mimeType": "text/plain", "body": {"data": b64("a" * 5000)}}
        assert extract_body(payload, 1000).endswith("[... truncated]")

    def test_html_to_text_strips_scripts(self) -> None:
        assert html_to_text("<script>evil()</script><p>ok</p>") == "ok"

    def test_list_returns_all_matches_oldest_first(self, personal, g, settings) -> None:
        """The per-sync cap applies to *new* emails in the sync loop, not to the listing;
        otherwise every sync re-lists the same newest page and never reaches older mail."""
        for i in range(30):
            g.inbox[f"m{i}"] = ORIGINAL
        ids = _gmail(g, settings).list_message_ids()
        assert len(ids) == 31  # g1 + 30, more than max_emails_per_sync
        assert ids[0] == "m29" and ids[-1] == "g1"  # API lists newest first; we reverse
        list_call = next(kw for name, kw in g.calls if name == "messages.list")
        assert list_call["q"] == settings.personal.gmail_query


def test_sync_cap_counts_new_emails_only(monkeypatch) -> None:
    """Second sync must move on to older emails instead of re-skipping the first batch."""
    import agent.inbox as inbox

    claimed: set[str] = set()

    def claim(_svc, mid: str) -> bool:
        if mid in claimed:
            return False
        claimed.add(mid)
        return True

    class Gmail:
        def list_message_ids(self) -> list[str]:
            return [f"e{i}" for i in range(30)]

        def get_message(self, mid: str) -> None:
            return None

    class Graph:
        def invoke(self, *a, **k) -> dict:
            return {}

    monkeypatch.setattr(inbox, "_claim", claim)
    monkeypatch.setattr(inbox, "initial_state", lambda email: {})
    r1 = inbox.sync_inbox(object(), Gmail(), Graph(), limit=20)
    r2 = inbox.sync_inbox(object(), Gmail(), Graph(), limit=20)
    assert len(r1.picked_up) == 20
    assert len(r2.picked_up) == 10 and r2.skipped_duplicates == 20


class TestReplies:
    def test_draft_mode_creates_threaded_draft_and_never_sends(self, personal, g, settings):
        mid = _send(_gmail(g, settings, "draft"))
        names = [n for n, _ in g.calls]
        assert "drafts.create" in names and "messages.send" not in names
        msg = g.draft_store[0]
        assert msg["threadId"] == "t1"
        mime = email.message_from_bytes(base64.urlsafe_b64decode(msg["raw"]))
        assert mime["Message-ID"] == mid == message_id_for("act-1-v1")
        assert mime["In-Reply-To"] == "<orig-123@acme.example>"
        assert "<orig-123@acme.example>" in mime["References"]
        assert mime["From"] == "me@mail.example"

    def test_send_mode_sends_and_never_drafts(self, personal, g, settings) -> None:
        _send(_gmail(g, settings, "send"))
        names = [n for n, _ in g.calls]
        assert "messages.send" in names and "drafts.create" not in names

    @pytest.mark.parametrize("mode", ["draft", "send"])
    def test_retry_with_same_key_does_not_duplicate(self, personal, g, settings, mode) -> None:
        gm = _gmail(g, settings, mode)
        _send(gm)
        _send(gm)
        assert len(g.draft_store) + len(g.sent_raw) == 1
        assert gm.find_sent("act-1-v1") == message_id_for("act-1-v1")
        assert gm.find_sent("act-2-v1") is None

    def test_rate_limit_is_transient(self, personal, g, settings) -> None:
        g.fail["drafts.create"] = http_error(429)
        with pytest.raises(TransientToolError):
            _send(_gmail(g, settings))
        assert g.draft_store == []

    def test_server_error_on_write_is_uncertain(self, personal, g, settings) -> None:
        g.fail["drafts.create"] = http_error(503)
        with pytest.raises(UncertainOutcomeError):
            _send(_gmail(g, settings))

    def test_timeout_on_write_is_uncertain(self, personal, g, settings) -> None:
        g.fail["messages.send"] = TimeoutError()
        with pytest.raises(UncertainOutcomeError):
            _send(_gmail(g, settings, "send"))

    def test_client_error_is_permanent_and_contentless(self, personal, g, settings) -> None:
        g.fail["drafts.create"] = http_error(400)
        with pytest.raises(ToolError) as e:
            _send(_gmail(g, settings))
        assert not isinstance(e.value, TransientToolError | UncertainOutcomeError)
        assert "Interview" not in str(e.value) and "Thanks" not in str(e.value)

    def test_read_errors_are_transient(self, personal, g, settings) -> None:
        g.fail["messages.get"] = http_error(503)
        with pytest.raises(TransientToolError):
            _gmail(g, settings).get_message("g1")


class TestCalendar:
    def _cal(self, g, settings) -> GoogleCalendar:
        return GoogleCalendar(g, settings.personal)

    def _create(self, cal: GoogleCalendar, key="act-2-v1") -> str:
        start = datetime(2026, 1, 9, 2, 0, tzinfo=UTC)
        return cal.create_event(summary="Interview: Acme", start=start,
                                end=start + timedelta(hours=1), description=None,
                                link="https://meet.example/j/1", idempotency_key=key)  # fmt: skip

    def test_deterministic_id_and_duplicate_insert_is_success(self, personal, g, settings):
        cal = self._cal(g, settings)
        assert self._create(cal) == event_id_for("act-2-v1")
        assert self._create(cal) == event_id_for("act-2-v1")  # 409 -> already created
        assert len(g.event_store) == 1
        ev = g.event_store[event_id_for("act-2-v1")]
        assert ev["extendedProperties"]["private"]["createdBy"] == "internship-hunt-agent"
        assert re.fullmatch(r"[a-v0-9]{5,1024}", ev["id"])  # Google's base32hex rule

    def test_find_event(self, personal, g, settings) -> None:
        cal = self._cal(g, settings)
        assert cal.find_event("act-2-v1") is None
        self._create(cal)
        assert cal.find_event("act-2-v1") == event_id_for("act-2-v1")

    def test_list_only_agent_events(self, personal, g, settings) -> None:
        cal = self._cal(g, settings)
        cal.list_events()
        kw = next(kw for n, kw in g.calls if n == "events.list")
        assert kw["privateExtendedProperty"] == "createdBy=internship-hunt-agent"


class TestIsolationAndAuth:
    def test_demo_mode_refuses_real_backends(self, monkeypatch, g, settings) -> None:
        monkeypatch.setenv("HUNT_MODE", "demo")
        with pytest.raises(DemoIsolationError):
            GoogleGmail(g, settings.personal, "me@mail.example")
        with pytest.raises(DemoIsolationError):
            GoogleCalendar(g, settings.personal)

    def test_demo_mode_never_reads_token(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv("HUNT_MODE", "demo")
        token = tmp_path / "token.json"
        token.write_text("{}")
        monkeypatch.setenv("GOOGLE_TOKEN_FILE", str(token))
        with pytest.raises(DemoIsolationError):
            google_auth.load_credentials()
        with pytest.raises(DemoIsolationError):
            google_auth.login()

    def test_allowlist(self, monkeypatch) -> None:
        monkeypatch.setenv("HUNT_ALLOWED_GOOGLE_ACCOUNTS", "Me@Mail.example, other@x.example")
        assert google_auth.check_allowed("me@mail.example") == "me@mail.example"
        with pytest.raises(google_auth.GoogleAuthError):
            google_auth.check_allowed("stranger@mail.example")
        monkeypatch.setenv("HUNT_ALLOWED_GOOGLE_ACCOUNTS", "")
        with pytest.raises(google_auth.GoogleAuthError):
            google_auth.check_allowed("me@mail.example")

    def test_minimum_scopes_only(self) -> None:
        assert sorted(s.rsplit("/", 1)[1] for s in google_auth.SCOPES) == [
            "calendar.events",
            "gmail.compose",
            "gmail.readonly",
            "gmail.send",
        ]

    def test_no_destructive_gmail_calls_in_code(self) -> None:
        root = Path(__file__).resolve().parent.parent
        for rel in ("mcp_server/google_backends.py", "mcp_server/google_auth.py"):
            code = (root / rel).read_text(encoding="utf-8")
            for banned in (".delete(", ".trash(", ".modify(", ".batchModify(", ".batchDelete(",
                           "labels()", "gmail.modify", "mail.google.com/"):  # fmt: skip
                assert banned not in code, f"{banned} found in {rel}"

    def test_personal_mode_uses_google_unless_mock_requested(self, monkeypatch) -> None:
        from agent.services import use_google_backends

        monkeypatch.setenv("HUNT_MODE", "demo")
        assert not use_google_backends()
        monkeypatch.setenv("HUNT_MODE", "personal")
        monkeypatch.delenv("HUNT_BACKEND", raising=False)
        assert use_google_backends()
        monkeypatch.setenv("HUNT_BACKEND", "mock")
        assert not use_google_backends()


def test_candidate_name_is_personal_only(monkeypatch) -> None:
    from agent.mode import candidate_name

    monkeypatch.setenv("HUNT_CANDIDATE_NAME", "Real Person")
    monkeypatch.setenv("HUNT_MODE", "demo")
    assert candidate_name("Sam Tan") == "Sam Tan"  # the demo never shows the real name
    monkeypatch.setenv("HUNT_MODE", "personal")
    assert candidate_name("Sam Tan") == "Real Person"
    monkeypatch.setenv("HUNT_CANDIDATE_NAME", "  ")
    assert candidate_name("Sam Tan") == "Sam Tan"
