"""Real Gmail and Google Calendar backends (personal mode only).

They implement the same Protocols as the mocks in `backends.py`, so the graph, executor and
approval rules are unchanged. Absent on purpose: any call that deletes, trashes, modifies or
labels messages (a test scans this file for them).

Idempotency:
- Replies carry a deterministic Message-ID (`message_id_for(key)`). Before creating a draft or
  sending, and when reconciling an uncertain outcome, we search `rfc822msgid:` for it, so a
  retry never produces a second copy.
- Calendar events use a deterministic event id (`event_id_for(key)`). Google rejects a second
  insert with the same id (409), which we treat as "already created".

Errors never include email content: only the HTTP status or exception class.
"""

from __future__ import annotations

import base64
import re
import socket
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any

from agent.config import PersonalConfig
from agent.mode import require_personal_mode
from agent.schemas import EmailRecord
from mcp_server.backends import (
    ToolError,
    TransientToolError,
    UncertainOutcomeError,
    event_id_for,
    message_id_for,
)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
NETWORK_ERRORS: tuple[type[BaseException], ...] = (TimeoutError, socket.timeout, ConnectionError)


def _status(exc: BaseException) -> int | None:
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None) or getattr(exc, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _execute(request: Any, *, side_effect: bool) -> Any:
    """Run one API request and map failures onto the executor's error types.

    For a side-effecting call, a 5xx or a network error means we can't know whether Google
    applied it, so it's reported as uncertain and reconciled by key before any retry.
    """
    try:
        return request.execute(num_retries=0)
    except NETWORK_ERRORS as e:
        if side_effect:
            raise UncertainOutcomeError(f"network error: {type(e).__name__}") from None
        raise TransientToolError(f"network error: {type(e).__name__}") from None
    except Exception as e:  # googleapiclient.errors.HttpError and friends
        status = _status(e)
        if status is None:
            raise
        if status == 429 or (status in RETRYABLE_STATUS and not side_effect):
            raise TransientToolError(f"Google API {status}") from None
        if status in RETRYABLE_STATUS:
            raise UncertainOutcomeError(f"Google API {status}") from None
        raise ToolError(f"Google API {status}") from e


# --- message parsing ---------------------------------------------------------------------------


class _TextFromHTML(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "table", "section"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag == "a":
            href = dict(attrs).get("href")
            if href and href.startswith(("http://", "https://")):
                self.parts.append(f" {href} ")  # keep links: interview URLs often live in hrefs

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextFromHTML()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n\s*(\n\s*)+", "\n\n", text).strip()


def _decode(data: str | None) -> str:
    if not data:
        return ""
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")


def _find_part(payload: dict, mime: str) -> str | None:
    if payload.get("mimeType") == mime and payload.get("body", {}).get("data"):
        return _decode(payload["body"]["data"])
    for part in payload.get("parts", []) or []:
        if part.get("filename"):  # attachments are never read
            continue
        found = _find_part(part, mime)
        if found is not None:
            return found
    return None


def extract_body(payload: dict, max_chars: int) -> str:
    text = _find_part(payload, "text/plain")
    if text is None:
        html = _find_part(payload, "text/html")
        text = html_to_text(html) if html else ""
    text = text.replace("\r\n", "\n").strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[... truncated]"
    return text


def _headers(payload: dict) -> dict[str, str]:
    return {h["name"].lower(): h["value"] for h in payload.get("headers", [])}


# --- Gmail -------------------------------------------------------------------------------------


class GoogleGmail:
    def __init__(self, service: Any, cfg: PersonalConfig, address: str) -> None:
        require_personal_mode("real Gmail")
        self._svc = service
        self._cfg = cfg
        self.address = address

    def _messages(self) -> Any:
        return self._svc.users().messages()

    # Upper bound on how many ids one listing returns. The per-sync cap on *new* emails
    # (personal.max_emails_per_sync) is applied by the sync loop after de-duplication, so later
    # syncs keep working through older mail instead of re-listing the same newest page.
    MAX_LISTED = 500

    def list_message_ids(self) -> list[str]:
        """All messages matching the query (up to MAX_LISTED), oldest first."""
        ids: list[str] = []
        token = None
        while len(ids) < self.MAX_LISTED:
            page = _execute(self._messages().list(
                userId="me", q=self._cfg.gmail_query, pageToken=token,
                maxResults=min(100, self.MAX_LISTED - len(ids)),
            ), side_effect=False)  # fmt: skip
            ids += [m["id"] for m in page.get("messages", [])]
            token = page.get("nextPageToken")
            if not token:
                break
        return list(reversed(ids[: self.MAX_LISTED]))

    def get_message(self, message_id: str) -> EmailRecord:
        msg = _execute(self._messages().get(userId="me", id=message_id, format="full"),
                       side_effect=False)  # fmt: skip
        payload = msg.get("payload", {})
        h = _headers(payload)
        try:
            received = parsedate_to_datetime(h["date"])
            if received.tzinfo is None:
                received = received.replace(tzinfo=UTC)
        except (KeyError, TypeError, ValueError):
            received = datetime.fromtimestamp(int(msg.get("internalDate", "0")) / 1000, tz=UTC)
        return EmailRecord.model_validate({
            "id": message_id,
            "from": h.get("from") or "(unknown sender)",
            "to": h.get("to") or self.address,
            "subject": h.get("subject", ""),
            "body": extract_body(payload, self._cfg.max_body_chars),
            "received_at": received,
        })  # fmt: skip

    def _thread_info(self, gmail_id: str) -> tuple[str | None, str | None, str | None]:
        """(threadId, Message-ID, References) of the email being replied to."""
        msg = _execute(self._messages().get(
            userId="me", id=gmail_id, format="metadata",
            metadataHeaders=["Message-ID", "References"],
        ), side_effect=False)  # fmt: skip
        h = _headers(msg.get("payload", {}))
        return msg.get("threadId"), h.get("message-id"), h.get("references")

    def build_mime(self, *, to: str, subject: str, body: str, idempotency_key: str,
                   parent_msgid: str | None, parent_refs: str | None) -> EmailMessage:  # fmt: skip
        m = EmailMessage()
        m["To"] = to
        m["From"] = self.address
        m["Subject"] = subject
        m["Message-ID"] = message_id_for(idempotency_key)
        if parent_msgid:
            m["In-Reply-To"] = parent_msgid
            refs = f"{parent_refs} {parent_msgid}" if parent_refs else parent_msgid
            m["References"] = refs.strip()
        m.set_content(body)
        return m

    def send(self, *, to, subject, body, in_reply_to, thread_id, idempotency_key) -> str:
        existing = self.find_sent(idempotency_key)
        if existing:  # an earlier attempt already went through
            return existing
        tid, parent_msgid, refs = (self._thread_info(in_reply_to) if in_reply_to
                                   else (thread_id, None, None))  # fmt: skip
        mime = self.build_mime(to=to, subject=subject, body=body, idempotency_key=idempotency_key,
                               parent_msgid=parent_msgid, parent_refs=refs)  # fmt: skip
        message: dict[str, Any] = {"raw": base64.urlsafe_b64encode(mime.as_bytes()).decode()}
        if tid:
            message["threadId"] = tid
        if self._cfg.reply_mode == "draft":
            _execute(self._svc.users().drafts().create(userId="me", body={"message": message}),
                     side_effect=True)  # fmt: skip
        else:
            _execute(self._messages().send(userId="me", body=message), side_effect=True)
        return mime["Message-ID"]

    def find_sent(self, idempotency_key: str) -> str | None:
        mid = message_id_for(idempotency_key)
        q = f"rfc822msgid:{mid.strip('<>')}"
        found = _execute(self._messages().list(userId="me", q=q, maxResults=1),
                         side_effect=False)  # fmt: skip
        if found.get("messages"):
            return mid
        if self._cfg.reply_mode == "draft":
            drafts = _execute(self._svc.users().drafts().list(userId="me", q=q, maxResults=1),
                              side_effect=False)  # fmt: skip
            if drafts.get("drafts"):
                return mid
        return None


# --- Calendar ----------------------------------------------------------------------------------

AGENT_TAG = "internship-hunt-agent"


class GoogleCalendar:
    def __init__(self, service: Any, cfg: PersonalConfig) -> None:
        require_personal_mode("real Google Calendar")
        self._svc = service
        self._cfg = cfg

    def create_event(self, *, summary, start, end, description, link, idempotency_key) -> str:
        event_id = event_id_for(idempotency_key)
        body = {
            "id": event_id,
            "summary": summary,
            "start": {"dateTime": start.isoformat()},
            "end": {"dateTime": end.isoformat()},
            "description": "\n".join(x for x in (description, link) if x) or None,
            "extendedProperties": {"private": {"createdBy": AGENT_TAG}},
        }
        if link:
            body["source"] = {"title": "Meeting link", "url": link}
        try:
            _execute(self._svc.events().insert(calendarId=self._cfg.calendar_id, body=body),
                     side_effect=True)  # fmt: skip
        except ToolError as e:
            if "409" not in str(e):  # 409 = this id already exists = created earlier
                raise
        return event_id

    def find_event(self, idempotency_key: str) -> str | None:
        event_id = event_id_for(idempotency_key)
        try:
            ev = _execute(self._svc.events().get(calendarId=self._cfg.calendar_id,
                                                 eventId=event_id), side_effect=False)  # fmt: skip
        except ToolError as e:
            if "404" in str(e) or "410" in str(e):
                return None
            raise
        return None if ev.get("status") == "cancelled" else event_id

    def list_events(self) -> list[dict]:
        """Upcoming events created by this agent (never anything else in the calendar)."""
        res = _execute(self._svc.events().list(
            calendarId=self._cfg.calendar_id, timeMin=datetime.now(UTC).isoformat(),
            privateExtendedProperty=f"createdBy={AGENT_TAG}", singleEvents=True,
            orderBy="startTime", maxResults=50,
        ), side_effect=False)  # fmt: skip
        return [
            {
                "event_id": e["id"],
                "summary": e.get("summary", ""),
                "start": e.get("start", {}).get("dateTime"),
                "end": e.get("end", {}).get("dateTime"),
                "link": (e.get("source") or {}).get("url"),
            }
            for e in res.get("items", [])
        ]


def build_google_backends(cfg: PersonalConfig) -> tuple[GoogleGmail, GoogleCalendar]:
    """Load the allowlisted credentials and build both backends."""
    from googleapiclient.discovery import build

    from mcp_server.google_auth import load_credentials

    creds, address = load_credentials()
    gmail = build("gmail", "v1", credentials=creds, cache_discovery=False)
    calendar = build("calendar", "v3", credentials=creds, cache_discovery=False)
    return GoogleGmail(gmail, cfg, address), GoogleCalendar(calendar, cfg)
