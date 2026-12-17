"""FastAPI app: inbox sync, approval queue, tracker, audit log, and the demo controls.

Run:  uv run fastapi dev api/main.py      (HUNT_MODE=demo by default)

Side effects still only happen in the graph's execute node, after a decision recorded through
`approvals.decide` that matches the payload hash the reviewer was shown. This API adds no other
path: there is no endpoint that sends email or creates events directly.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from agent import approvals
from agent.config import REPO_ROOT
from agent.inbox import decide_and_resume, sync_inbox
from agent.mode import candidate_name
from api.runtime import DemoIsolationError, Mode, Runtime
from api.security import RateLimiter, check_token, client_key
from db.models import (
    Action,
    Application,
    AuditLog,
    MockCalendarEvent,
    MockSentMessage,
    ProcessedEmail,
)
from db.session import as_aware
from mcp_server.backends import ToolError

WEB_DIST = REPO_ROOT / "web" / "dist"
RESULTS = REPO_ROOT / "evals" / "results"


class Decision(BaseModel):
    payload_hash: str = Field(min_length=64, max_length=64)


class EditBody(BaseModel):
    payload: dict[str, Any]


def _iso(v) -> str | None:
    v = as_aware(v)
    return v.isoformat() if v else None


def create_app(runtime: Runtime | None = None) -> FastAPI:
    holder: dict[str, Any] = {"rt": runtime}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        rt = holder["rt"] or Runtime.from_env()
        holder["rt"] = rt
        holder["limiter"] = RateLimiter(rt.settings.demo.rate_limit_per_minute)
        rt.start()
        try:
            yield
        finally:
            rt.stop()

    app = FastAPI(title="Internship Hunt Agent", lifespan=lifespan)

    def rt() -> Runtime:
        return holder["rt"]

    def guard(request: Request) -> None:
        if rt().mode is Mode.PERSONAL:
            check_token(request)

    def limited(request: Request) -> None:
        guard(request)
        holder["limiter"].hit(client_key(request))

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    # --- read ------------------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/meta", dependencies=[Depends(guard)])
    def meta() -> dict:
        r = rt()
        spent = r.ledger.spent_today() if r.ledger else 0.0
        return {
            "mode": r.mode.value,
            "llm": r.llm_kind,
            "candidate": candidate_name(r.settings.candidate.name),
            "spend_today_usd": round(spent, 4),
            "daily_spend_cap_usd": r.settings.demo.daily_spend_cap_usd
            if r.mode is Mode.DEMO else None,
            "rate_limit_per_minute": r.settings.demo.rate_limit_per_minute,
        }  # fmt: skip

    @app.get("/api/emails", dependencies=[Depends(guard)])
    def emails() -> dict:
        r = rt()
        assert r.app is not None
        with r.app.services.session_factory() as s:
            rows = {e.gmail_message_id: e for e in s.scalars(select(ProcessedEmail))}
        out = []
        for mid in r.app.gmail.list_message_ids():
            msg = r.app.gmail.get_message(mid)
            row = rows.get(mid)
            out.append({
                "id": mid, "from": msg.sender, "subject": msg.subject,
                "received_at": msg.received_at.isoformat(),
                "status": row.status if row else "new",
                "label": row.label if row else None,
                "confidence": row.confidence if row else None,
                "company": row.company if row else None,
                "role": row.role if row else None,
                "needs_review": bool(row and row.needs_review),
                "review_reasons": row.review_reasons if row else [],
            })  # fmt: skip
        out.sort(key=lambda e: e["received_at"], reverse=True)
        return {"emails": out, "unprocessed": sum(e["status"] == "new" for e in out)}

    @app.get("/api/emails/{gmail_id}", dependencies=[Depends(guard)])
    def email_detail(gmail_id: str) -> dict:
        r = rt()
        assert r.app is not None
        try:
            msg = r.app.gmail.get_message(gmail_id)
        except ToolError:
            raise HTTPException(404, "no such email") from None
        with r.app.services.session_factory() as s:
            acts = list(s.scalars(select(Action).where(Action.gmail_message_id == gmail_id)
                                  .order_by(Action.id)))  # fmt: skip
            logs = list(s.scalars(select(AuditLog).where(AuditLog.gmail_message_id == gmail_id)
                                  .order_by(AuditLog.id)))  # fmt: skip
        return {
            "id": gmail_id, "from": msg.sender, "to": msg.to, "subject": msg.subject,
            "body": msg.body, "received_at": msg.received_at.isoformat(),
            "actions": [_action(a) for a in acts],
            "audit": [_audit(x) for x in logs],
        }  # fmt: skip

    @app.get("/api/actions", dependencies=[Depends(guard)])
    def actions(status_filter: Literal["pending", "all"] = "pending") -> dict:
        r = rt()
        assert r.app is not None
        with r.app.services.session_factory() as s:
            q = select(Action).order_by(Action.id.desc())
            if status_filter == "pending":
                q = q.where(Action.status == "pending")
            acts = list(s.scalars(q.limit(200)))
        subjects = {}
        for a in acts:
            if a.gmail_message_id not in subjects:
                try:
                    m = r.app.gmail.get_message(a.gmail_message_id)
                    subjects[a.gmail_message_id] = (m.subject, m.sender)
                except ToolError:
                    subjects[a.gmail_message_id] = (None, None)
        return {"actions": [
            {**_action(a), "email_subject": subjects[a.gmail_message_id][0],
             "email_from": subjects[a.gmail_message_id][1]}
            for a in acts
        ]}  # fmt: skip

    @app.get("/api/tracker", dependencies=[Depends(guard)])
    def tracker() -> dict:
        r = rt()
        assert r.app is not None
        with r.app.services.session_factory() as s:
            apps = list(s.scalars(select(Application).order_by(Application.updated_at.desc())))
            return {"applications": [{
                "id": a.id, "company": a.company, "role": a.role, "status": a.status,
                "next_deadline": _iso(a.next_deadline), "interview_at": _iso(a.interview_at),
                "updated_at": _iso(a.updated_at),
                "history": [{"from": e.from_status, "to": e.to_status, "outcome": e.outcome,
                             "email_id": e.gmail_message_id, "at": _iso(e.created_at)}
                            for e in a.events],
            } for a in apps]}  # fmt: skip

    @app.get("/api/audit", dependencies=[Depends(guard)])
    def audit_log(limit: int = 100) -> dict:
        r = rt()
        assert r.app is not None
        limit = max(1, min(limit, 500))
        with r.app.services.session_factory() as s:
            rows = list(s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)))
        return {"entries": [_audit(x) for x in rows]}

    @app.get("/api/outbox", dependencies=[Depends(guard)])
    def outbox() -> dict:
        """What the (mock) side effects actually did: sent messages and calendar events."""
        r = rt()
        assert r.app is not None
        with r.app.services.session_factory() as s:
            sent = list(s.scalars(select(MockSentMessage).order_by(MockSentMessage.id.desc())))
            events = list(s.scalars(select(MockCalendarEvent)
                                    .order_by(MockCalendarEvent.start)))  # fmt: skip
        return {
            "sent": [{"to": m.to, "subject": m.subject, "body": m.body, "sent_at": _iso(m.sent_at),
                      "in_reply_to": m.in_reply_to} for m in sent],
            "events": [{"id": e.event_id, "summary": e.summary, "start": _iso(e.start),
                        "end": _iso(e.end), "link": e.link} for e in events],
        }  # fmt: skip

    @app.get("/api/evals")
    def evals() -> dict:
        """Committed eval summaries (synthetic data only), for the README-style table in the UI."""
        results = []
        for p in sorted(RESULTS.glob("*.json")):
            if p.name == "baseline.json":
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            m = data["metrics"]
            results.append({
                "name": data["name"], "model": data["model"], "dataset": data["dataset"],
                "n": m["n"], "accuracy": m["classification"]["accuracy"],
                "extraction": {k: v for k, v in m["extraction"].items() if k != "n"},
                "routing": {k: m["routing"][k] for k in ("precision", "recall")},
                "cost_per_email_usd": m["cost_latency"]["cost_per_email_usd"],
                "latency_p50_ms": m["cost_latency"]["latency_p50_ms"],
                "latency_p95_ms": m["cost_latency"]["latency_p95_ms"],
            })  # fmt: skip
        return {"results": results}

    # --- write (rate-limited) ---------------------------------------------------------------

    @app.post("/api/sync", dependencies=[Depends(limited)])
    def sync() -> dict:
        r = rt()
        assert r.app is not None
        batch = (r.settings.demo.sync_batch if r.mode is Mode.DEMO
                 else r.settings.personal.max_emails_per_sync)  # fmt: skip
        with r.lock:
            report = sync_inbox(r.app.services, r.app.gmail, r.app.graph, limit=batch)
        return asdict(report)

    def _decide(action_id: int, body: Decision, decision: str) -> dict:
        r = rt()
        assert r.app is not None
        with r.lock:
            try:
                out = decide_and_resume(r.app.services, r.app.graph, action_id,
                                        decision=decision, decided_by=r.decided_by,
                                        expected_hash=body.payload_hash)  # fmt: skip
            except approvals.ApprovalError as e:
                code = 404 if "not found" in str(e) else status.HTTP_409_CONFLICT
                raise HTTPException(code, str(e)) from None
        results = (out or {}).get("execution_results", [])
        return {"action_id": action_id, "decision": decision, "resumed": out is not None,
                "execution_results": results}  # fmt: skip

    @app.post("/api/actions/{action_id}/approve", dependencies=[Depends(limited)])
    def approve(action_id: int, body: Decision) -> dict:
        return _decide(action_id, body, "approved")

    @app.post("/api/actions/{action_id}/reject", dependencies=[Depends(limited)])
    def reject(action_id: int, body: Decision) -> dict:
        return _decide(action_id, body, "rejected")

    @app.put("/api/actions/{action_id}", dependencies=[Depends(limited)])
    def edit(action_id: int, body: EditBody) -> dict:
        r = rt()
        assert r.app is not None
        with r.lock, r.app.services.session_factory() as s, s.begin():
            try:
                updated = approvals.edit(s, action_id, body.payload, edited_by=r.decided_by)
            except approvals.ApprovalError as e:
                code = 404 if "not found" in str(e) else status.HTTP_409_CONFLICT
                raise HTTPException(code, str(e)) from None
            except ValueError as e:  # payload failed validation
                raise HTTPException(422, f"invalid payload: {type(e).__name__}") from None
            return _action(updated)

    @app.post("/api/demo/reset", dependencies=[Depends(limited)])
    def reset() -> dict:
        try:
            rt().reset_demo()
        except DemoIsolationError as e:
            raise HTTPException(status.HTTP_403_FORBIDDEN, str(e)) from None
        return {"ok": True}

    # --- frontend --------------------------------------------------------------------------

    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(404)
            candidate = (WEB_DIST / path).resolve()
            if path and candidate.is_file() and WEB_DIST.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(WEB_DIST / "index.html")

    return app


def _action(a: Action) -> dict:
    return {
        "id": a.id, "email_id": a.gmail_message_id, "type": a.type, "version": a.version,
        "payload_hash": a.payload_hash, "status": a.status, "needs_review": a.needs_review,
        "review_note": a.review_note, "payload": a.payload, "created_at": _iso(a.created_at),
    }  # fmt: skip


def _audit(x: AuditLog) -> dict:
    return {"id": x.id, "at": _iso(x.at), "actor": x.actor, "event": x.event,
            "email_id": x.gmail_message_id, "action_id": x.action_id,
            "details": x.details}  # fmt: skip


app = create_app()
