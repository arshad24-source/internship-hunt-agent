"""CLI commands for the Phase 2 workflow (mock Gmail/Calendar, real DB, approvals)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy import select

from agent import approvals
from agent.inbox import decide_and_resume, resume, sync_inbox
from agent.services import open_app, use_google_backends
from db.models import Action, Application, AuditLog, ProcessedEmail
from db.session import as_aware, database_url
from evals.generate import DEFAULT_OUT
from mcp_server.backends import seed_mock_inbox


def _require_postgres() -> None:
    """Paused graphs must survive between CLI processes, which needs the Postgres checkpointer."""
    if not database_url().startswith("postgresql"):
        raise SystemExit(
            "this command needs Postgres (DATABASE_URL=postgresql+psycopg://...). "
            "Start it with `docker compose up -d db`, then `uv run alembic upgrade head`."
        )


def _load_dataset(path: Path, limit: int | None):
    from agent.__main__ import load_emails

    return load_emails(path, limit=limit)


def cmd_seed_inbox(args: argparse.Namespace) -> int:
    with open_app(fake_llm=True) as app:
        records = _load_dataset(args.input, args.limit)
        added = seed_mock_inbox(app.services.session_factory, records)
    print(f"mock inbox: {added} new message(s) added")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    _require_postgres()
    with open_app(fake_llm=args.fake_llm) as app:
        limit = args.limit
        if limit is None and use_google_backends():
            limit = app.services.settings.personal.max_emails_per_sync  # cap on *new* emails
        report = sync_inbox(app.services, app.gmail, app.graph, limit=limit)
    print(f"processed {len(report.picked_up)} new email(s); {report.skipped_duplicates} already "
          f"processed; {len(report.awaiting_approval)} awaiting approval; "
          f"{len(report.failed)} failed")  # fmt: skip
    if report.awaiting_approval:
        print("review with:  python -m agent queue")
    return 0


def _resolve_hash(action: Action, prefix: str) -> str:
    if len(prefix) < 8 or not action.payload_hash.startswith(prefix):
        raise SystemExit(
            f"hash {prefix!r} doesn't match action {action.id} (v{action.version}); "
            "it may have changed. Run `queue` again and review it."
        )
    return action.payload_hash


def cmd_queue(args: argparse.Namespace) -> int:
    with open_app(fake_llm=True) as app, app.services.session_factory() as s:
        pending = approvals.pending_actions(s)
        if not pending:
            print("nothing waiting for approval")
            return 0
        for a in pending:
            flag = "  [NEEDS REVIEW]" if a.needs_review else ""
            print(f"#{a.id}  {a.type}  v{a.version}  hash {a.payload_hash[:12]}  "
                  f"email {a.gmail_message_id}{flag}")  # fmt: skip
            if a.review_note:
                print(f"    note: {a.review_note}")
            for k, v in a.payload.items():
                text = str(v).replace("\n", "\n        ")
                print(f"    {k}: {text}")
            print()
    print("approve:  python -m agent approve <id> --hash <hash>   (or reject / edit)")
    return 0


def _decide(args: argparse.Namespace, decision: str) -> int:
    _require_postgres()
    with open_app(fake_llm=True) as app:
        with app.services.session_factory() as s:
            action = s.get(Action, args.action_id)
            if action is None:
                raise SystemExit(f"no action #{args.action_id}")
            full = _resolve_hash(action, args.hash)
        try:
            out = decide_and_resume(app.services, app.graph, args.action_id, decision=decision,
                                    decided_by=args.by, expected_hash=full)  # fmt: skip
        except approvals.ApprovalError as e:
            raise SystemExit(f"refused: {e}") from None
    print(f"action #{args.action_id} {decision}")
    if out is not None:
        for r in out.get("execution_results", []):
            print(f"  executed #{r['action_id']}: {r['status']}")
    return 0


def cmd_approve(args):
    return _decide(args, "approved")


def cmd_reject(args):
    return _decide(args, "rejected")


def cmd_edit(args: argparse.Namespace) -> int:
    with open_app(fake_llm=True) as app, app.services.session_factory() as s, s.begin():
        action = s.get(Action, args.action_id)
        if action is None:
            raise SystemExit(f"no action #{args.action_id}")
        payload = dict(action.payload)
        for field in ("subject", "summary", "to"):
            if getattr(args, field, None):
                payload[field] = getattr(args, field)
        if args.body_file:
            payload["body"] = Path(args.body_file).read_text(encoding="utf-8").strip()
        try:
            updated = approvals.edit(s, action.id, payload, edited_by=args.by)
        except approvals.ApprovalError as e:
            raise SystemExit(f"refused: {e}") from None
        print(f"action #{updated.id} is now v{updated.version}, hash {updated.payload_hash[:12]}; "
              "it needs a fresh approval")  # fmt: skip
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    """Re-run pending graph threads (e.g. after a crash) and reconcile unknown outcomes."""
    _require_postgres()
    with open_app(fake_llm=args.fake_llm) as app:
        reconciled = app.services.executor.reconcile_unknown(actor="system")
        with app.services.session_factory() as s:
            waiting = list(s.scalars(select(ProcessedEmail.gmail_message_id).where(
                ProcessedEmail.status.in_(["awaiting_approval", "needs_attention"]))))  # fmt: skip
        for gmail_id in waiting:
            with app.services.session_factory() as s:
                if approvals.pending_actions(s, gmail_id):
                    continue
            resume(app.services, app.graph, gmail_id)
    print(f"reconciled {len(reconciled)} uncertain action(s); resumed {len(waiting)} email(s)")
    return 0


def cmd_tracker(args: argparse.Namespace) -> int:
    with open_app(fake_llm=True) as app, app.services.session_factory() as s:
        apps = list(s.scalars(select(Application).order_by(Application.updated_at.desc())))
        if not apps:
            print("tracker is empty")
        for a in apps:
            when = as_aware(a.interview_at) or as_aware(a.next_deadline)
            print(f"{a.status:<18} {a.company:<24} {a.role:<32} {when.isoformat() if when else ''}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    with open_app(fake_llm=True) as app, app.services.session_factory() as s:
        rows = list(s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(args.limit)))
        for r in reversed(rows):
            at = as_aware(r.at).isoformat(timespec="seconds")
            ids = f"{r.gmail_message_id or '':<10} {r.action_id or '':<5}"
            print(f"{at}  {r.actor:<16} {r.event:<22} {ids} {json.dumps(r.details)}")
    return 0


def cmd_google_login(args: argparse.Namespace) -> int:
    from agent.mode import DemoIsolationError
    from mcp_server.google_auth import GoogleAuthError, login

    try:
        address = login()
    except (GoogleAuthError, DemoIsolationError) as e:
        raise SystemExit(f"Google sign-in failed: {e}") from None
    print(f"connected to Google as {address}. Token saved in data/private/ (gitignored).")
    return 0


def cmd_google_status(args: argparse.Namespace) -> int:
    from agent.config import get_settings
    from agent.mode import DemoIsolationError
    from mcp_server.google_auth import GoogleAuthError, load_credentials

    try:
        _, address = load_credentials()
    except (GoogleAuthError, DemoIsolationError) as e:
        print(f"not connected: {e}")
        return 1
    cfg = get_settings().personal
    print(
        f"connected as {address}\n  reads:  {cfg.gmail_query} (max {cfg.max_emails_per_sync}"
        f" per sync)\n  replies: {cfg.reply_mode} mode\n  calendar: {cfg.calendar_id}"
    )
    return 0


def register(sub) -> None:
    sub.add_parser("google-login", help="personal mode: connect your Google account"
                   ).set_defaults(func=cmd_google_login)  # fmt: skip
    sub.add_parser("google-status", help="personal mode: show the connected Google account"
                   ).set_defaults(func=cmd_google_status)  # fmt: skip

    p = sub.add_parser("seed-inbox", help="load synthetic emails into the mock Gmail inbox")
    p.add_argument("--input", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_seed_inbox)

    p = sub.add_parser("sync", help="process new inbox emails up to the approval step")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fake-llm", action="store_true")
    p.set_defaults(func=cmd_sync)

    sub.add_parser("queue", help="show actions waiting for approval").set_defaults(func=cmd_queue)

    for name, func in (("approve", cmd_approve), ("reject", cmd_reject)):
        p = sub.add_parser(name, help=f"{name} a proposed action")
        p.add_argument("action_id", type=int)
        p.add_argument("--hash", required=True, help="hash prefix shown by `queue` (8+ chars)")
        p.add_argument("--by", default="owner", help="who is deciding (recorded in the audit log)")
        p.set_defaults(func=func)

    p = sub.add_parser("edit", help="edit a proposed action (creates a new version)")
    p.add_argument("action_id", type=int)
    p.add_argument("--subject")
    p.add_argument("--summary")
    p.add_argument("--to")
    p.add_argument("--body-file")
    p.add_argument("--by", default="owner")
    p.set_defaults(func=cmd_edit)

    p = sub.add_parser("resume", help="resume paused emails and reconcile uncertain actions")
    p.add_argument("--fake-llm", action="store_true")
    p.set_defaults(func=cmd_resume)

    sub.add_parser("tracker", help="show the application tracker").set_defaults(func=cmd_tracker)
    p = sub.add_parser("audit", help="show recent audit log entries")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=cmd_audit)
