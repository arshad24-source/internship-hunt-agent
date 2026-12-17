"""Phase 2: MCP server tool surface and permission enforcement (in-process MCP client)."""

from __future__ import annotations

import asyncio
import json

from mcp import Client

from agent import approvals
from agent.inbox import sync_inbox
from evals.generate import generate
from mcp_server.backends import seed_mock_inbox
from mcp_server.server import TOOL_NAMES, UNTRUSTED_NOTE, build_server


def call(server, name: str, args: dict | None = None):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, args or {})

    return asyncio.run(go())


def data(result) -> dict:
    return json.loads(result.content[0].text)


def list_names(server) -> set[str]:
    async def go():
        async with Client(server) as c:
            return {t.name for t in (await c.list_tools()).tools}

    return asyncio.run(go())


def test_exact_tool_surface(make_env) -> None:
    env = make_env()
    names = list_names(build_server(env.svc, env.gmail, env.calendar))
    assert names == set(TOOL_NAMES)
    for forbidden in ("send", "approve", "delete", "archive", "label", "trash", "modify"):
        assert not any(forbidden in n and n != "execute_approved_action" for n in names), forbidden


def test_get_email_marks_content_untrusted(make_env) -> None:
    env = make_env()
    rec = generate(42, 300)[0]
    seed_mock_inbox(env.sf, [rec])
    out = data(call(build_server(env.svc, env.gmail, env.calendar), "get_email",
                    {"message_id": rec.id}))  # fmt: skip
    assert out["untrusted_content_note"] == UNTRUSTED_NOTE and out["body"] == rec.body


def test_list_new_emails_excludes_processed(make_env) -> None:
    env = make_env()
    recs = generate(42, 300)[:3]
    seed_mock_inbox(env.sf, recs)
    server = build_server(env.svc, env.gmail, env.calendar)
    assert len(data(call(server, "list_new_emails"))["message_ids"]) == 3
    sync_inbox(env.svc, env.gmail, env.graph, limit=1)
    assert len(data(call(server, "list_new_emails"))["message_ids"]) == 2


def test_execute_refuses_unapproved_action(make_env) -> None:
    env = make_env()
    seed_mock_inbox(env.sf, [r for r in generate(42, 300) if r.gold.label.value == "offer"][:1])
    sync_inbox(env.svc, env.gmail, env.graph)
    server = build_server(env.svc, env.gmail, env.calendar)
    pending = data(call(server, "list_pending_actions"))["pending"]
    assert pending
    result = call(server, "execute_approved_action", {"action_id": pending[0]["action_id"]})
    assert result.is_error and "refused" in result.content[0].text
    assert env.gmail.sent_count() == 0 and env.calendar.list_events() == []


def test_execute_works_after_human_approval(make_env) -> None:
    env = make_env()
    seed_mock_inbox(env.sf, [r for r in generate(42, 300) if r.gold.label.value == "offer"][:1])
    sync_inbox(env.svc, env.gmail, env.graph)
    with env.sf() as s, s.begin():
        a = next(x for x in approvals.pending_actions(s) if x.type == "send_email")
        approvals.decide(s, a.id, decision="approved", decided_by="owner",
                         expected_hash=a.payload_hash)  # fmt: skip
    server = build_server(env.svc, env.gmail, env.calendar)
    out = data(call(server, "execute_approved_action", {"action_id": a.id}))
    assert out["status"] == "executed" and env.gmail.sent_count() == 1
    again = data(call(server, "execute_approved_action", {"action_id": a.id}))
    assert again["status"] == "already_executed" and env.gmail.sent_count() == 1
