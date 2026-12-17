"""Phase 4: HTTP API, approval integrity over HTTP, rate limits, demo isolation, spend cap."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.llm import FakeLLM, LLMUsage
from agent.prompt_loader import RenderedPrompt
from agent.schemas import Classification
from agent.spend import SpendCappedLLM, SpendLedger
from api.main import create_app
from api.runtime import DemoIsolationError, Mode, Runtime, demo_database_url, require_personal_mode
from db.models import Base
from db.session import make_engine, make_session_factory


def _runtime(tmp_path: Path, mode: Mode = Mode.DEMO, **demo_overrides) -> Runtime:
    rt = Runtime.from_env(mode=mode, db_url=f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    if demo_overrides:
        demo = rt.settings.demo.model_copy(update=demo_overrides)
        rt.settings = rt.settings.model_copy(update={"demo": demo})
    return rt


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("HUNT_MODE", "demo")
    monkeypatch.delenv("HUNT_DEMO_LLM", raising=False)
    with TestClient(create_app(_runtime(tmp_path))) as client:
        yield client


def _pending(client) -> list[dict]:
    return client.get("/api/actions").json()["actions"]


class TestReadEndpoints:
    def test_health_and_meta(self, demo) -> None:
        assert demo.get("/api/health").json() == {"ok": True}
        meta = demo.get("/api/meta").json()
        assert meta["mode"] == "demo" and meta["llm"] == "baseline"
        assert meta["daily_spend_cap_usd"] > 0

    def test_seeded_inbox_is_synthetic_and_unprocessed(self, demo, settings) -> None:
        data = demo.get("/api/emails").json()
        assert len(data["emails"]) == settings.demo.inbox_size
        assert data["unprocessed"] == settings.demo.inbox_size
        assert all(e["from"].endswith(".example") for e in data["emails"])

    def test_security_headers(self, demo) -> None:
        r = demo.get("/api/health")
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"


class TestApprovalOverHttp:
    def test_sync_proposes_but_does_not_act(self, demo, settings) -> None:
        report = demo.post("/api/sync").json()
        assert len(report["picked_up"]) == settings.demo.sync_batch
        assert _pending(demo), "expected proposals awaiting approval"
        out = demo.get("/api/outbox").json()
        assert out == {"sent": [], "events": []}

    def test_second_sync_skips_processed(self, demo) -> None:
        first = demo.post("/api/sync").json()
        second = demo.post("/api/sync").json()
        assert not set(first["picked_up"]) & set(second["picked_up"])

    def test_approve_requires_matching_hash_then_executes_once(self, demo) -> None:
        demo.post("/api/sync")
        action = next(a for a in _pending(demo) if a["type"] == "send_email")
        wrong = "0" * 64
        r = demo.post(f"/api/actions/{action['id']}/approve", json={"payload_hash": wrong})
        assert r.status_code == 409
        assert demo.get("/api/outbox").json()["sent"] == []

        ok = demo.post(f"/api/actions/{action['id']}/approve",
                       json={"payload_hash": action["payload_hash"]})  # fmt: skip
        assert ok.status_code == 200

        # Replay is refused.
        again = demo.post(f"/api/actions/{action['id']}/approve",
                          json={"payload_hash": action["payload_hash"]})  # fmt: skip
        assert again.status_code == 409

    def test_all_approved_email_executes_side_effects(self, demo) -> None:
        demo.post("/api/sync")
        email_id = _pending(demo)[0]["email_id"]
        for a in [a for a in _pending(demo) if a["email_id"] == email_id]:
            r = demo.post(f"/api/actions/{a['id']}/approve",
                          json={"payload_hash": a["payload_hash"]})  # fmt: skip
            assert r.status_code == 200
        detail = demo.get(f"/api/emails/{email_id}").json()
        assert detail["actions"] and all(a["status"] == "executed" for a in detail["actions"])
        out = demo.get("/api/outbox").json()
        n_send = sum(a["type"] == "send_email" for a in detail["actions"])
        n_event = sum(a["type"] == "create_event" for a in detail["actions"])
        assert len(out["sent"]) == n_send and len(out["events"]) == n_event

    def test_edit_invalidates_shown_hash(self, demo) -> None:
        demo.post("/api/sync")
        a = next(a for a in _pending(demo) if a["type"] == "send_email")
        new_payload = {**a["payload"], "body": "Thanks! Edited by a human.\n\nSam Tan"}
        edited = demo.put(f"/api/actions/{a['id']}", json={"payload": new_payload}).json()
        assert edited["version"] == a["version"] + 1
        assert edited["payload_hash"] != a["payload_hash"]
        stale = demo.post(f"/api/actions/{a['id']}/approve",
                          json={"payload_hash": a["payload_hash"]})  # fmt: skip
        assert stale.status_code == 409
        fresh = demo.post(f"/api/actions/{a['id']}/approve",
                          json={"payload_hash": edited["payload_hash"]})  # fmt: skip
        assert fresh.status_code == 200

    def test_invalid_edit_rejected(self, demo) -> None:
        demo.post("/api/sync")
        a = next(a for a in _pending(demo) if a["type"] == "send_email")
        r = demo.put(f"/api/actions/{a['id']}", json={"payload": {"to": "x"}})
        assert r.status_code == 422

    def test_unknown_action_404(self, demo) -> None:
        r = demo.post("/api/actions/99999/approve", json={"payload_hash": "a" * 64})
        assert r.status_code == 404

    def test_no_direct_side_effect_endpoints(self, demo) -> None:
        paths = {getattr(r, "path", "") for r in demo.app.routes}
        for p in paths:
            assert "send" not in p and "calendar" not in p and "delete" not in p

    def test_reject_resolves_without_side_effects(self, demo) -> None:
        demo.post("/api/sync")
        email_id = _pending(demo)[0]["email_id"]
        for a in [a for a in _pending(demo) if a["email_id"] == email_id]:
            demo.post(f"/api/actions/{a['id']}/reject", json={"payload_hash": a["payload_hash"]})
        assert demo.get("/api/outbox").json() == {"sent": [], "events": []}


class TestDemoControls:
    def test_reset_restores_fresh_inbox(self, demo) -> None:
        demo.post("/api/sync")
        assert demo.post("/api/demo/reset").json() == {"ok": True}
        assert demo.get("/api/emails").json()["unprocessed"] > 0
        assert _pending(demo) == []

    def test_rate_limit(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("HUNT_MODE", "demo")
        with TestClient(create_app(_runtime(tmp_path, rate_limit_per_minute=2))) as c:
            assert c.post("/api/sync").status_code == 200
            assert c.post("/api/sync").status_code == 200
            r = c.post("/api/sync")
            assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
            assert c.get("/api/emails").status_code == 200  # reads aren't limited


class TestDemoIsolation:
    def test_demo_db_cannot_be_personal_db(self, monkeypatch) -> None:
        monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://me:pw@db/personal")
        monkeypatch.setenv("DEMO_DATABASE_URL", "postgresql+psycopg://me:pw@db/personal")
        with pytest.raises(DemoIsolationError):
            demo_database_url()

    def test_personal_resources_refused_in_demo(self, monkeypatch) -> None:
        monkeypatch.setenv("HUNT_MODE", "demo")
        with pytest.raises(DemoIsolationError):
            require_personal_mode("Gmail OAuth token")

    def test_demo_refuses_non_mock_backends(self, tmp_path, monkeypatch) -> None:
        import api.runtime as runtime_mod

        real_open_app = runtime_mod.open_app

        class RealLookingGmail:
            pass

        from contextlib import contextmanager

        @contextmanager
        def fake_open_app(**kw):
            with real_open_app(**kw) as app:
                app.gmail = RealLookingGmail()
                yield app

        monkeypatch.setattr(runtime_mod, "open_app", fake_open_app)
        rt = _runtime(tmp_path)
        with pytest.raises(DemoIsolationError):
            rt.start()
        rt.stop()

    def test_demo_ignores_google_credentials_in_env(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("HUNT_MODE", "demo")
        monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "should-never-be-read")
        rt = _runtime(tmp_path)
        rt.start()
        try:
            from mcp_server.backends import MockCalendar, MockGmail

            assert isinstance(rt.app.gmail, MockGmail)
            assert isinstance(rt.app.calendar, MockCalendar)
        finally:
            rt.stop()

    def test_reset_refused_in_personal_mode(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("HUNT_API_TOKEN", "t" * 32)
        rt = _runtime(tmp_path, mode=Mode.PERSONAL)
        with pytest.raises(DemoIsolationError):
            rt.reset_demo()


class TestPersonalMode:
    def test_requires_token_configured(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("HUNT_API_TOKEN", raising=False)
        with pytest.raises(SystemExit):
            _runtime(tmp_path, mode=Mode.PERSONAL)

    def test_bearer_auth(self, tmp_path, monkeypatch) -> None:
        token = "s3cret-" + "x" * 30
        monkeypatch.setenv("HUNT_API_TOKEN", token)
        monkeypatch.setenv("HUNT_PERSONAL_LLM", "baseline")
        monkeypatch.setenv("HUNT_MODE", "personal")
        monkeypatch.setenv("HUNT_BACKEND", "mock")  # no Google account in tests
        rt = _runtime(tmp_path, mode=Mode.PERSONAL)
        Base.metadata.create_all(make_engine(rt.db_url))  # personal DB is migrated separately
        with TestClient(create_app(rt)) as c:
            assert c.get("/api/health").status_code == 200
            assert c.get("/api/actions").status_code == 401
            bad = {"Authorization": "Bearer nope"}
            assert c.get("/api/actions", headers=bad).status_code == 401
            good = {"Authorization": f"Bearer {token}"}
            assert c.get("/api/actions", headers=good).status_code == 200
            assert c.post("/api/demo/reset", headers=good).status_code == 403


class TestSpendCap:
    def _prompt(self) -> RenderedPrompt:
        return RenderedPrompt(node="classify", version=1, system="s", user="u")

    def test_switches_to_fallback_at_cap_and_persists(self, tmp_path) -> None:
        engine = make_engine(f"sqlite:///{(tmp_path / 's.db').as_posix()}")
        Base.metadata.create_all(engine)
        sf = make_session_factory(engine)
        out = {"label": "other", "confidence": 0.9, "suspected_scam": False, "rationale": "x"}

        class Costly:
            calls = 0

            def structured(self, node, schema, prompt):
                Costly.calls += 1
                return schema.model_validate(out), LLMUsage(
                    node=node, provider="fake", model="m", prompt_version=1, cost_usd=0.6
                )

        fallback = FakeLLM({"classify": lambda p: out})
        llm = SpendCappedLLM(Costly(), fallback, SpendLedger(sf), cap_usd=1.0)
        for _ in range(4):
            llm.structured("classify", Classification, self._prompt())
        assert Costly.calls == 2  # 0.0 -> 0.6 -> 1.2, then capped
        assert len(fallback.calls) == 2
        # A new process (new ledger) still sees today's spend.
        assert SpendCappedLLM(Costly(), fallback, SpendLedger(sf), 1.0).cap_reached()
