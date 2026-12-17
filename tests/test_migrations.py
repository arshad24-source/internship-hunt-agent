"""Phase 2: Alembic migrations build the same schema as the models (no drift)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext

from db.models import Base
from db.session import make_engine

REPO = Path(__file__).resolve().parent.parent


def _upgrade_and_diff(url: str) -> list:
    cfg = Config(str(REPO / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO / "db" / "migrations"))
    cfg.attributes["database_url"] = url
    command.upgrade(cfg, "head")
    engine = make_engine(url)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    return diff


def test_sqlite_migrations_match_models(tmp_path) -> None:
    assert _upgrade_and_diff(f"sqlite:///{tmp_path / 'm.db'}") == []


@pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="set TEST_POSTGRES_URL to run against a throwaway Postgres database",
)
def test_postgres_migrations_match_models() -> None:
    assert _upgrade_and_diff(os.environ["TEST_POSTGRES_URL"]) == []
