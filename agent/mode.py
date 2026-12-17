"""Demo vs personal mode, and the guard every personal resource must call.

Lives here (not in api/) so backends and auth code can use it without importing the web app.
"""

from __future__ import annotations

import os
from enum import StrEnum

from dotenv import load_dotenv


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


def candidate_name(default: str) -> str:
    """Who drafts are signed as: HUNT_CANDIDATE_NAME in personal mode, the demo persona otherwise.

    The real name lives only in .env, so it never enters the repo or the public demo.
    """
    if current_mode() is Mode.PERSONAL:
        name = os.getenv("HUNT_CANDIDATE_NAME", "").strip()
        if name:
            return name[:80]
    return default
