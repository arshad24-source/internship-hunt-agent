"""Google OAuth for personal mode: minimum scopes, local token storage, and an account allowlist.

- Scopes are the four CLAUDE.md allows. Nothing here can delete, archive or label mail.
- The OAuth client file and the refresh token live in `data/private/` (gitignored). Neither is
  printed or logged.
- Every load checks the signed-in address against HUNT_ALLOWED_GOOGLE_ACCOUNTS. Google's
  "Testing" publishing status is a second allowlist enforced on Google's side.
- `require_personal_mode()` runs first, so demo mode can never read the token.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent.config import REPO_ROOT
from agent.mode import require_personal_mode

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.events",
]

PRIVATE_DIR = REPO_ROOT / "data" / "private"


class GoogleAuthError(RuntimeError):
    """Not connected, or connected as an account that isn't allowed."""


def _path(env: str, default: str) -> Path:
    load_dotenv()
    raw = os.getenv(env)
    return Path(raw) if raw else PRIVATE_DIR / default


def client_secret_path() -> Path:
    return _path("GOOGLE_CLIENT_SECRET_FILE", "google_client_secret.json")


def token_path() -> Path:
    return _path("GOOGLE_TOKEN_FILE", "google_token.json")


def allowed_accounts() -> set[str]:
    load_dotenv()
    raw = os.getenv("HUNT_ALLOWED_GOOGLE_ACCOUNTS", "")
    return {a.strip().lower() for a in raw.split(",") if a.strip()}


def check_allowed(address: str) -> str:
    allowed = allowed_accounts()
    if not allowed:
        raise GoogleAuthError("HUNT_ALLOWED_GOOGLE_ACCOUNTS is empty; add your address to .env")
    if address.strip().lower() not in allowed:
        raise GoogleAuthError("this Google account is not in HUNT_ALLOWED_GOOGLE_ACCOUNTS")
    return address


def _save(creds: Any) -> None:
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(creds.to_json(), encoding="utf-8")
    try:
        os.chmod(path, 0o600)  # best effort; Windows ignores most of this
    except OSError:
        pass


def account_address(creds: Any) -> str:
    from googleapiclient.discovery import build

    svc = build("gmail", "v1", credentials=creds, cache_discovery=False)
    return svc.users().getProfile(userId="me").execute()["emailAddress"]


def login() -> str:
    """Browser sign-in. Saves the token only if the account is allowlisted. Returns the address."""
    require_personal_mode("Google sign-in")
    from google_auth_oauthlib.flow import InstalledAppFlow

    secret = client_secret_path()
    if not secret.exists():
        raise GoogleAuthError(f"OAuth client file not found at {secret}")
    flow = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES)
    creds = flow.run_local_server(port=0, open_browser=True,
                                  authorization_prompt_message="Opening browser for Google "
                                  "sign-in...", success_message="Signed in. You can close this "
                                  "tab.")  # fmt: skip
    address = check_allowed(account_address(creds))
    _save(creds)
    return address


def load_credentials() -> tuple[Any, str]:
    """Load (and refresh) the saved token. Returns (credentials, allowlisted address)."""
    require_personal_mode("Google credentials")
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    path = token_path()
    if not path.exists():
        raise GoogleAuthError("not connected to Google; run: python -m agent google-login")
    creds = Credentials.from_authorized_user_file(str(path), SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            _save(creds)
        else:
            raise GoogleAuthError("Google token is invalid; run: python -m agent google-login")
    return creds, check_allowed(account_address(creds))
