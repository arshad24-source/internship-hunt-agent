"""Request guards: bearer-token auth (personal mode) and a per-client rate limit."""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


def check_token(request: Request) -> None:
    """Personal mode: every /api call (except health) needs `Authorization: Bearer <token>`."""
    expected = os.getenv("HUNT_API_TOKEN", "")
    header = request.headers.get("authorization", "")
    given = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
    if not expected or not given or not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid token",
                            headers={"WWW-Authenticate": "Bearer"})  # fmt: skip


def client_key(request: Request) -> str:
    # Behind a trusted proxy (Render, Fly), the first X-Forwarded-For hop is the client.
    if os.getenv("HUNT_TRUST_PROXY") == "1":
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Sliding one-minute window per client. In-memory: fine for a single-instance demo."""

    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.per_minute = per_minute
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        now = self._clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_minute:
                retry = max(1, int(60 - (now - q[0])))
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded",
                                    headers={"Retry-After": str(retry)})  # fmt: skip
            q.append(now)
