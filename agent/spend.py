"""Hard daily LLM spend cap (demo mode).

`SpendCappedLLM` wraps a real LLM client. Before each call it checks today's recorded spend; once
the cap is reached it routes calls to a zero-cost fallback (the keyword baseline) instead of
raising, so the public demo keeps working without spending more. Spend is stored per UTC day in
the `llm_spend` table, so restarting the process doesn't reset the cap.

The check is "spent so far >= cap" before a call, so a single in-flight call can overshoot the
cap by at most one call's cost. Calls are serialised by the API's workflow lock.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TypeVar

from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from agent.config import NodeName
from agent.llm import LLMClient, LLMError, LLMUsage
from agent.prompt_loader import RenderedPrompt
from db.models import LLMSpend

T = TypeVar("T", bound=BaseModel)


def utc_day(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%d")


class SpendLedger:
    def __init__(self, session_factory: sessionmaker[Session],
                 clock: Callable[[], datetime] | None = None) -> None:  # fmt: skip
        self._sf = session_factory
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()

    def spent_today(self) -> float:
        with self._sf() as s:
            row = s.get(LLMSpend, utc_day(self._clock()))
            return row.usd if row else 0.0

    def record(self, usage: LLMUsage | None) -> None:
        if usage is None:
            return
        with self._lock, self._sf() as s, s.begin():
            day = utc_day(self._clock())
            row = s.get(LLMSpend, day)
            if row is None:
                row = LLMSpend(day=day, usd=0.0, calls=0)
                s.add(row)
            # An unpriced call is charged conservatively so it can't bypass the cap.
            row.usd = (row.usd or 0.0) + (usage.cost_usd if usage.cost_usd is not None else 0.01)
            row.calls = (row.calls or 0) + 1


class SpendCappedLLM:
    def __init__(self, inner: LLMClient, fallback: LLMClient, ledger: SpendLedger,
                 cap_usd: float) -> None:  # fmt: skip
        self.inner, self.fallback, self.ledger, self.cap_usd = inner, fallback, ledger, cap_usd

    def cap_reached(self) -> bool:
        return self.ledger.spent_today() >= self.cap_usd

    def structured(
        self, node: NodeName, schema: type[T], prompt: RenderedPrompt
    ) -> tuple[T, LLMUsage]:
        if self.cap_reached():
            return self.fallback.structured(node, schema, prompt)
        try:
            parsed, usage = self.inner.structured(node, schema, prompt)
        except LLMError as e:
            self.ledger.record(e.usage)  # failed calls still cost money
            raise
        self.ledger.record(usage)
        return parsed, usage
