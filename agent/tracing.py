"""LLM call tracing (Langfuse) with an allowlist of sanitised fields.

Privacy rule: no prompt, email, draft, or output text ever leaves the process. A trace carries
only the fields in `TRACE_FIELDS` (node, model, token counts, cost, latency, prompt version, stop
reason) plus the exception *class name* on failure. A `mask` function on the Langfuse client drops
any input/output payload as a second line of defence, and `should_export_span` drops spans created
by other libraries (e.g. the Anthropic SDK's own OpenTelemetry spans).

Tracing is on when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (env or .env) and
HUNT_TRACING is not "off". Otherwise every call goes to a no-op tracer, so nothing here is
required to run the agent, tests, or evals offline.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol

from dotenv import load_dotenv

if TYPE_CHECKING:
    from agent.llm import LLMUsage

TRACE_FIELDS = (
    "node", "provider", "model", "prompt_version", "input_tokens", "output_tokens",
    "cache_read_tokens", "cache_write_tokens", "latency_ms", "cost_usd", "stop_reason",
    "fell_back",
)  # fmt: skip


def sanitized(usage: LLMUsage | None) -> dict[str, Any]:
    """The only per-call data that may be sent to a tracing backend."""
    if usage is None:
        return {}
    data = usage.model_dump()
    return {k: data[k] for k in TRACE_FIELDS if k in data}


def email_ref(email_id: str) -> str:
    """Stable, non-reversible reference for grouping one email's calls into a trace."""
    return hashlib.sha256(email_id.encode()).hexdigest()[:16]


class Span(Protocol):
    def end(self, usage: LLMUsage | None, error: BaseException | None = None) -> None: ...


class Tracer(Protocol):
    def llm_call(self, node: str, model: str) -> Span: ...

    def email(self, email_id: str) -> Any: ...  # context manager grouping calls per email

    def flush(self) -> None: ...


# --- no-op -------------------------------------------------------------------------------------


class _NoopSpan:
    def end(self, usage: LLMUsage | None, error: BaseException | None = None) -> None:
        return None


class NoopTracer:
    def llm_call(self, node: str, model: str) -> Span:
        return _NoopSpan()

    @contextmanager
    def email(self, email_id: str) -> Iterator[None]:
        yield

    def flush(self) -> None:
        return None


# --- in-memory (tests) -------------------------------------------------------------------------


@dataclass
class RecordingTracer:
    """Collects exactly what would be sent to the backend. Used by tests to prove sanitisation."""

    records: list[dict[str, Any]] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)

    def llm_call(self, node: str, model: str) -> Span:
        tracer = self

        class _Span:
            def end(self, usage: LLMUsage | None, error: BaseException | None = None) -> None:
                rec = {"name": f"llm.{node}", "model": model, **sanitized(usage)}
                if error is not None:
                    rec["error"] = type(error).__name__
                tracer.records.append(rec)

        return _Span()

    @contextmanager
    def email(self, email_id: str) -> Iterator[None]:
        self.emails.append(email_ref(email_id))
        yield

    def flush(self) -> None:
        return None


# --- Langfuse ----------------------------------------------------------------------------------


def _drop_payload(*, data: Any, **_: Any) -> Any:
    """Langfuse mask hook: never export input/output bodies."""
    return None


LANGFUSE_SCOPE = "langfuse-sdk"


def _only_our_spans(span: Any) -> bool:
    """Export only spans this module creates.

    Other libraries emit OpenTelemetry spans too; the Anthropic SDK, for example, adds an
    `anthropic.messages.create` span with account/workspace ids and a second copy of the cost.
    Those bypass `TRACE_FIELDS`, so they are dropped here (allowlist by instrumentation scope).
    """
    scope = getattr(span, "instrumentation_scope", None)
    return getattr(scope, "name", None) == LANGFUSE_SCOPE


class _LangfuseSpan:
    def __init__(self, observation: Any) -> None:
        self._obs = observation

    def end(self, usage: LLMUsage | None, error: BaseException | None = None) -> None:
        meta = sanitized(usage)
        update: dict[str, Any] = {"metadata": meta}
        if usage is not None:
            update["model"] = usage.model
            update["usage_details"] = {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read_input_tokens": usage.cache_read_tokens,
                "cache_creation_input_tokens": usage.cache_write_tokens,
            }
            if usage.cost_usd is not None:
                update["cost_details"] = {"total": usage.cost_usd}
        if error is not None:
            update["level"] = "ERROR"
            update["status_message"] = type(error).__name__
        self._obs.update(**update)
        self._obs.end()


class LangfuseTracer:
    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            from langfuse import Langfuse  # imported lazily: only needed when tracing is on

            client = Langfuse(
                mask=_drop_payload,
                should_export_span=_only_our_spans,
                environment=os.getenv("HUNT_ENV", "development"),
            )
        self._client = client

    def llm_call(self, node: str, model: str) -> Span:
        obs = self._client.start_observation(
            name=f"llm.{node}", as_type="generation", model=model, metadata={"node": node}
        )
        return _LangfuseSpan(obs)

    @contextmanager
    def email(self, email_id: str) -> Iterator[None]:
        with self._client.start_as_current_observation(
            name="process_email", as_type="chain", metadata={"email_ref": email_ref(email_id)}
        ):
            yield

    def flush(self) -> None:
        self._client.flush()


def tracing_configured() -> bool:
    load_dotenv()
    if os.getenv("HUNT_TRACING", "").lower() == "off":
        return False
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


@lru_cache(maxsize=1)
def get_tracer() -> Tracer:
    return LangfuseTracer() if tracing_configured() else NoopTracer()
