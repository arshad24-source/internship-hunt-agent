"""Provider-agnostic structured LLM calls with per-call usage, cost and latency.

Nodes call `LLMClient.structured(node, schema, prompt)` and get back a validated Pydantic object
plus an `LLMUsage` record. The usage record holds no prompt or email content, so it's safe to
log or trace. `LLMRouter` sends a sanitised copy of it to Langfuse (see agent/tracing.py).

Which provider and model runs is decided by `config/settings.yaml` (`nodes.<node>.model` as
"<provider>:<model>"). Adding a provider means adding a `ProviderAdapter` to `PROVIDERS`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

import anthropic
import pydantic
from dotenv import load_dotenv
from pydantic import BaseModel

from agent.config import LLMConfig, ModelPricing, NodeLLMConfig, NodeName, Settings
from agent.prompt_loader import RenderedPrompt
from agent.tracing import Tracer, get_tracer

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMUsage(BaseModel):
    """Sanitised per-call metadata. Never put prompt, email or output text in here."""

    node: str
    provider: str
    model: str  # the model that actually served the call (differs after a refusal fallback)
    prompt_version: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float | None = None  # None if the serving model has no pricing entry
    stop_reason: str | None = None
    fell_back: bool = False


class LLMError(Exception):
    """Base for LLM failures nodes can handle. Carries usage so failed calls are still costed."""

    def __init__(self, message: str, node: str, usage: LLMUsage | None = None) -> None:
        super().__init__(message)
        self.node = node
        self.usage = usage


class LLMRefusalError(LLMError):
    """The model (and any fallback) declined the request."""


class LLMOutputError(LLMError):
    """The response was truncated, empty, or didn't validate against the schema."""


class LLMCallError(LLMError):
    """Transport/API failure after the SDK's own retries (auth, rate limit, 5xx, timeout)."""


@dataclass
class ProviderResult:
    parsed: BaseModel | None
    model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    fell_back: bool = False
    refusal_category: str | None = None


class ProviderAdapter(Protocol):
    def call(
        self, cfg: NodeLLMConfig, schema: type[BaseModel], system: str, user: str
    ) -> ProviderResult: ...


class LLMClient(Protocol):
    def structured(
        self, node: NodeName, schema: type[T], prompt: RenderedPrompt
    ) -> tuple[T, LLMUsage]: ...


# --- Anthropic ---------------------------------------------------------------------------------


class AnthropicAdapter:
    """Native structured outputs via `messages.parse(output_format=Schema)`.

    No temperature (current models reject non-default sampling params) and no forced tool_choice
    (rejected on Sonnet 5.5). Depth is controlled with `output_config.effort`.
    """

    def __init__(self, llm_cfg: LLMConfig, client: anthropic.Anthropic | None = None) -> None:
        if client is None:
            load_dotenv()  # ANTHROPIC_API_KEY from .env; never read keys in code
            client = anthropic.Anthropic(
                timeout=llm_cfg.timeout_seconds, max_retries=llm_cfg.max_retries
            )
        self._client = client

    def call(
        self, cfg: NodeLLMConfig, schema: type[BaseModel], system: str, user: str
    ) -> ProviderResult:
        kwargs: dict = {
            "model": cfg.model_id,
            "max_tokens": cfg.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_format": schema,
        }
        if cfg.effort:
            kwargs["output_config"] = {"effort": cfg.effort}
        if cfg.refusal_fallback:
            resp = self._client.beta.messages.parse(
                **kwargs, betas=[FALLBACK_BETA], fallbacks="default"
            )
        else:
            resp = self._client.messages.parse(**kwargs)

        usage = resp.usage
        iterations = getattr(usage, "iterations", None) or []
        stop_details = getattr(resp, "stop_details", None)
        return ProviderResult(
            parsed=resp.parsed_output
            if resp.stop_reason not in ("refusal", "max_tokens")
            else None,
            model=resp.model,
            stop_reason=resp.stop_reason,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
            fell_back=any(getattr(it, "type", None) == "fallback_message" for it in iterations),
            refusal_category=getattr(stop_details, "category", None) if stop_details else None,
        )


PROVIDERS: dict[str, Callable[[LLMConfig], ProviderAdapter]] = {
    "anthropic": AnthropicAdapter,
}


# --- Router ------------------------------------------------------------------------------------


def compute_cost(pricing: ModelPricing | None, r: ProviderResult) -> float | None:
    if pricing is None:
        return None
    return (
        r.input_tokens * pricing.input
        + r.output_tokens * pricing.output
        + r.cache_read_tokens * pricing.cache_read
        + r.cache_write_tokens * pricing.cache_write
    ) / 1_000_000


class LLMRouter:
    """Routes each node's call to the provider named in settings, and records usage."""

    def __init__(
        self,
        settings: Settings,
        adapters: dict[str, ProviderAdapter] | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._settings = settings
        self._adapters: dict[str, ProviderAdapter] = dict(adapters or {})
        self.tracer: Tracer = tracer if tracer is not None else get_tracer()

    def _adapter(self, provider: str) -> ProviderAdapter:
        if provider not in self._adapters:
            if provider not in PROVIDERS:
                raise ValueError(f"unknown LLM provider {provider!r}; known: {sorted(PROVIDERS)}")
            self._adapters[provider] = PROVIDERS[provider](self._settings.llm)
        return self._adapters[provider]

    def structured(
        self, node: NodeName, schema: type[T], prompt: RenderedPrompt
    ) -> tuple[T, LLMUsage]:
        """Every call is traced, including failures (with the error class name only)."""
        cfg = self._settings.nodes.get(node)
        span = self.tracer.llm_call(node, cfg.model)
        try:
            parsed, usage = self._structured(node, cfg, schema, prompt)
        except LLMError as e:
            span.end(e.usage, e)
            raise
        except Exception as e:
            span.end(None, e)
            raise
        span.end(usage)
        return parsed, usage

    def _structured(
        self, node: NodeName, cfg: NodeLLMConfig, schema: type[T], prompt: RenderedPrompt
    ) -> tuple[T, LLMUsage]:
        adapter = self._adapter(cfg.provider)
        start = time.perf_counter()
        try:
            result = adapter.call(cfg, schema, prompt.system, prompt.user)
        except pydantic.ValidationError as e:
            # Output parsed as JSON but broke a constraint the API schema couldn't express
            # (e.g. a max length). Report the field names only, never the values.
            fields = sorted({".".join(map(str, err["loc"])) for err in e.errors()})
            raise LLMOutputError(f"schema validation failed on {fields}", node) from e
        except anthropic.APIError as e:
            raise LLMCallError(f"{type(e).__name__} calling {cfg.model}", node) from e
        latency_ms = (time.perf_counter() - start) * 1000

        served = f"{cfg.provider}:{result.model}"
        usage = LLMUsage(
            node=node,
            provider=cfg.provider,
            model=result.model,
            prompt_version=prompt.version,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens,
            cache_write_tokens=result.cache_write_tokens,
            latency_ms=round(latency_ms, 1),
            cost_usd=compute_cost(self._settings.pricing_usd_per_mtok.get(served), result),
            stop_reason=result.stop_reason,
            fell_back=result.fell_back,
        )

        if result.stop_reason == "refusal":
            raise LLMRefusalError(f"refused (category={result.refusal_category})", node, usage)
        if result.stop_reason == "max_tokens":
            raise LLMOutputError(f"truncated at max_tokens={cfg.max_tokens}", node, usage)
        if result.parsed is None or not isinstance(result.parsed, schema):
            raise LLMOutputError("no parsed output", node, usage)
        return result.parsed, usage


# --- Fake (tests and --fake-llm) ---------------------------------------------------------------

FakeHandler = Callable[[RenderedPrompt], BaseModel | dict | Exception]


@dataclass
class FakeLLM:
    """Deterministic stand-in for LLMRouter. No network, no key, zero cost.

    `handlers[node]` returns the output (a model instance or dict) or an Exception to raise.
    Every call is recorded in `calls` for assertions.
    """

    handlers: dict[str, FakeHandler]
    calls: list[RenderedPrompt] = field(default_factory=list)

    def structured(
        self, node: NodeName, schema: type[T], prompt: RenderedPrompt
    ) -> tuple[T, LLMUsage]:
        self.calls.append(prompt)
        if node not in self.handlers:
            raise KeyError(f"FakeLLM has no handler for node {node!r}")
        out = self.handlers[node](prompt)
        if isinstance(out, Exception):
            raise out
        parsed = schema.model_validate(out.model_dump() if isinstance(out, BaseModel) else out)
        usage = LLMUsage(
            node=node, provider="fake", model="fake", prompt_version=prompt.version,
            cost_usd=0.0, stop_reason="end_turn",
        )  # fmt: skip
        return parsed, usage
