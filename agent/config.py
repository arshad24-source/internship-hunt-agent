"""Load and validate config/settings.yaml. Fails fast on typos or inconsistent values."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent.schemas import DraftKind, Label, ToolChoice

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"

_MODEL_SPEC = r"^[a-z][a-z0-9_]*:\S+$"  # "<provider>:<model>"

NodeName = Literal["classify", "extract", "plan", "draft"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NodeLLMConfig(_Strict):
    model: str = Field(pattern=_MODEL_SPEC)
    effort: Effort | None = None
    max_tokens: int = Field(gt=0, le=128_000)
    refusal_fallback: bool = False

    @property
    def provider(self) -> str:
        return self.model.split(":", 1)[0]

    @property
    def model_id(self) -> str:
        return self.model.split(":", 1)[1]


class NodesConfig(_Strict):
    classify: NodeLLMConfig
    extract: NodeLLMConfig
    plan: NodeLLMConfig
    draft: NodeLLMConfig

    def get(self, node: NodeName) -> NodeLLMConfig:
        return getattr(self, node)


class LLMConfig(_Strict):
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)


class ModelPricing(_Strict):
    """USD per million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    cache_write: float = Field(ge=0)


class CandidateConfig(_Strict):
    name: str = Field(min_length=1, max_length=80)


class ClassifyConfig(_Strict):
    review_threshold: float = Field(ge=0.0, le=1.0)


class DraftConfig(_Strict):
    kinds: dict[Label, DraftKind]

    @field_validator("kinds")
    @classmethod
    def _no_draft_for_other(cls, v: dict[Label, DraftKind]) -> dict[Label, DraftKind]:
        if Label.OTHER in v:
            raise ValueError("'other' emails are skipped and must not have a draft kind")
        return v


class PlanConfig(_Strict):
    allowed_tools: dict[Label, list[ToolChoice]]

    @field_validator("allowed_tools")
    @classmethod
    def _no_tools_for_other(cls, v: dict[Label, list[ToolChoice]]) -> dict:
        if Label.OTHER in v:
            raise ValueError("'other' emails are skipped and must not have tools")
        return v


class CalendarConfig(_Strict):
    interview_minutes: int = Field(gt=0, le=600)
    deadline_reminder_minutes: int = Field(gt=0, le=600)


class ExecutorConfig(_Strict):
    max_attempts: int = Field(ge=1, le=10)
    backoff_seconds: float = Field(ge=0)


class DemoConfig(_Strict):
    """Public demo limits. Enforced in the API, not the UI."""

    daily_spend_cap_usd: float = Field(ge=0)
    rate_limit_per_minute: int = Field(ge=1)
    inbox_size: int = Field(ge=1, le=300)
    dataset: str  # repo-relative path to a synthetic dataset
    sync_batch: int = Field(ge=1, le=50)


class PersonalConfig(_Strict):
    """Personal mode (real Google account). Owner-only; never deployed publicly."""

    gmail_query: str = Field(min_length=1)
    max_emails_per_sync: int = Field(ge=1, le=200)
    max_body_chars: int = Field(ge=500, le=50_000)
    reply_mode: Literal["draft", "send"]
    calendar_id: str = Field(min_length=1)


class Settings(_Strict):
    candidate: CandidateConfig
    labels: list[Label]
    nodes: NodesConfig
    llm: LLMConfig
    pricing_usd_per_mtok: dict[str, ModelPricing]
    classify: ClassifyConfig
    draft: DraftConfig
    plan: PlanConfig
    calendar: CalendarConfig
    executor: ExecutorConfig
    demo: DemoConfig
    personal: PersonalConfig

    @model_validator(mode="after")
    def _every_node_model_is_priced(self) -> Settings:
        """Cost tracking is mandatory (CLAUDE.md), so an unpriced model is a config error."""
        for name in ("classify", "extract", "plan", "draft"):
            spec = self.nodes.get(name).model
            if spec not in self.pricing_usd_per_mtok:
                raise ValueError(f"nodes.{name}.model {spec!r} has no pricing_usd_per_mtok entry")
        return self

    @field_validator("labels")
    @classmethod
    def _labels_match_schema(cls, v: list[Label]) -> list[Label]:
        if len(v) != len(set(v)) or set(v) != set(Label):
            raise ValueError(
                f"labels must list each of {sorted(Label)} exactly once; got {[str(x) for x in v]}"
            )
        return v


def load_settings_from(path: Path) -> Settings:
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Settings.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings from the default path."""
    return load_settings_from(DEFAULT_SETTINGS_PATH)
