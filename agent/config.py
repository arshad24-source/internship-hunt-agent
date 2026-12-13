"""Load and validate config/settings.yaml. Fails fast on typos or inconsistent values."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.schemas import DraftKind, Label

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"

_MODEL_SPEC = r"^[a-z][a-z0-9_]*:\S+$"  # "<provider>:<model>"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelsConfig(_Strict):
    classify: str = Field(pattern=_MODEL_SPEC)
    extract: str = Field(pattern=_MODEL_SPEC)
    draft: str = Field(pattern=_MODEL_SPEC)


class LLMConfig(_Strict):
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)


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


class Settings(_Strict):
    labels: list[Label]
    models: ModelsConfig
    llm: LLMConfig
    classify: ClassifyConfig
    draft: DraftConfig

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
