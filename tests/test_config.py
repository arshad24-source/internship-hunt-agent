"""M1: config loading and fail-fast validation."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agent.config import DEFAULT_SETTINGS_PATH, get_settings, load_settings_from
from agent.schemas import DraftKind, Label


def _raw() -> dict:
    with DEFAULT_SETTINGS_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "settings.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_committed_settings_load() -> None:
    s = get_settings()
    assert set(s.labels) == set(Label)
    assert 0.0 <= s.classify.review_threshold <= 1.0
    assert s.nodes.classify.provider == "anthropic"
    assert s.nodes.classify.model_id == "claude-haiku-5-5"
    assert s.nodes.draft.refusal_fallback is True
    assert s.draft.kinds[Label.INTERVIEW] is DraftKind.CONFIRM_INTERVIEW


def test_settings_are_immutable() -> None:
    s = get_settings()
    with pytest.raises(ValidationError):
        s.classify.review_threshold = 0.1  # type: ignore[misc]


def test_missing_label_fails(tmp_path: Path) -> None:
    data = _raw()
    data["labels"].remove("offer")
    with pytest.raises(ValidationError, match="exactly once"):
        load_settings_from(_write(tmp_path, data))


def test_duplicate_label_fails(tmp_path: Path) -> None:
    data = _raw()
    data["labels"].append("offer")
    with pytest.raises(ValidationError, match="exactly once"):
        load_settings_from(_write(tmp_path, data))


def test_unknown_label_fails(tmp_path: Path) -> None:
    data = _raw()
    data["labels"].append("ghosted")
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))


def test_typo_key_fails(tmp_path: Path) -> None:
    data = _raw()
    data["classify"]["review_treshold"] = data["classify"].pop("review_threshold")
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_threshold_out_of_range_fails(tmp_path: Path, bad: float) -> None:
    data = _raw()
    data["classify"]["review_threshold"] = bad
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))


@pytest.mark.parametrize("bad", ["claude-haiku-5-5", "anthropic:", "Anthropic:x", "anthropic: x"])
def test_model_spec_requires_provider_prefix(tmp_path: Path, bad: str) -> None:
    data = _raw()
    data["nodes"]["classify"]["model"] = bad
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))


def test_draft_kind_for_other_rejected(tmp_path: Path) -> None:
    data = _raw()
    data["draft"]["kinds"]["other"] = "follow_up"
    with pytest.raises(ValidationError, match="must not have a draft kind"):
        load_settings_from(_write(tmp_path, data))


def test_unknown_draft_kind_rejected(tmp_path: Path) -> None:
    data = _raw()
    data["draft"]["kinds"]["offer"] = "negotiate_salary"
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))


def test_unpriced_model_fails(tmp_path: Path) -> None:
    data = _raw()
    data["nodes"]["draft"]["model"] = "anthropic:claude-opus-5-5"
    with pytest.raises(ValidationError, match="has no pricing"):
        load_settings_from(_write(tmp_path, data))


def test_unknown_effort_fails(tmp_path: Path) -> None:
    data = _raw()
    data["nodes"]["classify"]["effort"] = "turbo"
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))


def test_temperature_is_not_a_setting(tmp_path: Path) -> None:
    """Current Claude models reject non-default temperature; the key must not creep back."""
    data = _raw()
    data["llm"]["temperature"] = 0.0
    with pytest.raises(ValidationError):
        load_settings_from(_write(tmp_path, data))
