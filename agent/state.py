"""Graph state. Each node returns a partial update; LangGraph merges it using the reducers below."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from agent.llm import LLMUsage
from agent.schemas import (
    Classification,
    Draft,
    DraftKind,
    EmailRecord,
    Extraction,
    NormalizedFields,
    Plan,
    ReviewReason,
)


class PipelineState(TypedDict, total=False):
    email: EmailRecord
    classification: Classification | None
    extraction: Extraction | None
    normalized: NormalizedFields | None
    plan: Plan | None
    draft_kind: DraftKind | None
    draft: Draft | None
    skipped: bool
    # Accumulating fields: once any node flags review, it stays flagged.
    needs_review: Annotated[bool, operator.or_]
    review_reasons: Annotated[list[ReviewReason], operator.add]
    errors: Annotated[list[str], operator.add]  # sanitised messages only, never email content
    llm_usage: Annotated[list[LLMUsage], operator.add]
    # Workflow (Phase 2) fields, set by persistence/execution nodes.
    application_id: int | None
    action_ids: list[int]
    execution_results: list[dict]


def initial_state(email: EmailRecord) -> PipelineState:
    return {
        "email": email,
        "needs_review": False,
        "review_reasons": [],
        "errors": [],
        "llm_usage": [],
    }
