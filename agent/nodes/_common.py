"""Helpers shared by LLM-backed nodes."""

from __future__ import annotations

from pydantic import BaseModel

from agent.config import NodeName
from agent.llm import LLMClient, LLMError, LLMRefusalError
from agent.prompt_loader import RenderedPrompt
from agent.schemas import ReviewReason


def call_llm[T: BaseModel](
    llm: LLMClient, node: NodeName, schema: type[T], prompt: RenderedPrompt
) -> tuple[T | None, dict]:
    """Call the LLM; on failure return (None, update) that routes the email to review.

    The update always includes whatever usage the call produced, so failures are still costed.
    """
    try:
        parsed, usage = llm.structured(node, schema, prompt)
    except LLMError as e:
        reason = (
            ReviewReason.LLM_REFUSED if isinstance(e, LLMRefusalError) else ReviewReason.LLM_FAILED
        )
        return None, {
            "needs_review": True,
            "review_reasons": [reason],
            "errors": [f"{node}: {type(e).__name__}: {e}"],
            "llm_usage": [e.usage] if e.usage else [],
        }
    return parsed, {"llm_usage": [usage]}
