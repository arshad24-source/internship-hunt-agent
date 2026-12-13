"""extract: LLM pulls company, role, verbatim date spans and the interview link."""

from __future__ import annotations

from agent.config import Settings
from agent.llm import LLMClient
from agent.nodes._common import call_llm
from agent.prompt_loader import load_prompt, render_email
from agent.schemas import Extraction
from agent.state import PipelineState


def extract_node(state: PipelineState, llm: LLMClient, settings: Settings) -> dict:
    classification = state["classification"]
    assert classification is not None, "extract must only run after a successful classify"
    prompt = load_prompt("extract").render(
        email=render_email(state["email"]), label=classification.label.value
    )
    result, update = call_llm(llm, "extract", Extraction, prompt)
    return update | {"extraction": result}
