"""The Phase 1 LangGraph pipeline: classify -> extract -> normalize -> draft.

    START -> classify --(job email)--> extract --(ok)--> normalize -> draft -> END
                  \\--(other / scam / failed)--> END     \\--(failed)--> END

There is deliberately no node that can send email or touch a calendar. Phase 2 adds the plan,
approval (interrupt) and execute nodes between draft and END.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.config import Settings
from agent.llm import LLMClient
from agent.nodes.classify import classify_node
from agent.nodes.draft import draft_node
from agent.nodes.extract import extract_node
from agent.nodes.normalize import normalize_node
from agent.schemas import Label, ReviewReason
from agent.state import PipelineState

NODE_NAMES = ("classify", "extract", "normalize", "draft")


def route_after_classify(state: PipelineState) -> Literal["extract", "end"]:
    c = state.get("classification")
    if c is None or c.label is Label.OTHER:
        return "end"
    if ReviewReason.SUSPECTED_SCAM in state.get("review_reasons", []):
        return "end"  # don't extract or draft for a likely scam; a human sees it in review
    return "extract"


def route_after_extract(state: PipelineState) -> Literal["normalize", "end"]:
    return "end" if state.get("extraction") is None else "normalize"


def build_graph(llm: LLMClient, settings: Settings) -> CompiledStateGraph:
    g = StateGraph(PipelineState)
    g.add_node("classify", lambda s: classify_node(s, llm, settings))
    g.add_node("extract", lambda s: extract_node(s, llm, settings))
    g.add_node("normalize", lambda s: normalize_node(s, settings))
    g.add_node("draft", lambda s: draft_node(s, llm, settings))

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_after_classify, {"extract": "extract", "end": END})
    g.add_conditional_edges("extract", route_after_extract, {"normalize": "normalize", "end": END})
    g.add_edge("normalize", "draft")
    g.add_edge("draft", END)
    return g.compile()
