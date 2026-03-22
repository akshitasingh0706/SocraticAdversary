"""Compile the Socratic research LangGraph and re-export the public package surface."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from tavily import TavilyClient

from socratic_config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_PROPONENT_GEMINI_MODEL,
    DEFAULT_SKEPTIC_GEMINI_MODEL,
    DEFAULT_SYNTHESIZER_GEMINI_MODEL,
    MAX_HEAT_LOOPS,
    ResearchState,
    SkepticAnalysis,
    build_gemini_chat,
    build_genai_client,
    initial_research_state,
)
from socratic_nodes import (
    build_role_llms,
    proponent_node,
    skeptic_node,
    should_continue,
    synthesizer_node,
)

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_PROPONENT_GEMINI_MODEL",
    "DEFAULT_SKEPTIC_GEMINI_MODEL",
    "DEFAULT_SYNTHESIZER_GEMINI_MODEL",
    "MAX_HEAT_LOOPS",
    "ResearchState",
    "SkepticAnalysis",
    "build_gemini_chat",
    "build_genai_client",
    "build_socratic_research_graph",
    "initial_research_state",
    "proponent_node",
    "should_continue",
    "skeptic_node",
    "synthesizer_node",
]


def build_socratic_research_graph(*, api_key: str, tavily_api_key: str):
    """Compile agentic Socratic graph: proponent ↔ skeptic (routed) → synthesizer."""
    tavily = TavilyClient(api_key=tavily_api_key)
    proponent_llm, skeptic_llm, synthesizer_llm = build_role_llms(api_key=api_key)

    def _proponent(state: ResearchState) -> dict:
        return proponent_node(state, tavily=tavily, llm=proponent_llm)

    def _skeptic(state: ResearchState) -> dict:
        return skeptic_node(state, llm=skeptic_llm)

    def _synthesizer(state: ResearchState) -> dict:
        return synthesizer_node(state, llm=synthesizer_llm)

    graph = StateGraph(ResearchState)
    graph.add_node("proponent", _proponent)
    graph.add_node("skeptic", _skeptic)
    graph.add_node("synthesizer", _synthesizer)
    graph.add_edge(START, "proponent")
    graph.add_edge("proponent", "skeptic")
    graph.add_conditional_edges(
        "skeptic",
        should_continue,
        {"proponent": "proponent", "synthesizer": "synthesizer"},
    )
    graph.add_edge("synthesizer", END)
    return graph.compile()
