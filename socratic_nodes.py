"""LangGraph node functions: Proponent (retrieve + argue), Skeptic (structured critique), Synthesizer."""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient

from socratic_config import (
    ADVOCATE_SYSTEM_INSTRUCTION,
    DEFAULT_PROPONENT_GEMINI_MODEL,
    DEFAULT_SKEPTIC_GEMINI_MODEL,
    DEFAULT_SYNTHESIZER_GEMINI_MODEL,
    MAX_HEAT_LOOPS,
    ResearchState,
    SKEPTIC_SYSTEM_INSTRUCTION,
    SkepticAnalysis,
    SYNTHESIZER_SYSTEM_INSTRUCTION,
)
from socratic_retrieval import (
    gather_full_text_via_extract,
    ranked_urls_from_inversion_queries,
    ranked_urls_from_search,
)


def proponent_node(
    state: ResearchState,
    *,
    tavily: TavilyClient,
    llm: ChatGoogleGenerativeAI,
) -> dict:
    """Search (hypothesis or inversion queries), extract full text, synthesize pro case (replaces prior pro)."""
    hypothesis = state["hypothesis"]
    heat = state.get("heat_loop_index", 0)
    inv = [q.strip() for q in (state.get("inversion_queries") or []) if q.strip()]
    refinement = heat >= 1 and bool(inv)

    if refinement:
        ranked = ranked_urls_from_inversion_queries(tavily, inv)
        search_mode = (
            "REFINEMENT ROUND: Tavily search used the Skeptic's inversion queries "
            "(antithesis / failure-mode / disconfirming-oriented). "
            "Integrate new sources with the critique below."
        )
    else:
        search_query = (
            f"{hypothesis} "
            "peer-reviewed OR randomized controlled trial OR systematic review OR meta-analysis "
            "research paper PDF OR preprint OR journal article"
        )
        search = tavily.search(
            search_query,
            search_depth="advanced",
            max_results=30,
            timeout=90.0,
        )
        ranked = ranked_urls_from_search(search.get("results", []))
        search_mode = (
            "INITIAL ROUND: Tavily search used the hypothesis-oriented scholarly query."
        )

    if not ranked:
        return {
            "pro_evidence": [
                "No search results returned; could not retrieve supporting sources via Tavily."
            ],
            "pro_source_documents": [],
            "critique_count": 1,
        }

    sources = gather_full_text_via_extract(tavily, ranked, need=5)
    if not sources:
        return {
            "pro_evidence": [
                "Tavily search returned URLs but extract() yielded no full text "
                "(pages may block extraction or require auth)."
            ],
            "pro_source_documents": [],
            "critique_count": 1,
        }

    pro_source_documents = [f"URL: {url}\n\n{text}" for url, text in sources]

    blocks: list[str] = []
    for i, (url, full_text) in enumerate(sources, start=1):
        blocks.append(f"### Source {i}\nURL: {url}\n\n{full_text}")
    shortfall = ""
    if len(sources) < 5:
        shortfall = (
            f"NOTE: Only {len(sources)} pages returned usable full text from "
            f"tavily.extract (target was 5). Build the best case from these sources.\n\n"
        )

    prior_skeptic = ""
    con_hist = state.get("con_evidence") or []
    if refinement and con_hist:
        prior_skeptic = (
            "\n\n--- LATEST SKEPTIC PASS (respond to these vulnerabilities with the new sources) ---\n"
            f"{con_hist[-1]}\n"
        )

    user_content = (
        f"{search_mode}\n\n"
        f"HYPOTHESIS TO DEFEND:\n{hypothesis}\n"
        f"{prior_skeptic}\n"
        f"{shortfall}"
        "--- FULL TEXT FROM SOURCES (via Tavily extract only; search snippets were not used) ---\n\n"
        + "\n\n---\n\n".join(blocks)
    )

    reply = llm.invoke(
        [
            SystemMessage(content=ADVOCATE_SYSTEM_INSTRUCTION),
            HumanMessage(content=user_content),
        ]
    )
    content = reply.content
    if isinstance(content, list):
        synthesis = "".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    else:
        synthesis = (content or "").strip()

    if not synthesis:
        synthesis = (
            "The model returned an empty response after ingesting extracted source text."
        )

    return {
        "pro_evidence": [synthesis],
        "pro_source_documents": pro_source_documents,
        "critique_count": 1,
    }


def skeptic_node(
    state: ResearchState,
    *,
    llm: ChatGoogleGenerativeAI,
) -> dict:
    """Cross-document critic: blind spots, bias, contradictions; emits vulnerabilities + 3 inversion queries."""
    hypothesis = state["hypothesis"]
    docs = state.get("pro_source_documents") or []
    pro_argument = "\n\n---\n\n".join(state.get("pro_evidence") or [])

    if not docs:
        return {
            "con_evidence": [
                "## Critical Vulnerabilities\n\n"
                "No primary full-text sources were in state (Proponent search/extract likely failed); "
                "cross-document critique was not run. Use generic antithesis queries below."
            ],
            "inversion_queries": [
                f"{hypothesis} null result OR negative trial OR failure mode",
                f"{hypothesis} systematic review limitations OR risk of bias",
                f"{hypothesis} contradicting evidence OR alternative explanation",
            ],
            "last_fatal_logical_flaw": False,
            "last_stress_test_passed": True,
            "heat_loop_index": 1,
            "critique_count": 1,
        }

    cross_doc_task = (
        "Perform cross-document reasoning over ALL primary sources below.\n"
        "- Compare sources against each other and against the Proponent's unified argument.\n"
        "- Flag selection bias (e.g. only success stories, geographic or demographic skew).\n"
        "- Identify blind spots: what disconfirming or negative evidence was not represented?\n"
        "- Call out low-information-density claims in the Proponent's synthesis (vague language, "
        "missing effect sizes, missing N, missing baseline risk).\n"
        "- Note internal contradictions or tensions between sources.\n\n"
        "Then produce exactly THREE Inversion Queries: concrete search queries that would surface "
        "failure modes, null results, adverse outcomes, replication failures, or strong "
        "disconfirming / antithesis evidence—mirroring what the Proponent likely under-weighted.\n\n"
        "Set fatal_logical_flaw=True only for a flaw severe enough to require another retrieval "
        "round. Set stress_test_passed=True when the case is adequately stress-tested and ready "
        "to finalize (no further heat needed).\n"
    )

    human_content = (
        f"HYPOTHESIS:\n{hypothesis}\n\n"
        f"--- PROPONENT'S SYNTHESIZED ARGUMENT ---\n{pro_argument}\n\n"
        f"--- PRIMARY FULL-TEXT SOURCES (cross-check these against the argument and each other) ---\n"
        + "\n\n---SOURCE SEPARATOR---\n\n".join(docs)
        + f"\n\n{cross_doc_task}"
    )

    structured = llm.with_structured_output(SkepticAnalysis)
    parsed = structured.invoke(
        [
            SystemMessage(content=SKEPTIC_SYSTEM_INSTRUCTION),
            HumanMessage(content=human_content),
        ]
    )
    if isinstance(parsed, SkepticAnalysis):
        analysis = parsed
    else:
        analysis = SkepticAnalysis.model_validate(parsed)

    queries = list(analysis.inversion_queries)
    while len(queries) < 3:
        queries.append(
            f"{hypothesis} disconfirming evidence OR limitations ({len(queries) + 1})"
        )
    queries = queries[:3]

    report = "## Critical Vulnerabilities\n\n" + analysis.critical_vulnerabilities.strip()

    return {
        "con_evidence": [report],
        "inversion_queries": queries,
        "last_fatal_logical_flaw": analysis.fatal_logical_flaw,
        "last_stress_test_passed": analysis.stress_test_passed,
        "heat_loop_index": 1,
        "critique_count": 1,
    }


def should_continue(state: ResearchState) -> Literal["proponent", "synthesizer"]:
    """Route: more adversarial heat vs. finalize, using skeptic flags and heat cap."""
    fatal = state.get("last_fatal_logical_flaw", False)
    stress_ok = state.get("last_stress_test_passed", False)
    heat = state.get("heat_loop_index", 0)

    if fatal and heat < MAX_HEAT_LOOPS:
        return "proponent"
    if stress_ok or not fatal:
        return "synthesizer"
    return "synthesizer"


def synthesizer_node(
    state: ResearchState,
    *,
    llm: ChatGoogleGenerativeAI,
) -> dict:
    """Final balanced brief after proponent / skeptic loop."""
    hyp = state["hypothesis"]
    pro_arg = "\n\n".join(state.get("pro_evidence") or [])
    passes = state.get("con_evidence") or []
    skeptic_text = (
        "\n\n--- SKEPTIC PASS ---\n\n".join(passes)
        if passes
        else "(No skeptic passes recorded.)"
    )
    human = (
        f"HYPOTHESIS:\n{hyp}\n\n"
        f"LATEST PROPONENT CASE:\n{pro_arg or '(none)'}\n\n"
        f"CUMULATIVE SKEPTIC OUTPUT:\n{skeptic_text}\n\n"
        f"Heat loops completed (skeptic counter): {state.get('heat_loop_index', 0)}\n"
        f"Last fatal flaw flag: {state.get('last_fatal_logical_flaw', False)}\n"
    )
    reply = llm.invoke(
        [
            SystemMessage(content=SYNTHESIZER_SYSTEM_INSTRUCTION),
            HumanMessage(content=human),
        ]
    )
    content = reply.content
    if isinstance(content, list):
        text = "".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    else:
        text = (content or "").strip()
    if not text:
        text = "Synthesizer returned an empty response."
    return {"final_synthesis": text}


def build_role_llms(*, api_key: str) -> tuple[
    ChatGoogleGenerativeAI,
    ChatGoogleGenerativeAI,
    ChatGoogleGenerativeAI,
]:
    """Instantiate Proponent, Skeptic, and Synthesizer chat models from env overrides."""
    proponent_model = os.environ.get(
        "PROPONENT_GEMINI_MODEL", DEFAULT_PROPONENT_GEMINI_MODEL
    )
    proponent_llm = ChatGoogleGenerativeAI(
        model=proponent_model,
        google_api_key=api_key,
        temperature=0.25,
    )
    skeptic_model = os.environ.get(
        "SKEPTIC_GEMINI_MODEL", DEFAULT_SKEPTIC_GEMINI_MODEL
    )
    skeptic_llm = ChatGoogleGenerativeAI(
        model=skeptic_model,
        google_api_key=api_key,
        temperature=0.2,
    )
    synthesizer_model = os.environ.get(
        "SYNTHESIZER_GEMINI_MODEL", DEFAULT_SYNTHESIZER_GEMINI_MODEL
    )
    synthesizer_llm = ChatGoogleGenerativeAI(
        model=synthesizer_model,
        google_api_key=api_key,
        temperature=0.2,
    )
    return proponent_llm, skeptic_llm, synthesizer_llm
