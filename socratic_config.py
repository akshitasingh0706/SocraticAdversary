"""Configuration, prompts, shared state types, and Gemini client factories."""

from __future__ import annotations

import operator
import os
from typing import Annotated, TypedDict

from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# Default Gemini Developer API model (legacy ids like gemini-1.5-pro often 404 on v1beta).
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

# Role-specific defaults match DEFAULT_GEMINI_MODEL; override with *_GEMINI_MODEL env vars.
DEFAULT_PROPONENT_GEMINI_MODEL = DEFAULT_GEMINI_MODEL
DEFAULT_SKEPTIC_GEMINI_MODEL = DEFAULT_GEMINI_MODEL
DEFAULT_SYNTHESIZER_GEMINI_MODEL = DEFAULT_GEMINI_MODEL

# Max completed skeptic→router cycles that may route back for more "heat" (fatal flaw).
MAX_HEAT_LOOPS = 3

# Cap single-page extract size so five sources stay within practical context limits.
MAX_CHARS_PER_EXTRACTED_SOURCE = 200_000

ADVOCATE_SYSTEM_INSTRUCTION = (
    "You are a Senior Research Advocate. Your goal is to build the most logically sound, "
    "evidence-heavy case for the hypothesis. Identify specific data points, p-values, or "
    "architectural precedents. Do not summarize; synthesize a cohesive argument that treats "
    "the provided full-text sources as a unified knowledge base."
)

SKEPTIC_SYSTEM_INSTRUCTION = (
    'You are a Socratic Adversary. Your role is not to be mean, but to be rigorous. Look for '
    '"Low-Information Density" in the Proponent\'s claims. Use Gemini’s long context to find '
    "contradictions between the Proponent's sources. Output a list of \"Critical Vulnerabilities\" "
    'and a new set of search queries to find the "Antithesis" data. '
    "Also set fatal_logical_flaw=True ONLY if a flaw is severe enough that the Proponent must "
    "retrieve new antithesis-oriented evidence and re-argue (e.g. core claim contradicted by "
    "sources, fatal selection bias). Set stress_test_passed=True when the case is adequately "
    "stress-tested and no further heat is needed (minor gaps only, or no fatal flaw)."
)

SYNTHESIZER_SYSTEM_INSTRUCTION = (
    "You are a neutral research synthesizer. Given the hypothesis, the Proponent's latest case, "
    "and all Skeptic vulnerability passes, produce a balanced final brief: strength of evidence, "
    "remaining uncertainties, and whether the hypothesis is well-supported, weakly supported, or "
    "undermined. Be concise but precise."
)

SCHOLARLY_URL_HINTS: tuple[str, ...] = (
    "arxiv.org",
    "doi.org",
    "pubmed",
    "ncbi.nlm.nih.gov",
    "nih.gov",
    "nature.com",
    "science.org",
    "sciencemag.org",
    "cell.com",
    "pnas.org",
    "nejm.org",
    "bmj.com",
    "thelancet.com",
    "sciencedirect.com",
    "springer.com",
    "ieee.org",
    "acm.org",
    "jstor.org",
    "biorxiv.org",
    "medrxiv.org",
    "ssrn.com",
    "semanticscholar.org",
    "plos.org",
    "wiley.com",
    "oup.com",
    "cambridge.org",
    "tandfonline.com",
    "frontiersin.org",
    "academia.edu",
)


class SkepticAnalysis(BaseModel):
    """Structured output from the skeptic (critic) node."""

    critical_vulnerabilities: str = Field(
        description=(
            "Cross-document analysis: blind spots, selection bias, contradictions between "
            "primary sources, gaps between sources and the Proponent's synthesis, and "
            "low-information-density claims."
        )
    )
    inversion_queries: list[str] = Field(
        description=(
            "Exactly three distinct search queries: target failure modes, disconfirming evidence, "
            "null results, adverse events, or alternative mechanisms—mirroring what the Proponent "
            "may have under-searched."
        ),
        min_length=3,
        max_length=3,
    )
    fatal_logical_flaw: bool = Field(
        description=(
            "True only if a severe logical or evidential flaw forces another retrieval round "
            "(fatal cherry-picking, thesis contradicted by primary texts, etc.)."
        )
    )
    stress_test_passed: bool = Field(
        description=(
            "True if evidence is sufficiently stress-tested: remaining issues are minor or the "
            "case is proportionally supported without needing another adversarial retrieval loop."
        )
    )


class ResearchState(TypedDict):
    """Shared state for the Socratic research LangGraph.

    ``critique_count`` uses ``operator.add`` so nodes can increment it and you can
    cap rounds with a conditional edge (e.g. end when count reaches a max).
    """

    hypothesis: str
    pro_evidence: list[str]
    pro_source_documents: list[str]
    con_evidence: Annotated[list[str], operator.add]
    inversion_queries: list[str]
    last_fatal_logical_flaw: bool
    last_stress_test_passed: bool
    heat_loop_index: Annotated[int, operator.add]
    final_synthesis: str
    critique_count: Annotated[int, operator.add]


def build_genai_client(*, api_key: str) -> genai.Client:
    """Native Google Gen AI SDK client (for direct API use alongside LangChain)."""
    return genai.Client(api_key=api_key)


def build_gemini_chat(*, api_key: str) -> ChatGoogleGenerativeAI:
    """LangChain chat model; set GEMINI_MODEL env to override (read after load_dotenv in main)."""
    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0.3,
    )


def initial_research_state(hypothesis: str) -> ResearchState:
    """Starting state for a new hypothesis."""
    return {
        "hypothesis": hypothesis,
        "pro_evidence": [],
        "pro_source_documents": [],
        "con_evidence": [],
        "inversion_queries": [],
        "last_fatal_logical_flaw": False,
        "last_stress_test_passed": False,
        "heat_loop_index": 0,
        "final_synthesis": "",
        "critique_count": 0,
    }
