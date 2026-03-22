# Socratic Adversary

A small **CLI** that stress-tests a **hypothesis** using a **LangGraph** workflow: a **Proponent** gathers full-text scholarly sources (Tavily search + extract), a **Skeptic** critiques them with structured outputs and **inversion queries**, a **router** can loop for more “heat,” and a **Synthesizer** produces a final brief. Output is formatted with **Rich**.

For a learning-oriented tour of LangGraph, Gemini, retrieval, and the ML ideas behind them, see **[TECHNICAL_DEEP_DIVE.md](./TECHNICAL_DEEP_DIVE.md)**.

## Prerequisites

- Python 3.12+ (tested with 3.12)
- API keys: [Google AI Studio](https://ai.google.dev/gemini-api/docs/api-key) (`GOOGLE_API_KEY`) and [Tavily](https://tavily.com/) (`TAVILY_API_KEY`)

## Setup

```bash
cd SocraticAdversary
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in this directory:

```env
GOOGLE_API_KEY=your_gemini_key
TAVILY_API_KEY=your_tavily_key
```

Optional model overrides (if your account exposes these model IDs):

```env
PROPONENT_GEMINI_MODEL=gemini-2.5-flash
SKEPTIC_GEMINI_MODEL=gemini-2.5-flash
SYNTHESIZER_GEMINI_MODEL=gemini-2.5-flash
GEMINI_MODEL=gemini-2.5-flash
```

If a model ID returns 404 from the API, switch to an ID listed in the current [Gemini models documentation](https://ai.google.dev/gemini-api/docs/models/gemini).

## Run

```bash
source .venv/bin/activate
python main.py
```

Enter a hypothesis at the prompt, or `quit` / `exit` / `q` to leave.

## Project layout

| File | Role |
|------|------|
| `main.py` | Rich CLI, env checks, `graph.invoke(...)`, result panels |
| `socratic_graph.py` | Compiles the LangGraph (`build_socratic_research_graph`); re-exports types and helpers for a stable import path |
| `socratic_config.py` | Model defaults, limits, system prompts, `ResearchState`, `SkepticAnalysis`, `initial_research_state`, `build_genai_client`, `build_gemini_chat` |
| `socratic_retrieval.py` | Tavily URL ranking and full-page `extract` pipeline (`authority_score`, `gather_full_text_via_extract`, …) |
| `socratic_nodes.py` | Graph nodes: `proponent_node`, `skeptic_node`, `synthesizer_node`, `should_continue`, per-role LLM wiring |
| `requirements.txt` | Python dependencies |

## Graph (high level)

1. **Proponent** — Tavily `search` (hypothesis or, on refinement, **inversion queries**), then `extract` for full-page text (not snippets), then Gemini synthesis with an “advocate” system prompt.
2. **Skeptic** — Cross-document critique over primary texts + pro argument; **structured output** (Pydantic) for vulnerabilities, three inversion queries, `fatal_logical_flaw`, `stress_test_passed`; increments **heat** counter.
3. **`should_continue`** — If fatal flaw and `heat_loop_index < MAX_HEAT_LOOPS` (3), route back to **Proponent**; else **Synthesizer**.
4. **Synthesizer** — Final neutral brief into `final_synthesis`.

Constants and prompts live in `socratic_config.py` (e.g. `MAX_HEAT_LOOPS`, `ADVOCATE_SYSTEM_INSTRUCTION`).

## Dependencies (stack)

- **google-genai** — Native `genai.Client` (available for direct API use; CLI still builds it at startup).
- **langchain-google-genai** + **langchain-core** — `ChatGoogleGenerativeAI`, messages, structured output.
- **langgraph** — `StateGraph`, `START` / `END`, conditional edges.
- **tavily-python** — `TavilyClient.search` / `extract`.
- **rich** — Terminal UI.
- **python-dotenv** — Load `.env`.
- **pydantic** — Schemas for skeptic structured output (pulled in via LangChain stack).

## Disclaimer

This tool **does not** replace peer review or domain expertise. LLMs can misread papers, mis-cite, or overstate confidence. Treat outputs as **draft reasoning aids**, not ground truth.

## License

Add a license if you publish the repo; none is set by default in this scaffold.
