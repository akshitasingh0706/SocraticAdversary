"""Socratic Adversary — CLI for hypothesis-driven research (Gen AI + Rich + LangGraph)."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.text import Text

from socratic_graph import (
    build_genai_client,
    build_socratic_research_graph,
    initial_research_state,
)

console = Console()


def require_credentials() -> tuple[str, str]:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        console.print(
            Panel(
                "Set [bold]GOOGLE_API_KEY[/bold] in your environment or a [bold].env[/bold] file.\n"
                "Create a key: [link=https://ai.google.dev/gemini-api/docs/api-key]"
                "https://ai.google.dev/gemini-api/docs/api-key[/link]",
                title="Missing API key",
                border_style="red",
                title_align="left",
            )
        )
        raise SystemExit(1)
    if not tavily_key:
        console.print(
            Panel(
                "Set [bold]TAVILY_API_KEY[/bold] in your environment or a [bold].env[/bold] file.\n"
                "The proponent node uses Tavily search + extract for full-page sources.\n"
                "Get a key: [link=https://tavily.com/]https://tavily.com/[/link]",
                title="Missing Tavily API key",
                border_style="red",
                title_align="left",
            )
        )
        raise SystemExit(1)
    return api_key, tavily_key


def main() -> None:
    console.print(
        Rule("[bold magenta]Socratic Adversary[/bold magenta]", style="magenta")
    )
    api_key, tavily_key = require_credentials()
    client = build_genai_client(api_key=api_key)
    graph = build_socratic_research_graph(
        api_key=api_key, tavily_api_key=tavily_key
    )

    console.print(
        f"[dim green]✓[/dim green] Google Gen AI client ready "
        f"([dim]{client.__class__.__name__}[/dim]). "
        f"[dim]LangGraph + Tavily + Gemini (proponent ↔ skeptic → synthesizer) loaded.[/dim]",
        highlight=False,
    )

    while True:
        hypothesis = Prompt.ask(
            "\n[bold cyan]Hypothesis to test[/bold cyan]",
            default="",
        ).strip()

        if hypothesis.lower() in {"q", "quit", "exit"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        if not hypothesis:
            console.print("[dim]Enter a hypothesis, or [bold]quit[/bold] to exit.[/dim]")
            continue

        body = Text()
        body.append("Researching ", style="italic")
        body.append(hypothesis, style="bold bright_cyan")
        body.append("...", style="italic")

        console.print(
            Panel.fit(
                body,
                title="[bold]🔬 Research[/bold]",
                title_align="left",
                border_style="bright_blue",
                padding=(1, 2),
            )
        )

        final = graph.invoke(initial_research_state(hypothesis))

        if final["pro_evidence"]:
            console.print(
                Panel(
                    "\n\n".join(final["pro_evidence"]),
                    title="[bold green]Supporting evidence[/bold green]",
                    border_style="green",
                )
            )
        if final["con_evidence"]:
            console.print(
                Panel(
                    "\n\n".join(final["con_evidence"]),
                    title="[bold yellow]Skeptic — vulnerabilities & inversion queries[/bold yellow]",
                    border_style="yellow",
                )
            )
        iq = final.get("inversion_queries") or []
        if iq:
            console.print(
                Panel(
                    "\n".join(f"[bold]{i}.[/bold] {q}" for i, q in enumerate(iq, start=1)),
                    title="[bold magenta]Antithesis search queries (latest pass)[/bold magenta]",
                    border_style="magenta",
                )
            )
        fs = (final.get("final_synthesis") or "").strip()
        if fs:
            console.print(
                Panel(
                    fs,
                    title="[bold white on blue] Final synthesis [/bold white on blue]",
                    border_style="blue",
                )
            )
        console.print(
            f"[dim]Critique tally: {final['critique_count']} · "
            f"heat index: {final.get('heat_loop_index', 0)} · "
            f"fatal_flaw={final.get('last_fatal_logical_flaw')} · "
            f"stress_ok={final.get('last_stress_test_passed')}[/dim]"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted.[/dim]")
        sys.exit(130)
