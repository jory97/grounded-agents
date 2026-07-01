"""
Deep Research Agent — CLI entry point

Run:
    cd "e:\\面試\\Mai Agent"
    python project4_deep_research/main.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

load_dotenv()

from project4_deep_research.agent.research_agent import run_research

console = Console()


def main() -> None:
    console.print()
    console.print(
        Panel.fit(
            "[bold blue]Deep Research Agent[/bold blue]\n"
            "[dim]Plan → Execute → Reflect  ·  Powered by Claude + DuckDuckGo[/dim]",
            border_style="blue",
        )
    )
    console.print()

    topic = console.input("[bold]Enter research topic:[/bold] ").strip()
    if not topic:
        console.print("[red]No topic provided. Exiting.[/red]")
        sys.exit(1)

    console.print()
    console.print(Rule("[dim]Research in progress[/dim]"))

    def on_progress(msg: str) -> None:
        console.print(f"[dim]{msg}[/dim]")

    report, sources = run_research(topic, on_progress=on_progress)

    # ── Output ────────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold green]Report[/bold green]"))
    console.print()
    console.print(Markdown(report))

    if sources:
        console.print()
        console.print(Rule("[bold]References[/bold]"))
        for s in sources:
            idx = s["index"]
            title = s["title"] or s["url"]
            url = s["url"]
            console.print(f"  [[bold cyan]{idx}[/bold cyan]] {title}")
            console.print(f"       [link={url}]{url}[/link]")
        console.print()


if __name__ == "__main__":
    main()
