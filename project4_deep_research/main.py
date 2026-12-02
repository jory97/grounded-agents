"""
Deep Research Agent — CLI entry point

Run:
    pip install -e .
    python -m project4_deep_research.main ["your topic"]

The report is also saved under reports/.
"""

import sys
from datetime import datetime
from pathlib import Path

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
            "[dim]Plan → Execute → Reflect  ·  multi-agent research with citations[/dim]",
            border_style="blue",
        )
    )
    console.print()

    topic = " ".join(sys.argv[1:]).strip() or console.input("[bold]Enter research topic:[/bold] ").strip()
    if not topic:
        console.print("[red]No topic provided. Exiting.[/red]")
        sys.exit(1)

    console.print()
    console.print(Rule("[dim]Research in progress[/dim]"))

    def on_progress(msg: str) -> None:
        console.print(msg, style="dim", markup=False)  # progress text may contain [brackets]

    try:
        report, sources = run_research(topic, on_progress=on_progress)
    except KeyboardInterrupt:
        console.print("Cancelled.")
        sys.exit(130)
    except Exception as exc:
        console.print(f"Research failed: {type(exc).__name__}: {exc}", style="red", markup=False)
        console.print("Check DEFAULT_PROVIDER, DEFAULT_MODEL and the matching API key in .env.")
        sys.exit(1)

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

    console.print(f"Saved to {save_report(topic, report, sources)}", markup=False)


def save_report(topic: str, report: str, sources: list[dict], folder: Path = Path("reports")) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.md"
    refs = "".join(f"{s['index']}. [{s['title'] or s['url']}]({s['url']})\n" for s in sources)
    path.write_text(f"# {topic}\n\n{report}\n\n## References\n\n{refs}", encoding="utf8")
    return path


if __name__ == "__main__":
    main()
