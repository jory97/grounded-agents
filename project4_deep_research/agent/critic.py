import json
import os

from llm_provider import generate_text, resolve_model

_MODEL = os.getenv("CRITIC_MODEL") or os.getenv("SUMMARIZE_MODEL") or "claude-haiku-4-5-20251001"


def critique_report(
    topic: str,
    report: str,
    sources: list[dict] | None = None,
) -> list[str]:
    """
    Reviews the full report and returns a list of specific gap search queries.
    Returns an empty list if the report is sufficiently complete.

    Args:
        topic:   Original research topic.
        report:  Full synthesized report (no truncation).
        sources: Already-consulted sources [{index, title, url}] — the critic
                 avoids suggesting searches that would likely return the same URLs.
    """
    already_covered = ""
    if sources:
        urls = [s.get("url", "") for s in sources if s.get("url")]
        if urls:
            already_covered = (
                "\n\nAlready covered sources (do NOT suggest queries that would return these):\n"
                + "\n".join(f"- {u}" for u in urls)
            )

    prompt = (
        f'You are a critical research reviewer. Read this report on "{topic}" '
        f"and identify up to 3 significant gaps — important aspects that are missing "
        f"or under-covered that would make the report substantially more valuable.\n\n"
        f"Full Report:\n{report}{already_covered}\n\n"
        f"Return a JSON array of specific search queries to fill the gaps "
        f"(max 3 items), or an empty array [] if the report is complete.\n"
        f"Return ONLY the JSON array, no other text.\n"
        f'Example: ["regulatory impact 2024", "case studies from Asia"]'
    )

    text = generate_text(prompt=prompt, model=resolve_model(_MODEL), max_tokens=400).strip()
    start, end = text.find("["), text.rfind("]") + 1
    if start >= 0 and end > start:
        try:
            gaps = json.loads(text[start:end])
            return [g for g in gaps if isinstance(g, str)][:3]
        except json.JSONDecodeError:
            pass
    return []
