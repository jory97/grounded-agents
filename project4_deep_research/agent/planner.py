import json
import os

from llm_provider import generate_text, resolve_model

# Query decomposition is a simple structured task — haiku is sufficient and ~10x cheaper
_MODEL = os.getenv("PLANNER_MODEL") or "claude-haiku-4-5-20251001"


def decompose_query(topic: str) -> list[str]:
    """
    Breaks a research topic into 3-5 focused sub-questions that together
    give comprehensive coverage. Returns a list of question strings.
    """
    prompt = (
        f"You are a research planner. Break down the following topic into "
        f"3-5 specific, focused sub-questions that together give comprehensive coverage.\n\n"
        f"Topic: {topic}\n\n"
        f"Return ONLY a JSON array of question strings, no other text.\n"
        f'Example: ["What is X?", "How does Y affect Z?", "What are the trends in W?"]'
    )
    text = generate_text(prompt=prompt, model=resolve_model(_MODEL), max_tokens=512).strip()
    start, end = text.find("["), text.rfind("]") + 1
    if start >= 0 and end > start:
        try:
            questions = json.loads(text[start:end])
            if isinstance(questions, list) and questions:
                return [str(q) for q in questions[:5]]
        except json.JSONDecodeError:
            pass
    # Fallback: treat each non-empty line containing "?" as a question
    lines = [l.strip().strip('"').lstrip("-•").strip() for l in text.splitlines()]
    questions = [l for l in lines if l and "?" in l]
    return questions[:5] if questions else [topic]
