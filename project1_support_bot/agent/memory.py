import logging

from dotenv import load_dotenv

from llm_provider import fast_model, generate_text

load_dotenv()

_MAX_TURNS = 8  # keep latest N turns; summarize older ones


def _content_to_text(content) -> str:
    """Safely extract plain text from a message content field.

    Handles three forms:
    - str  → plain assistant text
    - list → may contain text/tool_use/tool_result blocks (Claude tool-call format)
    - other → str() fallback
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            t = block.get("type", "")
            if t == "text":
                parts.append(block.get("text", ""))
            elif t == "tool_use":
                parts.append(f"[tool_call: {block.get('name', '')} {block.get('input', {})}]")
            elif t == "tool_result":
                result_content = block.get("content", "")
                if isinstance(result_content, str):
                    parts.append(f"[tool_result: {result_content[:200]}]")
        return " ".join(p for p in parts if p)
    return str(content)


class ConversationMemory:
    """Sliding-window memory with automatic summarization of old turns."""

    def __init__(self, max_turns: int = _MAX_TURNS) -> None:
        self.messages: list[dict] = []
        self.summary: str = ""
        self.provider: str | None = None  # follows the agent's provider
        self._max_turns = max_turns

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})
        self._maybe_summarize()

    def get_messages(self) -> list[dict]:
        return list(self.messages)

    def get_summary_text(self) -> str:
        return self.summary

    def clear(self) -> None:
        self.messages = []
        self.summary = ""

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _maybe_summarize(self) -> None:
        if len(self.messages) <= self._max_turns * 2:
            return

        # Summarize the oldest 8 messages (4 turns)
        to_summarize = self.messages[:8]

        dialogue = "\n".join(
            f"{m['role'].upper()}: {_content_to_text(m['content'])}"
            for m in to_summarize
        )
        prompt = (
            "Summarize the following customer service conversation in 2-3 sentences. "
            "Focus on the customer's main issue and any resolution reached:\n\n"
            + dialogue
        )
        try:
            new_summary = generate_text(
                prompt=prompt,
                model=fast_model(self.provider),
                provider=self.provider,
                max_tokens=256,
            ).strip()
        except Exception:  # the customer already has the answer; keep the history and retry next turn
            logging.exception("conversation summary failed")
            return
        self.messages = self.messages[8:]
        self.summary = (
            f"{self.summary}\n{new_summary}".strip() if self.summary else new_summary
        )
