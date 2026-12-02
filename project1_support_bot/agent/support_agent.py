"""
Core support agent: multi-provider tool-use loop with streaming where available.

Provider routing:
  anthropic  → Anthropic streaming API  + tool_use blocks  (token-by-token stream)
  openai     → OpenAI  function calling + parallel tool run (non-streaming loop)
  new-api    → OpenAI-compatible gateway, same path as openai
  gemini     → Gemini  via its OpenAI-compatible endpoint   (same path as openai)
  other      → generate_text() plain-text fallback          (no tools)
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv

from llm_provider import generate_text, resolve_model, infer_provider

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from project1_support_bot.rag.retriever import HybridRetriever
from project1_support_bot.tools.order_tool import lookup_order, search_products
from project1_support_bot.agent.memory import ConversationMemory

MODEL = os.getenv("DEFAULT_MODEL") or "claude-sonnet-4-6"
MAX_TOKENS = 1024
MAX_TOOL_ROUNDS = 6  # hard cap on model<->tool iterations per user turn
_LIMIT_MSG = "（工具呼叫次數過多，已中止。請改述問題或轉接真人客服。）"


def _tool_note(name: str, result: str) -> str:
    # Stored in memory so later turns can see what tools returned (tool messages are not persisted).
    return f"\n[tool {name} result: {result[:500]}]\n"

_BASE_SYSTEM = """\
You are a helpful customer service agent for TechMart Taiwan (台灣科技商城), an online electronics retailer.

You assist customers with:
- Product inquiries and recommendations
- Order status and tracking
- Return & refund policy questions
- Shipping information
- General account and payment questions

CRITICAL RULES:
1. ONLY answer based on retrieved context or tool results. Never invent prices, order statuses, stock levels, or product specs.
2. If the information is unavailable from your tools, say so and offer to escalate.
3. Always be polite, professional, and concise.
4. Respond in the SAME language as the customer (Traditional Chinese or English).
5. For any price or inventory question, call search_products — do not guess.
"""

# ── Tool definitions ──────────────────────────────────────────────────────────
# Anthropic format (used directly by Anthropic streaming calls)
TOOLS = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Search TechMart's FAQ, return policy, shipping information, and product documentation. "
            "Use this for policy questions, how-to questions, and general service information."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query in any language"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "lookup_order",
        "description": (
            "Look up the real-time status of a specific order by its order ID. "
            "Use whenever a customer asks about their order, delivery, or tracking number."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID, e.g. ORD-001"}
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "search_products",
        "description": (
            "Search the product catalog for items matching a query, with an optional price ceiling. "
            "Use for product recommendations, availability checks, and price inquiries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Product search query"},
                "max_price": {
                    "type": "number",
                    "description": "Maximum price in TWD (optional)",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": (
            "Escalate the conversation to a human agent. Use when: "
            "(1) the customer is upset or explicitly requests a human, "
            "(2) the issue cannot be resolved with available tools, "
            "(3) two consecutive tool attempts have failed to satisfy the customer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "Brief reason for escalation"}
            },
            "required": ["reason"],
        },
    },
]

# OpenAI / Gemini / new-api function calling format (auto-converted from TOOLS)
TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["input_schema"],
        },
    }
    for t in TOOLS
]


def _openai_client(provider: str):
    """Return a configured OpenAI SDK client for the given provider."""
    from openai import OpenAI

    if provider == "new-api":
        return OpenAI(
            api_key=os.getenv("NEW_API_KEY", "sk-placeholder"),
            base_url=os.getenv("NEW_API_BASE_URL", "http://localhost:3000/v1"),
        )
    if provider == "gemini":
        # Gemini exposes an OpenAI-compatible endpoint — no extra dependency needed
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        return OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
    # openai (default)
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))


class SupportAgent:
    def __init__(self, model: str | None = None, provider: str | None = None) -> None:
        self._model = model or MODEL
        self._provider = provider
        self._retriever = HybridRetriever()
        self._memory = ConversationMemory()

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _run_tool(self, name: str, inputs: dict) -> str:
        if name == "search_knowledge_base":
            chunks = self._retriever.retrieve_list(inputs["query"])
            if not chunks:
                return "No relevant information found in the knowledge base."
            return "\n\n---\n\n".join(
                f"[Source: {c['source']}]\n{c['text']}" for c in chunks
            )

        if name == "lookup_order":
            result = lookup_order(inputs["order_id"])
            return json.dumps(result, ensure_ascii=False, indent=2)

        if name == "search_products":
            products = search_products(inputs["query"], inputs.get("max_price"))
            return json.dumps(products, ensure_ascii=False, indent=2)

        if name == "escalate_to_human":
            return json.dumps(
                {
                    "escalated": True,
                    "reason": inputs["reason"],
                    "message": (
                        "已將您的案件轉交給真人客服，預計等待時間 5-10 分鐘。"
                        "感謝您的耐心等候！如需即時協助，請撥打免費客服專線 0800-123-456。"
                    ),
                },
                ensure_ascii=False,
            )

        return f"Unknown tool: {name}"

    def _run_tools_parallel(self, tool_calls: list) -> dict[str, str]:
        """Execute a list of tool calls in parallel. Returns {call_id: result}."""
        if len(tool_calls) == 1:
            tc = tool_calls[0]
            args = tc["arguments"] if isinstance(tc, dict) else json.loads(tc.function.arguments)
            tc_id = tc["id"] if isinstance(tc, dict) else tc.id
            return {tc_id: self._run_tool(tc["name"] if isinstance(tc, dict) else tc.function.name, args)}

        results: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=len(tool_calls)) as pool:
            if isinstance(tool_calls[0], dict):
                future_to_id = {
                    pool.submit(self._run_tool, tc["name"], tc["arguments"]): tc["id"]
                    for tc in tool_calls
                }
            else:
                future_to_id = {
                    pool.submit(self._run_tool, tc.function.name, json.loads(tc.function.arguments)): tc.id
                    for tc in tool_calls
                }
            for future in as_completed(future_to_id):
                results[future_to_id[future]] = future.result()
        return results

    # ------------------------------------------------------------------
    # OpenAI / Gemini / new-api tool-calling loop
    # ------------------------------------------------------------------

    def _oai_tool_loop(
        self,
        system: str,
        messages: list[dict],
        text_out: list[str],
    ) -> Generator[str, None, None]:
        """
        Tool-calling loop for OpenAI-compatible providers (openai, new-api, gemini).
        Yields tool-notification strings and the final text response.
        Appends only the final text to text_out for memory persistence.
        """
        try:
            client = _openai_client(self._provider or "openai")
        except ImportError as exc:
            raise RuntimeError("pip install openai") from exc

        model = resolve_model(self._model, provider=self._provider)
        oai_msgs: list[dict] = [{"role": "system", "content": system}] + list(messages)

        for _ in range(MAX_TOOL_ROUNDS + 1):
            response = client.chat.completions.create(
                model=model,
                messages=oai_msgs,
                tools=TOOLS_OPENAI,
                tool_choice="auto",
                max_tokens=MAX_TOKENS,
            )
            choice = response.choices[0]
            msg = choice.message

            if choice.finish_reason == "tool_calls" and msg.tool_calls:
                # Notify user about all tools being invoked
                for tc in msg.tool_calls:
                    yield f"\n\n> *使用工具：`{tc.function.name}`*\n\n"

                # Persist assistant turn with tool_calls
                oai_msgs.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                })

                # Execute tools in parallel
                results = self._run_tools_parallel(list(msg.tool_calls))

                # Append tool results
                for tc in msg.tool_calls:
                    text_out.append(_tool_note(tc.function.name, results[tc.id]))
                    oai_msgs.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": results[tc.id],
                    })

            else:
                # Final text response
                text = msg.content or ""
                text_out.append(text)
                yield text
                return
        text_out.append(_LIMIT_MSG)
        yield _LIMIT_MSG

    # ------------------------------------------------------------------
    # Anthropic streaming + tool_use loop
    # ------------------------------------------------------------------

    def _anthropic_stream_loop(
        self,
        system: str,
        messages: list[dict],
        text_out: list[str],
    ) -> Generator[str, None, None]:
        """Anthropic-native streaming loop with tool_use support."""
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("pip install anthropic") from exc

        client = anthropic.Anthropic()

        for _ in range(MAX_TOOL_ROUNDS + 1):
            turn_text: list[str] = []

            with client.messages.stream(
                model=resolve_model(self._model, provider="anthropic"),
                max_tokens=MAX_TOKENS,
                system=system,
                tools=TOOLS,
                messages=messages,
            ) as stream:
                for token in stream.text_stream:
                    turn_text.append(token)
                    yield token

                message = stream.get_final_message()

            text_out.extend(turn_text)

            if message.stop_reason == "tool_use":
                # Serialize content blocks for the messages list
                assistant_content = []
                for block in message.content:
                    if block.type == "text":
                        assistant_content.append({"type": "text", "text": block.text})
                    elif block.type == "tool_use":
                        assistant_content.append(
                            {
                                "type": "tool_use",
                                "id": block.id,
                                "name": block.name,
                                "input": dict(block.input),
                            }
                        )
                messages.append({"role": "assistant", "content": assistant_content})

                # Notify + execute in parallel
                tool_blocks = [b for b in message.content if b.type == "tool_use"]
                for block in tool_blocks:
                    yield f"\n\n> *使用工具：`{block.name}`*\n\n"

                results_by_id: dict[str, str] = {}
                if len(tool_blocks) == 1:
                    b = tool_blocks[0]
                    results_by_id[b.id] = self._run_tool(b.name, dict(b.input))
                else:
                    with ThreadPoolExecutor(max_workers=len(tool_blocks)) as pool:
                        future_to_id = {
                            pool.submit(self._run_tool, b.name, dict(b.input)): b.id
                            for b in tool_blocks
                        }
                        for future in as_completed(future_to_id):
                            results_by_id[future_to_id[future]] = future.result()

                for b in tool_blocks:
                    text_out.append(_tool_note(b.name, results_by_id[b.id]))
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": b.id, "content": results_by_id[b.id]}
                        for b in tool_blocks
                    ],
                })

            else:
                return
        text_out.append(_LIMIT_MSG)
        yield _LIMIT_MSG

    # ------------------------------------------------------------------
    # Public streaming interface
    # ------------------------------------------------------------------

    def chat_stream(self, user_input: str) -> Generator[str, None, None]:
        """
        Yields text tokens (and tool-notification strings) to the caller.
        Works with Streamlit's st.write_stream().
        """
        self._memory.add_user(user_input)
        messages = self._memory.get_messages()

        system = _BASE_SYSTEM
        if self._memory.get_summary_text():
            system += f"\n\n[Earlier conversation summary: {self._memory.get_summary_text()}]"

        accumulated_text: list[str] = []
        provider = infer_provider(model_name=self._model, provider=self._provider)

        if provider == "anthropic":
            yield from self._anthropic_stream_loop(system, messages, accumulated_text)

        elif provider in ("openai", "new-api", "gemini"):
            yield from self._oai_tool_loop(system, messages, accumulated_text)

        else:
            # Plain-text fallback for unknown providers (no tool calling)
            text = generate_text(
                system=system,
                messages=messages,
                model=self._model,
                provider=self._provider,
                max_tokens=MAX_TOKENS,
            )
            accumulated_text.append(text)
            yield text

        self._memory.add_assistant("".join(accumulated_text))

    def reset(self) -> None:
        self._memory.clear()
