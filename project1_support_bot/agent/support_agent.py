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
from concurrent.futures import ThreadPoolExecutor
from typing import Generator

from dotenv import load_dotenv

from llm_provider import generate_text, get_openai_client, infer_provider, resolve_model

load_dotenv()

from project1_support_bot.rag.retriever import HybridRetriever
from project1_support_bot.tools.order_tool import lookup_order, search_products
from project1_support_bot.agent.memory import ConversationMemory

MODEL = os.getenv("DEFAULT_MODEL") or None  # None: provider default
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
6. Before lookup_order, ask the customer for BOTH the order ID and the last 4 digits of the phone number on the order. Never guess or reuse digits the customer did not give you.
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
                "order_id": {"type": "string", "description": "Order ID, e.g. ORD-001"},
                "phone_last4": {"type": "string", "description": "Last 4 digits of the phone number on the order, supplied by the customer"},
            },
            "required": ["order_id", "phone_last4"],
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


class SupportAgent:
    def __init__(
        self, model: str | None = None, provider: str | None = None, retriever: HybridRetriever | None = None
    ) -> None:
        self._retriever = retriever or HybridRetriever()
        self._memory = ConversationMemory()
        self.use_model(model or MODEL, provider)

    def use_model(self, model: str | None, provider: str | None) -> None:
        """Switch model without losing the conversation."""
        self._model = model
        self._provider = self._memory.provider = provider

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
            result = lookup_order(inputs["order_id"], inputs.get("phone_last4", ""))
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

    def _run_tools_parallel(self, calls: list[dict]) -> dict[str, str]:
        """Run [{id, name, arguments}] calls (in parallel if several). Returns {id: result}."""
        def run(c: dict) -> str:
            try:
                return self._run_tool(c["name"], c["arguments"])
            except Exception as exc:  # bad/missing args or tool failure: let the model see it and recover
                return f"Tool error ({type(exc).__name__}): {exc}"

        if len(calls) == 1:
            return {calls[0]["id"]: run(calls[0])}
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            return dict(zip((c["id"] for c in calls), pool.map(run, calls)))

    def _exec_and_note(self, calls: list[dict], text_out: list[str]) -> dict[str, str]:
        """Run tools, record results in memory text, return {id: result}."""
        results = self._run_tools_parallel(calls)
        for c in calls:
            text_out.append(_tool_note(c["name"], results[c["id"]]))
        return results

    # ------------------------------------------------------------------
    # OpenAI / Gemini / new-api streaming tool-calling loop
    # ------------------------------------------------------------------

    def _oai_tool_loop(
        self,
        system: str,
        messages: list[dict],
        text_out: list[str],
    ) -> Generator[str, None, None]:
        """Streaming tool loop for OpenAI-compatible providers (openai, new-api, gemini)."""
        client = get_openai_client(self._provider or "openai")
        model = resolve_model(self._model, provider=self._provider)
        oai_msgs: list[dict] = [{"role": "system", "content": system}] + list(messages)

        for _ in range(MAX_TOOL_ROUNDS + 1):
            stream = client.chat.completions.create(
                model=model,
                messages=oai_msgs,
                tools=TOOLS_OPENAI,
                tool_choice="auto",
                max_tokens=MAX_TOKENS,
                stream=True,
            )
            content: list[str] = []
            partial: dict[int, dict] = {}  # tool-call deltas arrive in pieces, keyed by index
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content.append(delta.content)
                    text_out.append(delta.content)
                    yield delta.content
                for tc in delta.tool_calls or []:
                    d = partial.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                    d["id"] = tc.id or d["id"]
                    if tc.function:
                        d["name"] += tc.function.name or ""
                        d["args"] += tc.function.arguments or ""

            if not partial:
                return

            raw = [partial[i] for i in sorted(partial)]
            for i, d in enumerate(raw):
                d["id"] = d["id"] or f"call_{i}"  # some gateways omit ids
            oai_msgs.append({
                "role": "assistant",
                "content": "".join(content),
                "tool_calls": [
                    {"id": d["id"], "type": "function", "function": {"name": d["name"], "arguments": d["args"]}}
                    for d in raw
                ],
            })
            calls = []
            for d in raw:
                yield f"\n\n> *使用工具：`{d['name']}`*\n\n"
                try:
                    args = json.loads(d["args"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append({"id": d["id"], "name": d["name"], "arguments": args})
            results = self._exec_and_note(calls, text_out)
            for c in calls:
                oai_msgs.append({"role": "tool", "tool_call_id": c["id"], "content": results[c["id"]]})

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
            with client.messages.stream(
                model=resolve_model(self._model, provider="anthropic"),
                max_tokens=MAX_TOKENS,
                system=system,
                tools=TOOLS,
                messages=messages,
            ) as stream:
                for token in stream.text_stream:
                    text_out.append(token)
                    yield token
                message = stream.get_final_message()

            if message.stop_reason != "tool_use":
                return

            # The SDK blocks are serialisable as-is
            messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in message.content]})
            calls = [
                {"id": b.id, "name": b.name, "arguments": dict(b.input)}
                for b in message.content if b.type == "tool_use"
            ]
            for c in calls:
                yield f"\n\n> *使用工具：`{c['name']}`*\n\n"
            results = self._exec_and_note(calls, text_out)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": c["id"], "content": results[c["id"]]}
                    for c in calls
                ],
            })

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

        answered = False
        try:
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
            answered = True
        finally:
            if not answered:  # error or interrupted stream: drop the unanswered question
                self._memory.messages.pop()

        self._memory.add_assistant("".join(accumulated_text))

    def reset(self) -> None:
        self._memory.clear()
