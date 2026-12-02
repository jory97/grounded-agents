import json
import os
import time
from typing import Any, Optional


def extract_tool_calls(provider: Optional[str], response: Any) -> list[dict[str, Any]]:
    """Extract tool/function calls from a provider-specific response object.

    Returns a list of {id, name, arguments} dicts for each tool call.
    The `id` field may be None for providers that don't assign call IDs (e.g. Gemini).
    """
    provider_name = (provider or "").strip().lower()

    if provider_name == "gemini" and getattr(response, "candidates", None):
        # Native google-generativeai response shape (no call ids)
        return [
            {"id": None, "name": fc.name, "arguments": dict(fc.args or {})}
            for cand in response.candidates
            for part in getattr(getattr(cand, "content", None), "parts", []) or []
            if (fc := getattr(part, "function_call", None))
        ]

    if provider_name in ("openai", "new-api", "gemini"):
        tool_calls: list[dict[str, Any]] = []
        for choice in getattr(response, "choices", []) or []:
            message = getattr(choice, "message", None)
            for tc in getattr(message, "tool_calls", []) or []:
                function = getattr(tc, "function", None)
                arguments: dict[str, Any] = {}
                if function:
                    raw_args = getattr(function, "arguments", "") or ""
                    try:
                        arguments = json.loads(raw_args) if raw_args else {}
                    except json.JSONDecodeError:
                        arguments = {"raw": raw_args}
                tool_calls.append(
                    {
                        "id": getattr(tc, "id", None),
                        "name": getattr(function, "name", None),
                        "arguments": arguments,
                    }
                )
        return tool_calls

    return []


def infer_provider(model_name: Optional[str] = None, provider: Optional[str] = None) -> str:
    """Infer the LLM provider from the selected model or explicit environment value."""
    explicit_provider = (
        provider or os.getenv("LLM_PROVIDER") or os.getenv("DEFAULT_PROVIDER") or ""
    ).strip().lower()
    if explicit_provider:
        return explicit_provider

    model = (model_name or os.getenv("DEFAULT_MODEL") or os.getenv("MODEL") or "").lower()
    if not model:
        return "anthropic"

    if any(token in model for token in ("claude", "anthropic")):
        return "anthropic"
    if any(token in model for token in ("gpt", "o1", "o3", "openai")):
        return "openai"
    if any(token in model for token in ("gemini", "palm")):
        return "gemini"

    return "anthropic"


def resolve_model(model: Optional[str] = None, provider: Optional[str] = None) -> str:
    """Resolve the final model name based on explicit input or defaults."""
    if model:
        return model

    env_model = os.getenv("DEFAULT_MODEL") or os.getenv("MODEL")
    if env_model:
        return env_model

    provider_name = infer_provider(provider=provider)
    defaults = {
        "anthropic": "claude-sonnet-4-6",
        "openai": "gpt-4.1-mini",
        "gemini": "gemini-2.0-flash",
        "new-api": "gpt-4.1-mini",
    }
    return defaults.get(provider_name, defaults["anthropic"])


def get_api_key(provider: Optional[str] = None) -> Optional[str]:
    provider_name = infer_provider(provider=provider)
    if provider_name == "openai":
        return os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
    if provider_name == "gemini":
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if provider_name == "new-api":
        return os.getenv("NEW_API_KEY", "sk-placeholder")
    return os.getenv("ANTHROPIC_API_KEY")


def _retry(fn, attempts: int = 4):
    """Call fn(), retrying transient errors (429/5xx/timeouts) with exponential backoff."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            transient = status in (408, 429, 500, 502, 503, 529) or type(exc).__name__ in (
                "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",
            )
            if not transient or i == attempts - 1:
                raise
            time.sleep(2 ** i)


def generate_text(
    prompt: str = "",
    *,
    system: Optional[str] = None,
    messages: Optional[list[dict[str, Any]]] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> str:
    """Generate text and always return a plain string.

    For tool-calling loops (support agent), use the provider SDKs directly
    rather than this function, since tool use requires managing multi-turn
    response objects.
    """
    provider_name = infer_provider(model_name=model, provider=provider)
    selected_model = resolve_model(model=model, provider=provider_name)

    # ── Anthropic ────────────────────────────────────────────────────────────
    if provider_name == "anthropic":
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("pip install anthropic") from exc

        client = anthropic.Anthropic(api_key=get_api_key(provider_name))
        payload_messages = messages or [{"role": "user", "content": prompt}]
        kwargs: dict[str, Any] = {}
        if system:
            kwargs["system"] = system
        response = _retry(lambda: client.messages.create(
            model=selected_model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=payload_messages,
            **kwargs,
        ))
        return "".join(getattr(b, "text", "") for b in response.content or [])

    # ── OpenAI ───────────────────────────────────────────────────────────────
    if provider_name == "openai":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("pip install openai") from exc

        client = OpenAI(api_key=get_api_key(provider_name))
        payload: list[dict[str, Any]] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend(messages or [{"role": "user", "content": prompt}])
        response = _retry(lambda: client.chat.completions.create(
            model=selected_model,
            messages=payload,
            max_tokens=max_tokens,
            temperature=temperature,
        ))
        return response.choices[0].message.content or ""

    # ── new-api (self-hosted OpenAI-compatible gateway) ──────────────────────
    if provider_name == "new-api":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("pip install openai") from exc

        client = OpenAI(
            api_key=get_api_key(provider_name),
            base_url=os.getenv("NEW_API_BASE_URL", "http://localhost:3000/v1"),
        )
        payload = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend(messages or [{"role": "user", "content": prompt}])
        response = _retry(lambda: client.chat.completions.create(
            model=selected_model,
            messages=payload,
            max_tokens=max_tokens,
            temperature=temperature,
        ))
        return response.choices[0].message.content or ""

    # ── Gemini ───────────────────────────────────────────────────────────────
    if provider_name == "gemini":
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise RuntimeError("pip install google-generativeai") from exc

        api_key = get_api_key(provider_name)
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY")

        genai.configure(api_key=api_key)
        model_client = genai.GenerativeModel(model_name=selected_model, system_instruction=system)

        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [m["content"] if isinstance(m.get("content"), str) else str(m.get("content", ""))],
            }
            for m in (messages or [{"role": "user", "content": prompt}])
        ]
        response = _retry(lambda: model_client.generate_content(
            contents,
            generation_config={"max_output_tokens": max_tokens, "temperature": temperature},
        ))
        return getattr(response, "text", str(response))

    raise ValueError(f"Unsupported provider: {provider_name}")
