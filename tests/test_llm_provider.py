import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm_provider import extract_tool_calls, infer_provider, resolve_model


class LLMProviderTests(unittest.TestCase):
    def test_infer_provider_from_model_name(self) -> None:
        self.assertEqual(infer_provider("claude-sonnet-4-6"), "anthropic")
        self.assertEqual(infer_provider("gpt-4.1-mini"), "openai")
        self.assertEqual(infer_provider("gemini-2.0-flash"), "gemini")

    def test_resolve_model_uses_env_defaults(self) -> None:
        with patch.dict(os.environ, {"DEFAULT_MODEL": "gpt-4.1-mini"}, clear=False):
            self.assertEqual(resolve_model(), "gpt-4.1-mini")

    def test_resolve_model_prefers_explicit_model(self) -> None:
        with patch.dict(os.environ, {"DEFAULT_MODEL": "claude-sonnet-4-6"}, clear=False):
            self.assertEqual(resolve_model("gpt-4.1-mini", provider="openai"), "gpt-4.1-mini")

    def test_extract_tool_calls_from_openai_response(self) -> None:
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="lookup_order",
                                    arguments='{"order_id":"ORD-001"}',
                                ),
                            )
                        ]
                    )
                )
            ]
        )
        tool_calls = extract_tool_calls("openai", response)
        self.assertEqual(tool_calls[0]["name"], "lookup_order")
        self.assertEqual(tool_calls[0]["arguments"]["order_id"], "ORD-001")

    def test_extract_tool_calls_from_gemini_response(self) -> None:
        response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                function_call=SimpleNamespace(
                                    name="search_products",
                                    args={"query": "phone", "max_price": 30000},
                                )
                            )
                        ]
                    )
                )
            ]
        )
        tool_calls = extract_tool_calls("gemini", response)
        self.assertEqual(tool_calls[0]["name"], "search_products")
        self.assertEqual(tool_calls[0]["arguments"]["query"], "phone")


if __name__ == "__main__":
    unittest.main()
