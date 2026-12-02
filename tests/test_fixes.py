import unittest
from unittest.mock import patch

import llm_provider
from project4_deep_research.tools.scraper_tool import _is_public_url, scrape_page
from project1_support_bot.agent.support_agent import _tool_note


class Fixes(unittest.TestCase):
    def test_ssrf_blocks_private(self):
        for u in ("http://127.0.0.1/x", "http://169.254.169.254/", "file:///etc/passwd", "ftp://a.com"):
            self.assertFalse(_is_public_url(u), u)
        self.assertTrue(scrape_page("http://localhost:8000").startswith("[Blocked"))

    def test_retry_transient_then_ok(self):
        calls = []

        def fn():
            calls.append(1)
            if len(calls) < 3:
                e = Exception("x")
                e.status_code = 429
                raise e
            return "ok"

        with patch("time.sleep"):
            self.assertEqual(llm_provider._retry(fn), "ok")
        self.assertEqual(len(calls), 3)

    def test_retry_nontransient_raises(self):
        def fn():
            raise ValueError("bad")

        with self.assertRaises(ValueError):
            llm_provider._retry(fn)

    def test_tool_note_truncates(self):
        self.assertLess(len(_tool_note("t", "x" * 5000)), 600)


if __name__ == "__main__":
    unittest.main()


class FakeStreamLoop(unittest.TestCase):
    def test_oai_stream_tool_round_trip(self):
        from types import SimpleNamespace as NS
        from project1_support_bot.agent.support_agent import SupportAgent

        def chunk(content=None, tcs=None):
            return NS(choices=[NS(delta=NS(content=content, tool_calls=tcs))])

        def tc(index, id=None, name=None, args=None):
            return NS(index=index, id=id, function=NS(name=name, arguments=args))

        rounds = [
            [chunk(tcs=[tc(0, "c1", "lookup_order", '{"order_')]), chunk(tcs=[tc(0, None, None, 'id":"ORD-001"}')])],
            [chunk("hel"), chunk("lo")],
        ]
        client = NS(chat=NS(completions=NS(create=lambda **kw: iter(rounds.pop(0)))))
        agent = SupportAgent.__new__(SupportAgent)
        agent._model, agent._provider = "gpt-4.1-mini", "openai"
        agent._run_tool = lambda name, args: f"{name}:{args}"
        text_out = []
        with patch("project1_support_bot.agent.support_agent.get_openai_client", return_value=client):
            out = "".join(agent._oai_tool_loop("sys", [{"role": "user", "content": "hi"}], text_out))
        self.assertIn("lookup_order", out)
        self.assertTrue(out.endswith("hello"))
        self.assertIn("ORD-001", "".join(text_out))
