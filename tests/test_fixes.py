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
