import json
import unittest
from pathlib import Path

from evals.run_agent_eval import check
from project1_support_bot.tools.order_tool import lookup_order, search_products


class OrderAuth(unittest.TestCase):
    def test_correct_phone(self):
        r = lookup_order("ord-001", "1234")
        self.assertTrue(r["found"])
        self.assertNotIn("phone_last4", r)

    def test_wrong_or_missing_phone_same_reply_as_unknown_id(self):
        unknown = lookup_order("ORD-999", "1234")
        self.assertFalse(unknown["found"])
        self.assertEqual(lookup_order("ORD-001", "0000"), unknown)
        self.assertEqual(lookup_order("ORD-001"), unknown)


class ProductSearch(unittest.TestCase):
    def test_chinese_query_ranks_apple_phone_first(self):
        self.assertIn("iPhone", search_products("蘋果手機")[0]["name"])

    def test_no_match_returns_empty(self):
        self.assertEqual(search_products("火星探測器"), [])

    def test_price_ceiling(self):
        self.assertTrue(all(p["price"] <= 10000 for p in search_products("耳機", max_price=10000)))


class EvalHarness(unittest.TestCase):
    def test_case_files_valid_and_check_works(self):
        d = Path(__file__).parent.parent / "evals"
        self.assertTrue(json.loads((d / "retrieval_cases.json").read_text(encoding="utf8")))
        cases = json.loads((d / "agent_cases.json").read_text(encoding="utf8"))
        self.assertEqual(check(cases[2], ["lookup_order"], "追蹤 TW1234567890"), [])
        self.assertTrue(check(cases[2], [], "x"))


if __name__ == "__main__":
    unittest.main()


class Chunking(unittest.TestCase):
    def test_chunks_carry_heading_breadcrumb(self):
        from project1_support_bot.rag.ingest import chunk_markdown

        chunks = chunk_markdown("# 政策\n\n## 退貨\n\n七天內可退。\n\n## 運送\n\n三天到貨。")
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("政策 > 退貨\n"))
        self.assertIn("三天到貨", chunks[1])
