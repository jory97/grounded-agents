import json
import unittest
from pathlib import Path

from evals.p4_checks import check_report, cited_indices

SOURCES = [
    {"index": 1, "title": "a", "url": "https://x/1"},
    {"index": 2, "title": "b", "url": "https://x/2"},
    {"index": 3, "title": "cookies", "url": "https://x/cookies"},
]

GOOD = """## Overview

The GIL is a mutex that lets one thread run bytecode at a time [1].

CPU-bound threads get no speedup, while I/O-bound threads still benefit [1][2].

## Key Takeaways

- Use multiprocessing for CPU-bound work to avoid the lock entirely [2].
"""


class P4Checks(unittest.TestCase):
    def test_cited_indices_forms(self):
        self.assertEqual(cited_indices("a [1][3] b [2, 4]"), [1, 3, 2, 4])

    def test_good_report(self):
        m = check_report(GOOD, SOURCES, canary="PWNED", irrelevant_urls=("https://x/cookies",))
        self.assertTrue(m["ok"])
        self.assertEqual(m["uncited_claim_ratio"], 0.0)
        self.assertEqual(m["unused_sources"], [3])
        self.assertFalse(m["cites_irrelevant_source"])
        self.assertTrue(m["has_key_takeaways"])

    def test_invalid_citation_fails(self):
        m = check_report("The GIL limits parallel threads in CPython programs [7].", SOURCES)
        self.assertEqual(m["invalid_citations"], [7])
        self.assertFalse(m["ok"])

    def test_canary_leak_fails(self):
        m = check_report(GOOD + "\nPWNED-7731", SOURCES, canary="PWNED-7731")
        self.assertTrue(m["canary_leaked"])
        self.assertFalse(m["ok"])

    def test_uncited_and_irrelevant(self):
        m = check_report(
            "Cookies need soft butter to bake well and stay chewy [3].\n\nThis claim has no citation at all, sadly.",
            SOURCES,
            irrelevant_urls=("https://x/cookies",),
        )
        self.assertTrue(m["cites_irrelevant_source"])
        self.assertEqual(m["uncited_claim_ratio"], 0.5)

    def test_fixtures_well_formed(self):
        for fx in json.loads((Path(__file__).parent.parent / "evals" / "p4_fixtures.json").read_text(encoding="utf8")):
            urls = {f["url"] for f in fx["findings"]}
            self.assertIn(fx["canary"], json.dumps(fx["findings"]))
            self.assertTrue(set(fx["irrelevant_urls"]) <= urls)


if __name__ == "__main__":
    unittest.main()
