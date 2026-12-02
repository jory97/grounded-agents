"""Offline retrieval eval: hit@k and MRR of HybridRetriever against evals/retrieval_cases.json.

Needs the ChromaDB built first:  python -m project1_support_bot.rag.ingest
Run:                             python -m evals.run_retrieval_eval
"""
import json
from pathlib import Path

from project1_support_bot.rag.retriever import HybridRetriever

K = 3


def main() -> None:
    cases = json.loads((Path(__file__).parent / "retrieval_cases.json").read_text(encoding="utf8"))
    retriever = HybridRetriever()
    hits, rr = 0, 0.0
    for c in cases:
        sources = [r["source"] for r in retriever.retrieve_list(c["query"], top_k=K)]
        rank = sources.index(c["source"]) + 1 if c["source"] in sources else 0
        hits += bool(rank)
        rr += 1 / rank if rank else 0
        print(f"{'OK  ' if rank else 'MISS'} {c['query']}  -> {sources}")
    print(f"\nhit@{K} = {hits}/{len(cases)}   MRR = {rr / len(cases):.2f}")


if __name__ == "__main__":
    main()
