"""
Orchestrates the Plan → Execute → Reflect research loop.

Flow:
  1. Planner  decomposes the topic into sub-questions
  2. Researcher searches + scrapes each sub-question (parallelized)
  3. Synthesizer builds a draft report with numbered citations
  4. Critic    identifies gaps → if found, repeat from step 2 (max 3 rounds)

Optimizations vs. original:
  - Sub-questions researched in parallel (ThreadPoolExecutor)
  - Global URL deduplication across all rounds — no source scraped twice
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable


from project4_deep_research.agent.planner import decompose_query
from project4_deep_research.agent.researcher import research_question
from project4_deep_research.agent.synthesizer import synthesize_report
from project4_deep_research.agent.critic import critique_report

MAX_ROUNDS = 3


def run_research(
    topic: str,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[str, list[dict]]:
    """
    Run the full research pipeline.

    Args:
        topic:       The research topic / question.
        on_progress: Optional callback receiving progress log strings.

    Returns:
        (final_report_markdown, sources_list)
        sources_list items: {index, title, url}
    """

    def log(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    log(f"[Planner] Decomposing topic: {topic}")
    sub_questions = decompose_query(topic)
    log(f"[Planner] {len(sub_questions)} sub-questions generated:")
    for i, q in enumerate(sub_questions, 1):
        log(f"  {i}. {q}")

    all_findings: list[dict] = []
    seen_urls: set[str] = set()
    report = ""
    sources: list[dict] = []

    for round_num in range(1, MAX_ROUNDS + 1):
        log(f"\n[Research Round {round_num}/{MAX_ROUNDS}] Investigating {len(sub_questions)} question(s) in parallel...")

        # Research all sub-questions concurrently
        with ThreadPoolExecutor(max_workers=max(1, len(sub_questions))) as pool:
            future_to_q = {
                pool.submit(research_question, q): q for q in sub_questions
            }
            for future in as_completed(future_to_q):
                q = future_to_q[future]
                try:
                    findings = future.result()
                except Exception as exc:  # one bad question must not throw away the others
                    log(f"  ✗ [{q[:60]}] failed: {type(exc).__name__}: {exc}")
                    continue

                # Deduplicate by URL globally across all rounds
                new_findings = [f for f in findings if f["url"] not in seen_urls]
                seen_urls.update(f["url"] for f in new_findings)
                all_findings.extend(new_findings)

                log(f"  ✓ [{q[:60]}] → {len(new_findings)} new source(s)")

        if not all_findings:
            return "No usable sources found. Try rewording the topic, or check your network and API settings.", []

        log(f"\n[Synthesizer] Building report from {len(all_findings)} total source(s)...")
        try:
            report, sources = synthesize_report(topic, all_findings)
        except Exception as exc:
            if not report:
                raise
            log(f"[Synthesizer] failed ({type(exc).__name__}); keeping the previous draft.")
            break

        if round_num < MAX_ROUNDS:
            log("\n[Critic] Reviewing report for gaps...")
            try:
                gaps = critique_report(topic, report, sources)
            except Exception as exc:
                log(f"[Critic] failed ({type(exc).__name__}); keeping the current report.")
                break
            if not gaps:
                log("[Critic] Report is complete. No significant gaps.")
                break
            log(f"[Critic] {len(gaps)} gap(s) identified → scheduling follow-up searches")
            for g in gaps:
                log(f"  • {g}")
            sub_questions = gaps
        else:
            log(f"\n[Research] Reached max rounds ({MAX_ROUNDS}). Finalizing.")

    return report, sources
