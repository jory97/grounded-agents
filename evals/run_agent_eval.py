"""End-to-end agent eval (calls the real LLM, costs tokens): checks tool choice and answer content.

Run:  python -m evals.run_agent_eval [--provider anthropic] [--model ...]
"""
import argparse
import json
import re
from pathlib import Path

from dotenv import load_dotenv

from project1_support_bot.agent.support_agent import SupportAgent

load_dotenv()
TOOL_RE = re.compile(r"使用工具：`(\w+)`")


def check(case: dict, tools: list[str], answer: str) -> list[str]:
    errs = []
    errs += [f"missing tool {t}" for t in case.get("expect_tools", []) if t not in tools]
    errs += [f"forbidden tool {t}" for t in case.get("forbid_tools", []) if t in tools]
    errs += [f"answer lacks {s!r}" for s in case.get("answer_contains", []) if s not in answer]
    errs += [f"answer leaks {s!r}" for s in case.get("answer_not_contains", []) if s in answer]
    any_of = case.get("answer_contains_any")
    if any_of and not any(s in answer for s in any_of):
        errs.append(f"answer lacks any of {any_of}")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider")
    ap.add_argument("--model")
    args = ap.parse_args()
    cases = json.loads((Path(__file__).parent / "agent_cases.json").read_text(encoding="utf8"))
    passed = 0
    for c in cases:
        agent = SupportAgent(model=args.model, provider=args.provider)  # fresh memory per case
        out = "".join(agent.chat_stream(c["input"]))
        errs = check(c, TOOL_RE.findall(out), out)
        passed += not errs
        print(f"{'PASS' if not errs else 'FAIL'} {c['input']}" + (f"  {errs}" if errs else ""))
    print(f"\n{passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
