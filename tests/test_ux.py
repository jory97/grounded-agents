"""User-facing failure paths (no API key, no network)."""
import pytest

from llm_provider import fast_model, provider_default_model
from project1_support_bot.agent import memory, support_agent
from project4_deep_research.agent import research_agent
from project4_deep_research.main import save_report


def boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_env_model_does_not_leak_to_another_provider(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("DEFAULT_PROVIDER", "anthropic")
    monkeypatch.setenv("DEFAULT_MODEL", "claude-custom")
    monkeypatch.setenv("SUMMARIZE_MODEL", "claude-small")
    assert provider_default_model("anthropic") == "claude-custom"
    assert provider_default_model("openai") == "gpt-4.1-mini"
    assert fast_model() == "claude-small"
    assert fast_model("openai") == "gpt-4.1-mini"


def test_failed_summary_keeps_history(monkeypatch):
    monkeypatch.setattr(memory, "generate_text", boom)
    m = memory.ConversationMemory(max_turns=4)
    for i in range(5):
        m.add_user(f"q{i}")
        m.add_assistant(f"a{i}")
    assert len(m.messages) == 10


def test_failed_reply_drops_unanswered_question(monkeypatch):
    monkeypatch.setattr(support_agent, "generate_text", boom)
    agent = support_agent.SupportAgent(model="x", provider="unknown", retriever=object())
    with pytest.raises(RuntimeError):
        list(agent.chat_stream("hi"))
    assert agent._memory.messages == []


def test_research_survives_failing_question_and_critic(monkeypatch, tmp_path):
    def research(q):
        if q == "bad":
            boom()
        return [{"url": "u", "title": "t", "summary": "s", "question": q}]

    monkeypatch.setattr(research_agent, "decompose_query", lambda t: ["good", "bad"])
    monkeypatch.setattr(research_agent, "research_question", research)
    monkeypatch.setattr(research_agent, "synthesize_report", lambda t, f: ("report", [{"index": 1, "title": "t", "url": "u"}]))
    monkeypatch.setattr(research_agent, "critique_report", boom)
    report, sources = research_agent.run_research("topic")
    assert report == "report"
    assert "[t](u)" in save_report("topic", report, sources, tmp_path).read_text(encoding="utf8")
