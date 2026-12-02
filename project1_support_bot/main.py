"""
TechMart Customer Support Bot — Streamlit UI

Run:
    pip install -e .
    streamlit run project1_support_bot/main.py
"""

import logging

import streamlit as st

from llm_provider import infer_provider, provider_default_model
from project1_support_bot.agent.support_agent import SupportAgent
from project1_support_bot.rag.retriever import HybridRetriever

PROVIDERS = ["anthropic", "openai", "gemini", "new-api"]
TOOL_LABELS = {
    "search_knowledge_base": "查詢知識庫",
    "lookup_order": "查詢訂單",
    "search_products": "搜尋商品",
    "escalate_to_human": "轉接真人客服",
}


def friendly(stream):
    """Show customers what is happening instead of internal tool names."""
    for chunk in stream:
        for name, label in TOOL_LABELS.items():
            chunk = chunk.replace(f"使用工具：`{name}`", f"{label}中…")
        yield chunk


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TechMart 客服中心",
    page_icon="🛒",
    layout="centered",
)

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "llm_provider" not in st.session_state:
    configured = infer_provider()
    st.session_state.llm_provider = configured if configured in PROVIDERS else PROVIDERS[0]
    st.session_state.llm_model = provider_default_model(st.session_state.llm_provider)


@st.cache_resource(show_spinner="載入知識庫中…")
def get_retriever() -> HybridRetriever:
    return HybridRetriever()  # read-only, safe to share between visitors


# One agent per browser session: it holds the conversation memory.
if "agent" not in st.session_state:
    try:
        st.session_state.agent = SupportAgent(retriever=get_retriever())
    except Exception as exc:
        logging.exception("startup failed")
        st.error(f"客服系統啟動失敗：{exc}")
        st.stop()

agent = st.session_state.agent


def reset_model() -> None:
    st.session_state.llm_model = provider_default_model(st.session_state.llm_provider)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 快速測試問題")
    quick_questions = [
        "你們的退換貨政策是什麼？",
        "ORD-001 我的訂單到哪了？",
        "推薦一支預算 30000 元內的手機",
        "你們有哪些運送方式？",
        "AirPods Pro 現在多少錢？",
        "我想退貨，該怎麼做？",
    ]
    for q in quick_questions:
        if st.button(q, use_container_width=True):
            st.session_state["_quick_input"] = q
    st.caption("示範訂單：ORD-001，手機末四碼 1234")

    st.divider()
    st.selectbox("LLM Provider", PROVIDERS, key="llm_provider", on_change=reset_model)
    st.text_input("Model", key="llm_model", help="例如: claude-sonnet-4-6、gpt-4.1-mini、gemini-2.0-flash")
    agent.use_model(st.session_state.llm_model.strip() or None, st.session_state.llm_provider)

    st.divider()
    if st.button("🗑️ 清除對話記錄", use_container_width=True):
        agent.reset()
        st.session_state.chat_history = []
        st.rerun()

    st.markdown(
        """
        <small>
        **功能特點**<br>
        ✅ Agentic RAG（知識庫檢索）<br>
        ✅ 訂單查詢（Function Calling）<br>
        ✅ 商品搜尋（工具互用）<br>
        ✅ 對話記憶（自動摘要）<br>
        ✅ Streaming 串流輸出<br>
        ✅ 真人升級判斷
        </small>
        """,
        unsafe_allow_html=True,
    )

# ── Main chat UI ──────────────────────────────────────────────────────────────
st.title("🛒 TechMart 客服中心")
st.caption(
    f"AI 智能客服 · 24/7 全天候服務 · Powered by {st.session_state.llm_provider}/{st.session_state.llm_model}"
)

# Render chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle quick-question button clicks
prefill = st.session_state.pop("_quick_input", None)

# Chat input
user_input = st.chat_input("請輸入您的問題...", key="chat_input")
if prefill:
    user_input = prefill

if user_input:
    # Show user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream assistant response
    with st.chat_message("assistant"):
        try:
            response_text = st.write_stream(friendly(agent.chat_stream(user_input)))
        except Exception as exc:
            logging.exception("chat failed")
            st.error(
                "抱歉，目前無法回覆，請稍後再試，或撥打客服專線 0800-123-456。"
                f"（{type(exc).__name__}；若持續發生，請檢查側欄的 Provider、Model 與 API key）"
            )
        else:
            st.session_state.chat_history.append({"role": "assistant", "content": response_text})
