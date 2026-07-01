# Mai Agent

Two production-ready AI agent implementations demonstrating different agentic patterns:

| | Project | Pattern |
|---|---|---|
| **P1** | E-Commerce Customer Support Bot | RAG + Tool Use + Conversation Memory |
| **P4** | Deep Research Agent | Multi-Agent Pipeline (Plan → Execute → Reflect) |

---

## Architecture Overview

### Project 1 — Customer Support Bot

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  SupportAgent  (streaming tool-use loop)                │
│                                                         │
│  ┌─────────────┐   tool call    ┌──────────────────┐   │
│  │     LLM     │ ─────────────► │  Tool Router     │   │
│  │  (any prov.)│ ◄───────────── │                  │   │
│  └─────────────┘   tool result  │  search_kb       │   │
│         │                       │  lookup_order    │   │
│         ▼                       │  search_products │   │
│  ┌─────────────┐                │  escalate        │   │
│  │  Streaming  │                └──────┬───────────┘   │
│  │   Output    │                       │               │
│  └─────────────┘              ┌────────▼────────┐      │
│                               │  HybridRetriever │      │
│  ┌─────────────┐              │  BM25 (jieba) +  │      │
│  │ Conversation│              │  Semantic embed  │      │
│  │   Memory    │              │  RRF Fusion      │      │
│  │ (sliding w.)│              └──────────────────┘      │
│  └─────────────┘                                        │
└─────────────────────────────────────────────────────────┘
```

**Key components:**

- **HybridRetriever** — Combines BM25 (keyword, jieba Chinese tokenization) + semantic embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) via Reciprocal Rank Fusion
- **Multi-provider tool use** — Anthropic (native streaming + tool_use), OpenAI / new-api (function calling), Gemini (OpenAI-compatible endpoint)
- **ConversationMemory** — Sliding-window with automatic LLM summarization of older turns

---

### Project 4 — Deep Research Agent

```
Topic
  │
  ▼
┌──────────┐    sub-questions     ┌──────────────────────────────┐
│ Planner  │ ───────────────────► │  Researcher × N  (parallel)  │
│  (haiku) │                      │                              │
└──────────┘                      │  AnySearch / DuckDuckGo      │
                                  │     │                        │
                                  │     ▼ scrape (parallel)      │
                                  │  summarize with fast model   │
                                  └─────────────┬────────────────┘
                                                │ findings + URL dedup
                                                ▼
                                       ┌────────────────┐
                                       │  Synthesizer   │
                                       │  (full report) │
                                       └───────┬────────┘
                                               │
                                               ▼
                                       ┌────────────────┐
                                 ┌─ No │     Critic     │
                                 │     │ (full report + │
                                 │     │  known URLs)   │
                                 │     └────────────────┘
                                 │              │ gaps found
                                 │              └──► repeat (max 3 rounds)
                                 ▼
                            Final Report (Markdown)
```

**Key components:**

- **Planner** — Decomposes topic into 3–5 focused sub-questions (haiku for cost efficiency)
- **Researcher** — Parallel search + scrape + summarize per sub-question; global URL deduplication across rounds
- **Synthesizer** — Produces structured Markdown report with inline `[N]` citations
- **Critic** — Reviews the **full** report against already-consulted source URLs to identify gaps; triggers targeted follow-up searches

---

## Setup

### Prerequisites

- Python 3.11+
- At least one LLM API key (Anthropic, OpenAI, or Gemini)

### Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd mai-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Open .env and fill in your API keys

# 4. Build the knowledge base (Project 1 only)
#    First run downloads the embedding model (~400 MB)
python -m project1_support_bot.rag.ingest
```

---

## Running

### Project 1 — Customer Support Bot

```bash
streamlit run project1_support_bot/main.py
```

Opens at `http://localhost:8501`. Use the sidebar to switch LLM provider and model at runtime without restarting.

### Project 4 — Deep Research Agent

```bash
python project4_deep_research/main.py
```

Enter a research topic at the prompt. The agent prints live progress and writes a Markdown report.

---

## Configuration

All settings are in `.env` (copy from `.env.example`):

| Variable | Description | Default |
|---|---|---|
| `DEFAULT_PROVIDER` | `anthropic` / `openai` / `gemini` / `new-api` | `anthropic` |
| `DEFAULT_MODEL` | Model name for the selected provider | `claude-sonnet-4-6` |
| `SUMMARIZE_MODEL` | Fast model for memory summarization & source distillation | `claude-haiku-4-5-20251001` |
| `ANTHROPIC_API_KEY` | Anthropic API key | — |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `GEMINI_API_KEY` | Google Gemini API key | — |
| `NEW_API_BASE_URL` | Self-hosted new-api gateway URL | `http://localhost:3000/v1` |
| `NEW_API_KEY` | new-api access key | — |
| `ANYSEARCH_API_KEY` | AnySearch key (optional, 1 000 free calls/day) | anonymous |
| `PLANNER_MODEL` | Override model for P4 planner only | haiku |

---

## API Integrations

### AnySearch
AI-native search infrastructure built for agents. Aggregates professional databases, academic sources, financial data, and real-time web through a single JSON-RPC 2.0 API. Used in P4 as the primary search backend with DuckDuckGo as automatic fallback when the key is absent.

- Sign up: https://anysearch.com/console/api-keys
- 1 000 free API calls per day

### new-api
Self-hosted OpenAI-compatible LLM gateway. Allows all providers (Anthropic, OpenAI, Gemini, local models) to be accessed through a single endpoint and key. Both projects route through it transparently when `DEFAULT_PROVIDER=new-api`.

- GitHub: https://github.com/QuantumNous/new-api

### SkillSpector (NVIDIA)
Static security scanner for AI agent tool definitions. Detects prompt-injection vectors, overly broad tool schemas, and capability escalations before deployment.

```bash
pip install skillspector
skillspector scan ./project1_support_bot ./project4_deep_research
```

- GitHub: https://github.com/nvidia/skillspector

---

## Optimizations

### Project 1

| Area | Before | After |
|---|---|---|
| Embedding model | `all-MiniLM-L6-v2` (English only) | `paraphrase-multilingual-MiniLM-L12-v2` (zh-TW + EN) |
| BM25 tokenization | whitespace split | jieba Chinese word segmentation |
| Retriever cache | recomputed every query | `lru_cache` — identical queries within a session are free |
| Tool execution | sequential | `ThreadPoolExecutor` parallel (when model calls multiple tools) |
| Memory serialization | crashed on tool_use blocks | `_content_to_text()` correctly handles all block types |
| OpenAI / Gemini | plain text fallback (no tools) | full function calling with the same tool set |

### Project 4

| Area | Before | After |
|---|---|---|
| Search backend | DuckDuckGo only | AnySearch (DDG fallback) |
| Sub-question research | sequential `for` loop | `ThreadPoolExecutor` parallel |
| Source scraping | sequential per question | parallel within each question |
| URL deduplication | none | global `seen_urls` set across all rounds |
| Planner model | Sonnet | Haiku (~10× cheaper, same quality for decomposition) |
| Critic input | truncated 3 000-char excerpt | full report + list of already-consulted URLs |

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM Providers | Anthropic Claude · OpenAI GPT · Google Gemini · new-api |
| Search | AnySearch · DuckDuckGo (fallback) |
| Vector Store | ChromaDB (local persistent) |
| Embeddings | sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Keyword Search | rank-bm25 + jieba |
| Web Scraping | httpx + BeautifulSoup4 |
| UI | Streamlit (Project 1) |

---

## Project Structure

```
mai-agent/
├── llm_provider.py                  # Multi-provider LLM abstraction
├── requirements.txt
├── .env.example
├── .gitignore
│
├── project1_support_bot/
│   ├── agent/
│   │   ├── support_agent.py         # Streaming + tool-use loop (all providers)
│   │   └── memory.py                # Sliding-window conversation memory
│   ├── rag/
│   │   ├── ingest.py                # Build ChromaDB from markdown documents
│   │   └── retriever.py             # Hybrid BM25 + semantic retriever (RRF)
│   ├── tools/
│   │   └── order_tool.py            # Order lookup & product search tools
│   ├── data/                        # Source documents (Markdown)
│   └── main.py                      # Streamlit UI
│
└── project4_deep_research/
    ├── agent/
    │   ├── research_agent.py        # Orchestrator: Plan → Execute → Reflect
    │   ├── planner.py               # Query decomposition (haiku)
    │   ├── researcher.py            # Parallel search + scrape + summarize
    │   ├── synthesizer.py           # Report generation with citations
    │   └── critic.py                # Gap identification with source awareness
    ├── tools/
    │   ├── search_tool.py           # AnySearch + DuckDuckGo fallback
    │   └── scraper_tool.py          # HTTP scraper + HTML cleaner
    └── main.py                      # CLI entry point
```
