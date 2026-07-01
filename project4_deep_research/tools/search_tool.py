import os

import httpx
from duckduckgo_search import DDGS

# AnySearch: AI-native search for agents — aggregates professional databases,
# academic sources, and real-time web. 1,000 free calls/day.
# Sign up: https://anysearch.com/console/api-keys
_ANYSEARCH_ENDPOINT = "https://api.anysearch.com"
_ANYSEARCH_TIMEOUT = 15


def _anysearch(query: str, max_results: int) -> list[dict] | None:
    """Call AnySearch JSON-RPC 2.0 API. Returns None on any failure so the
    caller can fall back to DuckDuckGo."""
    api_key = os.getenv("ANYSEARCH_API_KEY")
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "jsonrpc": "2.0",
        "method": "search",
        "params": {"query": query, "max_results": max_results},
        "id": 1,
    }
    try:
        resp = httpx.post(
            _ANYSEARCH_ENDPOINT,
            json=payload,
            headers=headers,
            timeout=_ANYSEARCH_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        raw = data.get("result", {}).get("results", [])
        if not isinstance(raw, list):
            return None
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("snippet", r.get("description", "")),
            }
            for r in raw
            if r.get("url")
        ]
    except Exception:
        return None


def _duckduckgo(query: str, max_results: int) -> list[dict]:
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", ""),
            }
            for r in raw
            if r.get("href")
        ]
    except Exception as exc:
        return [{"title": "Search error", "url": "", "snippet": str(exc)}]


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Returns a list of {title, url, snippet} dicts.

    Uses AnySearch if ANYSEARCH_API_KEY is set (or allows anonymous access),
    then falls back to DuckDuckGo if AnySearch is unreachable.
    """
    results = _anysearch(query, max_results)
    if results is not None:
        return results
    return _duckduckgo(query, max_results)
