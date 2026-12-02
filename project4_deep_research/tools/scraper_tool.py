import ipaddress
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

MAX_CHARS = 6_000
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
_NOISE_TAGS = ["nav", "footer", "aside", "script", "style", "header", "iframe", "noscript"]


def _is_public_url(url: str) -> bool:
    """Reject non-http(s) URLs and hosts resolving to private/loopback/link-local IPs (SSRF)."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, None)
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(i[4][0]).is_global for i in infos)


def scrape_page(url: str) -> str:
    """
    Fetches a URL and returns the cleaned main text content (≤ MAX_CHARS chars).
    Returns an error string on failure.
    """
    if not url:
        return "[No URL provided]"
    if not _is_public_url(url):
        return f"[Blocked non-public URL: {url}]"
    try:
        # ponytail: redirects are not re-validated; add a custom transport if redirect SSRF matters
        resp = httpx.get(url, timeout=10, follow_redirects=True, headers=_HEADERS)
        resp.raise_for_status()
    except Exception as exc:
        return f"[Failed to fetch {url}: {exc}]"

    soup = BeautifulSoup(resp.text, "html.parser")

    for tag in soup(_NOISE_TAGS):
        tag.decompose()

    # Prefer semantic content containers
    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id="content")
        or soup.find(id="main-content")
        or soup.body
    )
    if not main:
        return "[No readable content found]"

    lines = [line.strip() for line in main.get_text(separator="\n").splitlines() if line.strip()]
    text = "\n".join(lines)

    return text[:MAX_CHARS] if len(text) > MAX_CHARS else text
