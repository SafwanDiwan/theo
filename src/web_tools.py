"""Free, keyless web search and safe webpage reading helpers for Theodore (Theo).

Provides:
- DuckDuckGo Lite HTML search (primary free search fallback, up to 8 results)
- DuckDuckGo Instant Answer JSON API (fast definitions / encyclopedic summaries)
- DuckDuckGo HTML endpoint backup when Lite returns no results
- SSRF-safe ``fetch_url`` with strict IP validation, size caps, and HTML text extraction
"""

from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlparse

import httpx

USER_AGENT = "Mozilla/5.0 (compatible; TheoAssistant/0.1)"
MAX_FETCH_BYTES = 512 * 1024  # 512 KB cap
MAX_FETCH_CHARS = 8000
_IGNORED_TAGS = frozenset({"script", "style", "noscript", "svg", "head", "iframe", "template"})
_BLOCK_TAGS = frozenset({"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote"})
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _clean_ddg_url(href: str) -> str:
    """Decode DuckDuckGo redirect URLs (//duckduckgo.com/l/?uddg=...) into direct URLs."""
    raw = (href or "").strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        target = qs.get("uddg", [""])[0]
        if target:
            return unquote(target)
    return raw


class DDGLiteParser(HTMLParser):
    """Minimal stdlib HTML parser for DuckDuckGo Lite search results."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = dict(attrs)
        cls = d.get("class") or ""
        if tag == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_url = _clean_ddg_url(d.get("href") or "")
            self._cur_title = []
        elif tag == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = " ".join("".join(self._cur_title).split())
            if title and self._cur_url:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            if self.results:
                self.results[-1]["snippet"] = " ".join("".join(self._cur_snippet).split())

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


class DDGHtmlParser(HTMLParser):
    """Backup stdlib HTML parser for DuckDuckGo's standard HTML endpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = dict(attrs)
        cls = d.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._in_link = True
            self._cur_url = _clean_ddg_url(d.get("href") or "")
            self._cur_title = []
        elif tag in ("a", "div") and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = " ".join("".join(self._cur_title).split())
            if title and self._cur_url:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif tag in ("a", "div") and self._in_snippet:
            self._in_snippet = False
            if self.results:
                self.results[-1]["snippet"] = " ".join("".join(self._cur_snippet).split())

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


class _TextExtractor(HTMLParser):
    """Extract clean readable text from HTML while dropping scripts/styles."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _IGNORED_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _IGNORED_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in raw.splitlines()]
        joined = "\n".join(line for line in lines if line)
        return _BLANK_LINES_RE.sub("\n\n", joined).strip()


def extract_html_text(html_body: str) -> str:
    parser = _TextExtractor()
    parser.feed(html_body)
    return parser.get_text()


def ddg_instant_answer(query: str, timeout: float = 6.0) -> str | None:
    """Return a concise instant answer from DuckDuckGo's keyless JSON API, if present."""
    try:
        resp = httpx.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=True,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception:
        return None

    abstract = (data.get("AbstractText") or "").strip()
    source_url = (data.get("AbstractURL") or "").strip()
    answer = (data.get("Answer") or "").strip()
    if answer:
        return answer
    if abstract:
        return f"{abstract} ({source_url})" if source_url else abstract
    return None


def ddg_lite_search(query: str, max_results: int = 8, timeout: float = 10.0) -> list[dict[str, str]]:
    """Search via DuckDuckGo Lite, falling back to DuckDuckGo HTML if empty."""
    resp = httpx.post(
        "https://lite.duckduckgo.com/lite/",
        data={"q": query},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
        follow_redirects=True,
    )
    resp.raise_for_status()
    parser = DDGLiteParser()
    parser.feed(resp.text)
    if parser.results:
        return parser.results[:max_results]

    # Secondary backup: standard non-JS DuckDuckGo HTML endpoint
    resp2 = httpx.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
        follow_redirects=True,
    )
    resp2.raise_for_status()
    parser2 = DDGHtmlParser()
    parser2.feed(resp2.text)
    return parser2.results[:max_results]


def validate_public_url(url: str) -> str | None:
    """Reject non-HTTP(S) URLs and private/loopback/link-local hosts (SSRF guard)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        return "Only http:// and https:// URLs are allowed."
    host = parsed.hostname
    if not host:
        return "URL is missing a hostname."

    lower_host = host.lower()
    if lower_host in ("localhost", "localhost.localdomain") or lower_host.endswith(".local"):
        return "Refusing to fetch local/internal hostnames."

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        return f"Could not resolve hostname '{host}': {exc}"

    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return f"Refusing to fetch non-public IP address ({ip_str})."
    return None


def fetch_public_url(url: str, max_chars: int = MAX_FETCH_CHARS, timeout: float = 10.0) -> str:
    """Safely fetch a public webpage, API doc, or JSON endpoint and return readable text."""
    err = validate_public_url(url)
    if err:
        return f"Blocked URL: {err}"

    try:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=True,
            max_redirects=4,
        ) as client:
            with client.stream("GET", url) as resp:
                # Re-validate final URL after redirects (prevents redirect-to-localhost SSRF)
                final_err = validate_public_url(str(resp.url))
                if final_err:
                    return f"Blocked redirect target: {final_err}"
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > MAX_FETCH_BYTES:
                        chunks.append(chunk)
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks)[:MAX_FETCH_BYTES]
                content_type = (resp.headers.get("content-type") or "").lower()
                encoding = resp.encoding or "utf-8"
    except Exception as exc:
        return f"Failed to fetch '{url}': {type(exc).__name__}: {exc}"

    text = raw.decode(encoding, errors="replace")
    if "html" in content_type or "<html" in text[:500].lower():
        text = extract_html_text(text)
    else:
        text = text.strip()

    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[Truncated]"
    return text or "(Page returned no readable text.)"
