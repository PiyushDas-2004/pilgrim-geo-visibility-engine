"""Find public discussion threads and Google's "People also ask" questions via Serper.

Serper is a paid search API with a free tier; it returns Google's results for a
query. Reddit's own API needs manual approval since November 2025 and its public
feeds refuse automated clients, so we never call Reddit: we only read what
Google has indexed (thread title, snippet, date, URL) and link to the thread."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import urlsplit, urlunsplit

import httpx

from app import config

URL = "https://google.serper.dev/search"


class SerperError(Exception):
    pass


@dataclass
class Found:
    source: str
    external_id: str
    url: str
    title: str
    text: str
    community: str
    posted_at: datetime | None
    query: str


def canonical(url: str) -> str:
    """Same thread, same id: drop query strings, fragments and trailing slashes."""
    p = urlsplit(url.strip())
    host = p.netloc.lower().replace("old.reddit.com", "www.reddit.com").replace("m.reddit.com", "www.reddit.com")
    if host == "reddit.com":
        host = "www.reddit.com"
    path = re.sub(r"/+$", "", p.path)
    return urlunsplit(("https", host, path, "", ""))


FORUMS = ("reddit.com", "quora.com", "mouthshut.com", "indusladies.com", "babycenter.in", "team-bhp.com")


def is_discussion(url: str) -> bool:
    """A real thread: a Reddit post (/comments/), a Quora question or forum page with a path.
    A subreddit's or Quora space's front page is not a discussion."""
    p = urlsplit(url)
    host, path = p.netloc.lower(), p.path.strip("/")
    if not any(host == f or host.endswith("." + f) for f in FORUMS):
        return False
    if "reddit.com" in host:
        return "/comments/" in p.path
    return bool(path)


def source_of(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    if "reddit.com" in host:
        return "reddit"
    if "quora.com" in host:
        return "quora"
    return "web"


def community_of(url: str) -> str:
    m = re.search(r"reddit\.com/r/([^/]+)", url, re.I)
    if m:
        return "r/" + m.group(1)
    return urlsplit(url).netloc.lower().removeprefix("www.")


_REL = re.compile(r"(\d+)\s+(minute|hour|day|week|month|year)s?\s+ago", re.I)


def parse_date(value: str | None, today: datetime) -> datetime | None:
    """Google shows "3 days ago" or "Mar 5, 2025"."""
    if not value:
        return None
    m = _REL.search(value)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        days = {"minute": 0, "hour": 0, "day": n, "week": 7 * n, "month": 30 * n, "year": 365 * n}[unit]
        return today - timedelta(days=days)
    for fmt in ("%b %d, %Y", "%d %b %Y", "%Y-%m-%d", "%B %d, %Y"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            continue
    return None


def resolve_google_redirect(link: str) -> str:
    """Google's "discussions" results link to google.com/goto?url=<encrypted>. Google answers
    with a redirect whose Location header is the real thread URL; we read that header only,
    without following it (so we never request the thread itself)."""
    if "google.com/goto" not in link and "google.com/url" not in link:
        return link
    try:
        r = httpx.get(link, follow_redirects=False, timeout=15)
    except httpx.HTTPError:
        return ""
    return r.headers.get("location", "") if r.status_code in (301, 302, 303, 307, 308) else ""


def search(query: str, page: int = 1) -> dict:
    """10 results (the free plan's maximum per query). No date filter on purpose: Google's
    "past year" filter strips the post dates we need for recency; ranking weights recency instead."""
    key = config.settings.serper_api_key
    if not key:
        raise SerperError("SERPER_API_KEY is not set")
    body = {"q": query, "gl": "in", "hl": "en"}
    if page > 1:
        body["page"] = page
    try:
        r = httpx.post(URL, json=body, headers={"X-API-KEY": key}, timeout=30)
    except httpx.HTTPError as e:
        raise SerperError(f"Serper unreachable: {type(e).__name__}") from e
    if r.status_code == 401 or r.status_code == 403:
        raise SerperError("Serper rejected the API key")
    if r.status_code == 429:
        raise SerperError("Serper rate limit or credits exhausted")
    if r.status_code != 200:
        raise SerperError(f"Serper HTTP {r.status_code}: {r.text[:120]}")
    return r.json()


def collect(query: str, today: datetime, pages: int = 1) -> list[Found]:
    organic, paa = [], []
    for page in range(1, pages + 1):
        data = search(query, page)
        organic += data.get("organic", []) or []
        paa += data.get("peopleAlsoAsk", []) or []
        if len(data.get("organic", []) or []) < 10:
            break
    out: list[Found] = []
    for o in organic:
        link = resolve_google_redirect(o.get("link") or "")
        # Keep only real discussion threads people wrote: articles and shop pages are not signals,
        # and google.com/goto links are encrypted redirects we can't turn into a stable thread link.
        if not link or not is_discussion(link):
            continue
        url = canonical(link)
        out.append(Found(source=source_of(url), external_id=url, url=url, title=html.unescape(o.get("title", "")).strip(),
                         text=(o.get("snippet") or "").strip(), community=community_of(url),
                         posted_at=parse_date(o.get("date"), today), query=query))
    for q in paa:
        question = (q.get("question") or "").strip()
        if not question:
            continue
        link = canonical(q.get("link") or "https://www.google.com/search")
        out.append(Found(source="paa", external_id="paa:" + question.lower(), url=link, title=question,
                         text=(q.get("snippet") or "").strip(), community="Google People also ask",
                         posted_at=None, query=query))
    return out


def grounding_results(question: str, k: int = 6) -> list[dict]:
    """Top web results a search-grounded assistant would read for a buyer question."""
    data = search(question)
    res = []
    for o in (data.get("organic") or [])[:k]:
        link = resolve_google_redirect(o.get("link") or "")
        if link:
            res.append({"url": link, "title": o.get("title", ""), "snippet": o.get("snippet", ""),
                        "domain": urlsplit(link).netloc.lower().removeprefix("www.")})
    return res
