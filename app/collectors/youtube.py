"""Questions people ask in YouTube comments on hair-fall videos (YouTube Data API v3).

Quota (free 10,000 units/day): search.list = 100 units, commentThreads.list = 1.
A weekly run uses about 6 searches + 12 comment pages = ~612 units."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx

from app import config

API = "https://www.googleapis.com/youtube/v3"


class YouTubeError(Exception):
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


# Keep comments that ask or describe a problem; drop "nice video" noise.
_ASKS = re.compile(r"\?|\b(?:how|which|what|should|can i|does|do i|is it|suggest|recommend|help|anyone|kya|kaise|konsa)\b", re.I)
_TOPIC = re.compile(r"hair|scalp|dandruff|bald|thinning|shedding|minoxidil|redensyl|rosemary|serum|shampoo|oil", re.I)


def looks_like_signal(text: str) -> bool:
    t = text or ""
    return 25 <= len(t) <= 800 and bool(_ASKS.search(t)) and bool(_TOPIC.search(t))


def _get(path: str, params: dict) -> dict:
    key = config.settings.youtube_api_key
    if not key:
        raise YouTubeError("YOUTUBE_API_KEY is not set")
    try:
        r = httpx.get(f"{API}/{path}", params={**params, "key": key}, timeout=30)
    except httpx.HTTPError as e:
        raise YouTubeError(f"YouTube unreachable: {type(e).__name__}") from e
    if r.status_code == 403 and "commentsDisabled" in r.text:
        return {"items": []}
    if r.status_code in (400, 403):
        err = r.json().get("error", {}) if r.text else {}
        reason = (err.get("errors") or [{}])[0].get("reason", "")
        if "API key not valid" in err.get("message", "") or reason in ("keyInvalid", "keyExpired"):
            raise YouTubeError("YouTube rejected the API key")
        if reason in ("quotaExceeded", "dailyLimitExceeded"):
            raise YouTubeError("YouTube daily quota used up; it resets at midnight Pacific time")
        raise YouTubeError(f"YouTube refused the request ({reason or r.status_code})")
    if r.status_code != 200:
        raise YouTubeError(f"YouTube HTTP {r.status_code}")
    return r.json()


def videos(query: str, n: int, today: datetime) -> list[dict]:
    data = _get("search", {"part": "snippet", "q": query, "type": "video", "maxResults": n, "regionCode": "IN",
                           "relevanceLanguage": "en", "order": "relevance",
                           "publishedAfter": (today - timedelta(days=730)).strftime("%Y-%m-%dT00:00:00Z")})
    return [{"id": it["id"]["videoId"], "title": it["snippet"]["title"], "channel": it["snippet"]["channelTitle"]}
            for it in data.get("items", []) if it.get("id", {}).get("videoId")]


def comments(video: dict, query: str, limit: int = 40) -> list[Found]:
    data = _get("commentThreads", {"part": "snippet", "videoId": video["id"], "maxResults": 100,
                                   "order": "relevance", "textFormat": "plainText"})
    out: list[Found] = []
    for it in data.get("items", []):
        c = it["snippet"]["topLevelComment"]
        sn = c["snippet"]
        text = (sn.get("textDisplay") or "").strip()
        if not looks_like_signal(text):
            continue
        posted = None
        if sn.get("publishedAt"):
            posted = datetime.strptime(sn["publishedAt"][:19], "%Y-%m-%dT%H:%M:%S")
        out.append(Found(source="youtube", external_id=c["id"],
                         url=f"https://www.youtube.com/watch?v={video['id']}&lc={c['id']}",
                         title=html.unescape(video["title"]), text=html.unescape(text), community=video["channel"], posted_at=posted, query=query))
        if len(out) >= limit:
            break
    return out
