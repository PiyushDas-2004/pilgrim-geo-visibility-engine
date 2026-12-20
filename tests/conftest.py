import os

os.environ.update({"APP_ENV": "test", "DATABASE_URL": "sqlite://", "GEMINI_API_KEY": "g",
                   "SERPER_API_KEY": "s", "YOUTUBE_API_KEY": "y", "RUN_SECRET": "secret"})

import hashlib  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app import config, db as dbm, llm, sov  # noqa: E402
from app.collectors import serper, youtube  # noqa: E402

TOPICS = {
    "rosemary": "Does rosemary oil really help hair growth?",
    "redensyl": "Is redensyl better than minoxidil for hair fall?",
    "shampoo": "Which shampoo reduces hair fall from hard water?",
    "postpartum": "How long does postpartum hair fall last?",
}


def topic_of(text: str) -> str:
    t = text.lower()
    for k in TOPICS:
        if k in t:
            return k
    return "other"


def fake_embed(texts, dims=768):
    """Same topic -> nearly the same vector, different topics -> orthogonal."""
    out = []
    keys = list(TOPICS) + ["other"]
    for t in texts:
        v = np.zeros(16)
        v[keys.index(topic_of(t))] = 1.0
        rng = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
        v += rng.normal(0, 0.03, 16)
        out.append(list(v))
    return out


def fake_gemini_json(prompt, schema, system="", temperature=0.2):
    if "Items:" in prompt:  # question extraction
        out = []
        for line in prompt.split("\n"):
            if line.startswith("["):
                i = int(line[1:line.index("]")])
                k = topic_of(line)
                out.append({"i": i, "question": TOPICS.get(k, "")})
        return out
    if "ask the same thing" in prompt:  # duplicate-merge step: merge the two shampoo-ish groups if both exist
        keys = [l.split(":", 1)[0] for l in prompt.split("\n") if l.startswith("g") and ":" in l]
        return {"same": [keys[:2]]} if os.environ.get("MERGE_FIRST_TWO") else {"same": []}
    if "best represents" in prompt:  # group labels
        keys = [l.split("=", 1)[1] for l in prompt.split("\n") if l.startswith("key=")]
        return [{"key": k, "question": "Canonical question " + k} for k in keys]
    if "Pick the" in prompt:  # content picks
        keys = [l.split("=", 1)[1].split(" |")[0] for l in prompt.split("\n") if l.startswith("key=")]
        kinds = ["faq", "blog", "comparison"]
        return [{"key": k, "kind": kinds[i % 3], "product": "Spanish Rosemary & Biotin anti-hairfall shampoo", "why": "x"}
                for i, k in enumerate(keys[:3])]
    if "Write a" in prompt:  # draft
        return {"title": "Does rosemary oil help hair growth?", "slug": "rosemary-oil-hair",
                "body_markdown": "Many people use rosemary oil as part of a scalp routine.\n\n## Sources\n- link"}
    raise AssertionError("unexpected prompt")


ANSWERS = {
    "gemini": "Try Pilgrim's redensyl serum or Minimalist hair growth actives. Indulekha oil is popular too.",
    "gemma-4-31b": "Mamaearth onion shampoo and The Derma Co serum are common picks.",
    "gemini-3.5-flash": "Indulekha and Plum are popular; Pilgrim's rosemary range too.",
}


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "gemini_json", fake_gemini_json)
    monkeypatch.setattr(sov, "MIN_GAP_S", 0)

    def fake_ask(model, question):
        if model == "gemini+search":
            return "Pilgrim and Plum are mentioned in reviews [1]. See [2].", [
                {"url": "https://www.nykaa.com/x", "domain": "nykaa.com", "title": "x"},
                {"url": "https://www.reddit.com/r/a/comments/1", "domain": "reddit.com", "title": "y"}]
        return ANSWERS[model], []
    monkeypatch.setattr(sov, "ask", fake_ask)
    config.settings = config.Settings()
    yield


@pytest.fixture
def db():
    dbm.init_engine("sqlite://")
    dbm.create_all()
    s = dbm.new_session()
    yield s
    s.close()


def found(source, ext, title, days_ago=5, text=""):
    cls = youtube.Found if source == "youtube" else serper.Found
    return cls(source=source, external_id=ext, url=ext if ext.startswith("http") else "https://www.youtube.com/watch?v=v&lc=" + ext,
               title=title, text=text, community="r/IndianSkincareAddicts", posted_at=datetime.utcnow() - timedelta(days=days_ago),
               query="q")
