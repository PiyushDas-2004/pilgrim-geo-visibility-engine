"""Signals -> questions -> groups -> ranking.

1. extract: Gemini rewrites each new signal as one plain question (or "" if it is
   not about hair fall, hair growth or the scalp). Batched, only for new signals.
2. embed: Gemini embeddings (768 dims), only for new questions; cached in the DB.
3. cluster: agglomerative clustering on cosine distance over ALL questions.
   Deterministic for the same inputs, so a rerun gives the same groups.
4. keep keys stable: a cluster whose centroid is close to last run's group keeps
   that group's key, so trends and links survive weekly runs.
5. label + rank: Gemini names the top groups; score = sum of recency weights
   (half-life 90 days), i.e. how often AND how recently it comes up.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import date, datetime

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config, llm
from app.collectors import serper
from app.models import Question, QuestionGroup, Signal

HALF_LIFE_DAYS = 90
# Tuned on the first real run (364 questions, see BUILD_LOG): in one narrow category all questions
# sit close together (median cosine distance 0.17), so "average" linkage chained everything into one
# group. "Complete" linkage at 0.12 gives tight, distinct groups (largest 16, 61 recurring).
LINKAGE = "complete"
DISTANCE_THRESHOLD = 0.12
KEEP_KEY_SIMILARITY = 0.88
TOP_N = 30

EXTRACT_SCHEMA = {
    "type": "array",
    "items": {"type": "object", "properties": {"i": {"type": "integer"}, "question": {"type": "string"}},
              "required": ["i", "question"]},
}
EXTRACT_SYSTEM = (
    "You read posts and comments from Indian shoppers. For each item, write the person's real question or pain "
    "point about hair fall, hair loss, hair growth, thinning or the scalp as ONE short, plain-English question in "
    "the shopper's voice, ALWAYS in English (translate Hindi or Hinglish, e.g. 'hair fall ko kaise roke' -> 'How do I stop hair fall?'). Keep product types and ingredients they name (e.g. rosemary "
    "oil, redensyl, minoxidil, biotin) but drop brand names. If the item is not about those topics, or is only "
    "praise/spam, return an empty string. Never invent details that are not in the item."
)


_HINGLISH = re.compile(r"\b(?:ko|kaise|kya|hai|hain|mera|meri|nahi|karu|kare|baal|roke|lagane|chahiye|kab|aur)\b", re.I)


def redo_non_english(db: Session) -> int:
    """Questions the model left in Hinglish are deleted so the next extraction redoes them in English."""
    bad = [q for q in db.scalars(select(Question).where(Question.text != "")) if _HINGLISH.search(q.text)]
    for q in bad:
        db.delete(q)
    db.commit()
    return len(bad)


def extract_new(db: Session, batch: int | None = None) -> dict:
    # Smaller batches for a local model (slower, smaller context), bigger for Gemini (fewer calls).
    batch = batch or (12 if config.settings.llm_provider == "ollama" else 40)
    redone = redo_non_english(db)
    todo = db.scalars(select(Signal).where(~Signal.id.in_(select(Question.signal_id))).order_by(Signal.id)).all()
    made = kept = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        lines = []
        for n, s in enumerate(chunk):
            body = (s.title + " — " + s.text) if s.source != "youtube" else s.text
            lines.append(f"[{n}] ({s.source}) {body[:500]}")
        result = llm.gemini_json("Items:\n" + "\n".join(lines), EXTRACT_SCHEMA, system=EXTRACT_SYSTEM)
        by_i = {int(r.get("i", -1)): (r.get("question") or "").strip() for r in result if isinstance(r, dict)}
        for n, s in enumerate(chunk):
            q = by_i.get(n, "")
            if q and not q.endswith("?"):
                q += "?"
            db.add(Question(signal_id=s.id, text=q))
            made += 1
            kept += bool(q)
        db.commit()
    return {"extracted": made, "questions": kept, "redone_non_english": redone}


def embed_missing(db: Session) -> int:
    todo = db.scalars(select(Question).where(Question.text != "", Question.embedding.is_(None))).all()
    if not todo:
        return 0
    vectors = llm.embed([q.text for q in todo])
    for q, v in zip(todo, vectors):
        q.embedding = [round(x, 6) for x in v]
    db.commit()
    return len(todo)


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def recency_weight(d: date | None, today: date) -> float:
    if d is None:
        return 0.5
    age = max(0, (today - d).days)
    return math.pow(0.5, age / HALF_LIFE_DAYS)


def cluster(db: Session, today: date, run_id: int | None = None, label: bool = True, relabel_all: bool = False) -> dict:
    qs = db.scalars(select(Question).where(Question.text != "", Question.embedding.is_not(None)).order_by(Question.id)).all()
    if len(qs) < 2:
        return {"groups": 0}
    X = _unit(np.array([q.embedding for q in qs], dtype=float))
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage=LINKAGE,
                                     distance_threshold=DISTANCE_THRESHOLD).fit_predict(X)
    signals = {s.id: s for s in db.scalars(select(Signal).where(Signal.id.in_([q.signal_id for q in qs])))}
    old = {g.key: g for g in db.scalars(select(QuestionGroup))}
    old_keys = [k for k, g in old.items() if g.centroid]
    old_C = _unit(np.array([old[k].centroid for k in old_keys], dtype=float)) if old_keys else None

    clusters: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        clusters.setdefault(int(lab), []).append(idx)

    taken: set[str] = set()
    rows = []
    # Biggest clusters pick keys first so a split keeps the old key on its larger half.
    for lab, idxs in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        members = [qs[i] for i in idxs]
        c = _unit(X[idxs].mean(axis=0, keepdims=True))[0]
        key = None
        if old_C is not None:
            sims = old_C @ c
            for j in np.argsort(-sims):
                if sims[j] < KEEP_KEY_SIMILARITY:
                    break
                if old_keys[j] not in taken:
                    key = old_keys[j]
                    break
        if key is None:
            key = "g" + hashlib.md5(",".join(str(m.id) for m in sorted(members, key=lambda m: m.id)[:3]).encode()).hexdigest()[:7]
        taken.add(key)
        sigs = [signals[m.signal_id] for m in members]
        dates = [(s.posted_at or s.created_at).date() for s in sigs]
        score = sum(recency_weight(d, today) for d in dates)
        # Most central member stands in until Gemini names the group.
        central = members[int(np.argmax(X[idxs] @ c))].text
        # Example links: real threads first (Reddit, Quora), then YouTube comments; newest first within each.
        order = {"reddit": 0, "quora": 1, "web": 2, "youtube": 3, "paa": 4}
        ranked_urls = [s.url for s in sorted(sigs, key=lambda s: (order.get(s.source, 5), -(s.posted_at or s.created_at).timestamp()))
                       if s.source == "youtube" or serper.is_discussion(s.url)]
        rows.append({"key": key, "members": members, "mentions": len(sigs), "latest": max(dates), "score": score,
                     "central": central, "centroid": c, "urls": list(dict.fromkeys(ranked_urls))[:5],
                     "sources": dict(Counter(s.source for s in sigs)),
                     "examples": [m.text for m in members[:8]]})

    # Rank: groups seen more than once first (real, recurring), then by score.
    rows.sort(key=lambda r: (r["mentions"] < 2, -r["score"], -r["mentions"]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank

    if label:
        _label(rows[:TOP_N + 10], {} if relabel_all else old)
        rows = merge_duplicates(rows)

    # Write: upsert groups, re-point questions, clear ranks of groups that vanished.
    for g in old.values():
        g.rank = None
    for r in rows:
        g = old.get(r["key"]) or QuestionGroup(key=r["key"], label=r["central"])
        if r["key"] not in old:
            db.add(g)
        g.label = r.get("label") or (g.label if r["key"] in old and g.label else r["central"])
        g.mentions, g.latest_date, g.score, g.rank = r["mentions"], r["latest"], round(r["score"], 4), r["rank"]
        g.example_urls, g.sources = r["urls"], r["sources"]
        g.centroid = [round(float(x), 6) for x in r["centroid"]]
        g.updated_run_id, g.updated_at = run_id, datetime.utcnow()
        for m in r["members"]:
            m.group_key = r["key"]
    db.commit()
    return {"groups": len(rows), "recurring": sum(1 for r in rows if r["mentions"] >= 2)}


MERGE_SCHEMA = {
    "type": "object",
    "properties": {"same": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}},
    "required": ["same"],
}


def merge_duplicates(rows: list[dict], top: int = TOP_N + 10) -> list[dict]:
    """In one narrow category, embedding distances can't separate "how do I dilute rosemary oil" from
    "do I need to mix rosemary oil with anything": both read as close as genuinely different questions.
    So Gemini looks once at the top labels and names sets one FAQ answer would cover. Each set merges
    into its biggest group (which keeps its key, so trends survive); the rest are re-ranked."""
    head = rows[:top]
    if len(head) < 2:
        return rows
    listing = "\n".join(f"{r['key']}: {r.get('label') or r['central']}" for r in head)
    try:
        out = llm.gemini_json(
            "These are question groups from shoppers. List the sets of groups that ask the same thing, i.e. "
            "one FAQ entry would answer all of them. Same: 'How should I dilute rosemary oil?' and 'Do I need to "
            "mix rosemary oil with anything before applying?'; 'Which shampoo is best for dandruff?' and 'Can "
            "you suggest a dandruff shampoo?'. Not the same: different ingredients, or different angles such as "
            "side effects vs. which brand to buy vs. it isn't working. Only list sets of 2 or more.\n\n" + listing,
            MERGE_SCHEMA, temperature=0.0)
    except llm.LLMError:
        return rows
    by_key = {r["key"]: r for r in rows}
    gone: set[str] = set()
    for same in (out.get("same") or []) if isinstance(out, dict) else []:
        group = [by_key[k] for k in dict.fromkeys(same) if k in by_key and k not in gone]
        if len(group) < 2:
            continue
        group.sort(key=lambda r: (-r["mentions"], r["key"]))
        keep = group[0]
        for r in group[1:]:
            n0, n1 = keep["mentions"], r["mentions"]
            keep["centroid"] = (keep["centroid"] * n0 + r["centroid"] * n1) / (n0 + n1)
            keep["centroid"] = keep["centroid"] / (np.linalg.norm(keep["centroid"]) or 1)
            keep["members"] += r["members"]
            keep["mentions"] += n1
            keep["latest"] = max(keep["latest"], r["latest"])
            keep["score"] += r["score"]
            keep["urls"] = list(dict.fromkeys(keep["urls"] + r["urls"]))[:5]
            keep["sources"] = dict(Counter(keep["sources"]) + Counter(r["sources"]))
            keep["examples"] = (keep["examples"] + r["examples"])[:8]
            gone.add(r["key"])
    rows = [r for r in rows if r["key"] not in gone]
    rows.sort(key=lambda r: (r["mentions"] < 2, -r["score"], -r["mentions"]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows


LABEL_SCHEMA = {
    "type": "array",
    "items": {"type": "object", "properties": {"key": {"type": "string"}, "question": {"type": "string"}},
              "required": ["key", "question"]},
}


def _label(rows: list[dict], old: dict) -> None:
    """Name each group with one canonical shopper question (only groups whose members changed)."""
    need = [r for r in rows if r["key"] not in old or old[r["key"]].mentions != r["mentions"]]
    for i in range(0, len(need), 20):
        chunk = need[i:i + 20]
        prompt = "\n\n".join(f"key={r['key']}\n" + "\n".join("- " + e for e in r["examples"]) for r in chunk)
        try:
            out = llm.gemini_json(
                "For each group of similar shopper questions, write the one question that best represents the "
                "group, in plain English, under 15 words, as a shopper would ask it. Be SPECIFIC: keep the "
                "ingredient, product type or situation the questions share (e.g. minoxidil, redensyl, rosemary "
                "oil, biotin, dandruff, postpartum, hard water, shampoo, serum). Never generalise them to "
                "'hair treatments' or 'products'. No brand names.\n\n" + prompt,
                LABEL_SCHEMA)
        except llm.LLMError:
            continue  # keep the central member as the label
        names = {o.get("key"): (o.get("question") or "").strip() for o in out if isinstance(o, dict)}
        for r in chunk:
            if names.get(r["key"]):
                r["label"] = names[r["key"]] if names[r["key"]].endswith("?") else names[r["key"]] + "?"
