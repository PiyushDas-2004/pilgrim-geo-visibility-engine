"""Pick content opportunities from the top question groups and draft them.

Choosing: among the top 15 groups, Gemini picks the 3 that a brand team can answer
honestly, where Pilgrim has a relevant product and AI answers rarely mention Pilgrim,
and assigns each a format (faq, blog, comparison) and one Pilgrim product page.
Drafting: one draft per pick, grounded in the group's real phrasings and source links.
Checking: code blocks medical claims before anything is saved as publishable; a
blocked draft gets one rewrite with the reasons, then is kept as "blocked" if needed.
"""
from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import llm
from app.models import ContentDraft, Question, QuestionGroup, Signal, SovResult
import html

from app.reference import PILGRIM_PAGES, brands_in, other_brands_in

# The brief: no medical claims (e.g. "cures hair fall", "regrows hair").
CLAIMS = [
    (re.compile(r"\b(?:cure[sd]?|curing|heal[s]?|treat(?:s|ed|ing|ment)?\s+(?:hair\s*loss|hair\s*fall|alopecia|baldness))\b", re.I), "treats or cures a condition"),
    (re.compile(r"\bre-?grow(?:s|ing|th)?\b(?!\s+(?:cycle|phase))", re.I), "promises regrowth"),
    (re.compile(r"\b(?:stop|stops|stopped|end|ends|eliminate[s]?|prevent[s]?)\s+(?:your\s+)?(?:hair\s*fall|hair\s*loss|balding|baldness)\b", re.I), "promises to stop or prevent hair fall"),
    (re.compile(r"\bclinically\s+(?:proven|tested|shown)\b|\bdermatologist[- ](?:approved|recommended)\b", re.I), "clinical or doctor claim"),
    (re.compile(r"\b100\s?%|\bguarantee[ds]?\b|\bpermanent(?:ly)?\b|\bmiracle\b", re.I), "absolute promise"),
    (re.compile(r"\b(?:in|within)\s+\d+\s+(?:days|weeks)\b", re.I), "timed result promise"),
    (re.compile(r"\b(?:alopecia|androgenetic|PCOS|thyroid|DHT\s+block(?:er|ing))\b", re.I), "names a medical condition or mechanism"),
    (re.compile(r"\bsafer than\b|\b(?:no|without|zero) side[- ]effects?\b|\bless likely to cause\b|\bdependen(?:cy|t)\b", re.I), "safety comparison or side-effect claim"),
    (re.compile(r"\b(?:stop|quit|replace|switch (?:off|from))\b[^.]{0,20}\b(?:minoxidil|finasteride|medicine|medication|prescription)\b", re.I), "advice about prescription medicines"),
]


_NEGATED = re.compile(r"\b(?:not|no|never|cannot|can't|don't|doesn't|won't|isn't|without)\b[^.!?\n]{0,30}$", re.I)
# Rules where "X does not guarantee/cure/stop..." is honest advice, not a claim.
_NEGATABLE = {"treats or cures a condition", "promises regrowth", "promises to stop or prevent hair fall", "absolute promise",
              "clinical or doctor claim", "timed result promise"}


def check_claims(text: str) -> list[dict]:
    issues = []
    text = text or ""
    # Pilgrim's own copy must not name or recommend other brands (the source list at the end may).
    body = re.split(r"\n#+\s*Sources from the community", text, flags=re.I)[0]
    links = re.findall(r"https?://(?:www\.)?discoverpilgrim\.com/[^\s)\]]*", body)
    # Link text is the title of a real thread we cite ("Any dermatologist recommended serum?"), not our claim.
    body = re.sub(r"\[([^\]]*)\]\((https?://[^)\s]+)\)", " ", body)
    text = body
    named = [b for b in brands_in(body) if b != "Pilgrim"] + other_brands_in(body)
    if named:
        issues.append({"rule": "names another brand", "excerpt": ", ".join(named)})
    for link in links:
        if link.rstrip("/.") not in PILGRIM_PAGES.values():
            issues.append({"rule": "Pilgrim link not in the verified product list", "excerpt": link})
    for pat, why in CLAIMS:
        for m in pat.finditer(text):
            if why in _NEGATABLE and _NEGATED.search(text[max(0, m.start() - 60):m.start()]):
                continue  # "price does not guarantee results", "no serum can cure hair loss"
            end = re.search(r"[.!?\n]", text[m.end():])
            if why in _NEGATABLE and end and text[m.end() + end.start()] == "?":
                continue  # a shopper's question used as a heading: "Will it stop hair fall completely?"
            s = max(0, m.start() - 40)
            issues.append({"rule": why, "excerpt": text[s:m.end() + 40].replace("\n", " ")})
            break
    return issues


PICK_SCHEMA = {
    "type": "array",
    "items": {"type": "object", "properties": {
        "key": {"type": "string"}, "kind": {"type": "string", "enum": ["faq", "blog", "comparison"]},
        "product": {"type": "string"}, "why": {"type": "string"}},
        "required": ["key", "kind", "product", "why"]},
}
DRAFT_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "slug": {"type": "string"}, "body_markdown": {"type": "string"}},
    "required": ["title", "slug", "body_markdown"],
}
DRAFT_RULES = """Rules for the draft:
- Answer the shopper's real question first, plainly, in the first two sentences (AI assistants quote openings).
- Use clear H2/H3 headings phrased as the questions people ask, short paragraphs, and a short FAQ list at the end.
- Be useful even to someone who never buys Pilgrim: practical, honest, balanced. Mention the Pilgrim product
  once or twice where it genuinely fits, by name, linking the product page given. For a comparison, compare
  ingredient types or product types fairly (not competitor brands by name).
- NO medical claims: never say a product or ingredient cures, treats, heals, stops, prevents or regrows hair,
  no "clinically proven", no timed results ("in 4 weeks"), no "100%" or guarantees, no disease names.
  Prefer "may help with hair fall due to breakage", "supports a healthy scalp", "many people use".
- Suggest seeing a dermatologist for sudden or heavy hair loss.
- Never name or recommend any other brand or product line, even if the shoppers did; say "other shampoos" etc.
- Never advise on prescription medicines (minoxidil, finasteride): don't compare their safety, don't suggest
  stopping, switching or combining them; say "ask your dermatologist about medicines".
- Paraphrase what shoppers ask in clear English; link the thread, don't paste raw comments.
- Use the Pilgrim product link exactly as given, character for character.
- End with a "Sources from the community" list of the thread links given (markdown links), and a one-line
  note for the brand team: "Draft for review: check product facts before publishing."
- 450-700 words. Markdown only."""


def tidy(md: str, product_url: str, allowed: list[str] | None = None) -> str:
    """Models sometimes return the whole draft on one line, or mangle the product URL. Put headings and
    list items back on their own lines, and point every Pilgrim link at the verified product page."""
    md = html.unescape(md or "").replace("\r\n", "\n")
    md = re.sub(r"[ \t]*(?<![\n#])(#{2,4} )", r"\n\n\1", md)       # inline headings -> own line (not inside ###)
    md = re.sub(r"(#{2,4} [^\n]*?\?)\s+(?=[A-Z])", r"\1\n\n", md)  # heading question -> paragraph break
    md = re.sub(r"[ \t]+(- \[)", r"\n\1", md)                       # inline list items -> own line
    md = re.sub(r"https?://(?:www\.)?discoverpilgrim\.com/[^\s)\]]*",
                lambda m: m.group(0) if m.group(0).rstrip("/.") in PILGRIM_PAGES.values() else product_url, md)
    if allowed is not None:
        # A link the model wrote itself (not one of the source threads or the product page) is dropped,
        # keeping its text: models sometimes build plausible but wrong URLs.
        ok = set(allowed) | {product_url} | set(PILGRIM_PAGES.values())
        md = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", lambda m: m.group(0) if m.group(2) in ok else m.group(1), md)
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def _signals_for(db: Session, key: str, limit: int = 8) -> list[Signal]:
    return db.scalars(select(Signal).join(Question, Question.signal_id == Signal.id)
                      .where(Question.group_key == key).order_by(Signal.posted_at.desc().nulls_last()).limit(limit)).all()


def pilgrim_visibility(db: Session) -> str:
    latest = db.scalars(select(SovResult).where(SovResult.brand == "Pilgrim").order_by(SovResult.run_date.desc())).all()
    if not latest:
        return "not measured yet"
    d = latest[0].run_date
    return "; ".join(f"{r.model}: {r.answers_mentioning}/{r.total_questions} answers" for r in latest if r.run_date == d)


def pick(db: Session, n: int = 3) -> list[dict]:
    groups = db.scalars(select(QuestionGroup).where(QuestionGroup.rank.is_not(None))
                        .order_by(QuestionGroup.rank).limit(15)).all()
    if not groups:
        return []
    listing = "\n".join(f"key={g.key} | {g.label} | mentions={g.mentions} | latest={g.latest_date}" for g in groups)
    products = "\n".join(f"- {name}" for name in PILGRIM_PAGES)
    out = llm.gemini_json(
        f"Pilgrim is an Indian beauty brand. In AI answers to shopper questions about hair fall, Pilgrim is "
        f"mentioned in: {pilgrim_visibility(db)}.\n\nTop question groups from Reddit, Quora, Google and YouTube:\n"
        f"{listing}\n\nPilgrim hair products:\n{products}\n\nPick the {n} groups where new content would most "
        f"likely get Pilgrim mentioned or cited by AI assistants: real recurring questions, answerable without "
        f"medical claims, where one of the products above genuinely fits. Use a mix of formats (faq, blog, "
        f"comparison). Use the exact product name from the list.", PICK_SCHEMA)
    valid = {g.key: g for g in groups}
    picks, seen = [], set()
    for o in out if isinstance(out, list) else []:
        if o.get("key") in valid and o["key"] not in seen and o.get("product") in PILGRIM_PAGES:
            picks.append({**o, "group": valid[o["key"]]})
            seen.add(o["key"])
    for g in groups:  # fill if the model returned fewer valid picks
        if len(picks) >= n:
            break
        if g.key not in seen:
            picks.append({"key": g.key, "kind": "faq", "product": next(iter(PILGRIM_PAGES)), "why": "top-ranked", "group": g})
            seen.add(g.key)
    return picks[:n]


def draft(db: Session, p: dict, run_id: int | None) -> ContentDraft:
    g: QuestionGroup = p["group"]
    sigs = _signals_for(db, g.key)
    phrasings = "\n".join(f"- \"{(s.title if s.source in ('reddit', 'quora', 'web', 'paa') else s.text)[:200]}\" ({s.url})" for s in sigs)
    # Cite threads by their own titles, Reddit/Quora first; YouTube comments by video title.
    order = {"reddit": 0, "quora": 1, "web": 2, "youtube": 3}
    cited = sorted([s for s in sigs if s.source != "paa"], key=lambda s: order.get(s.source, 5))[:5]
    links = [s.url for s in cited] or g.example_urls[:5]
    link_lines = [f"- [{html.unescape(s.title or 'Thread')[:90]}{' (YouTube comment)' if s.source == 'youtube' else ''}]({s.url})" for s in cited] \
        or [f"- {u}" for u in links]
    prompt = (f"Write a {p['kind']} for Pilgrim's website answering this real shopper question:\n\"{g.label}\"\n\n"
              f"How people actually ask it:\n{phrasings}\n\nThread links to cite (use these markdown links as given):\n" + "\n".join(link_lines) +
              f"\n\nPilgrim product that fits: {p['product']} ({PILGRIM_PAGES[p['product']]})\n\n{DRAFT_RULES}")
    out = llm.gemini_json(prompt, DRAFT_SCHEMA, temperature=0.6)
    body = tidy(out["body_markdown"], PILGRIM_PAGES[p["product"]], links)
    issues = check_claims(body + "\n" + out["title"])
    if issues:  # one rewrite with the exact reasons
        fix = "\n".join(f"- {i['rule']}: \"{i['excerpt']}\"" for i in issues)
        out = llm.gemini_json(prompt + f"\n\nYour previous draft broke these rules; rewrite it without them:\n{fix}\n\nPrevious draft:\n{body}",
                              DRAFT_SCHEMA, temperature=0.4)
        body = tidy(out["body_markdown"], PILGRIM_PAGES[p["product"]], links)
        issues = check_claims(body + "\n" + out["title"])
    slug = re.sub(r"[^a-z0-9]+", "-", (out.get("slug") or out["title"]).lower()).strip("-")[:80] or g.key
    d = ContentDraft(group_key=g.key, kind=p["kind"], title=out["title"].strip(), slug=slug, body=body.strip(),
                     sources=links, checks=issues, status="blocked" if issues else "draft", run_id=run_id)
    db.add(d)
    db.commit()
    return d


def write_drafts(db: Session, run_id: int | None, n: int = 3) -> dict:
    """Aim for n publishable drafts: a draft still blocked after its rewrite hands its slot to the
    next candidate (at most n + 2 attempts), so the team never gets fewer drafts because of one."""
    made = []
    for p in pick(db, n + 2):
        if sum(d.status == "draft" for d in made) >= n:
            break
        made.append(draft(db, p, run_id))
    return {"drafts": sum(d.status == "draft" for d in made), "blocked": sum(d.status == "blocked" for d in made)}
