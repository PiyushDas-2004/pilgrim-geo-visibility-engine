"""Dashboard and API. Read-only for viewers; a run can be started with the run secret."""
from __future__ import annotations

import hmac
import threading
from collections import defaultdict

import markdown as md
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import config, db as dbm, pipeline, sov
from app.models import ContentDraft, Question, QuestionGroup, Run, Signal, SovAnswer, SovResult
from app.reference import BUYER_QUESTIONS, TRACKED

app = FastAPI(title="Pilgrim GEO visibility engine")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")
def safe_markdown(text: str) -> Markup:
    """Drafts are written by a model that read untrusted internet comments, so never trust their HTML:
    escape it before rendering markdown, and keep only http(s) links."""
    import html as _html
    import re as _re
    rendered = md.markdown(_html.escape(text or "", quote=False), extensions=["extra"])
    rendered = _re.sub(r'href="(?!https?://)[^"]*"', 'href="#"', rendered)
    rendered = rendered.replace("<a href=", '<a rel="nofollow noopener" target="_blank" href=')
    return Markup(rendered)


templates.env.filters["md"] = safe_markdown


def step_detail(d) -> str:
    """Run step details are stored as dicts (or their text); show them as "questions 30 · drafts 3"."""
    import ast
    if isinstance(d, str) and d.startswith("{"):
        try:
            d = ast.literal_eval(d)
        except (ValueError, SyntaxError):
            return d
    if isinstance(d, dict):
        return " · ".join(f"{str(k).replace('_', ' ')} {v}" for k, v in d.items())
    return "" if d is None else str(d)


templates.env.filters["step_detail"] = step_detail
# Only http(s) links ever reach an href, whatever ends up in the database.
templates.env.filters["httpurl"] = lambda u: u if isinstance(u, str) and u.startswith(("https://", "http://")) else "#"
MODEL_NAMES = {"gemini": "Gemini 3.5 Flash-Lite (no web)", "gemini-3.5-flash": "Gemini 3.5 Flash (no web)", "gemma-4-31b": "Gemma 4 31B (no web)", "gemini+search": "Gemini + Google results"}
MODEL_SHORT = {"gemini": "Flash-Lite", "gemini-3.5-flash": "Flash", "gemma-4-31b": "Gemma 4", "gemini+search": "With Google results"}
templates.env.globals.update(MODEL_NAMES=MODEL_NAMES, MODEL_SHORT=MODEL_SHORT, TRACKED=TRACKED)


def _last_run():
    """Pipeline status for the sidebar on every page."""
    try:
        with dbm.session_scope() as db:
            r = db.scalars(select(Run).order_by(Run.id.desc())).first()
            return r and {"status": r.status, "started_at": r.started_at, "trigger": r.trigger}
    except Exception:
        return None


templates.env.globals["last_run"] = _last_run

_running = threading.Lock()


@app.on_event("startup")
def _startup() -> None:
    dbm.create_all()


def sov_view(db: Session) -> dict:
    rows = db.scalars(select(SovResult).order_by(SovResult.run_date)).all()
    dates = sorted({r.run_date for r in rows})
    models = sorted({r.model for r in rows}, key=lambda m: list(MODEL_NAMES).index(m) if m in MODEL_NAMES else 9)
    latest = dates[-1] if dates else None
    table = defaultdict(dict)       # brand -> model -> row (latest date)
    series = defaultdict(list)      # (brand, model) -> [(date, share)]
    for r in rows:
        share = r.answers_mentioning / r.total_questions if r.total_questions else 0
        series[(r.brand, r.model)].append((r.run_date, share))
        if r.run_date == latest:
            table[r.brand][r.model] = r
    # Pilgrim's rank per model on the latest date.
    ranks = {}
    for m in models:
        order = sorted(TRACKED, key=lambda b: -(table[b][m].answers_mentioning if m in table[b] else -1))
        ranks[m] = order.index("Pilgrim") + 1 if "Pilgrim" in order else None
    return {"dates": dates, "latest": latest, "models": models, "table": table, "series": series, "ranks": ranks}


def spark(points: list[tuple], w: int = 120, h: int = 28) -> str:
    """Tiny SVG trend line for shares in [0, 1]."""
    if not points:
        return ""
    if len(points) == 1:
        points = [points[0], points[0]]
    step = w / (len(points) - 1)
    pts = " ".join(f"{i * step:.1f},{h - 2 - v * (h - 4):.1f}" for i, (_, v) in enumerate(points))
    return Markup(f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><polyline points="{pts}" /></svg>')


templates.env.globals["spark"] = spark

ACCENT, CONTEXT = "#257de0", "#c2c2c2"   # emphasis form: Pilgrim in the accent, competitors in context gray


def pick_model(request: Request, v: dict) -> str | None:
    m = request.query_params.get("model")
    return m if m in v["models"] else (v["models"][0] if v["models"] else None)


def brand_rows(v: dict, m: str | None) -> list[dict]:
    """One row per tracked brand for a model: share on the latest run, change vs the run before, rank."""
    rows = []
    for b in TRACKED:
        r = v["table"][b].get(m) if m else None
        pts = v["series"].get((b, m), [])
        share = (r.answers_mentioning / r.total_questions) if (r and r.total_questions) else None
        prev = pts[-2][1] if len(pts) >= 2 else None
        rows.append({"brand": b, "row": r, "share": share,
                     "delta": None if share is None or prev is None else round(100 * (share - prev)),
                     "prev_date": pts[-2][0] if len(pts) >= 2 else None})
    rows.sort(key=lambda x: -(x["share"] if x["share"] is not None else -1))
    for i, x in enumerate(rows, 1):
        x["rank"] = i if x["share"] is not None else None
    return rows


def line_chart(v: dict, m: str | None, w: int = 640, h: int = 220) -> Markup:
    """Share of voice over time: Pilgrim in the accent, the other brands as gray context lines.
    Native <title> tooltips on every point; the brand table on the page is the table view."""
    if not m or not v["dates"]:
        return Markup("")
    from html import escape
    dates = v["dates"]
    L, R, T, B = 40, 92, 12, 26
    pw, ph = w - L - R, h - T - B
    x = lambda i: L + (pw * i / (len(dates) - 1) if len(dates) > 1 else pw / 2)
    y = lambda share: T + ph * (1 - share)
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Share of voice over time, {escape(MODEL_NAMES.get(m, m))}">']
    for t in (0, .25, .5, .75, 1):
        out.append(f'<line class="grid{" base" if t == 0 else ""}" x1="{L}" x2="{L + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                   f'<text class="tick" x="{L - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{int(t * 100)}%</text>')
    for i, d in enumerate(dates):
        anchor = "start" if (i == 0 and len(dates) > 1) else ("end" if i == len(dates) - 1 and len(dates) > 1 else "middle")
        out.append(f'<text class="tick" x="{x(i):.1f}" y="{h - 6}" text-anchor="{anchor}">{d.strftime("%d %b")}</text>')
    order = [b for b in TRACKED if b != "Pilgrim"] + ["Pilgrim"]          # Pilgrim drawn last, on top
    for b in order:
        pts = {d: s for d, s in v["series"].get((b, m), [])}
        xy = [(x(i), y(pts[d]), d, pts[d]) for i, d in enumerate(dates) if d in pts]
        if not xy:
            continue
        us = b == "Pilgrim"
        col = ACCENT if us else CONTEXT
        if len(xy) > 1:
            out.append(f'<polyline class="{"us" if us else "ctx"}" stroke="{col}" points="{" ".join(f"{a:.1f},{c:.1f}" for a, c, _, _ in xy)}"/>')
        for a, c, d, s in xy:
            out.append(f'<circle class="pt{" us" if us else ""}" cx="{a:.1f}" cy="{c:.1f}" r="{4 if us else 3}" fill="{col}">'
                       f'<title>{escape(b)} · {d.strftime("%d %b %Y")}: {round(100 * s)}%</title></circle>')
        if us:
            a, c, _, s = xy[-1]
            out.append(f'<text class="end-label" x="{a + 10:.1f}" y="{c + 4:.1f}">Pilgrim {round(100 * s)}%</text>')
    out.append("</svg>")
    return Markup("".join(out))


templates.env.globals["line_chart"] = line_chart


@app.get("/", response_class=HTMLResponse)
def overview(request: Request, db: Session = Depends(dbm.get_db)):
    v = sov_view(db)
    groups = db.scalars(select(QuestionGroup).where(QuestionGroup.rank.is_not(None)).order_by(QuestionGroup.rank).limit(8)).all()
    drafts = db.scalars(select(ContentDraft).order_by(ContentDraft.id.desc()).limit(3)).all()
    last_run = db.scalars(select(Run).order_by(Run.id.desc())).first()
    counts = {"signals": db.scalar(select(func.count(Signal.id))) or 0,
              "questions": db.scalar(select(func.count(Question.id)).where(Question.text != "")) or 0,
              "groups": db.scalar(select(func.count(QuestionGroup.id)).where(QuestionGroup.rank.is_not(None))) or 0,
              "runs": db.scalar(select(func.count(Run.id))) or 0}
    cites = sov.citation_domains(db, v["latest"])[:8]
    m = pick_model(request, v)
    rows = brand_rows(v, m)
    us = next((r for r in rows if r["brand"] == "Pilgrim"), None)
    latest_run_id = db.scalar(select(func.max(ContentDraft.run_id)))
    ready = db.scalar(select(func.count(ContentDraft.id)).where(ContentDraft.run_id == latest_run_id, ContentDraft.status == "draft")) or 0
    blocked = db.scalar(select(func.count(ContentDraft.id)).where(ContentDraft.run_id == latest_run_id, ContentDraft.status == "blocked")) or 0
    return templates.TemplateResponse(request, "overview.html", {"v": v, "groups": groups[:6], "drafts": drafts,
                                      "counts": counts, "cites": cites, "m": m, "rows": rows,
                                      "us": us, "ready": ready, "blocked": blocked})


@app.get("/questions", response_class=HTMLResponse)
def questions_page(request: Request, db: Session = Depends(dbm.get_db)):
    groups = db.scalars(select(QuestionGroup).where(QuestionGroup.rank.is_not(None)).order_by(QuestionGroup.rank)).all()
    total = db.scalar(select(func.count(Signal.id))) or 0
    return templates.TemplateResponse(request, "questions.html", {"groups": groups, "total": total,
                                      "top": max([g.mentions for g in groups] or [1])})


@app.get("/questions/{key}", response_class=HTMLResponse)
def group_page(key: str, request: Request, db: Session = Depends(dbm.get_db)):
    g = db.scalar(select(QuestionGroup).where(QuestionGroup.key == key))
    if not g:
        raise HTTPException(404)
    members = db.execute(select(Question, Signal).join(Signal, Signal.id == Question.signal_id)
                         .where(Question.group_key == key).order_by(Signal.posted_at.desc().nulls_last())).all()
    return templates.TemplateResponse(request, "group.html", {"g": g, "members": members})


@app.get("/visibility", response_class=HTMLResponse)
def visibility_page(request: Request, db: Session = Depends(dbm.get_db)):
    v = sov_view(db)
    answers = []
    if v["latest"]:
        answers = db.scalars(select(SovAnswer).where(SovAnswer.run_date == v["latest"]).order_by(
            SovAnswer.question_id, SovAnswer.model, SovAnswer.sample)).all()
    by_q = defaultdict(list)
    for a in answers:
        by_q[a.question_id].append(a)
    m = pick_model(request, v)
    return templates.TemplateResponse(request, "visibility.html", {"v": v, "by_q": by_q, "questions": BUYER_QUESTIONS,
                                      "cites": sov.citation_domains(db, v["latest"])[:12], "m": m,
                                      "rows": brand_rows(v, m)})


@app.get("/content", response_class=HTMLResponse)
def content_page(request: Request, db: Session = Depends(dbm.get_db)):
    drafts = db.scalars(select(ContentDraft).order_by(ContentDraft.id.desc()).limit(30)).all()
    labels = {g.key: g.label for g in db.scalars(select(QuestionGroup))}
    latest = drafts[0].run_id if drafts else None
    return templates.TemplateResponse(request, "content.html", {"labels": labels,
                                      "current": [d for d in drafts if d.run_id == latest],
                                      "earlier": [d for d in drafts if d.run_id != latest]})


@app.get("/content/{draft_id}", response_class=HTMLResponse)
def draft_page(draft_id: int, request: Request, db: Session = Depends(dbm.get_db)):
    d = db.get(ContentDraft, draft_id)
    if not d:
        raise HTTPException(404)
    g = db.scalar(select(QuestionGroup).where(QuestionGroup.key == d.group_key))
    return templates.TemplateResponse(request, "draft.html", {"d": d, "g": g})


@app.get("/runs", response_class=HTMLResponse)
def runs_page(request: Request, db: Session = Depends(dbm.get_db)):
    runs = db.scalars(select(Run).order_by(Run.id.desc()).limit(50)).all()
    return templates.TemplateResponse(request, "runs.html", {"runs": runs})


@app.get("/method", response_class=HTMLResponse)
def method_page(request: Request):
    return templates.TemplateResponse(request, "method.html", {"questions": BUYER_QUESTIONS,
                                      "models": sov.available_models(), "settings": config.settings})


# ------------------------------------------------------------------ API ---
@app.get("/healthz")
def healthz(db: Session = Depends(dbm.get_db)):
    last = db.scalars(select(Run).order_by(Run.id.desc())).first()
    return {"ok": True, "last_run": last and {"id": last.id, "date": last.run_date.isoformat(), "status": last.status,
                                             "finished_at": last.finished_at and last.finished_at.isoformat() + "Z"}}


@app.get("/api/questions")
def api_questions(db: Session = Depends(dbm.get_db)):
    gs = db.scalars(select(QuestionGroup).where(QuestionGroup.rank.is_not(None)).order_by(QuestionGroup.rank).limit(30)).all()
    return [{"group_id": g.key, "rank": g.rank, "question": g.label, "mentions": g.mentions,
             "latest_date": g.latest_date and g.latest_date.isoformat(), "score": g.score, "sources": g.sources,
             "example_urls": g.example_urls} for g in gs]


@app.get("/api/share-of-voice")
def api_sov(db: Session = Depends(dbm.get_db)):
    rows = db.scalars(select(SovResult).order_by(SovResult.run_date, SovResult.model, SovResult.brand)).all()
    return [{"run_date": r.run_date.isoformat(), "model": r.model, "brand": r.brand, "answers_mentioning": r.answers_mentioning,
             "total_questions": r.total_questions, "sample_rate": r.sample_rate, "agreement": r.agreement} for r in rows]


@app.get("/api/content")
def api_content(db: Session = Depends(dbm.get_db)):
    ds = db.scalars(select(ContentDraft).order_by(ContentDraft.id.desc()).limit(20)).all()
    return [{"id": d.id, "group_id": d.group_key, "format": d.kind, "title": d.title, "status": d.status,
             "checks": d.checks, "sources": d.sources, "markdown": d.body} for d in ds]


@app.get("/api/runs")
def api_runs(db: Session = Depends(dbm.get_db)):
    rs = db.scalars(select(Run).order_by(Run.id.desc()).limit(20)).all()
    return [{"id": r.id, "run_date": r.run_date.isoformat(), "trigger": r.trigger, "status": r.status, "steps": r.steps,
             "started_at": r.started_at.isoformat() + "Z", "finished_at": r.finished_at and r.finished_at.isoformat() + "Z"} for r in rs]


@app.post("/api/run")
def api_run(request: Request):
    secret = config.settings.run_secret
    if not secret or not hmac.compare_digest(request.headers.get("x-run-secret", ""), secret):
        raise HTTPException(403, "bad run secret")
    if not _running.acquire(blocking=False):
        return JSONResponse({"started": False, "reason": "a run is already in progress"}, status_code=409)

    def go():
        try:
            pipeline.run("manual")
        finally:
            _running.release()
    threading.Thread(target=go, daemon=True).start()
    return {"started": True}
