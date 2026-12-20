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
# Only http(s) links ever reach an href, whatever ends up in the database.
templates.env.filters["httpurl"] = lambda u: u if isinstance(u, str) and u.startswith(("https://", "http://")) else "#"
MODEL_NAMES = {"gemini": "Gemini 3.5 Flash-Lite (no web)", "gemini-3.5-flash": "Gemini 3.5 Flash (no web)", "gemma-4-31b": "Gemma 4 31B (no web)", "gemini+search": "Gemini + Google results"}
templates.env.globals.update(MODEL_NAMES=MODEL_NAMES, TRACKED=TRACKED)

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
    cites = sov.citation_domains(db, v["latest"])[:10]
    return templates.TemplateResponse(request, "overview.html", {"v": v, "groups": groups, "drafts": drafts,
                                      "last_run": last_run, "counts": counts, "cites": cites})


@app.get("/questions", response_class=HTMLResponse)
def questions_page(request: Request, db: Session = Depends(dbm.get_db)):
    groups = db.scalars(select(QuestionGroup).where(QuestionGroup.rank.is_not(None)).order_by(QuestionGroup.rank).limit(60)).all()
    return templates.TemplateResponse(request, "questions.html", {"groups": groups})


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
    return templates.TemplateResponse(request, "visibility.html", {"v": v, "by_q": by_q, "questions": BUYER_QUESTIONS,
                                      "cites": sov.citation_domains(db, v["latest"])[:20]})


@app.get("/content", response_class=HTMLResponse)
def content_page(request: Request, db: Session = Depends(dbm.get_db)):
    drafts = db.scalars(select(ContentDraft).order_by(ContentDraft.id.desc()).limit(30)).all()
    labels = {g.key: g.label for g in db.scalars(select(QuestionGroup))}
    return templates.TemplateResponse(request, "content.html", {"drafts": drafts, "labels": labels})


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
