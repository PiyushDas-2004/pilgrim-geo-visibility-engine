"""One weekly run: collect -> questions -> groups -> share of voice -> drafts -> export.

    python -m app.pipeline run [--trigger schedule|manual] [--skip sov,content]

Each step records its own status in runs.steps; a failing source (say YouTube's
quota) marks the run "partial" and the remaining steps still run. Nothing is
duplicated by a rerun: signals are unique by source id, groups keep stable keys,
share-of-voice rows are unique per (date, model, brand)."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import config, content, db as dbm, export, questions, sov
from app.collectors import serper, youtube
from app.models import Run, Signal
from app.reference import SIGNAL_QUERIES, YOUTUBE_QUERIES

IST = timezone(timedelta(hours=5, minutes=30))


def today_ist():
    return datetime.now(IST).date()


def _existing(db: Session, found) -> set:
    if not found:
        return set()
    return {(s, e) for s, e in db.execute(select(Signal.source, Signal.external_id).where(
        Signal.external_id.in_([f.external_id[:300] for f in found])))}


def _row(f, run_id: int) -> Signal:
    return Signal(source=f.source, external_id=f.external_id[:300], url=f.url[:600], title=f.title[:2000],
                  text=f.text[:4000], community=f.community[:120], posted_at=f.posted_at, query=f.query[:200],
                  first_seen_run_id=run_id)


def store(db: Session, found, run_id: int) -> int:
    """Insert signals that are new; existing (source, id) pairs are skipped, never duplicated."""
    existing = _existing(db, found)
    fresh, seen = [], set(existing)
    for f in found:
        k = (f.source, f.external_id[:300])
        if k not in seen:
            seen.add(k)
            fresh.append(f)
    db.add_all([_row(f, run_id) for f in fresh])
    try:
        db.commit()
        return len(fresh)
    except IntegrityError:
        # Another run inserted some of these between our check and our commit. Don't throw the
        # whole batch away: insert row by row, each in its own savepoint, skipping only duplicates.
        db.rollback()
        new = 0
        for f in fresh:
            try:
                with db.begin_nested():
                    db.add(_row(f, run_id))
                new += 1
            except IntegrityError:
                pass
        db.commit()
        return new


def collect_search(db: Session, run_id: int) -> dict:
    now = datetime.utcnow()
    seen = new = 0
    for q in SIGNAL_QUERIES[: config.settings.serper_queries_per_run]:
        # Thread searches get a second page (1 more credit); see config budgets.
        found = serper.collect(q, now, pages=2 if q.startswith("site:") else 1)
        seen += len(found)
        new += store(db, found, run_id)
    return {"seen": seen, "new": new}


def collect_youtube(db: Session, run_id: int) -> dict:
    now = datetime.utcnow()
    per_query = max(1, config.settings.youtube_videos_per_run // len(YOUTUBE_QUERIES))
    seen = new = 0
    for q in YOUTUBE_QUERIES:
        for v in youtube.videos(q, per_query, now):
            found = youtube.comments(v, q)
            seen += len(found)
            new += store(db, found, run_id)
    return {"seen": seen, "new": new}


def _step(db: Session, run: Run, name: str, fn, *args) -> bool:
    steps = dict(run.steps or {})
    started = datetime.utcnow()
    try:
        detail = fn(*args)
        steps[name] = {"status": "ok", "detail": detail, "seconds": round((datetime.utcnow() - started).total_seconds())}
        ok = True
    except Exception as e:  # noqa: BLE001 - record and continue with the next step
        db.rollback()
        steps[name] = {"status": "failed", "detail": f"{type(e).__name__}: {str(e)[:300]}"}
        traceback.print_exc()
        ok = False
    run.steps = steps
    db.commit()
    print(f"[{name}] {steps[name]}", flush=True)
    return ok


def run(trigger: str = "manual", skip: set[str] | None = None) -> Run:
    skip = skip or set()
    dbm.create_all()
    with dbm.session_scope() as db:
        # A job killed mid-run (timeout, cancel) leaves its row "running": close it honestly.
        for old in db.scalars(select(Run).where(Run.status == "running")):
            old.status, old.finished_at = "interrupted", old.finished_at or datetime.utcnow()
        r = Run(run_date=today_ist(), trigger=trigger, status="running", steps={})
        db.add(r)
        db.commit()
        s = config.settings
        results = []
        if "collect" not in skip:
            if s.serper_api_key:
                results.append(_step(db, r, "collect_search", collect_search, db, r.id))
            if s.youtube_api_key:
                results.append(_step(db, r, "collect_youtube", collect_youtube, db, r.id))
        results.append(_step(db, r, "extract_questions", questions.extract_new, db))
        results.append(_step(db, r, "embed", questions.embed_missing, db))
        results.append(_step(db, r, "group_and_rank", questions.cluster, db, r.run_date, r.id))
        if "sov" not in skip:
            results.append(_step(db, r, "share_of_voice", sov.measure, db, r.id, r.run_date))
        if "content" not in skip:
            results.append(_step(db, r, "content_drafts", content.write_drafts, db, r.id))
        results.append(_step(db, r, "export", export.write_all, db))
        r.status = "ok" if all(results) else ("failed" if not any(results) else "partial")
        r.finished_at = datetime.utcnow()
        db.commit()
        print(f"run {r.id} {r.status}", flush=True)
        # The scheduler reads this to turn a partial run red after committing what it has.
        with open(os.environ.get("RUN_STATUS_FILE", "run_status.txt"), "w", encoding="utf-8") as f:
            f.write(f"{r.status}\n")
            for name, step in (r.steps or {}).items():
                if step.get("status") != "ok":
                    f.write(f"{name}: {step.get('detail')}\n")
        return r


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "export", "init"])
    p.add_argument("--trigger", default="manual")
    p.add_argument("--skip", default="")
    a = p.parse_args(argv)
    if a.command == "init":
        dbm.create_all()
        return 0
    if a.command == "export":
        dbm.create_all()
        with dbm.session_scope() as db:
            print(export.write_all(db))
        return 0
    r = run(a.trigger, {x for x in a.skip.split(",") if x})
    return 0 if r.status in ("ok", "partial") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
