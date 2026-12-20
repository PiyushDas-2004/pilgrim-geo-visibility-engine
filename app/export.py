"""Write the files the brief requires under output/ (committed by the weekly job)."""
from __future__ import annotations

import csv
import os
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import ContentDraft, QuestionGroup, SovResult

OUT = Path(os.environ.get("OUTPUT_DIR", "output"))


def questions_csv(db: Session, path: Path | None = None, top: int = 30) -> int:
    path = path or OUT / "questions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = db.scalars(select(QuestionGroup).where(QuestionGroup.rank.is_not(None))
                        .order_by(QuestionGroup.rank).limit(top)).all()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "question", "mentions", "latest_date", "example_urls"])
        for g in groups:
            w.writerow([g.key, g.label, g.mentions, g.latest_date.isoformat() if g.latest_date else "",
                        " | ".join(g.example_urls[:3])])
    return len(groups)


def sov_csv(db: Session, path: Path | None = None) -> int:
    """Full history: one row per run date, model and brand (unique in the database)."""
    path = path or OUT / "share_of_voice.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = db.scalars(select(SovResult).order_by(SovResult.run_date, SovResult.model, SovResult.brand)).all()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_date", "model", "brand", "answers_mentioning", "total_questions"])
        for r in rows:
            w.writerow([r.run_date.isoformat(), r.model, r.brand, r.answers_mentioning, r.total_questions])
    return len(rows)


def content_files(db: Session, folder: Path | None = None, n: int = 3) -> int:
    """The latest publishable draft per group, best 3 (blocked drafts are never exported)."""
    folder = folder or OUT / "content"
    folder.mkdir(parents=True, exist_ok=True)
    # The latest content run's publishable drafts (older runs' drafts stay in the database and dashboard).
    last_run = db.scalar(select(func.max(ContentDraft.run_id)).where(ContentDraft.status == "draft"))
    drafts = db.scalars(select(ContentDraft).where(ContentDraft.status == "draft", ContentDraft.run_id == last_run)
                        .order_by(ContentDraft.id).limit(n)).all()
    for old in folder.glob("*.md"):
        old.unlink()
    for i, d in enumerate(drafts, 1):
        head = (f"---\ntitle: \"{d.title}\"\nformat: {d.kind}\nquestion_group: {d.group_key}\n"
                f"status: draft for review\n---\n\n")
        (folder / f"{i:02d}-{d.slug}.md").write_text(head + d.body + "\n", encoding="utf-8")
    return len(drafts)


def write_all(db: Session) -> dict:
    return {"questions": questions_csv(db), "sov_rows": sov_csv(db), "content": content_files(db)}
