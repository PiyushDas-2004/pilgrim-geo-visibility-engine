"""Data model.

signals            one post, thread or comment where a person asked or said something (unique by source+external_id)
questions          the plain-English question extracted from a signal (one per signal at most)
question_groups    clusters of questions with a stable key; one row per group, refreshed each run
runs               one weekly (or manual) pipeline run, with per-step status
sov_answers        one AI answer to one buyer question in one run (per model, per sample)
sov_results        aggregated share of voice per (run_date, model, brand): unique, so reruns replace
content_drafts     drafts written for top groups (latest version per group)
"""
from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base, utcnow


class Signal(Base):
    __tablename__ = "signals"
    __table_args__ = (UniqueConstraint("source", "external_id", name="uq_signal_source_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(20))          # reddit | quora | forum | paa | youtube
    external_id: Mapped[str] = mapped_column(String(300))    # URL or comment id
    url: Mapped[str] = mapped_column(String(600))
    title: Mapped[str] = mapped_column(Text, default="")
    text: Mapped[str] = mapped_column(Text, default="")
    community: Mapped[str] = mapped_column(String(120), default="")  # subreddit, site or channel
    posted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    query: Mapped[str] = mapped_column(String(200), default="")      # the search that found it
    first_seen_run_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Question(Base):
    __tablename__ = "questions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    signal_id: Mapped[int] = mapped_column(ForeignKey("signals.id"), unique=True)
    text: Mapped[str] = mapped_column(Text)                   # normalised question, "" if the signal had none
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    group_key: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class QuestionGroup(Base):
    __tablename__ = "question_groups"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(40), unique=True)  # stable across runs
    label: Mapped[str] = mapped_column(Text)                   # canonical question
    mentions: Mapped[int] = mapped_column(Integer, default=0)
    latest_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    example_urls: Mapped[list] = mapped_column(JSON, default=list)
    sources: Mapped[dict] = mapped_column(JSON, default=dict)  # {"reddit": 4, "youtube": 3}
    centroid: Mapped[list | None] = mapped_column(JSON, nullable=True)
    updated_run_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_date: Mapped[date] = mapped_column(Date)
    trigger: Mapped[str] = mapped_column(String(20), default="schedule")  # schedule | manual | test
    status: Mapped[str] = mapped_column(String(20), default="running")    # running | ok | partial | failed
    steps: Mapped[dict] = mapped_column(JSON, default=dict)               # step -> {"status", "detail", ...}
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class SovAnswer(Base):
    __tablename__ = "sov_answers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), index=True)
    run_date: Mapped[date] = mapped_column(Date, index=True)
    model: Mapped[str] = mapped_column(String(60))
    question_id: Mapped[str] = mapped_column(String(10))
    sample: Mapped[int] = mapped_column(Integer, default=1)
    answer: Mapped[str] = mapped_column(Text, default="")
    brands: Mapped[list] = mapped_column(JSON, default=list)        # tracked brands mentioned
    other_brands: Mapped[list] = mapped_column(JSON, default=list)  # untracked brand names spotted
    citations: Mapped[list] = mapped_column(JSON, default=list)     # [{"url","domain","title"}]
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class SovResult(Base):
    __tablename__ = "sov_results"
    __table_args__ = (UniqueConstraint("run_date", "model", "brand", name="uq_sov_day_model_brand"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"))
    run_date: Mapped[date] = mapped_column(Date, index=True)
    model: Mapped[str] = mapped_column(String(60))
    brand: Mapped[str] = mapped_column(String(40))
    answers_mentioning: Mapped[int] = mapped_column(Integer)   # questions where most samples mention the brand
    total_questions: Mapped[int] = mapped_column(Integer)      # questions answered in this run for this model
    sample_rate: Mapped[float] = mapped_column(Float)          # share of individual samples mentioning it
    agreement: Mapped[float] = mapped_column(Float)            # how often samples of a question agreed (stability)


class ContentDraft(Base):
    __tablename__ = "content_drafts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    group_key: Mapped[str] = mapped_column(String(40), index=True)
    kind: Mapped[str] = mapped_column(String(20))              # faq | blog | comparison
    title: Mapped[str] = mapped_column(Text)
    slug: Mapped[str] = mapped_column(String(120))
    body: Mapped[str] = mapped_column(Text)
    sources: Mapped[list] = mapped_column(JSON, default=list)
    checks: Mapped[list] = mapped_column(JSON, default=list)   # claim-check issues
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft | blocked
    run_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
