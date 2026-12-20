"""Share of voice in AI answers.

Method (the "measurement contract"):
- 24 fixed buyer questions (app/reference.py), none naming a tracked brand.
- Models measured, each only if its key is set:
    gemini            Gemini 3.5 Flash-Lite, no web access (what the model "knows")
    gemini-3.5-flash  the full Gemini 3.5 Flash (bigger model, different answers), no web access
    gemma-4-31b       Google's open Gemma 4 31B, optional (MEASURE_GEMMA=1), no web access
    gemini+search     the top 6 Google results for the question (via Serper) are given to
                      Gemini, which must answer only from them and cite them [n]. This is
                      how AI search (Perplexity, AI Overviews) works, and tells us exactly
                      which sources get cited.
- Each question is asked N times per model (samples), because answers vary run to run.
- Brands are detected by code (word-boundary aliases), never by asking a model.
- answers_mentioning = questions where a MAJORITY of samples mention the brand.
  total_questions    = questions that got at least one valid answer from that model.
- Also kept: sample_rate (share of all samples mentioning the brand) and agreement
  (share of questions where every sample agreed on mention/no mention): the stability.
- Rows are unique per (run_date, model, brand): a same-day rerun replaces its own rows.
"""
from __future__ import annotations

import re
import time
from datetime import date
from urllib.parse import urlsplit

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app import config, llm
from app.collectors import serper
from app.models import SovAnswer, SovResult
from app.reference import ANSWER_STYLE, BUYER_QUESTIONS, TRACKED, brands_in, other_brands_in

MAX_FAILED_QUESTIONS_IN_A_ROW = 2
MIN_COVERAGE = 0.5
MIN_GAP_S = 4.2  # free-tier pacing between model calls (about 14 a minute)
_last_call = [0.0]


def _pace() -> None:
    wait = MIN_GAP_S - (time.monotonic() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.monotonic()


def available_models() -> list[str]:
    s = config.settings
    models = []
    if s.gemini_api_key:
        models.append("gemini")
    if s.gemini_api_key:
        models.append("gemini-3.5-flash")
    if s.gemini_api_key and s.measure_gemma:
        models.append("gemma-4-31b")
    if s.gemini_api_key and s.serper_api_key:
        models.append("gemini+search")
    return models


def samples_for(model: str) -> int:
    s = config.settings
    return {"gemini": s.gemini_samples, "gemini-3.5-flash": s.flash_samples, "gemma-4-31b": s.gemma_samples,
            "gemini+search": s.grounded_samples}[model]


GROUNDED_SYSTEM = (
    ANSWER_STYLE + " Use ONLY the numbered search results provided. Cite the results you rely on as [1], [2] "
    "after the sentence. If the results don't support a recommendation, say so instead of guessing."
)


def ask(model: str, question: str) -> tuple[str, list[dict]]:
    """Returns (answer, citations)."""
    if model == "gemini":
        _pace()
        return llm.gemini_text(question, system=ANSWER_STYLE, temperature=1.0, max_tokens=500,
                               model=config.settings.gemini_model, allow_local=False), []
    if model == "gemini-3.5-flash":
        _pace()
        return llm.gemini_text(question, system=ANSWER_STYLE, temperature=1.0, max_tokens=700,
                               model=config.settings.flash_model, allow_local=False, timeout=90, tries=2), []
    if model == "gemma-4-31b":
        _pace()
        return llm.gemini_text(question, system=ANSWER_STYLE, temperature=1.0, max_tokens=700,
                               model=config.settings.gemma_model, allow_local=False, timeout=120, tries=2), []
    if model == "gemini+search":
        results = serper.grounding_results(question)
        if not results:
            raise llm.LLMError("No search results for the question")
        context = "\n".join(f"[{i}] {r['title']} ({r['domain']}): {r['snippet']}" for i, r in enumerate(results, 1))
        _pace()
        answer = llm.gemini_text(f"Search results:\n{context}\n\nShopper's question: {question}",
                                 system=GROUNDED_SYSTEM, temperature=0.7, max_tokens=500,
                                 model=config.settings.gemini_model, allow_local=False)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(results)})
        return answer, [{"url": results[n - 1]["url"], "domain": results[n - 1]["domain"],
                         "title": results[n - 1]["title"]} for n in cited]
    raise ValueError(model)


def measure(db: Session, run_id: int, run_date: date, models: list[str] | None = None,
            questions: list[tuple[str, str]] | None = None) -> dict:
    models = models or available_models()
    questions = questions or BUYER_QUESTIONS
    # A same-day rerun replaces that day's answers for the models it measures.
    db.execute(delete(SovAnswer).where(SovAnswer.run_date == run_date, SovAnswer.model.in_(models)))
    db.commit()
    errors = 0
    skipped: dict[str, str] = {}
    for model in models:
        failed_questions_in_a_row, last_error = 0, ""
        for qid, q in questions:
            if failed_questions_in_a_row >= MAX_FAILED_QUESTIONS_IN_A_ROW:
                # Circuit breaker: a model that is down shouldn't eat the run's time budget.
                # Unanswered questions are not counted, so they never read as "not mentioned".
                skipped[model] = f"skipped from {qid} after {failed_questions_in_a_row} questions failed in a row: {last_error[:160]}"
                break
            answered = False
            for sample in range(1, samples_for(model) + 1):
                try:
                    answer, cites = ask(model, q)
                    db.add(SovAnswer(run_id=run_id, run_date=run_date, model=model, question_id=qid, sample=sample,
                                     answer=answer, brands=brands_in(answer), other_brands=other_brands_in(answer),
                                     citations=cites))
                    answered = True
                except (llm.LLMError, serper.SerperError) as e:
                    errors += 1
                    last_error = str(e)
                    db.add(SovAnswer(run_id=run_id, run_date=run_date, model=model, question_id=qid, sample=sample,
                                     error=str(e)[:300]))
                db.commit()
            failed_questions_in_a_row = 0 if answered else failed_questions_in_a_row + 1
    aggregate(db, run_id, run_date, models, len(questions))
    return {"models": models, "questions": len(questions), "errors": errors, "skipped": skipped}


def aggregate(db: Session, run_id: int, run_date: date, models: list[str], n_questions: int | None = None) -> None:
    for model in models:
        rows = db.scalars(select(SovAnswer).where(SovAnswer.run_date == run_date, SovAnswer.model == model,
                                                  SovAnswer.error.is_(None))).all()
        by_q: dict[str, list[SovAnswer]] = {}
        for r in rows:
            by_q.setdefault(r.question_id, []).append(r)
        total = len(by_q)
        db.execute(delete(SovResult).where(SovResult.run_date == run_date, SovResult.model == model))
        # A model that answered fewer than half the questions (outage, circuit breaker) isn't reported:
        # "1 of 1" would look like a perfect score.
        if total == 0 or total < MIN_COVERAGE * (n_questions or len(BUYER_QUESTIONS)):
            continue
        for brand in TRACKED:
            majority = agree = hits = n = 0
            for samples in by_q.values():
                flags = [brand in s.brands for s in samples]
                hits += sum(flags)
                n += len(flags)
                majority += sum(flags) * 2 > len(flags)
                agree += all(flags) or not any(flags)
            db.add(SovResult(run_id=run_id, run_date=run_date, model=model, brand=brand,
                             answers_mentioning=majority, total_questions=total,
                             sample_rate=round(hits / n, 4), agreement=round(agree / total, 4)))
    db.commit()


def citation_domains(db: Session, run_date: date | None = None) -> list[tuple[str, int]]:
    q = select(SovAnswer).where(SovAnswer.model == "gemini+search", SovAnswer.error.is_(None))
    if run_date:
        q = q.where(SovAnswer.run_date == run_date)
    counts: dict[str, int] = {}
    for a in db.scalars(q):
        for c in a.citations or []:
            d = c.get("domain") or urlsplit(c.get("url", "")).netloc
            counts[d] = counts.get(d, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])
