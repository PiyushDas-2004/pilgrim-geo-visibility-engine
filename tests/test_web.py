from datetime import date

import pytest
from fastapi.testclient import TestClient

from app import content, db as dbm, pipeline, questions, sov
from app.models import Run
from app.reference import BUYER_QUESTIONS
from tests.conftest import found


@pytest.fixture
def client(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'web.db').as_posix()}"
    dbm.init_engine(url)
    dbm.create_all()
    with dbm.session_scope() as db:
        items = [found("reddit", f"https://www.reddit.com/r/a/comments/{k}{i}", f"{k} question {i}", days_ago=2 + i)
                 for k in ("rosemary", "redensyl", "shampoo") for i in range(3)]
        pipeline.store(db, items, 1)
        questions.extract_new(db); questions.embed_missing(db)
        questions.cluster(db, date(2026, 12, 21), run_id=1)
        r = Run(run_date=date(2026, 12, 21), trigger="test", status="ok", steps={"export": {"status": "ok", "detail": {}}})
        db.add(r); db.commit()
        sov.measure(db, r.id, r.run_date, models=["gemini", "gemini+search"], questions=BUYER_QUESTIONS[:4])
        content.write_drafts(db, run_id=r.id)
    from app.web import app
    with TestClient(app) as c:
        yield c


def test_every_page_renders_with_data(client):
    from app.models import ContentDraft, QuestionGroup
    with dbm.session_scope() as db:
        key = db.query(QuestionGroup).filter(QuestionGroup.rank.isnot(None)).first().key
        draft_id = db.query(ContentDraft).first().id
    for path in ["/", "/visibility", "/questions", f"/questions/{key}", "/content", f"/content/{draft_id}", "/runs", "/method"]:
        r = client.get(path)
        assert r.status_code == 200 and "Traceback" not in r.text, path
    assert client.get("/questions/nope").status_code == 404
    assert client.get("/content/99999").status_code == 404


def test_api_shapes(client):
    q = client.get("/api/questions").json()
    assert q and {"group_id", "question", "mentions", "latest_date", "example_urls"} <= set(q[0])
    s = client.get("/api/share-of-voice").json()
    assert {"run_date", "model", "brand", "answers_mentioning", "total_questions", "sample_rate", "agreement"} <= set(s[0])
    assert {r["brand"] for r in s} == {"Pilgrim", "Minimalist", "Mamaearth", "The Derma Co", "Plum", "WOW Skin Science"}
    assert client.get("/api/runs").json()[0]["status"] == "ok"
    assert client.get("/healthz").json()["ok"] is True


def test_manual_run_needs_the_secret_and_only_one_runs_at_a_time(client, monkeypatch):
    import threading
    from app import web
    started = threading.Event()
    release = threading.Event()

    def slow_run(trigger):
        started.set()
        release.wait(5)
    monkeypatch.setattr(web.pipeline, "run", slow_run)
    assert client.post("/api/run").status_code == 403
    assert client.post("/api/run", headers={"x-run-secret": "wrong"}).status_code == 403
    assert client.post("/api/run", headers={"x-run-secret": "secret"}).json() == {"started": True}
    started.wait(2)
    assert client.post("/api/run", headers={"x-run-secret": "secret"}).status_code == 409
    release.set()
