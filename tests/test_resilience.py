"""Failure, concurrency and recovery: what happens when things go wrong on a real Monday."""
import threading
from datetime import datetime

import pytest

from app import db as dbm, export, pipeline
from app.collectors import serper, youtube
from app.models import Run, Signal
from tests.conftest import found


@pytest.fixture
def filedb(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'r.db').as_posix()}"
    monkeypatch.setattr(dbm.config.settings, "database_url", url)
    dbm.init_engine(url)
    dbm.create_all()
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(export, "OUT", tmp_path / "out")
    monkeypatch.setenv("RUN_STATUS_FILE", str(tmp_path / "run_status.txt"))
    return tmp_path


def test_sources_down_gives_a_partial_run_that_still_exports(filedb, monkeypatch):
    def down(*a, **k):
        raise serper.SerperError("Serper rejected the API key")
    monkeypatch.setattr(serper, "collect", down)
    monkeypatch.setattr(youtube, "videos", lambda *a, **k: (_ for _ in ()).throw(youtube.YouTubeError("YouTube rejected the API key")))
    r = pipeline.run("test", skip={"sov", "content"})
    assert r.status == "partial"
    assert r.steps["collect_search"]["status"] == "failed" and r.steps["export"]["status"] == "ok"
    status = (filedb / "run_status.txt").read_text().splitlines()
    assert status[0] == "partial" and any("Serper rejected" in line for line in status)
    assert (filedb / "out" / "questions.csv").read_text().startswith("group_id,question")


def test_a_crashed_run_is_closed_as_interrupted_by_the_next(filedb, monkeypatch):
    with dbm.session_scope() as db:
        db.add(Run(run_date=datetime(2026, 12, 21).date(), trigger="schedule", status="running", steps={}))
        db.commit()
    monkeypatch.setattr(serper, "collect", lambda *a, **k: [])
    monkeypatch.setattr(youtube, "videos", lambda *a, **k: [])
    pipeline.run("test", skip={"sov", "content"})
    with dbm.session_scope() as db:
        statuses = [r.status for r in db.query(Run).order_by(Run.id)]
    assert statuses == ["interrupted", "ok"]


def test_empty_database_run_and_pages(filedb, monkeypatch):
    monkeypatch.setattr(serper, "collect", lambda *a, **k: [])
    monkeypatch.setattr(youtube, "videos", lambda *a, **k: [])
    r = pipeline.run("test", skip={"sov", "content"})
    assert r.status == "ok"
    from fastapi.testclient import TestClient
    from app.web import app
    with TestClient(app) as c:
        for p in ["/", "/visibility", "/questions", "/content", "/runs", "/method"]:
            assert c.get(p).status_code == 200, p


def test_export_twice_gives_identical_files(filedb):
    with dbm.session_scope() as db:
        export.write_all(db)
        first = {p.name: p.read_bytes() for p in (filedb / "out").rglob("*") if p.is_file()}
        export.write_all(db)
        second = {p.name: p.read_bytes() for p in (filedb / "out").rglob("*") if p.is_file()}
    assert first == second


def test_two_runs_storing_the_same_posts_at_once_never_duplicate(filedb):
    batch = [found("reddit", f"https://www.reddit.com/r/a/comments/p{i}", f"rosemary {i}") for i in range(40)]
    errors = []

    def go(run_id):
        try:
            with dbm.session_scope() as db:
                pipeline.store(db, batch, run_id)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=go, args=(i,)) for i in (1, 2, 3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    with dbm.session_scope() as db:
        assert db.query(Signal).count() == 40
    assert not errors


def test_a_collision_with_a_parallel_run_keeps_the_new_posts(filedb, monkeypatch):
    first = [found("reddit", f"https://www.reddit.com/r/a/comments/q{i}", f"q {i}") for i in range(10)]
    with dbm.session_scope() as db:
        pipeline.store(db, first, 1)                     # the "other run" got here first
    monkeypatch.setattr(pipeline, "_existing", lambda db, f: set())   # our check ran before it committed
    both = first + [found("reddit", f"https://www.reddit.com/r/a/comments/q{i}", f"q {i}") for i in range(10, 25)]
    with dbm.session_scope() as db:
        assert pipeline.store(db, both, 2) == 15         # duplicates skipped, the 15 new posts kept
        assert db.query(Signal).count() == 25
