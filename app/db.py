from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app import config


class Base(DeclarativeBase):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


_engine = None
SessionLocal = sessionmaker(expire_on_commit=False)


def normalise_url(url: str) -> str:
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def init_engine(url: str | None = None):
    global _engine
    url = normalise_url(url or config.settings.database_url)
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    _engine = create_engine(url, **kwargs)
    SessionLocal.configure(bind=_engine)
    return _engine


def engine():
    return _engine or init_engine()


def create_all() -> None:
    from app import models  # noqa: F401
    Base.metadata.create_all(engine())


def new_session() -> Session:
    engine()
    return SessionLocal()


@contextmanager
def session_scope():
    s = new_session()
    try:
        yield s
    finally:
        s.close()


def get_db():
    s = new_session()
    try:
        yield s
    finally:
        s.close()
