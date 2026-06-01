"""
db/session.py — SQLAlchemy 2.0 セッション。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session

from db.config import DATABASE_IS_POSTGRES, DATABASE_IS_SQLITE, DATABASE_URL


class Base(DeclarativeBase):
    pass


def _engine_kwargs() -> dict:
    kwargs = {"future": True}
    if DATABASE_IS_SQLITE:
        sqlite_db = make_url(DATABASE_URL).database
        if sqlite_db and sqlite_db != ":memory:":
            Path(sqlite_db).parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
    return kwargs


engine = create_engine(DATABASE_URL, **_engine_kwargs())
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


@contextmanager
def get_session() -> Iterator[Session]:
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def set_tenant(s: Session, tenant_id: str) -> None:
    """Row-Level Security 用のテナント設定。"""
    if not DATABASE_IS_POSTGRES:
        return
    s.execute(text("SET LOCAL app.tenant_id = :tid"), {"tid": tenant_id})
