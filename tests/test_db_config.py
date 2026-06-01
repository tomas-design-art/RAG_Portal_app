from __future__ import annotations

from sqlalchemy import create_engine, inspect

from db.config import resolve_database_url


def test_database_url_defaults_to_sqlite():
    url = resolve_database_url("")
    assert url.startswith("sqlite:///")
    assert "storage/portal_app.db" in url


def test_database_url_normalizes_render_postgres_url():
    expected = "postgresql+psycopg://user:pass@example.com:5432/portal"
    assert resolve_database_url("postgresql://user:pass@example.com:5432/portal") == expected
    assert resolve_database_url("postgres://user:pass@example.com:5432/portal") == expected


def test_sqlite_metadata_can_create_schema(tmp_path):
    import db.models  # noqa: F401
    from db.session import Base

    db_path = (tmp_path / "portal.db").as_posix()
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(bind=engine)

    tables = set(inspect(engine).get_table_names())
    assert {"api_keys", "analysis_sessions", "corpus_chunks", "tenants", "users"}.issubset(tables)
