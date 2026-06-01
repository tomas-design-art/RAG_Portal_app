"""initial schema with pgvector and RLS

Revision ID: 0001_initial
Revises:
Create Date: 2026-05-19
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels = None
depends_on = None


# 全テーブルにRLSを適用する対象（tenant_id カラムを持つもの）
_TENANT_TABLES = [
    "users",
    "api_keys",
    "corpus_documents",
    "corpus_chunks",
    "ingest_jobs",
    "search_queries",
    "analysis_sessions",
    "docgen_runs",
    "audit_logs",
]


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name

    # PostgreSQL 専用拡張は本番時のみ有効。ローカル SQLite ではスキップする。
    if dialect_name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
        op.execute('CREATE EXTENSION IF NOT EXISTS "pgcrypto"')

    from db.session import Base
    import db.models  # noqa: F401

    Base.metadata.create_all(bind=bind)

    if dialect_name != "postgresql":
        return

    # ベクトル検索用 ivfflat インデックス（embedding がNULLでないチャンクのみ）
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_corpus_chunks_embedding "
        "ON corpus_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )

    # Row-Level Security 有効化
    for tbl in _TENANT_TABLES:
        op.execute(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {tbl} "
            f"USING (tenant_id::text = current_setting('app.tenant_id', true)) "
            f"WITH CHECK (tenant_id::text = current_setting('app.tenant_id', true))"
        )

    # analysis_files / analysis_runs は session 経由でテナント追跡（直接 RLS は付与せず JOIN 経由）


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name

    if dialect_name == "postgresql":
        for tbl in _TENANT_TABLES:
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {tbl}")
            op.execute(f"ALTER TABLE {tbl} DISABLE ROW LEVEL SECURITY")

    from db.session import Base
    import db.models  # noqa: F401

    Base.metadata.drop_all(bind=bind)
