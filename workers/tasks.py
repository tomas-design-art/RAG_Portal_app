"""
workers/tasks.py — Celery タスク定義。

主要タスク:
  ingest_full         : 全再構築
  ingest_incremental  : 差分インデックス
  purge_expired_sessions : 期限切れの解析セッションを削除
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import text

from db.session import SessionLocal
from workers.celery_app import celery_app

logger = logging.getLogger("workers.tasks")


def _set_tenant(s, tenant_id: str) -> None:
    s.execute(text("SET LOCAL app.tenant_id = :t"), {"t": tenant_id})


def _mark_job(job_id: str, *, status: str, error: str | None = None,
              progress: int | None = None, total: int | None = None) -> None:
    with SessionLocal() as s:
        params = {"id": job_id, "status": status, "now": datetime.now(timezone.utc)}
        cols = "status = :status"
        if error is not None:
            cols += ", error = :error"
            params["error"] = error
        if progress is not None:
            cols += ", progress = :progress"
            params["progress"] = progress
        if total is not None:
            cols += ", total = :total"
            params["total"] = total
        if status == "running":
            cols += ", started_at = COALESCE(started_at, :now)"
        elif status in ("success", "failed"):
            cols += ", finished_at = :now"
        s.execute(text(f"UPDATE ingest_jobs SET {cols} WHERE id = :id"), params)
        s.commit()


@celery_app.task(name="ingest.full", bind=True)
def ingest_full(self, tenant_id: str, job_id: str) -> dict:
    """全再構築（pgvector 版）。

    既存の rag_core.ingest / splitter / vectorstore.PgVectorStore を組み合わせる。
    """
    from rag_core.ingest import load_all_documents
    from rag_core.splitter import split_documents
    from rag_core.vectorstore import PgVectorStore

    _mark_job(job_id, status="running", progress=0)
    try:
        docs = load_all_documents()
        chunks = split_documents(docs)
        _mark_job(job_id, status="running", total=len(chunks))

        store = PgVectorStore(tenant_id=tenant_id)
        BATCH = 32
        for i in range(0, len(chunks), BATCH):
            store.add_documents(chunks[i:i + BATCH])
            _mark_job(job_id, status="running", progress=min(i + BATCH, len(chunks)))

        _mark_job(job_id, status="success", progress=len(chunks))
        return {"chunks": len(chunks), "docs": len(docs)}
    except Exception as e:
        logger.exception("ingest_full failed")
        _mark_job(job_id, status="failed", error=str(e))
        raise


@celery_app.task(name="sessions.purge_expired")
def purge_expired_sessions() -> int:
    """expires_at を過ぎた解析セッションを論理削除。"""
    with SessionLocal() as s:
        res = s.execute(
            text(
                "UPDATE analysis_sessions SET status = 'expired' "
                "WHERE status = 'active' AND expires_at IS NOT NULL "
                "AND expires_at < NOW() RETURNING id"
            )
        )
        ids = [r[0] for r in res.fetchall()]
        s.commit()
    logger.info(f"expired analysis_sessions: {len(ids)}")
    return len(ids)
