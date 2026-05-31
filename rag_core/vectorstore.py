"""
rag_core/vectorstore.py
========================
ベクトルストア抽象化レイヤ。

サポート:
  - "chroma"   : 既存実装（rag_core.embedder 経由）
  - "pgvector" : Postgres + pgvector（マルチテナント / RLS 対応）

切り替え: 環境変数 RAG_VECTOR_BACKEND ("chroma" | "pgvector"、既定: "chroma")

pgvector バックエンドは LangChain の Chroma に依存しない、軽量な
カスタム実装（OpenAIEmbeddings + sqlalchemy raw SQL）を提供する。
本番運用に必要十分な機能（add / similarity_search / delete_by_source）のみ。
"""
from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass
from typing import Iterable, List, Optional, Protocol

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import text

from db.config import EMBEDDING_DIM
from db.session import SessionLocal
from rag_core.config import EMBEDDING_MODEL

logger = logging.getLogger("rag_core.vectorstore")


class VectorStore(Protocol):
    def add_documents(self, docs: List[Document]) -> None: ...
    def similarity_search(self, query: str, k: int = 5) -> List[Document]: ...
    def delete_by_source(self, source: str) -> int: ...
    def count(self) -> int: ...


# ---------------------------------------------------------------------------
# pgvector 実装
# ---------------------------------------------------------------------------
@dataclass
class PgVectorStore:
    tenant_id: str
    document_id: Optional[uuid.UUID] = None  # 1ドキュメントスコープで使う場合

    def __post_init__(self):
        self._emb = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    def _with_tenant(self, session) -> None:
        session.execute(text("SET LOCAL app.tenant_id = :t"), {"t": str(self.tenant_id)})

    def add_documents(self, docs: List[Document]) -> None:
        if not docs:
            return
        vectors = self._emb.embed_documents([d.page_content for d in docs])
        with SessionLocal() as s:
            self._with_tenant(s)
            for d, vec in zip(docs, vectors):
                s.execute(
                    text(
                        "INSERT INTO corpus_chunks "
                        "(id, document_id, tenant_id, chunk_index, text, page, embedding) "
                        "VALUES (gen_random_uuid(), :doc, :tid, :idx, :txt, :pg, :emb)"
                    ),
                    {
                        "doc": d.metadata.get("document_id") or self.document_id,
                        "tid": self.tenant_id,
                        "idx": d.metadata.get("chunk_index", 0),
                        "txt": d.page_content,
                        "pg": d.metadata.get("page"),
                        "emb": vec,
                    },
                )
            s.commit()

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        q_vec = self._emb.embed_query(query)
        with SessionLocal() as s:
            self._with_tenant(s)
            rows = s.execute(
                text(
                    "SELECT c.text, c.page, d.source_path, "
                    "  c.embedding <=> CAST(:q AS vector) AS distance "
                    "FROM corpus_chunks c "
                    "JOIN corpus_documents d ON d.id = c.document_id "
                    "WHERE c.embedding IS NOT NULL "
                    "ORDER BY c.embedding <=> CAST(:q AS vector) "
                    "LIMIT :k"
                ),
                {"q": q_vec, "k": k},
            ).all()
        return [
            Document(
                page_content=r.text,
                metadata={"source": r.source_path, "page": r.page, "distance": float(r.distance)},
            )
            for r in rows
        ]

    def delete_by_source(self, source: str) -> int:
        with SessionLocal() as s:
            self._with_tenant(s)
            res = s.execute(
                text(
                    "DELETE FROM corpus_chunks "
                    "WHERE document_id IN (SELECT id FROM corpus_documents WHERE source_path = :sp)"
                ),
                {"sp": source},
            )
            s.commit()
            return res.rowcount or 0

    def count(self) -> int:
        with SessionLocal() as s:
            self._with_tenant(s)
            return s.execute(text("SELECT COUNT(*) FROM corpus_chunks")).scalar() or 0


# ---------------------------------------------------------------------------
# ファクトリ
# ---------------------------------------------------------------------------
def get_vectorstore(tenant_id: str | None = None) -> VectorStore | None:
    """設定に従ってベクトルストアを返す。

    "chroma" の場合は None を返し、呼び出し側で既存の rag_core.embedder 経由の
    Chroma 利用にフォールバックする（段階的移行のため）。
    """
    backend = os.getenv("RAG_VECTOR_BACKEND", "chroma").strip().lower()
    if backend == "pgvector":
        if not tenant_id:
            raise ValueError("pgvector backend requires tenant_id")
        return PgVectorStore(tenant_id=tenant_id)
    return None  # Chroma フォールバック
