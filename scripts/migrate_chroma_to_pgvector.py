"""
scripts/migrate_chroma_to_pgvector.py
======================================
既存の Chroma ベクトルストア(data/vectorstore/)を pgvector へ移行する。

使い方:
    python scripts/migrate_chroma_to_pgvector.py --tenant <TENANT_UUID> [--reembed]

挙動:
    1. corpus_documents / corpus_chunks に upsert
    2. --reembed 指定時は OpenAIEmbeddings で再計算
       未指定時は Chroma 内の既存ベクトルをそのまま挿入（次元一致が前提）

注意:
    - 事前に Alembic マイグレーション(0001_initial)が完了していること
    - DATABASE_URL / OPENAI_API_KEY が設定されていること
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import uuid
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.session import SessionLocal  # noqa: E402
from rag_core.config import EMBEDDING_MODEL, PERSIST_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("migrate")


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", required=True, help="tenant_id (UUID)")
    ap.add_argument("--reembed", action="store_true", help="埋め込みを再計算する")
    args = ap.parse_args()

    tenant_id = str(uuid.UUID(args.tenant))

    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    emb = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    chroma = Chroma(persist_directory=str(PERSIST_DIR), embedding_function=emb)

    coll = chroma._collection
    total = coll.count()
    log.info(f"Chroma 件数: {total}")
    if total == 0:
        log.warning("移行対象なし")
        return 0

    BATCH = 500
    offset = 0
    by_source: dict[str, uuid.UUID] = {}
    inserted = 0

    with SessionLocal() as s:
        s.execute(text("SET LOCAL app.tenant_id = :t"), {"t": tenant_id})

        while offset < total:
            res = coll.get(
                limit=BATCH,
                offset=offset,
                include=["documents", "metadatas", "embeddings"],
            )
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            embeds = res.get("embeddings") or []

            for i, (cid, txt, meta) in enumerate(zip(ids, docs, metas)):
                meta = meta or {}
                source = meta.get("source") or meta.get("file_path") or "unknown"
                if source not in by_source:
                    doc_id = uuid.uuid4()
                    s.execute(
                        text(
                            "INSERT INTO corpus_documents "
                            "(id, tenant_id, source_path, category, sha256, status) "
                            "VALUES (:id, :tid, :sp, :cat, :sh, 'ready') "
                            "ON CONFLICT DO NOTHING"
                        ),
                        {
                            "id": doc_id,
                            "tid": tenant_id,
                            "sp": source,
                            "cat": meta.get("category"),
                            "sh": _sha256(source),
                        },
                    )
                    by_source[source] = doc_id

                vec = embeds[i] if (embeds is not None and not args.reembed) else emb.embed_query(txt)

                s.execute(
                    text(
                        "INSERT INTO corpus_chunks "
                        "(id, document_id, tenant_id, chunk_index, text, page, embedding) "
                        "VALUES (gen_random_uuid(), :doc, :tid, :idx, :txt, :pg, :emb)"
                    ),
                    {
                        "doc": by_source[source],
                        "tid": tenant_id,
                        "idx": meta.get("chunk_index", 0),
                        "txt": txt,
                        "pg": meta.get("page"),
                        "emb": list(vec),
                    },
                )
                inserted += 1

            s.commit()
            offset += BATCH
            log.info(f"進捗: {min(offset, total)}/{total}")

    log.info(f"完了: docs={len(by_source)}, chunks={inserted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
