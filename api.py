"""
api.py
======
FastAPI API層。
SPEC §2 に準拠: POST /ask, POST /ingest, POST /reset, GET /health
UI から分離された RAG エンドポイントを提供する。
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_core.config import (
    MODEL,
    SEARCH_MODE_ALL,
    ANSWER_TYPE_NORMAL,
    SS_PREFIX,
)
from rag_core.ingest import load_all_documents
from rag_core.splitter import split_documents
from rag_core.embedder import (
    build_vectorstore,
    load_existing_vectorstore,
    incremental_update_vectorstore,
    needs_rebuild,
    get_db_meta,
    compute_corpus_fingerprint,
)
from rag_core.retriever import (
    create_vector_retriever,
    create_normal_search_retriever,
    create_deep_search_retriever,
)
from rag_core.answerer import generate_answer
from rag_core.cache_manager import (
    get_cached_answer,
    store_cached_answer,
    clear_global_cache,
)
from rag_core.reset_manager import full_reset
from rag_core.manifest import (
    diff_manifest,
    get_pending_summary,
    mark_file_indexed,
    remove_file_from_manifest,
    rebuild_manifest_from_folder,
    load_manifest,
    save_manifest,
)

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="検索ん (SearchRAG) API",
    description="社内文書RAG検索API",
    version="1.0.0",
)

# --------------------------------------------------
# グローバル状態（API サーバー内で保持）
# --------------------------------------------------
_state: Dict[str, Any] = {
    "db": None,
    "retriever": None,
    "all_docs": None,       # BM25用
    "split_docs": None,     # チャンク済み
}


def _ensure_db():
    """DBが読み込まれていなければ既存DBをロードする。"""
    if _state["db"] is None:
        db = load_existing_vectorstore()
        if db is not None:
            _state["db"] = db
            _state["retriever"] = create_vector_retriever(db)


def _get_retriever_for_mode(mode: str):
    """
    検索モードに応じたリトリーバーを返す。

    - search / inquiry : 通常検索（k=6, fetch_k=20, similarity）
    - deep_search / deep_inquiry: 深掘り検索（k=15, fetch_k=60, MMR）
    """
    db = _state["db"]
    if mode in ("deep_search", "deep_inquiry"):
        return create_deep_search_retriever(db)
    else:
        return create_normal_search_retriever(db)


# --------------------------------------------------
# リクエスト / レスポンスモデル
# --------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(..., description="ユーザーの質問")
    mode: str = Field(default="inquiry", description="search または inquiry")
    search_mode: str = Field(default=SEARCH_MODE_ALL, description="検索モード")
    answer_type: str = Field(default=ANSWER_TYPE_NORMAL, description="回答タイプ")
    chat_history: List[Dict[str, str]] = Field(default_factory=list, description="会話履歴")


class IngestRequest(BaseModel):
    full_rebuild: bool = Field(
        default=False,
        description="True のとき全再構築（差分ではなくフルビルド）"
    )


class AskResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    status: str = "success"
    debug_info: Dict[str, Any] = Field(default_factory=dict, description="開発者用デバッグ情報")


class IngestResponse(BaseModel):
    status: str
    mode: str = "incremental"          # "incremental" or "full"
    doc_count: int = 0
    chunk_count: int = 0
    added_files: int = 0
    deleted_files: int = 0
    fingerprint: str = ""


class ManifestStatusResponse(BaseModel):
    db_exists: bool
    indexed_count: int
    new_count: int
    modified_count: int
    deleted_count: int
    total_pending: int
    last_updated: Optional[str] = None


class ResetResponse(BaseModel):
    status: str
    report: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    db_exists: bool
    fingerprint: Optional[str] = None
    doc_count: Optional[int] = None
    updated_at: Optional[str] = None
    folder_path: Optional[str] = None
    needs_rebuild: bool = False


# --------------------------------------------------
# Endpoints
# --------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    """ヘルスチェック + DB状態表示（SPEC §10.5）。"""
    meta = get_db_meta()
    db_exists = meta.get("corpus_fingerprint") is not None

    return HealthResponse(
        status="ok",
        db_exists=db_exists,
        fingerprint=meta.get("corpus_fingerprint", "")[:12] if meta.get("corpus_fingerprint") else None,
        doc_count=meta.get("doc_count"),
        updated_at=meta.get("updated_at"),
        folder_path=meta.get("folder_path"),
        needs_rebuild=needs_rebuild() if db_exists else True,
    )


@app.get("/manifest/status", response_model=ManifestStatusResponse)
def manifest_status():
    """差分ステータスを返す（管理画面用）。"""
    summary = get_pending_summary()
    meta = get_db_meta()
    return ManifestStatusResponse(
        db_exists=meta.get("corpus_fingerprint") is not None,
        indexed_count=summary["indexed_count"],
        new_count=summary["new_count"],
        modified_count=summary["modified_count"],
        deleted_count=summary["deleted_count"],
        total_pending=summary["total_pending"],
        last_updated=summary["last_updated"],
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest = None):
    """
    文書の取り込み + ベクトルDB更新。

    - full_rebuild=False (デフォルト): 差分インデックス（新規/変更/削除ファイルのみ）。
      DBが未構築の場合は自動的に全再構築となる。
    - full_rebuild=True : 全再構築（全文書を読み直してDBを作り直す）。
    """
    if req is None:
        req = IngestRequest()
    try:
        # 0. 既存DBコネクションを明示クローズ（WinError 32 / tenant キャッシュ対策）
        from rag_core.embedder import _close_chroma
        _close_chroma(_state.get("db"))
        _state["db"] = None
        _state["retriever"] = None

        db_exists = get_db_meta().get("corpus_fingerprint") is not None

        # 1a. 全再構築: DBがない or full_rebuild=True
        if req.full_rebuild or not db_exists:
            logger.info("全再構築モード開始")
            docs = load_all_documents()
            chunks = split_documents(docs)
            db = build_vectorstore(chunks)
            _state["db"] = db
            _state["retriever"] = create_vector_retriever(db)
            _state["all_docs"] = chunks
            _state["split_docs"] = chunks
            clear_global_cache()
            # manifest をフォルダ全体で再構築
            rebuild_manifest_from_folder()
            meta = get_db_meta()
            return IngestResponse(
                status="success",
                mode="full",
                doc_count=len(docs),
                chunk_count=len(chunks),
                added_files=len(chunks),
                deleted_files=0,
                fingerprint=meta.get("corpus_fingerprint", "")[:12],
            )

        # 1b. 差分インデックス
        logger.info("差分インデックスモード開始")
        new_files, modified_files, deleted_files = diff_manifest()

        if not new_files and not modified_files and not deleted_files:
            logger.info("差分なし—インデックス更新不要")
            meta = get_db_meta()
            return IngestResponse(
                status="no_change",
                mode="incremental",
                doc_count=meta.get("doc_count", 0),
                chunk_count=0,
                added_files=0,
                deleted_files=0,
                fingerprint=meta.get("corpus_fingerprint", "")[:12],
            )

        logger.info(
            f"差分: 新規={len(new_files)}, 変更={len(modified_files)}, 削除={len(deleted_files)}"
        )

        # 差分更新のため DB を再ロード
        db = load_existing_vectorstore()
        if db is None:
            raise RuntimeError("既存DBのロードに失敗しました")

        result = incremental_update_vectorstore(
            db=db,
            new_files=new_files,
            modified_files=modified_files,
            deleted_files=deleted_files,
        )

        # manifest を更新
        manifest = load_manifest()
        for path in new_files + modified_files:
            mark_file_indexed(manifest, path)
        for path in deleted_files:
            remove_file_from_manifest(manifest, path)
        save_manifest(manifest)

        _state["db"] = db
        _state["retriever"] = create_vector_retriever(db)
        clear_global_cache()

        meta = get_db_meta()
        return IngestResponse(
            status="success",
            mode="incremental",
            doc_count=meta.get("doc_count", 0),
            chunk_count=result["added_chunks"],
            added_files=result["added_docs"],
            deleted_files=result["deleted"],
            fingerprint=meta.get("corpus_fingerprint", "")[:12],
        )
    except Exception as e:
        logger.error(f"Ingest失敗: {e}")
        raise HTTPException(status_code=500, detail=f"Ingest failed: {str(e)}")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    RAG回答生成。
    SPEC §6 根拠提示必須。
    """
    _ensure_db()

    if _state["retriever"] is None:
        raise HTTPException(
            status_code=503,
            detail="ベクトルDBが未構築です。先に /ingest を実行してください。",
        )

    # キャッシュチェック
    meta = get_db_meta()
    fp = meta.get("corpus_fingerprint", "")
    cached = get_cached_answer(
        question=req.question,
        search_mode=req.search_mode,
        answer_type=req.answer_type,
        db_generation_id=fp,
        model_name=MODEL,
    )
    if cached:
        return AskResponse(
            answer=cached["answer"],
            sources=cached.get("sources", []),
            status="cached",
            debug_info={"mode": req.mode, "cached": True},
        )

    # LLM会話履歴の変換
    from langchain_core.messages import HumanMessage, AIMessage
    lc_history = []
    for msg in req.chat_history:
        if msg.get("role") == "user":
            lc_history.append(HumanMessage(content=msg["content"]))
        else:
            lc_history.append(AIMessage(content=msg["content"]))

    # モードに応じたリトリーバーを選択
    # deep_search/deep_inquiry は MMR (fetch_k=60→k=15) を使用
    retriever = _get_retriever_for_mode(req.mode)

    # 回答生成
    result = generate_answer(
        question=req.question,
        retriever=retriever,
        chat_history=lc_history,
        mode=req.mode,
        search_mode=req.search_mode,
    )

    # キャッシュ保存
    store_cached_answer(
        question=req.question,
        search_mode=req.search_mode,
        answer_type=req.answer_type,
        db_generation_id=fp,
        model_name=MODEL,
        answer_data=result,
    )

    # 開発者デバッグ情報（fetch_k / k はモードに応じて設定値を返す）
    from rag_core.config import (
        SEARCH_K_NORMAL, SEARCH_FETCH_K_NORMAL,
        SEARCH_K_DEEP, SEARCH_FETCH_K_DEEP,
    )
    is_deep = req.mode in ("deep_search", "deep_inquiry")
    debug_info = {
        "mode":            req.mode,
        "search_mode":     req.search_mode,
        "fetch_k":         SEARCH_FETCH_K_DEEP if is_deep else SEARCH_FETCH_K_NORMAL,
        "k":               SEARCH_K_DEEP       if is_deep else SEARCH_K_NORMAL,
        "retrieved_docs":  result.get("retrieved_count", 0),
        "unique_sources":  result.get("unique_sources", 0),
    }

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        status="success",
        debug_info=debug_info,
    )


@app.post("/reset", response_model=ResetResponse)
def reset():
    """
    DB完全リセット（SPEC §10.4）。
    SAFETY.md 許可範囲のみ削除。
    """
    # サーバー内状態クリア前に Chroma コネクションを明示クローズ
    # (これをしないと WinError 32 で .db_all の削除が失敗する)
    from rag_core.embedder import _close_chroma
    _close_chroma(_state.get("db"))
    _state["db"] = None
    _state["retriever"] = None
    _state["all_docs"] = None
    _state["split_docs"] = None

    report = full_reset()
    return ResetResponse(status="success", report=report)
