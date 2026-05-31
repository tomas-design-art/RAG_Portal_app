"""
rag_direct.py
=============
app.py が FastAPI を経由せずに rag_core を直接呼び出すためのラッパー。
USE_LOCAL_API = False のときにここの関数が呼ばれる。

戻り値は FastAPI のレスポンスモデルと同じ dict 型に合わせており、
app.py 側は API 経由 / 直接呼び出しで同一コードパスを利用できる。
"""

import logging
from typing import Any, Dict, List, Optional

from rag_core.config import (
    MODEL,
    SEARCH_MODE_ALL,
    ANSWER_TYPE_NORMAL,
    SEARCH_K_NORMAL, SEARCH_FETCH_K_NORMAL,
    SEARCH_K_DEEP, SEARCH_FETCH_K_DEEP,
)
from rag_core.ingest import load_all_documents
from rag_core.splitter import split_documents
from rag_core.embedder import (
    build_vectorstore,
    load_existing_vectorstore,
    incremental_update_vectorstore,
    get_db_meta,
    needs_rebuild,
)
from rag_core.retriever import (
    create_vector_retriever,
    create_normal_search_retriever,
    create_deep_search_retriever,
)
from rag_core.answerer import generate_answer, generate_answer_stream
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

logger = logging.getLogger("rag_direct")

# --------------------------------------------------
# プロセス内 DB 状態（FastAPI の _state と同等）
# --------------------------------------------------
_state: Dict[str, Any] = {
    "db": None,
    "retriever": None,
}


def _ensure_db():
    """DB が未ロードであれば既存 DB を読み込む。"""
    if _state["db"] is None:
        db = load_existing_vectorstore()
        if db is not None:
            _state["db"] = db
            _state["retriever"] = create_vector_retriever(db)


def _get_retriever_for_mode(mode: str):
    db = _state["db"]
    if mode in ("deep_search", "deep_inquiry"):
        return create_deep_search_retriever(db)
    return create_normal_search_retriever(db)


# --------------------------------------------------
# /health 相当
# --------------------------------------------------

def direct_health() -> Optional[Dict[str, Any]]:
    """DB ヘルス情報を返す。"""
    try:
        meta = get_db_meta()
        db_exists = bool(meta.get("corpus_fingerprint"))
        fp = meta.get("corpus_fingerprint", "")
        return {
            "status": "ok",
            "db_exists": db_exists,
            "fingerprint": fp[:12] if fp else None,
            "doc_count": meta.get("doc_count"),
            "updated_at": meta.get("updated_at"),
            "folder_path": meta.get("folder_path"),
            "needs_rebuild": needs_rebuild() if db_exists else True,
        }
    except Exception as e:
        logger.error(f"direct_health 失敗: {e}")
        return None


# --------------------------------------------------
# /manifest/status 相当
# --------------------------------------------------

def direct_manifest_status() -> Optional[Dict[str, Any]]:
    """マニフェスト差分ステータスを返す。"""
    try:
        summary = get_pending_summary()
        meta = get_db_meta()
        return {
            "db_exists": bool(meta.get("corpus_fingerprint")),
            "indexed_count": summary["indexed_count"],
            "new_count": summary["new_count"],
            "modified_count": summary["modified_count"],
            "deleted_count": summary["deleted_count"],
            "total_pending": summary["total_pending"],
            "last_updated": summary["last_updated"],
        }
    except Exception as e:
        logger.error(f"direct_manifest_status 失敗: {e}")
        return None


# --------------------------------------------------
# /ask 相当
# --------------------------------------------------

def direct_ask(
    question: str,
    mode: str = "inquiry",
    chat_history: List[Dict[str, str]] = None,
    search_mode: str = SEARCH_MODE_ALL,
    answer_type: str = ANSWER_TYPE_NORMAL,
) -> Optional[Dict[str, Any]]:
    """
    RAG 回答を直接生成して返す。
    戻り値は AskResponse と同等の dict。
    """
    if chat_history is None:
        chat_history = []

    try:
        _ensure_db()

        if _state["retriever"] is None:
            logger.error("ベクトルDBが未構築です。先にインデックスを構築してください。")
            return None

        # キャッシュチェック
        meta = get_db_meta()
        fp = meta.get("corpus_fingerprint", "")
        cached = get_cached_answer(
            question=question,
            search_mode=search_mode,
            answer_type=answer_type,
            db_generation_id=fp,
            model_name=MODEL,
        )
        if cached:
            return {
                "answer": cached["answer"],
                "sources": cached.get("sources", []),
                "status": "cached",
                "debug_info": {"mode": mode, "cached": True},
            }

        # LLM 会話履歴の変換
        from langchain_core.messages import HumanMessage, AIMessage
        lc_history = []
        for msg in chat_history:
            if msg.get("role") == "user":
                lc_history.append(HumanMessage(content=msg["content"]))
            else:
                lc_history.append(AIMessage(content=msg["content"]))

        retriever = _get_retriever_for_mode(mode)
        result = generate_answer(
            question=question,
            retriever=retriever,
            chat_history=lc_history,
            mode=mode,
            search_mode=search_mode,
        )

        # キャッシュ保存
        store_cached_answer(
            question=question,
            search_mode=search_mode,
            answer_type=answer_type,
            db_generation_id=fp,
            model_name=MODEL,
            answer_data=result,
        )

        is_deep = mode in ("deep_search", "deep_inquiry")
        debug_info = {
            "mode":           mode,
            "search_mode":    search_mode,
            "fetch_k":        SEARCH_FETCH_K_DEEP if is_deep else SEARCH_FETCH_K_NORMAL,
            "k":              SEARCH_K_DEEP       if is_deep else SEARCH_K_NORMAL,
            "retrieved_docs": result.get("retrieved_count", 0),
            "unique_sources": result.get("unique_sources", 0),
        }

        return {
            "answer":     result["answer"],
            "sources":    result["sources"],
            "status":     "success",
            "debug_info": debug_info,
        }

    except Exception as e:
        logger.error(f"direct_ask 失敗: {e}")
        return None


async def direct_ask_stream(
    question: str,
    mode: str = "inquiry",
    chat_history: List[Dict[str, str]] = None,
    search_mode: str = SEARCH_MODE_ALL,
):
    """
    真のLLMストリーミング版 direct_ask。

    Yields:
        ("token",   str)    — LLMトークン
        ("sources", list)   — 参照文書リスト
        ("done",    None)   — 終端
        ("error",   str)    — エラー
    """
    from langchain_core.messages import HumanMessage, AIMessage

    if chat_history is None:
        chat_history = []

    _ensure_db()

    if _state["retriever"] is None:
        yield ("error", "DB未構築。先にインデックスを構築してください。")
        return

    # キャッシュヒット時は一括送信（擬似ストリーミングなし）
    meta = get_db_meta()
    fp = meta.get("corpus_fingerprint", "")
    cached = get_cached_answer(
        question=question,
        search_mode=search_mode,
        answer_type=ANSWER_TYPE_NORMAL,
        db_generation_id=fp,
        model_name=MODEL,
    )
    if cached:
        yield ("token", cached["answer"])
        yield ("sources", cached.get("sources", []))
        yield ("done", None)
        return

    lc_history = []
    for msg in chat_history:
        if msg.get("role") == "user":
            lc_history.append(HumanMessage(content=msg["content"]))
        else:
            lc_history.append(AIMessage(content=msg["content"]))

    retriever = _get_retriever_for_mode(mode)
    full_answer_parts: List[str] = []
    sources: list = []

    async for kind, payload in generate_answer_stream(
        question=question,
        retriever=retriever,
        chat_history=lc_history,
        mode=mode,
        search_mode=search_mode,
    ):
        if kind == "token":
            full_answer_parts.append(payload)
        elif kind == "sources":
            sources = payload
        yield (kind, payload)

    # ストリーム完了後にキャッシュ保存
    if full_answer_parts:
        try:
            store_cached_answer(
                question=question,
                search_mode=search_mode,
                answer_type=ANSWER_TYPE_NORMAL,
                db_generation_id=fp,
                model_name=MODEL,
                answer_data={
                    "answer": "".join(full_answer_parts),
                    "sources": sources,
                },
            )
        except Exception as e:
            logger.warning(f"direct_ask_stream: キャッシュ保存失敗（無視）: {e}")


# --------------------------------------------------
# /ingest 相当
# --------------------------------------------------

def direct_ingest(full_rebuild: bool = False) -> Optional[Dict[str, Any]]:
    """
    文書の取り込みとベクトル DB 更新を直接実行する。
    戻り値は IngestResponse と同等の dict。
    """
    try:
        # 既存 Chroma コネクションをクローズ（WinError 32 対策）
        from rag_core.embedder import _close_chroma
        _close_chroma(_state.get("db"))
        _state["db"] = None
        _state["retriever"] = None

        db_exists = bool(get_db_meta().get("corpus_fingerprint"))

        # 全再構築
        if full_rebuild or not db_exists:
            logger.info("全再構築モード開始（direct）")
            docs = load_all_documents()
            chunks = split_documents(docs)
            db = build_vectorstore(chunks)
            _state["db"] = db
            _state["retriever"] = create_vector_retriever(db)
            clear_global_cache()
            rebuild_manifest_from_folder()
            meta = get_db_meta()
            return {
                "status": "success",
                "mode": "full",
                "doc_count": len(docs),
                "chunk_count": len(chunks),
                "added_files": len(chunks),
                "deleted_files": 0,
                "fingerprint": meta.get("corpus_fingerprint", "")[:12],
            }

        # 差分インデックス
        logger.info("差分インデックスモード開始（direct）")
        new_files, modified_files, deleted_files = diff_manifest()

        if not new_files and not modified_files and not deleted_files:
            logger.info("差分なし—インデックス更新不要（direct）")
            meta = get_db_meta()
            return {
                "status": "no_change",
                "mode": "incremental",
                "doc_count": meta.get("doc_count", 0),
                "chunk_count": 0,
                "added_files": 0,
                "deleted_files": 0,
                "fingerprint": meta.get("corpus_fingerprint", "")[:12],
            }

        db = load_existing_vectorstore()
        if db is None:
            raise RuntimeError("既存 DB のロードに失敗しました")

        result = incremental_update_vectorstore(
            db=db,
            new_files=new_files,
            modified_files=modified_files,
            deleted_files=deleted_files,
        )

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
        return {
            "status": "success",
            "mode": "incremental",
            "doc_count": meta.get("doc_count", 0),
            "chunk_count": result["added_chunks"],
            "added_files": result["added_docs"],
            "deleted_files": result["deleted"],
            "fingerprint": meta.get("corpus_fingerprint", "")[:12],
        }

    except Exception as e:
        logger.error(f"direct_ingest 失敗: {e}")
        return {
            "status": "error",
            "mode": "full" if full_rebuild else "incremental",
            "message": str(e),
        }


# --------------------------------------------------
# /reset 相当
# --------------------------------------------------

def direct_reset() -> Optional[Dict[str, Any]]:
    """
    DB 完全リセットを直接実行する。
    戻り値は ResetResponse と同等の dict。
    """
    try:
        from rag_core.embedder import _close_chroma
        _close_chroma(_state.get("db"))
        _state["db"] = None
        _state["retriever"] = None

        report = full_reset()
        return {"status": "success", "report": report}

    except Exception as e:
        logger.error(f"direct_reset 失敗: {e}")
        return {
            "status": "error",
            "message": str(e),
        }
