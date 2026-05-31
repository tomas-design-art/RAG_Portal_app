"""
api/routers/search_router.py — 検索RAG API エンドポイント
=========================================================
既存の rag_direct.py / rag_core/ を活用した RESTful エンドポイント。

エンドポイント:
  POST /api/search/ingest  — ドキュメント取り込み (差分/全再構築)
  POST /api/search/query   — RAG検索 + 回答生成
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sse_starlette.sse import EventSourceResponse

from api.auth import require_api_key
from api.schemas import (
    DebugInfo,
    IngestRequest,
    IngestResponse,
    SearchQueryRequest,
    SearchQueryResponse,
    SourceInfo,
)

logger = logging.getLogger("search_api")
router = APIRouter(dependencies=[Depends(require_api_key)])


# ---------------------------------------------------------------------------
# POST /api/search/ingest
# ---------------------------------------------------------------------------
@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    req: Optional[IngestRequest] = None,
    files: Optional[List[UploadFile]] = File(None),
):
    """ドキュメントをインデックスに取り込む。

    2つの使い方:
      1. ファイルアップロード — files パラメータでドキュメントを送信。
         サーバー側の RAG_TOP_FOLDER_PATH に保存後、差分インデックスを実行。
      2. フォルダスキャン — ファイルなしで呼び出す。
         RAG_TOP_FOLDER_PATH を再スキャンし、差分 (or 全再構築) を実行。
    """
    from rag_core.config import RAG_TOP_FOLDER_PATH
    from rag_direct import direct_ingest

    full_rebuild = req.full_rebuild if req else False

    # --- ファイルアップロード: RAG フォルダへ保存 ---
    if files:
        saved_count = 0
        for f in files:
            if not f.filename:
                continue
            dest = os.path.join(RAG_TOP_FOLDER_PATH, f.filename)
            try:
                content = await f.read()
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as fout:
                    fout.write(content)
                saved_count += 1
            except Exception as e:
                logger.warning(f"ファイル保存失敗 ({f.filename}): {e}")
        logger.info(f"{saved_count}件のファイルを {RAG_TOP_FOLDER_PATH} に保存")

    # --- インデックス実行 ---
    result = direct_ingest(full_rebuild=full_rebuild)
    if result is None:
        raise HTTPException(status_code=500, detail="インデックス処理に失敗しました")

    return IngestResponse(
        status=result.get("status", "error"),
        mode=result.get("mode", "incremental"),
        doc_count=result.get("doc_count", 0),
        chunk_count=result.get("chunk_count", 0),
        added_files=result.get("added_files", 0),
        deleted_files=result.get("deleted_files", 0),
        fingerprint=result.get("fingerprint", ""),
        message=result.get("message"),
    )


# ---------------------------------------------------------------------------
# POST /api/search/query
# ---------------------------------------------------------------------------
@router.post("/query", response_model=SearchQueryResponse)
async def search_query(req: SearchQueryRequest):
    """RAG検索を実行し、回答テキストと根拠ソースを返却する。

    パイプライン:
      1. ベクトルDB ロード (lazy)
      2. ハイブリッド検索 (ベクトル + BM25)
      3. LLM 回答生成
      4. キャッシュ管理
    """
    from rag_direct import direct_ask

    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="質問を入力してください")

    result = direct_ask(
        question=req.question.strip(),
        mode=req.mode,
        chat_history=req.chat_history,
        search_mode=req.search_mode,
    )

    if result is None:
        return SearchQueryResponse(
            answer="",
            sources=[],
            status="error",
            error="ベクトルDBが未構築です。先に /api/search/ingest を実行してください。",
        )

    sources = [
        SourceInfo(
            document=s.get("document", ""),
            page=s.get("page"),
            quote=s.get("quote", ""),
            context_text=s.get("context_text", ""),
        )
        for s in result.get("sources", [])
    ]

    di = result.get("debug_info") or {}
    debug_info = DebugInfo(
        mode=di.get("mode", ""),
        search_mode=di.get("search_mode", ""),
        fetch_k=di.get("fetch_k", 0),
        k=di.get("k", 0),
        retrieved_docs=di.get("retrieved_docs", 0),
        unique_sources=di.get("unique_sources", 0),
        cached=di.get("cached", False),
    )

    return SearchQueryResponse(
        answer=result.get("answer", ""),
        sources=sources,
        status=result.get("status", "success"),
        debug_info=debug_info,
    )


# ---------------------------------------------------------------------------
# POST /api/search/query/stream  — Server-Sent Events
# ---------------------------------------------------------------------------
@router.post("/query/stream")
async def search_query_stream(req: SearchQueryRequest):
    """SSE で回答を逐次配信する。

    ChatOpenAI の astream() を使った真のトークンストリーミング。
    イベント種別:
      - event: token, data: <部分文字列>
      - event: sources, data: JSON
      - event: done, data: {}
    """
    from rag_direct import direct_ask_stream
    import json

    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail={
            "code": "bad_request", "message": "質問を入力してください"
        })

    async def event_gen():
        try:
            async for kind, payload in direct_ask_stream(
                question=req.question.strip(),
                mode=req.mode,
                chat_history=req.chat_history,
                search_mode=req.search_mode,
            ):
                if kind == "token":
                    yield {"event": "token", "data": payload}
                elif kind == "sources":
                    yield {"event": "sources", "data": json.dumps(payload, ensure_ascii=False)}
                elif kind == "done":
                    yield {"event": "done", "data": "{}"}
                elif kind == "error":
                    yield {"event": "error", "data": payload}
        except Exception as e:
            logger.exception("search stream failed")
            yield {"event": "error", "data": str(e)}

    return EventSourceResponse(event_gen())
