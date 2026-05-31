"""
api/main.py — FastAPI アプリケーション エントリポイント
=====================================================
脱 Streamlit のための REST API バックエンド。

起動コマンド:
    uvicorn api.main:app --reload --port 8000

既存の Streamlit UI (app.py / analysis.py / document.py) は変更せず並行稼働を維持する。
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from api.routers.analysis_router import router as analysis_router
from api.routers.search_router import router as search_router
from api.routers.docgen_router import router as docgen_router
from api.routers.admin_router import router as admin_router

from api.logging_config import setup_logging
from api.middleware import RequestContextMiddleware
from api.errors import (
    http_exception_handler,
    validation_exception_handler,
    unhandled_exception_handler,
)

setup_logging()
_startup_logger = logging.getLogger("api.startup")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- 起動時チェック（本番環境でAPIキー未設定なら RuntimeError で起動中断）---
    from api.auth import check_auth_config_at_startup
    check_auth_config_at_startup()
    yield  # アプリ稼働中
    # --- シャットダウン時処理（必要なら追記）---

app = FastAPI(
    title="DX支援AIポータル API",
    description=(
        "社内向けAIポータル — RESTful バックエンド\n\n"
        "3つの機能:\n"
        "- **検索ん (Search RAG)**: 社内文書のRAG検索\n"
        "- **なんでも解析さん (Analysis)**: データ分析\n"
        "- **文書作成ちゃん (DocGen)**: 文書の要約・生成・校正"
    ),
    version="0.3.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)

# ---------------------------------------------------------------------------
# 例外ハンドラ（統一エラー応答）
# ---------------------------------------------------------------------------
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)

# ---------------------------------------------------------------------------
# ルーター登録
# ---------------------------------------------------------------------------
app.include_router(analysis_router, prefix="/api/analysis", tags=["analysis"])
app.include_router(search_router, prefix="/api/search", tags=["search"])
app.include_router(docgen_router, prefix="/api/docgen", tags=["docgen"])
app.include_router(admin_router, prefix="/api/admin", tags=["admin"])

# 任意: OpenTelemetry (OTEL_ENABLED=true で有効化)
try:
    from api.otel import setup_otel
    setup_otel(app)
except Exception:
    pass


# ---------------------------------------------------------------------------
# ヘルスチェック
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """軽量な準備完了チェック（DB存在確認）。"""
    from rag_core.config import DB_ACTIVE_DIR
    return {
        "status": "ok",
        "vectorstore_ready": DB_ACTIVE_DIR.exists(),
    }

