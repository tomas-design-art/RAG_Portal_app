"""
api/middleware.py
=================
リクエストID 付与・構造化アクセスログ・例外→統一エラー応答ミドルウェア。
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from api.logging_config import request_id_var

logger = logging.getLogger("api.middleware")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """X-Request-ID を発行/伝播し、構造化アクセスログを残す。"""

    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "unhandled_exception",
                extra={"path": request.url.path, "method": request.method},
            )
            payload = {
                "code": "internal_error",
                "message": "Internal Server Error",
                "request_id": rid,
            }
            response = JSONResponse(payload, status_code=500)
        finally:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            logger.info(
                "access",
                extra={
                    "path": request.url.path,
                    "method": request.method,
                    "elapsed_ms": elapsed_ms,
                    "status": getattr(locals().get("response", None), "status_code", 0),
                },
            )
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        return response
