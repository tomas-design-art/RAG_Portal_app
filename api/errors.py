"""
api/errors.py
=============
統一エラー応答 {code, message, request_id} のためのハンドラ群。
"""
from __future__ import annotations

import logging

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.logging_config import request_id_var

logger = logging.getLogger("api.errors")


def _payload(code: str, message: str) -> dict:
    return {"code": code, "message": message, "request_id": request_id_var.get()}


async def http_exception_handler(request: Request, exc: HTTPException):
    # detail が dict なら code/message を尊重
    code = "http_error"
    message = str(exc.detail)
    if isinstance(exc.detail, dict):
        code = exc.detail.get("code", code)
        message = exc.detail.get("message", message)
    return JSONResponse(_payload(code, message), status_code=exc.status_code)


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        {**_payload("validation_error", "Invalid request"), "errors": exc.errors()},
        status_code=422,
    )


async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled", extra={"path": request.url.path})
    return JSONResponse(_payload("internal_error", "Internal Server Error"), status_code=500)
