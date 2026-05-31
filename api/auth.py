"""
api/auth.py
===========
シンプルなAPIキー認証（将来のOIDC差し替えを前提に Dependency 化）。

環境変数:
  PORTAL_API_KEYS  カンマ区切りで複数キーを許可。
                   APP_ENV=production の場合は必須（未設定なら起動時エラー）。
                   APP_ENV=development/staging の場合は未設定なら認証スキップ（開発用）。
  APP_ENV          production | staging | development（デフォルト: development）
ヘッダ:
  X-API-Key       検証対象。
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import Header, HTTPException, status

logger = logging.getLogger("api.auth")


def _allowed_keys() -> set[str]:
    raw = os.getenv("PORTAL_API_KEYS", "").strip()
    if not raw:
        return set()
    return {k.strip() for k in raw.split(",") if k.strip()}


def check_auth_config_at_startup() -> None:
    """起動時に認証設定を検証する。本番環境で未設定なら RuntimeError を送出。
    api/main.py の lifespan から呼ぶこと。
    """
    portal_keys = os.getenv("PORTAL_API_KEYS", "").strip()
    app_env = os.getenv("APP_ENV", "development").lower()
    if not portal_keys:
        if app_env == "production":
            raise RuntimeError(
                "起動失敗: PORTAL_API_KEYS が未設定です。"
                " 本番環境では最低1つのAPIキーを設定してください。"
                " (APP_ENV=production)"
            )
        logger.warning(
            "PORTAL_API_KEYS が未設定のため認証スキップ（開発モード）。"
            " 本番デプロイ前に設定してください。 (APP_ENV=%s)",
            app_env,
        )


async def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> str:
    """API キーがあれば検証、なければ "anonymous"（dev モード）を返す。

    本番（APP_ENV=production）では PORTAL_API_KEYS が起動時に必須化されるため、
    ここでは allowed が空 = dev/stagingのみとして扱う。
    """
    allowed = _allowed_keys()
    if not allowed:
        return "anonymous"
    if not x_api_key or x_api_key not in allowed:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "unauthorized", "message": "Invalid or missing API key"},
        )
    return x_api_key
