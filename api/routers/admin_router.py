"""
api/routers/admin_router.py — 管理者向けエンドポイント
====================================================
Streamlit 版「DB管理」タブの機能をAPI化したもの。

エンドポイント:
  GET  /api/admin/health           — DB世代/件数/最終更新
  GET  /api/admin/manifest         — 差分ステータス (新規/変更/削除件数)
  POST /api/admin/reset            — DB全削除（dangerous）
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from api.auth import require_api_key

logger = logging.getLogger("admin_api")
router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/health")
async def admin_health():
    """DB ヘルス情報（世代ID/件数/最終更新/対象フォルダ）。"""
    from rag_direct import direct_health

    info = direct_health()
    if info is None:
        return {"status": "error", "db_exists": False}
    return info


@router.get("/manifest")
async def admin_manifest():
    """マニフェスト差分ステータス（新規/変更/削除）。"""
    from rag_direct import direct_manifest_status

    info = direct_manifest_status()
    if info is None:
        raise HTTPException(status_code=500, detail="manifest status failed")
    return info


@router.post("/reset")
async def admin_reset():
    """DB全削除。Streamlit版の「🗑️ DBリセット」相当。破壊的操作。"""
    from rag_direct import direct_reset

    report = direct_reset()
    if report is None:
        raise HTTPException(status_code=500, detail="reset failed")
    return report
