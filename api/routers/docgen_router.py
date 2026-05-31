"""
api/routers/docgen_router.py — 文書生成 API エンドポイント
==========================================================
既存の document.py の純粋ロジック関数を活用した RESTful エンドポイント。

エンドポイント:
  POST /api/docgen/generate — 文書生成 (6モード対応)
  POST /api/docgen/extract  — アップロードファイルからテキスト抽出
"""
from __future__ import annotations

import logging
import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from api.auth import require_api_key
from api.schemas import (
    DocgenRequest,
    DocgenResponse,
    DocgenStats,
)

logger = logging.getLogger("docgen_api")
router = APIRouter(dependencies=[Depends(require_api_key)])

# 有効なモード一覧
_VALID_MODES = {"要約", "生成", "校正", "変換", "抽出", "ブラッシュアップ"}


# ---------------------------------------------------------------------------
# POST /api/docgen/generate
# ---------------------------------------------------------------------------
@router.post("/generate", response_model=DocgenResponse)
async def generate_document(req: DocgenRequest):
    """文書を生成・要約・校正・変換・抽出・ブラッシュアップする。

    パイプライン:
      1. 入力バリデーション
      2. モード別 LLM 実行
      3. 出力後処理 (品質チェック)
    """
    from document import (
        _run_summary,
        _run_generate,
        _run_proofread,
        _run_transform,
        _run_extract,
        _run_brushup,
        _validate_input,
        _postprocess_output,
    )

    # --- モード検証 ---
    if req.mode not in _VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"無効なモードです: {req.mode}。有効: {', '.join(sorted(_VALID_MODES))}",
        )

    # --- 入力バリデーション ---
    validation_warnings = _validate_input(req.text)
    if "__EMPTY__" in validation_warnings:
        raise HTTPException(status_code=400, detail="入力テキストが空です")

    warnings = [w for w in validation_warnings if w != "__EMPTY__"]

    # --- モード別実行 ---
    start_time = time.time()
    try:
        output = _dispatch_mode(
            req,
            _run_summary=_run_summary,
            _run_generate=_run_generate,
            _run_proofread=_run_proofread,
            _run_transform=_run_transform,
            _run_extract=_run_extract,
            _run_brushup=_run_brushup,
        )
    except Exception as e:
        logger.error(f"文書生成失敗 (mode={req.mode}): {e}")
        return DocgenResponse(
            status="error",
            error=f"文書生成に失敗しました: {e}",
            warnings=warnings,
        )
    elapsed = time.time() - start_time

    # --- 出力後処理 ---
    output, post_warnings = _postprocess_output(output, req.mode)
    warnings.extend(post_warnings)

    stats = DocgenStats(
        input_chars=len(req.text),
        output_chars=len(output),
        elapsed_sec=round(elapsed, 2),
    )

    return DocgenResponse(
        status="success",
        output=output,
        warnings=warnings,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------
def _dispatch_mode(req: DocgenRequest, **runners) -> str:
    """モードに応じて適切な実行関数を呼び出す。"""
    mode = req.mode

    if mode == "要約":
        return runners["_run_summary"](req.text)

    if mode == "生成":
        return runners["_run_generate"](
            req.text,
            req.template or "議事録",
            req.requirements or "",
        )

    if mode == "校正":
        return runners["_run_proofread"](
            req.text,
            req.focus or "誤字脱字",
            req.tone or "です・ます",
        )

    if mode == "変換":
        return runners["_run_transform"](
            req.text,
            req.transform_type or "箇条書き→文章",
            req.extra or "",
        )

    if mode == "抽出":
        return runners["_run_extract"](
            req.text,
            req.target or "ToDo",
            req.custom or "",
        )

    if mode == "ブラッシュアップ":
        return runners["_run_brushup"](
            req.text,
            req.instruction or "",
            req.walltalk_messages or [],
        )

    raise ValueError(f"未対応モード: {mode}")


# ---------------------------------------------------------------------------
# POST /api/docgen/extract — ファイル → テキスト抽出
# ---------------------------------------------------------------------------
class _UploadShim:
    """document._extract_text_from_file が期待する Streamlit UploadedFile 互換 shim。"""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


@router.post("/extract")
async def extract_from_files(files: List[UploadFile] = File(...)):
    """添付ファイル群からテキストを抽出して返す。

    対応形式: txt / md / csv / tsv / pdf / docx / xlsx / xls
    """
    from document import _extract_text_from_file, _UPLOAD_TYPES

    if not files:
        raise HTTPException(status_code=400, detail="ファイルが添付されていません")

    results = []
    parts: list[str] = []
    total_chars = 0

    for f in files:
        name = (f.filename or "uploaded").lower()
        ext = name.rsplit(".", 1)[-1] if "." in name else ""
        if ext not in _UPLOAD_TYPES:
            results.append({
                "name": f.filename,
                "ok": False,
                "error": f"未対応の拡張子: .{ext}",
                "chars": 0,
            })
            continue
        try:
            raw = await f.read()
            text = _extract_text_from_file(_UploadShim(f.filename or "uploaded", raw))
            if not text.strip():
                results.append({
                    "name": f.filename,
                    "ok": False,
                    "error": "テキストを抽出できませんでした",
                    "chars": 0,
                })
                continue
            parts.append(f"【資料: {f.filename}】\n{text}")
            total_chars += len(text)
            results.append({
                "name": f.filename,
                "ok": True,
                "chars": len(text),
            })
        except Exception as e:
            logger.error(f"extract 失敗 ({f.filename}): {e}")
            results.append({
                "name": f.filename,
                "ok": False,
                "error": str(e),
                "chars": 0,
            })

    combined_text = "\n\n".join(parts)

    return {
        "status": "ok" if any(r["ok"] for r in results) else "error",
        "files": results,
        "combined_text": combined_text,
        "total_chars": total_chars,
    }
