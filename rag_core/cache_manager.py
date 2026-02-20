"""
rag_core/cache_manager.py
=========================
グローバルキャッシュ / セッションキャッシュの管理。
SPEC §11 に準拠。
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from rag_core.config import CACHE_DIR

logger = logging.getLogger("rag_core.cache_manager")


# --------------------------------------------------
# グローバルキャッシュ（ファイルベース、SPEC §11.2）
# --------------------------------------------------

def _build_cache_key(
    question: str,
    search_mode: str,
    answer_type: str,
    db_generation_id: str,
    model_name: str,
    temp_upload_hash: str = "",
) -> str:
    """キャッシュキーを生成する（SPEC §11.2 の要件を全て含む）。"""
    normalized_q = question.strip().lower()
    raw = "|".join([
        normalized_q,
        search_mode,
        answer_type,
        db_generation_id,
        model_name,
        temp_upload_hash,
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_answer(
    question: str,
    search_mode: str,
    answer_type: str,
    db_generation_id: str,
    model_name: str,
    temp_upload_hash: str = "",
) -> Optional[Dict[str, Any]]:
    """キャッシュから回答を取得する。なければ None。"""
    key = _build_cache_key(
        question, search_mode, answer_type,
        db_generation_id, model_name, temp_upload_hash,
    )
    cache_file = CACHE_DIR / f"{key}.json"
    if not cache_file.exists():
        return None
    try:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"キャッシュ読み込み失敗: {e}")
        return None


def store_cached_answer(
    question: str,
    search_mode: str,
    answer_type: str,
    db_generation_id: str,
    model_name: str,
    answer_data: Dict[str, Any],
    temp_upload_hash: str = "",
) -> None:
    """回答をキャッシュに保存する。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _build_cache_key(
        question, search_mode, answer_type,
        db_generation_id, model_name, temp_upload_hash,
    )
    cache_file = CACHE_DIR / f"{key}.json"
    try:
        # context は Document オブジェクトなのでシリアライズ用に変換
        serializable = {
            "answer": answer_data.get("answer", ""),
            "sources": answer_data.get("sources", []),
        }
        cache_file.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning(f"キャッシュ保存失敗: {e}")


def clear_global_cache() -> None:
    """グローバルキャッシュを全削除する（SAFETY.md: ./cache は削除許可対象）。"""
    if CACHE_DIR.exists():
        import shutil
        shutil.rmtree(str(CACHE_DIR))
        logger.info("グローバルキャッシュを削除しました。")
