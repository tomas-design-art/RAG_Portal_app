"""
rag_core/reset_manager.py
=========================
安全なリセット機能。
SAFETY.md を厳守: 削除対象は ./data/vectorstore, ./cache, ./tmp のみ。
SPEC §10.4 に準拠。
"""

import logging
import shutil
from pathlib import Path

from rag_core.config import (
    VECTORSTORE_DIR,
    DB_ACTIVE_DIR,
    DB_BUILDING_DIR,
    DB_META_FILE,
    MANIFEST_FILE,
    CACHE_DIR,
    TMP_DIR,
    PROJECT_ROOT,
)

logger = logging.getLogger("rag_core.reset_manager")

# --------------------------------------------------
# SAFETY.md で許可された削除対象のみ
# --------------------------------------------------
_ALLOWED_DELETE_DIRS = {
    VECTORSTORE_DIR,   # ./data/vectorstore
    CACHE_DIR,         # ./cache
    TMP_DIR,           # ./tmp
}


def _is_safe_path(path: Path) -> bool:
    """
    削除対象がプロジェクトルート内かつ許可ディレクトリ配下であることを確認する。
    SAFETY.md §1, §2 に準拠。
    """
    resolved = path.resolve()
    project_root = PROJECT_ROOT.resolve()

    # プロジェクト外は絶対禁止
    if not str(resolved).startswith(str(project_root)):
        logger.error(f"SAFETY違反: プロジェクト外パスへの削除試行: {resolved}")
        return False

    # 許可ディレクトリ配下であること
    for allowed in _ALLOWED_DELETE_DIRS:
        allowed_resolved = allowed.resolve()
        if resolved == allowed_resolved or str(resolved).startswith(str(allowed_resolved)):
            return True

    logger.error(f"SAFETY違反: 許可されていないパスへの削除試行: {resolved}")
    return False


def full_reset() -> dict:
    """
    DB完全リセット（SPEC §10.4）。

    実行内容:
      1. .db_all/ 削除
      2. .db_all_building/ 削除
      3. .db_meta.json 削除
      4. グローバルキャッシュ削除

    Returns:
        dict: リセット結果レポート
    """
    report = {"deleted": [], "skipped": [], "errors": []}

    targets = [
        ("DB (active)", DB_ACTIVE_DIR),
        ("DB (building)", DB_BUILDING_DIR),
        ("DB meta", DB_META_FILE),
        ("Manifest", MANIFEST_FILE),
        ("Global cache", CACHE_DIR),
        ("Temp files", TMP_DIR),
    ]

    for label, target_path in targets:
        if not target_path.exists():
            report["skipped"].append(f"{label}: 存在しない")
            continue

        if not _is_safe_path(target_path):
            report["errors"].append(f"{label}: SAFETY違反のためスキップ ({target_path})")
            continue

        try:
            if target_path.is_dir():
                shutil.rmtree(str(target_path))
            else:
                target_path.unlink()
            report["deleted"].append(f"{label}: {target_path}")
            logger.info(f"リセット削除完了: {label} ({target_path})")
        except Exception as e:
            report["errors"].append(f"{label}: 削除失敗 - {e}")
            logger.error(f"リセット削除失敗: {label} ({target_path}): {e}")

    logger.info(f"リセット完了: {report}")
    return report
