"""
rag_core/manifest.py
====================
ファイルベースの差分管理モジュール。

manifest.json で各ファイルの取り込み状態を追跡し、
「新規 / 変更 / 削除」されたファイルだけを差分インデックスする。

manifest.json スキーマ:
{
  "files": {
    "/abs/path/to/file.pdf": {
      "mtime": 1740000000.0,
      "size": 123456,
      "last_indexed_at": "2026-02-20T12:00:00+00:00"
    },
    ...
  },
  "updated_at": "2026-02-20T12:00:00+00:00"
}
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rag_core.config import (
    MANIFEST_FILE,
    VECTORSTORE_DIR,
    RAG_TOP_FOLDER_PATH,
    SUPPORTED_EXTENSIONS,
)

logger = logging.getLogger("rag_core.manifest")


# --------------------------------------------------
# manifest 読み書き
# --------------------------------------------------

def load_manifest() -> dict:
    """manifest.json を読み込む。存在しなければ空の雛形を返す。"""
    if not MANIFEST_FILE.exists():
        return {"files": {}, "updated_at": None}
    try:
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"manifest.json の読み込みに失敗しました: {e}")
        return {"files": {}, "updated_at": None}


def save_manifest(manifest: dict) -> None:
    """manifest.json を保存する。updated_at を現在時刻で上書きする。"""
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info(f"manifest.json を保存しました ({len(manifest.get('files', {}))} 件)")


def clear_manifest() -> None:
    """manifest.json を削除する（フルリセット用）。"""
    if MANIFEST_FILE.exists():
        MANIFEST_FILE.unlink()
        logger.info("manifest.json を削除しました")


# --------------------------------------------------
# フォルダスキャン
# --------------------------------------------------

def scan_folder(folder_path: Optional[str] = None) -> Dict[str, dict]:
    """
    フォルダを走査してサポート対象ファイルの情報を返す。
    vectorstore/ ディレクトリ自体は除外する。

    Returns:
        {abs_path: {"mtime": float, "size": int}}
    """
    folder = folder_path or RAG_TOP_FOLDER_PATH
    exclude_dirs = {str(VECTORSTORE_DIR.resolve())}
    files: Dict[str, dict] = {}

    for root, dirs, fnames in os.walk(folder):
        # vectorstore ディレクトリを再帰から除外
        dirs[:] = [
            d for d in sorted(dirs)
            if str(Path(root, d).resolve()) not in exclude_dirs
        ]
        for fname in sorted(fnames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            abs_path = os.path.abspath(os.path.join(root, fname))
            try:
                stat = os.stat(abs_path)
                files[abs_path] = {
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                }
            except OSError:
                continue
    return files


# --------------------------------------------------
# 差分計算
# --------------------------------------------------

def diff_manifest(
    folder_path: Optional[str] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """
    フォルダの現状と manifest を照合し差分を返す。

    Returns:
        (new_files, modified_files, deleted_files)
          - new_files     : manifest に未登録のファイル
          - modified_files: mtime が変化したファイル
          - deleted_files : manifest にあるがフォルダから消えたファイル
    """
    manifest = load_manifest()
    indexed: dict = manifest.get("files", {})
    current: Dict[str, dict] = scan_folder(folder_path)

    new_files: List[str] = []
    modified_files: List[str] = []
    for path, info in current.items():
        if path not in indexed:
            new_files.append(path)
        else:
            # mtime が 1ms 以上ずれていたら変更とみなす
            stored_mtime = indexed[path].get("mtime", 0)
            if abs(info["mtime"] - stored_mtime) > 0.001:
                modified_files.append(path)

    deleted_files: List[str] = [p for p in indexed if p not in current]
    return new_files, modified_files, deleted_files


def get_pending_summary(folder_path: Optional[str] = None) -> dict:
    """
    管理画面表示用のサマリーを返す。

    Returns:
        {
          new_count, modified_count, deleted_count, total_pending,
          new_files, modified_files, deleted_files,
          last_updated (ISO文字列 or None),
          indexed_count
        }
    """
    new_f, mod_f, del_f = diff_manifest(folder_path)
    manifest = load_manifest()
    return {
        "new_count": len(new_f),
        "modified_count": len(mod_f),
        "deleted_count": len(del_f),
        "total_pending": len(new_f) + len(mod_f) + len(del_f),
        "new_files": new_f,
        "modified_files": mod_f,
        "deleted_files": del_f,
        "last_updated": manifest.get("updated_at"),
        "indexed_count": len(manifest.get("files", {})),
    }


# --------------------------------------------------
# manifest 更新ヘルパー
# --------------------------------------------------

def mark_file_indexed(manifest: dict, abs_path: str) -> None:
    """
    ファイルを「インデックス済み」として manifest に記録する（in-place）。
    ファイルが存在しない場合は何もしない。
    """
    try:
        stat = os.stat(abs_path)
        manifest.setdefault("files", {})[abs_path] = {
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "last_indexed_at": datetime.now(timezone.utc).isoformat(),
        }
    except OSError as e:
        logger.warning(f"mark_file_indexed: stat 取得失敗 {abs_path}: {e}")


def remove_file_from_manifest(manifest: dict, abs_path: str) -> None:
    """ファイルを manifest から削除する（in-place）。"""
    manifest.setdefault("files", {}).pop(abs_path, None)


def rebuild_manifest_from_folder(folder_path: Optional[str] = None) -> dict:
    """
    フォルダ全体をスキャンして manifest を新規作成し保存する。
    フルリビルド後に呼び出す。
    """
    current = scan_folder(folder_path)
    manifest: dict = {"files": {}}
    now = datetime.now(timezone.utc).isoformat()
    for path, info in current.items():
        manifest["files"][path] = {
            "mtime": info["mtime"],
            "size": info["size"],
            "last_indexed_at": now,
        }
    save_manifest(manifest)
    return manifest
