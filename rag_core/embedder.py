"""
rag_core/embedder.py
====================
埋め込み生成 + ベクトルDB構築 + 永続化 + 世代管理（corpus_fingerprint）。
SPEC §10.2, §10.3 に準拠。
"""

import gc
import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import chromadb
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from rag_core.config import (
    EMBEDDING_MODEL,
    VECTORSTORE_DIR,
    DB_ACTIVE_DIR,
    DB_BUILDING_DIR,
    DB_META_FILE,
    RAG_TOP_FOLDER_PATH,
    BM25_TOKENS_CACHE_FILE,
)

logger = logging.getLogger("rag_core.embedder")

# 1リクエストあたりに送るチャンク数の上限。
# OpenAI text-embedding-3-small の入力トークン上限 (300k) を超えないための安全値。
# chunk_size=500文字 × 16件 ≒ 2,000トークン程度と見込んで余裕を持たせている。
EMBED_BATCH_SIZE = 16


# --------------------------------------------------
# Chroma コネクション解放ユーティリティ（WinError 32対策）
# --------------------------------------------------

def _close_chroma(db: Optional["Chroma"]) -> None:
    """
    ChromaDB の SQLite ファイルロックを確実に解放する。

    Windows では sqlite3 ファイルを開いたまま shutil.rmtree すると
    [WinError 32] が発生するため、スワップ前・例外ハンドラ内で必ず呼ぶ。
    chromadb 1.x の SharedSystemClient はプロセス内にシステムをキャッシュするため、
    stop() 後に clear_system_cache() でキャッシュも削除する。
    """
    if db is None:
        return
    try:
        client = getattr(db, "_client", None)
        if client is not None:
            system = getattr(client, "_system", None)
            if system is not None and hasattr(system, "stop"):
                system.stop()
    except Exception:
        pass
    try:
        del db
    except Exception:
        pass
    # chromadb 1.x: SharedSystemClient のプロセス内キャッシュを削除
    # これをしないと次回 PersistentClient 生成時に古いシステムが再利用され
    # "Could not connect to tenant default_tenant" エラーが発生する
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    # CPython の参照カウント解放を強制 (循環参照があっても確実に閉じる)
    gc.collect()


# --------------------------------------------------
# corpus fingerprint（SPEC §10.2）
# --------------------------------------------------

def compute_corpus_fingerprint(folder_path: str | None = None) -> str:
    """
    対象フォルダのパス・更新時刻・サイズをまとめてハッシュ化。
    fingerprint が変わったら DB 再構築の対象とする。

    vectorstore/ は DB 構築自体の成果⚛でありソース文書ではないため、
    スキャン対象から除外する。
    """
    folder = Path(folder_path) if folder_path else Path(RAG_TOP_FOLDER_PATH)
    # DB 自体のファイル変化で needs_rebuild が誤許為しないよう除外する
    exclude_dirs = {str(VECTORSTORE_DIR.resolve())}

    entries = []
    for root, dirs, files in os.walk(str(folder)):
        # in-place で exclude_dirs に属するディレクトリを除外（os.walk の再帰を折る）
        dirs[:] = [
            d for d in sorted(dirs)
            if str(Path(root, d).resolve()) not in exclude_dirs
        ]
        for fname in sorted(files):
            fp = os.path.join(root, fname)
            try:
                stat = os.stat(fp)
                entries.append(f"{fp}|{stat.st_mtime}|{stat.st_size}")
            except OSError:
                continue
    fingerprint_src = "\n".join(sorted(entries))
    return hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()


def get_stored_fingerprint() -> Optional[str]:
    """保存済みの fingerprint を返す。メタファイルが無ければ None。"""
    if not DB_META_FILE.exists():
        return None
    try:
        meta = json.loads(DB_META_FILE.read_text(encoding="utf-8"))
        return meta.get("corpus_fingerprint")
    except Exception:
        return None


def needs_rebuild(folder_path: str | None = None) -> bool:
    """現在のコーパスと保存済み fingerprint を比較し、再構築が必要か判定する。"""
    current = compute_corpus_fingerprint(folder_path)
    stored = get_stored_fingerprint()
    return current != stored


# --------------------------------------------------
# DB 構築 + 安全スワップ（SPEC §10.3）
# --------------------------------------------------

def _save_bm25_token_cache(docs: List[Document]) -> None:
    """BM25 用のトークンキャッシュ (content_hash -> tokens) を保存する。

    クエリ時の Janome 形態素解析コストを避けるため、ingest 時に
    全チャンクのトークンを事前計算してディスクに置く。
    既存キャッシュがあれば差分追記する（incremental_update 用）。
    """
    import hashlib
    import pickle
    try:
        from rag_core.tokenizer import get_tokenizer
        tokenize = get_tokenizer()

        existing: dict = {}
        if BM25_TOKENS_CACHE_FILE.exists():
            try:
                with open(BM25_TOKENS_CACHE_FILE, "rb") as f:
                    payload = pickle.load(f)
                if isinstance(payload, dict):
                    existing = payload.get("tokens_map", {}) or {}
            except Exception:
                existing = {}

        for d in docs:
            key = hashlib.sha1(d.page_content.encode("utf-8", errors="ignore")).hexdigest()
            if key not in existing:
                existing[key] = tokenize(d.page_content)

        BM25_TOKENS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(BM25_TOKENS_CACHE_FILE, "wb") as f:
            pickle.dump({"tokens_map": existing, "version": 1}, f)
        logger.info(f"BM25トークンキャッシュ保存: {len(existing)} 件 → {BM25_TOKENS_CACHE_FILE.name}")
    except Exception as e:  # pragma: no cover
        logger.warning(f"BM25トークンキャッシュ保存失敗（処理続行）: {e}")


def build_vectorstore(
    docs: List[Document],
    folder_path: str | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
) -> Chroma:
    """
    ベクトルDBを構築し、安全にスワップして永続化する。

    手順:
      1. .db_all_building/ に新DB構築（バッチ分割でEmbedding送信）
      2. 構築成功後、Chromaコネクションを閉じてから安全スワップ
         (.db_all_building/ → .db_all/)
      3. .db_meta.json にメタ情報を書き込み
      4. 失敗時はコネクションを閉じてから .db_all_building/ を削除
         （既存 .db_all/ は無傷）

    Args:
        docs: splitされたDocumentリスト
        folder_path: fingerprint計算対象フォルダ
        batch_size: 1APIコールあたりのchunk数（デフォルト EMBED_BATCH_SIZE）

    Returns:
        構築されたChromaベクトルストア（active ディレクトリから再ロード済み）
    """
    # ディレクトリ準備
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    # 全再構築時は既存の BM25 トークンキャッシュも破棄
    try:
        if BM25_TOKENS_CACHE_FILE.exists():
            BM25_TOKENS_CACHE_FILE.unlink()
    except Exception:
        pass

    # 前回の構築中ディレクトリが残っていれば事前に掃除しておく
    if DB_BUILDING_DIR.exists():
        logger.info(".db_all_building が残っていたため事前削除します")
        shutil.rmtree(str(DB_BUILDING_DIR))

    # chunk_size を固定し、OpenAI Embeddings API への1リクエスト送信量を制限する
    # （chunk_size=16 × 500文字 ≒ 2,000トークン/リクエスト → 300k上限に余裕）
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, chunk_size=batch_size)

    db: Optional[Chroma] = None  # finally / except 内で参照できるよう外で宣言
    try:
        logger.info(
            f"ベクトルDB構築開始: {len(docs)} chunks, batch_size={batch_size} → {DB_BUILDING_DIR}"
        )

        # ── ChromaDB 1.x: PersistentClient を明示生成（テナント自動作成） ──
        DB_BUILDING_DIR.mkdir(parents=True, exist_ok=True)
        chroma_client = chromadb.PersistentClient(path=str(DB_BUILDING_DIR))

        # ── 最初のバッチで Chroma インスタンスを生成 ──
        first_batch = docs[:batch_size]
        db = Chroma.from_documents(
            first_batch,
            embedding=embeddings,
            client=chroma_client,
        )

        # ── 2バッチ目以降を逐次 add_documents で追加 ──
        for i in range(batch_size, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            db.add_documents(batch)
            processed = min(i + batch_size, len(docs))
            logger.info(f"  Embedding進捗: {processed}/{len(docs)} chunks")

        logger.info("ベクトルDB構築完了。安全スワップ実行中...")

        # ── スワップ前に SQLite コネクションを解放（WinError 32対策）──
        _close_chroma(db)
        db = None

        # 安全スワップ: 古いDBを削除 → building を active にリネーム
        if DB_ACTIVE_DIR.exists():
            shutil.rmtree(str(DB_ACTIVE_DIR))
        DB_BUILDING_DIR.rename(DB_ACTIVE_DIR)

        # メタ情報書き込み
        fingerprint = compute_corpus_fingerprint(folder_path)
        meta = {
            "corpus_fingerprint": fingerprint,
            "doc_count": len(docs),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "folder_path": folder_path or RAG_TOP_FOLDER_PATH,
        }
        DB_META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"メタ情報保存完了: fingerprint={fingerprint[:12]}...")

        # BM25 用トークンキャッシュを再構築
        _save_bm25_token_cache(docs)

        # スワップ後は active ディレクトリから新規 PersistentClient で再接続して返す
        active_client = chromadb.PersistentClient(path=str(DB_ACTIVE_DIR))
        db = Chroma(
            client=active_client,
            embedding_function=embeddings,
        )
        return db

    except Exception as e:
        logger.error(f"ベクトルDB構築失敗: {e}")
        # ── 例外時もコネクションを解放してからディレクトリ削除（WinError 32対策）──
        _close_chroma(db)
        db = None
        if DB_BUILDING_DIR.exists():
            try:
                shutil.rmtree(str(DB_BUILDING_DIR))
                logger.info(".db_all_building を削除しました（失敗後クリーンアップ）")
            except OSError as cleanup_err:
                # 解放しきれない場合は警告だけ残す。次回 ingest 開始時に再削除される
                logger.warning(
                    f".db_all_building の削除に失敗しました。"
                    f"次回 ingest 前に手動削除が必要な場合があります: {cleanup_err}"
                )
        raise


def incremental_update_vectorstore(
    db: Chroma,
    new_files: List[str],
    modified_files: List[str],
    deleted_files: List[str],
    batch_size: int = EMBED_BATCH_SIZE,
) -> dict:
    """
    差分インデックス: 新規・変更・削除ファイルのみ DB を更新する。

    手順:
      1. 削除ファイル / 変更ファイルの既存チャンクを ChromaDB から除去
         （source メタデータでフィルタ）
      2. 新規ファイル / 変更ファイルのドキュメントを読み込み・チャンク分割・追加
      3. 処理件数を返す

    Args:
        db           : 更新対象の ChromaDB インスタンス
        new_files    : 新規ファイルの絶対パスリスト
        modified_files: 変更ファイルの絶対パスリスト
        deleted_files : 削除ファイルの絶対パスリスト
        batch_size   : Embedding API 1回あたりの送信チャンク数

    Returns:
        {"deleted": int, "added_docs": int, "added_chunks": int}
    """
    from rag_core.ingest import load_documents_for_paths
    from rag_core.splitter import split_documents

    deleted_count = 0
    added_chunks = 0

    # ── Step 1: 削除対象 (削除ファイル + 変更ファイルの旧チャンク) を DB から除去 ──
    to_remove = list(set(deleted_files + modified_files))
    for path in to_remove:
        try:
            db._collection.delete(where={"source": path})
            deleted_count += 1
            logger.info(f"  DB削除: {os.path.basename(path)}")
        except Exception as e:
            logger.warning(f"  DB削除失敗 ({path}): {e}")

    # ── Step 2: 新規 + 変更ファイルをロード・分割・追加 ──
    to_add = list(set(new_files + modified_files))
    if to_add:
        docs = load_documents_for_paths(to_add)
        chunks = split_documents(docs)
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, chunk_size=batch_size)

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            # embeddings は db に設定済みだが add_documents は内部で使用するので
            # Chroma の embedding_function を確認して直接 add_documents を呼ぶ
            db.add_documents(batch)
            processed = min(i + batch_size, len(chunks))
            logger.info(f"  差分Embedding進捗: {processed}/{len(chunks)} chunks")

        added_chunks = len(chunks)
        logger.info(
            f"差分更新完了: 削除={deleted_count}ファイル, "
            f"追加={len(to_add)}ファイル({added_chunks}チャンク)"
        )

        # BM25 トークンキャッシュに新規分を追記
        _save_bm25_token_cache(chunks)

    return {
        "deleted": deleted_count,
        "added_docs": len(to_add),
        "added_chunks": added_chunks,
    }


def load_existing_vectorstore() -> Optional[Chroma]:
    """
    既存の永続化済みベクトルDBを読み込む。
    存在しなければ None を返す。
    """
    if not DB_ACTIVE_DIR.exists():
        return None
    try:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        # ChromaDB 1.x: PersistentClient を明示生成して接続
        client = chromadb.PersistentClient(path=str(DB_ACTIVE_DIR))
        db = Chroma(
            client=client,
            embedding_function=embeddings,
        )
        logger.info("既存ベクトルDBを読み込みました。")
        return db
    except Exception as e:
        logger.error(f"既存ベクトルDB読み込み失敗: {e}")
        return None


def get_db_meta() -> dict:
    """メタ情報を辞書で返す。メタファイルがなければ空辞書。"""
    if not DB_META_FILE.exists():
        return {}
    try:
        return json.loads(DB_META_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
