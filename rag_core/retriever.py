"""
rag_core/retriever.py
=====================
検索処理（ベクトル検索 + BM25 ハイブリッド）。
SPEC §5 に準拠。
"""

import logging
import pickle
from typing import List, Optional

from langchain_core.documents import Document
from langchain_chroma import Chroma

from rag_core.config import (
    RETRIEVER_K, BM25_K,
    SEARCH_K_NORMAL, SEARCH_FETCH_K_NORMAL,
    SEARCH_K_DEEP, SEARCH_FETCH_K_DEEP,
    SEARCH_MODE_ALL,
    SEARCH_MODE_REGULATION,
    SEARCH_MODE_MINUTES,
    SEARCH_MODE_MANUAL,
    BM25_TOKENS_CACHE_FILE,
)
from rag_core.tokenizer import get_tokenizer

logger = logging.getLogger("rag_core.retriever")


def _source_match_score(source: str, search_mode: str) -> int:
    """source パスに対するカテゴリ一致スコアを返す（完全一致必須にしない）。"""
    s = (source or "").replace("\\", "/").lower()

    if search_mode == SEARCH_MODE_REGULATION:
        keywords = ["規程", "規定", "rule", "policy", "就業", "社内ルール"]
    elif search_mode == SEARCH_MODE_MINUTES:
        keywords = ["議事録", "mtg", "meeting", "minutes", "会議"]
    elif search_mode == SEARCH_MODE_MANUAL:
        keywords = ["マニュアル", "manual", "手順", "操作", "手引き"]
    else:
        return 0

    return 1 if any(k in s for k in keywords) else 0


def rerank_docs_by_search_mode(docs: List[Document], search_mode: str) -> List[Document]:
    """
    search_mode に応じて文書順をソフト優先で並べ替える。

    重要:
    - ハードフィルタは行わない（一致文書が少なくても空振りしない）
    - 一致文書が 0 件なら元順位をそのまま返す
    """
    if not docs or search_mode == SEARCH_MODE_ALL:
        return docs

    scored = []
    hit_count = 0
    for idx, doc in enumerate(docs):
        src = str(doc.metadata.get("source", ""))
        score = _source_match_score(src, search_mode)
        if score > 0:
            hit_count += 1
        scored.append((score, idx, doc))

    # 一致がない場合はフォールバック（順序不変）
    if hit_count == 0:
        return docs

    # 一致優先 + 元順位維持（安定ソート）
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [doc for _, _, doc in scored]


def create_vector_retriever(db: Chroma, k: int | None = None):
    """通常のベクトル類似度リトリーバーを作成する。"""
    _k = k or RETRIEVER_K
    return db.as_retriever(search_kwargs={"k": _k})


def create_normal_search_retriever(db: Chroma) -> object:
    """
    通常検索用リトリーバー。
    similarity search: k=SEARCH_K_NORMAL (=6)
    fetch_k は MMR 専用パラメータのため similarity では指定しない。
    軽く・速く・外しにくい設定。
    """
    return db.as_retriever(
        search_kwargs={
            "k": SEARCH_K_NORMAL,
        }
    )


def create_deep_search_retriever(db: Chroma) -> object:
    """
    深掘り検索用リトリーバー（MMR 2段階方式）。

    MMR (Maximal Marginal Relevance) により:
      1. fetch_k 件の候補を広くベクトル検索で取得
      2. relevance（質問への近さ）と diversity（多様性）を両立させて k 件に絞る

    通常検索比:
      - 取得候補: fetch_k=60 vs 20（3倍）
      - 最終返却: k=15 vs 6（2.5倍）
      - 多様な文書を拾うため見落としを減らせる
    """
    return db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": SEARCH_K_DEEP,
            "fetch_k": SEARCH_FETCH_K_DEEP,
        }
    )


def _load_token_cache() -> Optional[dict]:
    """ingest 時に保存した BM25 トークンキャッシュ（content_hash -> tokens）を読む。"""
    try:
        if BM25_TOKENS_CACHE_FILE.exists():
            with open(BM25_TOKENS_CACHE_FILE, "rb") as f:
                payload = pickle.load(f)
            tokens_map = payload.get("tokens_map") if isinstance(payload, dict) else None
            if isinstance(tokens_map, dict):
                return tokens_map
    except Exception as e:  # pragma: no cover
        logger.warning(f"BM25トークンキャッシュ読み込み失敗: {e}")
    return None


def _content_key(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def bm25_search(query: str, docs: List[Document], k: int | None = None) -> List[Document]:
    """
    BM25キーワード検索を実行する。
    rank_bm25が利用できない場合は空リストを返す。
    トークナイズには Janome（config.BM25_TOKENIZER）を使用。
    """
    _k = k or BM25_K
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        logger.warning("rank_bm25が未インストールのためBM25検索をスキップします。")
        return []

    if not docs:
        return []

    tokenize = get_tokenizer()
    cache = _load_token_cache() or {}

    tokenized_corpus: List[List[str]] = []
    miss = 0
    for doc in docs:
        key = _content_key(doc.page_content)
        toks = cache.get(key)
        if toks is None:
            toks = tokenize(doc.page_content)
            miss += 1
        tokenized_corpus.append(toks)
    if miss:
        logger.info(f"BM25 token cache miss: {miss}/{len(docs)}（オンザフライ計算）")

    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = tokenize(query)
    if not tokenized_query:
        return []
    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked_indices[:_k] if scores[i] > 0]


def hybrid_search(
    query: str,
    db: Chroma,
    all_docs: List[Document] | None = None,
    vector_k: int | None = None,
    bm25_k: int | None = None,
) -> List[Document]:
    """
    ベクトル検索 + BM25 のハイブリッド検索。
    重複除去して結合する。

    Args:
        query: 検索クエリ
        db: Chromaベクトルストア
        all_docs: BM25用の全ドキュメント（Noneの場合BM25スキップ）
        vector_k: ベクトル検索のtop-k
        bm25_k: BM25検索のtop-k

    Returns:
        検索結果ドキュメントリスト
    """
    _vk = vector_k or RETRIEVER_K
    _bk = bm25_k or BM25_K

    # ベクトル検索
    try:
        vector_results = db.similarity_search(query, k=_vk)
    except Exception as e:
        logger.error(f"ベクトル検索失敗: {e}")
        vector_results = []

    # BM25検索
    bm25_results = []
    if all_docs:
        bm25_results = bm25_search(query, all_docs, k=_bk)

    # 重複除去して結合（ベクトル検索結果を優先）
    seen_contents = set()
    merged: List[Document] = []
    for doc in vector_results + bm25_results:
        content_hash = hash(doc.page_content[:200])
        if content_hash not in seen_contents:
            seen_contents.add(content_hash)
            merged.append(doc)

    logger.info(
        f"ハイブリッド検索完了: vector={len(vector_results)}, "
        f"bm25={len(bm25_results)}, merged={len(merged)}"
    )
    return merged
