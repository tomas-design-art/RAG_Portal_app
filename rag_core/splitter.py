"""
rag_core/splitter.py
====================
テキスト分割（チャンク化）処理。
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

from rag_core.config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger("rag_core.splitter")


def split_documents(
    docs: List[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    ドキュメントをチャンクに分割する。

    Args:
        docs: 分割対象ドキュメントリスト
        chunk_size: チャンクサイズ（デフォルト: config値）
        chunk_overlap: オーバーラップ（デフォルト: config値）

    Returns:
        分割後のDocumentリスト
    """
    _size = chunk_size or CHUNK_SIZE
    _overlap = chunk_overlap or CHUNK_OVERLAP

    text_splitter = CharacterTextSplitter(
        chunk_size=_size,
        chunk_overlap=_overlap,
        separator="\n",
    )
    splitted = text_splitter.split_documents(docs)
    logger.info(f"チャンク分割完了: {len(docs)} docs → {len(splitted)} chunks")
    return splitted
