"""
rag_core/ingest.py
==================
文書の読み込み（PDF / CSV / docx / txt / Web）。
initialize.py の load_data_sources / recursive_file_check / file_load を移植。
"""

import os
import sys
import unicodedata
import logging
from typing import List

import pandas as pd
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    Docx2txtLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_community.document_loaders.csv_loader import CSVLoader

from rag_core.config import (
    RAG_TOP_FOLDER_PATH,
    EMPLOYEE_CSV_FILE_NAME,
    ENABLE_WEB_INGEST,
    WEB_URL_LOAD_TARGETS,
    SUPPORTED_EXTENSIONS,
)

logger = logging.getLogger("rag_core.ingest")

# 拡張子 → ローダーマッピング
_EXTENSION_LOADERS = {
    ".pdf": PyMuPDFLoader,
    ".docx": Docx2txtLoader,
    ".csv": lambda path: CSVLoader(path, encoding="utf-8"),
    ".txt": lambda path: TextLoader(path, encoding="utf-8"),
}


# --------------------------------------------------
# public API
# --------------------------------------------------

def load_all_documents(folder_path: str | None = None) -> List[Document]:
    """
    指定フォルダ配下の全ファイル + Web URLからドキュメントを読み込む。

    Args:
        folder_path: 読み込み対象のトップフォルダパス。Noneの場合はconfig.RAG_TOP_FOLDER_PATH。

    Returns:
        読み込まれたDocumentのリスト
    """
    folder = folder_path or RAG_TOP_FOLDER_PATH
    docs_all: List[Document] = []

    # ローカルファイル読み込み
    _recursive_file_check(folder, docs_all)

    # Web読み込み（明示的に有効化された場合のみ）
    if ENABLE_WEB_INGEST and WEB_URL_LOAD_TARGETS:
        for url in WEB_URL_LOAD_TARGETS:
            try:
                loader = WebBaseLoader(url)
                web_docs = loader.load()
                docs_all.extend(web_docs)
            except Exception as e:
                logger.warning(f"Failed to load web URL {url}: {e}")

    # Windows環境向けテキスト正規化
    for doc in docs_all:
        doc.page_content = _normalize_text(doc.page_content)
        for key in doc.metadata:
            doc.metadata[key] = _normalize_text(doc.metadata[key])

    logger.info(f"読み込み完了: {len(docs_all)} ドキュメント")
    return docs_all


def load_documents_for_paths(paths: List[str]) -> List[Document]:
    """
    指定されたファイルパスのリストからドキュメントを読み込む。
    差分インデックス時に「新規 or 変更されたファイルのみ」を対象とするために使用する。

    Args:
        paths: 読み込み対象の絶対パスリスト

    Returns:
        読み込まれたDocumentのリスト
    """
    docs_all: List[Document] = []
    for path in paths:
        _load_single_file(path, docs_all)

    # Windows環境向けテキスト正規化
    for doc in docs_all:
        doc.page_content = _normalize_text(doc.page_content)
        for key in doc.metadata:
            doc.metadata[key] = _normalize_text(doc.metadata[key])

    logger.info(f"パス指定読み込み完了: {len(paths)} ファイル → {len(docs_all)} ドキュメント")
    return docs_all


# --------------------------------------------------
# internal helpers
# --------------------------------------------------

def _recursive_file_check(path: str, docs_all: List[Document]) -> None:
    """フォルダを再帰走査してファイルを読み込む。"""
    if os.path.isdir(path):
        for name in os.listdir(path):
            _recursive_file_check(os.path.join(path, name), docs_all)
    else:
        _load_single_file(path, docs_all)


def _load_single_file(path: str, docs_all: List[Document]) -> None:
    """単一ファイルを読み込んでdocs_allに追加する。"""
    ext = os.path.splitext(path)[1].lower()
    file_name = os.path.basename(path)

    # 社員名簿CSVの特別処理
    if file_name == EMPLOYEE_CSV_FILE_NAME and ext == ".csv":
        _load_employee_csv(path, docs_all)
        return

    if ext not in SUPPORTED_EXTENSIONS:
        return

    loader_factory = _EXTENSION_LOADERS.get(ext)
    if loader_factory is None:
        return

    try:
        loader = loader_factory(path)
        docs = loader.load()
        docs_all.extend(docs)
    except Exception as e:
        logger.warning(f"Failed to load {path}: {e}")


def _load_employee_csv(path: str, docs_all: List[Document]) -> None:
    """社員名簿CSVをpandasで構造化読み込みする。"""
    logger.info(f"社員名簿CSVを特別処理で読み込み: {path}")
    try:
        df = pd.read_csv(path, encoding="utf-8")
        lines = []
        for _, row in df.iterrows():
            line = f"社員ID: {row['社員ID']}, 氏名: {row['氏名']}, 部署: {row['部署']}, 役職: {row['役職']}"
            lines.append(line)
        text = "\n".join(lines)
        logger.info(f"社員名簿CSV: {len(df)}行読み込み完了。テキスト長: {len(text)}文字")

        docs_all.append(
            Document(
                page_content=text,
                metadata={"source": path, "type": "employee_roster"},
            )
        )
    except Exception as e:
        logger.warning(f"Failed to load employee CSV {path}: {e}")


def _normalize_text(s) -> str:
    """
    Windows環境でRAGが正常動作するようテキストを正規化。
    initialize.py の adjust_string() から移植。
    """
    if not isinstance(s, str):
        return s
    if sys.platform.startswith("win"):
        s = unicodedata.normalize("NFC", s)
        s = s.encode("cp932", "ignore").decode("cp932")
    return s
