"""
analysis_modules/loaders.py — データ読み込み・型検出（UI非依存）
================================================================
テキスト / CSV / PDF からのデータ取り込みロジック。
Streamlit に一切依存しない純粋関数群。
"""
from __future__ import annotations

import io
import re
from io import StringIO
from typing import Any, List, Optional, Tuple

import pandas as pd

# PDF テキスト抽出 (PyMuPDF / fitz)
try:
    import fitz  # PyMuPDF
    _HAS_FITZ = True
except ImportError:
    _HAS_FITZ = False


def detect_data_type(text: str) -> Optional[str]:
    """
    ユーザー入力テキストからデータ種別を判定する。

    Returns:
        "csv" | "tsv" | "table" | None
    """
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None

    comma_counts = [ln.count(",") for ln in lines]
    if len(comma_counts) >= 2 and min(comma_counts) >= 1 and max(comma_counts) - min(comma_counts) <= 2:
        return "csv"

    tab_counts = [ln.count("\t") for ln in lines]
    if len(tab_counts) >= 2 and min(tab_counts) >= 1 and max(tab_counts) - min(tab_counts) <= 2:
        return "tsv"

    space_counts = [len(re.findall(r"  +", ln)) for ln in lines]
    if len(space_counts) >= 2 and min(space_counts) >= 1:
        return "table"

    return None


def text_to_dataframe(text: str, dtype: str) -> pd.DataFrame:
    """テキストを DataFrame に変換する。"""
    if dtype == "csv":
        return pd.read_csv(StringIO(text))
    elif dtype == "tsv":
        return pd.read_csv(StringIO(text), sep="\t")
    elif dtype == "table":
        return pd.read_csv(StringIO(text), sep=r"\s{2,}", engine="python")
    raise ValueError(f"Unknown data type: {dtype}")


def extract_pdf_text(file_bytes: bytes) -> str:
    """PyMuPDF (fitz) で PDF からテキストを抽出する。"""
    if not _HAS_FITZ:
        raise ImportError(
            "PDF読み込みには PyMuPDF が必要です。"
            "`pip install PyMuPDF` を実行してください。"
        )
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages: List[str] = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return "\n\n".join(pages)


def parse_uploaded_file_core(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
) -> Tuple[str, Any, str]:
    """
    ファイルバイト列を解析し (kind, data, name) を返す。
    UI (st.file_uploader) に依存しない純粋関数版。

    Returns:
        kind: "table" | "text"
        data: pd.DataFrame | str
        name: 元ファイル名
    """
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        text = extract_pdf_text(file_bytes)
        return "text", text, filename

    if lower_name.endswith(".csv"):
        for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "euc-jp"):
            try:
                text = file_bytes.decode(enc)
                return "table", pd.read_csv(StringIO(text)), filename
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        return "table", pd.read_csv(
            StringIO(file_bytes.decode("utf-8", errors="replace"))
        ), filename

    if lower_name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if lower_name.endswith(".xlsx") else "xlrd"
        xls = pd.ExcelFile(io.BytesIO(file_bytes), engine=engine)
        all_sheets = xls.sheet_names

        data_sheets: List[str] = []
        for s in all_sheets:
            try:
                preview = pd.read_excel(xls, sheet_name=s, nrows=5)
                if preview.select_dtypes(include="number").shape[1] > 0:
                    data_sheets.append(s)
            except Exception:
                pass

        if sheet_name and sheet_name in all_sheets:
            target = sheet_name
        elif len(data_sheets) == 1:
            target = data_sheets[0]
        elif len(data_sheets) > 1:
            target = data_sheets[0]
        else:
            target = all_sheets[0]

        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=target, engine=engine)
        label = f"{filename}[{target}]" if len(all_sheets) > 1 else filename
        return "table", df, label

    text = file_bytes.decode("utf-8", errors="replace")
    dtype = detect_data_type(text)
    if dtype:
        return "table", text_to_dataframe(text, dtype), filename
    return "text", text, filename
