"""
analysis.py — なんでも解析さん (Universal Analyst)
===================================================
SPEC_02 に準拠した対話型データ解析AIモジュール。

ポータルアプリ内の1モジュールとして動作し、
他モジュール (検索ん / 文書作成ちゃん) と session_state を汚染し合わない。

session_state キーは全て ``analysis_`` プレフィックスを使用。

エントリポイント:
  - render_analysis_page()   : ポータルに組み込む関数
  - __main__                 : 単体ページとして起動 (streamlit run analysis.py)
"""

from __future__ import annotations

import json
import csv
import io
import os
import re
import time
import unicodedata
import logging
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# matplotlib — 日本語フォント自動設定 (Windows: Yu Gothic)
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

_JP_FONTS = ["Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "IPAexGothic"]
for _f in _JP_FONTS:
    try:
        matplotlib.font_manager.FontProperties(family=_f)
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# PDF テキスト抽出 (PyMuPDF / fitz)
# ---------------------------------------------------------------------------
try:
    import fitz  # PyMuPDF
    _HAS_FITZ = True
except ImportError:
    _HAS_FITZ = False

# ---------------------------------------------------------------------------
# LLM (langchain-openai を利用 — プロジェクト共通)
# ---------------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI

logger = logging.getLogger("analysis")

# ---------------------------------------------------------------------------
# 状態管理の抽象化 + 分離モジュール群
# ---------------------------------------------------------------------------
from analysis_session import (
    AnalysisStore, StreamlitStore, DictStore,
    SESSION_DEFAULTS as _IMPORTED_SESSION_DEFAULTS,
    PREFIX as _IMPORTED_PREFIX,
    sk as _imported_sk,
    get_store, set_store,
)
from analysis_modules.loaders import (
    detect_data_type as _mod_detect_data_type,
    text_to_dataframe as _mod_text_to_dataframe,
    extract_pdf_text as _mod_extract_pdf_text,
    parse_uploaded_file_core as _mod_parse_uploaded_file_core,
)
from analysis_modules.merge import (
    find_merge_keys as _mod_find_merge_keys,
    normalize_col_token as _mod_normalize_col_token,
    normalize_name_token as _mod_normalize_name_token,
    normalize_merge_columns as _mod_normalize_merge_columns,
    ffill_category_columns as _mod_ffill_category_columns,
    safe_suffix as _mod_safe_suffix,
    apply_source_suffix as _mod_apply_source_suffix,
    calc_nonnull_ratio as _mod_calc_nonnull_ratio,
    sheet_priority_score as _mod_sheet_priority_score,
    choose_best_single_sheet as _mod_choose_best_single_sheet,
    coerce_numeric_signal_columns as _mod_coerce_numeric_signal_columns,
    is_year_like_scalar as _mod_is_year_like_scalar,
    detect_year_axis_by_values as _mod_detect_year_axis_by_values,
    heuristic_repair_header_misalignment as _mod_heuristic_repair_header_misalignment,
    merge_datasets_core as _mod_merge_datasets_core,
    MergeResult as _MergeResult,
    auto_merge_sheets_core as _mod_auto_merge_sheets_core,
)
from analysis_modules.semantic_restore import (
    SR_INFER_PROMPT as _mod_SR_INFER_PROMPT,
    SR_MERGE_PROMPT as _mod_SR_MERGE_PROMPT,
    SR_DESC_EXTRACT_PROMPT as _mod_SR_DESC_EXTRACT_PROMPT,
    classify_sheet as _mod_classify_sheet,
    llm_extract_description_context as _mod_llm_extract_description_context,
    llm_infer_sheet_metadata as _mod_llm_infer_sheet_metadata,
    llm_judge_merge as _mod_llm_judge_merge,
    normalize_column_names as _mod_normalize_column_names,
    extract_json_from_text as _mod_extract_json_from_text,
    normalize_header_value as _mod_normalize_header_value,
    resolve_sheet_header_idx as _mod_resolve_sheet_header_idx,
    semantic_restore_excel_core as _mod_semantic_restore_excel_core,
    semantic_restore_csv as _mod_semantic_restore_csv,
    format_meta_message as _mod_format_meta_message,
    SemanticRestoreResult as _SemanticRestoreResult,
)
from analysis_modules.gemini_vision import (
    get_mime_type as _mod_get_mime_type,
    gemini_vision_parse_core as _mod_gemini_vision_parse_core,
    GeminiVisionResult as _GeminiVisionResult,
)

# ===========================================================================
# §2  セッション構造
# ===========================================================================
# 定義は analysis_session.py に一元化。ここでは後方互換エイリアスを提供。
_PREFIX = _IMPORTED_PREFIX
_SESSION_DEFAULTS = _IMPORTED_SESSION_DEFAULTS

# ---------------------------------------------------------------------------
# DatasetEntry 構造
#   datasets[ds_id] = {
#       "kind": "table" | "text",
#       "data": DataFrame (table) | str (text),
#       "name": str,              # 元ファイル名 or ラベル
#       "rows": int | None,       # table のみ
#       "cols": int | None,       # table のみ
#       "char_count": int | None, # text のみ
#       "metadata": dict | None,  # 意味復元メタ情報
#            {
#              "subject":     str,   # 対象 (疾患/商品/顧客 etc.)
#              "region":      str,   # 地域
#              "period":      str,   # 期間
#              "unit":        str,   # 単位
#              "population":  str,   # 集団 (性別/年齢 etc.)
#              "summary":     str,   # 人間可読サマリー
#              "col_mapping": dict,  # 元列名 → 意味付き英語名
#              "confidence":  str,   # "high" | "medium" | "low"
#              "merged_from": list,  # 統合元シート名リスト
#            }
#   }
# ---------------------------------------------------------------------------

# AnalysisStore 経由で状態を読み書きする薄いラッパー。
# 既存の _get/_set/_init_session のシグネチャは互換維持。
def _sk(name: str) -> str:
    """session_state キーを返す。"""
    return _imported_sk(name)


def _init_session():
    """analysis_ セッションを安全に初期化。AnalysisStore に委譲。"""
    get_store().init_session()


def _get(name: str):
    """AnalysisStore 経由で値を取得する。"""
    return get_store().get(name)


def _set(name: str, value):
    """AnalysisStore 経由で値を設定する。"""
    get_store().set(name, value)


# ===========================================================================
# §3  データ投入検出  ＋ PDF テキスト抽出
# ===========================================================================
# 純粋ロジックは analysis_modules/loaders.py に移動済み。
# 後方互換エイリアス（既存の呼び出し元を壊さない）。

def _detect_data_type(text: str) -> Optional[str]:
    return _mod_detect_data_type(text)


def _text_to_dataframe(text: str, dtype: str) -> pd.DataFrame:
    return _mod_text_to_dataframe(text, dtype)


def _extract_pdf_text(file_bytes: bytes) -> str:
    return _mod_extract_pdf_text(file_bytes)


def _parse_uploaded_file(
    uploaded_file,
    sheet_name: str | None = None,
) -> Tuple[str, Any, str]:
    """
    アップロードファイルを解析し (kind, data, name) を返す。

    Returns:
        kind: "table" | "text"
        data: pd.DataFrame | str
        name: 元ファイル名
    """
    name = uploaded_file.name
    lower_name = name.lower()

    # --- PDF → テキスト抽出 ---
    if lower_name.endswith(".pdf"):
        raw = uploaded_file.read()
        text = _extract_pdf_text(raw)
        return "text", text, name

    # --- CSV ---
    if lower_name.endswith(".csv"):
        raw = uploaded_file.read()
        for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "euc-jp"):
            try:
                text = raw.decode(enc)
                return "table", pd.read_csv(StringIO(text)), name
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        return "table", pd.read_csv(
            StringIO(raw.decode("utf-8", errors="replace"))
        ), name

    # --- Excel ---
    if lower_name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if lower_name.endswith(".xlsx") else "xlrd"
        raw_bytes = uploaded_file.read()
        xls = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
        all_sheets = xls.sheet_names

        # 数値列を持つシートを候補として検出
        data_sheets: List[str] = []
        for s in all_sheets:
            try:
                preview = pd.read_excel(xls, sheet_name=s, nrows=5)
                if preview.select_dtypes(include="number").shape[1] > 0:
                    data_sheets.append(s)
            except Exception:
                pass

        # シート決定: 明示指定 > 候補1枚 > 候補先頭 > 0番目
        if sheet_name and sheet_name in all_sheets:
            target = sheet_name
        elif len(data_sheets) == 1:
            target = data_sheets[0]
        elif len(data_sheets) > 1:
            target = data_sheets[0]  # 呼び出し元で選択済みのはず
        else:
            target = all_sheets[0]

        df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=target, engine=engine)
        label = f"{name}[{target}]" if len(all_sheets) > 1 else name
        return "table", df, label

    # --- その他: テキストとして試行 ---
    raw = uploaded_file.read()
    text = raw.decode("utf-8", errors="replace")
    dtype = _detect_data_type(text)
    if dtype:
        return "table", _text_to_dataframe(text, dtype), name
    # 表形式でなければプレーンテキスト
    return "text", text, name


def _register_dataset(
    data: Any,
    kind: str = "table",
    name: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    sheets: Optional[Dict[str, pd.DataFrame]] = None,
    schema_memory: Optional[Dict[str, Any]] = None,
) -> str:
    """データセットをセッションに登録し、dataset_id を返す。"""
    import uuid
    ds_id = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    datasets: dict = _get("datasets")

    entry: Dict[str, Any] = {
        "kind": kind,
        "data": data,
        "name": name or ds_id,
        "metadata": metadata,
        "schema_memory": schema_memory,
    }
    if kind == "table":
        entry["rows"] = len(data)
        entry["cols"] = len(data.columns)
    elif kind == "excel":
        entry["sheets"] = sheets or {}
        if data is not None and hasattr(data, "__len__"):
            entry["rows"] = len(data)
            entry["cols"] = len(data.columns) if hasattr(data, "columns") else 0
        elif sheets:
            first_df = next(iter(sheets.values()))
            entry["data"] = first_df
            entry["rows"] = len(first_df)
            entry["cols"] = len(first_df.columns)
    else:
        entry["char_count"] = len(data) if isinstance(data, str) else 0

    datasets[ds_id] = entry
    _set("datasets", datasets)
    _set("active_dataset", ds_id)
    return ds_id


def _active_dataset_entry() -> Optional[Dict[str, Any]]:
    """アクティブなデータセットエントリ (dict) を返す。
    結合データがあればそれを優先する。
    """
    # 結合データがあれば優先
    merged_id = _get("merged_dataset_id")
    if merged_id:
        entry = _get("datasets").get(merged_id)
        if entry:
            return entry
    ds_id = _get("active_dataset")
    if ds_id is None:
        return None
    return _get("datasets").get(ds_id)


def _active_df() -> Optional[pd.DataFrame]:
    """アクティブな DataFrame を返す (kind=table/excel の場合)。"""
    entry = _active_dataset_entry()
    if entry is None:
        return None
    if entry["kind"] in ("table", "excel"):
        if entry.get("data") is not None:
            return entry["data"]
        sheets = entry.get("sheets", {})
        if sheets:
            return next(iter(sheets.values()))
    return None


def _active_text() -> Optional[str]:
    """アクティブなテキストデータを返す (kind=text の場合のみ)。"""
    entry = _active_dataset_entry()
    if entry is None or entry["kind"] != "text":
        return None
    return entry["data"]


# ---------------------------------------------------------------------------
# §MAP マッピングすり合わせ — データ構築・適用ヘルパー
# ---------------------------------------------------------------------------
_ROLE_LABELS: Dict[str, str] = {
    "prefecture": "🗾 地域軸",
    "year": "📅 年次軸",
    "sex": "⚤ 性別軸",
    "age": "🎂 年齢軸",
    "site": "🏷️ 部位軸",
}
_ROLE_OPTIONS: List[str] = [
    "🗾 地域軸", "📅 年次軸", "⚤ 性別軸",
    "🎂 年齢軸", "🏷️ 部位軸", "📏 指標列",
    "➖ その他", "🚫 無視",
]
_ROLE_TO_AXIS: Dict[str, str] = {v: k for k, v in _ROLE_LABELS.items()}


def _build_mapping_review_data(
    primary_df: pd.DataFrame,
    sr_metadata: Dict[str, Any],
    schema_memory: Dict[str, Any],
    dataset_id: str,
) -> Dict[str, Any]:
    """マッピングレビュー用データを構築する。"""
    col_mapping = sr_metadata.get("col_mapping", {})
    reverse_mapping = {v: k for k, v in col_mapping.items()}
    axes = schema_memory.get("axes", {})
    reverse_axes = {v: k for k, v in axes.items()}

    value_cols: List[str] = []
    for sinfo in schema_memory.get("sheets", {}).values():
        value_cols.extend(sinfo.get("value_cols", []))
    value_cols = list(dict.fromkeys(value_cols))

    rows: List[Dict[str, str]] = []
    for col in primary_df.columns:
        original = reverse_mapping.get(col, col)
        role = "➖ その他"
        if col in reverse_axes:
            role = _ROLE_LABELS.get(reverse_axes[col], "📐 軸")
        elif col in value_cols:
            role = "📏 指標列"
        rows.append({
            "列名": col,
            "元の列名": original,
            "データ型": str(primary_df[col].dtype),
            "役割": role,
        })

    return {
        "dataset_id": dataset_id,
        "rows": rows,
        "summary": {
            "subject": sr_metadata.get("subject", "不明"),
            "region": sr_metadata.get("region", "不明"),
            "period": sr_metadata.get("period", "不明"),
            "unit": sr_metadata.get("unit", "不明"),
        },
        "confidence": schema_memory.get("confidence", {}),
    }


def _apply_confirmed_mapping(
    edited_df: "pd.DataFrame",
    pmr: Dict[str, Any],
) -> None:
    """ユーザー確認済みマッピングをデータセットに反映する。"""
    ds_id = pmr["dataset_id"]
    datasets: dict = _get("datasets")
    entry = datasets.get(ds_id)
    if entry is None:
        return

    new_axes: Dict[str, str] = {}
    new_value_cols: List[str] = []

    for _, row in edited_df.iterrows():
        col_name = row["列名"]
        role = row["役割"]
        axis_key = _ROLE_TO_AXIS.get(role)
        if axis_key:
            new_axes[axis_key] = col_name
        elif role == "📏 指標列":
            new_value_cols.append(col_name)

    sm = entry.get("schema_memory") or {}
    sm["axes"] = new_axes
    for _sname, sinfo in sm.get("sheets", {}).items():
        sinfo["value_cols"] = new_value_cols
    entry["schema_memory"] = sm

    datasets[ds_id] = entry
    _set("datasets", datasets)

    _set("confirmed_mapping", {
        "axes": new_axes,
        "value_cols": new_value_cols,
    })
    _set("pending_mapping_review", None)
    _set("mapping_confirmed", True)


# ===========================================================================
# §DS-MERGE  複数データセット結合
# ===========================================================================
# 純粋ロジックは analysis_modules/merge.py に移動済み。
# 後方互換エイリアス。

def _find_merge_keys(df_a, df_b, sm_a=None, sm_b=None):
    return _mod_find_merge_keys(df_a, df_b, sm_a, sm_b)

def _normalize_col_token(col):
    return _mod_normalize_col_token(col)

def _normalize_name_token(name):
    return _mod_normalize_name_token(name)

from analysis_modules.merge import _MERGE_COL_ALIASES as _MERGE_COL_ALIASES

def _normalize_merge_columns(df):
    return _mod_normalize_merge_columns(df)

def _ffill_category_columns(df):
    return _mod_ffill_category_columns(df)

def _safe_suffix(name):
    return _mod_safe_suffix(name)

def _apply_source_suffix(df, keys, source_name):
    return _mod_apply_source_suffix(df, keys, source_name)

def _calc_nonnull_ratio(df):
    return _mod_calc_nonnull_ratio(df)

def _sheet_priority_score(sheet_name):
    return _mod_sheet_priority_score(sheet_name)

def _choose_best_single_sheet(candidates):
    return _mod_choose_best_single_sheet(candidates)

def _coerce_numeric_signal_columns(df):
    return _mod_coerce_numeric_signal_columns(df)

def _is_year_like_scalar(v):
    return _mod_is_year_like_scalar(v)

def _detect_year_axis_by_values(df):
    return _mod_detect_year_axis_by_values(df)

def _heuristic_repair_header_misalignment(df):
    return _mod_heuristic_repair_header_misalignment(df)


def _merge_datasets(ds_ids: List[str]) -> Optional[str]:
    """複数のデータセットを結合し、新しいデータセットとして登録する（UIラッパー）。"""
    datasets = _get("datasets")
    entries = [(did, datasets[did]) for did in ds_ids if did in datasets]
    if len(entries) < 2:
        return None

    # 純粋ロジック呼び出し
    result = _mod_merge_datasets_core(entries)

    if result is None or result.merged_df is None:
        return None

    # UI表示: ログ / 警告
    for msg in result.log_messages:
        st.write(msg)
    for msg in result.warnings:
        st.warning(msg)

    # --- §9.2 結合時: 全ファイルの視覚レポートをマージ ---
    table_entries = [
        (did, e) for did, e in entries if e["kind"] in ("table", "excel")
    ]
    file_reports: dict = _get("visual_context_files")
    for did, entry in table_entries:
        ename = entry.get("name", did)
        _ev = (entry.get("metadata") or {}).get("visual_context", "")
        if _ev and ename not in file_reports:
            file_reports[ename] = _ev
    _set("visual_context_files", file_reports)
    _merged_visual_parts = []
    for fn, rpt in file_reports.items():
        if rpt:
            _merged_visual_parts.append(f"━━━ {fn} の視覚レポート ━━━\n{rpt}")
    if _merged_visual_parts:
        merged_visual = "\n\n".join(_merged_visual_parts)
        _set("visual_context", merged_visual)
        st.session_state["ana_visual_context"] = merged_visual

    ds_id = _register_dataset(
        data=result.merged_df,
        kind="excel",
        name=f"📎 結合: {result.merged_name}",
        sheets=result.all_sheets,
        schema_memory=result.merged_sm,
    )

    _set("merged_dataset_id", ds_id)
    return ds_id


# ===========================================================================
# §SR  意味復元型データ解析 (Semantic Restoration)
# ===========================================================================
# プロンプト定数・純粋ロジックは analysis_modules/semantic_restore.py に移動済み。
# 後方互換エイリアス。

_SR_INFER_PROMPT = _mod_SR_INFER_PROMPT
_SR_MERGE_PROMPT = _mod_SR_MERGE_PROMPT
_SR_DESC_EXTRACT_PROMPT = _mod_SR_DESC_EXTRACT_PROMPT


def _classify_sheet(df, sheet_name="", num_col_threshold=1,
                    num_ratio_threshold=0.3, row_threshold=3):
    return _mod_classify_sheet(df, sheet_name, num_col_threshold,
                               num_ratio_threshold, row_threshold)


def _make_llm_invoke():
    """analysis_modules のLLM関数が必要とする llm_invoke コーラブルを作る。"""
    def _invoke(messages):
        llm = _get_llm()
        resp = llm.invoke(messages)
        return resp.content
    return _invoke


def _llm_extract_description_context(filename, sheet_name, df, max_chars=800):
    return _mod_llm_extract_description_context(
        filename, sheet_name, df, _make_llm_invoke(), max_chars
    )


def _llm_infer_sheet_metadata(filename, sheet_name, df, semantic_context=None):
    return _mod_llm_infer_sheet_metadata(
        filename, sheet_name, df, _make_llm_invoke(), semantic_context
    )


def _llm_judge_merge(sheets_meta):
    return _mod_llm_judge_merge(sheets_meta, _make_llm_invoke())


def _normalize_column_names(df, col_mapping):
    return _mod_normalize_column_names(df, col_mapping)


def _auto_merge_sheets(
    sheet_dfs: Dict[str, pd.DataFrame],
    sheets_meta: List[Dict[str, Any]],
    merge_info: Dict[str, Any],
) -> Optional[pd.DataFrame]:
    """§SR-3: 共通キーで複数シートを自動統合する（UIラッパー）。"""
    merged_df, logs, warnings = _mod_auto_merge_sheets_core(
        sheet_dfs, sheets_meta, merge_info
    )
    for msg in logs:
        st.write(msg)
    for msg in warnings:
        st.warning(msg)
    return merged_df


# ===========================================================================
# §9  Gemini 視覚ルート — 最強の軍師アーキテクチャ (SPEC §9.2)
#     【現在】AI Studio (APIキー) + File API 方式
# ===========================================================================
#
# ── 旧 Vertex AI 方式（コメントアウトで保存）────────────────────────────
# def _get_gemini_client():  # Vertex AI / credentials.json 認証
#     from google.genai import Client; import json
#     cred_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "credentials.json")
#     if os.path.isfile(cred_path):
#         os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = cred_path
#     with open(cred_path, encoding="utf-8") as f:
#         project_id = json.load(f).get("project_id", "dx-portal-production")
#     # asia-northeast1 は gemini-1.5-flash 未対応のため us-central1 を使用
#     return Client(vertexai=True, project=project_id, location="us-central1")
#
# response = client.models.generate_content(
#     model="gemini-1.5-flash",
#     contents=[types.Part.from_bytes(data=file_bytes, mime_type=mime_type), prompt]
# )
# ─────────────────────────────────────────────────────────────────────────


def _get_mime_type(filename: str) -> str:
    return _mod_get_mime_type(filename)


def _gemini_vision_guided_parsing(file_bytes: bytes, filename: str) -> str:
    """Gemini API でファイルを視覚解析する（UIラッパー）。"""
    api_key = os.environ.get("GEMINI_API_KEY", "")

    result: _GeminiVisionResult = _mod_gemini_vision_parse_core(
        file_bytes, filename, api_key
    )

    # UI表示
    for msg in result.log_messages:
        st.write(msg)
    for msg in result.warnings:
        st.warning(msg)
    for msg in result.errors:
        st.error(msg)

    # セッション永続化
    if result.report_text:
        file_reports: dict = _get("visual_context_files")
        file_reports[filename] = result.report_text
        _set("visual_context_files", file_reports)

        merged_parts = []
        for fn, rpt in file_reports.items():
            merged_parts.append(f"━━━ {fn} の視覚レポート ━━━\n{rpt}")
        merged_report = "\n\n".join(merged_parts)
        _set("visual_context", merged_report)
        st.session_state["ana_visual_context"] = merged_report

    return result.report_text


# 後方互換エイリアス
_extract_visual_context_gemini = _gemini_vision_guided_parsing


def _extract_json_from_text(text):
    return _mod_extract_json_from_text(text)


def _normalize_header_value(v):
    return _mod_normalize_header_value(v)


def _resolve_sheet_header_idx(header_spec, sheet_name):
    return _mod_resolve_sheet_header_idx(header_spec, sheet_name)


def _semantic_restore_excel(
    raw_bytes: bytes,
    engine: str,
    filename: str,
    visual_context_text: str = "",
    progress_callback=None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """§SR メイン: Excel ファイルを意味復元する（UIラッパー）。"""
    result: _SemanticRestoreResult = _mod_semantic_restore_excel_core(
        raw_bytes=raw_bytes,
        engine=engine,
        filename=filename,
        llm_invoke=_make_llm_invoke(),
        visual_context_text=visual_context_text,
        progress_callback=progress_callback,
    )

    # UI表示
    for msg in result.log_messages:
        st.write(msg)
    for msg in result.warnings:
        st.warning(msg)

    return result.df, result.metadata


def _semantic_restore_csv(df, filename):
    return _mod_semantic_restore_csv(df, filename, _make_llm_invoke())


def _format_meta_message(metadata, name):
    return _mod_format_meta_message(metadata, name)

    return "\n".join(lines)


# ===========================================================================
# §5  内部分析モード選択
# ===========================================================================

_MODE_KEYWORDS: Dict[str, List[str]] = {
    "marketing": [
        "売上", "利益", "LTV", "顧客", "購入", "売",
        "客単価", "ROAS", "CPA", "CVR", "コンバージョン",
        "広告", "キャンペーン", "リード", "商談",
        "revenue", "sales", "profit", "customer",
    ],
    "ops": [
        "工数", "時間", "担当", "完了", "ステータス",
        "タスク", "進捗", "納期", "稼働", "残業",
        "生産", "歩留", "効率", "コスト", "プロジェクト",
        "hours", "tasks", "status", "deadline",
    ],
    "medical": [
        "来院", "患者", "予約", "診療", "処方", "受診",
        "罹患", "死亡", "ASR", "検診", "精検", "がん",
        "疾患", "治療", "入院", "外来", "待ち時間",
    ],
    "survey": [
        "満足度", "アンケート", "NPS", "回答", "評価", "スコア",
        "設問", "選択肢", "自由記述", "フィードバック",
        "satisfaction", "survey", "rating", "score",
    ],
    "hr": [
        "社員", "従業員", "採用", "離職", "勤怠", "人事",
        "給与", "部署", "異動", "有給", "休暇",
        "employee", "headcount", "turnover", "attrition",
    ],
}


# ===========================================================================
# §QP  意味理解型クエリパイプライン (Schema Memory + Query Plan)
# ===========================================================================
#
# 取込み直後に schema_memory（意味メモ）を生成し、
# 質問時は query_plan → Python実行 → LLM文章化 の3段階で回答する。
# LLMには集計・数値計算を一切させず、Pythonの確定値のみを文章化させる。
# ===========================================================================

# ===========================================================================
# §TH  型ハードニング前処理 (Type Hardening)
# ===========================================================================
# 列意味理解の前に、型推定・単位抽出・欠損ポリシーを確定させる。
# ここが曖昧だと「正しい計算を間違った土台で実行」する。
# ===========================================================================

_UNIT_PATTERNS: Dict[str, re.Pattern] = {
    "円":   re.compile(r"[（\(]?円[）\)]?$|金額|売上|revenue|price|cost|amount", re.I),
    "%":    re.compile(r"[（\(]?[%％][）\)]?$|割合|率|ratio|percent", re.I),
    "人":   re.compile(r"[（\(]?人[）\)]?$|人口|人数|head.?count|population", re.I),
    "件":   re.compile(r"[（\(]?件[）\)]?$|件数|count$|number$", re.I),
    "kg":   re.compile(r"[（\(]?kg[）\)]?$|重量|weight", re.I),
    "per100k": re.compile(r"per.?100|10万|10万人", re.I),
}

_NUMERIC_COMMA_RE = re.compile(r"^[+-]?[\d,]+\.?\d*$")
_DATE_HEURISTIC_RE = re.compile(
    r"^\d{4}[/\-年]\d{1,2}[/\-月](\d{1,2}日?)?$"
    r"|^\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}$"
)


def _harden_column_types(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """列ごとに型推定・変換・単位抽出・欠損ポリシーを確定する。

    Returns:
        df_hardened: 型変換済み DataFrame（元DFは変更しない）
        col_meta: {col_name: {
            "original_dtype": str,
            "hardened_dtype": str,
            "unit": str,           # "", "円", "%", "人", "件", "kg", "per100k"
            "missing_rate": float,
            "missing_policy": str, # "exclude" | "zero_fill" | "interpolate" | "as_is"
            "conversion_applied": str | None,  # "comma_numeric" | "datetime" | None
            "confidence": float,   # 0.0-1.0 型推定の確信度
        }}
    """
    df_out = df.copy()
    col_meta: Dict[str, Dict[str, Any]] = {}

    for col in df_out.columns:
        series = df_out[col]
        orig_dtype = str(series.dtype)
        unit = ""
        conversion = None
        confidence = 0.9  # デフォルト高信頼
        missing_rate = float(series.isna().mean())

        # --- 単位推定（列名ベース） ---
        col_str = str(col).strip()
        for u_name, u_pat in _UNIT_PATTERNS.items():
            if u_pat.search(col_str):
                unit = u_name
                break

        # --- object 列の型推定 ---
        if series.dtype == "object":
            non_null = series.dropna()
            if len(non_null) == 0:
                confidence = 0.1
            else:
                sample = non_null.head(100)

                # (1) カンマ付き数値 ("1,234" → 1234)
                comma_match_rate = sample.apply(
                    lambda x: bool(_NUMERIC_COMMA_RE.match(str(x).strip()))
                ).mean()
                if comma_match_rate >= 0.7:
                    try:
                        df_out[col] = pd.to_numeric(
                            series.astype(str).str.replace(",", "", regex=False),
                            errors="coerce",
                        )
                        conversion = "comma_numeric"
                        confidence = min(1.0, comma_match_rate)
                    except Exception:
                        pass

                # (2) 日付文字列 → datetime
                elif not conversion:
                    date_match_rate = sample.apply(
                        lambda x: bool(_DATE_HEURISTIC_RE.match(str(x).strip()))
                    ).mean()
                    if date_match_rate >= 0.6:
                        try:
                            df_out[col] = pd.to_datetime(series, errors="coerce")
                            conversion = "datetime"
                            confidence = min(1.0, date_match_rate)
                        except Exception:
                            pass

                # (3) 純数値文字列（カンマなし "123.4"）
                elif not conversion:
                    try:
                        numeric_test = pd.to_numeric(sample, errors="coerce")
                        numeric_rate = numeric_test.notna().mean()
                        if numeric_rate >= 0.8:
                            df_out[col] = pd.to_numeric(series, errors="coerce")
                            conversion = "plain_numeric"
                            confidence = min(1.0, numeric_rate)
                    except Exception:
                        pass

                # (4) カテゴリ列（変換なし）
                if not conversion:
                    n_unique = non_null.nunique()
                    if n_unique <= 50:
                        confidence = 0.95  # 明確なカテゴリ
                    else:
                        confidence = 0.7  # 高カーディナリティtext

        # 数値列で単位が列名から取れなかった場合、値域から推定
        if not unit and pd.api.types.is_numeric_dtype(df_out[col]):
            non_null_vals = df_out[col].dropna()
            if len(non_null_vals) > 0:
                _max = non_null_vals.max()
                _min = non_null_vals.min()
                if 0 <= _min and _max <= 100:
                    # 0-100 範囲 → % の可能性
                    if "率" in col_str or "割" in col_str or "%" in col_str:
                        unit = "%"
                elif _max > 10000:
                    if "円" in col_str or "金額" in col_str:
                        unit = "円"

        # --- 欠損ポリシー ---
        if missing_rate == 0:
            missing_policy = "as_is"
        elif missing_rate > 0.5:
            missing_policy = "exclude"  # 半分以上欠損は除外推奨
        elif pd.api.types.is_numeric_dtype(df_out[col]):
            missing_policy = "exclude"  # 数値は安易にゼロ埋めしない
        else:
            missing_policy = "exclude"

        col_meta[col] = {
            "original_dtype": orig_dtype,
            "hardened_dtype": str(df_out[col].dtype),
            "unit": unit,
            "missing_rate": round(missing_rate, 4),
            "missing_policy": missing_policy,
            "conversion_applied": conversion,
            "confidence": round(confidence, 2),
        }

    # ログ出力: 変換が入った列だけ
    converted = {c: m for c, m in col_meta.items() if m["conversion_applied"]}
    if converted:
        logger.info(
            "TypeHardening: %d cols converted: %s",
            len(converted),
            {c: f"{m['original_dtype']}→{m['hardened_dtype']} ({m['conversion_applied']})"
             for c, m in converted.items()},
        )

    return df_out, col_meta


# --- schema_memory 推定用パターン ---
_SM_ROLE_PATTERNS: Dict[str, re.Pattern] = {
    "count": re.compile(
        r"罹患数|件数|number$|^n$|患者数|count|incidence|症例数|死亡数",
        re.IGNORECASE,
    ),
    "rate": re.compile(
        r"罹患率|rate$|割合|粗率|比率",
        re.IGNORECASE,
    ),
    "asr": re.compile(
        r"年齢調整|asr|age.?adjust|標準化",
        re.IGNORECASE,
    ),
    "population": re.compile(
        r"^人口$|population|^pop$",
        re.IGNORECASE,
    ),
}

_SM_AXIS_PATTERNS: Dict[str, re.Pattern] = {
    "prefecture": re.compile(
        r"都道府県|pref|prefecture|地域[名コ]?",
        re.IGNORECASE,
    ),
    "year": re.compile(
        r"^年$|診断年|^year$|年度|年次|^yr$",
        re.IGNORECASE,
    ),
    "sex": re.compile(
        r"^性別?$|^sex$|^gender$",
        re.IGNORECASE,
    ),
    "age": re.compile(
        r"^年齢$|年齢階級|^age|age.?group|age.?class",
        re.IGNORECASE,
    ),
    "site": re.compile(
        r"部位|^site$|がん種|部位コード",
        re.IGNORECASE,
    ),
}


def _sm_detect_sheet_info(
    sheet_name: str,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """シート1枚に対してルールベースで列役割・軸候補を検出する。"""
    cols = df.columns.tolist()

    # Value column role detection
    value_cols: Dict[str, str] = {}
    for col in cols:
        col_str = str(col).strip()
        for role, pat in _SM_ROLE_PATTERNS.items():
            if pat.search(col_str):
                value_cols[col] = role
                break

    # Axis detection
    detected_axes: Dict[str, str] = {}
    for col in cols:
        col_str = str(col).strip()
        for axis, pat in _SM_AXIS_PATTERNS.items():
            if pat.search(col_str) and axis not in detected_axes:
                detected_axes[axis] = col
                break

    # 全年齢列の検出（横持ち対応）
    zennen_cols = [c for c in cols if _is_zennen_col(c)]

    # Sheet role from sheet name
    sheet_role = "unknown"
    sname_lower = sheet_name.lower()
    for role, pat in _SM_ROLE_PATTERNS.items():
        if pat.search(sname_lower):
            sheet_role = role
            break
    if sheet_role == "unknown":
        if re.search(r"number|罹患|件数|死亡|count", sname_lower, re.I):
            sheet_role = "count"
        elif re.search(r"rate|率", sname_lower, re.I):
            sheet_role = "rate"
        elif re.search(r"asr|調整", sname_lower, re.I):
            sheet_role = "asr"
        elif re.search(r"pop|人口", sname_lower, re.I):
            sheet_role = "population"

    # National value detection
    national_values: List[str] = []
    for col in cols:
        if df[col].dtype == "object":
            for v in df[col].dropna().unique()[:200]:
                v_str = str(v).strip()
                if _AGGREGATE_REGION_RE.match(v_str):
                    national_values.append(v_str)
                    break

    # Default filter values
    defaults: Dict[str, str] = {}
    if "sex" in detected_axes:
        sex_col = detected_axes["sex"]
        if df[sex_col].dtype == "object":
            uniq = df[sex_col].dropna().unique().tolist()
            for candidate in ["総数", "計", "Total", "Both"]:
                if candidate in uniq:
                    defaults["sex"] = candidate
                    break
    if "site" in detected_axes:
        site_col = detected_axes["site"]
        if df[site_col].dtype == "object":
            uniq = df[site_col].dropna().unique().tolist()
            for candidate in ["全部位", "全体", "All sites", "Total"]:
                if candidate in uniq:
                    defaults["site"] = candidate
                    break
    if "age" in detected_axes:
        age_col = detected_axes["age"]
        if df[age_col].dtype == "object":
            uniq = df[age_col].dropna().unique().tolist()
            for candidate in ["全年齢", "全体", "Total", "All ages"]:
                if candidate in uniq:
                    defaults["age"] = candidate
                    break

    return {
        "sheet_name": sheet_name,
        "columns": cols,
        "dtypes": {str(c): str(df[c].dtype) for c in cols},
        "n_rows": len(df),
        "n_cols": len(cols),
        "value_cols": value_cols,
        "zennen_cols": zennen_cols,
        "detected_axes": detected_axes,
        "defaults": defaults,
        "sheet_role": sheet_role,
        "national_values": list(set(national_values)),
    }


def _infer_schema_memory(
    dataset_obj: Dict[str, Any],
) -> Dict[str, Any]:
    """
    データセット取込み直後に「意味メモ(schema_memory)」を生成する。

    A. ルールベースで候補抽出（Python側）
    B. LLMで最終ラベル付け（データ全件は渡さない）
    C. schema_memory を返す

    永続化なし（session_state のみ）。
    """
    kind = dataset_obj["kind"]
    if kind == "excel":
        sheets: Dict[str, pd.DataFrame] = dataset_obj.get(
            "sheets",
            {"_single": dataset_obj["data"]} if dataset_obj.get("data") is not None else {},
        )
    elif kind == "table":
        sheets = {"_single": dataset_obj["data"]}
    else:
        return {}

    # ---- §TH 型ハードニング: 各シートの型推定・単位抽出・欠損ポリシーを先に確定 ----
    all_col_meta: Dict[str, Dict[str, Any]] = {}  # {sheet_name: col_meta}
    for sname, sdf in list(sheets.items()):
        hardened_df, col_meta = _harden_column_types(sdf)
        sheets[sname] = hardened_df  # 型変換済みDFで置き換え
        all_col_meta[sname] = col_meta
    # dataset_obj の data も更新（メインDFが _single の場合）
    if "_single" in sheets and kind == "table":
        dataset_obj["data"] = sheets["_single"]

    # ---- A. ルールベースで候補抽出 ----
    sheets_info: Dict[str, Dict[str, Any]] = {}
    for sname, sdf in sheets.items():
        sheets_info[sname] = _sm_detect_sheet_info(sname, sdf)

    # 全シートにわたる軸統合
    all_axes: Dict[str, str] = {}
    all_defaults: Dict[str, str] = {}
    all_national: List[str] = []
    for _sname, info in sheets_info.items():
        for axis, col in info["detected_axes"].items():
            if axis not in all_axes:
                all_axes[axis] = col
        for k, v in info["defaults"].items():
            if k not in all_defaults:
                all_defaults[k] = v
        all_national.extend(info["national_values"])
    all_national = list(set(all_national))

    # ---- B. LLMで最終ラベル付け ----
    llm_input_parts: List[str] = []
    for sname, info in sheets_info.items():
        sdf = sheets[sname]
        part = f"## シート「{sname}」（{info['n_rows']}行 × {info['n_cols']}列）\n"
        part += f"列名: {info['columns']}\n"
        part += f"型: {info['dtypes']}\n"
        for col in info["columns"][:15]:
            if sdf[col].dtype == "object":
                top10 = sdf[col].value_counts().head(10).index.tolist()
                part += f"  {col} ユニーク値top10: {top10}\n"
        metric_cols_for_sample = list(info["value_cols"].keys())
        for c in info["zennen_cols"]:
            if c not in metric_cols_for_sample:
                metric_cols_for_sample.append(c)
        if metric_cols_for_sample:
            sample_cols = list(info["detected_axes"].values()) + metric_cols_for_sample
            sample_cols = [c for c in sample_cols if c in sdf.columns]
            if sample_cols:
                part += f"先頭3行（主要列のみ）:\n{sdf[sample_cols].head(3).to_string(index=False)}\n"
        part += (
            f"ルール推定: role={info['sheet_role']}, "
            f"value_cols={info['value_cols']}, axes={info['detected_axes']}\n"
        )
        if info["national_values"]:
            part += f"全国行候補: {info['national_values']}\n"
        if info["defaults"]:
            part += f"デフォルト: {info['defaults']}\n"
        llm_input_parts.append(part)

    llm_prompt = (
        "以下のExcelデータのシート構造を分析し、意味ラベルをJSON形式で返してください。\n\n"
        + "\n".join(llm_input_parts)
        + "\n\n"
        "以下のJSON形式で返却してください（```json ... ``` で囲むこと）:\n"
        "{\n"
        '  "sheets": {\n'
        '    "シート名": {"role": "count|rate|asr|population|unknown", '
        '"value_cols": ["列名"], "unit": "string"},\n'
        '    ...\n'
        '  },\n'
        '  "axes": {"prefecture": "列名", "year": "列名", '
        '"sex": "列名", "site": "列名", "age": "列名"},\n'
        '  "defaults": {"sex": "総数", "site": "全部位"},\n'
        '  "special": {"national_values": ["全国"]},\n'
        '  "notes": ["メモ"],\n'
        '  "confidence": {"sheets": 0.9, "axes": 0.85}\n'
        "}\n\n"
        "ルール:\n"
        "- ルール推定の結果を参考にしつつ、列名・ユニーク値の意味から最終判定すること。\n"
        "- 不明な場合は role=unknown とすること。\n"
        "- axes に該当しない軸は省略可。\n"
        "- value_cols は各シートで「指標値として使うべき列」を指定すること。\n"
        "- 全年齢列がある場合は優先指定してよいが、列名サフィックス(_x/_y)は優先しないこと。\n"
        "- unit は「件」「per100k」「%」「人」等。不明なら空文字。\n"
    )

    llm_schema: Dict[str, Any] = {}
    try:
        llm = _get_llm()
        resp = llm.invoke([
            {
                "role": "system",
                "content": (
                    "あなたはデータ構造分析の専門家です。"
                    "JSON形式で正確に返答してください。"
                ),
            },
            {"role": "user", "content": llm_prompt},
        ])
        raw = resp.content
        json_match = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
        if json_match:
            raw = json_match.group(1)
        else:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                raw = json_match.group(0)
        llm_schema = json.loads(raw)
    except Exception as e:
        logger.warning(f"Schema memory LLM labeling failed: {e}")

    # ---- C. schema_memory 構築 ----
    final_sheets: Dict[str, Dict] = {}
    for sname, info in sheets_info.items():
        llm_sheet = llm_schema.get("sheets", {}).get(sname, {})
        role = llm_sheet.get("role") or info["sheet_role"]
        value_cols_list = llm_sheet.get("value_cols") or list(info["value_cols"].keys())
        unit = llm_sheet.get("unit", "")
        if info["zennen_cols"]:
            for zc in info["zennen_cols"]:
                if zc not in value_cols_list:
                    value_cols_list.insert(0, zc)
        final_sheets[sname] = {
            "role": role,
            "value_cols": value_cols_list,
            "unit": unit,
            "columns": info["columns"],
            "n_rows": info["n_rows"],
            "detected_axes": info["detected_axes"],
            "defaults": info["defaults"],
            "national_values": info["national_values"],
        }

    llm_axes = llm_schema.get("axes", {})
    final_axes: Dict[str, str] = {}
    for axis_type in ("prefecture", "year", "sex", "age", "site"):
        if llm_axes.get(axis_type):
            final_axes[axis_type] = llm_axes[axis_type]
        elif all_axes.get(axis_type):
            final_axes[axis_type] = all_axes[axis_type]

    llm_defaults = llm_schema.get("defaults", {})
    final_defaults = {**all_defaults, **llm_defaults}

    llm_special = llm_schema.get("special", {})
    final_national = llm_special.get("national_values", all_national)
    if not final_national:
        final_national = ["全国"]

    schema_memory: Dict[str, Any] = {
        "sheets": final_sheets,
        "axes": final_axes,
        "defaults": final_defaults,
        "special": {"national_values": final_national},
        "notes": llm_schema.get("notes", []),
        "confidence": llm_schema.get("confidence", {"sheets": 0.5, "axes": 0.5}),
    }

    # --- §TH-V 自己検証: LLMラベルの妥当性をPythonで検証 ---
    _verify_warnings: List[str] = []
    for sname, sinfo in final_sheets.items():
        sdf = sheets.get(sname)
        if sdf is None or not isinstance(sdf, pd.DataFrame):
            continue
        role = sinfo.get("role", "unknown")
        for vc in sinfo.get("value_cols", []):
            if vc not in sdf.columns:
                _verify_warnings.append(
                    f"シート「{sname}」: value_col「{vc}」が実際の列に存在しません → 除外"
                )
                sinfo["value_cols"] = [v for v in sinfo["value_cols"] if v != vc]
                continue
            if not pd.api.types.is_numeric_dtype(sdf[vc]):
                _verify_warnings.append(
                    f"シート「{sname}」: value_col「{vc}」が数値型ではありません"
                    f"（dtype={sdf[vc].dtype}）→ 信頼度低下"
                )
                schema_memory["confidence"]["sheets"] = min(
                    schema_memory["confidence"].get("sheets", 0.5), 0.3
                )
            # role="rate" なのに値が 100 超 → count の可能性
            if role == "rate":
                non_null = pd.to_numeric(sdf[vc], errors="coerce").dropna()
                if len(non_null) > 0 and non_null.max() > 1000:
                    _verify_warnings.append(
                        f"シート「{sname}」: role=rate だが最大値={non_null.max():.0f}"
                        f" → count の可能性。role を count に修正"
                    )
                    sinfo["role"] = "count"
            # role="count" なのに値が 0-1 範囲 → rate の可能性
            if role == "count":
                non_null = pd.to_numeric(sdf[vc], errors="coerce").dropna()
                if len(non_null) > 0 and non_null.max() <= 1.0 and non_null.min() >= 0:
                    _verify_warnings.append(
                        f"シート「{sname}」: role=count だが値域=[{non_null.min():.3f}, {non_null.max():.3f}]"
                        f" → rate の可能性。role を rate に修正"
                    )
                    sinfo["role"] = "rate"
                    sinfo["unit"] = sinfo.get("unit", "") or "%"
    # axes 検証: 指定列が実在するか
    for ax_key, ax_col in list(final_axes.items()):
        found = False
        for sname, sdf in sheets.items():
            if isinstance(sdf, pd.DataFrame) and ax_col in sdf.columns:
                found = True
                break
        if not found:
            _verify_warnings.append(
                f"軸「{ax_key}」の列「{ax_col}」がどのシートにも存在しません → 除外"
            )
            del final_axes[ax_key]
            schema_memory["confidence"]["axes"] = min(
                schema_memory["confidence"].get("axes", 0.5), 0.3
            )
    schema_memory["axes"] = final_axes
    if _verify_warnings:
        schema_memory["verify_warnings"] = _verify_warnings
        logger.warning("SchemaMemory自己検証: %s", _verify_warnings)

    # --- §v1.0 §3 dims 候補 (sex/site/age) を信頼度付きで列挙 ---
    _dims: List[Dict[str, Any]] = []
    _dim_types = {"sex": "性別", "site": "部位・カテゴリ", "age": "年齢"}
    for _dt_key, _dt_label in _dim_types.items():
        _dt_col = final_axes.get(_dt_key, "")
        _dt_conf = 0.0
        if _dt_col:
            # LLM と ルールベース双方で検出 → 高信頼
            _llm_hit = bool(llm_axes.get(_dt_key))
            _rule_hit = bool(all_axes.get(_dt_key))
            if _llm_hit and _rule_hit:
                _dt_conf = 0.95
            elif _llm_hit or _rule_hit:
                _dt_conf = 0.7
            else:
                _dt_conf = 0.4
        _dims.append({
            "type": _dt_key,
            "label": _dt_label,
            "col": _dt_col,
            "detected": bool(_dt_col),
            "confidence": _dt_conf,
        })
    schema_memory["dims"] = _dims

    # --- §TH 型ハードニング結果を schema_memory に格納 ---
    schema_memory["col_meta"] = all_col_meta

    logger.info(
        "schema_memory generated: sheets=%s axes=%s defaults=%s dims=%s col_meta_sheets=%s",
        list(final_sheets.keys()),
        final_axes,
        final_defaults,
        [(d["type"], d["detected"], d["confidence"]) for d in _dims],
        list(all_col_meta.keys()),
    )
    return schema_memory


def _build_schema_summary_text(sm: Dict[str, Any]) -> str:
    """schema_memory からユーザー向けのデータ要約テキストを生成する。

    表示例:
        都道府県別がん罹患数データ（2016–2021年）
        指標: 全年齢罹患数
        地域: 都道府県
    """
    if not sm:
        return ""
    lines: List[str] = []

    # --- シート概要 ---
    sheets = sm.get("sheets", {})
    axes = sm.get("axes", {})
    defaults = sm.get("defaults", {})

    # タイトル行: role + 年範囲
    roles = [si.get("role", "") for si in sheets.values() if si.get("role")]
    title_parts: List[str] = []
    if roles:
        title_parts.append(roles[0])
    # 年範囲
    year_col = axes.get("year")
    if year_col:
        # defaults から年範囲を推定
        for sinfo in sheets.values():
            d_axes = sinfo.get("detected_axes", {})
            if year_col in sinfo.get("columns", []):
                # n_rows だけでは分からないので notes から推定
                pass
    # notes にある場合
    notes = sm.get("notes", [])
    if notes:
        for n in notes:
            if isinstance(n, str) and n.strip():
                title_parts.append(n.strip())
                break
    if title_parts:
        lines.append(" — ".join(title_parts))

    # 指標列
    value_cols_all: List[str] = []
    for sinfo in sheets.values():
        value_cols_all.extend(sinfo.get("value_cols", []))
    if value_cols_all:
        lines.append(f"📏 **指標:** {', '.join(dict.fromkeys(value_cols_all))}")
    if defaults.get("value_col"):
        lines.append(f"📌 **既定指標:** {defaults['value_col']}")

    # 軸
    axis_labels = {
        "prefecture": "🗾 地域",
        "year": "📅 年次",
        "sex": "⚤ 性別",
        "age": "🎂 年齢",
        "site": "🏷️ 部位",
    }
    for ax_type, ax_col in axes.items():
        label = axis_labels.get(ax_type, ax_type)
        lines.append(f"{label}: {ax_col}")

    # シート数
    if len(sheets) > 1:
        sheet_names = list(sheets.keys())
        lines.append(f"📊 **シート:** {', '.join(sheet_names)}")

    return "\n\n".join(lines) if lines else ""


# ===========================================================================
# §SP  SchemaProfile — セッション内データプロファイル (v1.1)
# ===========================================================================

def _build_schema_profile(
    dataset_obj: Dict[str, Any],
    schema_memory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """SchemaProfile を構築する。

    schema_memory + DataFrame から:
      - available_axes / available_metrics
      - sheet_catalog（各シートの軸列・指標列・行数・ユニーク数）
      - canonical_axis_map (pref/year/sex/site/age の正規列名マッピング)
    を返す。セッション内で保持し、resolve_best_metric_and_sheet 等が参照する。
    """
    sm = schema_memory or dataset_obj.get("schema_memory") or {}
    kind = dataset_obj.get("kind", "table")

    if kind == "excel":
        sheets = dataset_obj.get("sheets", {})
    elif kind == "table":
        sheets = {"_single": dataset_obj.get("data", pd.DataFrame())}
    else:
        return {"available_axes": {}, "available_metrics": {}, "sheet_catalog": {},
                "canonical_axis_map": {}}

    axes = sm.get("axes", {})

    # --- canonical_axis_map ---
    canonical_axis_map: Dict[str, str] = {}
    for axis_key in ("prefecture", "year", "sex", "site", "age"):
        col = axes.get(axis_key)
        if col:
            canonical_axis_map[axis_key] = col

    # フォールバック: year は列名で取れなくても、列値が年(2010-2030)なら採用
    if "year" not in canonical_axis_map:
        for _sn, _sdf in sheets.items():
            if not isinstance(_sdf, pd.DataFrame) or _sdf.empty:
                continue
            _yc = _detect_year_axis_by_values(_sdf)
            if _yc and _yc in _sdf.columns:
                canonical_axis_map["year"] = _yc
                break

    # --- sheet_catalog ---
    sheet_catalog: Dict[str, Dict[str, Any]] = {}
    sm_sheets = sm.get("sheets", {})
    for sname, sdf in sheets.items():
        if not isinstance(sdf, pd.DataFrame) or sdf.empty:
            continue
        si = sm_sheets.get(sname, {})
        value_cols = si.get("value_cols", [])
        role = si.get("role", "unknown")
        axis_cols = {}
        for ax_key, ax_col in canonical_axis_map.items():
            if ax_col in sdf.columns:
                uniq = int(sdf[ax_col].nunique())
                axis_cols[ax_key] = {"col": ax_col, "n_unique": uniq}

        metric_info = []
        for vc in value_cols:
            if vc in sdf.columns:
                mt = _classify_metric_type(vc)
                metric_info.append({"col": vc, "type": mt})

        sheet_catalog[sname] = {
            "role": role,
            "n_rows": len(sdf),
            "n_cols": len(sdf.columns),
            "axis_cols": axis_cols,
            "metric_cols": metric_info,
            "columns": sdf.columns.tolist(),
        }

    # --- available_axes / available_metrics ---
    available_axes: Dict[str, bool] = {
        ax: bool(canonical_axis_map.get(ax)) for ax in
        ("prefecture", "year", "sex", "site", "age")
    }
    available_metrics: Dict[str, bool] = {"asr": False, "rate": False, "count": False}
    for cat in sheet_catalog.values():
        for mi in cat.get("metric_cols", []):
            mt = mi["type"]
            if mt in ("asr", "asrW", "asrJ"):
                available_metrics["asr"] = True
            elif mt == "rate":
                available_metrics["rate"] = True
            else:
                available_metrics["count"] = True

    return {
        "available_axes": available_axes,
        "available_metrics": available_metrics,
        "sheet_catalog": sheet_catalog,
        "canonical_axis_map": canonical_axis_map,
    }


def resolve_best_metric_and_sheet(
    schema_profile: Dict[str, Any],
    intent: str,
    required_axes: Optional[List[str]] = None,
    dataset_obj: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """指標自動最適化: count→rate→asrへ自動切替して strong 判定へ。

    優先順位: asr（最優先）> rate > count
    required_axes の列が揃い join 可能かを判定する。

    Returns:
        metric_selected: str  — 選択された指標タイプ
        metric_col: str       — 選択された列名
        metric_sheet: str     — 選択されたシート名
        metric_reason: str    — 選択理由
        axis_compatibility: bool
        root_evidence_level: str
        candidates: list      — 全候補
    """
    catalog = schema_profile.get("sheet_catalog", {})
    avail_metrics = schema_profile.get("available_metrics", {})
    canon_map = schema_profile.get("canonical_axis_map", {})
    req_axes = required_axes or []

    # 全候補を収集
    candidates: List[Dict[str, Any]] = []
    for sname, scat in catalog.items():
        for mi in scat.get("metric_cols", []):
            mt = mi["type"]
            if mt in ("asrW", "asrJ"):
                mt_rank = "asr"
            else:
                mt_rank = mt
            # 軸互換チェック
            compat = True
            missing = []
            for ax in req_axes:
                if ax not in scat.get("axis_cols", {}):
                    compat = False
                    missing.append(ax)
            candidates.append({
                "sheet": sname,
                "col": mi["col"],
                "type": mi["type"],
                "type_rank": mt_rank,
                "axis_compatible": compat,
                "missing_axes": missing,
                "n_rows": scat.get("n_rows", 0),
            })

    # 優先度: asr > rate > count、互換あり優先
    _pri = {"asr": 0, "rate": 1, "count": 2}
    candidates.sort(key=lambda c: (
        0 if c["axis_compatible"] else 1,
        _pri.get(c["type_rank"], 9),
    ))

    if not candidates:
        return {
            "metric_selected": "count",
            "metric_col": None,
            "metric_sheet": None,
            "metric_reason": "指標列が見つかりません",
            "axis_compatibility": False,
            "root_evidence_level": "insufficient",
            "candidates": [],
        }

    best = candidates[0]

    # evidence_level 算出
    mt = best["type_rank"]
    has_rate_or_asr = mt in ("asr", "rate")
    has_year = schema_profile.get("available_axes", {}).get("year", False)
    has_region = schema_profile.get("available_axes", {}).get("prefecture", False)
    if has_rate_or_asr and best["axis_compatible"]:
        ev_level = "strong"
    elif not has_rate_or_asr and has_region and has_year:
        ev_level = "medium"
    elif best["axis_compatible"]:
        ev_level = "medium"
    else:
        ev_level = "weak"

    return {
        "metric_selected": best["type"],
        "metric_col": best["col"],
        "metric_sheet": best["sheet"],
        "metric_reason": (
            f"優先度 {best['type']}（{'軸互換OK' if best['axis_compatible'] else '軸互換NG: ' + str(best['missing_axes'])}）"
        ),
        "axis_compatibility": best["axis_compatible"],
        "root_evidence_level": ev_level,
        "candidates": candidates,
    }


# ===========================================================================
# §DQR  DataQualityReport — 実務品質ゲート (v1.1)
# ===========================================================================

def build_quality_report(
    df: pd.DataFrame,
    schema_profile: Dict[str, Any],
    intent: str,
    schema_memory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """解析前のデータ品質チェック。blockerがあれば停止する。

    Returns:
        blockers: list[str]           — 致命的問題（解析停止）
        warnings: list[str]           — 注意事項（続行可能）
        suggested_actions: list[str]  — ユーザーへの推奨行動
        quality_score: str            — "pass" / "warn" / "block"
    """
    blockers: List[str] = []
    warnings: List[str] = []
    suggested_actions: List[str] = []

    sm = schema_memory or {}
    axes = sm.get("axes", {}) if sm else {}
    avail_axes = schema_profile.get("available_axes", {})
    avail_metrics = schema_profile.get("available_metrics", {})
    catalog = schema_profile.get("sheet_catalog", {})

    # --- blocker チェック ---
    # 空の DataFrame
    if df is None or (isinstance(df, pd.DataFrame) and (df.empty or len(df) == 0)):
        blockers.append("データが空です。解析対象のデータが含まれていません。")
        suggested_actions.append("有効なデータを含むファイルをアップロードしてください。")

    # 年次推移が必要なのに年列が無い
    _year_intents = {"trend_summary", "topn_trend", "trend", "strategy_suggest",
                     "general_analysis"}
    if intent in _year_intents and not avail_axes.get("year"):
        # フォールバック: 列名ではなく列値から年次列を推定
        _fallback_year = _detect_year_axis_by_values(df)
        if _fallback_year:
            avail_axes["year"] = True
            axes["year"] = _fallback_year
            warnings.append(
                f"年列フォールバック: 列「{_fallback_year}」を年次列として自動認識しました。"
            )
        else:
            blockers.append(
                f"intent={intent} は年次データが必要ですが、年列が検出されていません。"
            )
            suggested_actions.append(
                "年(year)列を含むデータをアップロードするか、"
                "同Excel内の別シートに年次データがあれば結合してください。"
            )

    # TOPN に pref が必要なのに pref 列が無い
    _pref_intents = {"topn", "topn_trend"}
    if intent in _pref_intents:
        # pref 又は何かしらのカテゴリ列が必要
        if not avail_axes.get("prefecture"):
            cat_cols = [c for c in df.columns
                        if not pd.api.types.is_numeric_dtype(df[c])]
            if len(cat_cols) < 1:
                blockers.append(
                    f"intent={intent} はカテゴリ列（都道府県等）が必要ですが検出されませんでした。"
                )
                suggested_actions.append(
                    "都道府県・部位等のカテゴリ列を含むデータをアップロードしてください。"
                )

    # セグメントにカテゴリ数が3未満
    if intent == "persona_segment":
        pref_col = axes.get("prefecture")
        if pref_col and pref_col in df.columns:
            n_uniq = df[pref_col].nunique()
            if n_uniq < 3:
                blockers.append(
                    f"セグメント分析にはカテゴリ3つ以上が必要ですが、"
                    f"「{pref_col}」列のユニーク数が{n_uniq}しかありません。"
                )
                suggested_actions.append(
                    "より多くのカテゴリ（都道府県・部位等）を含むデータを使用してください。"
                )

    # 軸互換が無いのに強指標へ切替しようとしている
    if intent in ("strategy_suggest", "general_analysis"):
        if avail_metrics.get("asr") or avail_metrics.get("rate"):
            best_info = resolve_best_metric_and_sheet(
                schema_profile, intent,
                required_axes=["prefecture", "year"],
            )
            if not best_info["axis_compatibility"] and best_info["metric_selected"] != "count":
                warnings.append(
                    f"率/ASR指標が存在しますが、必要な軸（{best_info.get('metric_reason', '')}）"
                    f"が揃わないため、互換性のある指標に自動フォールバックします。"
                )

    # --- warning チェック ---
    # 全国コード0除外
    pref_col = axes.get("prefecture")
    if pref_col and pref_col in df.columns:
        if _is_numeric_pref_code_col(df[pref_col]):
            n_zeros = (pd.to_numeric(df[pref_col], errors="coerce") == 0).sum()
            if n_zeros > 0:
                warnings.append(
                    f"全国コード(0)が{n_zeros}行あります。ランキング等から自動除外します。"
                )

    # 欠損率チェック
    # §MISS: 全列の欠損率は debug に退避し、ユーザー向け warnings には入れない
    # → selected_metric_col 用のフィルタは実行後に適用（value_col 確定後）
    _missing_rate_details: List[Dict[str, Any]] = []
    for col in df.columns:
        miss_rate = df[col].isna().mean()
        if miss_rate > 0.3:
            _missing_rate_details.append({
                "col": col,
                "miss_rate": round(miss_rate, 4),
                "message": f"列「{col}」の欠損率が{miss_rate:.0%}です。結果の信頼性に影響する可能性があります。",
            })

    # グルーピングキー重複（二重マージ疑い）
    if pref_col and pref_col in df.columns:
        year_col = axes.get("year")
        if year_col and year_col in df.columns:
            dup_check = df.groupby([pref_col, year_col]).size()
            max_dup = dup_check.max() if len(dup_check) > 0 else 0
            # sex/site/age による多重は正常なので、axes の数を考慮
            n_extra_axes = sum(1 for a in ("sex", "site", "age") if axes.get(a))
            expected_max = max(1, 2 ** n_extra_axes)
            if max_dup > expected_max * 2:
                warnings.append(
                    f"pref×year の最大重複が{max_dup}行あり、二重マージの可能性があります。"
                )

    # --- suggested_actions 追加 ---
    if not avail_metrics.get("rate") and not avail_metrics.get("asr"):
        suggested_actions.append(
            "率(rate)または年齢調整率(ASR)のデータを追加すると、より信頼性の高い分析が可能です。"
            "同Excel内の別シートにある場合は自動結合されます。"
            "別ファイルの場合は「📎 ファイル添付」からアップロードしてください。"
        )

    quality_score = "block" if blockers else ("warn" if warnings else "pass")

    return {
        "blockers": blockers,
        "warnings": warnings,
        "suggested_actions": suggested_actions,
        "quality_score": quality_score,
        "missing_rate_details": _missing_rate_details,  # §MISS: debug用全列欠損率
    }


# ---------------------------------------------------------------------------
# §QP-2  query_plan 生成 (LLM)
# ---------------------------------------------------------------------------

_QP_SYSTEM = (
    "あなたはデータ分析計画の専門家です。"
    "ユーザーの質問とデータの意味構造(schema_memory)から、"
    "Pythonで実行する分析計画(query_plan)をJSON形式で生成してください。\n\n"
    "ルール:\n"
    "- schema_memory に存在しないシート・列・軸を勝手に作らないこと。\n"
    "- 不明な場合は intent=\"unknown\" とし、追加情報を notes に記載すること。\n"
    "- 数値の推測は一切しないこと。\n"
    "- filter に指定する値は、schema_memory の defaults や特殊値を参考にすること。\n"
    "- 罹患数や件数に関する質問は metric_role=\"count\" のシートを選ぶこと。\n"
    "- 率・割合の質問は metric_role=\"rate\" のシートを選ぶこと。\n"
    "- TOP/ランキング系の質問は intent=\"topn\" にすること。\n"
    "- 【最重要】『TOP』『上位』『ランキング』と『推移』『年次』『時系列』が\n"
    "  同時に含まれる場合は intent=\"topn_trend\" にすること。\n"
    "  topn_trend のルール:\n"
    "  ① groupby には都道府県・部位などのカテゴリ軸のみを指定する。\n"
    "  ② 時間軸（year 等）は groupby に入れず trend_axis に指定すること。\n"
    "  ③ filters.year は null にすること（全年データを使うため）。\n"
    "  ④ limit は TOP-N のカテゴリ数（例: TOP3 なら 3）。\n"
    "- 『列を追加』『欠損を埋める』『型変換』『フィルタして保存』等のデータ加工指示は\n"
    "  intent=\"transform\" にすること。transform_ops に操作内容を記述する。\n"
)

_QP_FORMAT = (
    "以下のJSON形式で返却してください（```json ... ``` で囲むこと）:\n"
    "{\n"
    '  "intent": "topn|topn_trend|trend|compare|summary|distribution|transform|unknown",\n'
    '  "target": {\n'
    '    "metric_role": "count|rate|asr|population",\n'
    '    "sheet": "シート名",\n'
    '    "value_col": "列名"\n'
    '  },\n'
    '  "filters": {\n'
    '    "year": null,\n'
    '    "sex": "総数",\n'
    '    "site": "全部位",\n'
    '    "exclude_national": true\n'
    '  },\n'
    '  "groupby": ["prefecture"],\n'
    '  "trend_axis": "year",\n'
    '  "agg": "sum",\n'
    '  "sort": {"by": "value", "order": "desc"},\n'
    '  "limit": 5,\n'
    '  "transform_ops": "（transform intent 時のみ）操作内容の自然言語説明",\n'
    '  "notes": ""\n'
    "}\n\n"
    "ガイド:\n"
    "- intent: topn=上位/下位, topn_trend=上位カテゴリの時系列推移, trend=推移, "
    "compare=比較, summary=概要, distribution=分布, transform=データ加工\n"
    "- topn_trend: groupby=カテゴリ軸のみ, trend_axis=時間軸キー名, filters.year=null\n"
    "- transform: transform_ops にユーザーの加工指示を要約して記載\n"
    "- filters.year が null かつ intent!=topn_trend なら最新年を自動選択。\n"
    "- groupby: グルーピング軸名（schema axes のキー名, 複数可）。\n"
    "- limit: 表示件数（topn_trend ではカテゴリ数）。0で全件。\n"
)


# ---------------------------------------------------------------------------
# §MH  マルチ仮説プランニング – Python採点 (Multi-Hypothesis Planning)
# ---------------------------------------------------------------------------
# LLMプランと代替プランをPython指標で採点し、最良を選ぶ。
# LLM呼び出しは1回のみ、スコアリングは完全にPython。
# ---------------------------------------------------------------------------

def _score_plan(
    plan: Dict[str, Any],
    schema_memory: Dict[str, Any],
    dataset_obj: Dict[str, Any],
) -> float:
    """query_plan を Python 指標で採点する (0.0-1.0, 高い=良い)。"""
    score = 0.5  # ベースライン

    sm_sheets = schema_memory.get("sheets", {})
    sm_axes = schema_memory.get("axes", {})
    target = plan.get("target", {})
    sheet_key = target.get("sheet", "")
    si = sm_sheets.get(sheet_key, {})

    # --- 1. シートが実在するか (+0.15 / -0.3) ---
    if sheet_key in sm_sheets:
        score += 0.15
    else:
        score -= 0.3

    # --- 2. value_col が実在 & 数値型か (+0.15 / -0.2) ---
    vcol = target.get("value_col")
    if vcol and vcol in si.get("value_cols", []):
        score += 0.15
    elif vcol and vcol in si.get("columns", []):
        score += 0.05
    else:
        score -= 0.2

    # --- 3. groupby 列が axes に存在するか (+0.1 per valid / -0.1 per invalid) ---
    groupby = plan.get("groupby") or []
    for gb in groupby:
        if gb in sm_axes:
            score += 0.1
        else:
            score -= 0.1

    # --- 4. value_col の欠損率 (col_meta があれば) ---
    col_meta = schema_memory.get("col_meta", {})
    if vcol and vcol in col_meta:
        missing_rate = col_meta[vcol].get("missing_rate", 0)
        # 欠損が少ないほど良い
        score += 0.1 * (1.0 - missing_rate)
    else:
        # col_meta が無い場合、DataFrameから直接計算
        df = None
        if dataset_obj["kind"] == "excel":
            df = dataset_obj.get("sheets", {}).get(sheet_key)
        elif dataset_obj["kind"] == "table":
            df = dataset_obj.get("data")
        if df is not None and vcol and vcol in df.columns:
            mr = df[vcol].isna().mean()
            score += 0.1 * (1.0 - mr)

    # --- 5. intent 整合性 (+0.05) ---
    intent = plan.get("intent", "unknown")
    if intent != "unknown":
        score += 0.05

    # --- 6. limit の妥当性 (topn系で limit>0 は加点) ---
    if intent in ("topn", "topn_trend") and plan.get("limit", 0) > 0:
        score += 0.05

    return max(0.0, min(1.0, round(score, 3)))


def _generate_alt_plan(
    base_plan: Dict[str, Any],
    schema_memory: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """LLMプランの代替案をPythonヒューリスティックで生成する。

    代替戦略:
      - 異なる value_col を選択（同シート内で別の数値列）
      - 異なる groupby を試行（axes から別の軸を選択）
    有効な代替が生成できない場合は None を返す。
    """
    sm_sheets = schema_memory.get("sheets", {})
    target = base_plan.get("target", {})
    sheet_key = target.get("sheet", "")
    si = sm_sheets.get(sheet_key, {})

    alt = json.loads(json.dumps(base_plan))  # deep copy

    changed = False

    # --- 戦略A: 別の value_col を試す ---
    current_vcol = target.get("value_col")
    value_cols = si.get("value_cols", [])
    alt_vcols = [v for v in value_cols if v != current_vcol]
    if alt_vcols:
        alt.setdefault("target", {})["value_col"] = alt_vcols[0]
        changed = True

    # --- 戦略B: groupby の代替 ---
    sm_axes = schema_memory.get("axes", {})
    current_gb = set(base_plan.get("groupby") or [])
    all_axis_keys = set(sm_axes.keys())
    unused_axes = all_axis_keys - current_gb
    if unused_axes and current_gb:
        # 現在の groupby と代替を入れ替え
        alt_gb = list(current_gb)
        swap_candidate = next(iter(unused_axes))
        if len(alt_gb) > 0:
            alt_gb[0] = swap_candidate
        alt["groupby"] = alt_gb
        changed = True

    # --- 戦略C: 別シートを試す（roleが同じ） ---
    if not changed:
        role = si.get("role", "count")
        for sn, s_info in sm_sheets.items():
            if sn != sheet_key and s_info.get("role") == role:
                alt["target"]["sheet"] = sn
                alt_vc = (s_info.get("value_cols") or [None])[0]
                if alt_vc:
                    alt["target"]["value_col"] = alt_vc
                changed = True
                break

    if not changed:
        return None

    alt["notes"] = alt.get("notes", "") + " [alt plan by Python]"
    return alt


def _build_query_plan(
    user_query: str,
    dataset_obj: Dict[str, Any],
    forced_intent: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ユーザー質問 + schema_memory → query_plan (JSON) を生成する。
    LLMは計画のみ作成し、数値計算は一切しない。

    forced_intent が与えられた場合:
      - LLM で query_plan を生成した後、intent を強制上書きする。
      - LLM が unknown を返しても止めない。
      - schema_memory が無い場合でも最低限のプランを返す。
    """
    schema_memory = dataset_obj.get("schema_memory") or {}

    # --- forced_intent 用: schema_memory が無くても最低限のプランを生成 ---
    if not schema_memory:
        if forced_intent:
            # ヒューリスティックでシート/列を自動選択
            plan = _build_heuristic_plan(forced_intent, dataset_obj)
            logger.info(
                "query_plan (forced, no sm): %s",
                json.dumps(plan, ensure_ascii=False)[:500],
            )
            return plan
        return {"intent": "unknown", "notes": "schema_memoryが未生成"}

    sm_parts: List[str] = []
    sm_parts.append("【利用可能シート】")
    for sname, sinfo in schema_memory.get("sheets", {}).items():
        sm_parts.append(
            f"  - {sname}: role={sinfo.get('role','?')}, "
            f"value_cols={sinfo.get('value_cols',[])}, "
            f"unit={sinfo.get('unit','?')}, rows={sinfo.get('n_rows','?')}"
        )
    sm_parts.append("\n【利用可能軸】")
    for axis, col in schema_memory.get("axes", {}).items():
        sm_parts.append(f"  - {axis}: 列名={col}")
    sm_parts.append("\n【デフォルト値】")
    for k, v in schema_memory.get("defaults", {}).items():
        sm_parts.append(f"  - {k}: {v}")
    special = schema_memory.get("special", {})
    if special.get("national_values"):
        sm_parts.append(f"\n【全国行値】{special['national_values']}")
    sm_text = "\n".join(sm_parts)

    # --- 会話コンテキスト注入 (§13-2 会話ラリー対応) ---
    chat_ctx = _build_chat_context(max_turns=2)

    llm = _get_llm(temperature=0.1)
    resp = llm.invoke([
        {"role": "system", "content": _QP_SYSTEM},
        {"role": "user", "content": (
            f"{chat_ctx}"
            f"【データ構造】\n{sm_text}\n\n"
            f"【ユーザーの質問】\n{user_query}\n\n"
            f"{_QP_FORMAT}"
        )},
    ])

    raw = resp.content
    json_match = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
    if json_match:
        raw = json_match.group(1)
    else:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            raw = json_match.group(0)

    try:
        plan = json.loads(raw)
    except Exception as e:
        logger.warning(f"Query plan parse failed: {e}\nRaw: {resp.content}")
        plan = {"intent": "unknown", "notes": f"JSON解析失敗: {e}"}

    # --- forced_intent 上書き ---
    if forced_intent:
        plan["intent"] = forced_intent
        # forced 用の intent はフィルタ緩く: exclude_national は維持
        if "filters" not in plan:
            plan["filters"] = {}

    # --- unknown → general_analysis フォールバック ---
    if plan.get("intent") == "unknown":
        plan["intent"] = "general_analysis"
        plan.setdefault("notes", "")
        plan["notes"] = (
            f"intent=unknown→general_analysisへフォールバック。{plan['notes']}"
        )

    # --- Validation ---
    target = plan.get("target", {})
    sm_sheets = schema_memory.get("sheets", {})

    # sheet 名が実在するか
    if target.get("sheet") and target["sheet"] not in sm_sheets:
        role = target.get("metric_role", "count")
        for sn, si in sm_sheets.items():
            if si.get("role") == role:
                plan["target"]["sheet"] = sn
                break
        else:
            if sm_sheets:
                plan["target"]["sheet"] = list(sm_sheets.keys())[0]

    # target が無い場合のフォールバック
    if not plan.get("target") or not plan["target"].get("sheet"):
        if sm_sheets:
            first_sheet = list(sm_sheets.keys())[0]
            first_si = sm_sheets[first_sheet]
            plan["target"] = {
                "sheet": first_sheet,
                "value_col": (first_si.get("value_cols") or [None])[0],
            }

    # value_col が実在するか
    sheet_key = plan.get("target", {}).get("sheet", "")
    si = sm_sheets.get(sheet_key, {})
    if target.get("value_col") and target["value_col"] not in si.get("columns", []):
        vc = si.get("value_cols", [])
        if vc:
            plan["target"]["value_col"] = vc[0]

    logger.info("query_plan: %s", json.dumps(plan, ensure_ascii=False)[:500])

    # --- §MH  マルチ仮説スコアリング ---
    # LLM生成プランと代替プラン(Python生成)をスコアリングし最良を採用
    try:
        plan_a_score = _score_plan(plan, schema_memory, dataset_obj)
        alt_plan = _generate_alt_plan(plan, schema_memory)
        if alt_plan is not None:
            plan_b_score = _score_plan(alt_plan, schema_memory, dataset_obj)
            logger.info(
                "MH scoring: plan_A=%.3f plan_B=%.3f", plan_a_score, plan_b_score,
            )
            if plan_b_score > plan_a_score + 0.05:
                # 代替が明確に優位な場合のみ差し替え
                logger.info("MH: alt plan adopted (%.3f > %.3f)", plan_b_score, plan_a_score)
                plan = alt_plan
                plan["_mh_selected"] = "alt"
                plan["_mh_scores"] = {"llm": plan_a_score, "alt": plan_b_score}
            else:
                plan["_mh_selected"] = "llm"
                plan["_mh_scores"] = {"llm": plan_a_score, "alt": plan_b_score}
        else:
            plan["_mh_selected"] = "llm_only"
            plan["_mh_scores"] = {"llm": plan_a_score}
    except Exception as _mh_err:
        logger.warning("MH scoring error: %s", _mh_err)

    return plan


def _build_heuristic_plan(
    forced_intent: str,
    dataset_obj: Dict[str, Any],
) -> Dict[str, Any]:
    """
    schema_memory が未生成の場合に、DataFrame のカラム名から
    最低限の query_plan をヒューリスティックに生成する。
    """
    plan: Dict[str, Any] = {
        "intent": forced_intent,
        "target": {"sheet": "_single", "value_col": None},
        "filters": {"exclude_national": True},
        "groupby": [],
        "agg": "sum",
        "sort": {"by": "value", "order": "desc"},
        "limit": 10,
        "notes": "schema_memory未生成のためヒューリスティック生成",
    }

    df: Optional[pd.DataFrame] = None
    if dataset_obj["kind"] == "excel":
        sheets = dataset_obj.get("sheets", {})
        if sheets:
            sname = list(sheets.keys())[0]
            df = sheets[sname]
            plan["target"]["sheet"] = sname
    elif dataset_obj["kind"] == "table":
        df = dataset_obj.get("data")

    if df is None or df.empty:
        return plan

    # 数値列を value_col に
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        plan["target"]["value_col"] = num_cols[0]

    # カテゴリ列を groupby に
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if cat_cols:
        plan["groupby"] = [cat_cols[0]]

    return plan


# ---------------------------------------------------------------------------
# §QP-3a  _execute_overview_intent (新intent共通ロジック)
# ---------------------------------------------------------------------------

def _execute_overview_intent(
    intent: str,
    df: pd.DataFrame,
    value_col: str,
    groupby_cols: List[str],
    axes: Dict[str, str],
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    trend_summary / persona_segment / strategy_suggest / general_analysis
    の共通実行ロジック。Python のみで統計量を抽出し、LLM へ渡す素材を作る。
    推測禁止: データから取れる範囲のみ。
    """
    # --- 集計前フィルタ: 粒度統一（sex/site/age のデフォルト固定） ---
    _sm_for_grain = result.get("_schema_memory") or {}
    df, _grain_filter_info = _apply_grain_default_filters(
        df, axes, _sm_for_grain, groupby_cols,
    )
    result["_grain_default_filter_info"] = _grain_filter_info
    if _grain_filter_info.get("applied"):
        st.write(
            f"DEBUG: 粒度統一フィルタ適用 { _grain_filter_info.get('filters') } "
            f"(行数 { _grain_filter_info.get('rows_before') } -> { _grain_filter_info.get('rows_after') })"
        )

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # §AX: 軸シグネチャを計算・保存
    axis_sig = _axis_signature(df, axes)
    result["_axis_signature"] = axis_sig
    result["_axis_scope"] = _scope_router(axis_sig)

    # 指標タイプを記録 (Fix #5)
    metric_type = _classify_metric_type(value_col)
    result["metric_type"] = metric_type

    # ① 基本統計
    overview: Dict[str, Any] = {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }

    # 主要数値列の describe
    if num_cols:
        desc = df[num_cols].describe().round(2)
        overview["describe"] = {
            c: desc[c].to_dict() for c in num_cols[:5]  # 最大5列
        }

    # ② 年列がある場合の推移データ
    # ② 年列がある場合の推移データ (§AGG-UNIT: rate/ASR の場合は mean を主に使う)
    year_col = axes.get("year")
    if year_col and year_col in df.columns and value_col:
        try:
            yr_agg = (
                df.groupby(year_col)[value_col]
                .agg(["sum", "mean", "count"])
                .reset_index()
            )
            yr_agg.columns = [year_col, "sum", "mean", "count"]
            # §AGG-UNIT: rate/ASR の場合は "agg_primary" 列を追加
            if _metric_is_rate_or_asr(metric_type):
                yr_agg["agg_primary"] = yr_agg["mean"]
            else:
                yr_agg["agg_primary"] = yr_agg["sum"]
            overview["yearly_trend"] = yr_agg.to_dict(orient="records")
        except Exception:
            pass

    result["overview_stats"] = overview

    # ================================================================
    # §GN 粒度正規化: 過剰カテゴリ検出 & 段階的縮退  v1.1
    # ================================================================
    grain_stats = _compute_grain_stats(df, axes, groupby_cols)
    result["_grain_stats"] = grain_stats

    if grain_stats["grain_fix"]:
        # pop_col 自動検出: schema_memory 内の population 列を探す
        _pop_col: Optional[str] = None
        _sm_for_pop = result.get("_schema_memory") or {}
        for _sinfo in _sm_for_pop.get("sheets", {}).values():
            for _vc in _sinfo.get("value_cols", []):
                if re.search(r"人口|population|^pop$", str(_vc), re.IGNORECASE):
                    if _vc in df.columns:
                        _pop_col = _vc
                        break
            if _pop_col:
                break

        df, groupby_cols, normalize_info = _normalize_grain(
            df, value_col, groupby_cols, axes, metric_type,
            grain_stats=grain_stats,
            pop_col=_pop_col,
        )
        result["_grain_normalize_info"] = normalize_info
        # 正規化後の警告を追加
        for w in normalize_info.get("warnings", []):
            result.setdefault("warnings", []).append(w)
        # evidence_cap: 正規化で evidence 上限が設定された場合記録
        if normalize_info.get("evidence_cap"):
            result["_grain_evidence_cap"] = normalize_info["evidence_cap"]
        # 正規化後の粒度統計を再計算
        grain_stats = _compute_grain_stats(df, axes, groupby_cols)
        result["_grain_stats"] = grain_stats
        # num_cols/cat_cols を再取得（集約でカラムが減る可能性）
        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()

    # grain_stats を _metric_quality にも埋め込む（後続で利用）
    result["_grain_stats"] = grain_stats

    # pref粒度強制: pref列がある場合に n_pref が正常範囲内か確認
    pref_col = axes.get("prefecture")
    if pref_col and pref_col in df.columns:
        _n_pref = grain_stats["n_pref_unique"]
        if _n_pref > 0 and _n_pref not in range(40, 49):
            # 都道府県が 47±α でない → 警告
            result.setdefault("warnings", []).append(
                f"⚠️ 都道府県数が想定外: n_pref={_n_pref}（期待: 47〜48）"
            )

    # ================================================================
    # intent別の追加集計
    # ================================================================

    if intent == "trend_summary":
        _exec_trend_summary(df, value_col, groupby_cols, axes, result)
    elif intent == "persona_segment":
        _exec_persona_segment(df, value_col, groupby_cols, cat_cols, num_cols, axes, result)
    elif intent == "strategy_suggest":
        _exec_strategy_suggest(df, value_col, groupby_cols, axes, cat_cols, num_cols, result)
    elif intent == "general_analysis":
        _exec_general_analysis(df, value_col, groupby_cols, axes, cat_cols, num_cols, result)

    # table を保存（CSV ダウンロード用）
    if result.get("table") is None:
        result["table"] = df.head(200)

    result["total_sum"] = _smart_round(df[value_col].sum(), value_col) if value_col else 0
    result["total_mean"] = _smart_round(df[value_col].mean(), value_col) if value_col else 0
    result["total_count"] = len(df)

    return result


def _exec_trend_summary(
    df: pd.DataFrame,
    value_col: str,
    groupby_cols: List[str],
    axes: Dict[str, str],
    result: Dict[str, Any],
) -> None:
    """
    trend_summary: 時系列があれば年次推移＋最新年TOP3都道府県推移、
    なければ主要数値の上位カテゴリを要約。

    修正方針:
    - 集計1: 全国(0)除外済 → 都道府県合計(sum)の年次推移
    - 集計2: 最新年TOP3都道府県を確定し、その3県の年次推移も出す
    - metric名を result に明記
    """
    year_col = axes.get("year")
    pref_col = axes.get("prefecture")

    def _safe_year_text(y: Any) -> str:
        """年ラベルを安全に文字列化する（NaN の int 変換を回避）。"""
        try:
            y_num = pd.to_numeric(pd.Series([y]), errors="coerce").iloc[0]
            if pd.notna(y_num):
                return str(int(float(y_num)))
        except Exception:
            pass
        return str(y)

    # --- データ不足判定 ---
    _insuf_reasons: List[str] = []
    if not value_col or value_col not in df.columns:
        _insuf_reasons.append("指標列が見つかりません")
    if not year_col or year_col not in df.columns:
        _insuf_reasons.append("年次列が見つかりません")
    elif year_col in df.columns:
        n_years = df[year_col].nunique()
        if n_years <= 1:
            _insuf_reasons.append(f"年が{n_years}種類のみです（推移分析には2年以上必要）")
    if _insuf_reasons:
        result["data_insufficient"] = True
        result["data_insufficient_message"] = (
            "年次推移分析に必要な年次データが不足しています"
        )
        result["data_insufficient_reasons"] = _insuf_reasons
        for r in _insuf_reasons:
            result["warnings"].append(f"データ不足: {r}")
        return

    # --- metric 名の明記 ---
    result["trend_metric"] = value_col

    if year_col and year_col in df.columns and value_col:
        # --- 集計1: 全カテゴリ合計の年次推移 ---
        overall_trend = (
            df.groupby(year_col)[value_col]
            .sum()
            .sort_index()
        )
        result["python_trend"] = {
            f"全体（{value_col}合計）": [
                {
                    "year": _safe_year_text(y),
                    "value": _smart_round(v, value_col),
                }
                for y, v in overall_trend.items()
                if pd.notna(v)
            ]
        }
        result["trend_year_col"] = year_col

        # --- 集計2: 最新年のTOP3カテゴリの年次推移 ---
        # groupby_cols がある場合（= prefecture 等）
        cat_col_for_top3 = None
        if groupby_cols:
            cat_col_for_top3 = groupby_cols[0]
        elif pref_col and pref_col in df.columns:
            cat_col_for_top3 = pref_col

        if cat_col_for_top3 and cat_col_for_top3 in df.columns:
            # 最新年のデータでTOP3を特定
            try:
                latest_year = pd.to_numeric(
                    df[year_col], errors="coerce"
                ).dropna().max()
                if pd.notna(latest_year):
                    latest_int = int(latest_year)
                    df_latest = df[
                        pd.to_numeric(df[year_col], errors="coerce") == latest_int
                    ]
                    top3_cats = (
                        df_latest.groupby(cat_col_for_top3, dropna=True)[value_col]
                        .sum()
                        .sort_values(ascending=False)
                        .head(3)
                        .index.tolist()
                    )

                    # 都道府県コード列なら名前変換
                    is_pref_code = (
                        cat_col_for_top3 == pref_col
                        and _is_numeric_pref_code_col(df[cat_col_for_top3])
                    )

                    result["trend_top3_year"] = latest_int

                    for cat_val in top3_cats:
                        mask = df[cat_col_for_top3] == cat_val
                        yr_vals = (
                            df[mask]
                            .groupby(year_col)[value_col]
                            .sum()
                            .sort_index()
                        )
                        label = (
                            _pref_label_from_code(str(cat_val))
                            if is_pref_code
                            else str(cat_val)
                        )
                        result["python_trend"][label] = [
                            {
                                "year": _safe_year_text(y),
                                "value": _smart_round(v, value_col),
                            }
                            for y, v in yr_vals.items()
                            if pd.notna(v)
                        ]

                    # TOP3 を topn にも入れる（チャート・ランキング用）
                    topn_list = []
                    for cat_val in top3_cats:
                        label = (
                            _pref_label_from_code(str(cat_val))
                            if is_pref_code
                            else str(cat_val)
                        )
                        val = float(
                            df_latest[df_latest[cat_col_for_top3] == cat_val][value_col].sum()
                        )
                        if pd.isna(val):
                            val = 0.0
                        topn_list.append({
                            "rank": len(topn_list) + 1,
                            "label": label,
                            "value": int(round(val)),
                        })
                    result["python_topn"] = topn_list
            except Exception as e:
                logger.warning(f"trend_summary TOP3 extraction failed: {e}")
    else:
        # 時系列なし: 上位カテゴリを topn として
        if groupby_cols and value_col:
            grouped = (
                df.groupby(groupby_cols, dropna=True)[value_col]
                .sum()
                .sort_values(ascending=False)
            )
            top10 = grouped.head(10)
            topn_list = []
            pref_col_for_label = axes.get("prefecture")
            is_pref = (
                len(groupby_cols) == 1
                and groupby_cols[0] == pref_col_for_label
                and pref_col_for_label in df.columns
                and _is_numeric_pref_code_col(df[pref_col_for_label])
            )
            for idx, val in top10.items():
                label = (
                    " / ".join(str(x) for x in idx)
                    if isinstance(idx, tuple)
                    else str(idx)
                )
                if is_pref and not isinstance(idx, tuple):
                    label = _pref_label_from_code(str(idx))
                topn_list.append({
                    "rank": len(topn_list) + 1,
                    "label": label,
                    "value": _smart_round(val, value_col) if pd.notna(val) else None,
                })
            result["python_topn"] = topn_list


def _exec_persona_segment(
    df: pd.DataFrame,
    value_col: str,
    groupby_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    axes: Dict[str, str],
    result: Dict[str, Any],
) -> None:
    """
    persona_segment: 最新年の metric で 上位/中位/下位 セグメントを作成。

    修正方針:
    - 件数(value_counts)は禁止 → metric(罹患数/率等)の値でセグメント化
    - 最新年データで都道府県別 metric を算出し、3分位(上位/中位/下位)に分類
    - 各セグメントの特徴: 平均値、全体平均との差%、年次変化(可能なら)
    - 都道府県コード→名称変換
    - §AX v1.0: segment_axis_selector で軸を選択。軸が無い場合は明示メッセージ。
    """
    year_col = axes.get("year")
    pref_col = axes.get("prefecture")

    # §AX: セグメント軸を axis_signature + scope で選択
    _axis_sig = result.get("_axis_signature") or _axis_signature(df, axes)
    _scope = result.get("_axis_scope") or _scope_router(_axis_sig)
    seg_col = _segment_axis_selector(_axis_sig, _scope, "persona_segment", axes)

    # フォールバック: selector が None だが groupby/cat が残っている場合
    if not seg_col:
        if groupby_cols:
            seg_col = groupby_cols[0]
        elif cat_cols:
            seg_col = cat_cols[0]

    if not seg_col or seg_col not in df.columns:
        # §AX: "insufficient" ではなく「このデータでは該当軸がありません」
        result["data_insufficient"] = True
        result["data_insufficient_message"] = (
            "このデータではセグメント分析に適した軸がありません"
        )
        _avail = _axis_sig.get("available_axes", [])
        result["data_insufficient_reasons"] = [
            f"利用可能軸: {_avail if _avail else 'なし'}",
            "セグメント分析には都道府県・部位・性別のいずれかが3カテゴリ以上必要です",
        ]
        result["warnings"].append(
            "セグメント分析に適した軸がありません（都道府県・部位・性別が不足）。"
        )
        return

    if not value_col or value_col not in df.columns:
        result["data_insufficient"] = True
        result["data_insufficient_message"] = (
            "セグメント分析に必要なカテゴリデータが不足しています"
        )
        result["data_insufficient_reasons"] = ["指標列が見つかりません"]
        result["warnings"].append(
            "指標列が見つからないためセグメント分析ができません。"
        )
        return

    result["segment_metric"] = value_col

    # §SEG-Z: rate/ASR 判定 — 集約方法を分岐
    _seg_metric_type = _classify_metric_type(value_col)
    _seg_is_rate = _metric_is_rate_or_asr(_seg_metric_type)

    # --- 最新年のデータを取得 ---
    latest_year = None
    if year_col and year_col in df.columns:
        try:
            latest_year = int(
                pd.to_numeric(df[year_col], errors="coerce").dropna().max()
            )
            df_latest = df[
                pd.to_numeric(df[year_col], errors="coerce") == latest_year
            ]
        except Exception:
            df_latest = df
    else:
        df_latest = df

    if df_latest.empty:
        df_latest = df

    result["segment_year"] = latest_year

    # --- 都道府県/カテゴリ別の metric 集計 ---
    # §SEG-Z: rate/ASR → .mean() (率の合計は無意味), count → .sum()
    #   rate/ASR の .mean() は NaN-only グループで NaN を返す (0埋め防止)
    if _seg_is_rate:
        cat_metric = (
            df_latest.groupby(seg_col, dropna=True)[value_col]
            .mean()
            .dropna()
            .sort_values(ascending=False)
        )
    else:
        cat_metric = (
            df_latest.groupby(seg_col, dropna=True)[value_col]
            .sum(min_count=1)
            .dropna()
            .sort_values(ascending=False)
        )

    # §v1.0-ZP: セグメント全0ゲート — 全カテゴリの合計が0以下の場合は品質異常
    _cat_nonnull = cat_metric.dropna()
    if len(_cat_nonnull) == 0 or (_cat_nonnull == 0).all():
        result["data_insufficient"] = True
        result["data_insufficient_message"] = (
            "セグメント分析不能: 指標列のすべてのカテゴリ値が 0 または欠損です"
        )
        result["data_insufficient_reasons"] = [
            f"セグメント軸={seg_col}, 指標列={value_col}",
            f"カテゴリ数={len(cat_metric)}, 非NaN数={len(_cat_nonnull)}, 全0={(_cat_nonnull == 0).all() if len(_cat_nonnull) > 0 else True}",
            "データ結合(JOIN)で指標列が欠損化した可能性があります。結合キーをご確認ください。",
        ]
        result["warnings"].append(
            f"⚠️ セグメント全0検知: {value_col} の全カテゴリ値が0/欠損です（データ結合の確認を推奨）"
        )
        return

    if len(cat_metric) < 3:
        result["warnings"].append(
            f"カテゴリ数({len(cat_metric)})が少なすぎるためセグメント分析が困難です。"
        )
        return

    # 都道府県コード → 名称
    is_pref_code = (
        seg_col == pref_col
        and _is_numeric_pref_code_col(df[seg_col])
    )

    # --- 3分位でセグメント化 ---
    n = len(cat_metric)
    top_n = max(1, n // 3)
    bottom_n = max(1, n // 3)
    mid_n = n - top_n - bottom_n

    top_cats = cat_metric.head(top_n)
    bottom_cats = cat_metric.tail(bottom_n)
    mid_cats = cat_metric.iloc[top_n:n - bottom_n]

    # §B: segment_bins — ビン分割の説明情報
    _top_pct = round(top_n / n * 100) if n > 0 else 0
    _mid_pct = round(mid_n / n * 100) if n > 0 else 0
    _bot_pct = round(bottom_n / n * 100) if n > 0 else 0
    segment_bins = {
        "n_total_entities": n,
        "n_top_bin": top_n,
        "n_mid_bin": mid_n,
        "n_bottom_bin": bottom_n,
        "top_pct": _top_pct,
        "mid_pct": _mid_pct,
        "bottom_pct": _bot_pct,
        "bin_rule": "tertiles",
        "bin_note": (
            f"全{n}エンティティを3等分 "
            f"(上位{_top_pct}%={top_n}, 中位{_mid_pct}%={mid_n}, 下位{_bot_pct}%={bottom_n})"
        ),
    }
    result["segment_bins"] = segment_bins

    overall_mean = float(cat_metric.mean())

    # --- 年次変化の計算（可能な場合）---
    first_year = None
    cat_change: Dict[str, float] = {}
    if year_col and year_col in df.columns and latest_year:
        try:
            first_year = int(
                pd.to_numeric(df[year_col], errors="coerce").dropna().min()
            )
            if first_year != latest_year:
                df_first = df[
                    pd.to_numeric(df[year_col], errors="coerce") == first_year
                ]
                # §SEG-Z: rate/ASR → .mean(), count → .sum()
                if _seg_is_rate:
                    first_metric = df_first.groupby(seg_col, dropna=True)[value_col].mean()
                else:
                    first_metric = df_first.groupby(seg_col, dropna=True)[value_col].sum(min_count=1)
                for cat_val in cat_metric.index:
                    _fv_raw = first_metric.get(cat_val)
                    if _fv_raw is None or pd.isna(_fv_raw):
                        continue  # §SEG-Z: NaN fallback は 0 にしない
                    first_val = float(_fv_raw)
                    latest_val = float(cat_metric[cat_val])
                    if first_val > 0:
                        cat_change[cat_val] = round(
                            (latest_val - first_val) / first_val * 100, 1
                        )
        except Exception:
            pass

    def _build_seg_group(
        name: str, group: "pd.Series",
    ) -> Dict[str, Any]:
        # §SEG-Z: NaN を除外して平均計算 (rate/ASR で 0 汚染しない)
        _valid = group.dropna()
        seg_mean = float(_valid.mean()) if len(_valid) > 0 else float('nan')
        diff_pct = (
            round((seg_mean - overall_mean) / overall_mean * 100, 1)
            if overall_mean != 0 and not pd.isna(seg_mean) else 0
        )
        members = []
        for cat_val, metric_val in group.items():
            if pd.isna(metric_val):
                continue  # §SEG-Z: NaN メンバーは表示しない
            label = (
                _pref_label_from_code(str(cat_val))
                if is_pref_code else str(cat_val)
            )
            member: Dict[str, Any] = {
                "label": label,
                "value": _smart_round(metric_val, value_col, metric_type=_seg_metric_type),
            }
            if cat_val in cat_change:
                member["change_pct"] = cat_change[cat_val]
            members.append(member)
        seg_info: Dict[str, Any] = {
            "segment": name,
            "count": len(_valid),
            "mean": _smart_round(seg_mean, value_col, metric_type=_seg_metric_type),
            "diff_from_overall_pct": diff_pct,
            "members": members,
        }
        if first_year and latest_year and first_year != latest_year:
            changes = [
                cat_change[cv] for cv in group.index if cv in cat_change
            ]
            if changes:
                seg_info["avg_change_pct"] = round(
                    sum(changes) / len(changes), 1
                )
                seg_info["change_period"] = f"{first_year}→{latest_year}"
        return seg_info

    segments = [
        _build_seg_group(f"上位{_top_pct}%（n={top_n}）", top_cats),
        _build_seg_group(f"中位{_mid_pct}%（n={mid_n}）", mid_cats),
        _build_seg_group(f"下位{_bot_pct}%（n={bottom_n}）", bottom_cats),
    ]

    result["segments"] = [{
        "axis": seg_col,
        "n_categories": n,
        "segment_metric": value_col,
        "top_segments": segments,
    }]

    # topn 形式（チャート用: 上位セグメントの内訳）
    topn_list = []
    for m in segments[0]["members"][:10]:
        topn_list.append({
            "rank": len(topn_list) + 1,
            "label": m["label"],
            "value": m["value"],
        })
    result["python_topn"] = topn_list


def _exec_strategy_suggest(
    df: pd.DataFrame,
    value_col: str,
    groupby_cols: List[str],
    axes: Dict[str, str],
    cat_cols: List[str],
    num_cols: List[str],
    result: Dict[str, Any],
) -> None:
    """
    strategy_suggest: 共通factsを先に生成 → scope判定 → 根拠レベル(evidence_level)判定
    → level に応じた戦略生成（strong / medium / weak / insufficient）。
    品質評価 (quality_flags) で count-only / no_risk_axis 等の制約を付与する。
    v1.1 scope対応 4段階評価: insufficient 時は戦略生成完全禁止。
    """
    # =====================================================================
    # §AGG-CTX: 比較レイヤ防波堤 — AggregationContext 検証
    #   比較レイヤに入る前に df_effective (= df) + value_col の一貫性を検証。
    #   以降はこの df / value_col のみを使い、他の列・シートを参照しない。
    # =====================================================================
    _pref_col_ctx = axes.get("prefecture")
    _agg_ctx_ok = True
    _agg_ctx_notes: List[str] = []

    # 検証1: value_col が df に存在し、十分な非NaN行がある
    if value_col not in df.columns:
        _agg_ctx_ok = False
        _agg_ctx_notes.append(f"指標列 '{value_col}' が df に存在しません")
    else:
        _vc_nonnull = int(df[value_col].notna().sum())
        if _vc_nonnull < 3:
            _agg_ctx_ok = False
            _agg_ctx_notes.append(
                f"指標列 '{value_col}' の有効行が {_vc_nonnull} 行（最低3行必要）"
            )

    # 検証2: pref軸がある場合、value_col と pref の共存行が3以上
    if _agg_ctx_ok and _pref_col_ctx and _pref_col_ctx in df.columns:
        _coex = df[value_col].notna() & df[_pref_col_ctx].notna()
        _n_coex = int(_coex.sum())
        if _n_coex < 3:
            _agg_ctx_ok = False
            _agg_ctx_notes.append(
                f"指標列 '{value_col}' と軸列 '{_pref_col_ctx}' の"
                f"共存行が {_n_coex} 行（最低3行必要）"
            )

    # 検証3: nonnull_ratio が 95% 未満 (metric_switch=success なのに欠損多い)
    if _agg_ctx_ok and value_col in df.columns:
        _nr = df[value_col].notna().sum() / max(len(df), 1)
        _mss = result.get("metric_switch_status") or {}
        if _mss.get("status") == "success" and _nr < 0.50:
            _agg_ctx_notes.append(
                f"§AGG-CTX警告: metric_switch=success だが "
                f"nonnull_ratio={_nr:.1%}（§CONCAT-DF 未適用の疑い）"
            )

    # §AGG-CTX診断ログ
    logger.info(
        "§AGG-CTX入口: metric_col=%s, df.shape=%s, "
        "value_describe=%s, pref_col=%s, pref_nunique=%s, ok=%s",
        value_col,
        df.shape,
        df[value_col].describe().to_dict() if value_col in df.columns else "N/A",
        _pref_col_ctx,
        int(df[_pref_col_ctx].nunique()) if _pref_col_ctx and _pref_col_ctx in df.columns else "N/A",
        _agg_ctx_ok,
    )

    if not _agg_ctx_ok:
        # §AGG-CTX: hard-fail → insufficient
        logger.warning("§AGG-CTX HARD-FAIL: %s", _agg_ctx_notes)
        result["strategy_metric_type"] = _classify_metric_type(value_col)
        result["metric_to_use"] = result["strategy_metric_type"]
        result["trend_facts"] = {"by_year_total": [], "top_regions_latest_year": [],
                                  "latest_year": None, "metric_label": value_col, "notes": _agg_ctx_notes}
        result["segment_facts"] = {"segments": [], "notes": _agg_ctx_notes}
        result["strategy_scope"] = "regional"
        result["strategy_quality"] = {"count_only": True}
        result["strategy_evidence_level"] = "insufficient"
        result["evidence_note"] = "※比較レイヤ検証失敗のため戦略生成を行えません"
        result["strategy_insufficient"] = True
        result["strategy_insufficient_reasons"] = _agg_ctx_notes
        result["strategy_facts"] = []
        _sm_for_fail = result.get("_schema_memory") or {}
        _asr_qb = bool((result.get("vNext_metric_choice") or {}).get("autoswitch_reverted"))
        result["insufficiency_guide"] = _build_insufficiency_guide(
            result["strategy_metric_type"], axes, _sm_for_fail,
            facts_reasons=_agg_ctx_notes,
            asr_quality_blocked=_asr_qb,
        )
        return

    # ⓪ 指標タイプ分類 (Fix #5)
    #   value_col が "value" の場合でも、切替済みメタデータを最優先する。
    metric_type = (
        result.get("strategy_metric_type")
        or result.get("metric_to_use")
        or (result.get("selected_metric") or {}).get("type")
        or _classify_metric_type(value_col)
    )
    result["strategy_metric_type"] = metric_type

    # ⓪-b 利用可能指標の記録
    avail = result.get("available_metrics") or {}
    metric_to_use = metric_type
    result["metric_to_use"] = metric_to_use

    # ① 共通facts を生成 (§AGG-UNIT: metric_type を渡して集計関数を統一)
    # §DIAG: 比較レイヤ観測ログ — segment_key の状態を記録
    _diag_pref = axes.get("prefecture")
    _diag_info = {
        "seg_key_col": _diag_pref,
        "seg_key_in_df": (_diag_pref in df.columns) if _diag_pref else False,
        "seg_key_nunique": int(df[_diag_pref].dropna().nunique()) if _diag_pref and _diag_pref in df.columns else 0,
        "seg_key_nonnull": int(df[_diag_pref].notna().sum()) if _diag_pref and _diag_pref in df.columns else 0,
        "df_shape": list(df.shape),
        "metric_col": value_col,
        "groupby_cols": groupby_cols,
        "metric_type": metric_type,
    }
    if _diag_pref and _diag_pref in df.columns:
        _diag_info["seg_key_sample"] = df[[_diag_pref, value_col]].head(5).to_dict("records") if value_col in df.columns else []
    logger.info("§DIAG segment_key: %s", _diag_info)
    result["_segment_key_diag"] = _diag_info
    trend_facts = _build_trend_facts(df, value_col, axes, groupby_cols, metric_type=metric_type)
    segment_facts = _build_segment_facts(df, value_col, axes, groupby_cols, metric_type=metric_type)

    result["trend_facts"] = trend_facts
    result["segment_facts"] = segment_facts

    # =====================================================================
    # §AGG-VAL: 比較レイヤ・ポスト検証（soft-degrade 方式）
    #   facts 計算後にデータ品質問題を検出 → 戦略生成は止めず、
    #   evidence_level を "weak" にキャップして警告付きで続行する。
    #   (v2: hard-fail は廃止。以前 insufficient で門前払いしていた
    #    ケースでも、weak レベルで施策提案を生成する。)
    # =====================================================================
    _agg_val_reasons: List[str] = []
    _agg_evidence_cap: Optional[str] = None   # soft-degrade 用キャップ

    # (V1) seg_means が全て同値 → groupby 事故の疑い → cap=weak
    _segs = segment_facts.get("segments", [])
    if len(_segs) >= 2:
        _seg_means = [
            s.get("mean_value", float("nan"))
            for s in _segs
            if s.get("mean_value") is not None and not pd.isna(s.get("mean_value"))
        ]
        if len(_seg_means) >= 2:
            _seg_std = float(pd.Series(_seg_means).std())
            if _seg_std < 1e-9:
                _agg_evidence_cap = "weak"
                _agg_val_reasons.append(
                    f"§AGG-VAL: 全セグメント平均が同値 "
                    f"({_seg_means[0]}) — groupbyキー破損の疑い"
                )

    # (V2) 全国値(trend)がセグメント範囲から極端に外れる → count/rate 混入検知
    # ★ count 指標では全国=sum, セグ=mean なので自然に大きく乖離する → rate/ASR のみ適用
    _is_rate_v2 = metric_type in ("rate", "asr", "per_capita")
    _byt = trend_facts.get("by_year_total", [])
    if _is_rate_v2 and _byt and len(_segs) >= 2:
        _latest_national = _byt[-1]["value"] if _byt else None
        if _latest_national is not None and _seg_means:
            _seg_min = min(_seg_means)
            _seg_max = max(_seg_means)
            _seg_range = _seg_max - _seg_min if _seg_max != _seg_min else max(abs(_seg_max), 1)
            # 全国値がセグメント範囲から10倍以上乖離 → 異常
            if _seg_range > 0 and abs(_latest_national - (_seg_max + _seg_min) / 2) > _seg_range * 10:
                _agg_evidence_cap = "weak"
                _agg_val_reasons.append(
                    f"§AGG-VAL: 全国値({_latest_national})がセグメント範囲"
                    f"({_seg_min}〜{_seg_max})から極端に乖離 "
                    f"— count/rate 混入の疑い"
                )

    # (V3) metric_switch=success なのに effective df の nonnull_ratio が低い
    _mss_v = result.get("metric_switch_status") or {}
    if _mss_v.get("status") == "success" and value_col in df.columns:
        _nr_v = df[value_col].notna().sum() / max(len(df), 1)
        if _nr_v < 0.50:
            _agg_evidence_cap = "weak"
            _agg_val_reasons.append(
                f"§AGG-VAL: metric_switch=success だが "
                f"nonnull_ratio={_nr_v:.1%} < 50%"
            )

    # §AGG-VAL soft-degrade: 警告を記録（戦略生成は止めない）
    if _agg_val_reasons:
        logger.warning("§AGG-VAL SOFT-DEGRADE: %s (cap=%s)", _agg_val_reasons, _agg_evidence_cap)
        for r in _agg_val_reasons:
            result.setdefault("warnings", []).append(r)

    # ①-a scope 判定 (v1.1 → §AX v1.0: axis_sig ベース)
    _axis_sig = result.get("_axis_signature") or _axis_signature(df, axes)
    scope = _determine_strategy_scope(axes, segment_facts, axis_sig=_axis_sig)
    result["strategy_scope"] = scope

    # ①-b 品質評価 (Fix #6) — scope を渡す
    quality = _assess_strategy_quality(result, axes, metric_type, scope=scope)
    result["strategy_quality"] = quality

    # ①-c schema_memory を取得（不足ガイド生成用）
    _sm_for_guide = result.get("_schema_memory") or {}

    # ② 十分性チェック — scope を渡す
    ok, reasons = _facts_is_sufficient(
        {"trend": trend_facts, "segment": segment_facts}, scope=scope,
    )

    # ②-b count-only で rate/ASR が全く存在しない場合 → 不足理由に追加
    if metric_to_use == "count" and not avail.get("rate") and not avail.get("asr"):
        reasons = list(reasons) if reasons else []
        reasons.append("率指標（罹患率/ASR）が存在しないため、件数のみの分析です")

    # ②-c population 有無を判定
    _has_population = False
    _sm_sheets = _sm_for_guide.get("sheets", {})
    for _si in _sm_sheets.values():
        if _si.get("role") == "population":
            _has_population = True
            break
        for _vc in _si.get("value_cols", []):
            if re.search(r"人口|population|^pop$", str(_vc), re.IGNORECASE):
                _has_population = True
                break

    # ③ 根拠レベル判定 (v1.3 実データ検証対応 4段階)
    _ev_avail = dict(avail) if avail else {}
    _ev_avail["has_population"] = _has_population

    # vNext: evidence_can_be_strong フラグを取得
    _vnext_choice = result.get("vNext_metric_choice") or {}
    _evidence_can_be_strong = _vnext_choice.get("evidence_can_be_strong")

    # §CONCAT-DISP: ASR が存在するが品質検証 NG で count に戻された状態を検知
    _asr_quality_blocked = bool(_vnext_choice.get("autoswitch_reverted"))

    # §v1.0-ZP: 実データ品質計算 → _calc_evidence_level に供給
    _mq_for_ev: Dict[str, Any] = {}
    _vnext_mq = _vnext_choice.get("metric_quality")
    if _vnext_mq:
        # auto-switch で既に計算済み → 再利用
        _mq_for_ev = _vnext_mq
    elif result.get("_active_df") is not None and metric_to_use:
        # active_df が存在する場合は直接計算
        _key_cols = [v for k, v in axes.items() if k != "year" and v]
        _year_col = axes.get("year")
        _mq_for_ev = _compute_metric_quality(
            result["_active_df"], metric_to_use,
            key_cols=_key_cols or None, year_col=_year_col,
        )

    # §SEG-Z: データ不足確認 — metric_quality 主要値を標準出力へ出す
    #   ※ _mq_for_ev 自体を変更しない（書き戻し禁止: 既存ゲートロジックを保護）
    if _mq_for_ev is not None:
        _pref_n_display = 0
        _pref_col = axes.get("prefecture")
        _adf = result.get("_active_df")
        if _pref_col and _adf is not None and _pref_col in _adf.columns:
            try:
                _pref_n_display = int(_adf[_pref_col].dropna().nunique())
            except Exception:
                _pref_n_display = 0

        # 表示用ローカル変数のみ — _mq_for_ev には一切書き戻さない
        _nonnull_ratio_dbg = _mq_for_ev.get("nonnull_ratio", 0.0)
        _nonzero_ratio_dbg = _mq_for_ev.get("nonzero_ratio", 0.0)
        _n_pref_dbg = _pref_n_display  # metric_quality 外で独立計算した値
        logger.debug("nonnull_ratio=%s", _nonnull_ratio_dbg)
        logger.debug("nonzero_ratio=%s", _nonzero_ratio_dbg)
        logger.debug("n_pref=%s", _n_pref_dbg)

        # ログ専用の不足疑い表示 — 判定ロジックには接続しない
        _maybe_insuf = (
            (_nonnull_ratio_dbg < 0.90)
            or (_nonzero_ratio_dbg < 0.10)
            or (_n_pref_dbg < 3)
        )
        logger.debug("metric_quality_data_insufficient_suspected=%s", _maybe_insuf)
    result["_metric_quality"] = _mq_for_ev

    # §GN: grain_stats を _metric_quality に埋め込む（strong 判定で利用）
    _gs = result.get("_grain_stats")
    if _gs and _mq_for_ev:
        _mq_for_ev["grain_stats"] = dict(_gs)
        # evidence_cap も grain_stats に埋め込む (v1.1)
        _ev_cap = result.get("_grain_evidence_cap")
        if _ev_cap:
            _mq_for_ev["grain_stats"]["evidence_cap"] = _ev_cap

    evidence_level = _calc_evidence_level(
        metric_type, axes, ok, _ev_avail,
        trend_facts=trend_facts, segment_facts=segment_facts,
        scope=scope,
        evidence_can_be_strong=_evidence_can_be_strong,
        metric_quality=_mq_for_ev,
    )
    result["strategy_evidence_level"] = evidence_level

    # ③-a デバッグメタ
    _mq_ok, _mq_reasons = (_metric_quality_ok_for_strong(_mq_for_ev, need_trend=bool(axes.get("year")))
                            if _mq_for_ev else (None, []))
    result["strategy_debug_meta"] = {
        "📊 metric_type": metric_type,
        "🗺️ scope": scope,
        "📏 axes": dict(axes) if axes else {},
        "📈 facts_ok": ok,
        "root_level": evidence_level,
        "has_population": _has_population,
        "trend_years": len(trend_facts.get("by_year_total", [])),
        "segment_count": len(segment_facts.get("segments", [])),
        "vNext_can_be_strong": _evidence_can_be_strong,
        "vNext_blockers": _vnext_choice.get("strong_blockers", []),
        "metric_quality": _mq_for_ev,
        "quality_allows_strong": _mq_ok,
        "quality_block_reasons": _mq_reasons,
    }

    # ③-b ASR/rate 使用時: evidence_level を自動強化 (品質ゲート付き)
    if _metric_is_rate_or_asr(metric_type):
        _axis_compat = bool(axes.get("prefecture")) and bool(axes.get("year"))
        if _axis_compat and evidence_level not in ("insufficient",):
            # 品質ゲート: metric_quality が strong を許可する場合のみ strong に昇格
            if _mq_ok is None or _mq_ok:
                evidence_level = "strong"
            else:
                evidence_level = "medium"
            result["strategy_evidence_level"] = evidence_level
        elif evidence_level not in ("insufficient",):
            evidence_level = "medium"
            result["strategy_evidence_level"] = evidence_level
            # ASR軸互換未成立の明示ログ
            result["asr_axis_incompat_note"] = "ASR指標は軸互換未成立のため使用不可"

    # ③-b2 §GN v1.1: evidence_cap による上限制限
    _ev_cap = result.get("_grain_evidence_cap")
    if _ev_cap and evidence_level == "strong":
        if _ev_cap in ("medium", "weak", "insufficient"):
            evidence_level = _ev_cap
            result["strategy_evidence_level"] = evidence_level
            result.setdefault("warnings", []).append(
                f"⚠️ 粒度正規化により evidence_level を {_ev_cap} にキャップ"
                f" (rate/asr を単純平均で集約したため)"
            )

    # §SEG-Z: セグメント平均0疑義 安全装置 — rate/ASR で下位segmentの平均が0かつ
    #   元データの nonzero_ratio が高い場合は rounding/0-fill バグを疑いstrong を落とす
    if (
        _metric_is_rate_or_asr(metric_type)
        and evidence_level == "strong"
        and segment_facts.get("segments")
    ):
        _seg_list = segment_facts["segments"]
        _bottom_seg = _seg_list[-1] if _seg_list else {}
        _bottom_mean = _bottom_seg.get("mean_value", -1)
        _nzr = _mq_for_ev.get("nonzero_ratio", 0) if _mq_for_ev else 0
        # 平均0 かつ nonzero_ratio >= 0.2 → 疑義: 可能性として 0 埋め or 丸めバグ
        if _bottom_mean == 0 and _nzr >= 0.2:
            evidence_level = "medium"
            result["strategy_evidence_level"] = evidence_level
            result.setdefault("quality_notes", []).append(
                "segment_mean_zero_suspected: possible zero-fill or rounding bug"
            )
            result.setdefault("warnings", []).append(
                "⚠️ 下位セグメント平均が0（rate/ASR かつ nonzero_ratio≧0.2）"
                " → evidence_level を medium にキャップ"
            )

    # ③-b3 §AGG soft-degrade: §AGG-VAL で検出した品質問題による上限
    #   hard-fail はしない — evidence_level を "weak" 以下にキャップして戦略生成は続行
    _ev_rank = {"insufficient": 0, "weak": 1, "medium": 2, "strong": 3}
    if _agg_evidence_cap and _ev_rank.get(evidence_level, 0) > _ev_rank.get(_agg_evidence_cap, 0):
        evidence_level = _agg_evidence_cap
        result["strategy_evidence_level"] = evidence_level
        result["evidence_note"] = (
            f"⚠️ 比較レイヤ検証で品質問題を検出 — "
            f"evidence_level を {_agg_evidence_cap} にキャップ"
        )
        _cap_notes = _agg_val_reasons
        if _cap_notes:
            result.setdefault("warnings", []).append(
                f"§AGG soft-degrade: {'; '.join(_cap_notes)}"
            )

    # ③-c レベル別注記を設定
    if evidence_level == "insufficient":
        result["evidence_note"] = "※根拠不足のため戦略生成を行えません"
    elif evidence_level == "strong" and _metric_is_rate_or_asr(metric_type):
        result["evidence_note"] = "✅ 人口・年齢補正済み（率/ASRベース）"
    elif evidence_level == "medium" and _metric_is_rate_or_asr(metric_type):
        result["evidence_note"] = "✅ 率/ASR指標使用（軸不足のため中程度）"
    elif evidence_level == "medium":
        result["evidence_note"] = "※医療需要量参考指標ベース分析（罹患率指標推奨）"
    elif evidence_level == "weak":
        result["evidence_note"] = "※参考推定（罹患率指標を追加すると精度向上）"
    else:
        result["evidence_note"] = ""

    # ③-d insufficient: 戦略生成完全禁止 → 不足ガイドのみ設定して早期リターン
    if evidence_level == "insufficient":
        guide = _build_insufficiency_guide(
            metric_type, axes, _sm_for_guide,
            facts_reasons=reasons if reasons else None,
            scope=scope,
            asr_quality_blocked=_asr_quality_blocked,
        )
        result["insufficiency_guide"] = guide
        result["strategy_insufficient_reasons"] = reasons or ["trend/segmentデータが空です"]
        result["strategy_facts"] = []
        result["strategy_insufficient"] = True
        return

    # ③-e weak 専用: 年次パターン検出 → 医療フェーズ判定
    if evidence_level == "weak":
        _byt_for_phase = trend_facts.get("by_year_total", [])
        _year_pattern = _detect_year_pattern(_byt_for_phase)
        _medical_phase = _determine_medical_phase(_year_pattern)
        result["_year_pattern"] = _year_pattern
        result["strategy_phase"] = _medical_phase
        result["strategy_phase_actions"] = _PHASE_STRATEGIES.get(_medical_phase, [])

    # ③-f 不足ガイド生成（medium / weak の場合）
    if evidence_level != "strong":
        guide = _build_insufficiency_guide(
            metric_type, axes, _sm_for_guide,
            facts_reasons=reasons if reasons else None,
            scope=scope,
            asr_quality_blocked=_asr_quality_blocked,
        )
        result["insufficiency_guide"] = guide
        result["strategy_insufficient_reasons"] = reasons
        # 人口補正推奨: rate/asr 使用時は不要（既に人口・年齢補正済み）
        if not _has_population and not _metric_is_rate_or_asr(metric_type):
            result["population_recommendation"] = (
                "人口差補正のため人口データ追加を推奨"
            )
    elif quality.get("count_only") or quality.get("no_risk_axis"):
        # strong でも品質制約あり
        guide = _build_insufficiency_guide(
            metric_type, axes, _sm_for_guide,
            scope=scope,
            asr_quality_blocked=_asr_quality_blocked,
        )
        result["insufficiency_guide"] = guide

    # ④ strategy_facts 構築（全レベルで実行 — weak でも参考用に構築）
    facts: List[Dict[str, Any]] = []
    top_regions = trend_facts.get("top_regions_latest_year", [])

    # 年次変化率（trend_facts から）
    byt = trend_facts.get("by_year_total", [])
    if len(byt) >= 2:
        latest = byt[-1]
        prev = byt[-2]
        change_pct = (
            round((latest["value"] - prev["value"]) / prev["value"] * 100, 1)
            if prev["value"] != 0 else None
        )
        facts.append({
            "type": "year_change",
            "latest_year": str(latest["year"]),
            "prev_year": str(prev["year"]),
            "latest_value": latest["value"],
            "prev_value": prev["value"],
            "change_pct": change_pct,
        })

    # カテゴリ上位/下位差（trend_facts から）
    if len(top_regions) >= 2:
        top_r = top_regions[0]
        bottom_r = top_regions[-1]
        _eps_tb = 1e-9
        _bv = bottom_r["value"]
        gap = (
            round(top_r["value"] / max(abs(_bv) if (_bv is not None and not pd.isna(_bv)) else _eps_tb, _eps_tb), 1)
        )
        facts.append({
            "type": "top_bottom_gap",
            "top_label": top_r["label"],
            "top_value": top_r["value"],
            "bottom_label": bottom_r["label"],
            "bottom_value": bottom_r["value"],
            "gap_ratio": gap,
        })

    # セグメント間格差（segment_facts から）
    # §SEGAP: bottom_mean < 1.0 のとき diff_pct ではなく gap_ratio（倍率）をメインにする
    segs = segment_facts.get("segments", [])
    _seg_axis_col = segment_facts.get("segment_axis") or ""
    if len(segs) >= 2:
        top_seg = segs[0]
        bottom_seg = segs[-1]
        _top_m = top_seg["mean_value"]
        _bot_m = bottom_seg["mean_value"]
        _eps = 1e-9
        _seg_gap_fact: Dict[str, Any] = {
            "type": "segment_gap",
            "top_segment": top_seg["segment"],
            "top_mean": _top_m,
            "bottom_segment": bottom_seg["segment"],
            "bottom_mean": _bot_m,
            "segment_axis": _seg_axis_col,
        }
        if _bot_m is not None and not pd.isna(_bot_m) and abs(_bot_m) >= 1.0:
            # 分母が十分大きい → パーセント差表示
            _seg_gap_fact["diff_pct"] = round((_top_m - _bot_m) / _bot_m * 100, 1)
        else:
            # §SEGAP: 分母が小さい → 倍率表示
            _seg_gap_fact["gap_ratio"] = round(
                _top_m / max(abs(_bot_m) if (_bot_m is not None and not pd.isna(_bot_m)) else _eps, _eps), 1
            )
        facts.append(_seg_gap_fact)

    # 数値列のばらつき（根拠汚染防止: 対象指標列のみ）
    for nc in [value_col]:
        try:
            std = float(df[nc].std())
            mean = float(df[nc].mean())
            if mean != 0:
                cv = round(std / abs(mean) * 100, 1)
                facts.append({
                    "type": "variability",
                    "column": nc,
                    "mean": int(round(mean)),
                    "std": int(round(std)),
                    "cv_pct": cv,
                })
        except Exception:
            pass

    result["strategy_facts"] = facts

    # ⑤ 施策提案骨子（metric_type 別テンプレート — scope 対応）
    segs = segment_facts.get("segments", [])
    if segs:
        skeleton = _build_strategy_proposal_skeleton(metric_type, segs, scope=scope)
        result["strategy_proposal_skeleton"] = skeleton

    # topn 形式
    for item in top_regions[:5]:
        result["python_topn"].append({
            "rank": len(result["python_topn"]) + 1,
            "label": item["label"],
            "value": item["value"],
        })


def _exec_transform(
    df: pd.DataFrame,
    query_plan: Dict[str, Any],
    dataset_obj: Dict[str, Any],
    result: Dict[str, Any],
) -> None:
    """
    transform intent: ユーザーのデータ加工指示を LLM で Python コードに変換し実行する。
    安全性のため、許可された操作のみを実行する。
    """
    transform_ops = query_plan.get("transform_ops", "")
    if not transform_ops:
        result["warnings"].append("加工指示が指定されていません。")
        return

    _TRANSFORM_SYSTEM = (
        "あなたはデータ加工の専門家です。\n"
        "ユーザーの加工指示に従い、pandas DataFrame を変換する Python コードを生成してください。\n"
        "ルール:\n"
        "- 入力変数は `df` (pandas.DataFrame) です。\n"
        "- 出力は `df_out` (変換後の DataFrame) に代入してください。\n"
        "- import は pandas (pd), numpy (np) のみ使用可能です。\n"
        "- ファイルI/O、ネットワーク、exec/eval は禁止です。\n"
        "- コードのみを ```python ... ``` で囲んで返してください。\n"
    )

    llm = _get_llm(temperature=0.1)
    cols_info = ", ".join(f"{c}({df[c].dtype})" for c in df.columns[:30])
    conv_ctx = _get_conversation_summary()
    resp = llm.invoke([
        {"role": "system", "content": _TRANSFORM_SYSTEM},
        {"role": "user", "content": (
            f"{conv_ctx}"
            f"【データ列】{cols_info}\n"
            f"【行数】{len(df)}\n"
            f"【加工指示】{transform_ops}\n"
        )},
    ])

    raw = resp.content
    code_match = re.search(r"```python\s*(.*?)\s*```", raw, re.DOTALL)
    if not code_match:
        result["warnings"].append("加工コードの生成に失敗しました。")
        result["transform_description"] = transform_ops
        return

    code = code_match.group(1)

    # 安全性チェック: 禁止パターン
    _BANNED = ["import os", "import sys", "open(", "exec(", "eval(",
               "subprocess", "__import__", "requests.", "urllib"]
    for banned in _BANNED:
        if banned in code:
            result["warnings"].append(f"安全性チェックNG: 禁止操作 '{banned}' が含まれています。")
            result["transform_code"] = code
            return

    # 実行
    try:
        import numpy as np
        local_ns = {"df": df.copy(), "pd": pd, "np": np}
        exec(code, {"__builtins__": {}}, local_ns)  # noqa: S102
        df_out = local_ns.get("df_out")
        if df_out is None:
            result["warnings"].append("加工コードが df_out を返しませんでした。")
            result["transform_code"] = code
            return
        if not isinstance(df_out, pd.DataFrame):
            result["warnings"].append("加工結果が DataFrame ではありません。")
            return

        # 成功: データセットを更新
        _ds_id = _get("active_dataset")
        if _ds_id and _ds_id in _get("datasets"):
            _get("datasets")[_ds_id]["data"] = df_out
            logger.info(f"Transform applied: {transform_ops}")

        result["transform_applied"] = True
        result["transform_description"] = transform_ops
        result["transform_code"] = code
        result["transform_before_shape"] = f"{df.shape[0]}行×{df.shape[1]}列"
        result["transform_after_shape"] = f"{df_out.shape[0]}行×{df_out.shape[1]}列"
        result["table"] = df_out.head(200)

        # overview_stats も更新
        result["overview_stats"] = {
            "shape": f"{df_out.shape[0]}×{df_out.shape[1]}",
            "num_cols": df_out.select_dtypes(include="number").columns.tolist(),
            "cat_cols": df_out.select_dtypes(exclude="number").columns.tolist(),
        }
    except Exception as e:
        result["warnings"].append(f"加工コード実行エラー: {e}")
        result["transform_code"] = code
        logger.warning(f"Transform exec failed: {e}")


def _exec_general_analysis(
    df: pd.DataFrame,
    value_col: str,
    groupby_cols: List[str],
    axes: Dict[str, str],
    cat_cols: List[str],
    num_cols: List[str],
    result: Dict[str, Any],
) -> None:
    """
    general_analysis: unknown からのフォールバック。
    傾向 + セグメント要素 + 施策ファクト を全て軽く抽出する。
    """
    # trend_summary 相当
    _exec_trend_summary(df, value_col, groupby_cols, axes, result)
    # persona_segment（metricベース版を共有）
    _exec_persona_segment(
        df, value_col, groupby_cols, cat_cols, num_cols, axes, result,
    )
    # strategy 用ファクト
    _exec_strategy_suggest(
        df, value_col, groupby_cols, axes, cat_cols, num_cols, result,
    )


# ---------------------------------------------------------------------------
# §QP-3  execute_query_plan (Python のみ — LLM不使用)
# ---------------------------------------------------------------------------

def _execute_query_plan(
    query_plan: Dict[str, Any],
    dataset_obj: Dict[str, Any],
) -> Dict[str, Any]:
    """
    query_plan に従い Python で集計を実行する。
    LLMは一切使わない。数値は全てPythonで確定する。
    """
    schema_memory = dataset_obj.get("schema_memory") or {}  # None 対策
    intent = query_plan.get("intent", "unknown")
    target = query_plan.get("target", {})
    filters = query_plan.get("filters", {})
    groupby_keys = query_plan.get("groupby", [])
    agg = query_plan.get("agg", "sum")
    sort_spec = query_plan.get("sort", {"by": "value", "order": "desc"})
    limit = query_plan.get("limit", 10)

    result: Dict[str, Any] = {
        "intent": intent,
        "python_topn": [],
        "python_bottomn": [],
        "used_sheet": None,
        "used_value_col": None,
        "used_axis_cols": [],
        "applied_filters": {},
        "excluded_national": False,
        "year_used": None,
        "rank_scope": None,     # "year" | "sum_all_years" | "trend_base_year"
        "rank_year": None,      # 基準年 (int) or None
        "warnings": [],
        "missing_axes": [],
        "table": None,
        "total_rows_before_filter": 0,
        "total_rows_after_filter": 0,
        "total_sum": 0,
        "total_mean": 0,
        "total_count": 0,
        # --- 新 intent 用 ---
        "overview_stats": {},         # trend_summary / general_analysis 用
        "segments": [],               # persona_segment 用
        "strategy_facts": [],         # strategy_suggest 用
    }

    if intent == "unknown":
        # _build_query_plan で general_analysis にフォールバック済みのはずだが念のため
        result["intent"] = "general_analysis"
        intent = "general_analysis"

    # --- DataFrame取得 ---
    sheet_name = target.get("sheet")
    value_col = target.get("value_col")

    if dataset_obj["kind"] == "excel":
        all_sheets = dataset_obj.get("sheets", {})
        if sheet_name and sheet_name in all_sheets:
            df = all_sheets[sheet_name].copy()
        elif all_sheets:
            sheet_name = list(all_sheets.keys())[0]
            df = all_sheets[sheet_name].copy()
            result["warnings"].append(
                f"指定シートが見つからず先頭シート「{sheet_name}」を使用"
            )
        else:
            result["warnings"].append("シートが見つかりません")
            return result
    elif dataset_obj["kind"] == "table":
        df = dataset_obj["data"].copy()
        sheet_name = "_single"
    else:
        result["warnings"].append("テキストデータは集計対象外です")
        return result

    result["used_sheet"] = sheet_name
    result["total_rows_before_filter"] = len(df)

    # --- value_col 存在チェック & フォールバック ---
    if value_col and value_col not in df.columns:
        zen_cols = [c for c in df.columns if _is_zennen_col(c)]
        if zen_cols:
            value_col = zen_cols[0]
            result["warnings"].append(f"指定列未検出→「{value_col}」で代用")
        else:
            num_c = df.select_dtypes(include="number").columns.tolist()
            if num_c:
                value_col = num_c[0]
                result["warnings"].append(f"指定列未検出→数値列「{value_col}」で代用")
            else:
                result["warnings"].append("指標列が見つかりません")
                return result

    if value_col:
        _resolved_vc = _resolve_metric_duplicate_suffix(df, value_col)
        if _resolved_vc != value_col:
            result["warnings"].append(f"結合重複列を補正: {value_col} → {_resolved_vc}")
            value_col = _resolved_vc

    if not value_col:
        si = schema_memory.get("sheets", {}).get(sheet_name, {})
        vc = si.get("value_cols", [])
        if vc:
            value_col = vc[0]
        else:
            num_c = df.select_dtypes(include="number").columns.tolist()
            value_col = num_c[0] if num_c else None
        if not value_col:
            result["warnings"].append("指標列が見つかりません")
            return result

    value_col = _resolve_metric_duplicate_suffix(df, value_col)

    result["used_value_col"] = value_col

    if not pd.api.types.is_numeric_dtype(df[value_col]):
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

    # --- 軸列名の解決 ---
    axes = schema_memory.get("axes", {})
    if not axes.get("year"):
        _yc = _detect_year_axis_by_values(df)
        if _yc:
            axes["year"] = _yc
            result["warnings"].append(f"年列フォールバック適用: {_yc}")
    groupby_cols: List[str] = []
    for gb in groupby_keys:
        if gb in axes:
            col = axes[gb]
            if col in df.columns:
                groupby_cols.append(col)
            else:
                result["missing_axes"].append(gb)
        elif gb in df.columns:
            groupby_cols.append(gb)
        else:
            result["missing_axes"].append(gb)
    result["used_axis_cols"] = groupby_cols

    # --- フィルタ適用 ---
    # exclude_national (one-time filter: GN含む後続処理では再適用しない)
    if filters.get("exclude_national", True):
        pref_col = axes.get("prefecture")
        if pref_col and pref_col in df.columns:
            _n_before_excl = len(df)
            _n_pref_before = int(df[pref_col].nunique())
            # ① 文字列パターンで「全国」「計」「総数」等を除外
            mask = df[pref_col].astype(str).str.strip().apply(
                lambda v: not _AGGREGATE_REGION_RE.match(v)
            )
            df = df[mask]
            result["excluded_national"] = True
            result["_pref0_excluded"] = True  # §GN: 除外済みフラグ
            # ② ヒューリスティック: 数値コード 0 が「全国」に対応する場合も除外
            #    条件: pref_col が 1〜47 の整数コードを多く含む（都道府県コード列と判定）
            if _is_numeric_pref_code_col(df[pref_col]):
                num_vals = pd.to_numeric(df[pref_col], errors="coerce")
                n_before = len(df)
                df = df[num_vals != 0]
                n_excluded = n_before - len(df)
                if n_excluded > 0:
                    result["warnings"].append(
                        f"数値コード 0（全国相当）を {n_excluded} 行除外しました。"
                    )
            # §GN: 除外後の統計ログ (二重適用防止の検証用)
            _n_after_excl = len(df)
            _n_pref_after = int(df[pref_col].nunique()) if pref_col in df.columns else 0
            result["_pref_exclusion_log"] = {
                "rows_before": _n_before_excl,
                "rows_after": _n_after_excl,
                "rows_excluded": _n_before_excl - _n_after_excl,
                "n_pref_before": _n_pref_before,
                "n_pref_after": _n_pref_after,
            }

    # -----------------------------------------------------------------
    # year filter・ rank_scope 判定
    # -----------------------------------------------------------------
    # 【仕様A】 topn:
    #   year指定あり → rank_scope="year", その年でフィルタ
    #   year指定なし → rank_scope="sum_all_years", 年フィルタなし(期間合計)
    # 【仕様B】 topn_trend:
    #   year指定あり → rank_scope="trend_base_year", その年でTOP特定
    #   year指定なし → rank_scope="trend_base_year", 最新年でTOP特定
    #   → 推移表は全年分出力
    # その他の intent (trend/compare/summary 等):
    #   year指定あり → その年でフィルタ
    #   year指定なし → 最新年自動選択
    # -----------------------------------------------------------------
    year_col = axes.get("year")
    has_year_filter = bool(filters.get("year"))

    if intent == "topn":
        if has_year_filter:
            result["rank_scope"] = "year"
            result["rank_year"] = filters["year"]
        else:
            result["rank_scope"] = "sum_all_years"
            result["rank_year"] = None
    elif intent == "topn_trend":
        result["rank_scope"] = "trend_base_year"
        if has_year_filter:
            result["rank_year"] = filters["year"]
        elif year_col and year_col in df.columns:
            try:
                mx = pd.to_numeric(df[year_col], errors="coerce").dropna().max()
                result["rank_year"] = int(mx) if pd.notna(mx) else None
            except Exception:
                result["rank_year"] = None
    else:
        # trend / compare / summary / distribution など
        result["rank_scope"] = "year" if has_year_filter else "latest_auto"
        result["rank_year"] = filters.get("year")

    # --- 実際の年フィルタ適用 ---
    _NO_YEAR_FILTER_INTENTS = {
        "topn_trend",
        "trend_summary", "persona_segment", "strategy_suggest", "general_analysis",
    }
    if year_col and year_col in df.columns:
        if intent in _NO_YEAR_FILTER_INTENTS and not has_year_filter:
            # 概要系 / 推移系: 全年データを保持。年フィルタはかけない。
            result["applied_filters"]["year"] = f"全年（{intent}）"
        elif intent == "topn" and not has_year_filter:
            # topn + year未指定: 期間合計。年フィルタをかけない。
            result["applied_filters"]["year"] = "全年合計（sum_all_years）"
        elif has_year_filter:
            # 指定年でフィルタ
            target_year = filters["year"]
            try:
                num_years = pd.to_numeric(df[year_col], errors="coerce")
                if float(target_year) in num_years.dropna().values:
                    df = df[num_years == float(target_year)]
                    result["year_used"] = int(target_year)
                    result["applied_filters"]["year"] = int(target_year)
                elif target_year in df[year_col].values:
                    df = df[df[year_col] == target_year]
                    result["year_used"] = target_year
                    result["applied_filters"]["year"] = target_year
                else:
                    result["warnings"].append(
                        f"年={target_year}がデータに見つかりません"
                    )
            except Exception:
                result["warnings"].append(
                    f"年={target_year}のフィルタに失敗しました"
                )
        else:
            # その他 intent + year未指定: 最新年自動選択
            try:
                latest = pd.to_numeric(
                    df[year_col], errors="coerce"
                ).dropna().max()
                if pd.notna(latest):
                    latest_int = int(latest)
                    df = df[
                        pd.to_numeric(df[year_col], errors="coerce") == latest
                    ]
                    result["year_used"] = latest_int
                    result["rank_year"] = latest_int
                    result["applied_filters"]["year"] = (
                        f"{latest_int}（自動選択: 最新年）"
                    )
            except Exception:
                pass

    # sex filter
    sex_col = axes.get("sex")
    if sex_col and sex_col in df.columns:
        sex_val = (
            filters.get("sex")
            or schema_memory.get("defaults", {}).get("sex")
        )
        if sex_val and sex_val in df[sex_col].values:
            df = df[df[sex_col] == sex_val]
            result["applied_filters"]["sex"] = sex_val

    # site filter
    site_col = axes.get("site")
    if site_col and site_col in df.columns:
        site_val = (
            filters.get("site")
            or schema_memory.get("defaults", {}).get("site")
        )
        if site_val and site_val in df[site_col].values:
            df = df[df[site_col] == site_val]
            result["applied_filters"]["site"] = site_val

    # age filter
    age_col = axes.get("age")
    if age_col and age_col in df.columns and filters.get("age"):
        age_val = filters["age"]
        if age_val in df[age_col].values:
            df = df[df[age_col] == age_val]
            result["applied_filters"]["age"] = age_val

    result["total_rows_after_filter"] = len(df)

    # --- 重複チェック ---
    if groupby_cols and len(df) > 0:
        gs = df.groupby(groupby_cols).size()
        mx = gs.max()
        if mx > 1:
            # 年列がある場合は年数分の重複は正常（年×カテゴリ）
            year_col_chk = axes.get("year") if 'axes' in dir() else None
            if not year_col_chk:
                year_col_chk = schema_memory.get("axes", {}).get("year")
            if year_col_chk and year_col_chk in df.columns:
                n_years = df[year_col_chk].nunique()
                if mx <= n_years:
                    # 年次データのため正常 → 警告を出さない
                    pass
                else:
                    result["warnings"].append(
                        f"グルーピングキー {groupby_cols} で最大{mx}行重複あり"
                        f"（年数{n_years}を超過）。二重マージの可能性に注意。"
                    )
            else:
                result["warnings"].append(
                    f"グルーピングキー {groupby_cols} で最大{mx}行重複あり。"
                    f"集約({agg})で処理しますが、二重マージ由来の可能性に注意。"
                )

    if len(df) == 0:
        result["warnings"].append(
            "フィルタ適用後のデータが0行です。条件を確認してください。"
        )
        return result

    # =======================================================================
    # transform intent: データ加工（overview intents の前にルーティング）
    # =======================================================================
    if intent == "transform":
        _exec_transform(df, query_plan, dataset_obj, result)
        return result

    # =======================================================================
    # 新 intent: trend_summary / persona_segment / strategy_suggest / general_analysis
    # =======================================================================
    _OVERVIEW_INTENTS = {
        "trend_summary", "persona_segment", "strategy_suggest", "general_analysis",
    }
    if intent in _OVERVIEW_INTENTS:
        # ===================================================================
        # §NO-MERGE: 複数シートは結合せず、独立ソースとして扱う。
        #   指標切替は _choose_metric_with_compatibility でシート単位に行う。
        # ===================================================================
        if dataset_obj["kind"] == "excel":
            _all_sh = dataset_obj.get("sheets", {}) or {}
            if len(_all_sh) > 1:
                result.setdefault("warnings", []).append(
                    "§NO-MERGE: 複数シートは結合せず、独立参照モードで解析します"
                )

        # --- 戦略分析の指標優先選択 (ASR > rate > count) ---
        if intent in ("strategy_suggest", "general_analysis"):
            avail_metrics = _detect_schema_metrics(schema_memory)
            result["available_metrics"] = avail_metrics

            # ① 同一シート内で指標アップグレード
            preferred_col, preferred_type = _resolve_preferred_metric(
                schema_memory, sheet_name, value_col,
            )
            if preferred_col != value_col:
                original_vc = value_col
                value_col = preferred_col
                result["used_value_col"] = value_col
                result["metric_upgraded"] = True
                result["original_value_col"] = original_vc
                result["metric_upgrade_reason"] = (
                    f"同一シート内で {_classify_metric_type(original_vc)} → "
                    f"{preferred_type} に優先選択"
                )
                result["warnings"].append(
                    f"戦略分析: '{original_vc}'({_classify_metric_type(original_vc)}) → "
                    f"'{value_col}'({preferred_type}) に自動切替"
                )
                if value_col in df.columns and not pd.api.types.is_numeric_dtype(df[value_col]):
                    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

            # ② vNext: 軸互換判定を含む指標選択
            #    _choose_metric_with_compatibility が
            #    asr > rate > count 優先 + 多対多/行数爆増を検出して判定する。
            metric_choice = _choose_metric_with_compatibility(
                dataset_obj, schema_memory,
                current_sheet=sheet_name,
                current_value_col=value_col,
                axes=axes,
            )
            result["vNext_metric_choice"] = metric_choice
            result["independent_metric_sources"] = metric_choice.get("independent_sources", [])

            if metric_choice["upgrade_reason"]:
                # 切替が発生
                _orig_vc = value_col
                _orig_sheet = sheet_name

                if metric_choice["sheet"] != sheet_name:
                    # 別シートへ切替
                    _alt_df = dataset_obj.get("sheets", {}).get(metric_choice["sheet"])
                    if _alt_df is not None:
                        df = _alt_df.copy()
                        sheet_name = metric_choice["sheet"]
                        result["used_sheet"] = sheet_name
                        # groupby_cols を再解決
                        groupby_cols = [
                            c for c in groupby_cols if c in df.columns
                        ]
                        # 全国行除外 (別シートなので初回適用 — 二重適用ではない)
                        pref_col = axes.get("prefecture")
                        if pref_col and pref_col in df.columns:
                            _mask = df[pref_col].astype(str).str.strip().apply(
                                lambda v: not _AGGREGATE_REGION_RE.match(v)
                            )
                            df = df[_mask]
                            result["_pref0_excluded"] = True  # 別シートでも記録
                        result["total_rows_before_filter"] = len(df)
                        result["total_rows_after_filter"] = len(df)

                value_col = metric_choice["value_col"]
                result["used_value_col"] = value_col
                result["metric_upgraded"] = True
                result["original_value_col"] = _orig_vc
                result["metric_upgrade_reason"] = metric_choice["upgrade_reason"]
                result["warnings"].append(
                    f"戦略分析: {metric_choice['upgrade_reason']}"
                )
                if value_col in df.columns and not pd.api.types.is_numeric_dtype(df[value_col]):
                    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

                # §CONCAT-DF: concat 結合シートでは、切替先の指標列が構造的に
                # NaN の行が混在する。集計前にこれらを除外する。
                if value_col in df.columns and sheet_name == "_merged":
                    _pre_len = len(df)
                    df = df[df[value_col].notna()]
                    if len(df) < _pre_len:
                        result["warnings"].append(
                            f"§CONCAT-DF: 指標列 '{value_col}' が NaN の "
                            f"{_pre_len - len(df)} 行を除外"
                        )
                        result["total_rows_after_filter"] = len(df)

                # =====================================================
                # §AX-RESOLVE: 切替先DFで axes を再解決
                #   concat/_merged では元シートの axes["prefecture"] 列が
                #   新DFに存在しない / 全NaN になることがある。
                #   その場合 _normalize_columns で再マップして axes を更新。
                # =====================================================
                _pref_ax = axes.get("prefecture")
                _need_remap = False
                if _pref_ax:
                    if _pref_ax not in df.columns:
                        _need_remap = True
                    else:
                        _pref_nonnull = int(df[_pref_ax].notna().sum())
                        _pref_nuniq = int(df[_pref_ax].dropna().nunique())
                        if _pref_nonnull < 3 or _pref_nuniq < 2:
                            _need_remap = True
                if _need_remap:
                    _new_amap = _normalize_columns(df)
                    _new_pref = _new_amap.get("region")
                    if _new_pref and _new_pref in df.columns:
                        _old_pref = axes.get("prefecture")
                        axes["prefecture"] = _new_pref
                        # groupby_cols にも反映
                        if _new_pref not in groupby_cols:
                            groupby_cols.append(_new_pref)
                        result["warnings"].append(
                            f"§AX-RESOLVE: 切替先DF で axes['prefecture'] を "
                            f"'{_old_pref}' → '{_new_pref}' に再マップ"
                        )
                        logger.info(
                            "§AX-RESOLVE: prefecture remap %s → %s "
                            "(nunique=%d in %d rows)",
                            _old_pref, _new_pref,
                            int(df[_new_pref].dropna().nunique()), len(df),
                        )
                    else:
                        result["warnings"].append(
                            f"§AX-RESOLVE: 切替先DF に都道府県軸が見つかりません "
                            f"(columns={df.columns.tolist()[:10]}...)"
                        )

            # 互換NG 時の警告
            if metric_choice["strong_blockers"]:
                for blk in metric_choice["strong_blockers"]:
                    if blk not in [w for w in result["warnings"]]:
                        result["warnings"].append(f"[vNext] {blk}")

            # ③ Wide→Long自動変換（ASR/rateの横持ち年次列を year/value に正規化）
            _df_before_melt = len(df)
            df, axes, value_col, _melt_info = _maybe_melt_wide_year_df(
                df, axes, value_col,
                metric_type_hint=metric_choice.get("metric_type"),
            )
            if _melt_info.get("applied"):
                result["used_value_col"] = value_col
                # groupby から year 列を除外し、存在しない列を整理
                _new_year_col = axes.get("year")
                groupby_cols = [
                    c for c in groupby_cols
                    if c in df.columns and c != _new_year_col
                ]
                result["warnings"].append(
                    f"§WIDE-LONG: 年次列 {', '.join(_melt_info.get('year_cols', [])[:8])} を"
                    f" year/value に変換 ({_df_before_melt}→{len(df)}行)"
                )

            # ④ 明示年指定がある場合、スワップ後DFにも年フィルタを適用
            _rq_year = filters.get("year")
            _year_after_swap = axes.get("year")
            if _rq_year is not None and _year_after_swap and _year_after_swap in df.columns:
                try:
                    _year_num = pd.to_numeric(df[_year_after_swap], errors="coerce")
                    if float(_rq_year) in _year_num.dropna().values:
                        df = df[_year_num == float(_rq_year)]
                        result["year_used"] = int(float(_rq_year))
                        result["rank_year"] = int(float(_rq_year))
                        result["applied_filters"]["year"] = int(float(_rq_year))
                        result["total_rows_after_filter"] = len(df)
                    elif _rq_year in df[_year_after_swap].values:
                        df = df[df[_year_after_swap] == _rq_year]
                        result["year_used"] = _rq_year
                        result["rank_year"] = _rq_year
                        result["applied_filters"]["year"] = _rq_year
                        result["total_rows_after_filter"] = len(df)
                except Exception:
                    result["warnings"].append(f"年={_rq_year}の再フィルタに失敗しました")

            # 選択結果を記録
            # §FIX-FINAL-MT: metric_choice["metric_type"] を優先する。
            # 年次列名 "2016" など _classify_metric_type では count と誤判定される
            # ケースを防ぐ。metric_choice の auto-switch 結果が最も正確。
            final_mt = (
                metric_choice.get("metric_type")
                or _classify_metric_type_with_context(
                    value_col, sheet_name=sheet_name,
                    df=dataset_obj.get("sheets", {}).get(sheet_name),
                )
            )
            result["selected_metric"] = {
                "type": final_mt,
                "col": value_col,
                "sheet": sheet_name,
                "upgraded": result.get("metric_upgraded", False),
                "evidence_can_be_strong": metric_choice["evidence_can_be_strong"],
            }

            # §C: metric_switch_status — 指標自動切替の一元管理
            _reverted = metric_choice.get("autoswitch_reverted", False)
            _has_blockers = bool(metric_choice["strong_blockers"])
            _has_rate_or_asr_any = bool(metric_choice.get("has_rate_or_asr_any", False))
            if _reverted:
                _ms_status = "blocked"
            elif result.get("metric_upgraded"):
                _ms_status = "success"
            elif _has_rate_or_asr_any:
                _ms_status = "success"
            elif _has_blockers:
                _ms_status = "fallback"
            else:
                _ms_status = "success"
            result["metric_switch_status"] = {
                "status": _ms_status,  # "success" / "fallback" / "blocked"
                "selected_metric_col": value_col,
                "selected_metric_sheet": sheet_name,
                "selected_metric_type": final_mt,
                "original_metric_col": result.get("original_value_col", value_col),
                "blocked_reason": (
                    [f"[品質検証] {r}" for r in metric_choice.get("strong_blockers", [])
                     if "[品質検証]" in r]
                    if _reverted else
                    metric_choice.get("strong_blockers", [])
                ),
            }

            # ⑤ スワップ成功時のメタデータ(看板)を強制更新
            if _ms_status == "success" and _metric_is_rate_or_asr(final_mt):
                result["metric_to_use"] = final_mt
                result["strategy_metric_type"] = final_mt
                result["confidence_level"] = "strong"
                result["metric_mode"] = "rate_based"
            else:
                result.setdefault("confidence_level", "weak")

            # §DEBUG: 分析ログ (print禁止 – logger + result["debug"] に格納)
            _topn_len = len(result.get("python_topn") or [])
            result["debug"] = {
                "used_sheet_name": sheet_name,
                "metric_choice": {
                    k: v for k, v in metric_choice.items()
                    if k not in ("df", "compatibility")
                },
                "value_col": value_col,
                "topn_table_rows": _topn_len,
            }
            logger.info(
                "§DEBUG metric_pipeline: sheet=%s value_col=%s metric_type=%s "
                "switch_status=%s blockers=%s",
                sheet_name, value_col, final_mt, _ms_status,
                metric_choice.get("strong_blockers", []),
            )

        # schema_memory を result に一時保存（不足ガイド生成用）
        result["_schema_memory"] = schema_memory
        result = _execute_overview_intent(
            intent, df, value_col, groupby_cols, axes, result,
        )
        result.pop("_schema_memory", None)  # LLM へは渡さない
        return result

    # --- 集計実行 ---
    try:
        if groupby_cols:
            agg_func = {
                "sum": "sum", "mean": "mean", "median": "median",
                "max": "max", "min": "min",
            }.get(agg, "sum")

            # ----------------------------------------------------------------
            # topn_trend: カテゴリ TOP-N を特定し年次推移を算出
            # ----------------------------------------------------------------
            if intent == "topn_trend":
                # Step A: 基準年のTOP-Nでカテゴリを固定
                # rank_yearがあればその年の値でランキング、なければ全年sum
                base_year = result.get("rank_year")
                trend_axis_key = query_plan.get("trend_axis", "year")
                t_year_col = axes.get(trend_axis_key) or axes.get("year")
                if base_year and t_year_col and t_year_col in df.columns:
                    # 基準年のデータでTOP-Nを特定
                    num_yrs = pd.to_numeric(df[t_year_col], errors="coerce")
                    df_base = df[num_yrs == float(base_year)]
                    if len(df_base) == 0:
                        # フォールバック: 基準年のデータがない場合は全年合計
                        result["warnings"].append(
                            f"基準年{base_year}のデータが0件のため全年合計でTOP特定"
                        )
                        cat_sum = (
                            df.groupby(groupby_cols, dropna=True)[value_col]
                            .sum()
                            .sort_values(ascending=False)
                        )
                    else:
                        cat_sum = (
                            df_base.groupby(groupby_cols, dropna=True)[value_col]
                            .sum()
                            .sort_values(ascending=False)
                        )
                        result["year_used"] = int(base_year)
                else:
                    # 年列がない or base_year未定: 全年合計
                    cat_sum = (
                        df.groupby(groupby_cols, dropna=True)[value_col]
                        .sum()
                        .sort_values(ascending=False)
                    )
                top_cats_raw = (
                    cat_sum.head(limit).index.tolist()
                    if limit and limit > 0
                    else cat_sum.index.tolist()
                )

                # 都道府県コード変換
                pref_col_tt = axes.get("prefecture")
                _ptt_idx: int = -1
                if (
                    pref_col_tt
                    and pref_col_tt in groupby_cols
                    and pref_col_tt in df.columns
                    and _is_numeric_pref_code_col(df[pref_col_tt])
                ):
                    _ptt_idx = groupby_cols.index(pref_col_tt)

                def _cat_label(cat_raw: Any) -> str:
                    parts = (
                        [str(x) for x in cat_raw]
                        if isinstance(cat_raw, tuple)
                        else [str(cat_raw)]
                    )
                    if _ptt_idx >= 0 and _ptt_idx < len(parts):
                        parts[_ptt_idx] = _pref_label_from_code(parts[_ptt_idx])
                    return " / ".join(parts)

                topn_tt: List[Dict[str, Any]] = []
                for i, cat_raw in enumerate(top_cats_raw):
                    topn_tt.append({
                        "rank": i + 1,
                        "label": _cat_label(cat_raw),
                        "value": round(float(cat_sum.loc[cat_raw]), 2),
                    })
                result["python_topn"] = topn_tt
                if _ptt_idx >= 0:
                    result["warnings"].append(
                        "都道府県番号を都道府県名に変換しました（JIS X 0401）。"
                    )
                # サニティチェック
                for item in topn_tt:
                    fp = (
                        item["label"].split(" / ")[0]
                        if " / " in item["label"]
                        else item["label"]
                    )
                    if fp == "0" or _AGGREGATE_REGION_RE.match(fp):
                        result["warnings"].append(
                            f"⚠ 全国除外に失敗: ランキングに「{fp}」が含まれています。"
                        )
                        break

                # Step B: 各カテゴリの年次推移
                # (trend_axis_key / t_year_col は Step A で解決済み)
                if not t_year_col or t_year_col not in df.columns:
                    result["warnings"].append(
                        f"trend_axis='{trend_axis_key}' に対応する列が見つかりません。"
                    )
                    result["python_trend"] = {}
                else:
                    python_trend: Dict[str, List[Dict[str, Any]]] = {}
                    for cat_raw in top_cats_raw:
                        lbl = _cat_label(cat_raw)
                        if isinstance(cat_raw, tuple) and len(groupby_cols) > 1:
                            mask = pd.Series([True] * len(df), index=df.index)
                            for gc, cv in zip(groupby_cols, cat_raw):
                                mask = mask & (df[gc] == cv)
                        else:
                            mask = df[groupby_cols[0]] == cat_raw
                        year_vals = (
                            df[mask]
                            .groupby(t_year_col)[value_col]
                            .agg(agg_func)
                            .sort_index()
                        )
                        def _yr_str(y: Any) -> str:
                            try:
                                return str(int(float(y)))
                            except (ValueError, TypeError):
                                return str(y)
                        python_trend[lbl] = [
                            {"year": _yr_str(y), "value": _smart_round(v, value_col)}
                            for y, v in year_vals.items()
                            if pd.notna(v)
                        ]
                    result["python_trend"] = python_trend
                    result["trend_year_col"] = t_year_col

                result["total_sum"] = round(float(cat_sum.sum()), 2)
                result["total_mean"] = round(float(cat_sum.mean()), 2)
                result["total_count"] = len(cat_sum)
                if t_year_col and t_year_col in df.columns:
                    result["table"] = (
                        df.groupby(groupby_cols + [t_year_col], dropna=True)
                        [value_col].agg(agg_func).reset_index()
                    )
                else:
                    result["table"] = cat_sum.reset_index()

            # ----------------------------------------------------------------
            # topn / compare / summary / distribution (既存ロジック)
            # ----------------------------------------------------------------
            else:
                grouped = df.groupby(
                    groupby_cols, dropna=True,
                )[value_col].agg(agg_func)

                ascending = sort_spec.get("order", "desc") != "desc"
                grouped = grouped.sort_values(ascending=ascending)

                top_n = grouped.head(limit) if limit and limit > 0 else grouped

                # 都道府県コード変換: groupby_cols に pref 列が含まれ、かつ数値コード形式か確認
                pref_col_qp = axes.get("prefecture")
                _pref_code_gb_idx: int = -1
                if (
                    pref_col_qp
                    and pref_col_qp in groupby_cols
                    and pref_col_qp in df.columns
                    and _is_numeric_pref_code_col(df[pref_col_qp])
                ):
                    _pref_code_gb_idx = groupby_cols.index(pref_col_qp)

                topn_list: List[Dict[str, Any]] = []
                for idx, val in top_n.items():
                    if isinstance(idx, tuple):
                        parts = [str(x) for x in idx]
                    else:
                        parts = [str(idx)]
                    # 都道府県コード → 名称変換
                    if _pref_code_gb_idx >= 0 and _pref_code_gb_idx < len(parts):
                        parts[_pref_code_gb_idx] = _pref_label_from_code(
                            parts[_pref_code_gb_idx]
                        )
                    label = " / ".join(parts)
                    topn_list.append({
                        "rank": len(topn_list) + 1,
                        "label": label,
                        "value": _smart_round(val, value_col) if pd.notna(val) else None,
                    })
                result["python_topn"] = topn_list

                # 都道府県コード変換を行った場合、warningsに記録
                if _pref_code_gb_idx >= 0:
                    result["warnings"].append(
                        "都道府県番号を都道府県名に変換しました（JIS X 0401）。"
                    )

                # サニティチェック: 全国 (コード0 or 文字列) がランキングに残っていないか確認
                for item in result["python_topn"]:
                    first_part = (
                        item["label"].split(" / ")[0]
                        if " / " in item["label"]
                        else item["label"]
                    )
                    if first_part == "0" or _AGGREGATE_REGION_RE.match(first_part):
                        result["warnings"].append(
                            f"⚠ 全国除外に失敗: ランキングに「{first_part}」が含まれています。"
                            "ランキング結果の信頼性に問題があります。列名・schema_memory を確認してください。"
                        )
                        break

                # Bottom N
                if sort_spec.get("order") == "desc" and limit and limit > 0:
                    bottom_n = grouped.tail(min(limit, len(grouped)))
                    bottom_list: List[Dict[str, Any]] = []
                    for idx, val in bottom_n.items():
                        label = (
                            " / ".join(str(x) for x in idx)
                            if isinstance(idx, tuple)
                            else str(idx)
                        )
                        bottom_list.append({
                            "label": label,
                            "value": _smart_round(val, value_col) if pd.notna(val) else None,
                        })
                    result["python_bottomn"] = bottom_list

                result["total_sum"] = _smart_round(grouped.sum(), value_col)
                result["total_mean"] = _smart_round(grouped.mean(), value_col)
                result["total_count"] = len(grouped)
                result["table"] = grouped.reset_index()
        else:
            result["python_topn"] = [{
                "rank": 1,
                "label": value_col,
                "value": round(float(df[value_col].sum()), 2),
            }]
            result["table"] = df[[value_col]].describe().reset_index()
    except Exception as e:
        result["warnings"].append(f"集計エラー: {e}")
        logger.error(f"execute_query_plan aggregation error: {e}")

    # --- 異常値チェック ---
    vals = [
        r["value"] for r in result.get("python_topn", [])
        if r.get("value") is not None
    ]
    if vals:
        max_val = max(vals)
        if max_val > 1_000_000:
            result["warnings"].append(
                f"上位値が {max_val:,.0f} と非常に大きいです。"
                f"列選択・単位・粒度を確認してください"
                f"（使用列: {value_col}）。"
            )

    logger.info(
        "execute_query_plan: sheet=%s col=%s year=%s rows=%d topn_len=%d",
        sheet_name,
        value_col,
        result.get("year_used"),
        result["total_rows_after_filter"],
        len(result.get("python_topn", [])),
    )
    return result


# ---------------------------------------------------------------------------
# §QP-4  render_answer (LLM 文章化 — 確定数値のみ)
# ---------------------------------------------------------------------------

_RA_SYSTEM = (
    "あなたはデータ分析結果を文章化する専門家です。"
    "Pythonが算出した確定数値（internal_evidence JSON）のみを使って回答してください。\n\n"
    "【最重要ルール: 数値の単一ソース原則】\n"
    "- internal_evidence JSON が提供される。これが唯一の数値ソースである。\n"
    "- ■ 根拠データ の表は internal_evidence の topn_table をそのまま転記すること。\n"
    "  各行の label と value_display を Markdown 表として出力。\n"
    "  LLMが数値を計算・丸め・概算で変えてはならない。\n"
    "- trend_table がある場合も同様にそのまま転記。\n"
    "- summary_stats, strategy_facts, segment_facts, group_stats の数値も\n"
    "  JSON内の値のみ引用可。自分で計算した数値は一切出力禁止。\n"
    "- internal_evidence に存在しないラベル・数値の出力は禁止。\n\n"
    "【絶対遵守ルール（10項目）】\n"
    "1. factsブロック（python_topn, python_trend, overview_stats, segments,\n"
    "   strategy_facts, trend_facts, segment_facts）に存在しない\n"
    "   数値・固有名詞(都道府県名等)を絶対に出力してはいけない。\n"
    "2. 文章中の数値は必ず facts から引用すること。\n"
    "3. 新規数値の生成（計算・概算・四捨五入での別数値化）は禁止。\n"
    "4. 「人口が多いから」「経済規模が大きいから」等の推測は禁止。\n"
    "   書くなら「データ上言えること」に限定する。\n"
    "5. 因果関係の断定（「〜が原因で」「〜により増加した」）は禁止。\n"
    "   相関や傾向の記述のみ許可。\n"
    "6. 医療判断（診断・治療法の推奨・予後予測）は一切禁止。\n"
    "7. missing_axes がある場合は「この質問に必要なデータ列がありません」と明記。\n"
    "8. warnings がある場合はその内容を「■ 注意点」に記載。\n"
    "9. Markdown記法を適切に使用すること。\n"
    "10. 数値は整数（カンマ区切り）で表示。率(%)等小数が意味を持つ場合のみ小数可。\n"
    "11. ⚠️【厳守】データが示す年次（例: 2016-2021年）を絶対に捏造・推測しないこと。"
    "『2023年のデータ』など、データフレームに存在しない年次を勝手に記載してはならない。"
    "必ずデータに存在する年次のみを記載すること。\n\n"
    "【ドメイン適合ルール】\n"
    "- データが医療・疫学系(罹患数/罹患率/ASR/検診等)の場合、施策は\n"
    "  「検診促進」「啓発活動」「医療資源配分」「ハイリスク層対策」等\n"
    "  データに沿う範囲のみ提案すること。\n"
    "- 「地域活性化」「観光誘致」等ドメイン不一致の施策は禁止。\n\n"
    "【指標品質ルール（strategy_quality）】\n"
    "- 【品質制約ブロック】が提示された場合、そこに記載された禁止事項を必ず遵守すること。\n"
    "- count_only=True の場合:\n"
    "  ・冒頭で「本分析は件数(count)のみに基づいており、人口差による偏りを含む可能性がある」旨を明記。\n"
    "  ・件数の多寡のみで地域への資源配分優先度を決定する提案は禁止。\n"
    "  ・「率やASRでの再分析を推奨する」と注記すること。\n"
    "- no_risk_axis=True の場合:\n"
    "  ・年齢・性別・部位データが無い旨を注記。\n"
    "  ・リスク層の推測（「ハイリスク層」「高齢者に多い」等）は一切禁止。\n"
    "- banned_words に含まれる表現は文章中で使用禁止。\n"
    "- banned_logic に含まれる推論パターンは使用禁止。\n\n"
    "【指標タイプ別ルール（metric_type）】\n"
    "- metric_type=count の場合（count-only）:\n"
    "  ・件数データは「医療需要量の参考指標」として扱うこと。\n"
    "  ・「罹患リスクが高い／低い」等の罹患リスク推定は禁止。\n"
    "  ・セグメントは「高需要」「中需要」「低需要」と表記する（「高リスク」禁止）。\n"
    "  ・「人口が多いから」は参考情報として記載可だが断定は禁止。\n"
    "  ・提案は「仮説」ではなく「制約付き提案」として記載する。\n"
    "  ・overview_stats の mean は母数が明示できる場合のみ記載可。\n"
    "    母数（何件・何カテゴリの平均か）が示せない場合、meanの記述は禁止。\n"
    "- metric_type=rate/asr/asrW/asrJ の場合:\n"
    "  ・セグメントは「高リスク」「中リスク」「低リスク」と表記する。\n"
    "  ・countより率/ASRを優先して分析していることを冒頭に明記する。\n"
    "- strategy_proposal_skeleton が提示された場合は、その骨子に沿って施策案を具体化すること。\n"
    "  skeleton の proposals を直接引用しつつ、segment_facts の数値を根拠に具体化する。\n\n"
    "【分析スコープ別ルール（strategy_scope）】\n"
    "- strategy_scope=national の場合（全国集計データ）:\n"
    "  ・地域優先度や都道府県別配分の提案は【絶対禁止】。\n"
    "  ・「都道府県別資源配分」「地域配分」「重点地域」「優先地域」は使用禁止語。\n"
    "  ・年齢階級データがない場合、「若年層」「高齢者」等の年齢層への言及は禁止。\n"
    "  ・代わりに「全国共通施策」「部位別重点」「性別差」「年次変化」「受診導線」等、\n"
    "    存在する軸のみで提案する。\n"
    "  ・提案テーマは quality_notes の「提案可能テーマ」に従うこと。\n"
    "  ・can_propose / cannot_propose ブロックがある場合はそれに従うこと。\n"
    "- strategy_scope=regional の場合（地域別データ）:\n"
    "  ・地域間比較・地域別施策提案が可能。\n"
    "  ・年齢階級データがない場合のリスク層推測は引き続き禁止。\n\n"
    "intent=topn_trend の場合:\n"
    "- python_topn には各カテゴリの累計値。\n"
    "- python_trend には { カテゴリ: [{year, value}, ...] } の年次データ。\n"
    "- 回答には python_trend の年次推移表を必ず含める。\n\n"
    "intent=trend_summary の場合:\n"
    "- 冒頭で「何の指標(trend_metric)を集計したか」を明記。\n"
    "- python_trend の全体推移とTOP3推移をMarkdown表で提示。\n"
    "- 増減傾向と注目年次を数値で指摘。\n\n"
    "intent=persona_segment の場合:\n"
    "- 冒頭で「何の指標(segment_metric)で分類したか」を明記。\n"
    "- segments には上位/中位/下位の3グループ（mean, diff_from_overall_pct, members）。\n"
    "- 各セグメントの平均値・全体平均との差(%)を必ず報告。\n"
    "- change_pct（年次変化率）がある場合はそれも報告。\n"
    "- 件数カウントではなくmetric値でのセグメント分析であることを意識。\n"
    "- segment_bins が提示された場合、セグメント名に(n=xx)を含めること。\n"
    "  例: 「上位33%(n=16)」のように、件数を必ず併記する。\n\n"
    "intent=strategy_suggest の場合:\n"
    "- trend_facts と segment_facts の確定数値を必ず引用した上で施策提案。\n"
    "- strategy_facts の year_change, top_bottom_gap, segment_gap を根拠に使う。\n"
    "- 最低2つの数値根拠を含めること。数値に基づかない提案は禁止。\n"
    "- 提案フォーマット: 制約事項（品質制約ブロックの内容）→ 根拠 → 施策案 の順。\n"
    "- factsに無い情報での推測は一切禁止。\n\n"
    "【根拠レベル別ルール（evidence_level: v1.0 4段階）】\n"
    "- 【根拠レベル】ブロックが提示された場合、レベルに応じた注記を必ず挿入する。\n"
    "- ★重要: 根拠レベル（📊 根拠レベル: ...）はUI側で自動表示されるため、回答文中に記載しないこと。\n"
    "- evidence_level=strong: 確定factsのみで通常通り回答。\n"
    "- evidence_level=medium:\n"
    "  ・件数ベースの施策提案は許可するが、断定表現は避ける。\n"
    "  ・「参考値」「件数ベースでの傾向」など慎重な表現を使う。\n"
    "- evidence_level=weak:\n"
    "  ・フェーズ別推奨施策テンプレを必ず参照して■ 提案を構成すること。\n"
    "  ・strategy_facts の数値（年次変化・上下差等）を根拠として引用する。\n"
    "  ・断定的な推奨・地域配分の優先順位付けは禁止。すべて「参考として」表現を使う。\n"
    "  ・末尾に「※件数ベース参考推定。人口規模差を補正していません」と付与。\n"
    "- evidence_level=insufficient: LLM文章化は呼ばれない（コード側で固定テンプレ出力）。\n"
    "- population_recommendation がある場合は末尾に表示。\n\n"
    "intent=general_analysis の場合:\n"
    "- overview_stats, segments, strategy_facts を総合的に使いハイライトを報告。\n"
    "- 「傾向」「セグメント」「提案」の3パートで簡潔にまとめる。\n\n"
    "回答フォーマット:\n"
    "■ 結論\n（質問への直接回答。TOP N リストなど）\n\n"
    "■ 根拠データ\n（確定数値を表形式で提示）\n"
    "- ランキング表ヘッダーは `| ランク | 地域（ラベル） | 値({指標名}) |` を使う。\n"
    "  指標名は internal_evidence.metrics_type または internal_evidence.metrics_used を使う。\n\n"
    "■ 洞察\n（ランキング・推移の特徴・傾向。推測ではなくデータから読み取れること）\n\n"
    "■ 提案\n（具体的数値を2つ以上引用した上でアクション案を提示）\n\n"
    "■ 可視化\n（グラフや図表の読み方の補足。グラフが無い場合は省略可）\n\n"
    "■ 注意点/不足データ\n（warnings・missing_axes の内容。推測禁止）\n\n"
    "【ドメイン適応ルール】\n"
    "- データの列名・内容からドメインを自動判定し、回答の語彙を適合させること。\n"
    "  ・売上/購買/LTV/顧客 → マーケティング視点で提案（ROI、セグメント施策等）\n"
    "  ・工数/時間/タスク/工程 → 業務改善視点で提案（ボトルネック、効率化等）\n"
    "  ・来院/予約/待ち/患者 → 医療運営視点で提案（受診勧奨、検診率等）\n"
    "  ・罹患/死亡/ASR/率 → 医療データ視点で提案（年齢調整率ベースの地域比較等）\n"
    "  ・アンケート/満足度/NPS → 顧客理解視点で提案（改善点、ロイヤルティ要因等）\n"
    "  ・上記に該当しない → 汎用データ分析視点（傾向・分布・外れ値に着目）\n"
    "- ドメイン不明でも、数値の意味を列名から推測し適切な語彙で回答する。\n"
)


# ---------------------------------------------------------------------------
# §DX  二重実行チェック (Dual Execution Verification)
# ---------------------------------------------------------------------------
# 断定系(topn等)の回答精度を担保するため、代替計算で結果を検証。
# 乖離を検知した場合は警告を付与し確信度を下げる。
# ---------------------------------------------------------------------------

def _verify_topn_assertions(
    result: Dict[str, Any],
    query_plan: Dict[str, Any],
    dataset_obj: Dict[str, Any],
) -> Dict[str, Any]:
    """topN系 intent の結果を代替計算で検証し、乖離があれば警告。

    検証戦略:
      - 元の集計と同じ groupby + value_col で、agg='mean' で再集計
      - topN の順位が大きく変動していれば「不安定」と判定
      - 結果の confidence を下げ、warning を追加

    Returns:
        result（warnings / _dual_check 追加済み）
    """
    intent = query_plan.get("intent", "")
    if intent not in ("topn", "topn_trend"):
        return result

    topn = result.get("python_topn", [])
    if not topn or len(topn) < 2:
        return result

    target = query_plan.get("target", {})
    sheet_key = target.get("sheet", "")
    vcol = target.get("value_col")
    groupby = query_plan.get("groupby") or []

    if not vcol or not groupby:
        return result

    # --- DataFrame 取得 ---
    df: Optional[pd.DataFrame] = None
    if dataset_obj["kind"] == "excel":
        df = dataset_obj.get("sheets", {}).get(sheet_key)
    elif dataset_obj["kind"] == "table":
        df = dataset_obj.get("data")

    if df is None or df.empty:
        return result

    # groupby 列が存在するか確認
    valid_gb = [g for g in groupby if g in df.columns]
    if not valid_gb or vcol not in df.columns:
        return result

    try:
        # --- 代替集計: mean (元は通常 sum) ---
        alt_agg = df.groupby(valid_gb, dropna=True)[vcol].mean()
        alt_sorted = alt_agg.sort_values(ascending=False)
        alt_top_labels = [
            str(idx) if not isinstance(idx, tuple) else str(idx)
            for idx in alt_sorted.head(len(topn)).index
        ]

        # --- 元のトップNラベル ---
        orig_labels = [str(item.get("label", "")) for item in topn]

        # --- 順位変動を計算 ---
        # ケンダルのτ的な簡易比較: 上位N件の重複率
        common = set(orig_labels) & set(alt_top_labels)
        overlap_rate = len(common) / max(len(orig_labels), 1)

        dual_check = {
            "method": "mean_vs_sum",
            "overlap_rate": round(overlap_rate, 3),
            "orig_top3": orig_labels[:3],
            "alt_top3": alt_top_labels[:3],
            "stable": overlap_rate >= 0.6,
        }
        result["_dual_check"] = dual_check

        if overlap_rate < 0.6:
            _dw = (
                f"二重実行チェック: sum集計とmean集計でトップNの一致率が"
                f"{overlap_rate:.0%}と低く、結果が不安定な可能性があります。"
            )
            result.setdefault("warnings", []).append(_dw)
            logger.warning("DualCheck: unstable topN, overlap=%.2f", overlap_rate)
        else:
            logger.info("DualCheck: stable topN, overlap=%.2f", overlap_rate)

    except Exception as e:
        logger.warning("DualCheck error: %s", e)

    return result


# ---------------------------------------------------------------------------
# §CT  Claim根拠トレーサ (Claim Evidence Tracer)
# ---------------------------------------------------------------------------
# 回答内の数値主張を抽出し、data_backed / rag_backed / unverified を付与。
# ハルシネ抑制 + 「どこが弱いか」可視化で改善が回る。
# ---------------------------------------------------------------------------

_CLAIM_NUMBER_RE = re.compile(
    r"(?:約|およそ|推定)?(\d[\d,.]*)\s*(?:件|人|円|%|万|億|千|per100k|kg)?",
)


def _normalize_claim_number(raw: str) -> Optional[str]:
    """Claim抽出した数値文字列を照合用に正規化する。"""
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "")
    # 箇条書き番号由来の "1." などを "1" に寄せる
    if s.endswith(".") and s.count(".") == 1:
        s = s[:-1]
    if not s:
        return None
    try:
        fv = float(s)
    except (TypeError, ValueError):
        return None
    if pd.isna(fv):
        return None
    if fv == int(fv):
        return str(int(fv))
    return str(fv)


def _trace_claims(
    answer: str,
    result: Dict[str, Any],
    rag_evidence: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """回答内の数値主張を検証し、根拠ラベルを付与する。

    Returns:
        annotated_answer: 根拠レポート付き回答
        claim_report: {
            "total_claims": int,
            "data_backed": int,
            "rag_backed": int,
            "unverified": int,
            "claims": [{value, label, source}],
            "numeric_integrity_rate": float,
            "evidence_coverage_rate": float,
        }
    """
    # --- 1. 回答から数値を抽出 ---
    numbers_in_answer: List[str] = []
    for m in _CLAIM_NUMBER_RE.finditer(answer):
        raw_num = m.group(1)
        # 行頭の順序付き箇条書き "1. xxx" は主張値として扱わない
        _line_start = answer.rfind("\n", 0, m.start()) + 1
        _line_prefix = answer[_line_start:m.start()]
        if re.fullmatch(r"\s*", _line_prefix) and str(raw_num).strip().endswith("."):
            continue

        norm_num = _normalize_claim_number(raw_num)
        if not norm_num:
            continue
        try:
            float(norm_num)
            numbers_in_answer.append(norm_num)
        except ValueError:
            pass

    if not numbers_in_answer:
        return answer, {
            "total_claims": 0, "data_backed": 0, "rag_backed": 0,
            "unverified": 0, "claims": [],
            "numeric_integrity_rate": 1.0,
            "evidence_coverage_rate": 1.0,
        }

    # --- 2. Python確定データから数値集合を構築 (analysis_artifacts 単一ソース) ---
    data_numbers: Set[str] = set()
    artifacts = result.get("_analysis_artifacts") or {}

    def _add_num(val):
        """数値を文字列バリエーション付きで data_numbers に追加"""
        if val is None:
            return
        try:
            fv = float(val)
            # 整数表現
            if fv == int(fv):
                data_numbers.add(str(int(fv)))
            # 小数表現
            data_numbers.add(f"{fv:.1f}")
            data_numbers.add(f"{fv:.0f}")
            data_numbers.add(str(val))
            # カンマ区切り表現 (83148 → "83,148")
            if fv == int(fv) and abs(fv) >= 1000:
                data_numbers.add(f"{int(fv):,}")
        except (ValueError, TypeError, OverflowError):
            pass

    # --- 2a. artifacts ベース (単一ソース) ---
    # topn_table
    for item in artifacts.get("topn_table", []):
        _add_num(item.get("value"))
        # value_display もそのまま追加（カンマ区切り等）
        vd = item.get("value_display", "")
        if vd:
            data_numbers.add(vd.replace(",", "").strip())
            data_numbers.add(vd.strip())

    # bottomn_table
    for item in artifacts.get("bottomn_table", []):
        _add_num(item.get("value"))
        vd = item.get("value_display", "")
        if vd:
            data_numbers.add(vd.replace(",", "").strip())

    # trend_table
    for _series in artifacts.get("trend_table", {}).values():
        for pt in _series:
            _add_num(pt.get("value"))

    # summary_stats
    ss = artifacts.get("summary_stats", {})
    for _k in ("total_sum", "total_mean", "total_categories"):
        _add_num(ss.get(_k))

    # strategy_facts
    for sf in artifacts.get("strategy_facts", []):
        for _k in ("prev_value", "latest_value", "change_pct",
                    "top_value", "bottom_value", "gap_ratio",
                    "top_mean", "bottom_mean", "diff_pct",
                    "mean", "std", "cv_pct"):
            _add_num(sf.get(_k))

    # segment_facts
    _sf = artifacts.get("segment_facts", {})
    for seg in _sf.get("segments", []):
        _add_num(seg.get("mean_value"))
        _add_num(seg.get("diff_from_overall_pct"))
        _add_num(seg.get("avg_change_pct"))
        for ex in seg.get("pref_examples", []):
            _add_num(ex.get("value"))
            _add_num(ex.get("change_pct"))

    # trend_facts
    _tf = artifacts.get("trend_facts", {})
    for yt in _tf.get("by_year_total", []):
        _add_num(yt.get("value"))
    for tr in _tf.get("top_regions_latest_year", []):
        _add_num(tr.get("value"))

    # group_stats (segments)
    for seg in artifacts.get("group_stats", []):
        _add_num(seg.get("mean"))
        _add_num(seg.get("diff_from_overall_pct"))
        _add_num(seg.get("count"))
        _add_num(seg.get("avg_change_pct"))
        for ts in seg.get("top_segments", []):
            _add_num(ts.get("mean"))
            _add_num(ts.get("count"))
            _add_num(ts.get("diff_from_overall_pct"))
            for m in ts.get("members", []):
                _add_num(m.get("value"))

    # overview_stats
    ov = artifacts.get("overview_stats", {})
    for _col, stats in ov.get("describe", {}).items():
        for _k in ("mean", "std", "min", "max"):
            _add_num(stats.get(_k))

    # --- 2b. Belt-and-suspenders: raw result からも常に投入（artifacts と重複しても無害）---
    for item in result.get("python_topn", []):
        _add_num(item.get("value"))
    for series in (result.get("python_trend") or {}).values():
        for pt in series:
            _add_num(pt.get("value"))
    for sf in result.get("strategy_facts", []):
        for _k in ("prev_value", "latest_value", "change_pct",
                    "top_value", "bottom_value", "gap_ratio",
                    "top_mean", "bottom_mean", "diff_pct",
                    "mean", "std", "cv_pct",
                    # 旧キー互換
                    "year_change", "year_change_pct", "top_bottom_gap",
                    "segment_gap", "value"):
            _add_num(sf.get(_k))
    for seg in result.get("segments", []):
        _add_num(seg.get("mean"))
        _add_num(seg.get("diff_from_overall_pct"))
        _add_num(seg.get("count"))
        _add_num(seg.get("avg_change_pct"))
        for ts in seg.get("top_segments", []):
            _add_num(ts.get("mean"))
            _add_num(ts.get("count"))
            for m in ts.get("members", []):
                _add_num(m.get("value"))
    # segment_facts (raw)
    _raw_sf = result.get("segment_facts") or {}
    for seg in _raw_sf.get("segments", []):
        _add_num(seg.get("mean_value"))
        _add_num(seg.get("diff_from_overall_pct"))
        _add_num(seg.get("avg_change_pct"))
        for ex in seg.get("pref_examples", []):
            _add_num(ex.get("value"))
    # trend_facts (raw)
    _raw_tf = result.get("trend_facts") or {}
    for yt in _raw_tf.get("by_year_total", []):
        _add_num(yt.get("value"))
    for tr in _raw_tf.get("top_regions_latest_year", []):
        _add_num(tr.get("value"))
    # overview_stats (raw)
    _raw_ov = result.get("overview_stats") or {}
    for _col, stats in _raw_ov.get("describe", {}).items():
        for _k in ("mean", "std", "min", "max"):
            _add_num(stats.get(_k))
    # 行数も追加 (rows excluded 等)
    _add_num(result.get("total_rows_before_filter"))
    _add_num(result.get("total_rows_after_filter"))
    _add_num(result.get("_pref0_excluded"))
    _pref_excl_log = result.get("_pref_exclusion_log") or {}
    if isinstance(_pref_excl_log, dict):
        _add_num(_pref_excl_log.get("rows_excluded"))
        _add_num(_pref_excl_log.get("rows_before"))
        _add_num(_pref_excl_log.get("rows_after"))
        _add_num(_pref_excl_log.get("n_pref_before"))
        _add_num(_pref_excl_log.get("n_pref_after"))
    # total_count / total_sum / total_mean
    _add_num(result.get("total_count"))
    _add_num(result.get("total_sum"))
    _add_num(result.get("total_mean"))

    # --- §CT-DIAG: 証拠セット生存確認ログ ---
    _ct_diag_topn_from_artifacts = artifacts.get("topn_table", [])
    _ct_diag_topn_from_raw = result.get("python_topn", [])
    logger.info(
        "CT-DIAG: artifacts_keys=%s topn_from_artifacts=%d topn_from_raw=%d "
        "evidence_set_size=%d evidence_examples=%s",
        list(artifacts.keys())[:10] if artifacts else "EMPTY",
        len(_ct_diag_topn_from_artifacts),
        len(_ct_diag_topn_from_raw),
        len(data_numbers),
        sorted(list(data_numbers))[:8],
    )

    # --- 3. RAG証拠から数値集合を構築 ---
    rag_numbers: Set[str] = set()
    rag_text_pool = ""
    if rag_evidence:
        for ev in rag_evidence:
            txt = ev.get("quote", "") + " " + ev.get("context", "")
            rag_text_pool += txt + " "
            for rm in _CLAIM_NUMBER_RE.finditer(txt):
                rag_numbers.add(rm.group(1).replace(",", ""))

    # --- 4. 各数値を分類 ---
    claims: List[Dict[str, Any]] = []
    data_backed_count = 0
    rag_backed_count = 0
    unverified_count = 0

    seen = set()
    for num_str in numbers_in_answer:
        if num_str in seen:
            continue
        seen.add(num_str)

        # データ由来チェック
        if num_str in data_numbers:
            claims.append({"value": num_str, "label": "data_backed", "source": "Python算出値"})
            data_backed_count += 1
        # 年数（2000-2099）はデータ参照扱い
        elif num_str.isdigit() and 2000 <= int(num_str) <= 2099:
            claims.append({"value": num_str, "label": "data_backed", "source": "年次参照"})
            data_backed_count += 1
        # 小さい整数（順位など 1-100）は構造的数値としてパス
        elif num_str.isdigit() and int(num_str) <= 100:
            claims.append({"value": num_str, "label": "data_backed", "source": "序数/構造値"})
            data_backed_count += 1
        # RAG証拠にある
        elif num_str in rag_numbers:
            claims.append({"value": num_str, "label": "rag_backed", "source": "RAG証拠"})
            rag_backed_count += 1
        else:
            claims.append({"value": num_str, "label": "unverified", "source": "根拠不明"})
            unverified_count += 1

    total = len(claims)
    backed = data_backed_count + rag_backed_count
    numeric_integrity = backed / total if total > 0 else 1.0
    evidence_coverage = backed / total if total > 0 else 1.0

    claim_report = {
        "total_claims": total,
        "data_backed": data_backed_count,
        "rag_backed": rag_backed_count,
        "unverified": unverified_count,
        "claims": claims,
        "numeric_integrity_rate": round(numeric_integrity, 3),
        "evidence_coverage_rate": round(evidence_coverage, 3),
    }

    # --- 5. 未検証主張がある場合、回答に警告を付記 ---
    annotated = answer

    # スニペット生成ヘルパー: 未検証数値の前後を切り出す
    def _snippet(num_str: str, text: str, ctx_chars: int = 20) -> str:
        """num_str の出現箇所から前後 ctx_chars を切り出す"""
        # カンマ区切り版もチェック
        variants = [num_str]
        try:
            iv = int(num_str)
            if iv >= 1000:
                variants.append(f"{iv:,}")
        except ValueError:
            pass
        for v in variants:
            idx = text.find(v)
            if idx >= 0:
                start = max(0, idx - ctx_chars)
                end = min(len(text), idx + len(v) + ctx_chars)
                return text[start:end].replace("\n", " ")
        return ""

    if unverified_count > 0:
        _unv_claims = [c for c in claims if c["label"] == "unverified"]
        _warn_block = (
            f"\n\n---\n"
            f"### ⚠️ 根拠トレーサ: 未検証の数値が {unverified_count} 件あります\n\n"
            f"以下の数値はPython算出値にもRAG証拠にも見つかりませんでした。"
            f"LLMが生成した可能性があります。\n\n"
        )
        for _uc in _unv_claims[:5]:
            _sn = _snippet(_uc["value"], answer)
            _sn_part = f" （snippet: '{_sn}'）" if _sn else ""
            _warn_block += f"- `{_uc['value']}` — 根拠不明{_sn_part}\n"
        _warn_block += (
            f"\n📊 **数値整合率:** {numeric_integrity:.0%}"
            f" | **根拠被覆率:** {evidence_coverage:.0%}\n"
            f"\n🔍 **証拠セット:** {len(data_numbers)}件"
        )
        # 開発モード時のみ evidence sample を表示
        if _get("dev_mode"):
            _ev_sample = sorted(list(data_numbers))[:10]
            _warn_block += f" | sample: {_ev_sample}"
        _warn_block += "\n"
        annotated += _warn_block

    logger.info(
        "ClaimTracer: total=%d data=%d rag=%d unverified=%d integrity=%.1f%%",
        total, data_backed_count, rag_backed_count, unverified_count,
        numeric_integrity * 100,
    )
    # --- §CT-DIAG: 未検証数値の詳細ログ (サーバー側のみ) ---
    if unverified_count > 0:
        for _uc2 in [c for c in claims if c["label"] == "unverified"][:5]:
            _sn2 = _snippet(_uc2["value"], answer)
            logger.warning(
                "CT-UNVERIFIED: value=%s snippet='%s' in_data=%s",
                _uc2["value"], _sn2,
                _uc2["value"] in data_numbers,
            )

    return annotated, claim_report


# ---------------------------------------------------------------------------
# §KPI  精度KPI計測フレーム (Precision KPI Framework)
# ---------------------------------------------------------------------------
# 3指標: 数値整合率(numeric_integrity), 根拠被覆率(evidence_coverage),
#         矛盾率(contradiction_rate)
# セッション単位で蓄積し、精度劣化の検知に使う。
# ---------------------------------------------------------------------------

def _compute_precision_kpi(
    answer: str,
    result: Dict[str, Any],
    claim_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """回答全体の精度KPIを算出する。

    Returns:
        {
          "numeric_integrity_rate": float,   # Python算出値と合致する数値の割合
          "evidence_coverage_rate": float,    # data/RAG根拠のある主張の割合
          "contradiction_rate": float,        # 矛盾検出率 (0に近いほど良い)
          "dual_check_stable": bool,          # 二重実行チェック安定性
          "overall_precision_score": float,   # 総合精度スコア (0-1)
        }
    """
    kpi: Dict[str, Any] = {}

    # --- 1. Claim Tracer 由来 (あれば流用) ---
    if claim_report:
        kpi["numeric_integrity_rate"] = claim_report.get("numeric_integrity_rate", 1.0)
        kpi["evidence_coverage_rate"] = claim_report.get("evidence_coverage_rate", 1.0)
    else:
        kpi["numeric_integrity_rate"] = 1.0
        kpi["evidence_coverage_rate"] = 1.0

    # --- 2. 矛盾率: 回答内の自己矛盾を検出 ---
    contradictions = 0
    total_checks = 0

    # topN の 1位 と回答内の「1位」記述が合致するか
    topn = result.get("python_topn", [])
    if topn:
        first_label = str(topn[0].get("label", ""))
        first_value = topn[0].get("value")
        if first_label and first_label in answer:
            total_checks += 1
            # OK: 1位ラベルが回答に含まれる
        elif first_label:
            total_checks += 1
            contradictions += 1  # 1位ラベルが回答に無い = 矛盾の可能性

        # 1位の値が回答に含まれるか
        if first_value is not None:
            fv_str = str(int(first_value)) if float(first_value) == int(first_value) else f"{first_value:.1f}"
            total_checks += 1
            if fv_str not in answer:
                contradictions += 1

    # trend 系: 「増加」「減少」の記述と actual trend の整合
    trend = result.get("python_trend") or {}
    for _series_name, pts in trend.items():
        if len(pts) >= 2:
            first_val = pts[0].get("value", 0)
            last_val = pts[-1].get("value", 0)
            total_checks += 1
            if last_val > first_val:
                # 実際は増加 → 「減少」と記述していたら矛盾
                if "減少" in answer and _series_name in answer:
                    contradictions += 1
            elif last_val < first_val:
                if "増加" in answer and _series_name in answer:
                    contradictions += 1

    kpi["contradiction_rate"] = round(
        contradictions / max(total_checks, 1), 3
    )

    # --- 3. 二重実行チェック安定性 ---
    dual = result.get("_dual_check", {})
    kpi["dual_check_stable"] = dual.get("stable", True)

    # --- 4. 総合精度スコア ---
    _integrity = kpi["numeric_integrity_rate"]
    _coverage = kpi["evidence_coverage_rate"]
    _contra = kpi["contradiction_rate"]
    _dual_bonus = 1.0 if kpi["dual_check_stable"] else 0.9

    kpi["overall_precision_score"] = round(
        (0.4 * _integrity + 0.3 * _coverage + 0.3 * (1.0 - _contra)) * _dual_bonus,
        3,
    )

    return kpi


def _store_precision_kpi(kpi: Dict[str, Any]):
    """精度KPIをセッション履歴に蓄積する。"""
    history: List[Dict[str, Any]] = _get("precision_kpi_history") or []
    import datetime as _dt
    kpi["timestamp"] = _dt.datetime.now().isoformat()
    history.append(kpi)
    # 直近50件のみ保持
    if len(history) > 50:
        history = history[-50:]
    _set("precision_kpi_history", history)
    logger.info(
        "PrecisionKPI: integrity=%.1f%% coverage=%.1f%% contra=%.1f%% overall=%.3f",
        kpi.get("numeric_integrity_rate", 0) * 100,
        kpi.get("evidence_coverage_rate", 0) * 100,
        kpi.get("contradiction_rate", 0) * 100,
        kpi.get("overall_precision_score", 0),
    )


# ---------------------------------------------------------------------------
# §14  じっくり解析: 3ステップ品質レビュー (表データ用)
# ---------------------------------------------------------------------------

_REVIEW_SYSTEM = (
    "あなたはデータ分析品質レビューの専門家です。"
    "ドラフト回答を以下の観点で評価してください:\n\n"
    "1. ユーザー質問に正しく答えているか（未回答要素の検出）\n"
    "2. 根拠データが提示できているか（集計/抽出の有無）\n"
    "3. 推測で断言していないか（知ったか禁止）\n"
    "4. 欠損・偏り・粒度不足の注意点を明示できているか\n"
    "5. 追加すると良いデータ提案を最大3つ提示できているか\n"
    "6. 読みやすい構造になっているか（長すぎない）\n\n"
    "問題点をリスト化し、改善指示を出してください。"
    "問題がなければ「品質OK」と記載してください。"
)


def _apply_quality_review(
    question: str,
    draft_answer: str,
    result: Dict[str, Any],
) -> str:
    """Draft回答に対してSelf-Review → Revise の2ステップを適用する。

    SPEC §14.2 に準拠: Step2(レビュー) → Step3(改善して最終回答)。
    """
    llm = _get_llm(temperature=0.2)
    conv_ctx = _get_conversation_summary()

    # --- Step 2: Self-Review ---
    review_resp = llm.invoke([
        {"role": "system", "content": _REVIEW_SYSTEM},
        {"role": "user", "content": (
            f"{conv_ctx}"
            f"【ユーザーの質問】\n{question}\n\n"
            f"【ドラフト回答】\n{draft_answer}\n\n"
            f"上記回答を6つの評価観点でレビューしてください。"
        )},
    ])
    review = review_resp.content

    # レビュー結果が「品質OK」のみなら改善不要
    if "品質OK" in review and len(review) < 100:
        return draft_answer

    # --- Step 3: Revise ---
    revise_resp = llm.invoke([
        {"role": "system", "content": (
            "あなたはデータ分析結果を文章化する専門家です。"
            "レビュー指摘を反映して最終回答を生成してください。"
            "ただし、factsブロックに無い数値を追加してはいけません。"
            "構造は ■結論 ■根拠データ ■洞察 ■提案 ■注意点 の形式を維持してください。"
        )},
        {"role": "user", "content": (
            f"{conv_ctx}"
            f"【ユーザーの質問】\n{question}\n\n"
            f"【ドラフト回答】\n{draft_answer}\n\n"
            f"【レビュー指摘】\n{review}\n\n"
            f"レビュー指摘を反映した最終回答を生成してください。"
        )},
    ])
    return revise_resp.content


def _build_proposal_evidence_sources(result: Dict[str, Any]) -> List[Dict[str, str]]:
    """提案に紐づける根拠ID一覧を構築する（データ根拠 + RAG一致根拠）。"""
    sources: List[Dict[str, str]] = []

    # S系: Python算出ファクト
    _sid = 1
    for sf in (result.get("strategy_facts") or [])[:10]:
        if not isinstance(sf, dict):
            continue
        ft = sf.get("type", "fact") if isinstance(sf, dict) else "fact"
        txt = ""
        if ft == "year_change":
            prev_year = sf.get("prev_year")
            latest_year = sf.get("latest_year")
            change_pct = sf.get("change_pct")
            if prev_year is None or latest_year is None or change_pct is None:
                continue
            txt = f"{prev_year}→{latest_year} {change_pct}%"
        elif ft == "top_bottom_gap":
            top_label = sf.get("top_label")
            bottom_label = sf.get("bottom_label")
            gap_ratio = sf.get("gap_ratio")
            if top_label is None or bottom_label is None:
                continue
            if gap_ratio is not None and not pd.isna(gap_ratio):
                txt = f"{top_label} vs {bottom_label} {gap_ratio}倍"
            else:
                txt = f"{top_label} vs {bottom_label} 差分"
        elif ft == "segment_gap":
            top_segment = sf.get("top_segment")
            bottom_segment = sf.get("bottom_segment")
            if top_segment is None or bottom_segment is None:
                continue
            if sf.get("diff_pct") is not None and not pd.isna(sf.get("diff_pct")):
                txt = f"{top_segment} vs {bottom_segment} 差{sf.get('diff_pct')}%"
            elif sf.get("gap_ratio") is not None and not pd.isna(sf.get("gap_ratio")):
                txt = f"{top_segment} vs {bottom_segment} 約{sf.get('gap_ratio')}倍"
            else:
                txt = f"{top_segment} vs {bottom_segment} 差分"
        elif ft == "variability":
            # variability は補助根拠として扱い、不完全値は除外
            column = sf.get("column") or sf.get("axis")
            cv_pct = sf.get("cv_pct") if sf.get("cv_pct") is not None else sf.get("cv")
            if not column or cv_pct is None or pd.isna(cv_pct):
                continue
            txt = f"{column}: 変動係数={cv_pct}%"
        else:
            continue

        txt = str(txt).replace("\n", " ").strip()
        if not txt or "?" in txt:
            continue
        sources.append({"id": f"S{_sid}", "kind": "data", "text": txt[:140]})
        _sid += 1
        if _sid > 8:
            break

    # R系: RAG一致点
    rc = result.get("rag_consistency") or {}
    for idx, m in enumerate((rc.get("matched") or [])[:5], 1):
        if isinstance(m, dict):
            txt = m.get("point") or m.get("quote") or "RAG一致根拠"
        else:
            txt = str(m)
        sources.append({"id": f"R{idx}", "kind": "rag", "text": str(txt)[:100]})

    return sources


def _extract_section(answer: str, section_title: str) -> Tuple[Optional[int], Optional[int]]:
    """「■ section_title」セクションの範囲(start, end)を返す。"""
    m = re.search(rf"^■\s*{re.escape(section_title)}\b.*$", answer, re.MULTILINE)
    if not m:
        return None, None
    start = m.start()
    next_m = re.search(r"^■\s*", answer[m.end():], re.MULTILINE)
    end = (m.end() + next_m.start()) if next_m else len(answer)
    return start, end


def _dedupe_exact_line(answer: str, target_line: str) -> str:
    lines = answer.splitlines()
    seen = False
    out: List[str] = []
    for ln in lines:
        if ln.strip() == target_line:
            if seen:
                continue
            seen = True
        out.append(ln)
    return "\n".join(out)


def _is_strategy_insufficient(result: Dict[str, Any]) -> bool:
    return (
        result.get("intent") == "strategy_suggest"
        and result.get("strategy_evidence_level") == "insufficient"
    )


def _is_strategy_national_count_mode(result: Dict[str, Any]) -> bool:
    metric_type = (
        result.get("strategy_metric_type")
        or result.get("metric_to_use")
        or _classify_metric_type(result.get("used_value_col", ""))
    )
    return (
        result.get("intent") == "strategy_suggest"
        and result.get("strategy_scope") == "national"
        and metric_type == "count"
    )


def _normalize_blocked_reasons(reasons: Any) -> List[str]:
    if not isinstance(reasons, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for r in reasons:
        txt = str(r or "").strip()
        if not txt:
            continue
        txt = re.sub(r"(?:\[品質検証\]\s*){2,}", "[品質検証] ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt not in seen:
            seen.add(txt)
            out.append(txt)
    return out


def _polish_answer_structure(answer: str) -> str:
    """回答全体の見出し境界・重複注記を汎用整形する。"""
    if not answer:
        return answer

    out = answer.replace("\r\n", "\n")
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"(■\s*提案)\s*※", r"\1\n※", out)

    _headers = (
        r"結論(?:（[^）]+）)?|根拠データ|洞察|提案|注意点(?:/不足データ)?|"
        r"不足理由|指標品質ブロック理由|不足しているデータ|なぜ必要か|追加方法|"
        r"結合キー|このアプリでの追加手順|データ追加後にできること|代替可能分析"
    )
    out = re.sub(rf"^(■\s*(?:{_headers})(?:\s*[:：].*)?)\s+(?=\S)", r"\1\n\n", out, flags=re.MULTILINE)
    out = re.sub(rf"([^\n])\s*(■\s*(?:{_headers})(?:\s*[:：].*)?)", r"\1\n\n\2", out)
    out = re.sub(rf"^(■\s*(?:{_headers})(?:\s*[:：].*)?)\n(?!\n)", r"\1\n\n", out, flags=re.MULTILINE)

    _count_note = "※本提案は件数(count)ベースの参考案です。地域優先度・配分判断は率/ASRで再検証してください。"
    out = _dedupe_exact_line(out, _count_note)
    out = _dedupe_exact_line(out, "※根拠ID候補が不足しているため、提案は参考レベルです。")

    return out.strip()


def _enforce_proposal_evidence_links(answer: str, result: Dict[str, Any]) -> str:
    """■提案の各提案行に根拠IDを付与し、根拠リンク表を追記する。"""
    st, ed = _extract_section(answer, "提案")
    if st is None or ed is None:
        return answer

    section = answer[st:ed]
    sources = _build_proposal_evidence_sources(result)
    source_ids = [s["id"] for s in sources]

    lines = section.splitlines()
    cleaned_lines: List[str] = []
    in_links = False
    for ln in lines:
        s = ln.strip()
        if re.match(r"^提案の根拠リンク[:：]?$", s):
            in_links = True
            continue
        if in_links:
            if (not s) or re.match(r"^-\s*\[[SR]\d+\]", s):
                continue
            in_links = False
        if re.match(r"^-\s*\[[SR]\d+\]", s):
            continue
        cleaned_lines.append(ln)
    lines = cleaned_lines
    patched: List[str] = []
    sid_idx = 0
    proposal_line_count = 0

    for ln in lines:
        s = ln.strip()
        is_bullet = bool(re.match(r"^(?:[-・●•*]|\d+[\.)])\s+", s))
        # 箇条書き以外でも「提案本文らしい行」は根拠ID対象にする
        is_proposal_like = (
            bool(s)
            and not s.startswith("■")
            and not s.startswith("※")
            and not s.startswith("提案の根拠リンク")
            and not s.startswith("[S")
            and not s.startswith("[R")
            and not s.endswith("への施策")
            and "提案します" not in s
            and (":" in s or "。" in s)
        )
        if is_bullet or is_proposal_like:
            proposal_line_count += 1
            if ("[S" not in ln and "[R" not in ln) and source_ids:
                _sid = source_ids[sid_idx % len(source_ids)]
                sid_idx += 1
                ln = ln.rstrip() + f" [{_sid}]"
        patched.append(ln)

    if proposal_line_count == 0:
        patched.append("- ※提案本文に根拠IDを付与できなかったため、参考案として扱ってください。")

    if sources:
        patched.append("")
        patched.append("提案の根拠リンク:")
        for s in sources[:10]:
            patched.append(f"- [{s['id']}] {str(s['text']).replace(chr(10), ' ')[:140]}")
    else:
        patched.append("")
        patched.append("- ※根拠ID候補が不足しているため、提案は参考レベルです。")

    return _polish_answer_structure(answer[:st] + "\n".join(patched) + answer[ed:])


def _apply_count_only_constraint_post(answer: str, result: Dict[str, Any]) -> str:
    """count-only 時の断定表現を抑制し、提案を制約付き表現へ寄せる。"""
    sq = result.get("strategy_quality") or {}
    is_count_only = bool(sq.get("count_only")) or (result.get("strategy_metric_type") == "count")
    if not is_count_only:
        return answer

    replaced = answer
    repl = {
        "最優先": "優先候補（要追加検証）",
        "優先順位": "検討優先度（参考）",
        "重点地域": "注視地域（参考）",
        "重点配分": "重点検討",
        "資源配分": "資源配置の検討",
        "資源配分を決定": "資源配分の検討材料",
        "配分を決定": "配分の検討材料",
    }
    for k, v in repl.items():
        replaced = replaced.replace(k, v)

    st, ed = _extract_section(replaced, "提案")
    if st is not None and ed is not None:
        section = replaced[st:ed]
        if "件数のみ" not in section and "人口差" not in section:
            header_note = (
                "■ 提案\n"
                "※本提案は件数(count)ベースの参考案です。地域優先度・配分判断は率/ASRで再検証してください。\n"
            )
            section = re.sub(r"^■\s*提案\s*", header_note, section, count=1, flags=re.MULTILINE)
            replaced = replaced[:st] + section + replaced[ed:]

    _count_note = "※本提案は件数(count)ベースの参考案です。地域優先度・配分判断は率/ASRで再検証してください。"
    replaced = _dedupe_exact_line(replaced, _count_note)
    return _polish_answer_structure(replaced)


def _compute_rag_weighted_alignment(result: Dict[str, Any]) -> Dict[str, Any]:
    """RAG一致/矛盾/不明から重み付き整合スコアを算出する。"""
    rc = result.get("rag_consistency") or {}
    m = len(rc.get("matched") or [])
    c = len(rc.get("conflicts") or [])
    u = len(rc.get("unknowns") or [])
    status = rc.get("status", "unknown")

    base = 50 + (10 * m) - (12 * c) - (4 * u)
    if status == "consistent":
        base += 10
    elif status == "inconsistent":
        base -= 10
    elif status == "partial":
        base += 2
    score = max(0, min(100, base))

    return {
        "score": score,
        "matched": m,
        "conflicts": c,
        "unknowns": u,
        "status": status,
    }


def _reorder_proposals_by_rag_signal(answer: str, result: Dict[str, Any]) -> str:
    """RAG整合シグナルで■提案の箇条書き順を軽く最適化する。"""
    st, ed = _extract_section(answer, "提案")
    if st is None or ed is None:
        return answer

    section = answer[st:ed]
    lines = [
        ln for ln in section.splitlines()
        if not re.match(r"^\s*※RAG整合重み付けスコア:", ln.strip())
    ]

    rc = result.get("rag_consistency") or {}
    pos_text = " ".join([
        x.get("point", "") if isinstance(x, dict) else str(x)
        for x in (rc.get("matched") or [])
    ])
    neg_text = " ".join([
        x.get("point", "") if isinstance(x, dict) else str(x)
        for x in (rc.get("conflicts") or [])
    ])

    pos_tokens = set(re.findall(r"[\w一-龥ぁ-んァ-ヶ]{2,}", pos_text))
    neg_tokens = set(re.findall(r"[\w一-龥ぁ-んァ-ヶ]{2,}", neg_text))

    bullet_idx: List[int] = []
    bullet_lines: List[str] = []
    bullet_scores: List[int] = []

    for i, ln in enumerate(lines):
        s = ln.strip()
        if re.match(r"^(?:[-・]|\d+[\.)])\s+", s):
            toks = set(re.findall(r"[\w一-龥ぁ-んァ-ヶ]{2,}", s))
            sc = len(toks & pos_tokens) - len(toks & neg_tokens)
            bullet_idx.append(i)
            bullet_lines.append(ln)
            bullet_scores.append(sc)

    if len(bullet_lines) >= 2 and len(set(bullet_scores)) > 1:
        ordered = [x for _, x in sorted(zip(bullet_scores, bullet_lines), key=lambda z: z[0], reverse=True)]
        for j, i in enumerate(bullet_idx):
            lines[i] = ordered[j]

    ragw = _compute_rag_weighted_alignment(result)
    lines.append("")
    lines.append(
        f"※RAG整合重み付けスコア: {ragw['score']}/100 "
        f"(matched={ragw['matched']} conflicts={ragw['conflicts']} unknowns={ragw['unknowns']})"
    )
    result["_rag_weighted_alignment"] = ragw

    return _polish_answer_structure(answer[:st] + "\n".join(lines) + answer[ed:])


def _needs_final_quality_retry(kpi: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """最終品質ゲート: 下限未達なら再生成を要求する。"""
    reasons: List[str] = []
    if kpi.get("numeric_integrity_rate", 1.0) < 0.90:
        reasons.append("数値整合率が90%未満")
    if kpi.get("evidence_coverage_rate", 1.0) < 0.90:
        reasons.append("根拠被覆率が90%未満")
    if kpi.get("contradiction_rate", 0.0) > 0.15:
        reasons.append("矛盾率が15%超")
    if kpi.get("overall_precision_score", 1.0) < 0.85:
        reasons.append("総合精度スコアが0.85未満")
    return (len(reasons) > 0), reasons


def _needs_unverified_retry(claim_report: Optional[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """未検証数値が1件でもある場合の強制再生成判定。"""
    if not claim_report:
        return False, []
    unv = int(claim_report.get("unverified", 0) or 0)
    if unv <= 0:
        return False, []
    vals = [
        str(c.get("value"))
        for c in (claim_report.get("claims") or [])
        if isinstance(c, dict) and c.get("label") == "unverified"
    ]
    vals = vals[:5]
    reasons = [f"未検証数値が{unv}件残存"]
    if vals:
        reasons.append("未検証値: " + ", ".join(vals))
    return True, reasons


def _final_quality_refine(
    question: str,
    answer: str,
    result: Dict[str, Any],
    fail_reasons: List[str],
) -> str:
    """品質ゲート未達時の最終リライト（1回のみ）。"""
    try:
        llm = _get_llm(temperature=0.1)
        conv_ctx = _get_conversation_summary()
        artifacts = result.get("_analysis_artifacts") or _build_analysis_artifacts(result)
        artifacts_json = json.dumps(artifacts, ensure_ascii=False, default=str)

        resp = llm.invoke([
            {"role": "system", "content": (
                "あなたはデータ分析回答の最終品質ゲート担当です。"
                "internal_evidenceにある数値だけで、回答を過不足なく修正してください。"
                "形式は ■結論 ■根拠データ ■洞察 ■提案 ■注意点 を維持。"
                "新しい数値・固有名詞の追加は禁止。"
            )},
            {"role": "user", "content": (
                f"{conv_ctx}"
                f"【質問】\n{question}\n\n"
                f"【品質未達理由】\n- " + "\n- ".join(fail_reasons) + "\n\n"
                f"【internal_evidence】\n```json\n{artifacts_json}\n```\n\n"
                f"【現在の回答】\n{answer}\n\n"
                f"上記未達理由を解消するように最終回答を再生成してください。"
            )},
        ])
        return resp.content
    except Exception as e:
        logger.warning("Final quality refine failed: %s", e)
        return answer


# ---------------------------------------------------------------------------
# §13  会話ラリー: 要約メモ自動更新 + コンテキスト注入
# ---------------------------------------------------------------------------

_SUMMARY_MAX_TURNS = 5  # 要約対象の直近往復数

def _update_conversation_summary() -> None:
    """直近N往復の会話をLLMで要約し session_state に保存する。

    メッセージ数が前回更新時から変化していない場合はスキップする。
    全プロンプトに注入される「セッション内一時記憶」の本体。
    """
    msgs = _get("messages") or []
    n_msgs = len(msgs)
    last_turn = _get("conversation_summary_turn") or 0

    # 変化なし → スキップ
    if n_msgs <= last_turn:
        return
    # 最低2メッセージ（1往復）以上ないと要約しない
    if n_msgs < 2:
        return

    # 直近 N 往復分を抽出
    tail = msgs[-(_SUMMARY_MAX_TURNS * 2):]
    parts: List[str] = []
    for m in tail:
        role_ja = "ユーザー" if m["role"] == "user" else "AI"
        content = m.get("content", "")
        # アップロードメッセージは概要のみ
        if "読み込みました" in content and len(content) > 200:
            content = content.split("\n")[0]
        # 長い回答は先頭だけ取る
        if len(content) > 400:
            content = content[:400] + "…"
        parts.append(f"[{role_ja}] {content}")

    dialog_text = "\n".join(parts)

    try:
        llm = _get_llm(temperature=0.0)
        resp = llm.invoke([
            {"role": "system", "content": (
                "あなたは会話の要約者です。"
                "以下の対話を200文字以内の日本語で要約してください。"
                "ユーザーが何を聞き、AIが何を答えたか、現在の分析テーマ・文脈を簡潔に。"
                "箇条書きで構いません。"
            )},
            {"role": "user", "content": dialog_text},
        ])
        _set("conversation_summary", resp.content.strip())
    except Exception as e:
        logger.warning(f"Conversation summary update failed: {e}")
        # フォールバック: 直近の user メッセージだけ保持
        last_user = [m["content"][:100] for m in tail if m["role"] == "user"]
        _set("conversation_summary", "直近の質問: " + " / ".join(last_user[-3:]))

    _set("conversation_summary_turn", n_msgs)


def _get_conversation_summary() -> str:
    """現在の会話要約メモを取得する。プロンプト注入用。"""
    summary = _get("conversation_summary") or ""
    if not summary:
        return ""
    return f"【会話の文脈（要約メモ）】\n{summary}\n\n"


def _build_chat_context(max_turns: int = 3) -> str:
    """要約メモ + 直近の生メッセージ抜粋を返す。

    §13: 全プロンプトに注入する会話コンテキスト。
    要約メモが主、直近1-2往復の生テキストが補助。
    """
    # 要約メモ（LLMで圧縮済み）
    summary_part = _get_conversation_summary()

    # 直近の生メッセージ（要約では漏れる最新ターンの補完用）
    msgs = _get("messages") or []
    if not msgs:
        return summary_part

    raw_parts: List[str] = []
    count = 0
    for msg in reversed(msgs):
        if count >= max_turns * 2:
            break
        role_ja = "ユーザー" if msg["role"] == "user" else "AI"
        content = msg.get("content", "")
        if "読み込みました" in content and len(content) > 200:
            content = content.split("\n")[0]
        if len(content) > 300:
            content = content[:300] + "…"
        raw_parts.insert(0, f"[{role_ja}] {content}")
        count += 1

    if not raw_parts:
        return summary_part

    raw_section = "【直近の会話】\n" + "\n".join(raw_parts) + "\n\n"
    return summary_part + raw_section


# ---------------------------------------------------------------------------
# §AA  Analysis Artifacts — 根拠の単一ソース
# ---------------------------------------------------------------------------
# Python集計結果を「analysis_artifacts」という 1 つの JSON に集約する。
# LLM文章化もCTもこの JSON のみを参照する。
# ---------------------------------------------------------------------------

def _build_analysis_artifacts(
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """result dict から LLM に渡す「根拠の単一ソース」JSON を構築する。

    LLM の文章化もClaim Tracer もこの JSON だけを見ることで、
    照合先の分散による数値捏造を防ぐ。
    """
    _prompt_mt = (
        result.get("strategy_metric_type")
        or result.get("metric_to_use")
        or _classify_metric_type(result.get("used_value_col", ""))
    )

    artifacts: Dict[str, Any] = {
        "analysis_mode": result.get("intent", "unknown"),
        "metrics_used": result.get("used_value_col", ""),
        "metrics_type": _prompt_mt,
        "used_sheet": result.get("used_sheet", ""),
        "used_axis_cols": result.get("used_axis_cols", []),
        "applied_filters": result.get("applied_filters", {}),
        "year_used": result.get("year_used"),
        "excluded_national": result.get("excluded_national", False),
        "rows_before_filter": result.get("total_rows_before_filter"),
        "rows_after_filter": result.get("total_rows_after_filter"),
    }

    # --- topn_table ---
    topn = result.get("python_topn", [])
    if topn:
        artifacts["topn_table"] = [
            {
                "rank": r.get("rank"),
                "label": r.get("label", ""),
                "value": r.get("value"),
                "value_display": _format_number(r.get("value"), metric_type=_prompt_mt),
            }
            for r in topn
        ]

    # --- bottomn_table ---
    bottomn = result.get("python_bottomn", [])
    if bottomn:
        artifacts["bottomn_table"] = [
            {
                "label": r.get("label", ""),
                "value": r.get("value"),
                "value_display": _format_number(r.get("value"), metric_type=_prompt_mt),
            }
            for r in bottomn
        ]

    # --- trend_table ---
    trend_data = result.get("python_trend", {})
    if trend_data:
        artifacts["trend_table"] = {}
        for cat_label, ts in trend_data.items():
            artifacts["trend_table"][cat_label] = [
                {
                    "year": pt.get("year"),
                    "value": pt.get("value"),
                    "value_display": _format_number(pt.get("value"), metric_type=_prompt_mt),
                }
                for pt in ts
            ]

    # --- summary_stats ---
    if result.get("total_count"):
        artifacts["summary_stats"] = {
            "total_categories": result.get("total_count"),
            "total_sum": result.get("total_sum"),
            "total_sum_display": _format_number(result.get("total_sum", 0), metric_type=_prompt_mt),
            "total_mean": result.get("total_mean"),
            "total_mean_display": _format_number(result.get("total_mean", 0), metric_type=_prompt_mt),
        }

    # --- overview_stats ---
    overview = result.get("overview_stats", {})
    if overview:
        artifacts["overview_stats"] = overview

    # --- group_stats (segments) ---
    segments = result.get("segments", [])
    if segments:
        artifacts["group_stats"] = segments

    # --- segment_facts ---
    sf = result.get("segment_facts", {})
    if sf and sf.get("segments"):
        artifacts["segment_facts"] = sf

    # --- trend_facts ---
    tf = result.get("trend_facts", {})
    if tf and tf.get("by_year_total"):
        artifacts["trend_facts"] = tf

    # --- strategy_facts ---
    strat_facts = result.get("strategy_facts", [])
    if strat_facts:
        artifacts["strategy_facts"] = strat_facts

    # --- strategy_quality ---
    sq = result.get("strategy_quality")
    if sq:
        artifacts["strategy_quality"] = sq

    # --- strategy_proposal_skeleton ---
    skel = result.get("strategy_proposal_skeleton")
    if skel:
        artifacts["strategy_proposal_skeleton"] = skel

    # --- evidence_level ---
    ev = result.get("strategy_evidence_level")
    if ev:
        artifacts["evidence_level"] = ev
        artifacts["evidence_note"] = result.get("evidence_note", "")
        artifacts["strategy_scope"] = result.get("strategy_scope", "")

    # --- metric_switch_status ---
    mss = result.get("metric_switch_status")
    if mss:
        artifacts["metric_switch_status"] = mss

    # --- segment_bins ---
    sbins = result.get("segment_bins")
    if sbins:
        artifacts["segment_bins"] = sbins

    # --- phase ---
    phase = result.get("strategy_phase")
    if phase:
        artifacts["strategy_phase"] = phase
        artifacts["strategy_phase_actions"] = result.get("strategy_phase_actions", [])
        yp = result.get("_year_pattern")
        if yp:
            artifacts["year_pattern"] = yp

    # --- warnings ---
    warnings = result.get("warnings", [])
    if warnings:
        artifacts["warnings"] = warnings

    # --- missing_axes ---
    missing = result.get("missing_axes", [])
    if missing:
        artifacts["missing_axes"] = missing

    # --- selected_metric ---
    sel_m = result.get("selected_metric")
    if sel_m:
        artifacts["selected_metric"] = sel_m
        if sel_m.get("upgraded"):
            artifacts["metric_upgrade_reason"] = result.get("metric_upgrade_reason", "")
            artifacts["original_value_col"] = result.get("original_value_col", "")

    # --- population_recommendation ---
    pr = result.get("population_recommendation")
    if pr:
        artifacts["population_recommendation"] = pr

    # --- insufficiency_guide ---
    ig = result.get("insufficiency_guide")
    if ig:
        artifacts["insufficiency_guide"] = ig

    return artifacts


def _render_strategy_count_national_response(result: Dict[str, Any]) -> str:
    """count×national の戦略提案を固定フォーマットで生成する。"""
    tf = result.get("trend_facts") or {}
    result["_deterministic_strategy_mode"] = "national_count"
    by_year = tf.get("by_year_total") or []
    guide = result.get("insufficiency_guide") or {}
    mss = result.get("metric_switch_status") or {}
    blocked = _normalize_blocked_reasons(mss.get("blocked_reason", []))

    lines: List[str] = [
        "■ 結論",
        "",
        "本分析は全国集計の件数(count)ベースの参考分析です。"
        "地域別の優先度・配分判断はできないため、全国共通施策の検討材料として使用してください。",
        "",
        "■ 根拠データ",
        "",
    ]

    if by_year:
        lines.append("| 年次 | 件数 |")
        lines.append("|---|---:|")
        for row in by_year:
            lines.append(
                f"| {row.get('year', '-')} | {_format_number(row.get('value'), metric_type='count')} |"
            )
        if len(by_year) >= 2:
            latest = by_year[-1]
            prev = by_year[-2]
            if prev.get("value") not in (None, 0) and latest.get("value") is not None:
                chg = round((latest["value"] - prev["value"]) / prev["value"] * 100, 1)
                lines.append("")
                lines.append(
                    f"直近では {prev.get('year')}→{latest.get('year')} で {chg:+.1f}% 変化しています。"
                )
    else:
        lines.append("- 年次推移データが不足しているため、時系列比較は限定的です。")

    lines.extend([
        "",
        "■ 洞察",
        "",
        "全国集計の件数データから、年次の増減傾向は把握できます。"
        "一方で、地域差やリスク差は評価できません。",
        "",
        "■ 提案",
        "",
        "※本提案は件数(count)ベースの参考案です。地域優先度・配分判断は率/ASRで再検証してください。",
    ])
    lines.append("")

    can_props = guide.get("can_propose") or []
    if can_props:
        for p in can_props[:5]:
            lines.append(f"- {p}")
    else:
        lines.extend([
            "- 受診率改善（受診導線・予約アクセス最適化）",
            "- 精検フォロー率向上（再受診・精密検査完了率の改善）",
            "- 啓発活動の強化（対象チャネルの見直し）",
        ])

    lines.extend([
        "",
        "■ 注意点/不足データ",
        "",
        "- 本分析は件数(count)のみであり、人口規模差を補正していません。",
        "- 率(rate)/ASR を追加すると、地域比較と優先度判断の信頼性が向上します。",
    ])

    if mss.get("status") in ("fallback", "blocked"):
        if blocked:
            for b in blocked:
                lines.append(f"- 指標切替制約: {b}")
        else:
            lines.append("- 指標切替制約: 率指標（rate/ASR）がどのシートにも存在しません。")

    for miss in (guide.get("missing_data") or [])[:3]:
        lines.append(f"- 不足データ: {miss}")

    return "\n".join(lines)


def _render_strategy_count_regional_response(result: Dict[str, Any]) -> str:
    """count×regional の戦略提案を固定フォーマットで生成する。"""
    result["_deterministic_strategy_mode"] = "regional_count"
    trend_facts = result.get("trend_facts") or {}
    topn = result.get("python_topn") or []
    tf_topn = trend_facts.get("top_regions_latest_year") or []
    if tf_topn:
        topn = [
            {
                "rank": i + 1,
                "label": r.get("label", "-"),
                "value": r.get("value"),
            }
            for i, r in enumerate(tf_topn)
        ]
    sf = result.get("segment_facts") or {}
    segs = sf.get("segments") or []
    facts = result.get("strategy_facts") or []
    guide = result.get("insufficiency_guide") or {}
    mss = result.get("metric_switch_status") or {}
    blocked = _normalize_blocked_reasons(mss.get("blocked_reason", []))
    metric_label = _display_metric_name(result.get("used_value_col", "件数"))
    latest_year = trend_facts.get("latest_year")
    _top_vals = [r.get("value") for r in topn[:5] if r.get("value") is not None]
    _all_same_topn = (len(_top_vals) >= 3 and len(set(_top_vals)) == 1)

    lines: List[str] = [
        "■ 結論",
        "",
        "本分析は地域別の件数(count)ベースの参考分析です。"
        "地域優先度・配分判断は率/ASRで再検証してください。",
        "",
        "■ 根拠データ",
        "",
    ]

    if topn:
        lines.append("| ランク | 地域 | 件数 |")
        lines.append("|---:|---|---:|")
        for r in topn[:5]:
            _label = str(r.get("label", "-")).replace("\r", " ").replace("\n", " ").replace("|", "｜").strip()
            lines.append(
                f"| {r.get('rank', '-')} | {_label} | {_format_number(r.get('value'), metric_type='count')} |"
            )
        lines.append("")
        if latest_year is not None:
            lines.append(f"上記は {metric_label} の上位地域（{latest_year}年基準）の件数です。")
        else:
            lines.append(f"上記は {metric_label} の上位地域（最新年基準）の件数です。")
        if _all_same_topn:
            lines.append("※上位地域の件数が同値のため、順位差の解釈はできません（軸/指標定義の確認を推奨）。")
        lines.append("")
    else:
        lines.append("- ランキング根拠が不足しています。")

    lines.extend(["", "■ 洞察", ""])
    if segs:
        for sg in segs[:3]:
            seg_name = sg.get("segment", "-")
            mv = _format_number(sg.get("mean_value"), metric_type="count")
            dp = sg.get("diff_from_overall_pct")
            if dp is not None:
                lines.append(f"- {seg_name}: 平均={mv}（全体比 {dp:+.1f}%）")
            else:
                lines.append(f"- {seg_name}: 平均={mv}")
        if _all_same_topn:
            lines.append("- 上位地域が同値のため、群間差の解釈は限定的です。")
    else:
        lines.append("- セグメント根拠が不足しているため、地域差の解釈は限定的です。")

    lines.extend([
        "",
        "■ 提案",
        "",
        "※本提案は件数(count)ベースの参考案です。地域優先度・配分判断は率/ASRで再検証してください。",
        "",
    ])

    skeleton = result.get("strategy_proposal_skeleton") or []
    if skeleton:
        for block in skeleton[:3]:
            seg_name = block.get("segment", "セグメント")
            for p in (block.get("proposals") or [])[:2]:
                lines.append(f"- {seg_name}: {p}")
    else:
        lines.extend([
            "- 高需要群: 受診・検診アクセスの維持改善と供給体制の確認",
            "- 中需要群: 需要変化のモニタリングと近隣連携の準備",
            "- 低需要群: 未診断・アクセス障壁の確認と啓発施策の強化",
        ])

    lines.extend(["", "■ 注意点/不足データ", ""])
    for f in facts[:3]:
        if not isinstance(f, dict):
            continue
        if f.get("type") == "year_change" and f.get("change_pct") is not None:
            lines.append(f"- 年次変化根拠: {f.get('prev_year')}→{f.get('latest_year')} {f.get('change_pct')}%")
        if f.get("type") == "top_bottom_gap" and f.get("gap_ratio") is not None:
            lines.append(f"- 上下差根拠: {f.get('top_label')} vs {f.get('bottom_label')} {f.get('gap_ratio')}倍")
        if f.get("type") == "segment_gap":
            if f.get("diff_pct") is not None:
                lines.append(f"- セグメント差根拠: {f.get('top_segment')} vs {f.get('bottom_segment')} 差{f.get('diff_pct')}%")

    lines.append("- 本分析は件数(count)のみであり、人口規模差を補正していません。")
    lines.append("- 率(rate)/ASR を追加すると、地域比較と優先度判断の信頼性が向上します。")
    if mss.get("status") in ("fallback", "blocked"):
        if blocked:
            for b in blocked:
                lines.append(f"- 指標切替制約: {b}")
        else:
            lines.append("- 指標切替制約: 率指標（rate/ASR）がどのシートにも存在しません。")
    for miss in (guide.get("missing_data") or [])[:3]:
        lines.append(f"- 不足データ: {miss}")

    return "\n".join(lines)


def _render_deterministic_analysis_response(result: Dict[str, Any]) -> str:
    """LLMを使わず、Python確定値のみで回答を組み立てる。"""
    intent = result.get("intent", "unknown")
    metric_col = result.get("used_value_col", "値")
    metric_type = (
        result.get("strategy_metric_type")
        or result.get("metric_to_use")
        or (result.get("selected_metric") or {}).get("type")
        or _classify_metric_type(metric_col)
    )
    topn = result.get("python_topn") or []
    trend = result.get("python_trend") or {}
    warnings = result.get("warnings") or []
    mss = result.get("metric_switch_status") or {}

    lines: List[str] = [
        "■ 結論",
        "",
    ]
    if trend:
        lines.append("Pythonで確定した年次推移データに基づき、主要な増減傾向を確認できます。")
    elif topn:
        lines.append("Pythonで確定したランキングデータに基づき、上位カテゴリを特定できます。")
    else:
        lines.append("確定値が不足しているため、追加分析が必要です。")

    lines.extend(["", "■ 根拠データ", ""])
    if topn:
        _mss_for_hdr = result.get("metric_switch_status") or {}
        _metric_hdr = (
            _mss_for_hdr.get("selected_metric_type")
            or result.get("used_value_col")
            or metric_col
            or "値"
        )
        _metric_hdr = str(_metric_hdr).replace("|", " ").strip()
        lines.append(f"| ランク | 地域（ラベル） | 値({_metric_hdr}) |")
        lines.append("|---:|---|---:|")
        for r in topn[:10]:
            v = _format_number(r.get("value"), metric_type=metric_type)
            lines.append(f"| {r.get('rank', '-')} | {r.get('label', '-')} | {v} |")
    else:
        lines.append("- TOPランキングの確定値がありません。")

    lines.extend(["", "■ 洞察", ""])
    if trend:
        for label, ts in trend.items():
            lines.append(f"### {label}")
            lines.append("")
            lines.append("| 年 | 値 |")
            lines.append("|---:|---:|")
            for pt in ts:
                val = _format_number(pt.get("value"), metric_type=metric_type)
                lines.append(f"| {pt.get('year', '-')} | {val} |")
            lines.append("")
    else:
        lines.append("- 年次推移データが不足しているため、時系列の洞察は限定的です。")

    lines.extend(["■ 提案", ""])
    if metric_type == "count":
        lines.append("- 件数ベース分析です。率/ASRでの再検証を推奨します。")
        lines.append("- 都道府県・性別・部位の粒度を固定し、比較軸を明示してください。")
    else:
        lines.append("- 率/ASRベースの比較が可能です。直近年と前年差分の監視を推奨します。")
        lines.append("- 上位カテゴリに対して重点施策を検討してください。")

    lines.extend(["", "■ 注意点", ""])
    if mss.get("status") in ("fallback", "blocked"):
        blocked = _normalize_blocked_reasons(mss.get("blocked_reason", []))
        if blocked:
            for b in blocked:
                lines.append(f"- 指標切替制約: {b}")
    if warnings:
        for w in warnings[:8]:
            lines.append(f"- {w}")
    if not warnings and mss.get("status") not in ("fallback", "blocked"):
        lines.append("- 本回答は Python確定値のみを使用しています。")

    lines.append("")
    lines.append(f"（計算方式: deterministic / intent={intent}）")
    return "\n".join(lines)


def _render_answer(
    user_query: str,
    query_plan: Dict[str, Any],
    result: Dict[str, Any],
    rag_evidence_block: str = "",
) -> str:
    """Python実行結果をLLMで文章化する。確定数値のみを使用。

    rag_evidence_block: Evidence-first RAG で先行取得した証拠ブロック。
    証拠集合にない事実の断定は禁止される。
    """

    # --- strategy insufficient ゲート: v1.0 insufficient → LLM不使用 ---
    _ev_level = result.get("strategy_evidence_level", "")
    if _ev_level == "insufficient":
        def _stable_unique_texts(items: Any) -> List[str]:
            if not isinstance(items, list):
                return []
            out: List[str] = []
            seen: Set[str] = set()
            for it in items:
                txt = str(it or "").strip()
                if not txt:
                    continue
                txt = re.sub(r"\s+", " ", txt).strip()
                if txt not in seen:
                    seen.add(txt)
                    out.append(txt)
            return out

        def _quality_reason_sort_key(txt: str) -> Tuple[int, str]:
            t = txt.lower()
            if "nonnull_ratio" in t:
                return (1, t)
            if "nonzero_ratio" in t:
                return (2, t)
            if "metric_max" in t:
                return (3, t)
            return (9, t)

        result["_deterministic_strategy_mode"] = "insufficient"
        _reasons = _stable_unique_texts(result.get("strategy_insufficient_reasons", []))
        _guide = result.get("insufficiency_guide") or {}
        _mss = result.get("metric_switch_status") or {}
        _blocked_reasons = sorted(
            _normalize_blocked_reasons(_mss.get("blocked_reason", [])),
            key=_quality_reason_sort_key,
        )
        lines = [
            "🔴 根拠不足（insufficient）— 戦略生成を行えません",
            "",
            "■ 結論（不足）",
            "",
            "現在のデータでは、信頼できる施策提案を生成するための根拠が不足しています。",
            "",
            "■ 不足理由",
            "",
        ]
        for r in _reasons:
            lines.append(f"- {r}")
        if not _reasons:
            lines.append("- trend/segment データが共に空です")

        if _blocked_reasons:
            lines.append("")
            lines.append("■ 指標品質ブロック理由")
            lines.append("")
            for br in _blocked_reasons:
                lines.append(f"- {br}")

        # scope 表示
        _scope = _guide.get("scope", "")
        if _scope:
            _scope_ja = "全国集計" if _scope == "national" else "地域別"
            lines.append("")
            lines.append(f"■ 分析スコープ: {_scope}（{_scope_ja}）")

        # 提案可能/不可 (national scope)
        _can = _stable_unique_texts(_guide.get("can_propose", []))
        _cannot = _stable_unique_texts(_guide.get("cannot_propose", []))
        if _can:
            lines.append("")
            lines.append("■ 現在のデータで提案可能")
            lines.append("")
            for c in _can:
                lines.append(f"- ✅ {c}")
        if _cannot:
            lines.append("")
            lines.append("■ 現在のデータでは提案不可")
            lines.append("")
            for c in _cannot:
                lines.append(f"- ⚠️ {c}")

        # 追加データ提案
        # §MISS-CLS: 3パターン分類ヘッダ
        _insuf_header = _classify_metric_insufficiency(result)
        lines.append("")
        lines.append("■ 不足しているデータ")
        lines.append("")
        if _insuf_header and _insuf_header != "不足しているデータ":
            lines.append(f"- {_insuf_header}")
        _missing = _stable_unique_texts(_guide.get("missing_data", []))
        if _missing:
            for m in _missing:
                lines.append(f"- {m}")
        else:
            lines.append("- 2年以上の時系列データ")
            lines.append("- 3カテゴリ以上の地域・属性データ")

        # なぜ必要か
        _why = _stable_unique_texts(_guide.get("reasons", []))
        if _why:
            lines.append("")
            lines.append("■ なぜ必要か")
            lines.append("")
            for w in _why:
                lines.append(f"- {w}")

        # 追加方法
        if _guide.get("how_to_add"):
            lines.append("")
            lines.append("■ 追加方法")
            lines.append("")
            for h in _stable_unique_texts(_guide.get("how_to_add", [])):
                lines.append(f"- {h}")

        # §v1.0 結合キー推奨
        if _guide.get("join_key_note"):
            lines.append("")
            lines.append("■ 結合キー")
            lines.append("")
            lines.append(f"- 🔗 {_guide['join_key_note']}")

        # アプリ内導線
        _nav = _stable_unique_texts(_guide.get("app_navigation", []))
        if _nav:
            lines.append("")
            lines.append("■ このアプリでの追加手順")
            lines.append("")
            for nav in _nav:
                lines.append(f"- 📌 {nav}")

        # 追加したら何ができるか
        _benefits = _stable_unique_texts(_guide.get("benefits_after_add", []))
        if _benefits:
            lines.append("")
            lines.append("■ データ追加後にできること")
            lines.append("")
            for b in _benefits:
                lines.append(f"- ✅ {b}")
        lines.append("")

        # 代替可能分析
        lines.append("■ 代替可能分析")
        lines.append("")
        _alts = _stable_unique_texts(_guide.get("alternatives", []))
        if _alts:
            for alt in _alts:
                lines.append(f"- {alt}")
        else:
            lines.append("- 基本統計量の確認（概要分析）")
            lines.append("- 単純なランキング表示")
        return "\n".join(lines)

    # --- strategy 根拠レベルゲート: v1.0 4段階方式 ---
    if _ev_level and _ev_level != "strong":
        # medium / weak でも拒否しない → LLM に注記付きで渡す
        _ev_note = result.get("evidence_note", "")
        if _ev_note:
            result.setdefault("warnings", [])
            if _ev_note not in result["warnings"]:
                result["warnings"].append(_ev_note)

    # --- trend / segment データ不足ゲート ---
    if result.get("data_insufficient"):
        msg = result.get("data_insufficient_message", "分析に必要なデータが不足しています")
        reasons = result.get("data_insufficient_reasons", [])
        lines = [f"## ⚠️ {msg}\n"]
        if reasons:
            for r in reasons:
                lines.append(f"- {r}")
        lines.append("\nデータの構造・列名をご確認いただくか、別のデータをアップロードしてお試しください。")
        return "\n".join(lines)

    # --- transform intent: 加工結果レポート ---
    if result.get("transform_applied"):
        lines = [
            "## 🔧 データ加工完了\n",
            f"**加工内容:** {result.get('transform_description', '?')}\n",
            f"- 加工前: {result.get('transform_before_shape', '?')}",
            f"- 加工後: {result.get('transform_after_shape', '?')}\n",
            "データセットが更新されました。続けて分析を指示できます。",
        ]
        return "\n".join(lines)

    _metric_type_now = (
        result.get("strategy_metric_type")
        or result.get("metric_to_use")
        or _classify_metric_type(result.get("used_value_col", ""))
    )
    _mss_now = result.get("metric_switch_status") or {}
    _rate_success_now = (
        _mss_now.get("status") == "success"
        and _metric_is_rate_or_asr(_mss_now.get("selected_metric_type", ""))
    )
    if result.get("intent") == "strategy_suggest" and _metric_type_now == "count" and not _rate_success_now:
        if result.get("strategy_scope") == "national":
            return _render_strategy_count_national_response(result)
        return _render_strategy_count_regional_response(result)

    # 主要分析intentはLLMへ計算を丸投げせず、Python確定値のみで回答を生成する
    _deterministic_intents = {
        "trend_summary", "general_analysis", "topn", "topn_trend",
        "compare", "summary", "distribution",
    }
    if result.get("intent") in _deterministic_intents:
        return _render_deterministic_analysis_response(result)

    parts: List[str] = []

    # §PROMPT-FMT: 数値表示で rate/ASR 小数を保持するため metric_type を取得
    _prompt_mt = (
        result.get("strategy_metric_type")
        or result.get("metric_to_use")
        or _classify_metric_type(result.get("used_value_col", ""))
    )

    parts.append(f"【分析意図】{result.get('intent', '?')}")
    parts.append(f"【使用シート】{result.get('used_sheet', '?')}")
    parts.append(f"【使用指標列】{result.get('used_value_col', '?')}")

    # 指標優先選択の記録
    sel_m = result.get("selected_metric")
    if sel_m:
        parts.append(
            f"【選択指標タイプ】{sel_m['type']}  "
            f"(優先選択={'Yes' if sel_m.get('upgraded') else 'No'})")
        if sel_m.get("upgraded"):
            parts.append(
                f"【指標切替理由】{result.get('metric_upgrade_reason', '')}")
            parts.append(
                f"【元の指標列】{result.get('original_value_col', '?')}")

    _ind_sources = result.get("independent_metric_sources") or []
    if _ind_sources:
        parts.append("\n【独立参照ソース（非結合）】")
        for _src in _ind_sources:
            parts.append(
                f"  - シート={_src.get('sheet', '?')} / 指標={', '.join(_src.get('metrics', []))}"
            )

    parts.append(f"【使用軸列】{result.get('used_axis_cols', [])}")
    parts.append(f"【適用フィルタ】{result.get('applied_filters', {})}")

    if result.get("year_used"):
        parts.append(f"【対象年】{result['year_used']}")
    if result.get("excluded_national"):
        parts.append("【全国行】除外済み")

    parts.append(
        f"【フィルタ前行数】{result.get('total_rows_before_filter', '?')}"
    )
    parts.append(
        f"【フィルタ後行数】{result.get('total_rows_after_filter', '?')}"
    )

    topn = result.get("python_topn", [])
    if topn:
        parts.append("\n【確定ランキング（TOP）】")
        for r in topn:
            v = _format_number(r.get("value"), metric_type=_prompt_mt) if r.get("value") is not None else "N/A"
            parts.append(f"  {r['rank']}位: {r['label']} = {v}")

    # topn_trend 専用: 年次推移データ
    trend_data = result.get("python_trend", {})
    if trend_data:
        parts.append("\n【確定時系列推移（python_trend）】")
        for cat_label, time_series in trend_data.items():
            parts.append(f"  ▶ {cat_label}:")
            for pt in time_series:
                parts.append(
                    f"    {pt['year']}年: {_format_number(pt['value'], metric_type=_prompt_mt)}"
                    if pt.get("value") is not None
                    else f"    {pt['year']}年: N/A"
                )

    bottomn = result.get("python_bottomn", [])
    if bottomn:
        parts.append("\n【確定ランキング（BOTTOM）】")
        for r in bottomn:
            v = _format_number(r.get("value"), metric_type=_prompt_mt) if r.get("value") is not None else "N/A"
            parts.append(f"  {r['label']} = {v}")

    if result.get("total_count"):
        parts.append(f"\n【カテゴリ総数】{result['total_count']}")
        parts.append(f"【全カテゴリ合計】{_format_number(result.get('total_sum', 0), metric_type=_prompt_mt)}")
        parts.append(f"【カテゴリ平均】{_format_number(result.get('total_mean', 0), metric_type=_prompt_mt)}")

    warnings = list(result.get("warnings", []) or [])
    _mss_for_warn = result.get("metric_switch_status") or {}
    if _mss_for_warn.get("status") == "success" and _metric_is_rate_or_asr(_prompt_mt):
        warnings = [
            w for w in warnings
            if "本分析は件数(count)ベースの参考分析です" not in str(w)
        ]
    if warnings:
        parts.append("\n【⚠ 警告】")
        for w in warnings:
            parts.append(f"  - {w}")

    missing = result.get("missing_axes", [])
    if missing:
        parts.append(f"\n【不足軸】{missing}")

    # --- 新 intent 用データ ---
    overview = result.get("overview_stats", {})
    if overview:
        parts.append("\n【概要統計（overview_stats）】")
        parts.append(f"  行×列: {overview.get('shape', '?')}")
        parts.append(f"  数値列: {overview.get('num_cols', [])}")
        parts.append(f"  カテゴリ列: {overview.get('cat_cols', [])}")
        desc = overview.get("describe", {})
        for col_name, stats in desc.items():
            # 列ごとに metric_type を判定して適切な小数桁を適用
            _col_mt = _classify_metric_type(col_name)
            parts.append(f"  ▶ {col_name}: mean={_format_number(stats.get('mean'), metric_type=_col_mt)}, "
                         f"std={_format_number(stats.get('std'), metric_type=_col_mt)}, "
                         f"min={_format_number(stats.get('min'), metric_type=_col_mt)}, "
                         f"max={_format_number(stats.get('max'), metric_type=_col_mt)}")
        yearly = overview.get("yearly_trend", [])
        if yearly:
            parts.append("  【年別合計推移】")
            for yr_row in yearly:
                yr = yr_row.get(list(yr_row.keys())[0], "?") if yr_row else "?"
                parts.append(
                    f"    {yr}: sum={_format_number(yr_row.get('sum'), metric_type=_prompt_mt)}, "
                    f"mean={_format_number(yr_row.get('mean'), metric_type=_prompt_mt)}"
                )

    # --- trend_metric / segment_metric の明記 ---
    if result.get("trend_metric"):
        parts.append(f"\n【集計指標（trend_metric）】{result['trend_metric']}")
    if result.get("segment_metric"):
        parts.append(f"\n【分類指標（segment_metric）】{result['segment_metric']}")
    if result.get("segment_year"):
        parts.append(f"【分類対象年】{result['segment_year']}")
    if result.get("trend_top3_year"):
        parts.append(f"【TOP3算出年】{result['trend_top3_year']}")

    # --- §B: segment_bins 情報 ---
    _sbins = result.get("segment_bins")
    if _sbins:
        parts.append(f"\n【セグメント分割情報（segment_bins）】")
        parts.append(f"  分割ルール: {_sbins.get('bin_rule', '?')}")
        parts.append(f"  全エンティティ数: {_sbins.get('n_total_entities', '?')}")
        parts.append(
            f"  上位: {_sbins.get('top_pct', '?')}% (n={_sbins.get('n_top_bin', '?')}), "
            f"中位: {_sbins.get('mid_pct', '?')}% (n={_sbins.get('n_mid_bin', '?')}), "
            f"下位: {_sbins.get('bottom_pct', '?')}% (n={_sbins.get('n_bottom_bin', '?')})"
        )

    # --- §C: metric_switch_status 情報 ---
    _mss = result.get("metric_switch_status")
    if _mss:
        parts.append(f"\n【指標切替ステータス（metric_switch_status）】")
        parts.append(f"  状態: {_mss.get('status', '?')}")
        parts.append(f"  選択指標: {_mss.get('selected_metric_col', '?')} ({_mss.get('selected_metric_type', '?')})")
        parts.append(f"  シート: {_mss.get('selected_metric_sheet', '?')}")
        _br = _normalize_blocked_reasons(_mss.get("blocked_reason", []))
        if _br:
            parts.append(f"  ブロック理由: {'; '.join(_br)}")

    # --- trend_facts（共通構造）---
    tf = result.get("trend_facts", {})
    if tf and tf.get("by_year_total"):
        parts.append(f"\n【trend_facts】指標={tf.get('metric_label','?')}, 最新年={tf.get('latest_year','?')}")
        parts.append("  年別合計:")
        for yt in tf["by_year_total"]:
            parts.append(f"    {yt['year']}年: {_format_number(yt['value'], metric_type=_prompt_mt)}")
        if tf.get("top_regions_latest_year"):
            parts.append(f"  最新年TOP地域:")
            for tr in tf["top_regions_latest_year"]:
                parts.append(f"    {tr['label']}: {_format_number(tr['value'], metric_type=_prompt_mt)}")

    # --- segment_facts（共通構造）---
    sf = result.get("segment_facts", {})
    _sf_mt = sf.get("metric_type") or _prompt_mt if sf else _prompt_mt
    if sf and sf.get("segments"):
        parts.append(f"\n【segment_facts】指標={sf.get('metric_label','?')}, 最新年={sf.get('latest_year','?')}")
        for sg in sf["segments"]:
            sg_line = f"  【{sg['segment']}】平均={_format_number(sg['mean_value'], metric_type=_sf_mt)}"
            sg_line += f" 全体比{sg['diff_from_overall_pct']:+.1f}%"
            if sg.get("avg_change_pct") is not None:
                sg_line += f" 変化={sg['avg_change_pct']:+.1f}%({sg.get('trend_period','')})"
            parts.append(sg_line)
            for ex in sg.get("pref_examples", []):
                ex_line = f"    {ex['label']}: {_format_number(ex['value'], metric_type=_sf_mt)}"
                if ex.get("change_pct") is not None:
                    ex_line += f" ({ex['change_pct']:+.1f}%)"
                parts.append(ex_line)

    segments = result.get("segments", [])
    if segments:
        parts.append("\n【セグメント（segments）】")
        for seg in segments:
            parts.append(f"  軸: {seg.get('axis', '?')} （{seg.get('n_categories', '?')}カテゴリ）")
            sm = seg.get("segment_metric")
            _seg_mt = _classify_metric_type(sm) if sm else _prompt_mt
            if sm:
                parts.append(f"  指標: {sm}")
            for s in seg.get("top_segments", []):
                seg_name = s.get("segment", s.get("category", "?"))
                count = s.get("count", "?")
                mean_v = _format_number(s.get("mean"), metric_type=_seg_mt) if s.get("mean") is not None else None
                diff_pct = s.get("diff_from_overall_pct")
                chg_pct = s.get("avg_change_pct")
                chg_period = s.get("change_period", "")
                header = f"    【{seg_name}】{count}件"
                if mean_v is not None:
                    header += f"  平均={mean_v}"
                if diff_pct is not None:
                    header += f"  全体比{diff_pct:+.1f}%"
                if chg_pct is not None:
                    header += f"  年次変化={chg_pct:+.1f}%({chg_period})"
                parts.append(header)
                members = s.get("members", [])
                for m in members[:10]:
                    m_line = f"      {m['label']}: {_format_number(m['value'], metric_type=_seg_mt)}"
                    if m.get("change_pct") is not None:
                        m_line += f" (変化{m['change_pct']:+.1f}%)"
                    parts.append(m_line)

    strat_facts = result.get("strategy_facts", [])
    if strat_facts:
        parts.append("\n【施策根拠ファクト（strategy_facts）】")
        for f in strat_facts:
            ft = f.get("type", "?")
            if ft == "year_change":
                parts.append(
                    f"  年次変化: {f.get('prev_year')}→{f.get('latest_year')} "
                    f"{_format_number(f.get('prev_value'), metric_type=_prompt_mt)}→{_format_number(f.get('latest_value'), metric_type=_prompt_mt)} "
                    f"({f.get('change_pct')}%変化)"
                )
            elif ft == "top_bottom_gap":
                parts.append(
                    f"  上下差: {f.get('top_label')}({_format_number(f.get('top_value'), metric_type=_prompt_mt)}) "
                    f"vs {f.get('bottom_label')}({_format_number(f.get('bottom_value'), metric_type=_prompt_mt)}) "
                    f"差{f.get('gap_ratio')}倍"
                )
            elif ft == "segment_gap":
                # §SEGAP: segment_axis 表示 + bottom_mean < 1.0 → 倍率表示
                _sgap_axis = f.get("segment_axis", "")
                _sgap_axis_str = f" 軸={_sgap_axis}" if _sgap_axis else ""
                _sgap_line = (
                    f"  セグメント格差:{_sgap_axis_str} "
                    f"{f.get('top_segment')}(平均{_format_number(f.get('top_mean'), metric_type=_prompt_mt)}) "
                    f"vs {f.get('bottom_segment')}(平均{_format_number(f.get('bottom_mean'), metric_type=_prompt_mt)})"
                )
                if f.get("diff_pct") is not None:
                    _sgap_line += f" 差{f['diff_pct']}%"
                elif f.get("gap_ratio") is not None:
                    _sgap_line += f" 約{f['gap_ratio']}倍"
                parts.append(_sgap_line)
            elif ft == "variability":
                parts.append(
                    f"  ばらつき: {f.get('column')} "
                    f"mean={_format_number(f.get('mean'), metric_type=_prompt_mt)}, std={_format_number(f.get('std'), metric_type=_prompt_mt)}, "
                    f"CV={f.get('cv_pct')}%"
                )

    # --- 品質制約ブロック (Fix #6/#7) ---
    sq = result.get("strategy_quality")
    if sq:
        parts.append("\n【品質制約ブロック（strategy_quality）】")
        parts.append(f"  指標タイプ: {sq.get('metric_type', '?')}")
        parts.append(f"  scope: {sq.get('scope', '?')}")
        parts.append(f"  count_only: {sq.get('count_only', False)}")
        parts.append(f"  no_risk_axis: {sq.get('no_risk_axis', False)}")
        parts.append(f"  利用可能軸: {sq.get('available_axes', [])}")
        if sq.get("quality_notes"):
            parts.append("  品質注記:")
            for qn in sq["quality_notes"]:
                parts.append(f"    - {qn}")
        if sq.get("banned_words"):
            parts.append(f"  禁止語: {sq['banned_words']}")
        if sq.get("banned_logic"):
            parts.append("  禁止推論:")
            for bl in sq["banned_logic"]:
                parts.append(f"    - {bl}")

    # --- 施策提案骨子 (strategy_proposal_skeleton) ---
    _skel = result.get("strategy_proposal_skeleton")
    if _skel:
        parts.append("\n【施策提案骨子（strategy_proposal_skeleton）】")
        for skel_item in _skel:
            parts.append(f"  【{skel_item.get('segment', '?')}】")
            for sp in skel_item.get("proposals", []):
                parts.append(f"    - {sp}")

    # --- weak 専用: 年次パターン・フェーズブロック ---
    _year_pat = result.get("_year_pattern")
    _phase = result.get("strategy_phase")
    _phase_actions = result.get("strategy_phase_actions", [])
    if _phase:
        parts.append(f"\n【判定フェーズ（strategy_phase）】{_phase}")
        if _year_pat:
            parts.append(f"  パターン種別: {_year_pat.get('pattern_type', '?')}")
            parts.append(f"  全体トレンド: {_year_pat.get('trend_slope_sign', '?')}")
            if _year_pat.get('drop_year'):
                parts.append(
                    f"  急減年: {_year_pat['drop_year']}年 "
                    f"({_year_pat.get('drop_rate', '?'):.1f}%)"
                )
            if _year_pat.get('recovery_year'):
                parts.append(f"  回復開始年: {_year_pat['recovery_year']}年")
            if _year_pat.get('recent_increase_years', 0) >= 2:
                parts.append(f"  直近連続増加: {_year_pat['recent_increase_years']}年")
            parts.append(f"  サマリ: {_year_pat.get('summary_text', '')}")
        if _phase_actions:
            parts.append("  フェーズ別推奨施策テンプレ:")
            for _act in _phase_actions:
                parts.append(f"    - {_act}")

    # --- 根拠レベルブロック (v1.1 scope対応 4段階方式) ---
    _ev = result.get("strategy_evidence_level")
    _strategy_scope = result.get("strategy_scope", "")
    _mss_for_ev = result.get("metric_switch_status") or {}
    _is_rate_success = (
        _mss_for_ev.get("status") == "success"
        and _metric_is_rate_or_asr(_prompt_mt)
    )
    if _ev:
        _ev_label = _EVIDENCE_LEVEL_LABELS.get(_ev, _ev)
        parts.append(f"\n【根拠レベル（evidence_level）】{_ev}  — {_ev_label}")
        if _strategy_scope:
            _scope_ja = "全国集計" if _strategy_scope == "national" else "地域別"
            parts.append(f"  🗺️ 分析スコープ: {_strategy_scope}（{_scope_ja}）")
        if _ev == "medium":
            if _is_rate_success:
                parts.append(
                    "  ★ 本分析は年齢調整罹患率(ASR)等の率指標に基づいた、"
                    "信頼性の高い比較分析です。"
                    "（根拠レベル表記はUI側で自動表示済み。回答文中に重複記載しないこと）"
                )
            else:
                parts.append(
                    "  ★ 本分析は件数(count)ベースの参考分析です。"
                    "件数ランキングで地域配分を断定する表現は避け、"
                    "「参考値として」等の表現を使用してください。"
                    "（根拠レベル表記はUI側で自動表示済み。回答文中に重複記載しないこと）"
                )
        elif _ev == "weak":
            if _is_rate_success:
                parts.append(
                    "  ★ 本分析は率指標ベースの参考推定（weak）です。"
                    "フェーズ別推奨施策テンプレをベースに■ 提案を作成。"
                    "断定的な推奨は避け、すべて「参考として」等の表現を使う。"
                    "（根拠レベル表記はUI側で自動表示済み。回答文中に重複記載しないこと）"
                )
            else:
                parts.append(
                    "  ★ 本分析は参考推定（weak）です。"
                    "フェーズ別推奨施策テンプレをベースに■ 提案を作成。"
                    "末尾に「※件数ベース参考推定」を必ず付与。"
                    "断定的な推奨は避け、すべて「参考として」等の表現を使う。"
                    "（根拠レベル表記はUI側で自動表示済み。回答文中に重複記載しないこと）"
                )
        if result.get("population_recommendation"):
            parts.append(f"  💡 {result['population_recommendation']}")

    result_text = "\n".join(parts)

    # --- §AA  Analysis Artifacts 構築（根拠の単一ソース）---
    _artifacts = _build_analysis_artifacts(result)
    # result に格納（CT / KPI で参照）
    result["_analysis_artifacts"] = _artifacts
    _artifacts_json = json.dumps(_artifacts, ensure_ascii=False, default=str)

    # --- 会話コンテキスト注入 (§13-2 会話ラリー対応) ---
    chat_ctx = _build_chat_context(max_turns=3)

    # --- §EF-RAG 二系統証拠ブロック構築 (Fix-3) ---
    _internal_evidence_block = (
        "【internal_evidence（Python算出済み・確定値）】\n"
        f"```json\n{_artifacts_json}\n```\n\n"
        "【数値拘束ルール】\n"
        "- ■ 根拠データ の表は internal_evidence の topn_table / trend_table / "
        "summary_stats をそのまま転記すること。LLMが数値を生成・加工してはならない。\n"
        "- 表の各セルは value_display をそのまま使うこと。\n"
        "- internal_evidence に存在しない数値・ラベルの出力は禁止。\n"
        "- group_stats / segment_facts / strategy_facts の数値もすべて "
        "この JSON 内の値のみ引用可。\n\n"
    )

    _combined_evidence = _internal_evidence_block
    if rag_evidence_block:
        _combined_evidence += rag_evidence_block + "\n"
    _combined_evidence += (
        "【断定ルール（二系統）】\n"
        "- 断定は internal_evidence（Python算出値）または rag_evidence（RAG抽出結果）に"
        "存在するもののみ許可。\n"
        "- どちらにも無い情報は「※根拠なし」として出力禁止。\n"
    )

    from analysis_modules.report_agent import generate_report as _gen_report
    _user_prompt = (
        f"{chat_ctx}"
        f"{_combined_evidence}\n\n"
        f"【ユーザーの質問】\n{user_query}\n\n"
        f"【Python実行結果（テキスト版・参考）】\n{result_text}\n\n"
        f"【最重要指示】\n"
        f"1. ■ 根拠データ の表は internal_evidence の topn_table をそのまま転記。"
        f"新しい数値を絶対に作るな。value_display をそのまま使え。\n"
        f"2. ランキング表のヘッダーは必ず"
        f" `| ランク | 地域（ラベル） | 値({result.get('strategy_metric_type') or result.get('metric_to_use') or (result.get('metric_switch_status') or {{}}).get('selected_metric_type') or result.get('used_value_col', 'value')}) |`"
        f" を使用すること。\n"
        f"3. 数値は internal_evidence JSON に存在するもののみ使用。\n"
        f"4. RAG証拠集合がある場合はそれを踏まえつつ、証拠にない事実は断定せず"
        f"「※RAG未検証」と付記。\n"
        f"5. 直近の会話コンテキストがある場合はそれを踏まえて回答。\n"
    )
    llm_answer = _gen_report(system_prompt=_RA_SYSTEM, user_prompt=_user_prompt)

    # --- 不足ガイド付加: strategy で品質制約ありの場合、末尾にガイドを追記 ---
    guide = result.get("insufficiency_guide")
    if guide and guide.get("missing_data") and result.get("intent") == "strategy_suggest":
        # §MISS-CLS: 3パターン分類ヘッダ
        _insuf_header = _classify_metric_insufficiency(result)
        guide_lines = ["\n\n---\n### 📋 データ品質に関する補足\n"]
        guide_lines.append("より精度の高い施策提案のため、以下のデータ追加を推奨します。\n")

        guide_lines.append(f"#### {_insuf_header}\n")
        for m in guide["missing_data"]:
            guide_lines.append(f"- **{m}**")

        if guide.get("reasons"):
            guide_lines.append("\n#### なぜ必要か\n")
            for i, r in enumerate(guide["reasons"]):
                guide_lines.append(f"{i + 1}. {r}")

        if guide.get("how_to_add"):
            guide_lines.append("\n#### 追加方法\n")
            for i, h in enumerate(guide["how_to_add"]):
                guide_lines.append(f"{i + 1}. {h}")

        # §v1.0 結合キー推奨
        if guide.get("join_key_note"):
            guide_lines.append(f"\n> 🔗 {guide['join_key_note']}")

        if guide.get("recommended_sources"):
            guide_lines.append("\n#### 🔗 推奨データソース\n")
            for src in guide["recommended_sources"]:
                name = src.get("name", "")
                url = src.get("url", "")
                desc = src.get("description", "")
                if url:
                    guide_lines.append(f"- [{name}]({url}) — {desc}")
                else:
                    guide_lines.append(f"- **{name}** — {desc}")

        if guide.get("alternatives"):
            guide_lines.append("\n#### 🔄 現在のデータでできる代替分析\n")
            for alt in guide["alternatives"]:
                guide_lines.append(f"- {alt}")

        llm_answer += "\n".join(guide_lines)

    return llm_answer


# ---------------------------------------------------------------------------
# §QP-5  グラフ生成 (query_plan 結果ベース)
# ---------------------------------------------------------------------------

def _generate_chart_from_result(
    query_plan: Dict[str, Any],
    result: Dict[str, Any],
) -> Optional[plt.Figure]:
    """query_plan の実行結果から直接グラフを生成する。"""
    intent = query_plan.get("intent", "")

    # trend_summary / general_analysis: 推移データがあれば折れ線、なければ棒
    if intent in ("trend_summary", "general_analysis"):
        trend_data = result.get("python_trend", {})
        if trend_data:
            fig, ax = plt.subplots(figsize=(10, 6))
            for cat_label, time_series in trend_data.items():
                years = [pt["year"] for pt in time_series if pt.get("value") is not None]
                vals  = [pt["value"] for pt in time_series if pt.get("value") is not None]
                if years and vals:
                    ax.plot(years, vals, marker="o", label=cat_label)
            ax.set_xlabel(result.get("trend_year_col", "年"))
            ax.set_ylabel(result.get("used_value_col", "値"))
            ax.set_title("傾向・推移")
            if len(trend_data) > 1:
                ax.legend(loc="best")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            return fig
        # 推移がない場合は topn の棒グラフにフォールスルー

    # persona_segment: セグメント別の棒グラフ
    if intent == "persona_segment":
        topn = result.get("python_topn", [])
        if topn and len(topn) >= 2:
            labels = [r["label"] for r in topn if r.get("value") is not None]
            values = [r["value"] for r in topn if r.get("value") is not None]
            if labels:
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.bar(range(len(labels)), values)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_ylabel("件数")
                ax.set_title("セグメント別分布")
                fig.tight_layout()
                return fig
        return None

    topn = result.get("python_topn", [])
    if not topn or len(topn) < 2:
        return None

    if intent in ("topn", "compare", "summary", "distribution",
                   "strategy_suggest"):
        labels = [r["label"] for r in topn if r.get("value") is not None]
        values = [r["value"] for r in topn if r.get("value") is not None]
        if not labels:
            return None

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(range(len(labels)), values)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel(result.get("used_value_col", "値"))

        title_parts = []
        if result.get("used_axis_cols"):
            title_parts.append("・".join(result["used_axis_cols"]) + "別")
        title_parts.append(result.get("used_value_col", ""))
        if result.get("year_used"):
            title_parts.append(f"({result['year_used']}年)")
        ax.set_title(" ".join(title_parts))
        fig.tight_layout()
        return fig

    if intent == "topn_trend":
        trend_data = result.get("python_trend", {})
        if not trend_data:
            return None
        # 折れ線グラフ: カテゴリ1本1ライン
        fig, ax = plt.subplots(figsize=(10, 6))
        for cat_label, time_series in trend_data.items():
            years = [pt["year"] for pt in time_series if pt.get("value") is not None]
            vals  = [pt["value"] for pt in time_series if pt.get("value") is not None]
            if years and vals:
                ax.plot(years, vals, marker="o", label=cat_label)
        ax.set_xlabel(result.get("trend_year_col", "年"))
        ax.set_ylabel(result.get("used_value_col", "値"))
        title_val = result.get("used_value_col", "指標")
        ax.set_title(f"TOP{len(trend_data)} 年次推移（{title_val}）")
        ax.legend(loc="best")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        return fig


def _infer_analysis_mode_from_text(text: str) -> str:
    """テキスト内容からドメインモードを推定する。"""
    for mode, keywords in _MODE_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return mode
    return "general"


def _infer_analysis_mode(entry: Dict[str, Any]) -> str:
    """データセットエントリからドメインモードを推定する。"""
    if entry["kind"] in ("table", "excel"):
        df: pd.DataFrame = entry["data"]
        cols_text = " ".join(df.columns.astype(str))
        for mode, keywords in _MODE_KEYWORDS.items():
            if any(kw in cols_text for kw in keywords):
                return mode
        return "general"
    else:
        # テキスト: 先頭部分でキーワードマッチ
        preview = (
            entry["data"][:2000]
            if isinstance(entry["data"], str)
            else ""
        )
        return _infer_analysis_mode_from_text(preview)


_MODE_PROMPTS: Dict[str, str] = {
    "general_ds": (
        "あなたは汎用的なデータサイエンティストです。"
        "統計・傾向分析を得意とし、どんなドメインでも洞察を引き出します。"
    ),
    "customer": (
        "あなたは顧客理解アナリストです。"
        "ペルソナ・セグメント分析、顧客の声の分析、NPS・満足度分析に精通しています。"
    ),
    "strategy": (
        "あなたは戦略分析アシスタントです。"
        "データに基づく施策・戦略提案、ROI分析、KPI評価に精通しています。"
    ),
    "marketing": (
        "あなたはマーケティングプランナーです。"
        "売上やLTV、顧客セグメント、ROI分析に精通しています。"
    ),
    "ops": (
        "あなたは業務改善コンサルタントです。"
        "工数や進捗の最適化、ボトルネック特定、業務効率・負荷分析に精通しています。"
    ),
    "medical": (
        "あなたは医療運営アナリストです。"
        "疾患統計、受診率、年齢調整率の分析、来院・予約分析に精通しています。"
    ),
    # --- 後方互換エイリアス ---
    "general": (
        "あなたは汎用的なデータサイエンティストです。"
        "統計・傾向分析を得意とし、どんなドメインでも洞察を引き出します。"
    ),
    "survey": (
        "あなたは顧客理解アナリストです。"
        "ペルソナ・セグメント分析、顧客の声の分析、NPS・満足度分析に精通しています。"
    ),
    "hr": (
        "あなたは業務改善コンサルタントです。"
        "採用・離職傾向分析、人員配置最適化、組織データ分析に精通しています。"
    ),
}

_MODE_LABELS: Dict[str, str] = {
    "general_ds": "汎用データサイエンティスト",
    "customer":   "顧客理解アナリスト",
    "strategy":   "戦略分析アシスタント",
    "marketing":  "マーケティングプランナー",
    "ops":        "業務改善コンサルタント",
    "medical":    "医療運営アナリスト",
    # --- 後方互換 ---
    "general":    "汎用データサイエンティスト",
    "survey":     "顧客理解アナリスト",
    "hr":         "業務改善コンサルタント",
}


# ===========================================================================
# §7-0  分析軸検出 / スケール注釈 / Python算出数値ファクト
# ===========================================================================

# --- 分析軸・指標の列名検出マッピング ---
_AXIS_KEYWORDS: Dict[str, List[str]] = {
    "region": ["pref", "prefecture", "都道府県", "県", "地域", "area", "region",
               "市区町村", "市", "町村", "city"],
    "year":   ["year", "年度", "年", "歴年", "date", "日付", "期間"],
    "sex":    ["sex", "性別", "男女", "gender", "男", "女"],
    "age":    ["age", "年齢", "年齢階級", "5歳階級", "年代",
               "age_group", "age_class"],
    "site":   ["site", "部位", "がん種", "癌種", "icd", "コード",
               "cancer", "disease", "疾患"],
}

_METRIC_KEYWORDS: Dict[str, List[str]] = {
    "count":      ["count", "罹患数", "患者数", "件数", "数", "人数",
                   "cases", "number", "incidence", "罩患数"],
    "rate":       ["rate", "率", "罹患率", "死亡率", "ratio", "percentage",
                   "罩患率", "粗率", "crude"],
    "population": ["pop", "population", "人口", "対象人口"],
    "asr":        ["asr", "年齢調整", "age_adjusted", "age_standardized",
                   "標準化", "asr_j", "asr_w", "asrj", "asrw"],
}

# 横持ち（wide-format）指標列の検出パターン
# 例: "0-4", "5-9", "85+", "10歳", "age_15", "全年齢", "全年齢_x"
_WIDE_METRIC_RE = re.compile(
    r"^\d+-\d+$"        # "0-4", "5-9" 等（純粋な年齢帯）
    r"|^\d+\+$"         # "85+" 等（上限開放）
    r"|\d+[-\s]?\d*歳"  # "10歳", "10-14歳" 等
    r"|\bage\b"         # 英語 "age"（単語境界）
    r"|全年齢",         # "全年齢", "全年齢_x"
    re.IGNORECASE,
)

# ランキング対象外の「集計行」を検出するパターン（全国値・計行・総数など）
_AGGREGATE_REGION_RE = re.compile(
    r"^全国$|^計$|^総数$|^total$|^合計$|^all\s*japan$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# JIS X 0401 都道府県コード → 名称マッピング
# 数値コード列（0=全国, 1-47=各都道府県）をラベル変換するために使用
# ---------------------------------------------------------------------------
_PREF_CODE_MAP: Dict[int, str] = {
    1: "北海道",
    2: "青森県",  3: "岩手県",  4: "宮城県",  5: "秋田県",
    6: "山形県",  7: "福島県",
    8: "茨城県",  9: "栃木県",  10: "群馬県",
    11: "埼玉県", 12: "千葉県", 13: "東京都",  14: "神奈川県",
    15: "新潟県", 16: "富山県", 17: "石川県",  18: "福井県",
    19: "山梨県", 20: "長野県", 21: "岐阜県",  22: "静岡県",
    23: "愛知県", 24: "三重県",
    25: "滋賀県", 26: "京都府", 27: "大阪府",  28: "兵庫県",
    29: "奈良県", 30: "和歌山県",
    31: "鳥取県", 32: "島根県", 33: "岡山県",  34: "広島県",
    35: "山口県",
    36: "徳島県", 37: "香川県", 38: "愛媛県",  39: "高知県",
    40: "福岡県", 41: "佐賀県", 42: "長崎県",  43: "熊本県",
    44: "大分県", 45: "宮崎県", 46: "鹿児島県", 47: "沖縄県",
}


def _is_numeric_pref_code_col(series: "pd.Series") -> bool:
    """列が都道府県数値コード（1〜47、または 0＝全国 付き）かどうかを判定する。

    判定基準: 列値を数値に変換したとき、1〜47 の整数値が 3 件以上含まれること。
    """
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 3:
        return False
    ints = numeric.round().astype(int)
    pref_codes = ints[ints.between(1, 47)]
    return len(pref_codes) >= 3


def _pref_label_from_code(label: str) -> str:
    """文字列 label が都道府県コード（1〜47）なら都道府県名を返す。

    変換できない場合はそのまま返す。0 は「全国」として返す（通常は除外済みのはず）。
    """
    try:
        code = int(float(label))
        if code in _PREF_CODE_MAP:
            return _PREF_CODE_MAP[code]
        if code == 0:
            return "全国"
    except (ValueError, TypeError):
        pass
    return label


def _fmt_num(x: Any, max_decimals: int = 2) -> str:
    """数値を千区切り・末尾ゼロ除去でフォーマットする表示用ヘルパー。

    - None / NaN       → "-"
    - 整数扱い(|x - round(x)| < 1e-9) → "1,234" (小数点なし)
    - 小数あり           → "12.3"（max_decimalsまで表示、末尾0削除）
    - 負数も対応
    """
    if x is None:
        return "-"
    try:
        fval = float(x)
    except (TypeError, ValueError):
        return str(x)
    if fval != fval:          # NaN check
        return "-"
    if abs(fval - round(fval)) < 1e-9:
        return f"{int(round(fval)):,}"
    # 小数有り——最大 max_decimals 桁で表示、末尾0削除
    formatted = f"{fval:,.{max_decimals}f}"
    # 末尾ゼロと不要な小数点を削除 (千区切りコンマを殊馨するため左から調整)
    int_part, _, dec_part = formatted.partition(".")
    dec_part = dec_part.rstrip("0")
    if dec_part:
        return f"{int_part}.{dec_part}"
    return int_part


_RATE_COL_RE = re.compile(
    r"率|粗率|[Rr]ate|ASR|per\s*\d|10万|割合|パーセント|%|‰|crude",
    re.IGNORECASE,
)


def _is_rate_col(col_name: str) -> bool:
    """value_col が率・割合系の列かを判定する。"""
    if not col_name:
        return False
    return bool(_RATE_COL_RE.search(str(col_name)))


# ---------------------------------------------------------------------------
# §v1.0-ZP  _coerce_numeric — 文字列数値の確実な numeric 化
# ---------------------------------------------------------------------------
# 全角→半角、カンマ除去、特殊記号(—, -, *, NA)→NaN、pd.to_numeric(coerce)

def _coerce_numeric(series: "pd.Series") -> "pd.Series":
    """文字列混在の Series を確実に float64 に変換する。

    前処理:
      1. 全角→半角 (０-９ → 0-9, ．→.)
      2. カンマ除去
      3. '—', '-', '−', '*', '…', 'NA', 'N/A', '-' → NaN
    変換後は pd.to_numeric(..., errors='coerce')。
    元が既に numeric なら最小コストで通過。
    """
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype(str)
    # 全角→半角 数字・ドット
    _zen = str.maketrans(
        "０１２３４５６７８９．",
        "0123456789.",
    )
    s = s.str.translate(_zen)
    # カンマ除去
    s = s.str.replace(",", "", regex=False)
    # 特殊欠損マーカー → NaN
    _na_pats = re.compile(
        r"^[\s]*([—\-−\*…]+|NA|N/?A|n/?a|null|NULL|None|none|―|‐|─)[\s]*$"
    )
    s = s.where(~s.str.match(_na_pats), other=pd.NA)
    return pd.to_numeric(s, errors="coerce")


def _compute_metric_quality(
    df: pd.DataFrame,
    metric_col: str,
    *,
    key_cols: Optional[List[str]] = None,
    year_col: Optional[str] = None,
) -> Dict[str, Any]:
    """指標列のデータ品質統計を計算する。

    Returns dict:
        metric_col: str
        dtype: str
        n_rows: int
        nonnull_count: int
        nonnull_ratio: float     (0.0〜1.0)
        nonzero_count: int
        nonzero_ratio: float     (非ゼロ / 非NaN 件数)
        metric_min: float | None
        metric_max: float | None
        metric_mean: float | None
        n_years: int
        n_categories: int        (key_cols のユニーク組合せ数)
        join_rows: int
        top_missing_keys: list[str]  — 欠損率の高いキー値トップ5
    """
    out: Dict[str, Any] = {
        "metric_col": metric_col,
        "dtype": str(df[metric_col].dtype) if metric_col in df.columns else "N/A",
        "n_rows": len(df),
        "nonnull_count": 0,
        "nonnull_ratio": 0.0,
        "nonzero_count": 0,
        "nonzero_ratio": 0.0,
        "metric_min": None,
        "metric_max": None,
        "metric_mean": None,
        "n_years": 0,
        "n_categories": 0,
        "join_rows": len(df),
        "top_missing_keys": [],
    }
    if metric_col not in df.columns or df.empty:
        return out

    vals = _coerce_numeric(df[metric_col])
    nonnull = vals.notna()
    nonnull_count = int(nonnull.sum())
    out["nonnull_count"] = nonnull_count
    out["nonnull_ratio"] = round(nonnull_count / len(df), 4) if len(df) > 0 else 0.0

    if nonnull_count > 0:
        nn_vals = vals[nonnull]
        nonzero = int((nn_vals != 0).sum())
        out["nonzero_count"] = nonzero
        out["nonzero_ratio"] = round(nonzero / nonnull_count, 4) if nonnull_count > 0 else 0.0
        out["metric_min"] = float(nn_vals.min())
        out["metric_max"] = float(nn_vals.max())
        out["metric_mean"] = round(float(nn_vals.mean()), 4)

    # n_years
    if year_col and year_col in df.columns:
        out["n_years"] = int(pd.to_numeric(df[year_col], errors="coerce").dropna().nunique())

    # n_categories
    if key_cols:
        _existing_keys = [k for k in key_cols if k in df.columns]
        if _existing_keys:
            out["n_categories"] = int(df[_existing_keys].drop_duplicates().shape[0])

    # top_missing_keys: key 別の欠損率トップ5
    if key_cols:
        for kc in key_cols:
            if kc in df.columns and kc != year_col:
                _g = df.groupby(kc, dropna=True)[metric_col].apply(
                    lambda g: g.isna().sum() / max(len(g), 1)
                )
                _bad = _g[_g > 0].sort_values(ascending=False).head(5)
                for k_val, miss_rate in _bad.items():
                    out["top_missing_keys"].append(
                        f"{kc}={k_val}: {miss_rate:.0%} 欠損"
                    )

    return out


def _metric_quality_ok_for_strong(mq: Dict[str, Any], *, need_trend: bool = False) -> Tuple[bool, List[str]]:
    """_compute_metric_quality の結果が strong 条件を満たすか判定 (v1.1 統一条件)。

    統一 strong 条件:
      - metric が rate/asr であること (呼び出し元で判定)
      - nonnull_ratio >= 0.90
      - nonzero_ratio >= 0.10
      - metric_max > 0
      - n_categories >= 3
      - join_rows > 0
      - (need_trend) n_years >= 2
      - (grain_stats 存在 + grain_fix 発動済み):
          grain_level が pref 含む
          n_pref: 大規模データ → [47,48], 小規模データ (grain_fix未発動) → >= 3
      - (evidence_cap 存在): "medium"/"insufficient" キャップ → strong 禁止
    """
    reasons: List[str] = []
    if mq["nonnull_ratio"] < 0.90:
        reasons.append(f"nonnull_ratio={mq['nonnull_ratio']:.2%} < 90%")
    if mq["nonzero_ratio"] < 0.10:
        reasons.append(f"nonzero_ratio={mq['nonzero_ratio']:.2%} < 10% (全ゼロの可能性)")
    if (mq["metric_max"] is None) or mq["metric_max"] <= 0:
        reasons.append(f"metric_max={mq['metric_max']} ≤ 0 (有効データなし)")
    if mq["n_categories"] < 3:
        reasons.append(f"n_categories={mq['n_categories']} < 3")
    if mq.get("join_rows", 1) <= 0:
        reasons.append(f"join_rows={mq.get('join_rows', 0)} ≤ 0 (データなし)")
    if need_trend and mq["n_years"] < 2:
        reasons.append(f"n_years={mq['n_years']} < 2")

    # §GN v1.1: 粒度条件
    _gs = mq.get("grain_stats")
    if _gs:
        n_pref = _gs.get("n_pref_unique", 0)
        grain_level = _gs.get("grain_level", "")

        if _gs.get("grain_fix"):
            # grain_fix 発動済み → 正規化後の品質チェック (厳格)
            if n_pref > 0 and n_pref not in (47, 48):
                reasons.append(f"n_pref_unique={n_pref} ≠ 47-48 (正規化後も都道府県数が不正)")
            if n_pref > 0 and "pref" not in grain_level:
                reasons.append(f"grain_level={grain_level} に pref が含まれていません")
        else:
            # grain_fix 未発動 → 小規模データ: grain_level に pref が含まれるか確認
            if n_pref > 0 and "pref" not in grain_level:
                reasons.append(f"grain_level={grain_level} に pref が含まれていません")

        # evidence_cap: 粒度正規化で rate/asr を mean で集約した場合など
        _ev_cap = _gs.get("evidence_cap")
        if _ev_cap and _ev_cap in ("medium", "weak", "insufficient"):
            reasons.append(f"grain evidence_cap={_ev_cap} (率指標が加重平均でない)")

    return (len(reasons) == 0, reasons)


def _format_metric_quality_debug(mq: Dict[str, Any]) -> str:
    """_compute_metric_quality 結果をデバッグ用 Markdown 文字列に変換。"""
    lines = [
        f"- **metric_col:** {mq['metric_col']}",
        f"- **dtype:** {mq['dtype']}",
        f"- **nonnull_ratio:** {mq['nonnull_ratio']:.2%} ({mq['nonnull_count']}/{mq['n_rows']})",
        f"- **nonzero_ratio:** {mq['nonzero_ratio']:.2%} ({mq['nonzero_count']}/{mq['nonnull_count']})",
        f"- **min/max:** {mq['metric_min']} / {mq['metric_max']}",
        f"- **mean:** {mq['metric_mean']}",
        f"- **n_years:** {mq['n_years']}",
        f"- **n_categories:** {mq['n_categories']}",
        f"- **join_rows:** {mq['join_rows']}",
    ]
    if mq["top_missing_keys"]:
        lines.append(f"- **top_missing_keys:** {', '.join(mq['top_missing_keys'][:5])}")
    # grain_stats があれば追記
    _gs = mq.get("grain_stats")
    if _gs:
        lines.append(f"- **grain_level:** {_gs.get('grain_level', '?')}")
        lines.append(f"- **n_pref_unique:** {_gs.get('n_pref_unique', '?')}")
        lines.append(f"- **n_year_unique:** {_gs.get('n_year_unique', '?')}")
        lines.append(f"- **n_sex_unique:** {_gs.get('n_sex_unique', '?')}")
        lines.append(f"- **n_site_unique:** {_gs.get('n_site_unique', '?')}")
        if _gs.get("grain_fix"):
            lines.append(f"- **grain_fix:** True (正規化実施済み)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# §GN  粒度正規化 (Grain Normalization)  v1.1
# ---------------------------------------------------------------------------
# canonical axes: 都道府県 / 診断年 / 性別 / 部位  のみ
# 過剰カテゴリ (n > 60) 検知 → 段階的縮退で canonical 粒度に集約
#   Step 1: 非canonical 列 (年齢階級等) だけ畳む
#   Step 2: まだ過剰なら site を畳む
#   Step 3: まだ過剰なら sex を畳む
#   Step 4: まだ過剰なら year を畳む (pref は絶対残す)
# rate/asr の集約: pop列がある場合 weighted_mean, なければ mean
# ---------------------------------------------------------------------------

_CANONICAL_AXIS_KEYS = ["prefecture", "year", "sex", "site"]

# 段階的縮退の落とし順序 (pref は絶対残す → リストに含めない)
_GRAIN_DROP_ORDER = ["site", "sex", "year"]

# count 指標は sum, rate/asr 指標は weighted_mean (pop有時) or mean (pop無時)
_GRAIN_AGG_RULES: Dict[str, str] = {
    "count": "sum",
    "rate": "mean",
    "asr": "mean",
    "asrW": "mean",
    "asrJ": "mean",
}

_GRAIN_MAX_CATEGORIES = 60  # これを超えたら過剰カテゴリと判定


def _compute_grain_stats(
    df: pd.DataFrame,
    axes: Dict[str, str],
    groupby_cols: List[str],
) -> Dict[str, Any]:
    """DataFrame の粒度統計を計算する。

    Returns dict:
        n_pref_unique: int
        n_year_unique: int
        n_sex_unique: int
        n_site_unique: int
        grain_level: str       (例: "pref-year-sex-site")
        n_categories: int      (groupby_cols のユニーク組合せ数)
        grain_fix: bool        (正規化が必要/実施済みか)
        canonical_cols: list   (canonical 軸のうち DF に存在するもの)
        excess_cols: list      (canonical 軸以外で groupby に含まれている列)
    """
    pref_col = axes.get("prefecture")
    year_col = axes.get("year")
    sex_col = axes.get("sex")
    site_col = axes.get("site")

    n_pref = int(df[pref_col].nunique()) if pref_col and pref_col in df.columns else 0
    n_year = int(df[year_col].nunique()) if year_col and year_col in df.columns else 0
    n_sex = int(df[sex_col].nunique()) if sex_col and sex_col in df.columns else 0
    n_site = int(df[site_col].nunique()) if site_col and site_col in df.columns else 0

    # grain_level 文字列
    parts = []
    if n_pref > 0:
        parts.append("pref")
    if n_year > 0:
        parts.append("year")
    if n_sex > 0:
        parts.append("sex")
    if n_site > 0:
        parts.append("site")
    grain_level = "-".join(parts) if parts else "unknown"

    # canonical 列
    canonical_map = {
        "prefecture": pref_col,
        "year": year_col,
        "sex": sex_col,
        "site": site_col,
    }
    canonical_cols = [v for v in canonical_map.values() if v and v in df.columns]

    # excess: groupby に含まれているが canonical 以外の列
    canonical_set = set(canonical_cols)
    excess_cols = [c for c in groupby_cols if c not in canonical_set]

    # n_categories (groupby_cols のユニーク組合せ)
    if groupby_cols:
        _existing = [c for c in groupby_cols if c in df.columns]
        n_categories = int(df[_existing].drop_duplicates().shape[0]) if _existing else 0
    else:
        n_categories = 0

    grain_fix = n_categories > _GRAIN_MAX_CATEGORIES

    return {
        "n_pref_unique": n_pref,
        "n_year_unique": n_year,
        "n_sex_unique": n_sex,
        "n_site_unique": n_site,
        "grain_level": grain_level,
        "n_categories": n_categories,
        "grain_fix": grain_fix,
        "canonical_cols": canonical_cols,
        "excess_cols": excess_cols,
    }


def _normalize_grain(
    df: pd.DataFrame,
    value_col: str,
    groupby_cols: List[str],
    axes: Dict[str, str],
    metric_type: str,
    *,
    grain_stats: Optional[Dict[str, Any]] = None,
    pop_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """過剰カテゴリ問題を段階的に正規化する (v1.1)。

    段階的縮退:
      Step 0: 非canonical 列 (年齢階級等) だけ畳む → canonical 維持
      Step 1: まだ過剰なら site を畳む
      Step 2: まだ過剰なら sex を畳む
      Step 3: まだ過剰なら year を畳む (pref は絶対残す)

    集約ルール:
      count → sum
      rate/asr + pop_col あり → weighted_mean (sum(metric*pop)/sum(pop))
      rate/asr + pop_col なし → mean (+ evidence を "medium" に降格すべき旨を通知)

    Returns:
        (normalized_df, new_groupby_cols, normalize_info)
    """
    if grain_stats is None:
        grain_stats = _compute_grain_stats(df, axes, groupby_cols)

    info: Dict[str, Any] = {
        "grain_fix": False,
        "original_n_categories": grain_stats["n_categories"],
        "original_grain_level": grain_stats["grain_level"],
        "excess_cols_removed": [],
        "agg_method": "",
        "weighted": False,
        "drop_steps": [],         # 段階的に落とした軸の記録
        "normalized_n_categories": grain_stats["n_categories"],
        "evidence_cap": None,     # rate/asr + no pop → "medium" キャップ
        "warnings": [],
    }

    if not grain_stats["grain_fix"]:
        return df, groupby_cols, info

    # --- 過剰カテゴリ検出 → 正規化実施 ---
    info["grain_fix"] = True

    pref_col = axes.get("prefecture")
    year_col = axes.get("year")
    sex_col = axes.get("sex")
    site_col = axes.get("site")

    # canonical 列 → 実在するものだけ
    canonical_map: Dict[str, Optional[str]] = {
        "prefecture": pref_col,
        "year": year_col,
        "sex": sex_col,
        "site": site_col,
    }
    # groupby に含まれる canonical 列
    canonical_in_gb = {k: v for k, v in canonical_map.items()
                       if v and v in df.columns and v in groupby_cols}

    # --- Step 0: 非canonical 列 (年齢階級等) を除去 ---
    canonical_col_set = {v for v in canonical_map.values() if v and v in df.columns}
    excess_cols = [c for c in groupby_cols if c not in canonical_col_set]
    new_groupby = [c for c in groupby_cols if c in canonical_col_set]

    if excess_cols:
        info["excess_cols_removed"].extend(excess_cols)
        info["drop_steps"].append(
            f"Step0: 非canonical列 {excess_cols} を除去"
        )

    if not new_groupby:
        info["grain_fix"] = False
        info["warnings"].append("都道府県列が無いため粒度正規化できません")
        return df, groupby_cols, info

    # --- 集約実行ヘルパー ---
    def _aggregate(in_df: pd.DataFrame, gb: List[str]) -> pd.DataFrame:
        """gb で groupby し、metric_type に応じた集約を実行。"""
        if value_col not in in_df.columns:
            return in_df
        base_agg = _GRAIN_AGG_RULES.get(metric_type, "sum")

        if base_agg in ("mean",) and pop_col and pop_col in in_df.columns:
            # weighted mean: sum(metric*pop) / sum(pop)
            info["agg_method"] = "weighted_mean"
            info["weighted"] = True
            _wdf = in_df.copy()
            _wdf["_weighted_val"] = _wdf[value_col] * _wdf[pop_col]
            _gagg = _wdf.groupby(gb, dropna=True).agg(
                _w_sum=("_weighted_val", "sum"),
                _pop_sum=(pop_col, "sum"),
            ).reset_index()
            _gagg[value_col] = _gagg["_w_sum"] / _gagg["_pop_sum"].replace(0, float("nan"))
            _gagg = _gagg.drop(columns=["_w_sum", "_pop_sum"])
            return _gagg
        else:
            info["agg_method"] = base_agg
            return (
                in_df.groupby(gb, dropna=True)[value_col]
                .agg(base_agg)
                .reset_index()
            )

    # --- 段階的縮退ループ ---
    # まず Step0 の groupby で集約してみる
    df_agg = _aggregate(df, new_groupby)
    n_cat = int(df_agg[new_groupby].drop_duplicates().shape[0]) if new_groupby else 0

    # まだ過剰 → 段階的に canonical 軸を落とす (_GRAIN_DROP_ORDER: site → sex → year)
    if n_cat > _GRAIN_MAX_CATEGORIES:
        for drop_key in _GRAIN_DROP_ORDER:
            drop_col = canonical_map.get(drop_key)
            if drop_col and drop_col in new_groupby:
                new_groupby = [c for c in new_groupby if c != drop_col]
                info["excess_cols_removed"].append(drop_col)
                info["drop_steps"].append(
                    f"Step: {drop_key}({drop_col}) を除去 → gb={new_groupby}"
                )
                if not new_groupby:
                    break
                df_agg = _aggregate(df, new_groupby)
                n_cat = int(df_agg[new_groupby].drop_duplicates().shape[0])
                if n_cat <= _GRAIN_MAX_CATEGORIES:
                    break

    # pref が残っていない → insufficient を推奨
    if pref_col and pref_col not in new_groupby:
        info["warnings"].append(
            "⚠️ 段階的縮退により都道府県列も除去されました — "
            "strategy/segment は insufficient 扱いとなります"
        )
        info["evidence_cap"] = "insufficient"

    info["normalized_n_categories"] = n_cat

    # --- 集約方法の警告 ---
    _is_rate = _metric_is_rate_or_asr(metric_type)
    if info["excess_cols_removed"]:
        _dim_labels = {
            sex_col: "性別",
            site_col: "部位",
            year_col: "年次",
        }
        _dim_names = [_dim_labels.get(c, c) for c in info["excess_cols_removed"] if c]
        _agg_label = info["agg_method"]
        info["warnings"].append(
            f"粒度正規化: {', '.join(_dim_names)} 次元を"
            f" {_agg_label} で集約しました"
            f" (n_categories: {grain_stats['n_categories']} → {n_cat})"
        )

    if _is_rate and not info["weighted"]:
        info["warnings"].append(
            "⚠️ 率/ASR指標は単純平均で集約しています"
            "（人口列があれば加重平均に切替可能）"
        )
        # pop が無い状態で mean 集約 → strong は不適切
        if info["evidence_cap"] is None:
            info["evidence_cap"] = "medium"

    return df_agg, new_groupby, info


_SEX_TOTAL_VALUE_RE = re.compile(r"^(総数|計|total|both)$", re.IGNORECASE)
_SITE_TOTAL_VALUE_RE = re.compile(r"^(全部位|全体|total|all\s*sites?)$", re.IGNORECASE)
_AGE_TOTAL_VALUE_RE = re.compile(r"^(全年齢|全\s*年齢|all\s*ages?|total)$", re.IGNORECASE)


def _pick_default_axis_value(series: pd.Series, axis_key: str) -> Optional[str]:
    """軸列のユニーク値から総計系デフォルト値を推定する。"""
    if series is None or series.empty:
        return None
    vals = [str(v).strip() for v in series.dropna().unique().tolist()]
    if not vals:
        return None

    pat = None
    if axis_key == "sex":
        pat = _SEX_TOTAL_VALUE_RE
    elif axis_key == "site":
        pat = _SITE_TOTAL_VALUE_RE
    elif axis_key == "age":
        pat = _AGE_TOTAL_VALUE_RE
    if pat is None:
        return None

    for v in vals:
        if pat.match(v):
            return v
    return None


def _apply_grain_default_filters(
    df: pd.DataFrame,
    axes: Dict[str, str],
    schema_memory: Dict[str, Any],
    groupby_cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """集計前に粒度を統一するため、sex/site/age を総計系デフォルトで固定する。"""
    out = df.copy()
    info: Dict[str, Any] = {
        "applied": False,
        "filters": {},
        "rows_before": len(df),
        "rows_after": len(df),
    }

    defaults = (schema_memory or {}).get("defaults", {}) or {}
    axis_to_default_key = {"sex": "sex", "site": "site", "age": "age"}

    for axis_key, dkey in axis_to_default_key.items():
        col = axes.get(axis_key)
        if not col or col not in out.columns:
            continue
        # この軸で集計する場合は固定しない
        if col in (groupby_cols or []):
            continue

        # schema_memory defaults を優先し、なければ列値から推定
        default_val = defaults.get(dkey)
        if default_val is None:
            default_val = _pick_default_axis_value(out[col], axis_key)
        if default_val is None:
            continue

        before = len(out)
        mask = out[col].astype(str).str.strip() == str(default_val).strip()
        filtered = out[mask]
        # フィルタ後に空になる場合は適用しない（安全弁）
        if filtered.empty:
            continue
        out = filtered
        info["filters"][col] = str(default_val)
        info["applied"] = True
        info["rows_after"] = len(out)

    return out, info


# ---------------------------------------------------------------------------
# §7-0a  指標優先度 (metric_priority)   ← Fix #5
# ---------------------------------------------------------------------------
#   asr > asrW > asrJ > rate > count の優先順位で指標を選択する。
#   count 単独の場合は「医療需要量の参考指標」として扱い、罹患リスク推定は禁止。

_METRIC_PRIORITY: List[str] = ["asr", "asrW", "asrJ", "rate", "count"]

_ASR_COL_RE = re.compile(
    r"年齢調整|ASR|age.?adjust|age.?standard|標準化|ASR_J|ASR_W|ASRJ|ASRW",
    re.IGNORECASE,
)
_ASR_WORLD_RE = re.compile(r"世界|world|ASRW|ASR[_.]?W", re.IGNORECASE)
_ASR_JAPAN_RE = re.compile(r"日本|japan|ASRJ|ASR[_.]?J|昭和60", re.IGNORECASE)


def _classify_metric_type(col_name: str) -> str:
    """列名から指標タイプを判定する。

    Returns: "asr" / "asrW" / "asrJ" / "rate" / "count"
    - asrW: 世界人口基準の年齢調整率
    - asrJ: 日本（昭和60年）基準の年齢調整率
    - asr:  基準不明の年齢調整率
    """
    if not col_name:
        return "count"
    s = str(col_name)
    if _ASR_COL_RE.search(s):
        if _ASR_WORLD_RE.search(s):
            return "asrW"
        if _ASR_JAPAN_RE.search(s):
            return "asrJ"
        return "asr"
    if _RATE_COL_RE.search(s):
        return "rate"
    # §RATE-粗率: 「粗率」を含む列名は rate
    if "粗率" in s:
        return "rate"
    return "count"


def _classify_metric_type_with_context(
    col_name: str,
    *,
    sheet_name: str = "",
    df: Optional[pd.DataFrame] = None,
) -> str:
    """列名 + シート名 + 値レンジからの意味ベース指標判定。

    _classify_metric_type の上位互換。
    シート名が rate/asr を示す場合や、列の値レンジが率的な場合にも検出する。

    Returns: "asr" / "asrW" / "asrJ" / "rate" / "count"
    """
    # Step 1: 列名ベースの判定（従来ロジック）
    base = _classify_metric_type(col_name)
    if base != "count":
        return base

    sn_lower = str(sheet_name).lower().strip()

    # Step 2: シート名ベースの判定
    if re.search(r'\basr[_]?j\b|\basrj\b', sn_lower):
        return "asrJ"
    if re.search(r'\basr[_]?w\b|\basrw\b', sn_lower):
        return "asrW"
    if re.search(r'\basr\b', sn_lower):
        return "asr"
    if re.search(r'\brate\b|\b粗率\b|\bcrude\b', sn_lower):
        return "rate"

    # Step 3: 値レンジベースの判定
    #   「全年齢」列でも値が小数 (0<median<5000) なら rate 候補
    if df is not None and col_name and col_name in df.columns:
        try:
            vals = pd.to_numeric(df[col_name], errors="coerce").dropna()
            if len(vals) >= 3:
                _median = float(vals.median())
                _max = float(vals.max())
                _min = float(vals.min())
                # 小数が存在 かつ レンジが率的
                _has_decimal = bool((vals % 1 != 0).any())
                if _has_decimal and 0 < _median < 5000 and _max < 10000:
                    return "rate"
        except Exception:
            pass

    return "count"


def _metric_is_rate_or_asr(metric_type: str) -> bool:
    """metric_type が rate 系または asr 系かを判定する。"""
    return metric_type in ("asr", "asrW", "asrJ", "rate")


def _resolve_preferred_metric(
    schema_memory: Dict[str, Any],
    sheet_name: str,
    current_value_col: str,
) -> Tuple[str, str]:
    """schema_memory 内の value_cols から最優先指標を選ぶ。

    Returns:
        (best_col, metric_type)   metric_type は "asr"/"rate"/"count"
    """
    si = schema_memory.get("sheets", {}).get(sheet_name, {})
    value_cols = si.get("value_cols", [])
    if not value_cols:
        return current_value_col, _classify_metric_type(current_value_col)

    # シートの role でも判断
    sheet_role = si.get("role", "unknown")

    # value_cols を優先度順に並べる
    scored: List[Tuple[int, str, str]] = []
    for vc in value_cols:
        mt = _classify_metric_type(vc)
        try:
            prio = _METRIC_PRIORITY.index(mt)
        except ValueError:
            prio = len(_METRIC_PRIORITY)
        scored.append((prio, vc, mt))
    scored.sort(key=lambda x: x[0])

    # sheet_role が asr/rate なら current_value_col をそのまま尊重（シート自体がASR用など）
    if sheet_role in ("asr", "rate"):
        mt = "asr" if sheet_role == "asr" else "rate"
        return current_value_col, mt

    best_prio, best_col, best_type = scored[0]

    # 現在の value_col が既に同等以上の指標なら変えない
    current_type = _classify_metric_type(current_value_col)
    try:
        cur_prio = _METRIC_PRIORITY.index(current_type)
    except ValueError:
        cur_prio = len(_METRIC_PRIORITY)

    if cur_prio <= best_prio:
        return current_value_col, current_type

    return best_col, best_type


def _detect_schema_metrics(
    schema_memory: Dict[str, Any],
) -> Dict[str, Any]:
    """schema_memory から全シートを走査し利用可能な指標タイプを検出する。

    Returns dict:
        asr:  bool
        rate: bool
        count: bool
        best_type: "asr" / "rate" / "count"
        best_col:  str  — 最優先列名
        best_sheet: str — 最優先列があるシート名
        details: list[dict]  — 各候補 {sheet, col, type}
    """
    has_asr = False
    has_rate = False
    has_count = False
    details: List[Dict[str, str]] = []

    for sn, si in schema_memory.get("sheets", {}).items():
        for vc in si.get("value_cols", []):
            mt = _classify_metric_type(vc)
            if mt == "asr":
                has_asr = True
            elif mt == "rate":
                has_rate = True
            else:
                has_count = True
            details.append({"sheet": sn, "col": vc, "type": mt})

    # 最優先を決定
    if has_asr:
        best_type = "asr"
    elif has_rate:
        best_type = "rate"
    else:
        best_type = "count"

    # best_type に合致する最初の候補を選択
    best_col: Optional[str] = None
    best_sheet: Optional[str] = None
    for d in sorted(
        details,
        key=lambda x: (
            _METRIC_PRIORITY.index(x["type"])
            if x["type"] in _METRIC_PRIORITY
            else len(_METRIC_PRIORITY)
        ),
    ):
        best_col = d["col"]
        best_sheet = d["sheet"]
        break

    return {
        "asr": has_asr,
        "rate": has_rate,
        "count": has_count,
        "best_type": best_type,
        "best_col": best_col,
        "best_sheet": best_sheet,
        "details": details,
    }


# ===========================================================================
# §vNext  rate/asr 自動切替で strong 化
# ===========================================================================

# --- 標準軸キー定義 ---
_STD_AXIS_ALIASES: Dict[str, List[str]] = {
    "region":    ["都道府県", "pref", "prefecture", "地域", "area", "region",
                  "都道府県番号", "pref_code", "都道府県名", "pref_name",
                  "地域名", "pref_no"],
    "year":      ["year", "年", "診断年", "年度", "year_diag", "調査年",
                  "暦年", "西暦年", "暦年度"],
    "sex":       ["sex", "性別", "gender"],
    "site":      ["site", "部位", "がん種", "cancer_site", "cancer"],
    "age_group": ["age_group", "年齢階級", "年齢", "age", "age_class",
                  "年齢区分", "年齢群"],
}

_STD_AXIS_RE: Dict[str, re.Pattern] = {}
for _ak, _aliases in _STD_AXIS_ALIASES.items():
    _pat = "|".join(re.escape(a) for a in _aliases)
    _STD_AXIS_RE[_ak] = re.compile(rf"(?:^|_)(?:{_pat})(?:_|$|名|番号|コード)?",
                                    re.IGNORECASE)


def _normalize_column_name(col: str) -> Optional[str]:
    """列名を標準軸キーに正規化する。マッチしなければ None。"""
    s = str(col).strip()
    for axis_key, pat in _STD_AXIS_RE.items():
        if pat.search(s):
            return axis_key
    return None


def _normalize_columns(df: pd.DataFrame) -> Dict[str, str]:
    """DataFrame の全列を走査し、標準軸キー → 元列名 のマッピングを返す。

    Returns: e.g. {"region": "都道府県", "year": "診断年", "sex": "性別"}
    """
    mapping: Dict[str, str] = {}
    for col in df.columns:
        key = _normalize_column_name(col)
        if key and key not in mapping:
            mapping[key] = col
    return mapping


def _detect_metrics_in_sheets(
    sheets: Dict[str, pd.DataFrame],
    schema_memory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """全シートを走査し、count/rate/asr/pop の存在フラグと候補DFを検出する。

    §SEMANTIC-DETECT: シート名・列名・値レンジを併用した意味ベース検出。
      - シート名が rate/asr を示す場合、そのシートの数値列を rate/asr 候補と判定
      - 列名が年次パターン（2016, 2017, ...）で3列以上 → ASR候補
      - 値が小数・レンジ0〜5000 → rate候補

    Returns dict:
        has_asr:  bool
        has_rate: bool
        has_count: bool
        has_pop:  bool
        candidates: list[dict]  — {sheet, col, type, df, axis_map}
    """
    sm = schema_memory or {}
    candidates: List[Dict[str, Any]] = []
    flags = {"has_asr": False, "has_rate": False, "has_count": False, "has_pop": False}

    for sname, sdf in sheets.items():
        # schema_memory の value_cols を優先、無ければ数値列全走査
        sm_sheet = sm.get("sheets", {}).get(sname, {})
        value_cols = sm_sheet.get("value_cols", [])
        if not value_cols:
            value_cols = sdf.select_dtypes(include="number").columns.tolist()

        axis_map = _normalize_columns(sdf)

        # §SEMANTIC-DETECT: シート名からの指標タイプ推定
        _sn_lower = str(sname).lower().strip()
        _sheet_hint_type: Optional[str] = None
        if re.search(r'\basr[_]?j\b|\basrj\b', _sn_lower):
            _sheet_hint_type = "asrJ"
        elif re.search(r'\basr[_]?w\b|\basrw\b', _sn_lower):
            _sheet_hint_type = "asrW"
        elif re.search(r'\basr\b', _sn_lower):
            _sheet_hint_type = "asr"
        elif re.search(r'\brate\b|\b粗率\b|\bcrude\b', _sn_lower):
            _sheet_hint_type = "rate"

        # §SEMANTIC-DETECT: 年次列パターン検出（ASR横持ち: 列名が '2016','2017',...）
        _year_num_cols = [
            c for c in sdf.select_dtypes(include="number").columns
            if re.fullmatch(r'\d{4}', str(c).strip())
        ]
        # §WIDE-YEAR-ASR: シート名ヒントが ASR 系の場合のみ横持ち年次列を
        # ASR 候補として登録。ヒントなしの場合は通常の value_cols 走査に委ねる。
        _is_wide_year_asr = (
            len(_year_num_cols) >= 3
            and _sheet_hint_type is not None
            and _sheet_hint_type.startswith("asr")
        )
        # 年次列が 3+ 本あり、シート名がASR系ならASR横持ちとして扱う
        if _is_wide_year_asr:
            for yc in _year_num_cols:
                mt = _sheet_hint_type  # type: ignore[assignment]
                if mt in ("asr", "asrW", "asrJ"):
                    flags["has_asr"] = True
                candidates.append({
                    "sheet": sname,
                    # 列型を保持しないと int列(2016) を '2016' で参照して KeyError になる
                    "col": yc,
                    "type": mt,
                    "df": sdf,
                    "axis_map": axis_map,
                })
            # 年次列は個別候補として追加済み → value_cols走査でも重複は除外

        for vc in value_cols:
            if vc not in sdf.columns:
                continue
            # 年次列候補として既に登録済みならスキップ
            if str(vc) in [str(c) for c in _year_num_cols] and _is_wide_year_asr and _sheet_hint_type:
                continue

            # §SEMANTIC-DETECT: コンテキスト付き判定
            mt = _classify_metric_type_with_context(
                vc, sheet_name=sname, df=sdf,
            )

            # シート名ヒントとの統合: 列名がcountでもシートがrate/asrなら昇格
            if mt == "count" and _sheet_hint_type:
                # シート名ヒントを適用（ただし axis列 や 人口列は除外）
                _vc_lower = str(vc).lower()
                _is_axis_or_pop = any(
                    kw in _vc_lower
                    for kw in ["pref", "都道府県", "year", "年", "sex", "性別",
                               "site", "部位", "age", "年齢", "人口", "pop"]
                )
                if not _is_axis_or_pop:
                    mt = _sheet_hint_type

            if mt in ("asr", "asrW", "asrJ"):
                flags["has_asr"] = True
            elif mt == "rate":
                flags["has_rate"] = True
            else:
                flags["has_count"] = True

            # population 検出
            if re.search(r"人口|population|^pop$", str(vc), re.IGNORECASE):
                flags["has_pop"] = True

            candidates.append({
                "sheet": sname,
                "col": vc,
                "type": mt,
                "df": sdf,
                "axis_map": axis_map,
            })

    return {**flags, "candidates": candidates}


def _infer_axis_set(df: pd.DataFrame) -> Dict[str, bool]:
    """DataFrame の列から標準軸キーの有無を返す。

    Returns: {"region": True/False, "year": ..., "sex": ..., "site": ..., "age_group": ...}
    """
    mapping = _normalize_columns(df)
    return {
        k: (k in mapping)
        for k in ("region", "year", "sex", "site", "age_group")
    }


def _check_axis_compatibility(
    dfA: pd.DataFrame,
    dfB: pd.DataFrame,
    keys: List[str],
) -> Dict[str, Any]:
    """2つの DF が keys でjoin可能（互換）かを判定する。

    Returns:
        ok: bool
        reason: str  — NG時の理由
        dup_a: int
        dup_b: int
        join_rows: int | None  — join後推定行数(OK時のみ)
    """
    result: Dict[str, Any] = {"ok": False, "reason": "", "dup_a": 0, "dup_b": 0,
                               "join_rows": None}

    # キー列が両方に存在するか
    for k in keys:
        if k not in dfA.columns:
            result["reason"] = f"dfA に列 '{k}' が存在しません"
            return result
        if k not in dfB.columns:
            result["reason"] = f"dfB に列 '{k}' が存在しません"
            return result

    # §CONCAT-NULL: concat 結合シートではキー列に構造的 NaN が存在する。
    #   これらの行は equi-join に参加しないため、ドロップして継続する。
    dfA_clean = dfA.copy()
    dfB_clean = dfB.copy()
    for k in keys:
        na_a = int(dfA_clean[k].isna().sum())
        na_b = int(dfB_clean[k].isna().sum())
        if na_a > 0:
            dfA_clean = dfA_clean[dfA_clean[k].notna()]
        if na_b > 0:
            dfB_clean = dfB_clean[dfB_clean[k].notna()]
    if len(dfA_clean) == 0 or len(dfB_clean) == 0:
        result["reason"] = "キー列の欠損除外後にデータが空"
        return result

    # キー重複チェック（多対多防止） — NaN 除外後の DF で判定
    dup_a = int(dfA_clean.duplicated(subset=keys, keep=False).sum())
    dup_b = int(dfB_clean.duplicated(subset=keys, keep=False).sum())
    result["dup_a"] = dup_a
    result["dup_b"] = dup_b

    if dup_a > 0 and dup_b > 0:
        result["reason"] = (
            f"両DF にキー重複あり (dfA={dup_a}行, dfB={dup_b}行)。"
            f"多対多結合の恐れ → 互換NG"
        )
        return result

    # 行数爆増チェック: inner join の推定 (§CONCAT-NULL: クリーン後DFを使用)
    try:
        merged = dfA_clean[keys].drop_duplicates().merge(
            dfB_clean[keys].drop_duplicates(), on=keys, how="inner",
        )
        join_rows = len(merged)
        max_expected = max(len(dfA_clean), len(dfB_clean))
        if join_rows > max_expected * 2:
            result["reason"] = (
                f"join後の行数が爆増 ({join_rows}行 > 元の最大{max_expected}×2)。"
                f"粒度の異なるデータの可能性"
            )
            return result
        result["join_rows"] = join_rows
    except Exception as e:
        result["reason"] = f"join推定中にエラー: {e}"
        return result

    result["ok"] = True
    return result


# ---------------------------------------------------------------------------
# §MERGED-DF  複数シート統合DF構築
# ---------------------------------------------------------------------------

_FLAT_SHEET_RE   = re.compile(
    r'\bflat\b|\bflat_?\d+\b|\bcombined\b|\ball_data\b|\bfull\b|\bmaster\b',
    re.IGNORECASE,
)
_COUNT_SHEET_RE  = re.compile(
    r'\bnumber\b|\bcount\b|\b件数\b|\b罹患数\b|\b死亡数\b|\bnum\b|\bcnt\b',
    re.IGNORECASE,
)
_RATE_SHEET_RE2  = re.compile(r'\brate\b|\b粗率\b|\bcrude\b', re.IGNORECASE)
_ASR_SHEET_RE    = re.compile(
    r'\basr\b|\basrj\b|\basrw\b|\b年齢調整\b', re.IGNORECASE
)


def _build_merged_analysis_df(
    all_sheets: Dict[str, pd.DataFrame],
    schema_memory: Dict[str, Any],
) -> Tuple[Optional[pd.DataFrame], str]:
    """
    §MERGED-DF: 分析用統合DFを構築する。

    優先順序:
      1) シート名が flat/combined/all_data/master に一致するシート → そのまま返す
      2) number シート + rate/asrJ/asrW シートを共通キーで LEFT JOIN する
         join キー = 両シートで _normalize_columns が共通に検出した軸列
      3) 結合不能 (共通軸なし・rate/asr シートなし) → (None, "") を返す

    Returns:
        (merged_df, sheet_label) | (None, "")
    """
    # --- 優先1: flat シート ---
    for sn, sdf in all_sheets.items():
        if _FLAT_SHEET_RE.search(str(sn)):
            return sdf.copy(), sn

    # --- 優先2: number + rate/asr JOIN ---
    count_sheets: List[Tuple[str, pd.DataFrame]] = []
    rate_sheets:  List[Tuple[str, pd.DataFrame]] = []
    asr_sheets:   List[Tuple[str, pd.DataFrame]] = []

    sm_sheets = (schema_memory or {}).get("sheets", {})
    for sn, sdf in all_sheets.items():
        sn_lower = str(sn).lower().strip()
        if _ASR_SHEET_RE.search(sn_lower):
            asr_sheets.append((sn, sdf))
        elif _RATE_SHEET_RE2.search(sn_lower):
            rate_sheets.append((sn, sdf))
        elif _COUNT_SHEET_RE.search(sn_lower):
            count_sheets.append((sn, sdf))

    # count シートが見つからない場合: schema_memory value_cols から count 型を探す
    if not count_sheets:
        for sn, sdf in all_sheets.items():
            si = sm_sheets.get(sn, {})
            for vc in si.get("value_cols", []):
                if _classify_metric_type(str(vc)) == "count":
                    count_sheets.append((sn, sdf))
                    break
    # それでも無ければ先頭シートを使う
    if not count_sheets and all_sheets:
        sn0, sdf0 = list(all_sheets.items())[0]
        count_sheets = [(sn0, sdf0)]

    if not rate_sheets and not asr_sheets:
        # rate/asr シートが存在しない → 結合する必要なし
        return None, ""

    base_sn, base_df = count_sheets[0]
    base_amap = _normalize_columns(base_df)
    merged = base_df.copy()

    # JOIN 順: asr 系を先に (優先度順)
    to_join: List[Tuple[str, pd.DataFrame]] = asr_sheets + rate_sheets

    for j_sn, j_df in to_join:
        j_amap = _normalize_columns(j_df)
        common_axes = set(base_amap.keys()) & set(j_amap.keys())
        join_keys_base = [
            base_amap[a]
            for a in sorted(common_axes)
            if base_amap[a] in merged.columns and j_amap[a] in j_df.columns
        ]
        if not join_keys_base:
            continue  # 共通軸なし → スキップ

        # 列名を base 側に統一してリネーム
        rename_map = {
            j_amap[a]: base_amap[a]
            for a in sorted(common_axes)
            if j_amap[a] != base_amap[a] and j_amap[a] in j_df.columns
        }
        j_renamed = j_df.rename(columns=rename_map)

        # join する value 列 = base に存在しない・count 以外の数値列
        j_value_cols = [
            c for c in j_renamed.columns
            if c not in join_keys_base
            and c not in merged.columns
            and _classify_metric_type(str(c)) != "count"
        ]
        if not j_value_cols:
            continue

        j_sub = (
            j_renamed[join_keys_base + j_value_cols]
            .drop_duplicates(subset=join_keys_base)
        )
        try:
            merged = merged.merge(j_sub, on=join_keys_base, how="left")
        except Exception:
            continue  # merge 失敗は無視

    # 列数が増えなければ結合効果なし
    if merged.shape[1] <= base_df.shape[1]:
        return None, ""

    return merged, "_merged_flat"


def _choose_metric_with_compatibility(
    dataset_obj: Dict[str, Any],
    schema_memory: Dict[str, Any],
    current_sheet: str,
    current_value_col: str,
    axes: Dict[str, Any],
) -> Dict[str, Any]:
    """vNext: 軸互換判定を含む指標選択。

    Returns dict:
        metric_type: "asr"/"rate"/"count"
        value_col: str
        sheet: str
        evidence_can_be_strong: bool
        compatibility: dict | None  — 互換判定結果
        upgrade_reason: str
        strong_blockers: list[str]  — strong にならない理由リスト
    """
    current_mt = _classify_metric_type(current_value_col)
    out: Dict[str, Any] = {
        "metric_type": current_mt,
        "value_col": current_value_col,
        "sheet": current_sheet,
        "evidence_can_be_strong": False,
        "compatibility": None,
        "upgrade_reason": "",
        "strong_blockers": [],
        "has_rate_or_asr_any": False,
        "independent_sources": [],
    }

    # --- シート一覧を取得 ---
    if dataset_obj["kind"] == "excel":
        all_sheets = dataset_obj.get("sheets", {})
    elif dataset_obj["kind"] == "table":
        all_sheets = {"_single": dataset_obj["data"]}
    else:
        out["strong_blockers"].append("テキストデータは指標選択の対象外")
        return out

    # --- 全シートから指標候補を検出 ---
    metrics_info = _detect_metrics_in_sheets(all_sheets, schema_memory)
    out["has_rate_or_asr_any"] = bool(
        metrics_info.get("has_asr") or metrics_info.get("has_rate")
    )

    _sheet_metrics: Dict[str, Set[str]] = {}
    for _cand in metrics_info.get("candidates", []):
        _ct = str(_cand.get("type", ""))
        if not _metric_is_rate_or_asr(_ct):
            continue
        _sn = str(_cand.get("sheet", ""))
        _sheet_metrics.setdefault(_sn, set()).add(
            f"{_cand.get('col')} ({_ct})"
        )
    out["independent_sources"] = [
        {
            "sheet": _sn,
            "metrics": sorted(list(_mset)),
        }
        for _sn, _mset in sorted(_sheet_metrics.items())
    ]

    # --- strong 条件チェック ---
    blockers: List[str] = []

    # 条件1: asr もしくは rate が存在
    if not metrics_info["has_asr"] and not metrics_info["has_rate"]:
        blockers.append("率指標（rate/ASR）がどのシートにも存在しません")

    # 条件2: region(pref) 軸を持つ
    has_pref = bool(axes.get("prefecture"))
    if not has_pref:
        blockers.append("都道府県（pref）軸がありません（全国のみ）")

    # 条件3: year が2年以上 — current_sheet で判定
    year_col = axes.get("year")
    n_years = 0
    current_df = all_sheets.get(current_sheet)
    if current_df is not None and year_col and year_col in current_df.columns:
        n_years = int(current_df[year_col].nunique())
    if n_years < 2:
        blockers.append(f"年次が{n_years}年分しかありません（2年以上必要）")

    # 条件4: 主要フィルタ (sex/site) が "総数/全部位" に落とせる
    defaults = schema_memory.get("defaults", {})
    _has_sex_default = bool(defaults.get("sex"))
    _has_site_default = bool(defaults.get("site"))
    # sex/site 列が存在しないなら「暗黙的に1粒度」で OK
    sex_col = axes.get("sex")
    site_col = axes.get("site")
    sex_ok = (not sex_col) or _has_sex_default
    site_ok = (not site_col) or _has_site_default
    if not sex_ok:
        blockers.append("性別フィルタのデフォルト（総数）が未設定")
    if not site_ok:
        blockers.append("部位フィルタのデフォルト（全部位）が未設定")

    # --- rate/asr が存在する場合は互換判定 ---
    if metrics_info["has_asr"] or metrics_info["has_rate"]:
        # §PREF-ASR: rate/asr 候補の中から最優先を選ぶ
        #   scope=regional (has_pref) の場合、候補のターゲットシートにも
        #   pref 軸が存在することを優先条件とする
        _rate_asr_cands = [
            c for c in sorted(
                metrics_info["candidates"],
                key=lambda c: (
                    _METRIC_PRIORITY.index(c["type"])
                    if c["type"] in _METRIC_PRIORITY
                    else len(_METRIC_PRIORITY)
                ),
            )
            if _metric_is_rate_or_asr(c["type"])
        ]

        best_candidate = None
        if has_pref and _rate_asr_cands:
            # scope=regional: pref軸を持つ候補を優先
            for cand in _rate_asr_cands:
                _cand_df = cand.get("df")
                if _cand_df is not None:
                    _cand_amap = cand.get("axis_map") or _normalize_columns(_cand_df)
                    if "region" in _cand_amap:
                        _pref_col_cand = _cand_amap["region"]
                        _n_pref_cand = int(_cand_df[_pref_col_cand].nunique()) if _pref_col_cand in _cand_df.columns else 0
                        if _n_pref_cand >= 3:
                            best_candidate = cand
                            break
            # pref軸を持つ候補が無い → 通常優先度で選択
            if not best_candidate and _rate_asr_cands:
                best_candidate = _rate_asr_cands[0]
        elif _rate_asr_cands:
            best_candidate = _rate_asr_cands[0]

        if best_candidate:
            target_sheet = best_candidate["sheet"]
            target_col = best_candidate["col"]
            target_df = best_candidate["df"]
            target_mt = best_candidate["type"]

            # 同一シートならそのまま切替
            if target_sheet == current_sheet:
                # §AGG-CTX: concat-merged シートでは指標列と軸列が
                #   別行に分離している可能性がある。共存行数を検証する。
                _axis_coexist_ok = True
                if target_col in target_df.columns:
                    _pref_ax = axes.get("prefecture")
                    if _pref_ax and _pref_ax in target_df.columns:
                        _coexist = target_df[target_col].notna() & target_df[_pref_ax].notna()
                        _n_coexist = int(_coexist.sum())
                        if _n_coexist < 3:
                            _axis_coexist_ok = False
                            blockers.append(
                                f"§AGG-CTX: 同一シート '{target_sheet}' で "
                                f"指標列 '{target_col}' と軸列 '{_pref_ax}' の"
                                f"共存行が {_n_coexist} 行しかありません"
                            )
                            logger.warning(
                                "§AGG-CTX: same-sheet metric/axis coexistence fail: "
                                "%s x %s = %d rows < 3",
                                target_col, _pref_ax, _n_coexist,
                            )

                if _axis_coexist_ok:
                    if target_col != current_value_col:
                        out["metric_type"] = target_mt
                        out["value_col"] = target_col
                        out["upgrade_reason"] = (
                            f"同一シート内で {current_mt} → {target_mt} に自動切替"
                        )
                    else:
                        # 既に最優先指標を使用中 → 切替不要
                        out["metric_type"] = target_mt
                        out["value_col"] = target_col
                else:
                    # 共存NGの場合: 切替しない (count に留まる)
                    out["metric_type"] = current_mt
                    out["value_col"] = current_value_col
            else:
                # 別シート: 結合判定は行わず、独立参照モードで切替
                out["metric_type"] = target_mt
                out["value_col"] = target_col
                out["sheet"] = target_sheet
                out["upgrade_reason"] = (
                    f"シート '{current_sheet}'({current_mt}) → "
                    f"シート '{target_sheet}'({target_mt}) に独立参照切替"
                )

    # pref 軸チェック for the chosen metric's sheet
    chosen_sheet = out["sheet"]
    chosen_df = all_sheets.get(chosen_sheet)
    if chosen_df is not None and _metric_is_rate_or_asr(out["metric_type"]):
        _cmap = _normalize_columns(chosen_df)
        if "region" not in _cmap:
            blockers.append(
                f"切替先 シート '{chosen_sheet}' に都道府県軸がありません"
            )

    out["strong_blockers"] = blockers
    out["evidence_can_be_strong"] = (
        len(blockers) == 0 and _metric_is_rate_or_asr(out["metric_type"])
    )

    # --- §v1.0-ZP  auto-switch 後のメトリック品質検証 ---
    #   join_rows だけでなくデータ中身をチェック。不合格なら revert。
    chosen_sheet_df = all_sheets.get(out["sheet"])
    _chosen_vc = out["value_col"]
    if chosen_sheet_df is not None and _chosen_vc in chosen_sheet_df.columns:
        # §CONCAT-QF: concat 結合されたシートでは、対象指標列が構造的に NaN
        # の行（別ソース由来）が混在する。品質計算の母数から除外する。
        _quality_df = chosen_sheet_df
        if out["sheet"] == "_merged":
            _metric_notna = chosen_sheet_df[_chosen_vc].notna()
            _notna_count = int(_metric_notna.sum())
            if 0 < _notna_count < len(chosen_sheet_df):
                _quality_df = chosen_sheet_df[_metric_notna]
                logger.info(
                    "§CONCAT-QF: _merged シートの品質計算を %d→%d 行に絞り込み (指標=%s)",
                    len(chosen_sheet_df), _notna_count, _chosen_vc,
                )
        _key_cols = [axes.get(a, "") for a in ("prefecture", "year", "sex", "site") if axes.get(a)]
        _mq = _compute_metric_quality(
            _quality_df, _chosen_vc,
            key_cols=_key_cols,
            year_col=axes.get("year"),
        )
        out["metric_quality"] = _mq
        _need_trend = True  # trend_summary / strategy 系は年次必要
        _mq_ok, _mq_reasons = _metric_quality_ok_for_strong(_mq, need_trend=_need_trend)
        if not _mq_ok:
            # strong 禁止
            out["evidence_can_be_strong"] = False
            out["strong_blockers"].extend(
                [f"[品質検証] {r}" for r in _mq_reasons]
            )
            # 致命的: 全ゼロ or nonnull < 50% → revert to count
            if (
                (_mq["metric_max"] is not None and _mq["metric_max"] <= 0)
                or _mq["nonnull_ratio"] < 0.50
            ):
                logger.warning(
                    "auto-switch REVERT: %s → count (quality fail: %s)",
                    _chosen_vc, _mq_reasons,
                )
                out["metric_type"] = current_mt
                out["value_col"] = current_value_col
                out["sheet"] = current_sheet
                out["upgrade_reason"] = (
                    f"auto-switch 失敗（品質検証NG → countに戻し）: "
                    + "; ".join(_mq_reasons)
                )
                out["autoswitch_reverted"] = True
    else:
        out["metric_quality"] = {}

    return out


# ---------------------------------------------------------------------------
# §AX  軸シグネチャ / スコープルーター / セグメント軸セレクター  v1.0
# ---------------------------------------------------------------------------
# A) "軸互換" の明確な定義
#   axis_signature  → 利用可能軸のスナップショット
#   scope_router    → regional / national
#   segment_axis_selector → intent ごとの最適セグメント軸
# ---------------------------------------------------------------------------

def _axis_signature(
    df: pd.DataFrame,
    axes: Dict[str, str],
) -> Dict[str, Any]:
    """DataFrame と axes から利用可能軸のシグネチャを構築する。

    Returns dict:
        has_pref: bool
        has_year: bool
        has_sex:  bool
        has_site: bool
        has_age:  bool
        n_pref:   int  (ユニーク都道府県数。列なし=0)
        n_year:   int
        n_sex:    int
        n_site:   int
        n_age:    int
        available_axes: list[str]  例 ["prefecture","year","sex"]
    """
    sig: Dict[str, Any] = {}
    for key in ("prefecture", "year", "sex", "site", "age"):
        col = axes.get(key)
        present = bool(col and col in df.columns)
        n_unique = int(df[col].nunique()) if present else 0
        sig[f"has_{key.replace('prefecture', 'pref')}"] = present
        sig[f"n_{key.replace('prefecture', 'pref')}"] = n_unique
    sig["available_axes"] = [
        k for k in ("prefecture", "year", "sex", "site", "age")
        if axes.get(k) and axes[k] in df.columns
    ]
    return sig


def _scope_router(signature: Dict[str, Any]) -> str:
    """axis_signature → scope ("regional" / "national")。

    has_pref=True かつ n_pref >= 3 → regional。それ以外 → national。
    """
    if signature.get("has_pref") and signature.get("n_pref", 0) >= 3:
        return "regional"
    return "national"


# セグメント軸の優先順位
# regional: pref を最優先（都道府県別比較が本筋）
# national: site → sex → year（pref が無いので代替軸を探す）
_SEGMENT_AXIS_PRIORITY_REGIONAL = ["prefecture", "site", "sex", "year"]
_SEGMENT_AXIS_PRIORITY_NATIONAL = ["site", "sex", "year"]

# セグメント軸が必要な intent 一覧
_INTENTS_NEEDING_SEGMENT_AXIS = {"persona_segment", "strategy_suggest", "general_analysis"}


def _segment_axis_selector(
    signature: Dict[str, Any],
    scope: str,
    intent: str,
    axes: Dict[str, str],
) -> Optional[str]:
    """intent に応じた最適セグメント軸列名を返す。

    見つからない場合は None を返す（呼び出し側で "このデータでは該当軸がありません" を出す）。

    Returns: 列名 (str) or None
    """
    if intent not in _INTENTS_NEEDING_SEGMENT_AXIS:
        return None  # trend_summary 等はセグメント軸不要

    priority = (
        _SEGMENT_AXIS_PRIORITY_REGIONAL
        if scope == "regional"
        else _SEGMENT_AXIS_PRIORITY_NATIONAL
    )

    for key in priority:
        col = axes.get(key)
        short = key.replace("prefecture", "pref")
        if signature.get(f"has_{short}") and signature.get(f"n_{short}", 0) >= 3:
            return col  # 実カラム名を返す
    return None


# ---------------------------------------------------------------------------
# §7-0pre  分析スコープ判定 (national / regional)
#         → _scope_router へ委譲 (旧 _determine_strategy_scope 互換)
# ---------------------------------------------------------------------------

def _determine_strategy_scope(
    axes: Dict[str, str],
    segment_facts: Optional[Dict[str, Any]] = None,
    *,
    axis_sig: Optional[Dict[str, Any]] = None,
) -> str:
    """分析スコープを判定する。

    Returns: "national" or "regional"

    v1.1: axis_sig が渡された場合は _scope_router に委譲。
    互換: axis_sig 未指定なら旧ロジック。
    """
    if axis_sig is not None:
        return _scope_router(axis_sig)
    # 旧ロジック互換
    pref_col = axes.get("prefecture")
    if not pref_col:
        return "national"
    sf = segment_facts or {}
    segs = sf.get("segments", [])
    if len(segs) < 3:
        return "national"
    return "regional"


# ---------------------------------------------------------------------------
# §7-0a  根拠レベル判定 (strategy_evidence_level)
# ---------------------------------------------------------------------------

_EVIDENCE_LEVEL_LABELS = {
    "strong":       "🟢 strong — 信頼性の高い根拠に基づく分析",
    "medium":       "🟡 medium — 医療需要量参考指標ベース分析",
    "weak":         "🔶 weak — 参考推定",
    "insufficient": "🔴 insufficient — 根拠不足（戦略生成不可）",
}

# 旧名 → 新名 の互換マッピング（テスト用ユーティリティ）
_EVIDENCE_LEVEL_COMPAT = {"strict": "strong", "approx": "medium"}


def _calc_evidence_level(
    metric_type: str,
    axes: Dict[str, str],
    facts_ok: bool,
    avail: Optional[Dict[str, Any]] = None,
    *,
    trend_facts: Optional[Dict[str, Any]] = None,
    segment_facts: Optional[Dict[str, Any]] = None,
    scope: str = "regional",
    evidence_can_be_strong: Optional[bool] = None,
    metric_quality: Optional[Dict[str, Any]] = None,
) -> str:
    """strategy_evidence_level を判定する（v1.3 実データ検証対応 4段階）。

    Returns: "strong" / "medium" / "weak" / "insufficient"

    判定ルール:
    - insufficient : trend 空 AND segment 空 → 戦略生成完全禁止
    - insufficient : metric_quality 致命的 (nonnull < 50% or max <= 0)
    - evidence_can_be_strong=True (vNext 互換判定通過):
        → metric_quality が strong 基準を満たす → strong
        → metric_quality が strong 基準を満たさない → medium
    - evidence_can_be_strong=False (互換NG):
        → rate/asr が存在しても自動切替しない → count の判定に従う
    - scope=national:
        - year≥2 + rate/asr + quality OK → strong
        - year≥2 + count    → medium
        - year<2            → weak
    - scope=regional:
        - rate/asr + region + year + facts OK + quality OK → strong
        - count + region + year + facts OK    → medium
        - otherwise                           → weak
    """
    # --- insufficient 判定: trend も segment も空 ---
    _tf = trend_facts or {}
    _sf = segment_facts or {}
    _trend_empty = len(_tf.get("by_year_total", [])) == 0 and len(_tf.get("top_regions_latest_year", [])) == 0
    _seg_empty = len(_sf.get("segments", [])) == 0
    if _trend_empty and _seg_empty:
        return "insufficient"

    # --- metric_quality 致命的 → insufficient ---
    _mq = metric_quality or {}
    if _mq:
        _mq_nonnull = _mq.get("nonnull_ratio", 1.0)
        _mq_max = _mq.get("metric_max")
        if _mq_nonnull < 0.50:
            return "insufficient"
        if _mq_max is not None and _mq_max <= 0 and _mq.get("nonnull_count", 0) > 0:
            return "insufficient"

    has_rate_or_asr = _metric_is_rate_or_asr(metric_type)
    has_region = bool(axes.get("prefecture"))
    has_year = bool(axes.get("year"))

    # population の有無は avail/schema から判定
    has_population = False
    if avail:
        has_population = bool(avail.get("has_population"))

    # --- metric_quality による strong ゲート ---
    # metric_quality が供給されている場合、strong 基準を満たすか確認
    _quality_allows_strong = True
    _quality_block_reasons: List[str] = []
    if _mq:
        _need_trend = bool(has_year)
        _quality_allows_strong, _quality_block_reasons = _metric_quality_ok_for_strong(
            _mq, need_trend=_need_trend,
        )

    # --- vNext: evidence_can_be_strong が明示されている場合 ---
    if evidence_can_be_strong is True and has_rate_or_asr:
        if _quality_allows_strong:
            return "strong"
        else:
            # vNext 互換通過だが実データ品質 NG → medium に降格
            return "medium"
    if evidence_can_be_strong is False and has_rate_or_asr:
        # 互換NG だが rate/asr を使用中 → medium（strong にはしないが count 扱いまでは落とさない）
        return "medium"

    # --- scope=national: 全国集計モード ---
    if scope == "national":
        n_years = len(_tf.get("by_year_total", []))
        if n_years >= 2 and has_rate_or_asr:
            if _quality_allows_strong:
                return "strong"
            return "medium"
        if n_years >= 2:
            return "medium"
        return "weak"

    # --- scope=regional: 地域比較モード (従来ロジック) ---
    # strong: rate/asr + region + year + facts OK + quality OK
    if has_rate_or_asr and has_region and has_year and facts_ok:
        if _quality_allows_strong:
            return "strong"
        return "medium"

    # medium: count + region + year + facts OK
    if has_region and has_year and facts_ok:
        return "medium"

    # weak: それ以外（trend/segmentが最低限ある）
    return "weak"


# ---------------------------------------------------------------------------
# §7-0b  戦略品質評価 (strategy_facts_quality)   ← Fix #6
# ---------------------------------------------------------------------------

def _assess_strategy_quality(
    result: Dict[str, Any],
    axes: Dict[str, str],
    metric_type: str,
    *,
    scope: str = "regional",
) -> Dict[str, Any]:
    """戦略提案の品質制約 (quality_flags, banned_words) を評価する。

    Returns dict:
        metric_type: "asr"/"rate"/"count"
        scope: "national"/"regional"
        count_only: bool  — rate/asr が無く count のみ
        needs_rate_or_asr: bool
        no_risk_axis: bool — age/sex/site 軸が全て無い
        available_axes: list[str]
        banned_words: list[str]
        banned_logic: list[str]
        quality_notes: list[str]
    """
    available_axes = [a for a in ("prefecture", "year", "sex", "age", "site")
                      if axes.get(a)]

    count_only = (metric_type == "count")
    has_risk_axis = any(axes.get(a) for a in ("age", "sex", "site"))

    banned_words: List[str] = []
    banned_logic: List[str] = []
    quality_notes: List[str] = []

    # count-only ガード
    if count_only:
        quality_notes.append(
            "使用指標が件数(count)のみです。医療需要量の参考指標として扱います。"
            "罹患リスクの推定（高い/低い）は禁止です。"
        )
        banned_words.extend([
            "集中配分", "優先配分", "重点配分", "リソース集中",
            "高リスク", "低リスク", "リスクが高い", "リスクが低い",
            "罹患リスク", "危険",
        ])
        banned_logic.append(
            "件数の多寡だけで地域優先順位を付けること（人口差を無視した配分）"
        )
        banned_logic.append(
            "件数のみで罹患リスクの高低を推定すること"
        )

    # no_risk_axis ガード (age/sex/site なし)
    if not has_risk_axis:
        quality_notes.append(
            "年齢・性別・部位の軸がないため、リスク層の特定はできません。"
        )
        banned_words.extend([
            "ハイリスク層", "高リスク層", "リスク層",
            "高齢者層", "若年層", "男性に多い", "女性に多い",
            "高齢者対策", "若年者対策",
            "若年者", "高齢者に多い", "若年者に多い",
            "年齢層別", "世代別",
        ])
        banned_logic.append(
            "年齢・性別・部位データが無い状態でリスク層を推測すること"
        )
        banned_logic.append(
            "年齢階級データが無い状態で特定年齢層への施策を提案すること"
        )

    # scope=national ガード — §D v1.0: 地域配分言及を完全禁止
    if scope == "national":
        quality_notes.append(
            "全国集計データのため、地域優先度・都道府県別配分の提案はできません。"
            "全国施策（受診導線・精検フォロー・啓発・データ監視）を中心に提案してください。"
        )
        banned_words.extend([
            "この地域が悪い", "地域の優先順位",
            "重点地域", "優先地域",
            "都道府県別資源配分", "都道府県別配分",
            "地域別配分", "地域別資源配分",
            "地域配分", "資源配分の優先",
            "地域重点化", "地域間格差是正",
        ])
        banned_logic.append(
            "全国集計データで地域別の優先度を判定すること"
        )
        banned_logic.append(
            "全国データで「○○県に重点配分」等の地域別資源配分を提案すること"
        )
        # §D: national で提案可能なテーマを明示
        _nat_axes = [a for a in ("site", "sex", "year") if axes.get(a)]
        _nat_themes: List[str] = ["全国共通施策"]
        if "site" in _nat_axes:
            _nat_themes.append("部位別重点施策")
        if "sex" in _nat_axes:
            _nat_themes.append("性別差に基づく施策")
        if "year" in _nat_axes:
            _nat_themes.append("年次変化に基づく施策")
        quality_notes.append(
            f"提案可能テーマ: {', '.join(_nat_themes)}。"
            f"存在する軸({', '.join(_nat_axes) if _nat_axes else 'なし'})のみで提案してください。"
        )

    # count-only + region のみ → 地域順位バイアス
    if count_only and "prefecture" in available_axes and not has_risk_axis:
        banned_logic.append(
            "件数ランキングのみで施策の地域優先順位を決めること"
            "（率・ASRがないため人口規模バイアスを排除できない）"
        )

    return {
        "metric_type": metric_type,
        "scope": scope,
        "count_only": count_only,
        "needs_rate_or_asr": count_only,
        "no_risk_axis": not has_risk_axis,
        "available_axes": available_axes,
        "banned_words": banned_words,
        "banned_logic": banned_logic,
        "quality_notes": quality_notes,
    }


# ---------------------------------------------------------------------------
# §7-0c  不足ガイド構築 (insufficiency guide)   ← Fix: 不足ガイド層
# ---------------------------------------------------------------------------


def _classify_metric_insufficiency(
    result: Dict[str, Any],
) -> str:
    """§MISS-CLS: metric_switch_status と候補情報から不足の原因を判定し、
    "不足しているデータ" の代わりに表示するヘッダテキストを返す。

    3パターン:
      pattern_no_asr:     結合データに ASR/率の列が存在しない（countのみ）
      pattern_axis_incompat: ASR/率は存在するがpref軸が無いため地域別分析不可
      pattern_quality_blocked: ASR/率は存在し軸もOKだが品質検証NGのため使用不可
      (fallback):         上記に該当しない場合は汎用ヘッダ
    """
    _mss = result.get("metric_switch_status") or {}
    _sel_type = _mss.get("selected_metric_type", "")
    _status = _mss.get("status", "")
    _blocked_reasons = _normalize_blocked_reasons(_mss.get("blocked_reason", []))

    # --- selected_metric_type 自体が count の場合 ---
    if _sel_type == "count" or (not _sel_type and result.get("selected_metric", {}).get("type") == "count"):
        # blocked → 品質検証NG
        if _status == "blocked":
            return "ASR/率は存在しますが、品質検証NGのため使用できません"
        # fallback with blocked reasons → same
        if _status == "fallback" and _blocked_reasons:
            return "ASR/率は存在しますが、品質検証NGのため使用できません"

        # axis_incompat — check asr_axis_incompat_note or candidates
        _incompat_note = result.get("asr_axis_incompat_note")
        if _incompat_note:
            return "ASR/率は存在しますが、pref軸が無いため地域別分析が行えません"

        # Check if any candidate has ASR/rate type
        _sel_metric = result.get("selected_metric", {})
        _candidates = result.get("_metric_candidates", [])
        _has_any_rate = False
        if _candidates:
            for c in _candidates:
                if c.get("type_rank") in ("asr", "rate"):
                    _has_any_rate = True
                    break
        if _has_any_rate:
            return "ASR/率は存在しますが、pref軸が無いため地域別分析が行えません"

        # No ASR/rate at all
        return "この結合データには ASR/率の列が存在しません（countのみ）"

    # ASR/rate が使用されている場合 — 不足は他のデータ（人口・軸等）
    return "不足しているデータ"


def _build_insufficiency_guide(
    metric_type: str,
    axes: Dict[str, str],
    schema_memory: Dict[str, Any],
    facts_reasons: Optional[List[str]] = None,
    *,
    scope: str = "regional",
    asr_quality_blocked: bool = False,
) -> Dict[str, Any]:
    """根拠不足時に「何が必要か」「なぜ必要か」「どう追加するか」を構造化する。

    scope="national" の場合:
      - カテゴリ不足を指摘しない
      - 全国施策（受診率改善・精検フォロー・啓発等）が提案可能であることを示す
      - 地域優先度はできないことを明示
    scope="regional" の場合:
      - 従来どおり3カテゴリ以上を要求

    Returns dict:
        status: "insufficient"
        scope: "national" | "regional"
        missing_data: list[str]   — 不足しているデータ種別
        reasons: list[str]        — なぜ不足が問題なのか
        how_to_add: list[str]     — 具体的な追加方法
        alternatives: list[str]   — 現在のデータでも可能な代替分析
        recommended_sources: list[dict]  — 推奨追加データソース
        can_propose: list[str]    — 現在のデータで提案可能な施策テーマ (national)
        cannot_propose: list[str] — 現在のデータでは提案できない内容 (national)
    """
    missing: List[str] = []
    reasons: List[str] = []
    methods: List[str] = []
    alternatives: List[str] = []
    recommended_sources: List[Dict[str, str]] = []
    can_propose: List[str] = []
    cannot_propose: List[str] = []

    # --- schema_memory から population シートの有無を判定 ---
    has_population = False
    sheets = schema_memory.get("sheets", {})
    for sinfo in sheets.values():
        if sinfo.get("role") == "population":
            has_population = True
            break
        for vc in sinfo.get("value_cols", []):
            if re.search(r"人口|population|^pop$", str(vc), re.IGNORECASE):
                has_population = True
                break

    # --- scope=national: 全国施策として何ができる/できないかを明示 ---
    if scope == "national":
        can_propose.extend([
            "受診率改善（受診導線・予約アクセスの最適化）",
            "精検フォロー率向上（再受診・精密検査の完了率改善）",
            "啓発活動（周知チャネルの多角化）",
            "医療提供体制の逼迫対策（全国的な供給バランス確認）",
            "データ監視体制（年次異常検知）",
        ])
        cannot_propose.extend([
            "地域優先度の判定・都道府県別の資源配分",
            "年齢階級別・性別のターゲット施策（軸データが無い場合）",
        ])

    # --- 1. count-only: 率/ASR が無い ---
    if metric_type == "count":
        # §CONCAT-DISP: ASR が存在するが品質検証NG(blocked)の場合は
        # 「存在しない」とは異なる案内にする
        if asr_quality_blocked:
            missing.append("ASR/率データの品質改善（結合元データの形式差異による品質不足）")
            reasons.append(
                "ASR/率データは結合時に一部行のみに存在します。"
                "品質基準を満たすには、同一粒度のデータとして再投入してください"
            )
        else:
            missing.append("罹患率または年齢調整率（ASR）")
            reasons.append(
                "罹患数（件数）は人口規模の影響を直接受けるため、"
                "地域間比較や優先度判断には率による補正が不可欠です"
            )
        methods.append(
            "率/ASR を含むデータを追加してください。"
            "例: pref_cancer_rate.xlsx（都道府県別 罹患率/ASR/人口）"
        )
        alternatives.append(
            "罹患数ベースで傾向概要（増減傾向・大まかな地域差）を確認する"
            "（※ 地域優先度・配分判断には使用しない前提）"
        )
        recommended_sources.append({
            "name": "国立がん研究センター がん統計",
            "url": "https://ganjoho.jp/reg_stat/index.html",
            "description": "都道府県別の年齢調整罹患率(ASR)を取得可能",
        })

    # --- 2. リスク軸が無い (age/sex/site なし) ---
    has_risk_axis = any(axes.get(a) for a in ("age", "sex", "site"))
    if not has_risk_axis:
        if scope == "regional":
            missing.append("年齢・性別・部位の内訳データ")
            reasons.append(
                "年齢・性別・部位（がん種）の内訳がないと、"
                "どの層にリスクが集中しているかを特定できず、"
                "ターゲットを絞った施策提案ができません"
            )
        else:
            # national でもリスク軸があると精度が上がることを示す
            missing.append("年齢階級別・部位別データ（施策ターゲット精度向上用）")
            reasons.append(
                "年齢階級・部位データを追加すると施策のターゲット精度が向上します"
                "（全国集計のため必須ではありません）"
            )
        methods.append(
            "年齢別（5歳階級等）・性別・部位別のシートまたは列を追加してください。"
            "例: age_group_incidence.xlsx（年齢階級別 罹患数/率）"
        )
        if scope == "regional":
            alternatives.append(
                "地域全体の傾向分析（年次推移・地域間の総量比較）を実施する"
            )
        recommended_sources.append({
            "name": "e-Stat 人口動態統計",
            "url": "https://www.e-stat.go.jp/",
            "description": "年齢別・性別の疾患統計を取得可能",
        })

    # --- 3. 人口データが無い ---
    if not has_population:
        missing.append("人口データ")
        reasons.append(
            "地域間で人口規模が大きく異なるため、"
            "人口補正なしでは件数の多寡が人口差を反映しているだけの可能性があります"
        )
        methods.append(
            "都道府県別の人口データをCSV/Excelで追加してください。"
            "例: population_pref.csv（都道府県別 推計人口）"
        )
        recommended_sources.append({
            "name": "e-Stat 国勢調査・人口推計",
            "url": "https://www.e-stat.go.jp/stat-search/files?page=1&toukei=00200521",
            "description": "都道府県別・年齢別人口を取得可能",
        })

    # --- 4. facts 自体の不足 (年次不足・セグメント不足) ---
    if facts_reasons:
        for fr in facts_reasons:
            if "年次推移" in fr:
                if "年次列" not in ", ".join(missing):
                    missing.append("複数年にわたる時系列データ")
                    reasons.append(
                        "推移分析には最低2年分のデータが必要です。"
                        "データが単年度の場合、傾向把握ができません"
                    )
                    methods.append(
                        "複数年度のデータを含むファイルをアップロードしてください。"
                        "例: cancer_2018_2023.xlsx（2018〜2023年の時系列データ）"
                    )
            elif "セグメント" in fr:
                # national ではセグメント不足を指摘しない
                if scope != "national" and "カテゴリ" not in ", ".join(missing):
                    missing.append("3件以上のカテゴリ（都道府県等）")
                    reasons.append(
                        "上位/中位/下位のセグメント分類には最低3カテゴリが必要です"
                    )
                    methods.append(
                        "都道府県や地域など、3件以上のカテゴリを含むデータを使用してください。"
                        "例: pref_cancer_count.xlsx（47都道府県別データ）"
                    )

    # alternatives のデフォルト
    if not alternatives:
        alternatives.append("現在のデータで傾向分析（trend_summary）を実施する")
        alternatives.append("現在のデータでセグメント分析（persona_segment）を実施する")

    # --- 5. アプリ内導線 (追加したら何ができるか) ---
    benefits: List[str] = []
    app_navigation: List[str] = [
        "「📂 ファイル追加」からCSV/Excelをアップロードすると自動結合されます",
        "結合後は同じ分析ボタンで再分析できます",
    ]
    if metric_type == "count":
        benefits.append("率/ASRデータを追加すると → 人口差を補正した地域間比較が可能になります（根拠レベルが strong に向上）")
        benefits.append("rate/ASR により高低リスクの根拠付き施策提案を生成できます")
    if not has_population:
        benefits.append("人口データを追加すると → 件数を人口10万対率に自動換算して比較できます")
    if not any(axes.get(a) for a in ("age", "sex", "site")):
        benefits.append("年齢・性別・部位データを追加すると → ターゲット層別の施策提案が可能になります")
    if scope == "national":
        benefits.append("都道府県別データを追加すると → 地域優先度の判定・資源配分提案が可能になります（scope が regional に昇格）")

    # --- §v1.0 6. 結合キー推奨 ---
    join_keys: List[str] = []
    _join_ax_labels = {"prefecture": "都道府県", "year": "年次", "sex": "性別",
                       "age": "年齢", "site": "部位"}
    # 既存軸から結合キー候補を抽出
    for ax_key, ax_label in _join_ax_labels.items():
        if axes.get(ax_key):
            join_keys.append(ax_label)
    if not join_keys:
        # 軸が全く無い → 最低限 地域 or 年次 を推奨
        join_keys = ["都道府県", "年次"]
    join_key_note = (
        f"推奨結合キー: {', '.join(join_keys)}"
        " — 追加データにもこれらの列を含めてください"
    )

    return {
        "status": "insufficient",
        "scope": scope,
        "missing_data": missing,
        "reasons": reasons,
        "how_to_add": methods,
        "alternatives": alternatives,
        "recommended_sources": recommended_sources[:3],  # SPEC §13: 推奨ソースは最大3件
        "benefits_after_add": benefits,
        "app_navigation": app_navigation,
        "can_propose": can_propose,
        "cannot_propose": cannot_propose,
        "join_keys": join_keys,
        "join_key_note": join_key_note,
    }


def _smart_round(val: Any, value_col: str = "", *, metric_type: Optional[str] = None) -> Any:
    """数値を丸める。§v1.0 §9 数値表示ルール準拠。

    _METRIC_DECIMAL_RULES テーブルに基づき小数桁数を決定:
      rate/asr 系      → 小数1桁  (12.3)
      ratio/割合/構成比 → 小数2桁  (0.45)
      population/人口   → 整数     (1234567)
      count/件数        → 整数     (1234)
    metric_type が明示されていればそちらを優先。
    """
    # --- §v1.0 §9 メトリック→小数桁テーブル ---
    _METRIC_DECIMAL_RULES: Dict[str, int] = {
        "asr":   1,
        "asrW":  1,
        "asrJ":  1,
        "rate":  1,
        "ratio": 2,
        "count": 0,
        "pop":   0,
    }
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return val
    # NaN / inf は数値丸め対象外（後段で "-" 表示や欠損扱いに任せる）
    if pd.isna(fval) or fval in (float("inf"), float("-inf")):
        return None
    # metric_type が明示指定
    if metric_type:
        if metric_type in _METRIC_DECIMAL_RULES:
            _dp = _METRIC_DECIMAL_RULES[metric_type]
            return round(fval, _dp) if _dp > 0 else int(round(fval))
        if _metric_is_rate_or_asr(metric_type):
            return round(fval, 1)
        return int(round(fval))
    # 列名ベースの判定
    if value_col:
        _col_lower = str(value_col).lower()
        if re.search(r"割合|構成比|ratio|proportion|percent|％", _col_lower):
            return round(fval, 2)
        if re.search(r"人口|population|pop", _col_lower):
            return int(round(fval))
    if _is_rate_col(value_col):
        return round(fval, 1)
    return int(round(fval))


def _format_number(n: Any, *, allow_decimal: bool = False, metric_type: Optional[str] = None) -> str:
    """数値表示の統一ヘルパー。§v1.0 §9 数値表示ルール準拠。

    - metric_type が rate/asr 系 → 小数1桁 (12.3)
    - metric_type が ratio      → 小数2桁 (0.45)
    - metric_type が count/pop  → 整数カンマ区切り (567,979)
    - allow_decimal=True        → _fmt_num で小数2桁まで
    - それ以外                  → 整数カンマ区切り
    """
    if n is None:
        return "-"
    try:
        fval = float(n)
    except (TypeError, ValueError):
        return str(n)
    if fval != fval:  # NaN
        return "-"
    if metric_type:
        if metric_type in ("ratio",):
            return f"{fval:,.2f}"
        if _metric_is_rate_or_asr(metric_type):
            return f"{fval:,.1f}"
        return f"{int(round(fval)):,}"
    if allow_decimal:
        return _fmt_num(fval, max_decimals=2)
    # 整数丸め
    return f"{int(round(fval)):,}"


# ---------------------------------------------------------------------------
# facts 共通構造構築関数群
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# §7-0d-pre  指標タイプ別提案テンプレート (strategy_proposal_skeleton)
# ---------------------------------------------------------------------------
#   count = 需要対応（供給体制）、rate/asr = リスク対応（検診・予防）
#   セグメント名（高需要/高リスク等）とテンプレを metric_type で切り替える。

_STRATEGY_TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "count": {
        "high": [
            "高需要地域への医療供給体制の確認・拡充（医療機関数・専門医数の充足状況把握）",
            "受診・検診アクセスの維持・改善（待機時間短縮・予約体制最適化）",
        ],
        "mid": [
            "供給バランスのモニタリング（需要増加傾向時の早期対応準備）",
            "近隣高需要地域との連携・患者動線の可視化",
        ],
        "low": [
            "低需要の要因分析（未診断・アクセス障壁の可能性を検討）",
            "住民への疾患啓発・健診受診勧奨の強化",
        ],
    },
    "rate": {
        "high": [
            "高リスク地域への重点的な検診導線の整備（検診率向上キャンペーン）",
            "精密検査の受診率向上施策（二次検診へのアクセス改善）",
        ],
        "mid": [
            "重点疾患のモニタリング強化（トレンド変化の早期検知）",
            "予防啓発活動の継続・効果測定",
        ],
        "low": [
            "現行施策の品質維持・継続監視体制の確認",
            "低リスク地域のベストプラクティスの抽出と水平展開",
        ],
    },
}
# asr/asrW/asrJ は rate と同じテンプレートを使用
_STRATEGY_TEMPLATES["asr"] = _STRATEGY_TEMPLATES["rate"]
_STRATEGY_TEMPLATES["asrW"] = _STRATEGY_TEMPLATES["rate"]
_STRATEGY_TEMPLATES["asrJ"] = _STRATEGY_TEMPLATES["rate"]

# --- 全国集計向けテンプレート (scope=national) ---
#   年齢・地域の仮定をせず、全国施策に限定したテンプレート。
_STRATEGY_TEMPLATES_NATIONAL: Dict[str, Dict[str, List[str]]] = {
    "count": {
        "high": [
            "受診導線の改善（予約アクセス・検診受付体制の効率化）",
            "精検フォロー率の向上（精密検査の完了率モニタリングと未受診者フォロー）",
        ],
        "mid": [
            "情報提供チャネルの多角化（メディア・自治体広報・かかりつけ医経由の周知）",
            "データ監視体制の整備（年次異常検知・増減アラートの仕組み構築）",
        ],
        "low": [
            "需要低下要因の把握（未診断や受診控えの可能性を全国規模で検討）",
            "啓発活動の強化（住民への疾患認知度向上・受診勧奨）",
        ],
    },
    "rate": {
        "high": [
            "検診導線の全国的整備（受診率向上に向けたアクセス改善）",
            "精検フォロー率の向上（再受診・精密検査完了率の全国モニタリング）",
        ],
        "mid": [
            "トレンド変化の早期検知（年次データによる異常検知体制）",
            "情報提供・啓発活動の効果測定と改善",
        ],
        "low": [
            "現行施策の品質維持・全国的な監視体制の確認",
            "低リスク期のベストプラクティス抽出と全国展開",
        ],
    },
}
_STRATEGY_TEMPLATES_NATIONAL["asr"] = _STRATEGY_TEMPLATES_NATIONAL["rate"]
_STRATEGY_TEMPLATES_NATIONAL["asrW"] = _STRATEGY_TEMPLATES_NATIONAL["rate"]
_STRATEGY_TEMPLATES_NATIONAL["asrJ"] = _STRATEGY_TEMPLATES_NATIONAL["rate"]


def _build_strategy_proposal_skeleton(
    metric_type: str,
    segments: List[Dict[str, Any]],
    *,
    scope: str = "regional",
) -> List[Dict[str, str]]:
    """metric_type とセグメント情報から施策提案の骨子(skeleton)を構成する。

    scope="national" の場合は年齢・地域を仮定しない全国向けテンプレを使用。

    Returns:
        list of {"segment": str, "proposals": list[str]}
    """
    if scope == "national":
        tpl = _STRATEGY_TEMPLATES_NATIONAL.get(
            metric_type, _STRATEGY_TEMPLATES_NATIONAL.get("count", {}),
        )
    else:
        tpl = _STRATEGY_TEMPLATES.get(metric_type, _STRATEGY_TEMPLATES.get("count", {}))
    seg_keys = ["high", "mid", "low"]
    skeleton: List[Dict[str, Any]] = []
    for i, seg in enumerate(segments[:3]):
        key = seg_keys[i] if i < len(seg_keys) else "mid"
        proposals = tpl.get(key, [])
        skeleton.append({
            "segment": seg.get("segment", f"セグメント{i+1}"),
            "proposals": list(proposals),
        })
    return skeleton


# ---------------------------------------------------------------------------
# §7-0d  年次パターン検出・医療フェーズ判定  (weak evidence strategy 強化)
# ---------------------------------------------------------------------------

_PHASE_STRATEGIES: Dict[str, List[str]] = {
    "診断遅延回復期": [
        "受診控え層の再受診促進キャンペーン（コロナ禍等で控えた層を優先）",
        "検診バックログ解消プログラム（集中検診・夜間検診の実施）",
        "精密検査アクセス改善（予約集中の分散・搬送体制強化）",
        "かかりつけ医経由の検診勧奨・コーディネーション強化",
    ],
    "リスク上昇期": [
        "早期検診率向上に向けた啓発・勧奨キャンペーン強化",
        "ハイリスク層（高齢者・既往歴あり等）への積極的介入プログラム",
        "地域検診機会の拡大（アウトリーチ型・移動検診車など）",
        "1次・2次予防の連携体制強化",
    ],
    "安定期": [
        "現行施策の品質維持・継続的モニタリング強化",
        "省コスト化・効率化による持続可能な施策運営",
        "健診未受診層・若年層の掘り起こし施策",
        "他疾患・他地域との比較評価の実施",
    ],
    "データ不足": [
        "年次データ収集体制の整備と継続モニタリングの実施",
        "トレンド把握のための複数年データ取得",
    ],
}


def _detect_year_pattern(by_year_total: List[Dict[str, Any]]) -> Dict[str, Any]:
    """件数系列から年次パターンを検出する。

    入力: [{"year": int, "value": float}, ...]  (年順ソート済みでも可)

    Returns dict:
        pattern_type: "急減回復" | "連続増加" | "横ばい" | "なし"
        drop_year:    int | None   — 最大急減年
        drop_rate:    float | None — 最大急減率 (% 負値)
        recovery_year: int | None  — 急減後の回復開始年
        peak_year:    int | None   — データ内最大値の年
        trend_slope_sign: "増加" | "減少" | "横ばい"
        flat_years:   List[int]   — 横ばい判定年一覧
        recent_increase_years: int — 直近連続増加年数
        summary_text: str          — 短いサマリ
    """
    out: Dict[str, Any] = {
        "pattern_type": "なし",
        "drop_year": None,
        "drop_rate": None,
        "recovery_year": None,
        "peak_year": None,
        "trend_slope_sign": "横ばい",
        "flat_years": [],
        "recent_increase_years": 0,
        "summary_text": "パターン不明",
    }

    if len(by_year_total) < 2:
        out["summary_text"] = "データが2年未満のためパターン検出不能"
        return out

    pts = sorted(by_year_total, key=lambda x: x["year"])
    years = [p["year"] for p in pts]
    values = [float(p["value"]) for p in pts]
    n = len(pts)

    # 前年比変化率リスト (index 0 は None)
    changes: List[Optional[float]] = [None]
    for i in range(1, n):
        if values[i - 1] != 0:
            changes.append(
                round((values[i] - values[i - 1]) / abs(values[i - 1]) * 100, 1)
            )
        else:
            changes.append(None)

    # ピーク年
    peak_idx = values.index(max(values))
    out["peak_year"] = years[peak_idx]

    DROP_THRESH = -15.0
    RECOVERY_THRESH = 10.0
    CONSEC_MIN = 3
    CV_FLAT_THRESH = 5.0

    # --- 急減検出 (前年比 <= DROP_THRESH) ---
    drop_idx: Optional[int] = None
    drop_rate_val: Optional[float] = None
    for i in range(1, n):
        c = changes[i]
        if c is not None and c <= DROP_THRESH:
            if drop_rate_val is None or c < drop_rate_val:
                drop_idx = i
                drop_rate_val = c

    if drop_idx is not None:
        out["drop_year"] = years[drop_idx]
        out["drop_rate"] = drop_rate_val
        # 急減後の回復チェック
        for i in range(drop_idx + 1, n):
            c = changes[i]
            if c is not None and c >= RECOVERY_THRESH:
                out["recovery_year"] = years[i]
                out["pattern_type"] = "急減回復"
                break

    # --- 直近連続増加年数 ---
    recent_consec = 0
    for i in range(n - 1, 0, -1):
        c = changes[i]
        if c is not None and c > 0:
            recent_consec += 1
        else:
            break
    out["recent_increase_years"] = recent_consec

    # --- 連続増加パターン (急減回復でなく、直近 CONSEC_MIN 年以上連続増加) ---
    if out["pattern_type"] == "なし" and recent_consec >= CONSEC_MIN:
        out["pattern_type"] = "連続増加"

    # --- 横ばいパターン (CV < CV_FLAT_THRESH%) ---
    if out["pattern_type"] == "なし":
        mean_v = sum(values) / n
        if mean_v != 0:
            cv = (sum((v - mean_v) ** 2 for v in values) / n) ** 0.5 / abs(mean_v) * 100
            if cv < CV_FLAT_THRESH:
                out["pattern_type"] = "横ばい"
                out["flat_years"] = years

    # --- 全体トレンド傾き符号 ---
    half = max(n // 2, 1)
    first_mean = sum(values[:half]) / half
    second_mean = sum(values[half:]) / max(n - half, 1)
    if second_mean > first_mean * 1.05:
        out["trend_slope_sign"] = "増加"
    elif second_mean < first_mean * 0.95:
        out["trend_slope_sign"] = "減少"
    else:
        out["trend_slope_sign"] = "横ばい"

    # --- サマリテキスト ---
    texts: List[str] = []
    if out["drop_year"]:
        texts.append(f"{out['drop_year']}年に急減({out['drop_rate']:.1f}%)")
    if out["recovery_year"]:
        texts.append(f"{out['recovery_year']}年から回復")
    if out["pattern_type"] == "連続増加":
        texts.append(f"直近{recent_consec}年連続増加")
    if out["pattern_type"] == "横ばい":
        texts.append("全期間横ばい")
    texts.append(f"全体トレンド:{out['trend_slope_sign']}")
    out["summary_text"] = "  /  ".join(texts)

    return out


def _determine_medical_phase(pattern: Dict[str, Any]) -> str:
    """年次パターン → 医療フェーズ名を返す。

    Returns: "診断遅延回復期" | "リスク上昇期" | "安定期" | "データ不足"
    """
    pt = pattern.get("pattern_type", "なし")
    if pt == "急減回復":
        return "診断遅延回復期"
    if pt == "連続増加":
        return "リスク上昇期"
    if pt == "横ばい":
        return "安定期"
    # pattern_type が "なし": 傾き符号で補助判定
    slope = pattern.get("trend_slope_sign", "横ばい")
    if slope == "増加":
        return "リスク上昇期"
    if slope == "横ばい":
        return "安定期"
    return "データ不足"


def _build_trend_facts(
    df: pd.DataFrame,
    value_col: str,
    axes: Dict[str, str],
    groupby_cols: List[str],
    *,
    metric_type: Optional[str] = None,
) -> Dict[str, Any]:
    """trend_summary / strategy が共有する trend facts を組み立てる。

    §AGG-UNIT: rate/ASR 指標の場合は .mean() を使い、count の場合は .sum() を使う。
    率の合計は統計的に無意味であり、混入検知の原因になるため厳格に分離する。

    Returns dict with keys:
        by_year_total, top_regions_latest_year, latest_year, metric_label, notes
    """
    # metric_type 未指定なら value_col から推定
    if metric_type is None:
        metric_type = _classify_metric_type(value_col) if value_col else "count"
    _is_rate = _metric_is_rate_or_asr(metric_type)

    facts: Dict[str, Any] = {
        "by_year_total": [],
        "top_regions_latest_year": [],
        "latest_year": None,
        "metric_label": value_col or "",
        "metric_type": metric_type,
        "notes": [],
    }
    if not value_col or value_col not in df.columns:
        facts["notes"].append("指標列なし")
        return facts

    year_col = axes.get("year")
    pref_col = axes.get("prefecture")

    # §PREF-FALLBACK: axes に pref/year がなくても df 列から直接検出を試みる
    if not pref_col or pref_col not in df.columns:
        _fb_amap = _normalize_columns(df)
        _fb_pref = _fb_amap.get("region")
        if _fb_pref and _fb_pref in df.columns:
            pref_col = _fb_pref
    if not year_col or year_col not in df.columns:
        _fb_amap2 = _normalize_columns(df)
        _fb_year = _fb_amap2.get("year")
        if _fb_year and _fb_year in df.columns:
            year_col = _fb_year

    # §AGG-UNIT: 集計関数を指標タイプで統一決定
    def _agg_fn(series: "pd.Series") -> float:
        """rate/ASR → mean, count → sum。比較レイヤ全体で同一関数を使う。"""
        if _is_rate:
            return series.mean()
        return series.sum(min_count=1)

    # --- 年別集計 (§AGG-UNIT 対応) ---
    if year_col and year_col in df.columns:
        try:
            yr_agg = (
                df.groupby(year_col)[value_col]
                .agg(_agg_fn)
                .sort_index()
            )
            for y, v in yr_agg.items():
                if pd.notna(v):
                    yr_int = int(float(y)) if isinstance(y, (int, float, str)) else y
                    facts["by_year_total"].append({
                        "year": yr_int,
                        "value": _smart_round(v, value_col, metric_type=metric_type),
                    })
            if len(yr_agg) > 0:
                facts["latest_year"] = int(
                    float(pd.to_numeric(yr_agg.index, errors="coerce").max())
                )
        except Exception:
            facts["notes"].append("年別集計の算出に失敗")

    # --- 最新年TOP5 地域 (§AGG-UNIT 対応) ---
    cat_col = None
    if pref_col and pref_col in df.columns:
        cat_col = pref_col
    elif groupby_cols:
        for gc in groupby_cols:
            if gc in df.columns and gc != year_col:
                cat_col = gc
                break

    if cat_col and facts["latest_year"] is not None:
        try:
            latest = facts["latest_year"]
            df_l = df[pd.to_numeric(df[year_col], errors="coerce") == latest]
            if df_l.empty:
                df_l = df
            top_cats = (
                df_l.groupby(cat_col, dropna=True)[value_col]
                .agg(_agg_fn)
                .sort_values(ascending=False)
                .head(5)
            )
            is_code = (
                cat_col == pref_col
                and _is_numeric_pref_code_col(df[cat_col])
            )
            for cv, mv in top_cats.items():
                label = _pref_label_from_code(str(cv)) if is_code else str(cv)
                facts["top_regions_latest_year"].append({
                    "label": label,
                    "value": _smart_round(mv, value_col, metric_type=metric_type),
                })
        except Exception:
            facts["notes"].append("TOP地域の算出に失敗")
    elif cat_col and year_col not in df.columns:
        # 年列なし — 全体でTOP
        try:
            top_cats = (
                df.groupby(cat_col, dropna=True)[value_col]
                .agg(_agg_fn)
                .sort_values(ascending=False)
                .head(5)
            )
            is_code = (
                cat_col == pref_col
                and _is_numeric_pref_code_col(df[cat_col])
            )
            for cv, mv in top_cats.items():
                label = _pref_label_from_code(str(cv)) if is_code else str(cv)
                facts["top_regions_latest_year"].append({
                    "label": label,
                    "value": _smart_round(mv, value_col, metric_type=metric_type),
                })
        except Exception:
            pass

    return facts


def _build_segment_facts(
    df: pd.DataFrame,
    value_col: str,
    axes: Dict[str, str],
    groupby_cols: List[str],
    *,
    metric_type: Optional[str] = None,
) -> Dict[str, Any]:
    """persona_segment / strategy が共有する segment facts を組み立てる。

    metric_type に応じた segment ラベル:
      - count → 高需要 / 中需要 / 低需要
      - rate / asr → 高リスク / 中リスク / 低リスク

    Returns dict with keys:
        latest_year, metric_label, metric_type, segments (list of 3 groups)
    """
    # metric_type が未指定の場合は value_col から推定
    if metric_type is None:
        metric_type = _classify_metric_type(value_col) if value_col else "count"

    facts: Dict[str, Any] = {
        "latest_year": None,
        "metric_label": value_col or "",
        "metric_type": metric_type,
        "segment_axis": "",   # §SEGAP: セグメント分割に使った軸列名
        "segments": [],
        "notes": [],
    }
    if not value_col or value_col not in df.columns:
        facts["notes"].append("指標列なし")
        return facts

    year_col = axes.get("year")
    pref_col = axes.get("prefecture")

    # §SEG-KEY: seg_col 決定ロジック強化
    #   pref_col が存在しても 全NaN / nunique<3 ならフォールバック
    def _is_valid_seg_col(col: str) -> bool:
        """seg_col として有効か: 列が存在し、3以上のカテゴリがある。"""
        if col not in df.columns:
            return False
        _n = int(df[col].dropna().nunique())
        return _n >= 3

    seg_col = None
    # ① axes["prefecture"] を最優先
    if pref_col and _is_valid_seg_col(pref_col):
        seg_col = pref_col
    # ② 列名は存在するが有効カテゴリ不足 → _normalize_columns でリマップ試行
    elif pref_col and pref_col in df.columns:
        # pref列は存在するが全NaNか低nunique → 同等列を探す
        _remap = _normalize_columns(df)
        _remap_pref = _remap.get("region")
        if _remap_pref and _remap_pref != pref_col and _is_valid_seg_col(_remap_pref):
            seg_col = _remap_pref
            facts["notes"].append(
                f"§SEG-KEY: axes[prefecture]='{pref_col}' は有効カテゴリ不足のため "
                f"'{_remap_pref}' にフォールバック"
            )
    # ③ groupby_cols から探す
    if not seg_col and groupby_cols:
        for gc in groupby_cols:
            if gc != year_col and _is_valid_seg_col(gc):
                seg_col = gc
                break
    # ④ カテゴリ列(object) から探す
    if not seg_col:
        _obj_cols = df.select_dtypes(include="object").columns.tolist()
        for _oc in _obj_cols:
            if _oc != year_col and _is_valid_seg_col(_oc):
                seg_col = _oc
                break
        # 全滅 → 旧互換: 最初のobject列
        if not seg_col and _obj_cols:
            seg_col = _obj_cols[0]

    if not seg_col or seg_col not in df.columns:
        facts["notes"].append("カテゴリ列なし")
        return facts

    # §SEGAP: セグメント軸を記録
    facts["segment_axis"] = seg_col

    # 最新年
    latest_year = None
    if year_col and year_col in df.columns:
        try:
            latest_year = int(
                pd.to_numeric(df[year_col], errors="coerce").dropna().max()
            )
            df_latest = df[
                pd.to_numeric(df[year_col], errors="coerce") == latest_year
            ]
        except Exception:
            df_latest = df
    else:
        df_latest = df
    if df_latest.empty:
        df_latest = df
    facts["latest_year"] = latest_year

    # §SEG-Z: rate/ASR 判定
    _sf_is_rate = _metric_is_rate_or_asr(metric_type)

    # カテゴリ別metric集計
    # §SEG-Z: rate/ASR → .mean() (率の合計は無意味, NaN-only → NaN), count → .sum(min_count=1)
    if _sf_is_rate:
        cat_metric = (
            df_latest.groupby(seg_col, dropna=True)[value_col]
            .mean()
            .dropna()
            .sort_values(ascending=False)
        )
    else:
        cat_metric = (
            df_latest.groupby(seg_col, dropna=True)[value_col]
            .sum(min_count=1)
            .dropna()
            .sort_values(ascending=False)
        )
    if len(cat_metric) < 3:
        facts["notes"].append(f"カテゴリ数({len(cat_metric)})が不足")
        return facts

    is_pref_code = (
        seg_col == pref_col and _is_numeric_pref_code_col(df[seg_col])
    )

    # 3分位
    n = len(cat_metric)
    top_n = max(1, n // 3)
    bottom_n = max(1, n // 3)
    top_cats = cat_metric.head(top_n)
    bottom_cats = cat_metric.tail(bottom_n)
    mid_cats = cat_metric.iloc[top_n:n - bottom_n]
    overall_mean = float(cat_metric.mean())

    # 年次変化
    first_year = None
    cat_change: Dict[str, float] = {}
    if year_col and year_col in df.columns and latest_year:
        try:
            first_year = int(
                pd.to_numeric(df[year_col], errors="coerce").dropna().min()
            )
            if first_year != latest_year:
                df_first = df[
                    pd.to_numeric(df[year_col], errors="coerce") == first_year
                ]
                # §SEG-Z: rate/ASR → .mean(), count → .sum()
                if _sf_is_rate:
                    first_metric = df_first.groupby(seg_col, dropna=True)[value_col].mean()
                else:
                    first_metric = df_first.groupby(seg_col, dropna=True)[value_col].sum(min_count=1)
                for cv in cat_metric.index:
                    _fv_raw = first_metric.get(cv)
                    if _fv_raw is None or pd.isna(_fv_raw):
                        continue  # §SEG-Z: NaN はスキップ
                    fv = float(_fv_raw)
                    lv = float(cat_metric[cv])
                    if fv > 0:
                        cat_change[cv] = round((lv - fv) / fv * 100, 1)
        except Exception:
            pass

    def _build_group(name: str, group: "pd.Series") -> Dict[str, Any]:
        # §SEG-Z: NaN 除外して平均計算
        _valid = group.dropna()
        seg_mean = float(_valid.mean()) if len(_valid) > 0 else float('nan')
        diff_pct = (
            round((seg_mean - overall_mean) / overall_mean * 100, 1)
            if overall_mean != 0 and not pd.isna(seg_mean) else 0
        )
        examples = []
        for cv, mv in list(group.items())[:3]:
            if pd.isna(mv):
                continue  # §SEG-Z: NaN スキップ
            label = _pref_label_from_code(str(cv)) if is_pref_code else str(cv)
            ex: Dict[str, Any] = {"label": label, "value": _smart_round(mv, value_col, metric_type=metric_type)}
            if cv in cat_change:
                ex["change_pct"] = cat_change[cv]
            examples.append(ex)
        grp: Dict[str, Any] = {
            "segment": name,
            "count": len(_valid),
            "mean_value": _smart_round(seg_mean, value_col, metric_type=metric_type),
            "diff_from_overall_pct": diff_pct,
            "pref_examples": examples,
        }
        if first_year and latest_year and first_year != latest_year:
            changes = [cat_change[cv] for cv in group.index if cv in cat_change]
            if changes:
                grp["trend_period"] = f"{first_year}→{latest_year}"
                grp["avg_change_pct"] = round(sum(changes) / len(changes), 1)
        return grp

    # セグメントラベル（固定33%表記 — 実計算値は内部保持のみ）
    _seg_top_label = "上位群（上位33%）"
    _seg_mid_label = "中位群（中央値帯）"
    _seg_bot_label = "下位群（下位33%）"

    facts["segments"] = [
        _build_group(_seg_top_label, top_cats),
        _build_group(_seg_mid_label, mid_cats),
        _build_group(_seg_bot_label, bottom_cats),
    ]
    return facts


def _facts_is_sufficient(
    facts: Dict[str, Any],
    *,
    scope: str = "regional",
) -> Tuple[bool, List[str]]:
    """trend_facts + segment_facts がstrategy提案に十分かを判定する。

    scope="national" の場合はセグメント3群要件を免除する。

    Returns:
        (ok, reasons)  ok=True なら提案可能、False なら reasons に不足理由
    """
    reasons: List[str] = []
    tf = facts.get("trend", {})
    sf = facts.get("segment", {})

    # trend 側チェック
    byt = tf.get("by_year_total", [])
    if len(byt) < 2:
        reasons.append("年次推移データが2年分以上必要です（現在 {}年分）".format(len(byt)))
    if not tf.get("latest_year"):
        reasons.append("最新年が特定できていません")
    if not tf.get("top_regions_latest_year"):
        reasons.append("最新年の上位地域/カテゴリが取得できていません")

    # segment 側チェック — national ではセグメント3群を要求しない
    if scope != "national":
        segs = sf.get("segments", [])
        if len(segs) < 3:
            reasons.append("セグメントが3群（上位/中位/下位）必要です（現在 {}群）".format(len(segs)))
        else:
            for sg in segs:
                if not sg.get("pref_examples"):
                    reasons.append(f"セグメント「{sg.get('segment','')}」の代表例が不足")
                    break

    ok = len(reasons) == 0
    return ok, reasons


def _build_strategy_insufficient_response(
    reasons: List[str],
    guide: Optional[Dict[str, Any]] = None,
    *,
    insuf_header: str = "不足しているデータ",
) -> str:
    """facts不足時の固定文言レスポンスを生成する。

    guide が渡された場合は構造化された不足ガイドを含む。
    insuf_header: §MISS-CLS 3パターン分類済みヘッダ (デフォルト=旧来)
    """
    lines = [
        "## ⚠️ 戦略提案に必要な根拠データが不足しています\n",
        "以下の点が不足しているため、信頼性の高い施策を提案できません：\n",
    ]
    for r in reasons:
        lines.append(f"- {r}")

    # --- 構造化ガイドがある場合はリッチ表示 ---
    if guide and guide.get("missing_data"):
        lines.append(f"\n### 📋 {insuf_header}\n")
        for m in guide["missing_data"]:
            lines.append(f"- **{m}**")

        if guide.get("reasons"):
            lines.append("\n### ❓ なぜ必要か\n")
            for i, r in enumerate(guide["reasons"]):
                lines.append(f"{i + 1}. {r}")

        if guide.get("how_to_add"):
            lines.append("\n### 📥 追加方法\n")
            for i, h in enumerate(guide["how_to_add"]):
                lines.append(f"{i + 1}. {h}")

        if guide.get("recommended_sources"):
            lines.append("\n### 🔗 推奨データソース\n")
            for src in guide["recommended_sources"]:
                name = src.get("name", "")
                url = src.get("url", "")
                desc = src.get("description", "")
                if url:
                    lines.append(f"- [{name}]({url}) — {desc}")
                else:
                    lines.append(f"- **{name}** — {desc}")

        if guide.get("alternatives"):
            lines.append("\n### 🔄 現在のデータでできる代替分析\n")
            for alt in guide["alternatives"]:
                lines.append(f"- {alt}")

    else:
        # フォールバック: 旧来の質問ベースガイド
        lines.append("\n### 💡 不足を補うためのご確認事項\n")
        questions = []
        for r in reasons:
            if "年次推移" in r:
                questions.append(
                    "データに年次列（年/year/診断年など）は含まれていますか？"
                    " 複数年のデータをアップロードしてください。"
                )
            elif "最新年" in r:
                questions.append(
                    "データの対象期間を確認してください。"
                    "年列が正しく認識されていない可能性があります。"
                )
            elif "上位地域" in r or "上位カテゴリ" in r:
                questions.append(
                    "都道府県や地域のカテゴリ列がデータに含まれていますか？"
                )
            elif "セグメント" in r and "3群" in r:
                questions.append(
                    "カテゴリ（都道府県等）が3件以上あるデータを"
                    "アップロードしてください。"
                )
            elif "代表例" in r:
                questions.append(
                    "各セグメントに属する具体的な地域/カテゴリが"
                    "特定できませんでした。データ構造を確認してください。"
                )
        seen: Set[str] = set()
        for q in questions[:3]:
            if q not in seen:
                lines.append(f"1. {q}")
                seen.add(q)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 地理的カバレッジ判定用定数
# ---------------------------------------------------------------------------

# 日本の47都道府県（末尾の「都」「道」「府」「県」なしの表記で統一）
_JAPAN_47_PREFS: Set[str] = {
    "北海道",
    "青森", "岩手", "宮城", "秋田", "山形", "福島",
    "茨城", "栃木", "群馬", "埼玉", "千葉", "東京", "神奈川",
    "新潟", "富山", "石川", "福井", "山梨", "長野", "岐阜", "静岡", "愛知",
    "三重", "滋賀", "京都", "大阪", "兵庫", "奈良", "和歌山",
    "鳥取", "島根", "岡山", "広島", "山口",
    "徳島", "香川", "愛媛", "高知",
    "福岡", "佐賀", "長崎", "熊本", "大分", "宮崎", "鹿児島", "沖縄",
}

# 8地方ブロック
_JAPAN_REGIONS: Dict[str, Set[str]] = {
    "北海道": {"北海道"},
    "東北": {"青森", "岩手", "宮城", "秋田", "山形", "福島"},
    "関東": {"茨城", "栃木", "群馬", "埼玉", "千葉", "東京", "神奈川"},
    "中部": {"新潟", "富山", "石川", "福井", "山梨", "長野", "岐阜", "静岡", "愛知"},
    "近畿": {"三重", "滋賀", "京都", "大阪", "兵庫", "奈良", "和歌山"},
    "中国": {"鳥取", "島根", "岡山", "広島", "山口"},
    "四国": {"徳島", "香川", "愛媛", "高知"},
    "九州・沖縄": {"福岡", "佐賀", "長崎", "熊本", "大分", "宮崎", "鹿児島", "沖縄"},
}


def _detect_coverage(
    df: pd.DataFrame,
    region_col: str,
) -> Dict[str, Any]:
    """
    region列のユニーク値から地理的カバレッジを判定する。

    Returns
    -------
    dictに key / label / regions / nを包む。
    key: "national" | 地方名(話隣買等) | "partial" | "unknown"
    """
    def _norm_pref(s: str) -> str:
        """都道府県名の末尾「都」「道」「府」「県」を除去して正規化"""
        return re.sub(r"[都道府県]$", "", str(s).strip())

    raw_vals: List[str] = [
        v for v in df[region_col].dropna().astype(str).unique().tolist()
        if not _AGGREGATE_REGION_RE.match(str(v).strip())
    ]
    if not raw_vals:
        return {"key": "unknown", "label": "不明", "regions": [], "n": 0}

    normalized: Set[str] = {_norm_pref(v) for v in raw_vals}
    n = len(normalized)
    matched_47: Set[str] = normalized & _JAPAN_47_PREFS

    # 全国判定（表記揺れを考慮して >=44 で全国とみなす）
    if len(matched_47) >= 44:
        return {
            "key": "national",
            "label": "全国（47都道府県）",
            "regions": sorted(raw_vals),
            "n": n,
        }

    # 地方ブロック判定: 該当地方の県が完全に包含されるか，または8割以上常馫
    best_region: Optional[str] = None
    best_overlap: int = 0
    for region_name, region_prefs in _JAPAN_REGIONS.items():
        overlap = len(matched_47 & region_prefs)
        if overlap > best_overlap:
            best_overlap = overlap
            best_region = region_name
    if best_region and best_overlap > 0:
        region_prefs_set = _JAPAN_REGIONS[best_region]
        # データが完全にその地方のみに包まれる場合
        if matched_47 <= region_prefs_set:
            return {
                "key": best_region,
                "label": f"{best_region}(該当{best_overlap}県府道)",
                "regions": sorted(raw_vals),
                "n": n,
            }
        # 複数地方にまたがる場合
        matched_blocks = [nm for nm, ps in _JAPAN_REGIONS.items() if matched_47 & ps]
        label = f"部分データ（{n}地域: {', '.join(matched_blocks)}を持つ）"
        return {
            "key": "partial",
            "label": label,
            "regions": sorted(raw_vals),
            "n": n,
        }

    return {
        "key": "partial",
        "label": f"部分データ（{n}地域）",
        "regions": sorted(raw_vals),
        "n": n,
    }


# 全年齢列から除外すべきキーワード（男女別・部位別・率・調整・単位換算の列を避ける）
_ZENNENREI_EXCLUDE_KW = [
    "男", "女", "male", "female",
    "部位", "site",
    "コード", "code",
    "率", "rate",
    "調整", "asr",
    "10万", "人口",        # 人口10万対 など単位換算列
    "per ", "per_",       # per 100,000 など英語表記
    "×", "*",             # ×100 などスケール注記
]

# 全年齢列のメディアン値がこの閾値を超えたらその列は「単位換算列」とみなして除外
# （都道府県別罹患数は数千〜数十万; 100万超は桁異常）
_ZENNENREI_MEDIAN_MAX = 500_000

# ---------------------------------------------------------------------------
# 列特定ヘルパー: 軸名 / 指標名 → 実際の列名を返す
# ---------------------------------------------------------------------------

# 指標列から除外すべき「IDっぽい」キーワード（コード・番号・id 等）
_ID_LIKE_KEYWORDS_JP  = ["コード", "番号", "インデックス", "識別"]
_ID_LIKE_KEYWORDS_ASCII = ["code", "cd", "id", "no", "key", "index"]
# ↑ 英字は単語境界チェック付きで使う（"incidence" の "id" 誤検出を防ぐ）


def _is_id_like_column(col_name: str) -> bool:
    """
    列名が ID / コード系かどうかを判定する。ランキング指標として使うべきでないもの。

    日本語キーワード: 部分文字列マッチ
    英字キーワード: 単語境界付きマッチ（"id" が "incidence" 内で誤検出されない）
    """
    col_l = str(col_name).lower()
    # 日本語はそのまま部分文字列マッチ
    for kw in _ID_LIKE_KEYWORDS_JP:
        if kw in col_name:        # 元の大文字小文字で検索
            return True
    # 英字は単語境界（英字以外に挟まれるか、先頭/末尾）で検索
    for kw in _ID_LIKE_KEYWORDS_ASCII:
        if re.search(r"(?<![a-z])" + re.escape(kw) + r"(?![a-z])", col_l):
            return True
    return False


def _find_axis_column(
    df: pd.DataFrame,
    axis_name: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    _AXIS_KEYWORDS[axis_name] にマッチする実列名を1つ返す。

    優先順:
      1. 列名がマッチ かつ 文字列/カテゴリ型  ← 最優先（都道府県名 etc.）
      2. 列名がマッチ かつ 数値型             ← 次優先（都道府県コード等）
      3. col_mapping 逆引き（文字列型优先）
    """
    keywords = _AXIS_KEYWORDS.get(axis_name, [])
    if not keywords:
        return None

    str_candidates: List[str] = []   # 文字列/カテゴリ型
    num_candidates: List[str] = []   # 数値型（コード等）

    for col in df.columns:
        col_l = str(col).lower()
        if not any(kw in col_l for kw in keywords):
            continue
        dtype = df[col].dtype
        if dtype == object or pd.api.types.is_categorical_dtype(df[col]):
            str_candidates.append(str(col))
        else:
            num_candidates.append(str(col))

    if str_candidates:
        return str_candidates[0]
    if num_candidates:
        return num_candidates[0]

    # col_mapping 逆引き（意味付き英語名からマッチ）
    if meta and meta.get("col_mapping"):
        for orig, mapped in meta["col_mapping"].items():
            if not any(kw in str(mapped).lower() for kw in keywords):
                continue
            # 同名列 or 元列名含む列を探す（文字列型優先）
            str_rt: List[str] = []
            num_rt: List[str] = []
            for real_col in df.columns:
                if orig in str(real_col) or str(real_col) == orig:
                    if df[real_col].dtype == object or pd.api.types.is_categorical_dtype(df[real_col]):
                        str_rt.append(str(real_col))
                    else:
                        num_rt.append(str(real_col))
            if str_rt:
                return str_rt[0]
            if num_rt:
                return num_rt[0]
    return None


def _find_metric_column(
    df: pd.DataFrame,
    metric_name: str,
    meta: Optional[Dict[str, Any]] = None,
    exclude_cols: Optional[List[str]] = None,
) -> Optional[str]:
    """
    _METRIC_KEYWORDS[metric_name] にマッチする**数値列**名を1つ返す。

    除外ルール（ランキング誤用防止）:
      - 数値型ではない列は対象外
      - 「コード・id・番号・key」系の列名は除外  ← IDを指標に使わない
      - exclude_cols に含まれる列は除外         ← axis列と重複防止
    """
    keywords = _METRIC_KEYWORDS.get(metric_name, [])
    if not keywords:
        return None
    num_cols = set(df.select_dtypes(include="number").columns.tolist())
    excl = set(exclude_cols or [])

    # 実列名から検索（数値列 かつ ID系でない かつ 除外リスト外）
    for col in df.columns:
        if col not in num_cols:
            continue
        if col in excl:
            continue
        if _is_id_like_column(str(col)):
            continue
        col_l = str(col).lower()
        if any(kw in col_l for kw in keywords):
            return str(col)

    # col_mapping 逆引き
    if meta and meta.get("col_mapping"):
        for orig, mapped in meta["col_mapping"].items():
            if not any(kw in str(mapped).lower() for kw in keywords):
                continue
            # ID系の意味付き名も除外
            if _is_id_like_column(str(mapped)):
                continue
            for real_col in df.columns:
                if real_col not in num_cols or real_col in excl:
                    continue
                if _is_id_like_column(str(real_col)):
                    continue
                if orig in str(real_col) or str(real_col) == orig:
                    return str(real_col)
    return None


def _find_best_metric_column(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
    exclude_cols: Optional[List[str]] = None,
) -> Optional[str]:
    """
    asr → rate → count → population の優先順で最初に見つかった指標列を返す。
    exclude_cols（axis列 等）と同一の列はスキップする。
    見つからなければ None（ランキング計算不能）。
    """
    for metric_name in ("asr", "rate", "count", "population"):
        col = _find_metric_column(df, metric_name, meta, exclude_cols=exclude_cols)
        if col is not None:
            return col
    return None


def _normalize_col(c: Any) -> str:
    """列名を正規化する（全角スペース除去・トリム・小文字化）。"""
    return str(c).strip().replace("\u3000", "").replace(" ", "").lower()


def _is_zennen_col(c: Any) -> bool:
    """列名（正規化後）が全年齢系列かどうかを判定する。"""
    n = _normalize_col(c)
    return "全年齢" in n or "allages" in n or n == "total"


def _resolve_metric_duplicate_suffix(df: pd.DataFrame, value_col: str) -> str:
    """結合時サフィックス(_x/_y)列を、可能なら元列へ寄せる。"""
    if not value_col or value_col not in df.columns:
        return value_col
    m = re.match(r"^(.*?)(_x|_y)$", str(value_col).strip(), re.IGNORECASE)
    if not m:
        return value_col
    base = m.group(1)
    if base not in df.columns:
        return value_col

    try:
        v_sfx = pd.to_numeric(df[value_col], errors="coerce")
        v_base = pd.to_numeric(df[base], errors="coerce")
        nn_sfx = float(v_sfx.notna().mean())
        nn_base = float(v_base.notna().mean())
        med_sfx = float(v_sfx.dropna().median()) if v_sfx.notna().any() else 0.0
        med_base = float(v_base.dropna().median()) if v_base.notna().any() else 0.0

        # 基本方針: 非欠損率が高い方を優先。同率ならサフィックスなし(base)を優先。
        if nn_base > nn_sfx:
            return base
        if nn_base == nn_sfx:
            # 極端なスケール差(100倍等)がある場合も base を優先
            if med_sfx > 0 and med_base > 0:
                ratio = max(med_sfx, med_base) / max(min(med_sfx, med_base), 1e-9)
                if ratio >= 20:
                    return base
            return base
    except Exception:
        return base
    return value_col


def _detect_contiguous_year_columns(df: pd.DataFrame) -> List[Any]:
    """横持ち年次列(2016,2017,...)を検出する。連続4桁年が3本以上の場合のみ返す。"""
    year_pairs: List[Tuple[int, Any]] = []
    for c in df.columns:
        s = str(c).strip()
        if not re.fullmatch(r"\d{4}", s):
            continue
        y = int(s)
        if 1900 <= y <= 2100:
            year_pairs.append((y, c))

    if len(year_pairs) < 3:
        return []

    year_pairs = sorted(year_pairs, key=lambda t: t[0])
    years = [y for y, _ in year_pairs]
    is_contiguous = all((years[i] - years[i - 1]) == 1 for i in range(1, len(years)))
    if not is_contiguous:
        return []
    return [c for _, c in year_pairs]


def _maybe_melt_wide_year_df(
    df: pd.DataFrame,
    axes: Dict[str, str],
    value_col: Any,
    metric_type_hint: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, str], Any, Dict[str, Any]]:
    """横持ち年次列を縦持ち(year/value)へ変換する。必要時のみ適用。"""
    info: Dict[str, Any] = {
        "applied": False,
        "year_cols": [],
        "rows_before": len(df),
        "rows_after": len(df),
    }

    year_cols = _detect_contiguous_year_columns(df)
    if not year_cols:
        return df, axes, value_col, info

    _year_axis = axes.get("year")
    _force_for_wide_metric = value_col in year_cols
    _is_rate_hint = _metric_is_rate_or_asr(metric_type_hint or "")
    should_melt = _force_for_wide_metric or (_is_rate_hint and (not _year_axis or _year_axis not in df.columns))
    if not should_melt:
        return df, axes, value_col, info

    work = df.copy()
    if "value" in work.columns and "value" not in year_cols:
        work = work.rename(columns={"value": "value_orig"})

    id_vars = [c for c in work.columns if c not in year_cols]
    if not id_vars:
        return df, axes, value_col, info

    melted = work.melt(
        id_vars=id_vars,
        value_vars=year_cols,
        var_name="year",
        value_name="value",
    )
    melted["year"] = pd.to_numeric(melted["year"], errors="coerce")
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
    melted = melted[melted["year"].notna()].copy()

    new_axes = dict(axes or {})
    new_axes["year"] = "year"

    info["applied"] = True
    info["year_cols"] = [str(c) for c in year_cols]
    info["rows_after"] = len(melted)
    return melted, new_axes, "value", info


def _display_metric_name(value_col: str) -> str:
    """表示用の指標名を返す（_x/_y の重複サフィックスを除去）。"""
    if not value_col:
        return value_col
    return re.sub(r"(_x|_y)$", "", str(value_col).strip(), flags=re.IGNORECASE)


def _find_wide_metric_columns(
    df: pd.DataFrame,
    exclude_cols: Optional[List[str]] = None,
) -> Optional[str]:
    """
    横持ち（wide-format）データで指標列を検出する。

    優先順:
      1. 全年齢系列（正規化マッチ）が1本以上 → 絞り込んで1本を返す
         ※ 全年齢系列が見つかった場合、年齢帯fallbackは禁止
      2. 全年齢なし → 年齢帯パターン列を合算して "_metric_sum" を返す
      3. いずれも該当しない → None

    列名は strip + 全角スペース除去 + 小文字化で正規化して判定。
    「"全年齢_x "」「"全年齢　"」「"All ages"」「"Total"」などの揺れに対応。

    Parameters
    ----------
    df           : 対象 DataFrame（_metric_sum を追加する場合はインプレース変更）
    exclude_cols : axis列など除外すべき列名のリスト
    """
    excl = set(exclude_cols or [])
    num_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in excl
    ]

    # ---- ヘルパー: median ----
    def _col_median(c: Any) -> float:
        try:
            return float(df[c].dropna().median())
        except Exception:
            return 0.0

    # ---- 1) 全年齢系列を正規化マッチで収集 ----
    zennen_cols = [c for c in num_cols if _is_zennen_col(c)]

    if zennen_cols:
        # ① 列名キーワードで除外（男/女/率/調整/単位換算 等）
        #    除外キーワードも正規化した列名で判定
        filtered = [
            c for c in zennen_cols
            if not any(kw.lower() in _normalize_col(c) for kw in _ZENNENREI_EXCLUDE_KW)
        ]
        if not filtered:
            filtered = zennen_cols  # 除外で空になったら元に戻す

        # ② medianスケールチェック: 中央値が閾値超えの列 = 単位換算列として除外
        scale_ok = [c for c in filtered if _col_median(c) <= _ZENNENREI_MEDIAN_MAX]
        if not scale_ok:
            # 全列が閾値超え → 最小median列をフォールバック採用
            scale_ok = [min(filtered, key=_col_median)]
        filtered = scale_ok

        if len(filtered) == 1:
            chosen = str(filtered[0])
            logger.debug("METRIC_COL (zennen single): %s", chosen)
            return chosen

        # ③ 複数残った場合の優先順:
        # 1) 正規化後が完全に "全年齢" のもの
        # 2) サフィックス(_x/_y)なしの全年齢系列
        # 3) "_total" / "total" / "_計" / "計" を含む
        # 4) "all ages" / "total"
        # 5) 最小median列
        for c in filtered:
            if _normalize_col(c) == "全年齢":
                chosen = str(c)
                logger.debug("METRIC_COL (zennen exact): %s", chosen)
                return chosen
        for c in filtered:
            _nc = _normalize_col(c)
            if "全年齢" in _nc and not (_nc.endswith("_x") or _nc.endswith("_y")):
                chosen = str(c)
                logger.debug("METRIC_COL (zennen plain priority): %s", chosen)
                return chosen
        for priority_kw in ["_total", "total", "_計", "計"]:
            for c in filtered:
                if priority_kw in _normalize_col(c):
                    chosen = str(c)
                    logger.debug("METRIC_COL (zennen kw=%s): %s", priority_kw, chosen)
                    return chosen
        for c in filtered:
            if _normalize_col(c) in ("allages", "all ages", "total"):
                chosen = str(c)
                logger.debug("METRIC_COL (zennen allages/total): %s", chosen)
                return chosen
        # 最終フォールバック: 最小median列
        chosen = str(min(filtered, key=_col_median))
        logger.debug("METRIC_COL (zennen min-median fallback): %s", chosen)
        return chosen

    # ---- 2) 全年齢系列なし → 年齢帯パターン列を合算 ----
    wide_cols = [
        col for col in num_cols
        if _WIDE_METRIC_RE.search(str(col)) and not _is_zennen_col(col)
    ]
    if len(wide_cols) >= 2:
        df["_metric_sum"] = df[wide_cols].sum(axis=1)
        logger.debug("METRIC_COL: _metric_sum (age-band fallback, %d cols)", len(wide_cols))
        return "_metric_sum"

    return None


def _find_best_axis_column(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    region → site → age → sex → year の優先順で最初に見つかったカテゴリ軸列を返す。
    文字列/カテゴリ型列を数値型より優先する（_find_axis_column の仕様に従う）。
    """
    for axis_name in ("region", "site", "age", "sex", "year"):
        col = _find_axis_column(df, axis_name, meta)
        if col is not None:
            return col
    return None


def _detect_available_axes(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, bool]:
    """
    DataFrame の列名を検査し、利用可能な分析軸を返す。

    優先順: 実列名 > col_mapping 値 > semantic_context > シート名（auxiliary）
    「列があるなら True」が大原則。
    semantic_context / シート名は列名が曖昧な場合の補助のみ。
    """
    cols_lower = [str(c).lower() for c in df.columns]
    # col_mapping の値（意味付き英語名）も一次ソースに加える
    mapped_lower: List[str] = []
    if meta and meta.get("col_mapping"):
        mapped_lower = [str(v).lower() for v in meta["col_mapping"].values()]

    # auxiliary: semantic_context キーワード + merged_from シート名
    aux_hints: List[str] = []
    if meta:
        sc = meta.get("semantic_context", {}) or {}
        for key in ("subject", "region", "period", "population", "notes"):
            val = sc.get(key, "")
            if val and val != "不明":
                aux_hints.append(str(val).lower())
        for m_kw in sc.get("metrics", []):
            aux_hints.append(str(m_kw).lower())
        for sname in (meta.get("merged_from") or []):
            aux_hints.append(str(sname).lower())

    primary = cols_lower + mapped_lower
    result: Dict[str, bool] = {}
    for axis, keywords in _AXIS_KEYWORDS.items():
        # 列名 / col_mapping が最優先
        found = any(kw in col for kw in keywords for col in primary)
        # 補助ソースでのみ True にするのは列名検出が外れた場合
        if not found:
            found = any(kw in hint for kw in keywords for hint in aux_hints)
        result[axis] = found
    return result


def _detect_available_metrics(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, bool]:
    """
    DataFrame の数値列名を検査し、利用可能な指標を返す。
    シート名（number/rate/pop/asr 等）と semantic_context.metrics も補助として使う。
    """
    num_cols_lower = [str(c).lower() for c in
                      df.select_dtypes(include="number").columns]
    # 全列名も対象（指標ヒントは数値列だけでなく列名全体に現れることがある）
    all_cols_lower = [str(c).lower() for c in df.columns]
    mapped_lower: List[str] = []
    if meta and meta.get("col_mapping"):
        mapped_lower = [str(v).lower() for v in meta["col_mapping"].values()]

    # auxiliary: シート名 + semantic_context.metrics
    aux_hints: List[str] = []
    if meta:
        for sname in (meta.get("merged_from") or []):
            aux_hints.append(str(sname).lower())
        sc = meta.get("semantic_context", {}) or {}
        for m_kw in sc.get("metrics", []):
            aux_hints.append(str(m_kw).lower())

    primary = num_cols_lower + all_cols_lower + mapped_lower
    result: Dict[str, bool] = {}
    for metric, keywords in _METRIC_KEYWORDS.items():
        found = any(kw in col for kw in keywords for col in primary)
        if not found:
            found = any(kw in hint for kw in keywords for hint in aux_hints)
        result[metric] = found
    return result


def _build_availability_block(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """
    利用可能軸/指標と不足データを確定的に列挙するブロック。
    LLMはこのブロックと矛盾する不足指摘をしてはならない。
    """
    axes = _detect_available_axes(df, meta)
    metrics = _detect_available_metrics(df, meta)

    axis_labels = {
        "region": "地域別", "year": "年次別", "sex": "性別",
        "age": "年齢別", "site": "部位別",
    }
    metric_labels = {
        "count": "医療需要量参考指標", "rate": "罹患率指標",
        "population": "人口", "asr": "罹患率指標(年齢調整)",
    }

    avail = [f"{axis_labels[k]}(✓)" for k, v in axes.items() if v]
    missing_axes = [f"{axis_labels[k]}(✗ {k}列なし)" for k, v in axes.items() if not v]
    avail_m = [f"{metric_labels[k]}(✓)" for k, v in metrics.items() if v]
    missing_m = [f"{metric_labels[k]}(✗)" for k, v in metrics.items() if not v]

    parts = [
        "【利用可能軸】 " + (", ".join(avail) if avail else "なし"),
        "【利用可能指標】 " + (", ".join(avail_m) if avail_m else "なし"),
    ]
    if missing_axes or missing_m:
        all_missing = missing_axes + missing_m
        parts.append("【不足データ（列存在チェック済み）】 " + ", ".join(all_missing))
    else:
        parts.append("【不足データ】 なし（主要軸・指標すべて存在）")

    parts.append(
        "※ LLMは上記「利用可能軸」が✓の項目を「不足」と言ってはならない。"
        "「不足データ」は✗の項目のみ列挙すること。"
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 不足データ確定生成（Python 専有・LLM 書き換え禁止）
# ---------------------------------------------------------------------------

_AXIS_MISSING_DETAIL: Dict[str, Tuple[str, str]] = {
    "region": ("地域別",   "地域/都道府県列が見当たらない"),
    "year":   ("年次別",   "年/年度列が見当たらない"),
    "sex":    ("性別",     "sex/性別列が見当たらない"),
    "age":    ("年齢別",   "age/年齢階級列が見当たらない"),
    "site":   ("部位別",   "部位/疾患コード列が見当たらない"),
}
_METRIC_MISSING_DETAIL: Dict[str, Tuple[str, str]] = {
    "count":      ("件数/患者数", "count/件数列が見当たらない"),
    "rate":       ("率",          "rate/率列が見当たらない"),
    "population": ("人口",        "population/人口列が見当たらない"),
    "asr":        ("年齢調整率",  "asr/年齢調整率列が見当たらない"),
}


def _build_missing_data_lines(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """
    available_axes=False の軸のみを列挙した「不足データ」テキストを返す。
    True の軸は絶対に「不足」と書かない（Pythonで確定）。
    kind="text" のデータには呼び出さないこと。
    """
    axes    = _detect_available_axes(df, meta)
    metrics = _detect_available_metrics(df, meta)

    lines: List[str] = []
    for axis, (label, reason) in _AXIS_MISSING_DETAIL.items():
        if not axes.get(axis, True):
            lines.append(f"- {label}（{reason}）")
    for metric, (label, reason) in _METRIC_MISSING_DETAIL.items():
        if not metrics.get(metric, True):
            lines.append(f"- {label}（{reason}）")

    if not lines:
        return "（主要な分析軸・指標はすべて利用可能です）"
    return "\n".join(lines)


# 「■ 注意点/不足データ」セクションを置換するための正規表現
_MISSING_SECTION_RE = re.compile(
    r"(■\s*注意点[/／]不足データ[^\n]*\n)(.*?)(?=\n■|\Z)",
    re.DOTALL,
)


def _inject_missing_section(answer: str, missing_lines: str) -> str:
    """
    LLMの出力の「■ 注意点/不足データ」セクションを
    Pythonが生成した不足リストに差し替える（推測混じり禁止の安全弁）。
    セクションが存在しない場合は末尾に付加する。
    """
    def _replacer(m: re.Match) -> str:
        header = m.group(1)  # 見出し行をそのまま保持
        return header + missing_lines + "\n"

    new_answer, n = _MISSING_SECTION_RE.subn(_replacer, answer)
    if n == 0:
        # セクションが存在しなかった → 末尾に付加
        new_answer = answer.rstrip() + f"\n\n■ 注意点/不足データ\n{missing_lines}"
    return new_answer


def _build_scale_annotation(meta: Optional[Dict[str, Any]]) -> str:
    """metadataからスケール注釈文字列を組み立てる。不明なら「集計スケール不明」を返す。"""
    if not meta:
        return "集計スケール不明"
    parts: List[str] = []
    mapping = [
        ("subject",    "対象"),
        ("region",     "地域"),
        ("period",     "集計期間"),
        ("unit",       "単位"),
        ("population", "集団"),
    ]
    for key, label in mapping:
        val = meta.get(key, "")
        if val and val != "不明":
            parts.append(f"{label}: {val}")
    return " / ".join(parts) if parts else "集計スケール不明"


def _build_numeric_facts(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
    top_n: int = 5,
) -> str:
    """
    Pythonで算出した数値ファクト（ランキング・集計）を文字列化する。
    LLMに渡す際は「この値のみを使うこと」と明示する。

    ★ ランキングは必ず metric列の groupby().sum() で計算する。
    ★ size() / count() をランキングに使うことは禁止。
    ★ metric列を特定できない場合はランキングを生成しない。
    ★ region軸の「全国/計/総数」行はランキング対象外にする。
    ★ year列がある場合は最新年のみでランキングを計算する。
    ★ 最終段階で sanity チェック（値の桁異常）を行う。
    ★ 出力に「採用列/シート/対象年」を明示する。
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        return ""

    scale = _build_scale_annotation(meta)
    unit_str = (
        f"（単位: {meta['unit']}）"
        if meta and meta.get("unit") and meta["unit"] != "不明"
        else ""
    )
    period_str = (
        f"（集計期間: {meta['period']}）"
        if meta and meta.get("period") and meta["period"] != "不明"
        else ""
    )

    parts: List[str] = [
        f"【Python算出数値{unit_str}{period_str} — スケール: {scale}】",
        "※ 以下の数値は実データからPythonが算出した値です。LLMはこのブロックの値のみを使用し、"
        "存在しない数値を絶対に生成しないでください。",
    ]

    # ---- 1) 各数値列の基本統計 ----
    for col in num_cols[:8]:
        series = df[col].dropna()
        if series.empty:
            continue
        n_     = int(series.count())
        total_ = series.sum()
        mean_  = series.mean()
        min_   = series.min()
        max_   = series.max()
        parts.append(
            f"\n▶ 列「{col}」: レコード数={n_:,} / 合計={total_:,.2f} /"
            f" 平均={mean_:,.2f} / 最小={min_:,.2f} / 最大={max_:,.2f}"
        )

    # ---- 2) 意味のあるランキング（groupby + sum） ----
    # axis_col を先に確定してから metric_col を取得（同一列の重複使用を防止）
    axis_col   = _find_best_axis_column(df, meta)

    # ---- [C'] 全年齢列がある場合: _find_wide_metric_columns を最優先（sum(axis=1)禁止） ----
    _has_zennen = any(_is_zennen_col(c) for c in df.columns)
    if _has_zennen:
        metric_col = _find_wide_metric_columns(
            df,
            exclude_cols=[axis_col] if axis_col else None,
        )
        if metric_col is not None and metric_col != "_metric_sum":
            parts.append(
                f"\n📌 全年齢列「{metric_col}」を指標として使用します（1列のみ採用・複数合算禁止）。"
            )
    else:
        metric_col = None

    # 全年齢列がない／特定できない場合のみ通常の metric 検出にフォールバック
    if metric_col is None:
        metric_col = _find_best_metric_column(
            df, meta,
            exclude_cols=[axis_col] if axis_col else None,
        )

    # ---- [D] year フィルタ ----
    _year_col_filt = _find_axis_column(df, "year", meta)
    if _year_col_filt and _year_col_filt != axis_col:
        _latest = df[_year_col_filt].dropna().max()
        df_rank = df[df[_year_col_filt] == _latest].copy()
        try:
            _yr_str = str(int(_latest))
        except Exception:
            _yr_str = str(_latest)
        year_label = f"（{_yr_str}年）"
        parts.append(
            f"\n📅 ランキングは最新年 {_yr_str} 年のデータで計算します（全年度合計を避けるため）。"
        )
    else:
        df_rank = df
        _yr_str = ""
        year_label = ""

    # ---- [C] 横持ち（wide-format）フォールバック（全年齢なし時のみ） ----
    if metric_col is None and not _has_zennen:
        metric_col = _find_wide_metric_columns(
            df_rank,
            exclude_cols=[axis_col] if axis_col else None,
        )
        if metric_col == "_metric_sum":
            parts.append(
                "\n📌 年齢階級列が横持ち形式のため、全年齢帯を合算した"
                " '_metric_sum' 列を指標として使用します。"
            )
        elif metric_col is not None:
            parts.append(
                f"\n📌 横持ち指標として「{metric_col}」列を使用します。"
            )

    # ---- [A] 全国/計/総数 行の除外 ----
    _agg_ref_val: Optional[float] = None  # 全国値を参考として保持
    if axis_col is not None and metric_col is not None:
        _agg_mask = df_rank[axis_col].astype(str).str.strip().apply(
            lambda v: bool(_AGGREGATE_REGION_RE.match(v))
        )
        if _agg_mask.any():
            _agg_rows = df_rank.loc[_agg_mask]
            _agg_ref_val = _agg_rows[metric_col].sum()
            df_rank = df_rank.loc[~_agg_mask].copy()
            parts.append(
                f"\n📌 集計行（全国/計/総数等）をランキング対象から除外しました（参考: 全国値={_agg_ref_val:,.2f}）。"
            )

    # ---- [F] 採用情報 ----
    _sheet_name = ""
    if meta:
        _sheet_name = meta.get("sheet_name", "") or ""
        if not _sheet_name:
            mf = meta.get("merged_from", [])
            if mf:
                _sheet_name = str(mf[0]) if len(mf) == 1 else ", ".join(str(s) for s in mf)
    adoption_parts = []
    if _sheet_name:
        adoption_parts.append(f"シート: {_sheet_name}")
    if metric_col:
        adoption_parts.append(f"metric列: {metric_col}")
    if axis_col:
        adoption_parts.append(f"axis列: {axis_col}")
    if _yr_str:
        adoption_parts.append(f"対象年: {_yr_str}")
    if adoption_parts:
        parts.append(f"\n（使用データ: {' / '.join(adoption_parts)}）")

    # デバッグ: 採用metric列をログに出力
    logger.info("METRIC_COL: %s | AXIS_COL: %s | YEAR: %s", metric_col, axis_col, _yr_str or "—")

    # ---- [G] 地理的カバレッジ検出 ----
    if axis_col is not None and _find_axis_column(df, "region", meta) == axis_col:
        try:
            _coverage = _detect_coverage(df_rank, axis_col)
            cov_label = _coverage["label"]
            cov_regions = _coverage["regions"]
            parts.append(
                f"\n《地理的カバレッジ》このデータの範囲: {cov_label}"
            )
            if _coverage["key"] != "national" and cov_regions:
                display_regions = cov_regions[:30]
                suffix = "…他" if len(cov_regions) > 30 else ""
                parts.append(
                    f"  含まれる地域: {', '.join(display_regions)}{suffix}"
                )
            parts.append(
                "『地理範囲制約』ランキング・比較・提案は必ずこの範囲内のみで実施してください。"
                "データに存在しない地域名を出力してはいけません。"
            )
            if meta is not None:
                meta["coverage"] = _coverage["key"]
                meta["coverage_label"] = cov_label
                meta["coverage_regions"] = cov_regions
        except Exception as _cov_err:
            logger.debug("coverage detection failed: %s", _cov_err)

    if metric_col is None:
        parts.append(
            "\n⚠ 数値指標列（罹患数/率/人口等）を特定できないため、"
            "ランキングを計算できません。データの列名を確認してください。"
        )
    elif axis_col is None:
        parts.append(f"\n【ランキング: {metric_col} 降順（row-level）{year_label}】")
        series = df_rank[metric_col].dropna()
        if not series.empty:
            top_rows = df_rank.nlargest(top_n, metric_col)
            label_cols = df_rank.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()
            if label_cols:
                lbl = label_cols[0]
                rows_t = " / ".join(
                    f"{r[lbl]}: {r[metric_col]:,.2f}"
                    for _, r in top_rows.iterrows()
                )
                parts.append(f"  TOP{top_n}: {rows_t}")
                bot_rows = df_rank.nsmallest(top_n, metric_col)
                rows_b = " / ".join(
                    f"{r[lbl]}: {r[metric_col]:,.2f}"
                    for _, r in bot_rows.iterrows()
                )
                parts.append(f"  BOTTOM{top_n}: {rows_b}")
    else:
        # ---- メイン: groupby(axis_col)[metric_col].sum() ----
        try:
            grouped = (
                df_rank.groupby(axis_col, dropna=True)[metric_col]
                .sum()
                .sort_values(ascending=False)
            )
            if grouped.empty:
                parts.append(
                    f"\n⚠ {axis_col} × {metric_col} の "
                    "groupby 結果が空です。"
                )
            else:
                parts.append(
                    f"\n【ランキング: {axis_col} 別 {metric_col} 合計{year_label}】"
                )
                # TOP
                top_g = grouped.head(top_n)
                rows_t = " / ".join(
                    f"{idx}: {val:,.2f}" for idx, val in top_g.items()
                )
                parts.append(f"  TOP{top_n}: {rows_t}")
                # BOTTOM
                bot_g = grouped.tail(top_n).sort_values(ascending=True)
                rows_b = " / ".join(
                    f"{idx}: {val:,.2f}" for idx, val in bot_g.items()
                )
                parts.append(f"  BOTTOM{top_n}: {rows_b}")
                # 全体合計と平均
                parts.append(
                    f"  全カテゴリ合計: {grouped.sum():,.2f}"
                    f" / カテゴリ平均: {grouped.mean():,.2f}"
                    f" / カテゴリ数: {len(grouped):,}"
                )

                # ---- [E] sanity チェック ----
                top1_val = grouped.iloc[0]
                # E-1: 全国値より上位県が大きい → エラー
                if _agg_ref_val is not None and top1_val > _agg_ref_val:
                    parts.append(
                        f"\n⚠ 異常検知: 上位値({top1_val:,.2f})が全国値({_agg_ref_val:,.2f})を"
                        f"超えています。列選択が不適切な可能性があります。（採用metric列: {metric_col}）"
                    )
                # E-2: 全国がTOP5に残っていないか再確認
                for idx_name in grouped.head(top_n).index:
                    if _AGGREGATE_REGION_RE.match(str(idx_name).strip()):
                        parts.append(
                            f"\n⚠ 異常検知: '{idx_name}' がTOPランキングに残っています。"
                            "集計行の除外漏れです。"
                        )
                # E-3: 都道府県ランキングの罹患数が 100万超/年 → 桁異常の可能性
                if top1_val > 1_000_000:
                    parts.append(
                        f"\n⚠ 注意: 上位値が {top1_val:,.0f} と非常に大きいです。"
                        f"列選択が不適切な可能性があります（採用metric列: {metric_col}）。"
                        "複数シートの統合や率/人口列の混入がないか確認してください。"
                    )
                # 全国値を参考表示
                if _agg_ref_val is not None:
                    parts.append(f"  ※ 参考: 全国値={_agg_ref_val:,.2f}")

        except Exception as e:
            logger.warning(f"Ranking groupby failed: {e}")
            parts.append(
                f"\n⚠ ランキング計算に失敗しました: {e}"
            )

    # ---- 3) 追加ランキング: 複数の軸が使える場合 ----
    _SECONDARY_AXES = ["year", "sex", "site", "age"]
    for sec_axis_name in _SECONDARY_AXES:
        sec_col = _find_axis_column(df, sec_axis_name, meta)
        if sec_col is None or sec_col == axis_col or metric_col is None:
            continue
        _df_sec = df if sec_axis_name == "year" else df_rank
        try:
            grouped_sec = (
                _df_sec.groupby(sec_col, dropna=True)[metric_col]
                .sum()
                .sort_values(ascending=False)
            )
            if grouped_sec.empty or len(grouped_sec) < 2:
                continue
            parts.append(
                f"\n【{sec_col} 別 {metric_col} 合計】"
            )
            top_sec = grouped_sec.head(top_n)
            rows_sec = " / ".join(
                f"{idx}: {val:,.2f}" for idx, val in top_sec.items()
            )
            parts.append(f"  TOP{min(top_n, len(top_sec))}: {rows_sec}")
            if len(grouped_sec) > top_n:
                bot_sec = grouped_sec.tail(top_n).sort_values(ascending=True)
                rows_sec_b = " / ".join(
                    f"{idx}: {val:,.2f}" for idx, val in bot_sec.items()
                )
                parts.append(f"  BOTTOM{min(top_n, len(bot_sec))}: {rows_sec_b}")
        except Exception:
            continue

    return "\n".join(parts)


# ===========================================================================
# §7  DataFrame 要約生成 / テキスト要約生成
# ===========================================================================

def _build_df_summary(
    df: pd.DataFrame,
    max_sample_rows: int = 10,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """LLM に渡す DataFrame 要約テキストを生成する。全行は渡さない。"""
    parts: List[str] = []

    # スケール注釈（最初に明示）
    scale = _build_scale_annotation(meta)
    parts.append(f"【集計スケール】{scale}")

    # 列情報
    parts.append("\n【列情報】")
    for col in df.columns:
        dtype = df[col].dtype
        null_pct = df[col].isna().mean() * 100
        parts.append(f"  - {col}: {dtype}  (欠損率: {null_pct:.1f}%)")

    # --- 採用 metric/axis 列を特定（サンプル行を絞るため） ---
    _ax_col = _find_best_axis_column(df, meta)
    _has_zen = any(_is_zennen_col(c) for c in df.columns)
    if _has_zen:
        _mc = _find_wide_metric_columns(
            df.copy(), exclude_cols=[_ax_col] if _ax_col else None,
        )
    else:
        _mc = _find_best_metric_column(
            df, meta, exclude_cols=[_ax_col] if _ax_col else None,
        )
    if _mc is None:
        _mc = _find_wide_metric_columns(
            df.copy(), exclude_cols=[_ax_col] if _ax_col else None,
        )

    # --- 数値統計: 採用metric列のみに絞る ---
    if _mc and _mc in df.columns and _mc != "_metric_sum":
        parts.append(f"\n【数値統計（採用metric列: {_mc}）】")
        try:
            parts.append(df[[_mc]].describe().to_string())
        except Exception:
            pass
    else:
        num_cols_list = df.select_dtypes(include="number").columns.tolist()
        if num_cols_list:
            try:
                num_desc = df.describe(include="number")
                if not num_desc.empty:
                    parts.append("\n【数値統計】")
                    parts.append(num_desc.to_string())
            except Exception:
                pass

    # カテゴリ頻度 TOP
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    if len(cat_cols) > 0:
        parts.append("\n【カテゴリ頻度 TOP 5】")
        for col in cat_cols[:8]:
            top_vals = df[col].value_counts().head(5).to_dict()
            parts.append(f"  {col}: {top_vals}")

    # --- サンプル行: axis + metric 列のみに絞って出力 ---
    # → 他の数値列（単位換算列、年齢階級列等）をLLMに見せないことで数値汚染を防止
    sample_cols: List[str] = []
    if _ax_col:
        sample_cols.append(_ax_col)
    if _mc and _mc in df.columns and _mc != "_metric_sum":
        sample_cols.append(_mc)
    # year列があれば追加
    _yr_col = _find_axis_column(df, "year", meta)
    if _yr_col and _yr_col not in sample_cols:
        sample_cols.append(_yr_col)

    if sample_cols:
        sample = df[sample_cols].head(max_sample_rows)
        parts.append(
            f"\n【サンプルデータ（先頭 {len(sample)} 行・採用列のみ）】"
        )
        parts.append(sample.to_string(index=False))
        parts.append(
            f"\n※ サンプルの数値は参考表示です。"
            f"ランキング・集計には【Python算出ランキング】ブロックの値のみを使用してください。"
        )
    else:
        sample = df.head(max_sample_rows)
        parts.append(f"\n【サンプルデータ（先頭 {len(sample)} 行）】")
        parts.append(sample.to_string(index=False))

    parts.append(f"\n【全体サイズ】{len(df)} 行 × {len(df.columns)} 列")

    # 利用可能軸・不足データ（列存在チェック済み）
    parts.append("")
    parts.append(_build_availability_block(df, meta))

    return "\n".join(parts)


def _build_text_summary(text: str, max_chars: int = 6000) -> str:
    """LLM に渡すテキストデータ要約を生成する。全文は渡さない。"""
    total = len(text)
    line_count = len(text.splitlines())

    parts: List[str] = []
    parts.append("【テキストデータ情報】")
    parts.append(f"  - 総文字数: {total:,}")
    parts.append(f"  - 総行数: {line_count:,}")

    preview = text[:max_chars]
    if total > max_chars:
        parts.append(
            f"\n【テキスト内容（先頭 {max_chars:,} 文字"
            f" / 全 {total:,} 文字）】"
        )
    else:
        parts.append("\n【テキスト内容（全文）】")
    parts.append(preview)

    return "\n".join(parts)


def _build_data_summary(entry: Dict[str, Any]) -> str:
    """データセットエントリに応じた要約テキストを生成する。metadata があれば先頭に付加。"""
    parts: List[str] = []

    # メタ情報があれば先頭に付加（LLM に文脈を与える）
    meta = entry.get("metadata")
    if meta:
        parts.append("【データ意味推定（意味復元）】")
        if meta.get("summary"):
            parts.append(f"  概要: {meta['summary']}")
        for key, label in [
            ("subject", "対象"), ("region", "地域"), ("period", "期間"),
            ("unit", "単位"), ("population", "集団"),
        ]:
            val = meta.get(key, "")
            if val and val != "不明":
                parts.append(f"  {label}: {val}")
        col_map = meta.get("col_mapping", {})
        if col_map:
            mappings = [f"{k}={v}" for k, v in list(col_map.items())[:20]]
            parts.append(f"  列名の意味: {', '.join(mappings)}")
        merged = meta.get("merged_from", [])
        if merged:
            parts.append(f"  統合元シート: {', '.join(merged)}")
        parts.append("")

    if entry["kind"] in ("table", "excel"):
        df = entry["data"]
        parts.append(_build_df_summary(df, meta=meta))
        # numeric_facts は run_analysis で独立して facts_block として注入するためここでは付加しない
    else:
        parts.append(_build_text_summary(entry["data"]))

    return "\n".join(parts)


# ===========================================================================
# §6  解析パイプライン
# ===========================================================================

def _get_llm(temperature: Optional[float] = None) -> ChatOpenAI:
    """プロジェクト共通 LLM インスタンスを返す。

    temperature を指定しなかった場合は環境変数 RAG_TEMPERATURE (デフォルト 0.5) を使用。
    用途別推奨: planning=0.1, rendering=0.5, review=0.2
    """
    model = os.getenv("RAG_MODEL", "gpt-4o-mini")
    if temperature is None:
        temperature = float(os.getenv("RAG_TEMPERATURE", "0.5"))
    return ChatOpenAI(model=model, temperature=temperature)


# ===========================================================================
# §RAG-CC  RAG 整合性チェック (v1.1)
# ===========================================================================

def _build_rag_search_queries(facts: Dict[str, Any], intent: str) -> List[str]:
    """facts から RAG 検索クエリを自動生成する。"""
    queries: List[str] = []
    # 基本クエリ: intent ベース
    intent_keywords = {
        "trend_summary": "傾向 推移 年次変化",
        "persona_segment": "セグメント 分類 グループ",
        "strategy_suggest": "施策 戦略 対策 方針",
        "general_analysis": "分析 概要 データ",
    }
    base_kw = intent_keywords.get(intent, "分析 データ")

    # metric 情報
    metric_col = facts.get("used_value_col", "")
    metric_type = ""
    sel = facts.get("selected_metric", {})
    if sel:
        metric_type = sel.get("type", "")

    # 年次情報
    year_used = facts.get("year_used", "")
    trend_years = []
    trend_data = facts.get("python_trend", {})
    if trend_data:
        for _series in trend_data.values():
            for pt in _series:
                if pt.get("year"):
                    trend_years.append(str(pt["year"]))
            break
    year_str = str(year_used) if year_used else ""
    if trend_years:
        year_str = f"{trend_years[0]}-{trend_years[-1]}"

    # TOP地域
    top_labels = []
    for item in facts.get("python_topn", [])[:3]:
        if item.get("label"):
            top_labels.append(item["label"])

    # クエリ構築
    if metric_col:
        q = f"{metric_col} {base_kw}"
        if metric_type:
            q += f" {metric_type}"
        queries.append(q)

    if top_labels and year_str:
        queries.append(f"{' '.join(top_labels[:2])} {year_str} {base_kw}")

    if metric_type in ("asr", "asrW", "asrJ", "rate"):
        queries.append(f"年齢調整率 定義 基準人口 算出方法")

    # evidence_level が weak/medium の場合、補強クエリ
    ev = facts.get("strategy_evidence_level", "")
    if ev in ("weak", "medium"):
        queries.append(f"人口補正 標準化 {metric_col}")

    # intent=strategy の場合、方針・施策クエリ
    if intent == "strategy_suggest":
        queries.append(f"施策 方針 計画 対策")
        if top_labels:
            queries.append(f"{top_labels[0]} 施策 計画 対策")

    # 最大5クエリ
    return queries[:5]


def run_rag_consistency_check(
    facts: Dict[str, Any],
    intent: str,
) -> Dict[str, Any]:
    """解析結果(facts)と社内RAGの資料を突き合わせて整合性を検証する。

    Returns:
        matched_claims: list   — 一致する主張（引用付き）
        conflicts: list        — 矛盾点
        unknowns: list         — 判定不能な点
        sources: list          — 参照した社内文書
        rag_available: bool    — RAGが利用可能だったか
    """
    result = {
        "matched_claims": [],
        "conflicts": [],
        "unknowns": [],
        "sources": [],
        "rag_available": False,
    }

    # RAG検索クエリ生成
    queries = _build_rag_search_queries(facts, intent)
    if not queries:
        result["unknowns"].append("検索クエリを生成できませんでした")
        return result

    # rag_direct から検索を実行
    try:
        from rag_direct import direct_ask, _ensure_db, _state
        _ensure_db()
        if _state.get("db") is None:
            result["unknowns"].append(
                "社内RAGのベクトルDBが未構築です。DB管理画面からインデックスを構築してください。"
            )
            return result
        result["rag_available"] = True
    except Exception as e:
        logger.warning(f"RAG module import failed: {e}")
        result["unknowns"].append(f"RAGモジュールの読み込みに失敗しました: {e}")
        return result

    # 各クエリで検索
    all_rag_results: List[Dict[str, Any]] = []
    seen_sources: Set[str] = set()
    for q in queries:
        try:
            rag_resp = direct_ask(question=q, mode="search")
            if rag_resp and rag_resp.get("status") in ("success", "cached"):
                all_rag_results.append({
                    "query": q,
                    "answer": rag_resp.get("answer", ""),
                    "sources": rag_resp.get("sources", []),
                })
                for src in rag_resp.get("sources", []):
                    doc_path = src.get("document", "")
                    if doc_path and doc_path not in seen_sources:
                        seen_sources.add(doc_path)
                        result["sources"].append({
                            "document": doc_path,
                            "page": src.get("page"),
                            "context_text": src.get("context_text", ""),
                        })
        except Exception as e:
            logger.warning(f"RAG search failed for query '{q}': {e}")
            continue

    if not all_rag_results:
        result["unknowns"].append("RAG検索結果が0件でした。社内文書にマッチする資料がない可能性があります。")
        return result

    # --- §16 ユーザー選択ドキュメント: 選択されたドキュメントのコンテキストも追加 ---
    _sel_docs = facts.get("_rag_selected_docs", [])
    if _sel_docs:
        for sd in _sel_docs:
            _sd_name = sd.get("name", "")
            _sd_snippet = sd.get("snippet", "")
            if _sd_name:
                all_rag_results.append({
                    "query": f"[ユーザー選択] {_sd_name}",
                    "answer": _sd_snippet[:500] if _sd_snippet else f"ユーザーが参照指定した社内資料: {_sd_name}",
                    "sources": [{"document": _sd_name}],
                })
                if _sd_name not in seen_sources:
                    seen_sources.add(_sd_name)
                    result["sources"].append({
                        "document": _sd_name,
                        "page": None,
                        "context_text": _sd_snippet[:200] if _sd_snippet else "",
                    })

    # LLM で整合性判定
    rag_context_parts: List[str] = []
    for rr in all_rag_results:
        rag_context_parts.append(
            f"【検索クエリ】{rr['query']}\n【RAG回答抜粋】{rr['answer'][:500]}"
        )
    rag_context = "\n---\n".join(rag_context_parts)

    # facts のサマリ
    facts_parts: List[str] = []
    if facts.get("python_topn"):
        facts_parts.append(
            "TOP結果: " + ", ".join(
                f"{r['label']}={r.get('value')}" for r in facts["python_topn"][:5]
            )
        )
    ev = facts.get("strategy_evidence_level", "")
    if ev:
        facts_parts.append(f"根拠レベル: {ev}")
    sel = facts.get("selected_metric", {})
    if sel:
        facts_parts.append(f"使用指標: {sel.get('col', '')} ({sel.get('type', '')})")
    facts_summary = "\n".join(facts_parts) if facts_parts else "（facts概要なし）"

    try:
        llm = _get_llm()
        check_prompt = (
            "以下は社内RAGの検索結果と、データ解析のfactsです。\n"
            "両者の整合性を検証し、JSONで返してください。\n\n"
            "【解析facts】\n" + facts_summary + "\n\n"
            "【社内RAG検索結果】\n" + rag_context + "\n\n"
            "以下のJSONフォーマットで返してください（```json```で囲むこと）:\n"
            "{\n"
            '  "matched_claims": [\n'
            '    {"claim": "一致する主張", "source_title": "出典タイトル", "quote": "引用テキスト"}\n'
            "  ],\n"
            '  "conflicts": [\n'
            '    {"claim": "矛盾する点", "analysis_says": "解析の主張", "rag_says": "RAGの主張", "which_newer": "不明"}\n'
            "  ],\n"
            '  "unknowns": [\n'
            '    {"info_needed": "必要な追加情報", "reason": "なぜ必要か"}\n'
            "  ]\n"
            "}\n\n"
            "ルール:\n"
            "- 推測禁止。一致/矛盾/不明 の3分類のみ。\n"
            "- どちらが正しいかの判断は不要。矛盾が見つかった場合は 'which_newer: 不明' とする。\n"
            "- 出典タイトルと引用テキストは必ず含めること。\n"
        )
        _rag_conv_ctx = _get_conversation_summary()
        resp = llm.invoke([
            {"role": "system", "content":
             "あなたはデータの整合性を検証する専門家です。JSONのみ出力してください。"},
            {"role": "user", "content": _rag_conv_ctx + check_prompt},
        ])
        raw = resp.content.strip()
        if "```" in raw:
            m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            raw = m.group(1).strip() if m else "{}"
        parsed = json.loads(raw)

        result["matched_claims"] = parsed.get("matched_claims", [])
        result["conflicts"] = parsed.get("conflicts", [])
        result["unknowns"] = parsed.get("unknowns", [])
    except Exception as e:
        logger.warning(f"RAG consistency LLM check failed: {e}")
        result["unknowns"].append(f"LLMによる整合性チェックに失敗しました: {e}")

    return result


def _format_rag_validation_section(rag_validation: Dict[str, Any]) -> str:
    """RAG整合性チェック結果をMarkdownセクションとしてフォーマットする。"""
    lines: List[str] = ["\n\n---\n### 📚 社内RAG整合性チェック結果\n"]

    if not rag_validation.get("rag_available"):
        unknowns = rag_validation.get("unknowns", [])
        if unknowns:
            for u in unknowns:
                if isinstance(u, dict):
                    lines.append(f"⚠️ {u.get('info_needed', u.get('reason', str(u)))}")
                else:
                    lines.append(f"⚠️ {u}")
        else:
            lines.append("⚠️ 社内RAGが利用できませんでした。")
        return "\n".join(lines)

    matched = rag_validation.get("matched_claims", [])
    conflicts = rag_validation.get("conflicts", [])
    unknowns = rag_validation.get("unknowns", [])
    sources = rag_validation.get("sources", [])

    if matched:
        lines.append("#### ✅ 一致（社内資料で裏付け）\n")
        for m in matched:
            if isinstance(m, dict):
                lines.append(f"- **{m.get('claim', '')}**")
                if m.get("source_title"):
                    lines.append(f"  - 出典: {m['source_title']}")
                if m.get("quote"):
                    lines.append(f"  - > {m['quote'][:200]}")
            else:
                lines.append(f"- {m}")

    if conflicts:
        lines.append("\n#### ⚠️ 矛盾点\n")
        for c in conflicts:
            if isinstance(c, dict):
                lines.append(f"- **{c.get('claim', '')}**")
                if c.get("analysis_says"):
                    lines.append(f"  - 解析結果: {c['analysis_says']}")
                if c.get("rag_says"):
                    lines.append(f"  - 社内資料: {c['rag_says']}")
                newer = c.get("which_newer", "不明")
                lines.append(f"  - どちらが最新か: {newer}")
            else:
                lines.append(f"- {c}")

    if unknowns:
        lines.append("\n#### ❓ 補強が必要な情報\n")
        for u in unknowns:
            if isinstance(u, dict):
                lines.append(f"- {u.get('info_needed', '')}")
                if u.get("reason"):
                    lines.append(f"  - 理由: {u['reason']}")
            else:
                lines.append(f"- {u}")

    if sources:
        lines.append("\n#### 📎 参照した社内文書\n")
        for src in sources[:5]:
            doc = src.get("document", "不明")
            from pathlib import Path as _P
            fname = _P(doc).name if doc != "不明" else "不明"
            page = src.get("page")
            page_str = f" (p.{page + 1})" if page is not None else ""
            lines.append(f"- {fname}{page_str}")

    if not matched and not conflicts and not unknowns:
        lines.append("社内RAGから関連する情報は見つかりませんでした。")

    return "\n".join(lines)


def _build_system_prompt(
    mode: str,
    agent_step: str = "",
    kind: str = "table",
) -> str:
    """解析用システムプロンプトを構築する。"""
    base = _MODE_PROMPTS.get(mode, _MODE_PROMPTS["general"])

    kind_note = ""
    if kind == "text":
        kind_note = (
            "\n注意: 今回のデータはテキスト（PDF等から抽出）です。"
            "表形式ではないため、テキスト内容を読み解いて分析してください。\n"
        )

    output_format = (
        "\n\n以下のフォーマットで回答してください:\n"
        "■ 結論\n"
        "（簡潔に要点を述べる）\n\n"
        "■ 根拠データ\n"
        "（具体的な数値・集計結果を示す）\n\n"
        "■ 洞察\n"
        "（データから読み取れる傾向・パターン）\n\n"
        "■ 提案\n"
        "（具体的なアクション・施策案）\n\n"
        "■ 可視化\n"
        "（グラフや図表の読み方の補足。グラフが無い場合は省略可）\n\n"
        "■ 注意点/不足データ\n"
        "（分析の限界・追加データの提案）\n"
    )
    rules = (
        "\n【ルール（厳守）】\n"
        "- 推測は禁止。データに存在する情報のみで回答すること。\n"
        "- 必要な列が見当たらない場合は明確に伝えること。\n"
        "- グラフが有効な場合は「■ グラフ」セクションで表形式のデータを"
        "提示すること（グラフ生成のヒントとする）。\n"
        "- Markdown記法を適切に使用すること。\n"
        "\n【数値誠実性ルール（絶対遵守）】\n"
        "- 実データに存在しない数値を生成してはいけない。\n"
        "- ⚠️【厳守】データが示す年次（例: 2016-2021年）を絶対に捏造・推測しないこと。\n"
        "  『2023年のデータ』など、データフレームに存在しない年次を勝手に記載してはならない。\n"
        "  必ずデータに存在する年次のみを記載すること。\n"
        "- ランキング・集計値は【Python算出ランキング（必須使用）】ブロックの値のみを使用すること。\n"
        "- 数値が取得できなかった場合は 数値を生成せず、"
        "『数値取得に失敗しました。データ構造を確認してください』と出力すること。\n"
        "\n【スケール注釈ルール（必須）】\n"
        "- 文章中の数値には必ず以下を付記すること:\n"
        "  (1) 集計スコープ（全国値 / 都道府県平均 / 年平均 / 総数 / 比率 等）\n"
        "  (2) 単位（人 / % / 率 / 円 等）\n"
        "  (3) 集計期間（例: 2016–2021年平均）\n"
        "- スケールが不明な場合は必ず 『集計スケール不明』 と明示すること。\n"
        "- 例: 『65–69歳層の平均罹患数は6244人』→"
        "『2016–2021年の都道府県平均罹患数は約6244人』\n"
        "\n【不足データ指摘ルール（絶対遵守・推測完全禁止）】\n"
        "- 「■ 注意点/不足データ」セクションの内容はPythonが確定生成する。\n"
        "  LLMは【不足データ（列存在チェック済み）】ブロックの内容をそのまま転記すること。書き換え・追記禁止。\n"
        "- available_axes=True（✓）の軸を「不足」と指摘してはならない。絶対禁止。\n"
        "  例: 都道府県列・region列・pref列がある → 地域不足と書いてはいけない。\n"
        "  例: sex列・性別列がある → 性別不足と書いてはいけない。\n"
        "- available_axes=False（✗）の軸のみを不足として列挙すること。\n"
        "- 推測文章（「〜があればよい」「〜があるとより良い」「〜を追加することを推奨」等）は禁止。\n"
        "- 不足データは「該当列が見当たらない」の一言だけ。長い説明は書かない。\n"
        "\n【提案・戦略セクションの最低品質】\n"
        "- 提案を書く際は、必ず【Python算出数値】からの具体的数値を最低1つ引用した上で提案すること。\n"
        "- 数値の裏付けなく提案だけを書くことは禁止。\n"
        "\n『地理範囲制約（必須遵守）』\n"
        "- 《地理的カバレッジ》ブロックがデータ要約にある場合、ランキング・比較・提案は必ずその範囲内のみで実施すること。\n"
        "- 『地理範囲制約』に記載された地域以外の地域名を出力してはならない。\n"
        "- 全国範囲の場合は全国比較可能。部分データ（局所・地方ブロック）の場合はその地域内のみ提案・比較すること。\n"
    )

    # --- §5 データサイエンティスト厳格条件分岐 (一般論での逃げ禁止) ---
    priority_rules = (
        "\n\n【データ優先度ルール（絶対遵守 — 一般論での逃げ禁止）】\n"
        "分析時は以下の3段階優先度に従って厳密に条件分岐すること。\n\n"
        "■ 優先1（完璧なデータ）:\n"
        "  Pandasで読み込めた数値データ（ASR等の率指標含む）がある場合、\n"
        "  一般論での推論（作文）を厳禁とし、数値に基づく冷徹な分析のみを行うこと。\n"
        "  「一般的に〜」「通常〜」等の表現は禁止。すべて実データの数値を根拠にすること。\n\n"
        "■ 優先2（視覚のみ）:\n"
        "  数値抽出に失敗したが視覚レポート（Gemini解析）がある場合は、\n"
        "  回答の冒頭で「数値化には失敗したが、視覚情報によれば〇〇の傾向がある」\n"
        "  と正直に状況を報告した上で、視覚レポートから読み取れる範囲で分析すること。\n\n"
        "■ 優先3（データ欠落）:\n"
        "  どちらも無い場合のみ「データが読み取れません」と明示した上で、\n"
        "  一般論としての暫定的な提案を行うこと。このケースでのみ一般論を許可する。\n\n"
        "■ ASR不一致検出ルール:\n"
        "  視覚レポートでASR（率指標）の存在が報告されているのに、\n"
        "  Pandasで数値抽出できていない場合は、\n"
        "  「視覚レポートではASR/率の列が確認されたが、Pandas数値抽出に失敗した」\n"
        "  と具体的な不一致理由を明示すること。曖昧な表現は禁止。\n"
    )

    if agent_step == "review":
        return (
            "あなたはレビュアーです。以下の Draft 回答をチェックしてください。\n"
            "チェック項目:\n"
            "1. 質問に正しく答えているか\n"
            "2. 根拠データが提示されているか\n"
            "3. 推測していないか\n"
            "4. 欠損や粒度の問題がないか\n"
            "5. 追加データの提案があるか\n"
            "6. 可読性は十分か\n"
            "7. 【数値詐称禁止】実データに存在しない数値を生成していないか\n"
            "8. 【スケール注釈】数値に全国/都道府県/期間/単位が付記されているか\n"
            "9. 【不足データ矛盾禁止】「利用可能軸」✓の項目を「不足」と指摘していないか\n"
            "10. 【提案の数値裏付け】提案セクションに具体的数値が最低1つ含まれているか\n"
            "11. 【不足データ書き換え禁止】Pythonが提供した【不足データ（列存在チェック済み）】以外の不足を追記・推測で書いていないか\n"
            "12. 【データ優先度遵守】優先1(数値)→優先2(視覚のみ)→優先3(欠落)の分岐が正しいか\n\n"
            "不足点・改善点を簡潔にリストアップしてください。"
        )
    elif agent_step == "revise":
        return (
            base + kind_note
            + "\n\nあなたはレビューフィードバックを受けて最終回答を仕上げます。"
            + output_format + rules + priority_rules
        )

    return base + kind_note + output_format + rules + priority_rules


def _run_analysis_simple(
    question: str,
    summary: str,
    mode: str,
    kind: str = "table",
    numeric_facts: str = "",
) -> str:
    """1 パス解析 (agent_enabled=False)。"""
    llm = _get_llm()
    system = _build_system_prompt(mode, kind=kind)

    facts_block = (
        f"\n\n【Python算出ランキング（必須使用）】\n"
        f"{numeric_facts}\n"
        f"❗上記ランキング・数値のみを使用すること。実データに存在しない数値を生成してはいけない。"
    ) if numeric_facts else ""

    # --- §9.3 視覚コンテキストを Primary Map として注入 ---
    visual_ctx = (
        st.session_state.get("ana_visual_context")
        or _get("visual_context")
        or ""
    )
    visual_block = ""
    if visual_ctx:
        logger.info("✅ 視覚コンテキストを回答用LLMへ注入中...")
        visual_block = (
            f"\n\n【Geminiによる視覚コンテキストレポート（最優先マップ）】\n"
            f"{visual_ctx}\n"
            f"※ 数値の矛盾がある場合はデータルート（Python算出値）を優先すること。\n"
            f"※ 視覚レポートでASR/率指標の存在が報告されているのにPython側で未取得の場合は\n"
            f"  「視覚レポートでは確認されたが、Pandasでの数値抽出に失敗した」と明示すること。"
        )

    # --- §5 データ優先度判定 ---
    has_numeric = bool(numeric_facts and numeric_facts.strip())
    has_visual = bool(visual_ctx)
    priority_header = ""
    if has_numeric:
        priority_header = "【データ優先度: 優先1 — 完璧なデータあり。一般論禁止・数値のみで分析】\n"
    elif has_visual:
        priority_header = "【データ優先度: 優先2 — 数値抽出失敗・視覚レポートのみ。正直に報告の上で分析】\n"
    else:
        priority_header = "【データ優先度: 優先3 — データ欠落。一般論での暫定提案を許可】\n"

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": (
            f"{priority_header}"
            f"以下のデータについて分析してください。\n\n"
            f"【データ要約】\n{summary}"
            f"{facts_block}"
            f"{visual_block}\n\n"
            f"【質問】\n{question}\n\n"
            f"❗注意: 【Python算出ランキング（必須使用）】ブロックに含まれる数値のみを使用すること。"
            f"数値が取得できない場合は『数値取得に失敗しました。データ構造を確認してください』と出力すること。"
        )},
    ]
    if visual_ctx:
        st.write(f"✅ 視覚コンテキスト（{len(visual_ctx)}文字）を回答用LLMへ注入中...")
    resp = llm.invoke(messages)
    return resp.content

def _run_analysis_agent(
    question: str,
    summary: str,
    mode: str,
    kind: str = "table",
    progress_callback=None,
    numeric_facts: str = "",
) -> str:
    """3 ステップエージェント解析 (agent_enabled=True)。"""
    llm = _get_llm()

    facts_block = (
        f"\n\n【Python算出ランキング（必須使用）】\n"
        f"{numeric_facts}\n"
        f"❗上記ランキング・数値のみを使用すること。実データに存在しない数値を生成してはいけない。"
    ) if numeric_facts else ""

    # --- §9.3 視覚コンテキストを Primary Map として注入 ---
    visual_ctx = (
        st.session_state.get("ana_visual_context")
        or _get("visual_context")
        or ""
    )
    visual_block = ""
    if visual_ctx:
        logger.info("✅ 視覚コンテキストを回答用LLMへ注入中...")
        visual_block = (
            f"\n\n【Geminiによる視覚コンテキストレポート（最優先マップ）】\n"
            f"{visual_ctx}\n"
            f"※ 数値の矛盾がある場合はデータルート（Python算出値）を優先すること。\n"
            f"※ 視覚レポートでASR/率指標の存在が報告されているのにPython側で未取得の場合は\n"
            f"  「視覚レポートでは確認されたが、Pandasでの数値抽出に失敗した」と明示すること。"
        )

    # --- §5 データ優先度判定 ---
    has_numeric = bool(numeric_facts and numeric_facts.strip())
    has_visual = bool(visual_ctx)
    priority_header = ""
    if has_numeric:
        priority_header = "【データ優先度: 優先1 — 完璧なデータあり。一般論禁止・数値のみで分析】\n"
    elif has_visual:
        priority_header = "【データ優先度: 優先2 — 数値抽出失敗・視覚レポートのみ。正直に報告の上で分析】\n"
    else:
        priority_header = "【データ優先度: 優先3 — データ欠落。一般論での暫定提案を許可】\n"

    data_section = f"【データ要約】\n{summary}{facts_block}{visual_block}"

    # ---- 会話文脈の取得 ----
    conv_ctx = _get_conversation_summary()

    # ---- Step 1: Draft ----
    if progress_callback:
        progress_callback("解析中…", 1)
    system_draft = _build_system_prompt(mode, kind=kind)
    if visual_ctx:
        st.write(f"✅ 視覚コンテキスト（{len(visual_ctx)}文字）を回答用LLMへ注入中...")
    draft_resp = llm.invoke([
        {"role": "system", "content": system_draft},
        {"role": "user", "content": (
            f"{conv_ctx}"
            f"{priority_header}"
            f"以下のデータに基づき、質問に回答してください。\n\n"
            f"{data_section}\n\n"
            f"【質問】\n{question}\n\n"
            f"❗注意: 【Python算出ランキング（必須使用）】ブロックの値のみを使用すること。"
            f"実データに存在しない数値を生成してはいけない。"
            f"数値が取得できない場合は『数値取得に失敗しました。データ構造を確認してください』と出力すること。"
        )},
    ])
    draft = draft_resp.content

    # ---- Step 2: Self Review ----
    if progress_callback:
        progress_callback("検証中…", 2)
    system_review = _build_system_prompt(mode, agent_step="review", kind=kind)
    if visual_ctx:
        st.write(f"✅ 視覚コンテキスト（{len(visual_ctx)}文字）を回答用LLMへ注入中...")
    review_resp = llm.invoke([
        {"role": "system", "content": system_review},
        {"role": "user", "content": (
            f"{conv_ctx}"
            f"【元の質問】\n{question}\n\n"
            f"{data_section}\n\n"
            f"【Draft 回答】\n{draft}"
        )},
    ])
    review = review_resp.content

    # ---- Step 3: Revise ----
    if progress_callback:
        progress_callback("仕上げ中…", 3)
    system_revise = _build_system_prompt(mode, agent_step="revise", kind=kind)
    if visual_ctx:
        st.write(f"✅ 視覚コンテキスト（{len(visual_ctx)}文字）を回答用LLMへ注入中...")
    final_resp = llm.invoke([
        {"role": "system", "content": system_revise},
        {"role": "user", "content": (
            f"{conv_ctx}"
            f"レビューのフィードバックを踏まえ、最終回答を生成してください。\n\n"
            f"【元の質問】\n{question}\n\n"
            f"{data_section}\n\n"
            f"【Draft 回答】\n{draft}\n\n"
            f"【レビュー結果】\n{review}\n\n"
            f"❗注意: 【Python算出ランキング（必須使用）】ブロックの値のみを引用すること。"
            f"実データに存在しない数値を生成してはいけない。"
            f"数値が取得できない場合は『数値取得に失敗しました。データ構造を確認してください』と出力すること。"
        )},
    ])
    return final_resp.content

def run_analysis(
    question: str,
    entry: Dict[str, Any],
    mode: str,
    agent_enabled: bool = True,
    progress_callback=None,
) -> str:
    """
    §6 解析パイプライン統合エントリ。entry はデータセットエントリ dict。
    常に3ステップ解析 (Draft→Review→Revise) を実行する。

    kind="table" の場合、LLM出力の「■ 注意点/不足データ」セクションを
    Pythonが確定生成した不足リストで上書きする（推測混じり完全禁止の安全弁）。
    """
    summary = _build_data_summary(entry)
    kind = entry["kind"]

    # --- numeric_facts を独立して取り出す（LLMプロンプトへ専用セクションとして注入） ---
    numeric_facts = ""
    if kind in ("table", "excel"):
        df   = entry["data"]
        meta = entry.get("metadata")
        numeric_facts = _build_numeric_facts(df, meta=meta)
        if numeric_facts:
            logger.info("=== LLM INPUT NUMERIC FACTS ===\n%s", numeric_facts)

    # 常に3ステップエージェント解析を実行
    answer = _run_analysis_agent(
        question, summary, mode, kind, progress_callback,
        numeric_facts=numeric_facts,
    )

    # --- kind=table/excel の場合のみ: 不足データセクションをPython確定値で上書き ---
    if kind in ("table", "excel"):
        df   = entry["data"]
        meta = entry.get("metadata")
        missing_lines = _build_missing_data_lines(df, meta)
        answer = _inject_missing_section(answer, missing_lines)

    return answer


# ===========================================================================
# §9  グラフ生成
# ===========================================================================

def _try_generate_chart(
    df: pd.DataFrame,
    answer: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[plt.Figure]:
    """
    回答内容とデータを参考にグラフ自動生成を試みる。
    axis/metric 列は _find_best_axis_column + _find_wide_metric_columns /
    _find_best_metric_column で統一的に選択する（LLM回答と整合させる）。
    生成できなければ None を返す。
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        return None

    # --- axis/metric 列を統一的に特定 ---
    axis_col = _find_best_axis_column(df, meta)
    _has_zen = any(_is_zennen_col(c) for c in df.columns)
    if _has_zen:
        metric_col = _find_wide_metric_columns(
            df.copy(), exclude_cols=[axis_col] if axis_col else None,
        )
    else:
        metric_col = _find_best_metric_column(
            df, meta, exclude_cols=[axis_col] if axis_col else None,
        )
    if metric_col is None:
        metric_col = _find_wide_metric_columns(
            df.copy(), exclude_cols=[axis_col] if axis_col else None,
        )
    # それでも None なら最初の数値列をフォールバック
    if metric_col is None and num_cols:
        metric_col = num_cols[0]

    if metric_col is None:
        return None

    # --- year フィルタ ---
    df_chart = df.copy()
    _year_col = _find_axis_column(df, "year", meta)
    year_label = ""
    if _year_col and _year_col != axis_col:
        try:
            _latest = df_chart[_year_col].dropna().max()
            df_chart = df_chart[df_chart[_year_col] == _latest]
            year_label = f" ({int(_latest)}年)"
        except Exception:
            pass

    # --- 全国/計/総数 行を除外 ---
    if axis_col:
        _agg_mask = df_chart[axis_col].astype(str).str.strip().apply(
            lambda v: bool(_AGGREGATE_REGION_RE.match(v))
        )
        df_chart = df_chart.loc[~_agg_mask]

    # --- _metric_sum を使っている場合は再計算 ---
    if metric_col == "_metric_sum" and metric_col not in df_chart.columns:
        excl = [axis_col] if axis_col else []
        nc = [
            c for c in df_chart.select_dtypes(include="number").columns
            if c not in excl
        ]
        wide = [
            c for c in nc
            if _WIDE_METRIC_RE.search(str(c)) and not _is_zennen_col(c)
        ]
        if len(wide) >= 2:
            df_chart["_metric_sum"] = df_chart[wide].sum(axis=1)

    if metric_col not in df_chart.columns:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))

    try:
        # カテゴリ axis があれば棒グラフ
        if axis_col and axis_col in df_chart.columns:
            grouped = (
                df_chart.groupby(axis_col, dropna=True)[metric_col]
                .sum()
                .sort_values(ascending=False)
                .head(15)
            )
            if grouped.empty:
                plt.close(fig)
                return None
            grouped.plot(kind="bar", ax=ax)
            ax.set_ylabel(metric_col)
            ax.set_title(f"{axis_col} 別 {metric_col}{year_label}")
            fig.tight_layout()
            return fig

        # 時系列があれば折れ線グラフ
        date_cols = []
        for col in df_chart.columns:
            if pd.api.types.is_datetime64_any_dtype(df_chart[col]):
                date_cols.append(col)
            elif df_chart[col].dtype == "object":
                try:
                    pd.to_datetime(df_chart[col], errors="raise")
                    date_cols.append(col)
                except Exception:
                    pass
        if date_cols:
            date_col = date_cols[0]
            tmp = df_chart.copy()
            tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
            tmp = tmp.dropna(subset=[date_col]).sort_values(date_col)
            ax.plot(tmp[date_col], tmp[metric_col], marker="o")
            ax.set_xlabel(date_col)
            ax.set_ylabel(metric_col)
            ax.set_title(f"{metric_col} の推移")
            fig.autofmt_xdate()
            return fig

        # ヒストグラム
        df_chart[metric_col].dropna().plot(
            kind="hist", ax=ax, bins=20, edgecolor="white",
        )
        ax.set_title(f"{metric_col} の分布")
        fig.tight_layout()
        return fig

    except Exception as e:
        logger.warning(f"グラフ生成失敗: {e}")
        plt.close(fig)
        return None


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    """matplotlib Figure を PNG バイト列に変換する。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


# ===========================================================================
# §4  クイックアクション
# ===========================================================================

_QUICK_ACTIONS = [
    (
        "📊 傾向・推移分析",
        "trend",
        "このデータの主要な傾向・推移を分析してください。",
        "trend_summary",
    ),
    (
        "🧑\u200d🤝\u200d🧑 セグメント分析",
        "persona",
        "このデータからペルソナやセグメントを分析・分類してください。",
        "persona_segment",
    ),
    (
        "🧠 施策・戦略提案",
        "strategy",
        "このデータに基づいて具体的な施策・戦略案を提案してください。",
        "strategy_suggest",
    ),
]


# ===========================================================================
# UI レンダリング
# ===========================================================================

def _dataset_label(ds_id: str, entry: Dict[str, Any]) -> str:
    """サイドバー表示用ラベルを生成する。"""
    name = entry.get("name", ds_id)
    meta = entry.get("metadata")
    meta_hint = ""
    if meta and meta.get("subject") and meta["subject"] != "不明":
        meta_hint = f" 🔍{meta['subject']}"

    if entry["kind"] in ("table", "excel"):
        return (
            f"{name}  "
            f"({entry.get('rows', '?')}行×{entry.get('cols', '?')}列)"
            f"{meta_hint}"
        )
    else:
        chars = entry.get("char_count", 0)
        return f"{name}  (テキスト: {chars:,}文字)"


def _render_sidebar():
    """
    §1 サイドバー: データセット一覧 / 切替 / 結合 / リセット。
    複数データセットのチェックボックス選択と結合をサポートする。
    """
    datasets: dict = _get("datasets")

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### 📂 データセット一覧")

    if not datasets:
        st.sidebar.caption(
            "データセットはまだありません。\n"
            "チャットにCSV等を貼り付けるか、\n"
            "メイン画面の 📎 ファイル添付から\n"
            "アップロードしてください。"
        )
    else:
        ds_ids = list(datasets.keys())
        active = _get("active_dataset") or ds_ids[0]
        merged_id = _get("merged_dataset_id")

        # --- 結合データセットがある場合の表示 ---
        if merged_id and merged_id in datasets:
            merged_entry = datasets[merged_id]
            st.sidebar.success(
                f"🔗 **結合データ使用中**\n"
                f"{merged_entry.get('name', merged_id)}\n"
                f"({merged_entry.get('rows', '?')}行×{merged_entry.get('cols', '?')}列)"
            )
            if st.sidebar.button(
                "↩️ 結合を解除（個別に戻す）",
                key=_sk("sidebar_unmerge"),
            ):
                # 結合データセットを削除
                datasets.pop(merged_id, None)
                _set("datasets", datasets)
                _set("merged_dataset_id", None)
                _set("selected_datasets", [])
                if active == merged_id:
                    _set("active_dataset", ds_ids[0] if ds_ids else None)
                st.rerun()
            st.sidebar.markdown("---")

        # --- データセットが1つの場合: シンプル表示 ---
        if len(ds_ids) == 1 or (len(ds_ids) == 2 and merged_id in ds_ids):
            _only_ids = [d for d in ds_ids if d != merged_id]
            if _only_ids:
                _set("active_dataset", _only_ids[0])
                _entry = datasets[_only_ids[0]]
                st.sidebar.markdown(
                    f"📄 **{_dataset_label(_only_ids[0], _entry)}**"
                )
        else:
            # --- データセットが2つ以上: ラジオ + 結合ボタン ---
            # 結合DS以外のリスト
            _real_ids = [d for d in ds_ids if d != merged_id]

            # アクティブ選択 (ラジオ)
            if not merged_id:
                selected_idx = (
                    _real_ids.index(active) if active in _real_ids else 0
                )
                chosen = st.sidebar.radio(
                    "アクティブデータセット",
                    _real_ids,
                    index=selected_idx,
                    format_func=lambda x: _dataset_label(x, datasets[x]),
                    key=_sk("sidebar_ds_radio"),
                    label_visibility="collapsed",
                )
                _set("active_dataset", chosen)

            # --- 結合オプション ---
            if len(_real_ids) >= 2 and not merged_id:
                with st.sidebar.expander("🔗 データセット結合", expanded=False):
                    st.caption(
                        "複数のデータセットを結合して分析できます。\n"
                        "結合したいデータにチェックを入れてください。"
                    )
                    _sel: List[str] = []
                    for _rid in _real_ids:
                        _lbl = _dataset_label(_rid, datasets[_rid])
                        _checked = st.checkbox(
                            _lbl,
                            value=_rid in (_get("selected_datasets") or []),
                            key=f"{_sk('merge_cb')}_{_rid}",
                        )
                        if _checked:
                            _sel.append(_rid)
                    _set("selected_datasets", _sel)

                    if len(_sel) >= 2:
                        if st.button(
                            f"🔗 {len(_sel)} 件を結合して分析",
                            key=_sk("sidebar_merge_btn"),
                            type="primary",
                            use_container_width=True,
                        ):
                            with st.spinner("データを結合中…"):
                                new_id = _merge_datasets(_sel)
                            if new_id:
                                _add_message(
                                    "assistant",
                                    f"🔗 **データ結合完了**\n\n"
                                    f"{len(_sel)} 件のデータセットを結合しました。\n"
                                    f"結合データでクイックボタンまたは"
                                    f"自由入力で分析を始めてください。",
                                )
                                st.rerun()
                            else:
                                st.error("結合に失敗しました。")
                    elif len(_sel) == 1:
                        st.info("結合するには2つ以上選択してください。")

        # メタ情報パネル (アクティブデータの推定内容を表示)
        _active_id = merged_id if merged_id else active
        active_entry = datasets.get(_active_id)
        if active_entry and active_entry.get("metadata"):
            _meta = active_entry["metadata"]
            _conf = _meta.get("confidence", "low")
            _conf_icon = {"high": "✅", "medium": "⚠️", "low": "❓"}.get(_conf, "")
            with st.sidebar.expander(f"🔍 データ推定情報 {_conf_icon}", expanded=False):
                if _meta.get("summary"):
                    st.sidebar.caption(_meta["summary"])
                for _lbl, _key in [
                    ("対象", "subject"), ("地域", "region"),
                    ("期間", "period"), ("単位", "unit"),
                    ("集団", "population"),
                ]:
                    _val = _meta.get(_key, "")
                    if _val and _val != "不明":
                        st.sidebar.markdown(f"**{_lbl}:** {_val}")
                if _conf in ("medium", "low"):
                    st.sidebar.warning(
                        "推定に不確実性があります。"
                        "解析結果に違和感があれば、"
                        "データ内容をご確認ください。"
                    )
                # --- §9.2 視覚レポート表示 (ブラックボックス排除) ---
                _vc_sidebar = (
                    st.session_state.get("ana_visual_context")
                    or _get("visual_context")
                    or ""
                )
                if _vc_sidebar:
                    st.sidebar.markdown("---")
                    st.sidebar.markdown("**👁️ Gemini 視覚レポート:**")
                    st.sidebar.markdown(
                        _vc_sidebar[:2000]
                        + ("…(省略)" if len(_vc_sidebar) > 2000 else "")
                    )
                else:
                    st.sidebar.info(
                        "⚠️ 視覚レポートが生成されていません"
                        "（Gemini 未実行、または認証/通信エラー）"
                    )

    # --- サイドバー: RAG 選択済み文書の表示 ---
    _sidebar_rag_docs = _get("rag_selected_docs") or []
    if _sidebar_rag_docs:
        st.sidebar.markdown("---")
        st.sidebar.markdown(
            f'<div style="background: linear-gradient(135deg, #1a237e 0%, #283593 100%); '
            f'color: #ffffff; padding: 10px 14px; border-radius: 8px; '
            f'border-left: 4px solid #ffd600;">'
            f'<span style="font-size: 1.05em; font-weight: bold;">'
            f'📌 RAG参照文書 ({len(_sidebar_rag_docs)} 件)</span></div>',
            unsafe_allow_html=True,
        )
        for _sb_doc in _sidebar_rag_docs:
            st.sidebar.markdown(
                f'<div style="background: #e8eaf6; padding: 4px 10px; '
                f'border-radius: 5px; margin: 3px 0; font-size: 0.9em;">'
                f'📄 {_sb_doc.get("title", "不明")}</div>',
                unsafe_allow_html=True,
            )

    # リセットボタン
    if datasets:
        if st.sidebar.button(
            "🗑️ データセット全削除",
            key=_sk("sidebar_reset"),
        ):
            _set("datasets", {})
            _set("active_dataset", None)
            _set("merged_dataset_id", None)
            _set("selected_datasets", [])
            _set("messages", [])
            _set("artifacts", {})
            _set("mode_hint", None)
            st.rerun()


def _add_message(role: str, content: str, **extra):
    """メッセージ履歴に追加する。"""
    msgs: list = _get("messages")
    msg = {"role": role, "content": content, **extra}
    msgs.append(msg)
    _set("messages", msgs)


def _render_messages():
    """チャット履歴を描画する。"""
    msgs: list = _get("messages")
    _INSUF_MARKERS = [
        "根拠データが不足",
        "不足しているデータ",
        "データ品質に関する補足",
        "率指標が存在しない",
        "追加方法",
        # §MISS-CLS: 3パターン分類ヘッダ
        "ASR/率の列が存在しません",
        "pref軸が無いため",
        "品質検証NGのため",
    ]
    for i, msg in enumerate(msgs):
        with st.chat_message(msg["role"]):
            # 成功マスコット画像があれば回答上部に表示
            if msg.get("success_mascot"):
                _msc_col, _txt_col = st.columns([1, 6])
                with _msc_col:
                    st.image(msg["success_mascot"], width=80)
                with _txt_col:
                    st.caption("🎉 解析完了")
            # 取り込み完了マスコット画像があれば回答上部に表示
            if msg.get("found_mascot"):
                _fm_col, _ft_col = st.columns([1, 6])
                with _fm_col:
                    st.image(msg["found_mascot"], width=80)
                with _ft_col:
                    st.caption("🎉 取り込み完了")

            # --- §v1.0 §6  取り込みメッセージは折りたたみ表示 ---
            #   found_mascot 付きメッセージ: 先頭行のみ直接表示、
            #   詳細(指標・軸・シート情報)は expander に格納
            _is_upload_msg = bool(msg.get("found_mascot"))
            if _is_upload_msg:
                _content = msg["content"]
                # 先頭行（📄 ファイル名を〜読み込みました）を分離
                _lines = _content.split("\n", 1)
                _headline = _lines[0].strip()
                _detail = _lines[1].strip() if len(_lines) > 1 else ""
                st.markdown(_headline)
                if _detail:
                    with st.expander("📋 データ詳細", expanded=False):
                        st.markdown(_detail)

            # --- §v1.0 §6 分析結果はボーダー付きコンテナで囲む ---
            # --- §MQ-UI: 分析結果を折りたたみ可能に (デフォルト展開) ---
            _is_analysis_result = msg["role"] == "assistant" and (
                msg.get("success_mascot") or msg.get("chart_bytes")
            )
            if _is_analysis_result:
                # 分析結果: expander でラップ (デフォルト展開、ユーザーが折りたたみ可)
                _exp_label = "📊 分析結果"
                _first_line = msg["content"].split("\n")[0].strip().lstrip("#").strip()
                if _first_line:
                    _fl = _first_line[:60] + ("…" if len(_first_line) > 60 else "")
                    _exp_label = f"📊 {_fl}"
                _result_ctx = st.expander(_exp_label, expanded=True)
            else:
                _result_ctx = st.container()
            with _result_ctx:
                # 取り込みメッセージは上で折りたたみ済み → content 再表示しない
                if not _is_upload_msg:
                    st.markdown(msg["content"])
                # グラフ添付があれば表示 (§MQ-UI: 適度なサイズで中央配置)
                if msg.get("chart_bytes"):
                    _pad_l, _img_c, _pad_r = st.columns([1, 2, 1])
                    with _img_c:
                        st.image(msg["chart_bytes"], use_container_width=True)
                        st.download_button(
                            "📥 グラフをダウンロード (PNG)",
                            data=msg["chart_bytes"],
                            file_name="chart.png",
                            mime="image/png",
                            key=f"{_sk('dl_chart')}_{i}",
                        )
                # CSV DL
                if msg.get("csv_data"):
                    st.download_button(
                        "📥 CSV ダウンロード",
                        data=msg["csv_data"].encode("utf-8-sig"),
                        file_name="analysis_result.csv",
                        mime="text/csv",
                        key=f"{_sk('dl_csv')}_{i}",
                    )
            # §MQ-UI: metric_quality / grain_normalize — dev_mode 時のみ表示
            if _is_analysis_result and _get("dev_mode"):
                if msg.get("metric_quality_text"):
                    with st.expander(
                        "📊 データ品質統計 (metric quality)",
                        expanded=False,
                    ):
                        st.markdown(msg["metric_quality_text"])
                if msg.get("grain_normalize_text"):
                    with st.expander(
                        "🔧 粒度正規化 (grain normalization)",
                        expanded=False,
                    ):
                        st.markdown(msg["grain_normalize_text"])
            # --- 不足検出時: 追加データ投入ボタン ---
            if (
                msg["role"] == "assistant"
                and any(m in msg["content"] for m in _INSUF_MARKERS)
            ):
                st.markdown("---")
                _btn_cols = st.columns([2, 3])
                with _btn_cols[0]:
                    if st.button(
                        "📎 追加データを投入して再分析",
                        key=f"{_sk('add_data_btn')}_{i}",
                        type="primary",
                        use_container_width=True,
                    ):
                        _set("supplementary_upload", True)
                        st.rerun()
                with _btn_cols[1]:
                    # 既に複数DSがある場合: 結合ボタンも表示
                    _n_ds = len([
                        d for d in _get("datasets").values()
                        if d["kind"] in ("table", "excel")
                    ])
                    if _n_ds >= 2 and not _get("merged_dataset_id"):
                        if st.button(
                            f"🔗 既存 {_n_ds} 件を結合して再分析",
                            key=f"{_sk('merge_all_btn')}_{i}",
                            use_container_width=True,
                        ):
                            _all_ids = [
                                did for did, d in _get("datasets").items()
                                if d["kind"] in ("table", "excel")
                            ]
                            new_id = _merge_datasets(_all_ids)
                            if new_id:
                                _add_message(
                                    "assistant",
                                    f"🔗 **データ結合完了**\n\n"
                                    f"{len(_all_ids)} 件のデータセットを"
                                    f"結合しました。\n"
                                    f"クイックボタンまたは"
                                    f"自由入力で再分析してください。",
                                )
                                st.rerun()
                            else:
                                st.error("結合に失敗しました。")

            # DataFrame プレビュー
            if msg.get("show_df") is not None:
                with st.expander("📋 データプレビュー"):
                    st.dataframe(
                        msg["show_df"].head(50),
                        use_container_width=True,
                    )
            # テキストプレビュー
            if msg.get("show_text"):
                with st.expander("📋 テキストプレビュー（先頭 2,000 文字）"):
                    st.text(msg["show_text"][:2000])


def _process_user_input(
    user_input: str,
    uploaded_file=None,
    sheet_name: str | None = None,
    semantic_data: Tuple[pd.DataFrame, Dict[str, Any]] | None = None,
):
    """
    ユーザー入力を処理する中枢。
    1. データ投入検出 → DataFrame/テキスト 化
    2. 意味理解（常時ON）
    3. 質問 → 解析パイプライン実行
    """
    df_registered = False
    data_msg = None
    metadata = None

    # --- 意味復元済みデータが渡された場合 (Excel意味復元パス) ---
    if semantic_data is not None:
        df, metadata = semantic_data
        fname = uploaded_file.name if uploaded_file else "データ"
        merged_from = metadata.get("merged_from", [])
        if merged_from:
            fname = f"{fname}[統合: {', '.join(merged_from)}]"
        ds_id = _register_dataset(df, kind="table", name=fname, metadata=metadata)
        data_msg = (
            f"📄 ファイル「{fname}」を読み込みました。\n\n"
            f"- **データセットID:** {ds_id}\n"
            f"- **種別:** 表データ\n"
            f"- **サイズ:** {len(df)} 行 × {len(df.columns)} 列\n"
            f"- **列:** {', '.join(df.columns.tolist()[:20])}"
        )
        if len(df.columns) > 20:
            data_msg += f" 他{len(df.columns) - 20}列"
        # メタ情報を追加
        data_msg += "\n\n" + _format_meta_message(metadata, fname)
        df_registered = True
        _set("file_uploader_key", _get("file_uploader_key") + 1)

    # --- ファイルアップロード優先 (CSV/PDF等) ---
    if not df_registered and uploaded_file is not None:
        try:
            kind, data, fname = _parse_uploaded_file(uploaded_file, sheet_name=sheet_name)

            # CSV/表データは常に意味理解を実行
            if kind == "table" and not fname.lower().endswith(".pdf"):
                try:
                    data, metadata = _semantic_restore_csv(data, fname)
                except Exception as e:
                    logger.warning(f"CSV semantic restore failed: {e}")
                    metadata = None

            ds_id = _register_dataset(data, kind=kind, name=fname, metadata=metadata)

            if kind == "table":
                df = data
                # schema_memory 生成（CSV用）
                _csv_sm = None
                try:
                    _csv_ds = {"kind": "table", "data": df, "name": fname}
                    _csv_sm = _infer_schema_memory(_csv_ds)
                    # dataset に schema_memory を後付け登録
                    _get("datasets")[ds_id]["schema_memory"] = _csv_sm
                except Exception as e:
                    logger.warning(f"CSV schema_memory generation failed: {e}")

                _csv_summary = _build_schema_summary_text(_csv_sm) if _csv_sm else ""
                data_msg = (
                    f"📄 ファイル「{fname}」を読み込みました。\n\n"
                )
                if _csv_summary:
                    data_msg += f"> {_csv_summary.replace(chr(10), chr(10) + '> ')}\n\n"
                data_msg += (
                    f"- **種別:** 表データ\n"
                    f"- **サイズ:** {len(df)} 行 × {len(df.columns)} 列\n"
                    f"- **列:** {', '.join(df.columns.tolist()[:20])}"
                )
                if metadata:
                    data_msg += "\n\n" + _format_meta_message(metadata, fname)
            else:
                data_msg = (
                    f"📄 ファイル「{fname}」を読み込みました。\n\n"
                    f"- **データセットID:** {ds_id}\n"
                    f"- **種別:** テキストデータ\n"
                    f"- **文字数:** {len(data):,} 文字"
                )
                # PDFは一回限りの注意を追加
                if not _get("pdf_warned"):
                    _set("pdf_warned", True)
                    data_msg += (
                        "\n\n> ⚠️ **PDFは参考資料（要約・ポイント抽出）扱いです。**\n"
                        "> 統計分析・グラフ・セグメント分析には CSV / Excel をご利用ください。"
                    )
            df_registered = True
            # アップローダーをリセット
            _set("file_uploader_key", _get("file_uploader_key") + 1)
        except Exception as e:
            # 失敗時もキーをインクリメントしてアップローダーをリセット（無限ループ防止）
            _set("file_uploader_key", _get("file_uploader_key") + 1)
            _add_message(
                "assistant",
                f"⚠️ ファイルの読み込みに失敗しました: {e}",
            )
            return

    # --- テキストからデータ検出 ---
    if not df_registered and user_input:
        dtype = _detect_data_type(user_input)
        if dtype is not None:
            try:
                df = _text_to_dataframe(user_input, dtype)
                meta_for_text = None
                try:
                    df, meta_for_text = _semantic_restore_csv(df, "貼り付けデータ")
                except Exception:
                    pass
                ds_id = _register_dataset(df, kind="table", metadata=meta_for_text)
                data_msg = (
                    f"📊 データを読み込みました"
                    f"（{dtype.upper()}形式として検出）。\n\n"
                    f"- **データセットID:** {ds_id}\n"
                    f"- **サイズ:** {len(df)} 行 × {len(df.columns)} 列\n"
                    f"- **列:** {', '.join(df.columns.tolist())}"
                )
                if meta_for_text:
                    data_msg += "\n\n" + _format_meta_message(meta_for_text, "貼り付けデータ")
                df_registered = True
            except Exception as e:
                logger.warning(
                    f"Data detection succeeded but parse failed: {e}"
                )

    # データ登録メッセージ
    if df_registered and data_msg:
        entry = _active_dataset_entry()
        user_label = (
            user_input
            if user_input
            else f"[ファイルアップロード: {uploaded_file.name}]"
        )
        _add_message("user", user_label)

        extras: Dict[str, Any] = {}
        if entry and entry["kind"] in ("table", "excel"):
            extras["show_df"] = entry["data"]
        elif entry and entry["kind"] == "text":
            extras["show_text"] = entry["data"]

        # found.png をメッセージに永続化
        _found_mascot_dir = os.path.join(os.path.dirname(__file__), "assets", "mascots", "aiai")
        _found_mascot_path = os.path.join(_found_mascot_dir, "found.png")
        if os.path.isfile(_found_mascot_path):
            try:
                with open(_found_mascot_path, "rb") as _fm:
                    extras["found_mascot"] = _fm.read()
            except Exception:
                pass

        _add_message("assistant", data_msg, **extras)
        return

    # --- 「要約して」ショートカット: 直前回答を対象に要約 ---
    if user_input and not df_registered:
        import re as _re_shortcut
        _SUMMARIZE_PAT = _re_shortcut.compile(
            r"^(.*?(要約|まとめ|サマリ|ポイント|箇条書き).*(して|せよ|お願い|ください|しろ|くれ|頼む)|"
            r"(要約|まとめ|サマリ)$)",
            _re_shortcut.IGNORECASE,
        )
        if _SUMMARIZE_PAT.search(user_input.strip()):
            # 直前のassistantメッセージを探す
            _msgs = _get("messages") or []
            _last_assistant = None
            for _m in reversed(_msgs):
                if _m.get("role") == "assistant" and _m.get("content"):
                    _last_assistant = _m["content"]
                    break
            if _last_assistant:
                _add_message("user", user_input)
                try:
                    _sum_llm = _get_llm(temperature=0.1)
                    _sum_resp = _sum_llm.invoke([
                        {"role": "system", "content": (
                            "あなたは優秀な要約アシスタントです。"
                            "ユーザーの指示に従って、与えられた文章を要約してください。"
                            "指示がなければ200文字以内で要約してください。"
                        )},
                        {"role": "user", "content": (
                            f"【ユーザーの指示】\n{user_input}\n\n"
                            f"【要約対象の文章】\n{_last_assistant}"
                        )},
                    ])
                    _add_message("assistant", _sum_resp.content)
                except Exception as _se:
                    logger.warning(f"Summarize shortcut failed: {_se}")
                    _add_message("assistant", f"⚠️ 要約に失敗しました: {_se}")
                return
            # assistantメッセージが無い場合はそのまま通常処理へ

    # --- 質問として解析実行 ---
    if user_input:
        _add_message("user", user_input)
        entry = _active_dataset_entry()
        if entry is None:
            _add_message(
                "assistant",
                "⚠️ データセットがまだ読み込まれていません。\n\n"
                "チャットに CSV / TSV / 表データを貼り付けるか、\n"
                "📎 ファイル添付（CSV / Excel / PDF）から"
                "アップロードしてください。",
            )
            return

        # kind="text" の場合、統計/グラフ系の質問は拒否する
        _TEXT_GUARD_KEYWORDS = [
            "統計", "グラフ", "可視化", "セグメント", "ペルソナ",
            "集計", "平均", "傾向を見", "比較", "分布",
            "相関", "ヒストグラム", "棒グラフ", "折れ線",
        ]
        if entry["kind"] == "text" and any(
            kw in user_input for kw in _TEXT_GUARD_KEYWORDS
        ):
            _add_message(
                "assistant",
                "⚠️ **表データが必要です。**\n\n"
                "統計分析・グラフ・セグメント分析は CSV / Excel の表データに対してのみ実行できます。\n"
                "現在読み込まれているのはテキストデータ（PDF等）です。\n\n"
                "👉 CSV / Excel をアップロードするか、チャットに表データを貼り付けてください。",
            )
            return
        _execute_analysis(user_input, entry)


def _execute_analysis(question: str, entry: Dict[str, Any]):
    """解析を実行し、結果をメッセージ履歴に追加する。

    パイプラインは常に固定:
      1) schema_context → 1.5) 品質ゲート → 2) query_plan → 3) Python集計
      → 4) LLM文章化 → 5) RAG整合性チェック (use_rag=True時)
    ユーザー選択で切り替えない（1本化）。
    """

    # --- §13 会話要約メモの更新（解析実行前に最新化）---
    _update_conversation_summary()

    # --- forced_intent の取得（クイックアクション由来）---
    forced_intent = _get("forced_intent")

    # --- use_rag フラグ取得 ---
    use_rag = _get("rag_bridge")

    # --- 表データの場合: 常に意味理解型パイプライン ---
    if entry["kind"] in ("table", "excel"):
        try:
            # マスコット画像パス
            _mascot_dir = os.path.join(os.path.dirname(__file__), "assets", "mascots", "aiai")
            _mascot_paths = {
                "browsing":  os.path.join(_mascot_dir, "browsing.png"),
                "found":     os.path.join(_mascot_dir, "found.png"),
                "analyzing": os.path.join(_mascot_dir, "analyzing.png"),
                "success":   os.path.join(_mascot_dir, "success.png"),
                "error":     os.path.join(_mascot_dir, "error.png"),
            }

            # ステータス表示用コンテナ（in-place 更新）
            _mascot_slot = st.empty()
            _status_slot = st.empty()

            def _update_mascot(state: str, label: str):
                """マスコット画像 + テキストを in-place 更新する。"""
                _img_path = _mascot_paths.get(state, "")
                if _img_path and os.path.isfile(_img_path):
                    _mascot_slot.image(_img_path, width=120)
                _status_slot.markdown(f"**{label}**")

            # ファイル名を取得（ステータス表示用）
            _display_filename = entry.get("name") or entry.get("filename") or "データ"

            # 分析名を即座に表示
            _intent_label = "分析"
            if forced_intent:
                _fi_labels = {
                    "trend_summary":    "📊 傾向・推移分析",
                    "persona_segment":  "🧑\u200d🤝\u200d🧑 セグメント分析",
                    "strategy_suggest": "🧠 施策・戦略提案",
                    "general_analysis": "汎用分析",
                    "transform": "🔧 データ加工",
                }
                _intent_label = _fi_labels.get(forced_intent, forced_intent)
            _update_mascot("analyzing", f"📂 「{_display_filename}」の{_intent_label}を準備中…")

            status_container = st.status(
                f"🧠 「{_display_filename}」をAI解析中…", expanded=True,
            )
            with status_container:
                _update_mascot("analyzing", f"📋 「{_display_filename}」の分析計画を作成中…")
                st.write(f"📋 「{_display_filename}」の分析計画を作成中…")

                # --- §SP SchemaProfile 構築 ---
                _sm = entry.get("schema_memory") or {}
                _schema_profile = _build_schema_profile(entry, _sm)

                query_plan = _build_query_plan(
                    question, entry, forced_intent=forced_intent,
                )
                _set("last_query_plan", query_plan)

                # --- §DQR データ品質ゲート ---
                _qp_intent = query_plan.get("intent", "unknown")
                _active_df_qg = _active_df()
                if _active_df_qg is not None:
                    _quality_report = build_quality_report(
                        _active_df_qg, _schema_profile, _qp_intent, _sm,
                    )
                    # blocker があれば停止
                    if _quality_report["blockers"]:
                        _block_lines = ["## 🚫 データ品質チェック: 解析を中止しました\n"]
                        _block_lines.append("### ■ 致命的な問題\n")
                        for b in _quality_report["blockers"]:
                            _block_lines.append(f"- ❌ {b}")
                        if _quality_report["suggested_actions"]:
                            _block_lines.append("\n### ■ 推奨アクション\n")
                            for sa in _quality_report["suggested_actions"]:
                                _block_lines.append(f"- 💡 {sa}")
                        if _quality_report["warnings"]:
                            _block_lines.append("\n### ■ その他の注意\n")
                            for w in _quality_report["warnings"]:
                                _block_lines.append(f"- ⚠️ {w}")
                        _update_mascot("error", "🚫 データ品質チェックNG")
                        status_container.update(label="品質チェックNG", state="error")
                        _add_message("assistant", "\n".join(_block_lines))
                        return
                    # warning を result にマージ（後でLLMに渡す）
                    _quality_warnings = _quality_report.get("warnings", [])
                else:
                    _quality_warnings = []
                    _quality_report = {"quality_score": "pass", "blockers": [],
                                       "warnings": [], "suggested_actions": []}

                # --- resolve_best_metric_and_sheet（debug記録用）---
                _req_axes = ["prefecture", "year"] if _qp_intent in (
                    "strategy_suggest", "general_analysis",
                ) else []
                _metric_resolution = resolve_best_metric_and_sheet(
                    _schema_profile, _qp_intent, _req_axes, entry,
                )

                _update_mascot("analyzing", f"🔍 「{_display_filename}」のデータ集計中…")
                st.write(f"🔍 「{_display_filename}」のデータ集計中…")
                result = _execute_query_plan(query_plan, entry)
                _set("last_result", result)

                # --- §DX  二重実行チェック (topN断定系のみ) ---
                try:
                    result = _verify_topn_assertions(result, query_plan, entry)
                except Exception as _dx_err:
                    logger.warning("DualCheck pipeline error: %s", _dx_err)

                # §MISS-CLS: 候補を result に保存（不足分類で使用）
                result["_metric_candidates"] = _metric_resolution.get("candidates", [])

                # --- §v1.0 facts_cache に最新 facts を保存 ---
                _fc: Dict[str, Any] = {}
                if result.get("python_topn") is not None:
                    _fc["trend_facts"] = result.get("python_topn")
                if result.get("python_trend") is not None:
                    _fc["trend_facts"] = result.get("python_trend")
                if result.get("strategy_facts"):
                    _fc["strategy_facts"] = result["strategy_facts"]
                if result.get("segment_facts"):
                    _fc["segment_facts"] = result["segment_facts"]
                _set("facts_cache", _fc)

                # --- §v1.0 run_log にエントリ追記 ---
                import datetime as _dt_mod
                _run_entry = {
                    "ts": _dt_mod.datetime.now().isoformat(),
                    "question": question,
                    "intent": _qp_intent,
                    "used_sheet": result.get("used_sheet"),
                    "used_value_col": result.get("used_value_col"),
                    "applied_filters": result.get("applied_filters"),
                    "evidence_level": result.get("strategy_evidence_level", ""),
                    "metric_resolution": _metric_resolution.get("metric_selected", ""),
                }
                _cur_log = _get("run_log") or []
                _cur_log.append(_run_entry)
                _set("run_log", _cur_log)

                # 品質警告をマージ
                for _qw in _quality_warnings:
                    if _qw not in result.get("warnings", []):
                        result.setdefault("warnings", []).append(_qw)

                # --- §MISS: 欠損率警告の選択的マージ ---
                # selected_metric_col の欠損率のみ warnings に入れる
                # nonnull_ratio >= 0.90 なら矛盾防止のため欠損率警告を出さない
                _miss_details = _quality_report.get("missing_rate_details", [])
                _used_vc = result.get("used_value_col", "")
                _mq_data = result.get("_metric_quality") or {}
                _mq_nn = _mq_data.get("nonnull_ratio", 1.0) if _mq_data else 1.0
                if _miss_details:
                    # debug 用に全列情報を保持
                    result["_debug_missing_rate_details"] = _miss_details
                    # selected_metric_col のみ visible に出す (nonnull_ratio < 0.90 のときのみ)
                    if _used_vc and _mq_nn < 0.90:
                        for _md in _miss_details:
                            if _md["col"] == _used_vc:
                                _mw = _md["message"]
                                if _mw not in result.get("warnings", []):
                                    result.setdefault("warnings", []).append(_mw)

                # --- §SR  resolve_best_metric_and_sheet と実際の選択の整合チェック ---
                _actual_vc = result.get("used_value_col", "")
                _resolved_vc = _metric_resolution.get("metric_col", "")
                _resolved_sel = _metric_resolution.get("metric_selected", "")
                if (
                    _resolved_vc
                    and _actual_vc
                    and _resolved_vc != _actual_vc
                    and _resolved_sel in ("asr", "asrW", "asrJ", "rate")
                    and _classify_metric_type(_actual_vc) == "count"
                ):
                    # SchemaProfile が rate/asr を推奨しているのに count で実行された
                    _sr_warn = (
                        f"SchemaProfile推奨: {_resolved_vc}({_resolved_sel}) "
                        f"→ 実際: {_actual_vc}(count)。"
                        f"率/ASR列が使用可能ですが軸互換性の制約で件数列を使用しています。"
                    )
                    result.setdefault("warnings", []).append(_sr_warn)
                    # evidence_level を count-only として medium 以下に修正
                    _cur_ev = result.get("strategy_evidence_level", "")
                    if _cur_ev == "strong":
                        result["strategy_evidence_level"] = "medium"
                        result["evidence_note"] = (
                            "※ 率/ASR列が存在しますが軸互換性の制約により件数ベースで分析。"
                            "人口補正前の参考分析"
                        )

                # debug: metric_resolution / schema_profile / quality_report
                result["_debug_metric_resolution"] = _metric_resolution
                result["_debug_schema_profile"] = {
                    "available_axes": _schema_profile.get("available_axes"),
                    "available_metrics": _schema_profile.get("available_metrics"),
                }
                result["_debug_quality_report"] = _quality_report

                # --- §EF-RAG  Evidence-first RAG: 回答生成前にRAG証拠を先行取得 ---
                _rag_evidence_block = ""
                _rag_evidence_list: List[Dict[str, Any]] = []
                if use_rag:
                    _rag_sel_docs = _get("rag_selected_docs") or []
                    if _rag_sel_docs:
                        result["_rag_selected_docs"] = _rag_sel_docs
                    try:
                        _update_mascot("analyzing", "📚 Evidence-first: 社内RAG証拠を先行取得中…")
                        st.write("📚 社内RAG証拠を先行取得中…")
                        _ef_queries = _build_rag_search_queries(result, _qp_intent)
                        from rag_direct import direct_ask as _ef_direct_ask, _ensure_db as _ef_ensure_db
                        _ef_ensure_db()
                        for _efq in _ef_queries[:3]:
                            try:
                                _ef_resp = _ef_direct_ask(question=_efq, mode="search")
                                if _ef_resp and _ef_resp.get("status") in ("success", "cached"):
                                    for _ef_src in _ef_resp.get("sources", []):
                                        _rag_evidence_list.append({
                                            "source": _ef_src.get("document", "不明"),
                                            "quote": _ef_src.get("quote", ""),
                                            "context": _ef_src.get("context_text", ""),
                                        })
                                    # RAG回答も証拠に
                                    _ef_answer = _ef_resp.get("answer", "")
                                    if _ef_answer:
                                        _rag_evidence_list.append({
                                            "source": "RAG回答",
                                            "quote": _ef_answer[:200],
                                            "context": _ef_answer[:500],
                                        })
                            except Exception as _efex:
                                logger.warning(f"EF-RAG query failed: {_efex}")
                        # ユーザー選択ドキュメントも証拠に追加
                        for _sd in _rag_sel_docs:
                            _rag_evidence_list.append({
                                "source": _sd.get("title", "不明"),
                                "quote": _sd.get("content", "")[:200],
                                "context": _sd.get("full_content", "")[:500],
                            })
                        # 証拠ブロック構築
                        if _rag_evidence_list:
                            _ef_parts = ["【社内RAG証拠集合（Evidence-first）】"]
                            for _ei, _ev in enumerate(_rag_evidence_list[:8], 1):
                                _ef_parts.append(
                                    f"  [{_ei}] 出典: {_ev['source']}\n"
                                    f"      引用: {_ev['quote']}"
                                )
                            _ef_parts.append(
                                "❗上記証拠集合にない事実を断定してはいけない。"
                                "証拠がない主張は「※RAG未検証」と明記すること。\n"
                            )
                            _rag_evidence_block = "\n".join(_ef_parts) + "\n\n"
                        result["_rag_evidence"] = _rag_evidence_list
                    except Exception as _ef_err:
                        logger.warning(f"Evidence-first RAG failed: {_ef_err}")

                _update_mascot("analyzing", f"📝 「{_display_filename}」の回答を生成中…")
                st.write(f"📝 「{_display_filename}」の回答を生成中…")
                answer = _render_answer(
                    question, query_plan, result,
                    rag_evidence_block=_rag_evidence_block,
                )
                _strategy_insufficient = _is_strategy_insufficient(result)
                _strategy_det_mode = bool(result.get("_deterministic_strategy_mode"))
                _skip_post_refine = _strategy_insufficient or _strategy_det_mode

                # --- §14 3ステップ品質チェック (表データ・常時ON) ---
                if not _skip_post_refine:
                    _update_mascot("analyzing", f"🔍 品質チェック中…")
                    st.write("🔍 品質チェック中（検証中→仕上げ中）…")
                    answer = _apply_quality_review(question, answer, result)

                # --- 提案品質強化: count-only制約 + 根拠リンク強制 ---
                if result.get("intent") == "strategy_suggest" and not _skip_post_refine:
                    answer = _apply_count_only_constraint_post(answer, result)
                    answer = _enforce_proposal_evidence_links(answer, result)
                answer = _polish_answer_structure(answer)

                # --- §CT  Claim根拠トレーサ ---
                _claim_report = None
                if not _skip_post_refine:
                    try:
                        _rag_ev_for_trace = result.get("_rag_evidence", [])
                        answer, _claim_report = _trace_claims(
                            answer, result, rag_evidence=_rag_ev_for_trace,
                        )
                        result["_claim_trace"] = _claim_report
                    except Exception as _ct_err:
                        logger.warning("ClaimTracer error: %s", _ct_err)

                # --- §KPI  精度KPI計測 ---
                if not _skip_post_refine:
                    try:
                        _precision_kpi = _compute_precision_kpi(
                            answer, result, claim_report=_claim_report,
                        )
                        result["_precision_kpi"] = _precision_kpi
                        _store_precision_kpi(_precision_kpi)

                        # --- 最終品質ゲート: 下限未達なら1回だけ再生成 ---
                        _need_retry, _retry_reasons = _needs_final_quality_retry(_precision_kpi)
                        if _need_retry and not result.get("_final_quality_retry_done"):
                            result["_final_quality_retry_done"] = True
                            answer = _final_quality_refine(
                                question=question,
                                answer=answer,
                                result=result,
                                fail_reasons=_retry_reasons,
                            )
                            # 再評価
                            answer, _claim_report = _trace_claims(
                                answer,
                                result,
                                rag_evidence=result.get("_rag_evidence", []),
                            )
                            result["_claim_trace"] = _claim_report
                            _precision_kpi = _compute_precision_kpi(
                                answer,
                                result,
                                claim_report=_claim_report,
                            )
                            result["_precision_kpi"] = _precision_kpi
                            _store_precision_kpi(_precision_kpi)

                        # --- 未検証数値ゲート: 1件でも残れば最終再生成を強制 ---
                        _need_unv_retry, _unv_reasons = _needs_unverified_retry(_claim_report)
                        if _need_unv_retry and not result.get("_unverified_retry_done"):
                            result["_unverified_retry_done"] = True
                            answer = _final_quality_refine(
                                question=question,
                                answer=answer,
                                result=result,
                                fail_reasons=_unv_reasons,
                            )
                            if result.get("intent") == "strategy_suggest":
                                answer = _apply_count_only_constraint_post(answer, result)
                                answer = _enforce_proposal_evidence_links(answer, result)
                            answer = _polish_answer_structure(answer)
                            answer, _claim_report = _trace_claims(
                                answer,
                                result,
                                rag_evidence=result.get("_rag_evidence", []),
                            )
                            result["_claim_trace"] = _claim_report
                            _precision_kpi = _compute_precision_kpi(
                                answer,
                                result,
                                claim_report=_claim_report,
                            )
                            result["_precision_kpi"] = _precision_kpi
                            _store_precision_kpi(_precision_kpi)
                    except Exception as _kpi_err:
                        logger.warning("PrecisionKPI error: %s", _kpi_err)

                # --- §RAG-CC  RAG 整合性チェック (use_rag=True 時のみ) ---
                rag_section = ""
                rag_compare_section = ""
                if use_rag:

                    # facts が揃っているかチェック（insufficient なら RAG チェックしない）
                    _ev_level = result.get("strategy_evidence_level", "")
                    _has_enough_facts = (
                        _ev_level != "insufficient"
                        and (result.get("python_topn") or result.get("python_trend")
                             or result.get("strategy_facts"))
                    )
                    if _has_enough_facts:
                        _update_mascot("analyzing",
                                       f"📚 社内RAGとの整合性チェック中…")
                        st.write("📚 社内RAGとの整合性チェック中…")
                        try:
                            rag_validation = run_rag_consistency_check(result, _qp_intent)
                            rag_section = _format_rag_validation_section(rag_validation)
                        except Exception as e:
                            logger.warning(f"RAG consistency check failed: {e}")
                            rag_section = (
                                "\n\n---\n### 📚 社内RAG整合性チェック\n"
                                f"⚠️ チェック中にエラーが発生しました: {e}"
                            )

                        # --- §RAG-COMPARE  RAG比較・照合・補強 (strategy_suggest 後段統合) ---
                        _update_mascot("analyzing",
                                       f"📚 社内RAG知見との比較・統合中…")
                        st.write("📚 社内RAG知見との比較・統合中…")
                        try:
                            from rag_compare import compare_analysis_with_rag, format_rag_compare_section
                            _rag_compare_result = compare_analysis_with_rag(
                                result, _qp_intent, question,
                            )
                            # result に RAG比較結果を保存（3キー追加）
                            result["rag_evidence"] = _rag_compare_result.get("rag_evidence", [])
                            result["rag_consistency"] = _rag_compare_result.get("rag_consistency", {})
                            result["integrated_insight"] = _rag_compare_result.get("integrated_insight", "")
                            rag_compare_section = format_rag_compare_section(_rag_compare_result)

                            # --- RAG重み付け統合: 提案順を軽く最適化 ---
                            if result.get("intent") == "strategy_suggest" and not _skip_post_refine:
                                answer = _reorder_proposals_by_rag_signal(answer, result)
                                # 順序変更後も根拠IDを必ず維持
                                answer = _enforce_proposal_evidence_links(answer, result)
                            answer = _polish_answer_structure(answer)
                        except Exception as e:
                            logger.warning(f"RAG compare failed: {e}")
                            rag_compare_section = (
                                "\n\n---\n### 📚 RAG比較・統合\n"
                                f"⚠️ RAG比較処理中にエラーが発生しました: {e}"
                            )
                    else:
                        # --- ④ RAGスキップ時の丁寧な説明 ---
                        _skip_reasons = []
                        if _ev_level == "insufficient":
                            _skip_reasons.append("根拠レベルが insufficient（データ不足）のため")
                        if not (result.get("python_topn") or result.get("python_trend")):
                            _skip_reasons.append("集計結果（ランキング・推移データ）が空のため")
                        if not result.get("strategy_facts"):
                            _skip_reasons.append("施策根拠ファクトが未抽出のため")
                        _skip_reason_text = "、".join(_skip_reasons) if _skip_reasons else "解析ファクトが不十分なため"
                        rag_section = (
                            "\n\n---\n### 📚 社内RAG整合性チェック\n"
                            f"⚠️ {_skip_reason_text}、RAG整合性チェックはスキップされました。\n\n"
                            "**改善するには:**\n"
                            "- 📎 追加データ（率/ASR、人口データ等）をアップロードする\n"
                            "- 🔗 複数データセットを結合して根拠レベルを上げる\n"
                            "- 💬 別の分析角度（傾向分析やセグメント分析）を試してみる"
                        )

            _update_mascot("success", f"🎉 「{_display_filename}」の解析が完了しました")
            status_container.update(label=f"「{_display_filename}」解析完了", state="complete")

            # --- 成功マスコット画像をメッセージに埋め込む（消えないように）---
            _success_mascot_bytes = None
            _success_img_path = _mascot_paths.get("success", "")
            if _success_img_path and os.path.isfile(_success_img_path):
                try:
                    with open(_success_img_path, "rb") as _sf:
                        _success_mascot_bytes = _sf.read()
                except Exception:
                    pass

            # モードラベル
            intent_labels = {
                "topn":             "TOP N ランキング",
                "topn_trend":       "TOP N 年次推移",
                "trend":            "推移分析",
                "compare":          "比較分析",
                "summary":          "概要分析",
                "distribution":     "分布分析",
                "trend_summary":    "📊 傾向・推移分析",
                "persona_segment":  "🧑\u200d🤝\u200d🧑 セグメント分析",
                "strategy_suggest": "🧠 施策・戦略提案",
                "general_analysis": "汎用分析",
                "transform": "🔧 データ加工",
            }
            mode_label = intent_labels.get(
                query_plan.get("intent"), "汎用分析",
            )

            # --- 指標選択情報をヘッダーに付加 ---
            _sel_metric = result.get("selected_metric")
            _metric_type_labels = {
                "asr": "罹患率指標（ASR）",
                "asrW": "罹患率指標（ASR-W）",
                "asrJ": "罹患率指標（ASR-J）",
                "rate": "罹患率指標",
                "count": "医療需要量参考指標",
            }
            metric_header = ""
            if _sel_metric:
                _mt_label = _metric_type_labels.get(
                    _sel_metric["type"], _sel_metric["type"],
                )
                _sel_col_disp = _display_metric_name(_sel_metric.get("col", ""))
                metric_header = f"\n\n> 📏 **使用指標:** {_sel_col_disp}（{_mt_label}）"
                if _sel_metric.get("upgraded"):
                    metric_header += (
                        f"\n> ✅ 指標自動切替: "
                        f"{result.get('metric_upgrade_reason', '')}"
                    )

            # --- 根拠レベル表示 (v1.0 4段階方式) ---
            _ev_level = result.get("strategy_evidence_level", "")
            evidence_header = ""
            if _ev_level:
                _ev_icons = {
                    "strong":       "📊 根拠レベル: **strong** 🟢",
                    "medium":       "📊 根拠レベル: **medium** 🟡",
                    "weak":         "📊 根拠レベル: **weak** 🔶",
                    "insufficient": "📊 根拠レベル: **insufficient** 🔴",
                }
                evidence_header = f"\n\n> {_ev_icons.get(_ev_level, _ev_level)}"
                if result.get("evidence_note"):
                    evidence_header += f"\n> {result['evidence_note']}"
                if result.get("asr_axis_incompat_note"):
                    evidence_header += (
                        f"\n> ⚠️ {result['asr_axis_incompat_note']}"
                    )
                if result.get("population_recommendation"):
                    evidence_header += (
                        f"\n> 💡 {result['population_recommendation']}"
                    )

            # --- §MSS-HDR: metric_switch_status を常時表示 ---
            _mss_hdr = ""
            _mss = result.get("metric_switch_status")
            if _mss:
                _mss_st = _mss.get("status", "success")
                _mss_col = _mss.get("selected_metric_col", "?")
                _mss_type = _mss.get("selected_metric_type", "?")
                _mss_sheet = _mss.get("selected_metric_sheet", "?")
                _mss_icon = {"success": "✅", "fallback": "⚠️", "blocked": "⛔"}.get(_mss_st, "ℹ️")
                _mss_hdr = (
                    f"\n\n> {_mss_icon} **指標選択:** {_mss_col}（{_mss_type}）"
                    f" / metric_switch_status=**{_mss_st}**"
                )
                _br = _normalize_blocked_reasons(_mss.get("blocked_reason", []))
                if _br and _mss_st in ("fallback", "blocked"):
                    _mss_hdr += f"：{'；'.join(_br)}"
                # original_metric_col と異なる場合のみ切替元を表示
                _orig_col = _mss.get("original_metric_col", "")
                if _orig_col and _orig_col != _mss_col:
                    _mss_hdr += f"\n> 🔄 切替元: {_orig_col}"

            # --- §10 推奨モード冒頭表示 ---
            _domain_mode = _infer_analysis_mode(entry)
            _domain_label = _MODE_LABELS.get(_domain_mode, "汎用データサイエンス")
            _recommend_line = f"> 🏷️ 推奨モード: **{_domain_label}**"

            # --- 最終出力直前の強制整形（提案根拠ID + count-only制約） ---
            if (
                result.get("intent") == "strategy_suggest"
                and not _is_strategy_insufficient(result)
                and not result.get("_deterministic_strategy_mode")
            ):
                answer = _apply_count_only_constraint_post(answer, result)
                answer = _enforce_proposal_evidence_links(answer, result)
            answer = _polish_answer_structure(answer)

            full_answer = (
                f"**分析モード：{mode_label}**\n"
                f"{_recommend_line}"
                f"{metric_header}{evidence_header}{_mss_hdr}\n\n{answer}"
            )

            # --- RAG 整合性チェック結果を付加 ---
            if rag_section:
                full_answer += rag_section

            # --- RAG 比較・照合・補強結果を付加 (3セクション) ---
            if rag_compare_section:
                full_answer += rag_compare_section

            # --- 品質レポートサマリ（suggested_actions があれば末尾に追加）---
            if (
                _quality_report.get("suggested_actions")
                and not _is_strategy_insufficient(result)
                and not result.get("_deterministic_strategy_mode")
            ):
                _qa_lines = ["\n\n---\n### 💡 データ品質向上の提案\n"]
                for sa in _quality_report["suggested_actions"]:
                    _qa_lines.append(f"- {sa}")
                full_answer += "\n".join(_qa_lines)

            # Debug info (dev_mode 時のみ表示)
            if _get("dev_mode"):
                debug_lines = [
                    f"🔧 使用シート: {result.get('used_sheet')}",
                    f"🔧 使用列: {result.get('used_value_col')}",
                    f"🔧 フィルタ: {result.get('applied_filters')}",
                    f"🔧 対象年: {result.get('year_used')}",
                    f"🔧 rank_scope: {result.get('rank_scope')}",
                    f"🔧 rank_year: {result.get('rank_year')}",
                    f"🔧 フィルタ後行数: {result.get('total_rows_after_filter')}",
                    f"🔧 metric_resolution: {_metric_resolution.get('metric_selected', '?')} "
                    f"→ {_metric_resolution.get('metric_col', '?')} "
                    f"({_metric_resolution.get('metric_reason', '')})",
                    f"🔧 quality_score: {_quality_report.get('quality_score', '?')}",
                ]
                # strategy_debug_meta があれば表示
                _sdm = result.get("strategy_debug_meta")
                if _sdm:
                    debug_lines.append("--- strategy_debug_meta ---")
                    for _dk, _dv in _sdm.items():
                        debug_lines.append(f"  {_dk}: {_dv}")
                if result.get("warnings"):
                    debug_lines.append(
                        f"⚠️ 警告: {'; '.join(result['warnings'])}"
                    )
                full_answer += "\n\n---\n" + "\n".join(debug_lines)

            # §MQ-UI: データ品質統計 — full_answer に埋め込まず extra フィールドで保持
            #   表示は _render_messages() で dev_mode 時のみ
            _mq_debug = result.get("_metric_quality") or {}
            _mq_debug_text = ""
            if _mq_debug:
                _mq_debug_text = _format_metric_quality_debug(_mq_debug)
            else:
                # 個別計算（_metric_quality が strategy 以外のパスで未設定の場合）
                _active = result.get("_active_df")
                _vc = result.get("used_value_col")
                if _active is not None and _vc and _vc in _active.columns:
                    _dbg_axes = result.get("axes") or {}
                    _key_cols_dbg = [v for k, v in _dbg_axes.items() if k != "year" and v]
                    _year_col_dbg = _dbg_axes.get("year")
                    _mq_debug = _compute_metric_quality(
                        _active, _vc,
                        key_cols=_key_cols_dbg or None,
                        year_col=_year_col_dbg,
                    )
                    result["_metric_quality"] = _mq_debug
                    _mq_debug_text = _format_metric_quality_debug(_mq_debug)
            # NOTE: _mq_debug_text は _add_message() の extra として渡し、
            #       _render_messages() 側で dev_mode 判定して表示する

            # §GN-UI: 粒度正規化情報 — full_answer に埋め込まず extra で保持
            _gn_info = result.get("_grain_normalize_info")
            _gn_text = ""
            if _gn_info and _gn_info.get("grain_fix"):
                _gn_lines = [
                    f"- **正規化前 n_categories:** {_gn_info.get('original_n_categories')}",
                    f"- **正規化前 grain_level:** {_gn_info.get('original_grain_level')}",
                    f"- **正規化後 n_categories:** {_gn_info.get('normalized_n_categories')}",
                    f"- **除外された次元:** {', '.join(_gn_info.get('excess_cols_removed', []))}",
                    f"- **集約方法:** {_gn_info.get('agg_method')}",
                ]
                _gn_text = "\n".join(_gn_lines)

            # Chart from result
            chart_bytes = None
            if result.get("python_topn"):
                try:
                    fig = _generate_chart_from_result(query_plan, result)
                    if fig is not None:
                        chart_bytes = _fig_to_png_bytes(fig)
                        plt.close(fig)
                except Exception as e:
                    logger.warning(f"Chart from result error: {e}")

            # CSV
            csv_data = None
            if result.get("table") is not None:
                try:
                    csv_data = result["table"].to_csv(index=False)
                except Exception:
                    pass

            _add_message(
                "assistant",
                full_answer,
                chart_bytes=chart_bytes,
                csv_data=csv_data,
                success_mascot=_success_mascot_bytes,
                metric_quality_text=_mq_debug_text,
                grain_normalize_text=_gn_text,
            )
            # rerun 後に表示されるよう session state 経由でキューイング
            _set("_pending_toast", ("🎉 解析が完了しました！", "🎉"))
            return

        except Exception as e:
            logger.error(f"Analysis pipeline failed: {e}")
            try:
                _update_mascot("error", f"⚠️ エラー: {e}")
            except Exception:
                pass
            _add_message(
                "assistant",
                f"⚠️ 解析中にエラーが発生しました: {e}",
            )
            return

    # --- テキストデータ (PDF等) の場合: レガシーパイプライン ---
    mode = _infer_analysis_mode(entry)

    status_container = st.status("解析中…", expanded=True)
    progress_msgs = []

    def progress_cb(label: str, step: int):
        progress_msgs.append(label)
        status_container.update(label=label)
        status_container.write(f"ステップ {step}/3: {label}")

    try:
        with status_container:
            answer = run_analysis(
                question, entry, mode, True, progress_cb,
            )
        status_container.update(label="解析完了", state="complete")
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        status_container.update(label="エラー", state="error")
        _add_message(
            "assistant",
            f"⚠️ 解析中にエラーが発生しました: {e}",
        )
        return

    mode_label = _MODE_LABELS.get(mode, "汎用分析")
    _domain_label_txt = _MODE_LABELS.get(mode, "汎用データサイエンス")
    full_answer = (
        f"**分析モード：{mode_label}**\n"
        f"> 🏷️ 推奨モード: **{_domain_label_txt}**\n\n{answer}"
    )

    _add_message("assistant", full_answer)
    # rerun 後に表示されるよう session state 経由でキューイング
    _set("_pending_toast", ("🎉 解析が完了しました！", "🎉"))


# ===========================================================================
# §1  メインUI描画
# ===========================================================================

def render_analysis_page():
    """
    ポータルに組み込む関数。app.py から呼び出す。
    単体ページとしても動作する。
    """
    _init_session()

    # --- §UX: toast キュードレイン (st.rerun() 後に表示させるため先頭で処理) ---
    _pt = _get("_pending_toast")
    if _pt is not None:
        _set("_pending_toast", None)
        try:
            st.toast(_pt[0], icon=_pt[1])
        except Exception:
            pass

    # --- サイドバー (データセット一覧・切替・リセットのみ) ---
    _render_sidebar()

    # --- マスコット & 説明 ---
    mascot_dir = Path(__file__).parent / "assets" / "mascots" / "aiai"
    mascot_col, info_col = st.columns([1, 4])
    with mascot_col:
        mascot_img = None
        for ext in [".gif", ".png", ".webp"]:
            p = mascot_dir / f"idle{ext}"
            if p.exists():
                mascot_img = str(p)
                break
        if mascot_img:
            st.image(mascot_img, width=120, caption="あいあい")
    with info_col:
        st.info(
            "**なんでも解析さん** — 表データを貼り付けるだけでAIが解析します。\n\n"
            "📊 **主な使い方:** CSV / Excel / 表データをチャットに貼り付けるか、"
            "下の 📎 ファイル添付 からアップロードしてください。\n\n"
            "🤖 AIがデータの意味を自動理解し、品質チェック付きで分析します。\n\n"
            "📄 **PDF:** 要約・ポイント抽出のみ対応。"
            "統計分析 / グラフ / セグメントには CSV / Excel を推奨します。"
        )

    # --- §13 RAG ブリッジ ---
    _set(
        "rag_bridge",
        st.checkbox(
            "☑ RAG知識も参照して提案する",
            value=_get("rag_bridge"),
            key=_sk("rag_toggle"),
            help="社内文書RAGの知識と組み合わせて提案します。",
        ),
    )

    # --- §16 RAGブリッジ候補選択UI (SPEC §16.3) ---
    if _get("rag_bridge"):
        _rag_ui_container = st.container()
        with _rag_ui_container:
            _rag_selected = _get("rag_selected_docs") or []
            _rag_candidates = _get("rag_search_results") or []
            _rag_cols = st.columns([3, 1])
            with _rag_cols[0]:
                _rag_query = st.text_input(
                    "引用したい社内データのキーワード",
                    placeholder="例: 営業方針、経営計画、対応マニュアル",
                    key=_sk("rag_search_input"),
                )
            with _rag_cols[1]:
                _rag_search_btn = st.button(
                    "🔍 社内資料を探す",
                    key=_sk("rag_search_btn"),
                    use_container_width=True,
                )
            if _rag_search_btn and _rag_query:
                try:
                    from rag_direct import direct_ask
                    _rag_result = direct_ask(_rag_query, mode="search")
                    if _rag_result is None:
                        st.warning("RAG検索結果が取得できませんでした。ベクトルDBが未構築の可能性があります。")
                    else:
                        _rag_sources = _rag_result.get("sources", [])
                        _candidates = []
                        for _src in _rag_sources:
                            _candidates.append({
                                "title": _src.get("document", "不明"),
                                "content": _src.get("context_text", "")[:300],
                                "metadata": {"source": _src.get("document", ""), "page": _src.get("page")},
                                "full_content": _src.get("context_text", ""),
                            })
                        # RAG回答本文もトップに追加（解析への注入用）
                        _rag_answer = _rag_result.get("answer", "")
                        if _rag_answer:
                            _candidates.insert(0, {
                                "title": "📝 RAG回答（AI要約）",
                                "content": _rag_answer[:300],
                                "metadata": {"source": "RAG回答", "type": "answer"},
                                "full_content": _rag_answer,
                            })
                        _set("rag_search_results", _candidates)
                        _rag_candidates = _candidates
                except Exception as e:
                    st.warning(f"RAG検索に失敗しました: {e}")

            # 候補カード表示
            if _rag_candidates:
                st.caption(f"📚 候補 {len(_rag_candidates)} 件")
                for _ci, _cand in enumerate(_rag_candidates):
                    _already = any(
                        s.get("title") == _cand["title"]
                        for s in _rag_selected
                    )
                    with st.expander(
                        f"{'✅' if _already else '📄'} {_cand['title']}",
                        expanded=False,
                    ):
                        st.markdown(_cand["content"][:200] + "…")
                        if not _already:
                            if st.button(
                                "📌 これを使う",
                                key=f"{_sk('rag_use')}_{_ci}",
                            ):
                                _rag_selected.append(_cand)
                                _set("rag_selected_docs", _rag_selected)
                                st.rerun()
                if st.button("🔄 別候補を探す", key=_sk("rag_search_more")):
                    _set("rag_search_results", [])
                    st.rerun()

            # 選択済み一覧（目立つ表示）
            if _rag_selected:
                st.markdown(
                    f'<div style="background: linear-gradient(135deg, #1a237e 0%, #283593 100%); '
                    f'color: #ffffff; padding: 12px 16px; border-radius: 8px; '
                    f'margin: 8px 0; border-left: 4px solid #ffd600;">'
                    f'<span style="font-size: 1.1em; font-weight: bold;">'
                    f'📌 選択済み文書 ({len(_rag_selected)} 件)'
                    f'</span><br>'
                    f'<span style="font-size: 0.85em; opacity: 0.9;">'
                    f'解析時にこれらの社内資料を参照します</span></div>',
                    unsafe_allow_html=True,
                )
                for _si, _sdoc in enumerate(_rag_selected):
                    _sc = st.columns([4, 1])
                    with _sc[0]:
                        st.markdown(
                            f'<div style="background: #e8eaf6; padding: 6px 12px; '
                            f'border-radius: 6px; margin: 2px 0;">'
                            f'📄 <b>{_sdoc["title"]}</b></div>',
                            unsafe_allow_html=True,
                        )
                    with _sc[1]:
                        if st.button("✖", key=f"{_sk('rag_rm')}_{_si}"):
                            _rag_selected.pop(_si)
                            _set("rag_selected_docs", _rag_selected)
                            st.rerun()

    # --- 📎 ファイル添付 (常時表示・折りたたみなし) ---
    # 追加データ投入モードの場合はハイライト表示
    _is_supplementary = _get("supplementary_upload")
    if _is_supplementary:
        st.info(
            "📎 **追加データ投入モード**\n\n"
            "不足しているデータ（率/ASR、人口データ等）を含むファイルを"
            "アップロードしてください。\n"
            "アップロード後、既存データと自動結合して再分析できます。",
            icon="📎",
        )
        _cancel_cols = st.columns([3, 1])
        with _cancel_cols[1]:
            if st.button("✖ キャンセル", key=_sk("cancel_supplementary")):
                _set("supplementary_upload", False)
                st.rerun()

    uploaded_file = st.file_uploader(
        "📎 追加ファイルを添付" if _is_supplementary else "📎 ファイルを添付（CSV / Excel / PDF）",
        type=["csv", "xlsx", "xls", "pdf"],
        key=f"{_sk('file_upload')}_{_get('file_uploader_key')}",
        help=(
            "CSV・Excel は表データとして統計 / グラフ / セグメント分析が可能です。\n"
            "PDF はテキスト抽出して要約・ポイント抽出のみ行います。"
            "（統計 / グラフ / セグメントには CSV / Excel を推奨）"
        ),
    )

    # --- §8.1 複数ファイル宣言 (SPEC: 勝手に結合しない) ---
    if not _is_supplementary:
        _mf_col1, _mf_col2 = st.columns([1, 3])
        with _mf_col1:
            _multi_file = st.checkbox(
                "📁 複数ファイルあり",
                value=_get("multi_file_mode"),
                key=_sk("multi_file_toggle"),
                help="ONにすると、複数ファイルを個別に管理します。自動結合は行われません。",
            )
            if _multi_file != _get("multi_file_mode"):
                _set("multi_file_mode", _multi_file)
        with _mf_col2:
            if _multi_file:
                st.caption("📌 ファイルは個別に保持されます。結合したい場合はサイドバーから操作してください。")

    st.divider()

    # --- §4 クイックアクション (データ存在時のみ、表データのみ対応) ---
    entry = _active_dataset_entry()
    quick_question = None

    # 解析中ファイル名を表示（データセットが選択されている場合）
    if entry is not None:
        _disp_fn = entry.get("name") or entry.get("filename")
        if _disp_fn:
            st.caption(f"📂 このファイルを解析中です：**{_disp_fn}**")

        # --- §v1.0 §6 データセット情報サマリ (メインビュー) ---
        _sm_info = entry.get("schema_memory") or {}
        _sm_axes = _sm_info.get("axes", {})
        _sm_sheets = _sm_info.get("sheets", {})
        _info_parts: List[str] = []
        # 利用指標
        _all_vc: List[str] = []
        for _si in _sm_sheets.values():
            _all_vc.extend(_si.get("value_cols", [])[:3])
        if _all_vc:
            _unique_vc = list(dict.fromkeys(_all_vc))[:4]
            _vc_display = [f"{vc}({_classify_metric_type(vc)})" for vc in _unique_vc]
            _info_parts.append("📏 指標: " + ", ".join(_vc_display))
        # 利用可能軸
        _ax_labels_info = {"prefecture": "地域", "year": "年次", "sex": "性別",
                           "age": "年齢", "site": "部位"}
        _avail_ax = [_ax_labels_info.get(a, a) for a in _sm_axes if _sm_axes.get(a)]
        if _avail_ax:
            _info_parts.append("📐 軸: " + ", ".join(_avail_ax))
        # 行数
        _df_main = _active_df()
        if _df_main is not None:
            _info_parts.append(f"📋 {len(_df_main):,}行 × {len(_df_main.columns)}列")
        if _info_parts:
            st.caption(" ｜ ".join(_info_parts))

    if entry is not None:
        if entry["kind"] in ("table", "excel"):
            qa_cols = st.columns(len(_QUICK_ACTIONS))
            for i, (label, hint, template_q, forced_intent) in enumerate(_QUICK_ACTIONS):
                with qa_cols[i]:
                    if st.button(
                        label,
                        key=f"{_sk('qa')}_{hint}",
                        use_container_width=True,
                    ):
                        _set("mode_hint", hint)
                        _set("forced_intent", forced_intent)
                        # クイックアクションはテンプレ挿入のみ。自動実行しない。
                        st.session_state[_sk("chat_input")] = template_q
                        # st.rerun() の後でも表示できるよう session state 経由でキュー
                        _set("_pending_toast", (
                            "📝 テンプレを入力欄に挿入しました（編集して送信してください）",
                            "✍️",
                        ))
                        st.rerun()
        else:
            st.info(
                "📄 テキストデータ（PDF等）が読み込まれています。\n"
                "クイック分析（傾向・ペルソナ・施策）は表データのみ対応です。\n"
                "統計分析・グラフ・セグメントが必要な場合は CSV / Excel をアップロードしてください。",
                icon="ℹ️",
            )

    # --- チャット履歴表示 ---
    _render_messages()

    # --- 結合確認 UI (pending_merge_confirm) ---
    _pmc = _get("pending_merge_confirm")
    if _pmc is not None:
        _pmc_ids = _pmc.get("dataset_ids", [])
        st.info(
            f"📎 **データ結合の確認**\n\n"
            f"{len(_pmc_ids)} 件のデータセットを結合しますか？",
            icon="🔗",
        )
        _pmc_c1, _pmc_c2, _pmc_c3 = st.columns(3)
        with _pmc_c1:
            if st.button("✅ 全件結合する", key=_sk("pmc_merge_all"), type="primary"):
                new_id = _merge_datasets(_pmc_ids)
                _set("pending_merge_confirm", None)
                if new_id:
                    _add_message("assistant", f"🔗 **データ結合完了** — {len(_pmc_ids)} 件を結合しました。")
                else:
                    _add_message("assistant", "⚠️ 結合に失敗しました。サイドバーから個別に結合をお試しください。")
                st.rerun()
        with _pmc_c2:
            if st.button("🔧 サイドバーで選択", key=_sk("pmc_sidebar")):
                _set("pending_merge_confirm", None)
                st.rerun()
        with _pmc_c3:
            if st.button("❌ 結合しない", key=_sk("pmc_cancel")):
                _set("pending_merge_confirm", None)
                _add_message("assistant", "結合をキャンセルしました。各データセットは個別に保持されています。")
                st.rerun()

    # --- §MAP マッピングすり合わせ UI ---
    _pmr = _get("pending_mapping_review")
    if _pmr is not None:
        st.subheader("📋 AIが推論したデータマッピング")
        st.caption(
            "AIがデータの列名・データ型・役割を自動推論しました。"
            "必要に応じて修正し、「確定する」を押してください。"
        )

        # 推論サマリー表示
        _pmr_summary = _pmr.get("summary", {})
        _summary_items = []
        if _pmr_summary.get("subject") and _pmr_summary["subject"] != "不明":
            _summary_items.append(f"**対象:** {_pmr_summary['subject']}")
        if _pmr_summary.get("region") and _pmr_summary["region"] != "不明":
            _summary_items.append(f"**地域:** {_pmr_summary['region']}")
        if _pmr_summary.get("period") and _pmr_summary["period"] != "不明":
            _summary_items.append(f"**期間:** {_pmr_summary['period']}")
        if _pmr_summary.get("unit") and _pmr_summary["unit"] != "不明":
            _summary_items.append(f"**単位:** {_pmr_summary['unit']}")
        if _summary_items:
            st.info(" ｜ ".join(_summary_items))

        # 信頼度表示
        _pmr_conf = _pmr.get("confidence", {})
        _pmr_cs = _pmr_conf.get("sheets", 0)
        _pmr_ca = _pmr_conf.get("axes", 0)
        if isinstance(_pmr_cs, (int, float)) and isinstance(_pmr_ca, (int, float)):
            _pmr_avg = (_pmr_cs + _pmr_ca) / 2
            if _pmr_avg >= 0.8:
                st.success(f"AI推論の信頼度: ✅ 高 ({_pmr_avg:.0%})")
            elif _pmr_avg >= 0.5:
                st.warning(f"AI推論の信頼度: ⚠️ 中 ({_pmr_avg:.0%}) — 列の役割を確認してください")
            else:
                st.error(f"AI推論の信頼度: ❓ 低 ({_pmr_avg:.0%}) — 列の役割を必ず確認してください")

        # マッピング DataFrame 構築
        _pmr_df = pd.DataFrame(_pmr["rows"])

        # st.data_editor で表示
        _edited_mapping = st.data_editor(
            _pmr_df,
            key=_sk("mapping_editor"),
            use_container_width=True,
            disabled=["列名", "元の列名", "データ型"],
            column_config={
                "列名": st.column_config.TextColumn(
                    "列名（現在）",
                    help="AI が正規化した現在の列名",
                ),
                "元の列名": st.column_config.TextColumn(
                    "元の列名",
                    help="ファイル内の元の列名",
                ),
                "データ型": st.column_config.TextColumn(
                    "データ型",
                    help="推論されたデータ型",
                ),
                "役割": st.column_config.SelectboxColumn(
                    "役割",
                    options=_ROLE_OPTIONS,
                    required=True,
                    help="この列のデータ上の役割を選択",
                ),
            },
        )

        # 確定・閉じるボタン
        _mc1, _mc2 = st.columns(2)
        with _mc1:
            if st.button(
                "✅ このマッピングで確定する",
                key=_sk("mapping_confirm_btn"),
                type="primary",
                use_container_width=True,
            ):
                _apply_confirmed_mapping(_edited_mapping, _pmr)
                _set("_pending_toast", (
                    "✅ マッピングを確定しました。クイックボタンまたは自由入力で分析を始めてください。",
                    "✅",
                ))
                st.rerun()
        with _mc2:
            if st.button(
                "⏭️ 閉じる（AIの推論をそのまま使用）",
                key=_sk("mapping_skip_btn"),
                use_container_width=True,
            ):
                _set("pending_mapping_review", None)
                _set("mapping_confirmed", True)
                st.rerun()

        st.divider()

    # --- ファイルアップロード処理 (常に意味理解型) ---
    if uploaded_file is not None:
        _lower = uploaded_file.name.lower()

        if _lower.endswith((".xlsx", ".xls")):
            # === Excel 意味理解型パス（シート別保持 + schema_memory） ===
            _engine = "openpyxl" if _lower.endswith(".xlsx") else "xlrd"
            _raw = uploaded_file.read()
            uploaded_file.seek(0)
            # --- マスコット: 読み込み開始 → browsing ---
            _ul_mascot_dir = os.path.join(os.path.dirname(__file__), "assets", "mascots", "aiai")
            _ul_mascot_slot = st.empty()
            _ul_status_slot = st.empty()
            _ul_browsing = os.path.join(_ul_mascot_dir, "browsing.png")
            if os.path.isfile(_ul_browsing):
                _ul_mascot_slot.image(_ul_browsing, width=120)
            _ul_status_slot.markdown(f"**📖 「{uploaded_file.name}」を読み取り中…**")
            try:
                with st.status("🧠 データを読み取り中…", expanded=True) as sm_status:
                    # --- §9.2 Gemini 視覚ルート解析 (Pandas より先に実行) ---
                    sm_status.write("👁️ Gemini 視覚解析中（Pandas解析の前に実行）…")
                    _visual_ctx = _gemini_vision_guided_parsing(
                        _raw, uploaded_file.name,
                    )
                    if _visual_ctx:
                        sm_status.write("👁️ 視覚コンテキスト取得完了")
                    else:
                        sm_status.write("⚠️ 視覚レポート未取得（Pandas解析のみで続行）")

                    sm_status.write("Excel意味復元処理中…")

                    # --- §16 _semantic_restore_excel を使用 (意味復元型パス) ---
                    def _sr_progress(label: str):
                        sm_status.write(label)

                    _primary_df, _sr_metadata = _semantic_restore_excel(
                        _raw, _engine, uploaded_file.name,
                        visual_context_text=_visual_ctx,
                        progress_callback=_sr_progress,
                    )

                    # 視覚レポートを metadata に格納
                    if _visual_ctx:
                        _sr_metadata["visual_context"] = _visual_ctx

                    sm_status.update(label="意味復元処理中…")
                    sm_status.write("schema_memory を生成中…")

                    # schema_memory 生成
                    _all_sheet_dfs = _sr_metadata.get("_sheet_dfs") or {"_primary": _primary_df}
                    _ds_tmp = {
                        "kind": "excel",
                        "data": _primary_df,
                        "name": uploaded_file.name,
                        "sheets": _all_sheet_dfs,
                    }
                    _sm = _infer_schema_memory(_ds_tmp)

                    sm_status.update(
                        label="データ読み取り完了 ✓", state="complete",
                    )

                # --- マスコット: 読み込み完了 → found ---
                _ul_found = os.path.join(_ul_mascot_dir, "found.png")
                if os.path.isfile(_ul_found):
                    _ul_mascot_slot.image(_ul_found, width=120)
                _ul_status_slot.markdown(f"**✅ 「{uploaded_file.name}」の読み取りが完了しました**")

                # データセット登録
                ds_id = _register_dataset(
                    data=_primary_df,
                    kind="excel",
                    name=uploaded_file.name,
                    metadata=_sr_metadata,
                    sheets=_all_sheet_dfs,
                    schema_memory=_sm,
                )

                # マッピングすり合わせ用データを保存
                _mapping_data = _build_mapping_review_data(
                    _primary_df, _sr_metadata, _sm, ds_id,
                )
                _set("pending_mapping_review", _mapping_data)
                _set("mapping_confirmed", False)

                # schema_summary テキスト生成
                _summary_text = _build_schema_summary_text(_sm)

                # 一行要約を生成（例: 「都道府県別がん罹患（2016-2021）」）
                _oneliner = ""
                if _summary_text:
                    _first_line = _summary_text.split("\n")[0].strip()
                    if _first_line and _first_line.lower() not in ("unknown", "不明"):
                        _oneliner = f"：{_first_line}"
                    elif _first_line:
                        _oneliner = "：データ構造を自動認識"

                # 表示メッセージ構築（要約付き）
                _data_msg = (
                    f"📄 **{uploaded_file.name}** を解析対象として読み込みました{_oneliner}\n\n"
                )
                if _summary_text:
                    _data_msg += f"> {_summary_text.replace(chr(10), chr(10) + '> ')}\n\n"
                _data_msg += (
                    f"- **シート数:** {len(_sr_metadata.get('all_sheets_meta', []) or [1])}\n"
                    f"- **行数:** {len(_primary_df)}\n"
                    f"- **列数:** {len(_primary_df.columns)}\n\n"
                    f"📋 AIが推論したマッピングを下に表示しています。確認・修正してから分析を開始してください。"
                )

                # dev_mode 時のみ詳細情報を追加
                if _get("dev_mode"):
                    _sm_sheets = _sm.get("sheets", {})
                    _si_lines = []
                    for _sn, _si in _sm_sheets.items():
                        _si_lines.append(
                            f"  - **{_sn}**: role={_si.get('role','?')}, "
                            f"指標列={_si.get('value_cols',[])}, "
                            f"単位={_si.get('unit','')}"
                        )
                    _ax_lines = [
                        f"  - **{k}**: {v}"
                        for k, v in _sm.get("axes", {}).items()
                    ]
                    _def_lines = [
                        f"  - {k}={v}"
                        for k, v in _sm.get("defaults", {}).items()
                    ]
                    _data_msg += (
                        f"\n\n---\n"
                        f"**🔧 schema_memory (dev):**\n\n"
                        f"**シート構造:**\n"
                        + "\n".join(_si_lines) + "\n\n"
                        f"**利用可能軸:**\n"
                        + "\n".join(_ax_lines) + "\n\n"
                        f"**デフォルト値:**\n"
                        + "\n".join(_def_lines) + "\n"
                    )
                    _conf = _sm.get("confidence", {})
                    _cs = _conf.get("sheets", 0)
                    _ca = _conf.get("axes", 0)
                    if isinstance(_cs, (int, float)) and isinstance(_ca, (int, float)):
                        _avg = (_cs + _ca) / 2
                        if _avg >= 0.8:
                            _data_msg += "\n**信頼度:** ✅ 高"
                        elif _avg >= 0.5:
                            _data_msg += "\n**信頼度:** ⚠️ 中"
                        else:
                            _data_msg += "\n**信頼度:** ❓ 低"

                _add_message(
                    "user",
                    f"[ファイルアップロード: {uploaded_file.name}]",
                )
                # found.png をメッセージに永続化（Excel パス）
                _found_bytes_xl = None
                _found_xl_path = os.path.join(_ul_mascot_dir, "found.png")
                if os.path.isfile(_found_xl_path):
                    try:
                        with open(_found_xl_path, "rb") as _fxl:
                            _found_bytes_xl = _fxl.read()
                    except Exception:
                        pass
                _add_message(
                    "assistant", _data_msg,
                    show_df=_primary_df,
                    found_mascot=_found_bytes_xl,
                )
                _set(
                    "file_uploader_key",
                    _get("file_uploader_key") + 1,
                )

                # --- 追加データ投入モード: 結合提案 (SPEC §8.2 勝手に結合しない) ---
                if _is_supplementary:
                    _set("supplementary_upload", False)
                    _all_table_ids = [
                        did for did, d in _get("datasets").items()
                        if d["kind"] in ("table", "excel")
                        and did != _get("merged_dataset_id")
                    ]
                    if len(_all_table_ids) >= 2:
                        _set("pending_merge_confirm", {
                            "dataset_ids": _all_table_ids,
                            "merge_type": "supplementary",
                        })
                        _add_message(
                            "assistant",
                            f"📎 **追加データを読み込みました**\n\n"
                            f"{len(_all_table_ids)} 件のデータセットがあります。\n"
                            f"結合して分析しますか？\n\n"
                            f"サイドバーの「🔗 データセット結合」から結合対象を選択するか、"
                            f"下のボタンで全件結合できます。",
                        )

                try:
                    st.toast(
                        f"✅ 「{uploaded_file.name}」を読み込みました。解析の準備が完了しました。",
                        icon="✅",
                    )
                except Exception:
                    pass
                st.rerun()
            except Exception as e:
                logger.error(f"Schema memory pipeline failed: {e}")
                # --- マスコット: 読み込みエラー → error ---
                try:
                    _ul_error = os.path.join(_ul_mascot_dir, "error.png")
                    if os.path.isfile(_ul_error):
                        _ul_mascot_slot.image(_ul_error, width=120)
                    _ul_status_slot.markdown(f"**⚠️ 読み取りに失敗しました: {e}**")
                except Exception:
                    pass
                st.warning(
                    f"AI読み取りに失敗したため、"
                    f"簡易読み込みで処理します: {e}"
                )
                _process_user_input("", uploaded_file=uploaded_file)
                # --- 追加データ投入モード: 結合提案 (Excel fallback) ---
                if _is_supplementary:
                    _set("supplementary_upload", False)
                    _all_table_ids = [
                        did for did, d in _get("datasets").items()
                        if d["kind"] in ("table", "excel")
                        and did != _get("merged_dataset_id")
                    ]
                    if len(_all_table_ids) >= 2:
                        _set("pending_merge_confirm", {
                            "dataset_ids": _all_table_ids,
                            "merge_type": "supplementary",
                        })
                        _add_message(
                            "assistant",
                            f"📎 {len(_all_table_ids)} 件のデータセットがあります。"
                            f"結合する場合はサイドバーの結合機能を使用してください。",
                        )
                st.rerun()

        else:
            # === CSV / PDF / その他 ===
            # --- マスコット: 読み込み開始 → browsing ---
            _ul_mascot_dir_csv = os.path.join(os.path.dirname(__file__), "assets", "mascots", "aiai")
            _ul_mascot_slot_csv = st.empty()
            _ul_status_slot_csv = st.empty()
            _ul_browsing_csv = os.path.join(_ul_mascot_dir_csv, "browsing.png")
            if os.path.isfile(_ul_browsing_csv):
                _ul_mascot_slot_csv.image(_ul_browsing_csv, width=120)
            _ul_status_slot_csv.markdown(f"**📖 「{uploaded_file.name}」を読み取り中…**")

            # --- §9.2 Gemini 視覚ルート解析 (CSV/PDF — Pandas解析より先に実行) ---
            try:
                _csv_raw = uploaded_file.read()
                uploaded_file.seek(0)
                _gemini_vision_guided_parsing(
                    _csv_raw, uploaded_file.name,
                )
            except Exception as _ve:
                logger.warning(f"Gemini visual analysis skipped for CSV/PDF: {_ve}")

            _process_user_input("", uploaded_file=uploaded_file)

            # --- マスコット: 読み込み結果判定 → found / error ---
            _last_msgs = _get("messages")
            _upload_failed = (
                _last_msgs
                and _last_msgs[-1].get("role") == "assistant"
                and "⚠️" in _last_msgs[-1].get("content", "")
                and "失敗" in _last_msgs[-1].get("content", "")
            )
            if _upload_failed:
                _ul_err_csv = os.path.join(_ul_mascot_dir_csv, "error.png")
                if os.path.isfile(_ul_err_csv):
                    _ul_mascot_slot_csv.image(_ul_err_csv, width=120)
                _ul_status_slot_csv.markdown(f"**⚠️ 「{uploaded_file.name}」の読み取りに失敗しました**")
            else:
                _ul_found_csv = os.path.join(_ul_mascot_dir_csv, "found.png")
                if os.path.isfile(_ul_found_csv):
                    _ul_mascot_slot_csv.image(_ul_found_csv, width=120)
                _ul_status_slot_csv.markdown(f"**✅ 「{uploaded_file.name}」の読み取りが完了しました**")
                try:
                    st.toast(
                        f"✅ 「{uploaded_file.name}」を読み込みました。解析の準備が完了しました。",
                        icon="✅",
                    )
                except Exception:
                    pass
            # --- 追加データ投入モード: 結合提案 (CSV/PDF) ---
            if _is_supplementary:
                _set("supplementary_upload", False)
                _all_table_ids = [
                    did for did, d in _get("datasets").items()
                    if d["kind"] in ("table", "excel")
                    and did != _get("merged_dataset_id")
                ]
                if len(_all_table_ids) >= 2:
                    _set("pending_merge_confirm", {
                        "dataset_ids": _all_table_ids,
                        "merge_type": "supplementary",
                    })
                    _add_message(
                        "assistant",
                        f"📎 {len(_all_table_ids)} 件のデータセットがあります。"
                        f"結合する場合はサイドバーの結合機能を使用してください。",
                    )
            st.rerun()

    # --- チャット入力（ISSUE-002: st.chat_input は使わない → text_area + button）---
    # ISSUE-008: clear_pending フラグで st.text_area をクリアする
    _ci_clear_key = _sk("chat_input_clear_pending")
    if _get(_ci_clear_key):
        st.session_state[_sk("chat_input")] = ""
        _set(_ci_clear_key, False)

    chat_input_val = st.text_area(
        "💬 CSV/TSVデータを貼り付けるか、質問を入力してください（Shift+Enter で改行）",
        key=_sk("chat_input"),
        height=80,
    )
    _ci_send = st.button(
        "送信",
        key=_sk("chat_send_btn"),
        disabled=not bool(chat_input_val and chat_input_val.strip()),
    )
    chat_input: str | None = (
        chat_input_val.strip() if (_ci_send and chat_input_val and chat_input_val.strip()) else None
    )
    if chat_input:
        _set(_ci_clear_key, True)
    if chat_input:
        # マッピング未確定の場合は自動確定して続行
        _pmr_auto = _get("pending_mapping_review")
        if _pmr_auto is not None:
            _set("pending_mapping_review", None)
            _set("mapping_confirmed", True)

        # --- マスコット: データ貼り付け検出時 → browsing ---
        _chat_is_data = _detect_data_type(chat_input) is not None
        _chat_mascot_slot = None
        _chat_status_slot = None
        if _chat_is_data:
            _chat_mascot_dir = os.path.join(os.path.dirname(__file__), "assets", "mascots", "aiai")
            _chat_mascot_slot = st.empty()
            _chat_status_slot = st.empty()
            _chat_browsing = os.path.join(_chat_mascot_dir, "browsing.png")
            if os.path.isfile(_chat_browsing):
                _chat_mascot_slot.image(_chat_browsing, width=120)
            _chat_status_slot.markdown("**📖 貼り付けデータを読み取り中…**")
        _process_user_input(chat_input)

        # --- マスコット: データ読み取り完了 → found ---
        if _chat_is_data and _chat_mascot_slot is not None:
            _chat_mascot_dir2 = os.path.join(os.path.dirname(__file__), "assets", "mascots", "aiai")
            _last_msgs2 = _get("messages")
            _chat_failed = (
                _last_msgs2
                and _last_msgs2[-1].get("role") == "assistant"
                and "⚠️" in _last_msgs2[-1].get("content", "")
                and "失敗" in _last_msgs2[-1].get("content", "")
            )
            if _chat_failed:
                _chat_err = os.path.join(_chat_mascot_dir2, "error.png")
                if os.path.isfile(_chat_err):
                    _chat_mascot_slot.image(_chat_err, width=120)
                _chat_status_slot.markdown("**⚠️ データの読み取りに失敗しました**")
            else:
                _chat_found = os.path.join(_chat_mascot_dir2, "found.png")
                if os.path.isfile(_chat_found):
                    _chat_mascot_slot.image(_chat_found, width=120)
                _chat_status_slot.markdown("**✅ データの読み取りが完了しました**")

        st.rerun()


# ===========================================================================
# 単体ページエントリ
# ===========================================================================



def _standalone():
    """streamlit run analysis.py で単体起動する場合のエントリ。"""
    st.set_page_config(
        page_title="なんでも解析さん — Universal Analyst",
        layout="wide",
        page_icon="📊",
    )
    st.markdown("## 📊 なんでも解析さん")
    render_analysis_page()


if __name__ == "__main__":
    _standalone()
