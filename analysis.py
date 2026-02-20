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
import logging
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

# ===========================================================================
# §2  セッション構造
# ===========================================================================
_PREFIX = "analysis_"

_SESSION_DEFAULTS: Dict[str, Any] = {
    "datasets":        {},       # dict[str, DatasetEntry]
    "active_dataset":  None,     # str | None
    "messages":        [],       # list[dict]
    "artifacts":       {},       # dict (last_df 等)
    "mode_hint":       None,     # str | None
    "agent_enabled":   True,     # じっくり解析
    "rag_bridge":      False,    # RAG 知識参照 (UI のみ)
    "file_uploader_key": 0,      # uploader リセット用
    "pdf_warned":      False,    # PDF登録後の一回限り注意表示済みフラグ
    "excel_sheet_pick": None,    # Excelシート選択 (複数シート時)
    "semantic_restore": True,    # 意味復元モード (デフォルトON)
    "pending_meta_confirm": None,  # 意味推定結果の確認待ち dict | None
}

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


def _sk(name: str) -> str:
    """session_state キーを返す。"""
    return f"{_PREFIX}{name}"


def _init_session():
    """analysis_ セッションを安全に初期化。他モジュールを壊さない。"""
    for name, default in _SESSION_DEFAULTS.items():
        key = _sk(name)
        if key not in st.session_state:
            if isinstance(default, (dict, list)):
                st.session_state[key] = type(default)()
            else:
                st.session_state[key] = default


def _get(name: str):
    return st.session_state[_sk(name)]


def _set(name: str, value):
    st.session_state[_sk(name)] = value


# ===========================================================================
# §3  データ投入検出  ＋ PDF テキスト抽出
# ===========================================================================

def _detect_data_type(text: str) -> Optional[str]:
    """
    ユーザー入力テキストからデータ種別を判定する。

    Returns:
        "csv" | "tsv" | "table" | None
    """
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None

    # CSV: カンマ区切り行が多い
    comma_counts = [ln.count(",") for ln in lines]
    if len(comma_counts) >= 2 and min(comma_counts) >= 1 and max(comma_counts) - min(comma_counts) <= 2:
        return "csv"

    # TSV: タブ区切り
    tab_counts = [ln.count("\t") for ln in lines]
    if len(tab_counts) >= 2 and min(tab_counts) >= 1 and max(tab_counts) - min(tab_counts) <= 2:
        return "tsv"

    # 表形式: 複数空白区切り
    space_counts = [len(re.findall(r"  +", ln)) for ln in lines]
    if len(space_counts) >= 2 and min(space_counts) >= 1:
        return "table"

    return None


def _text_to_dataframe(text: str, dtype: str) -> pd.DataFrame:
    """テキストを DataFrame に変換する。"""
    if dtype == "csv":
        return pd.read_csv(StringIO(text))
    elif dtype == "tsv":
        return pd.read_csv(StringIO(text), sep="\t")
    elif dtype == "table":
        return pd.read_csv(StringIO(text), sep=r"\s{2,}", engine="python")
    raise ValueError(f"Unknown data type: {dtype}")


def _extract_pdf_text(file_bytes: bytes) -> str:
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
) -> str:
    """データセットをセッションに登録し、dataset_id を返す。"""
    ds_id = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    datasets: dict = _get("datasets")

    entry: Dict[str, Any] = {
        "kind": kind,
        "data": data,
        "name": name or ds_id,
        "metadata": metadata,
    }
    if kind == "table":
        entry["rows"] = len(data)
        entry["cols"] = len(data.columns)
    else:
        entry["char_count"] = len(data) if isinstance(data, str) else 0

    datasets[ds_id] = entry
    _set("datasets", datasets)
    _set("active_dataset", ds_id)
    return ds_id


def _active_dataset_entry() -> Optional[Dict[str, Any]]:
    """アクティブなデータセットエントリ (dict) を返す。"""
    ds_id = _get("active_dataset")
    if ds_id is None:
        return None
    return _get("datasets").get(ds_id)


def _active_df() -> Optional[pd.DataFrame]:
    """アクティブな DataFrame を返す (kind=table の場合のみ)。"""
    entry = _active_dataset_entry()
    if entry is None or entry["kind"] != "table":
        return None
    return entry["data"]


def _active_text() -> Optional[str]:
    """アクティブなテキストデータを返す (kind=text の場合のみ)。"""
    entry = _active_dataset_entry()
    if entry is None or entry["kind"] != "text":
        return None
    return entry["data"]


# ===========================================================================
# §SR  意味復元型データ解析 (Semantic Restoration)
# ===========================================================================

_SR_INFER_PROMPT = """\
あなたはデータ分析の専門家です。
Excelシート（または表データ）の列名・先頭数行・シート名から、
データの意味を推定してJSONで返してください。

【入力】
- ファイル名: {filename}
- シート名: {sheet_name}
- 列名: {columns}
- 先頭行データ:
{sample_rows}

以下のJSONフォーマットで出力してください（余計なテキストなし、JSONのみ）:
{{
  "subject": "対象（例: がん罹患数, 売上データ, 顧客情報, ...）",
  "region": "地域（例: 日本全国, 都道府県別, 不明）",
  "period": "期間（例: 2010-2020年, 月次, 不明）",
  "unit": "単位（例: 人, 円, 件, 不明）",
  "population": "集団（例: 性別・年齢別, 全体, 不明）",
  "summary": "このデータは○○の△△を示すデータです（1文で）",
  "col_mapping": {{
    "元の列名1": "意味付き英語名（例: incidence_count）",
    "元の列名2": "意味付き英語名（例: age_adjusted_rate）"
  }},
  "confidence": "high / medium / low",
  "merge_keys": ["統合キーとして使える列名（地域, 年, 性別, 分類 etc.）"]
}}

推定のヒント:
- number/count → 件数・罹患数
- rate → 率（罹患率, 割合）
- asr/age_adjusted → 年齢調整率
- pop/population → 人口
- 列名が不明な場合は先頭行の値パターンから推定
- confidence: 列名・シート名が明確なら "high", 曖昧なら "medium", 不明なら "low"
"""

_SR_MERGE_PROMPT = """\
あなたはデータ統合の専門家です。以下の複数シートの情報を見て、
これらが同一テーマのデータかどうか、統合可能かどうかを判断してJSONで返してください。

【シート情報】
{sheets_info}

以下のJSONフォーマットで出力してください（余計なテキストなし、JSONのみ）:
{{
  "same_theme": true/false,
  "theme": "共通テーマの説明",
  "mergeable": true/false,
  "merge_keys": ["共通キー列（元の列名）"],
  "merge_strategy": "left/outer/inner",
  "notes": "統合に関する注意事項"
}}
"""

_SR_DESC_EXTRACT_PROMPT = """\
あなたはデータ説明構造解析エンジンです。
以下のExcel説明シートの内容から、データシートを解析する際に役立つ「意味コンテキスト」をJSONで返してください。

【ファイル名】{filename}
【シート名】{sheet_name}
【内容テキスト（先頭{max_chars}文字）】
{content}

以下のJSONフォーマットで出力（余計なテキストなし、JSONのみ）：
{{
  "subject": "対象（例: がん罹患データ, 売上管理, 顧客分析 等）",
  "metrics": ["指標名1", "指標名2"],
  "period": "期間（例: 2015年～2020年, 月次）",
  "region": "地域・範囲（例: 日本全国, 都道府県別）",
  "unit": "単位（例: 人, 円, 件）",
  "definitions": {{
    "用語1": "定義の説明",
    "用語2": "定義の説明"
  }},
  "notes": "その他解析に役立つ情報",
  "description": "データ全体の概要（1文で）"
}}
"""


def _classify_sheet(
    df: pd.DataFrame,
    num_col_threshold: int = 1,
    num_ratio_threshold: float = 0.3,
    row_threshold: int = 3,
) -> str:
    """
    シートを 'data' または 'description' に分類する。

    判定基準:
      - 行数が row_threshold 未満 → description
      - 数値列が num_col_threshold 未満 かつ
        数値列割合が num_ratio_threshold 未満 → description
      - それ以外 → data

    numeric_ratio が閾値以上のシートは必ず data として扱い、
    説明抽出（semantic_context 抽出）の対象外とする。
    """
    if df.empty or df.shape[1] == 0:
        return "description"
    if len(df) < row_threshold:
        # 行数が極端に少ない場合は説明シートとみなす
        num_cols = df.select_dtypes(include="number").shape[1]
        if num_cols == 0:
            return "description"
    num_cols = df.select_dtypes(include="number").shape[1]
    ratio = num_cols / df.shape[1]
    # numeric_ratio が閾値以上なら確実にデータシート
    if ratio >= num_ratio_threshold and num_cols >= num_col_threshold:
        return "data"
    if num_cols < num_col_threshold or ratio < num_ratio_threshold:
        return "description"
    return "data"


def _llm_extract_description_context(
    filename: str,
    sheet_name: str,
    df: pd.DataFrame,
    max_chars: int = 800,
) -> Dict[str, Any]:
    """
    説明シートのテキスト内容から意味コンテキストをLLMで抽出する。
    返り値: subject / metrics / period / region / unit / definitions / notes / description
    """
    flat_text = df.to_string(index=False)
    content = flat_text[:max_chars]
    if len(flat_text) > max_chars:
        content += f"\n... (全{len(flat_text)}文字, 先頭{max_chars}文字のみ表示)"

    prompt = _SR_DESC_EXTRACT_PROMPT.format(
        filename=filename,
        sheet_name=sheet_name,
        max_chars=max_chars,
        content=content,
    )
    try:
        llm = _get_llm()
        resp = llm.invoke([
            {"role": "system", "content": "データ意味コンテキスト抽出エンジンです。JSONのみ出力してください。"},
            {"role": "user", "content": prompt},
        ])
        raw = resp.content.strip()
        if "```" in raw:
            m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            raw = m.group(1).strip() if m else "{}"
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"LLM description context extraction failed: {e}")
        return {
            "subject": "不明", "metrics": [], "period": "不明",
            "region": "不明", "unit": "不明",
            "definitions": {}, "notes": "", "description": "",
        }


def _llm_infer_sheet_metadata(
    filename: str,
    sheet_name: str,
    df: pd.DataFrame,
    semantic_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    §SR-1: LLMを使ってシートの意味を推定する。
    semantic_context があれば説明シートからの先行知識としてプロンプトに注入する。
    """
    sample = df.head(5).to_string(index=False)
    columns = ", ".join(df.columns.astype(str).tolist())

    # semantic_context があればプロンプトにはたす
    context_note = ""
    if semantic_context:
        ctx_parts = []
        if semantic_context.get("subject") and semantic_context["subject"] != "不明":
            ctx_parts.append(f"対象: {semantic_context['subject']}")
        if semantic_context.get("metrics"):
            ctx_parts.append(f"指標: {', '.join(semantic_context['metrics'][:10])}")
        if semantic_context.get("period") and semantic_context["period"] != "不明":
            ctx_parts.append(f"期間: {semantic_context['period']}")
        if semantic_context.get("region") and semantic_context["region"] != "不明":
            ctx_parts.append(f"地域: {semantic_context['region']}")
        if semantic_context.get("unit") and semantic_context["unit"] != "不明":
            ctx_parts.append(f"単位: {semantic_context['unit']}")
        if semantic_context.get("definitions"):
            defs_str = " / ".join(f"{k}={v}" for k, v in list(semantic_context["definitions"].items())[:10])
            ctx_parts.append(f"用語定義: {defs_str}")
        if semantic_context.get("notes"):
            ctx_parts.append(f"備考: {semantic_context['notes'][:300]}")
        if ctx_parts:
            context_note = "\n\n【説明シートから得た先行阊識】\n" + "\n".join(ctx_parts)

    prompt = _SR_INFER_PROMPT.format(
        filename=filename,
        sheet_name=sheet_name,
        columns=columns,
        sample_rows=sample,
    ) + context_note

    try:
        llm = _get_llm()
        resp = llm.invoke([
            {"role": "system", "content": "データ分析メタ情報推定エンジンです。JSONのみ出力してください。"},
            {"role": "user", "content": prompt},
        ])
        raw = resp.content.strip()
        # JSON部分を抽出
        if "```" in raw:
            raw = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            raw = raw.group(1).strip() if raw else "{}"
        meta = json.loads(raw)
        return meta
    except Exception as e:
        logger.warning(f"LLM metadata inference failed: {e}")
        return {
            "subject": "不明",
            "region": "不明",
            "period": "不明",
            "unit": "不明",
            "population": "不明",
            "summary": "メタ情報の推定に失敗しました。",
            "col_mapping": {},
            "confidence": "low",
            "merge_keys": [],
        }


def _llm_judge_merge(
    sheets_meta: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    §SR-3: 複数シートが同一テーマか判断し、統合戦略を返す。
    """
    sheets_info = ""
    for i, m in enumerate(sheets_meta):
        sheets_info += (
            f"\n--- シート {i+1}: {m.get('_sheet_name', '?')} ---\n"
            f"  subject: {m.get('subject', '?')}\n"
            f"  columns: {list(m.get('col_mapping', {}).keys())}\n"
            f"  merge_keys: {m.get('merge_keys', [])}\n"
            f"  summary: {m.get('summary', '?')}\n"
        )

    prompt = _SR_MERGE_PROMPT.format(sheets_info=sheets_info)

    try:
        llm = _get_llm()
        resp = llm.invoke([
            {"role": "system", "content": "データ統合判定エンジンです。JSONのみ出力してください。"},
            {"role": "user", "content": prompt},
        ])
        raw = resp.content.strip()
        if "```" in raw:
            raw = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            raw = raw.group(1).strip() if raw else "{}"
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"LLM merge judgement failed: {e}")
        return {"same_theme": False, "mergeable": False, "merge_keys": [], "notes": str(e)}


def _normalize_column_names(
    df: pd.DataFrame,
    col_mapping: Dict[str, str],
) -> pd.DataFrame:
    """
    §SR-4: 列名を意味付き英語名に正規化する。
    元の列名を括弧付きで残すことで可読性を維持。
    例: "value" → "incidence_count (value)"
    """
    rename_map = {}
    for orig, semantic in col_mapping.items():
        if orig in df.columns and semantic and semantic != orig:
            rename_map[orig] = f"{semantic} ({orig})"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _auto_merge_sheets(
    sheet_dfs: Dict[str, pd.DataFrame],
    sheets_meta: List[Dict[str, Any]],
    merge_info: Dict[str, Any],
) -> Optional[pd.DataFrame]:
    """
    §SR-3: 共通キーで複数シートを自動統合する。
    成功時は統合DataFrame、失敗時は None を返す。
    """
    if not merge_info.get("mergeable", False):
        return None

    merge_keys_raw = merge_info.get("merge_keys", [])
    if not merge_keys_raw:
        return None

    strategy = merge_info.get("merge_strategy", "outer")
    if strategy not in ("left", "right", "outer", "inner"):
        strategy = "outer"

    dfs = list(sheet_dfs.values())
    if len(dfs) < 2:
        return None

    try:
        result = dfs[0]
        for other_df in dfs[1:]:
            # 共通キー列のうち両方に存在するものだけ使う
            common_keys = [
                k for k in merge_keys_raw
                if k in result.columns and k in other_df.columns
            ]
            if not common_keys:
                # フォールバック: 列名が同名のものを探す
                shared = list(set(result.columns) & set(other_df.columns))
                non_numeric_shared = [
                    c for c in shared
                    if result[c].dtype == "object" or other_df[c].dtype == "object"
                ]
                if non_numeric_shared:
                    common_keys = non_numeric_shared[:3]
                else:
                    # merge不能 → concat
                    result = pd.concat([result, other_df], ignore_index=True)
                    continue
            result = result.merge(other_df, on=common_keys, how=strategy)
        return result
    except Exception as e:
        logger.warning(f"Auto-merge failed: {e}")
        return None


def _semantic_restore_excel(
    raw_bytes: bytes,
    engine: str,
    filename: str,
    progress_callback=None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    §SR メイン: Excel ファイルを意味復元してDataFrame + metadata を返す。

    処理フロー:
      1. 全シート読み込み + data/description 分類
      2. 説明シート → LLMで semantic_context 抽出
      3. データシート → semantic_context をプロンプトに注入して LLM メタ推定
      4. 複数データシート → 統合可否判定
      5. 統合 or 最良シート選択
      6. 列名正規化
      7. metadata 生成

    Returns:
        (df, metadata) — df は意味復元済みDataFrame
    """
    xls = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
    all_sheets = xls.sheet_names

    # ---- 1. 全シート読み込み + data/description 分類 ----
    sheet_dfs: Dict[str, pd.DataFrame] = {}
    data_sheets:  List[str] = []
    desc_sheets:  List[str] = []

    if progress_callback:
        progress_callback("シート構造を解析中…")

    for s in all_sheets:
        try:
            df_s = pd.read_excel(xls, sheet_name=s)
            if df_s.empty or df_s.shape[0] == 0:
                continue
            sheet_dfs[s] = df_s
            if _classify_sheet(df_s) == "data":
                data_sheets.append(s)
            else:
                desc_sheets.append(s)
        except Exception:
            continue

    if not sheet_dfs:
        raise ValueError("読み取り可能なシートがありません。")

    # ---- 2. 説明シート → semantic_context 抽出 ----
    semantic_context: Dict[str, Any] = {}
    desc_contexts: List[Dict[str, Any]] = []

    for s in desc_sheets:
        if progress_callback:
            progress_callback(f"説明シート「{s}」から意味コンテキスト抽出中…")
        ctx = _llm_extract_description_context(filename, s, sheet_dfs[s])
        ctx["_sheet_name"] = s
        desc_contexts.append(ctx)

    # 複数説明シートのコンテキストをマージ（先発規勝ち、不明は後発で上書き）
    if desc_contexts:
        for ctx in desc_contexts:
            for key in ("subject", "period", "region", "unit"):
                val = ctx.get(key, "")
                if val and val != "不明" and not semantic_context.get(key):
                    semantic_context[key] = val
        # metrics と definitions は結合
        all_metrics: List[str] = []
        all_defs: Dict[str, str] = {}
        all_notes: List[str] = []
        for ctx in desc_contexts:
            all_metrics.extend(ctx.get("metrics", []))
            all_defs.update(ctx.get("definitions", {}))
            if ctx.get("notes"):
                all_notes.append(ctx["notes"])
            if ctx.get("description"):
                all_notes.append(ctx["description"])
        semantic_context["metrics"]     = list(dict.fromkeys(all_metrics))  # 順序保持重複除去
        semantic_context["definitions"] = all_defs
        semantic_context["notes"]       = " / ".join(all_notes)
        semantic_context["source_sheets"] = [c["_sheet_name"] for c in desc_contexts]

    # データシートがなければ → 全シートをデータシート者にする
    if not data_sheets:
        data_sheets = list(sheet_dfs.keys())

    # ---- 3. データシート → LLM メタ推定 (semantic_context をプロンプトに注入) ----
    sheets_meta: List[Dict[str, Any]] = []
    for s in data_sheets:
        if progress_callback:
            progress_callback(f"シート「{s}」の意味を推定中…")
        meta = _llm_infer_sheet_metadata(
            filename, s, sheet_dfs[s],
            semantic_context=semantic_context if semantic_context else None,
        )
        meta["_sheet_name"] = s
        meta["_rows"]     = len(sheet_dfs[s])
        meta["_cols"]     = len(sheet_dfs[s].columns)
        meta["_num_cols"] = sheet_dfs[s].select_dtypes(include="number").shape[1]
        sheets_meta.append(meta)

    # ---- 4. 複数シート統合判定 ----
    merged_df = None
    merge_info: Dict[str, Any] = {}
    merged_from: List[str] = []

    if len(sheets_meta) >= 2:
        if progress_callback:
            progress_callback("シート統合の判定中…")
        merge_info = _llm_judge_merge(sheets_meta)

        if merge_info.get("mergeable", False):
            target_dfs = {s: sheet_dfs[s] for s in data_sheets if s in sheet_dfs}
            merged_df = _auto_merge_sheets(target_dfs, sheets_meta, merge_info)
            if merged_df is not None:
                merged_from = data_sheets

    # ---- 5. 最終DataFrame選択 ----
    if merged_df is not None:
        final_df = merged_df
        primary_meta = sheets_meta[0]
    else:
        best = max(sheets_meta, key=lambda m: m["_num_cols"] * m["_rows"])
        final_df = sheet_dfs[best["_sheet_name"]]
        primary_meta = best

    # ---- 6. 列名正規化 ----
    col_mapping = primary_meta.get("col_mapping", {})
    if col_mapping:
        if progress_callback:
            progress_callback("列名を正規化中…")
        final_df = _normalize_column_names(final_df, col_mapping)

    # ---- 7. metadata 生成 ----
    # semantic_context の情報を優先し、primary_meta で補完
    def _pick(key: str) -> str:
        v = semantic_context.get(key, "")
        if v and v != "不明":
            return v
        return primary_meta.get(key, "不明")

    metadata: Dict[str, Any] = {
        "subject":         _pick("subject"),
        "region":          _pick("region"),
        "period":          _pick("period"),
        "unit":            _pick("unit"),
        "population":      primary_meta.get("population", "不明"),
        "summary":         primary_meta.get("summary", ""),
        "col_mapping":     col_mapping,
        "confidence":      primary_meta.get("confidence", "low"),
        "merged_from":     merged_from,
        "semantic_context": semantic_context,   # 説明シートから抽出した意味コンテキスト
        "desc_sheets":     desc_sheets,          # 説明シート名リスト
        "all_sheets_meta": [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in sheets_meta
        ],
        "merge_info": merge_info,
    }

    return final_df, metadata


def _semantic_restore_csv(
    df: pd.DataFrame,
    filename: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """CSV / テキスト貼り付けデータに対する意味復元。"""
    meta = _llm_infer_sheet_metadata(filename, "（CSVデータ）", df)

    col_mapping = meta.get("col_mapping", {})
    if col_mapping:
        df = _normalize_column_names(df, col_mapping)

    metadata: Dict[str, Any] = {
        "subject":    meta.get("subject", "不明"),
        "region":     meta.get("region", "不明"),
        "period":     meta.get("period", "不明"),
        "unit":       meta.get("unit", "不明"),
        "population": meta.get("population", "不明"),
        "summary":    meta.get("summary", ""),
        "col_mapping": col_mapping,
        "confidence": meta.get("confidence", "low"),
        "merged_from": [],
    }
    return df, metadata


def _format_meta_message(metadata: Dict[str, Any], name: str) -> str:
    """§SR-5: メタ推定結果を人間可読テキストに変換する。"""
    lines = []
    summary = metadata.get("summary", "")
    if summary:
        lines.append(f"🔍 **データ推定:** {summary}")
    lines.append("")

    detail_items = [
        ("対象", "subject"),
        ("地域", "region"),
        ("期間", "period"),
        ("単位", "unit"),
        ("集団", "population"),
    ]
    details = []
    for label, key in detail_items:
        val = metadata.get(key, "不明")
        if val and val != "不明":
            details.append(f"**{label}:** {val}")
    if details:
        lines.append("| " + " | ".join(details) + " |")

    # 列名マッピング
    col_map = metadata.get("col_mapping", {})
    if col_map:
        lines.append("")
        lines.append("**列名の意味推定:**")
        for orig, semantic in list(col_map.items())[:15]:
            lines.append(f"  - `{orig}` → **{semantic}**")

    # 統合情報
    merged = metadata.get("merged_from", [])
    if merged:
        lines.append("")
        lines.append(f"📎 **シート統合:** {', '.join(merged)} を自動統合しました。")

    # 信頼度
    conf = metadata.get("confidence", "low")
    conf_label = {"high": "✅ 高", "medium": "⚠️ 中", "low": "❓ 低"}.get(conf, conf)
    lines.append(f"\n**推定信頼度:** {conf_label}")

    if conf in ("medium", "low"):
        lines.append(
            "\n> 💡 推定に不確実性があります。"
            "解析結果に違和感があれば、上記の推定内容をご確認ください。"
        )

    return "\n".join(lines)


# ===========================================================================
# §5  内部分析モード選択
# ===========================================================================

_MODE_KEYWORDS: Dict[str, List[str]] = {
    "marketing": [
        "売上", "利益", "LTV", "顧客", "購入", "売",
        "客単価", "ROAS", "CPA", "CVR",
    ],
    "ops": [
        "工数", "時間", "担当", "完了", "ステータス",
        "タスク", "進捗", "納期",
    ],
    "medical": [
        "来院", "患者", "予約", "診療", "処方", "受診",
    ],
}


def _infer_analysis_mode_from_text(text: str) -> str:
    """テキスト内容からドメインモードを推定する。"""
    for mode, keywords in _MODE_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return mode
    return "general"


def _infer_analysis_mode(entry: Dict[str, Any]) -> str:
    """データセットエントリからドメインモードを推定する。"""
    if entry["kind"] == "table":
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
    "marketing": (
        "あなたはマーケティング・営業データの専門アナリストです。"
        "売上やLTV、顧客セグメントに精通しています。"
    ),
    "ops": (
        "あなたは業務・プロジェクト管理の専門アナリストです。"
        "工数や進捗の最適化に精通しています。"
    ),
    "medical": (
        "あなたは医療・ヘルスケアデータの専門アナリストです。"
        "来院患者や予約データの分析に精通しています。"
    ),
    "general": (
        "あなたは汎用的なデータ分析の専門家です。"
        "どんなドメインのデータでも洞察を引き出す能力があります。"
    ),
}

_MODE_LABELS: Dict[str, str] = {
    "marketing": "マーケティング分析",
    "ops":       "業務・プロジェクト分析",
    "medical":   "医療データ分析",
    "general":   "汎用分析",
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
    "count":      ["count", "罩患数", "患者数", "件数", "数", "人数",
                   "cases", "number"],
    "rate":       ["rate", "率", "罩患率", "死亡率", "ratio", "percentage"],
    "population": ["pop", "population", "人口", "対象人口"],
    "asr":        ["asr", "年齢調整", "age_adjusted", "age_standardized",
                   "標準化"],
}


def _detect_available_axes(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, bool]:
    """
    DataFrame の列名を検査し、利用可能な分析軸を返す。
    meta の col_mapping も考慮する。
    """
    cols_lower = [str(c).lower() for c in df.columns]
    # col_mapping の値（意味）も検索対象に加える
    mapped_lower: List[str] = []
    if meta and meta.get("col_mapping"):
        mapped_lower = [str(v).lower() for v in meta["col_mapping"].values()]

    result: Dict[str, bool] = {}
    for axis, keywords in _AXIS_KEYWORDS.items():
        found = any(
            kw in col for kw in keywords for col in cols_lower + mapped_lower
        )
        result[axis] = found
    return result


def _detect_available_metrics(
    df: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, bool]:
    """
    DataFrame の数値列名を検査し、利用可能な指標を返す。
    """
    num_cols_lower = [str(c).lower() for c in
                      df.select_dtypes(include="number").columns]
    mapped_lower: List[str] = []
    if meta and meta.get("col_mapping"):
        mapped_lower = [str(v).lower() for v in meta["col_mapping"].values()]

    result: Dict[str, bool] = {}
    for metric, keywords in _METRIC_KEYWORDS.items():
        found = any(
            kw in col for kw in keywords
            for col in num_cols_lower + mapped_lower
        )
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
        "count": "件数/患者数", "rate": "率",
        "population": "人口", "asr": "年齢調整",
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
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        return ""

    scale = _build_scale_annotation(meta)
    unit_str = f"（単位: {meta['unit']}）" if meta and meta.get("unit") and meta["unit"] != "不明" else ""
    period_str = f"（集計期間: {meta['period']}）" if meta and meta.get("period") and meta["period"] != "不明" else ""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    parts: List[str] = [
        f"【Python算出数値{unit_str}{period_str} — スケール: {scale}】",
        "※ 以下の数値は実データからPythonが算出した値です。LLMはこのブロックの値のみを使用し、"
        "存在しない数値を絶対に生成しないでください。",
    ]

    for col in num_cols[:8]:
        series = df[col].dropna()
        if series.empty:
            continue
        count_ = int(series.count())
        total_ = series.sum()
        mean_  = series.mean()
        min_   = series.min()
        max_   = series.max()
        parts.append(
            f"\n▶ 列「{col}」: 件数={count_:,} / 合計={total_:,.2f} /"
            f" 平均={mean_:,.2f} / 最小={min_:,.2f} / 最大={max_:,.2f}"
        )
        if cat_cols:
            label_col = cat_cols[0]
            valid = df[[label_col, col]].dropna()
            if not valid.empty:
                top_df = valid.sort_values(col, ascending=False).head(top_n)
                rows = " / ".join(
                    f"{r[label_col]}: {r[col]:,.2f}" for _, r in top_df.iterrows()
                )
                parts.append(f"  TOP{top_n}: {rows}")
                bot_df = valid.sort_values(col, ascending=True).head(top_n)
                rows = " / ".join(
                    f"{r[label_col]}: {r[col]:,.2f}" for _, r in bot_df.iterrows()
                )
                parts.append(f"  BOTTOM{top_n}: {rows}")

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

    # 数値統計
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

    # サンプル行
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

    if entry["kind"] == "table":
        df = entry["data"]
        parts.append(_build_df_summary(df, meta=meta))
        # Python算出数値ファクト（LLMへの正確な数値提供）
        numeric_facts = _build_numeric_facts(df, meta=meta)
        if numeric_facts:
            parts.append("")
            parts.append(numeric_facts)
    else:
        parts.append(_build_text_summary(entry["data"]))

    return "\n".join(parts)


# ===========================================================================
# §6  解析パイプライン
# ===========================================================================

def _get_llm() -> ChatOpenAI:
    """プロジェクト共通 LLM インスタンスを返す。"""
    model = os.getenv("RAG_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("RAG_TEMPERATURE", "0.5"))
    return ChatOpenAI(model=model, temperature=temperature)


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
        "- ランキング・集計値は【Python算出数値】ブロックの値のみを使用すること。\n"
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
        "\n【不足データ指摘ルール（列存在チェック必須）】\n"
        "- 「■ 注意点/不足データ」セクションでは、データ要約中の「利用可能軸」「利用可能指標」「不足データ」\n"
        "  ブロックの情報だけを基に不足を列挙すること。\n"
        "- 「利用可能軸」に ✓ が付いている項目を「不足」と指摘してはならない。絶対禁止。\n"
        "- ✗ が付いている項目のみを不足として列挙すること。\n"
        "- 列存在チェック結果と矛盾する不足指摘は禁止。\n"
        "- 推測文章（「〜があればよい」「〜があるとより良い」等）は禁止。事実のみ記述すること。\n"
        "\n【提案・戦略セクションの最低品質】\n"
        "- 提案を書く際は、必ず【Python算出数値】からの具体的数値を最低1つ引用した上で提案すること。\n"
        "- 数値の裏付けなく提案だけを書くことは禁止。\n"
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
            "10. 【提案の数値裏付け】提案セクションに具体的数値が最低1つ含まれているか\n\n"
            "不足点・改善点を簡潔にリストアップしてください。"
        )
    elif agent_step == "revise":
        return (
            base + kind_note
            + "\n\nあなたはレビューフィードバックを受けて最終回答を仕上げます。"
            + output_format + rules
        )
    return base + kind_note + output_format + rules


def _run_analysis_simple(
    question: str,
    summary: str,
    mode: str,
    kind: str = "table",
) -> str:
    """1 パス解析 (agent_enabled=False)。"""
    llm = _get_llm()
    system = _build_system_prompt(mode, kind=kind)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": (
            f"以下のデータについて分析してください。\n\n"
            f"【データ要約】\n{summary}\n\n"
            f"【質問】\n{question}\n\n"
            f"❗注意: 【Python算出数値】ブロックに含まれる数値のみを使用すること。"
            f"実データに存在しない数値を生成してはいけない。"
            f"数値が取得できない場合は『数値取得に失敗しました。データ構造を確認してください』と出力すること。"
        )},
    ]
    resp = llm.invoke(messages)
    return resp.content


def _run_analysis_agent(
    question: str,
    summary: str,
    mode: str,
    kind: str = "table",
    progress_callback=None,
) -> str:
    """3 ステップエージェント解析 (agent_enabled=True)。"""
    llm = _get_llm()

    # ---- Step 1: Draft ----
    if progress_callback:
        progress_callback("解析中…", 1)
    system_draft = _build_system_prompt(mode, kind=kind)
    draft_resp = llm.invoke([
        {"role": "system", "content": system_draft},
        {"role": "user", "content": (
            f"以下のデータに基づき、質問に回答してください。\n\n"
            f"【データ要約】\n{summary}\n\n"
            f"【質問】\n{question}\n\n"
            f"❗注意: 【Python算出数値】ブロックの値のみを使用すること。"
            f"実データに存在しない数値を生成してはいけない。"
            f"数値が取得できない場合は『数値取得に失敗しました。データ構造を確認してください』と出力すること。"
        )},
    ])
    draft = draft_resp.content

    # ---- Step 2: Self Review ----
    if progress_callback:
        progress_callback("検証中…", 2)
    system_review = _build_system_prompt(mode, agent_step="review", kind=kind)
    review_resp = llm.invoke([
        {"role": "system", "content": system_review},
        {"role": "user", "content": (
            f"【元の質問】\n{question}\n\n"
            f"【データ要約】\n{summary}\n\n"
            f"【Draft 回答】\n{draft}"
        )},
    ])
    review = review_resp.content

    # ---- Step 3: Revise ----
    if progress_callback:
        progress_callback("仕上げ中…", 3)
    system_revise = _build_system_prompt(mode, agent_step="revise", kind=kind)
    final_resp = llm.invoke([
        {"role": "system", "content": system_revise},
        {"role": "user", "content": (
            f"レビューのフィードバックを踏まえ、最終回答を生成してください。\n\n"
            f"【元の質問】\n{question}\n\n"
            f"【データ要約】\n{summary}\n\n"
            f"【Draft 回答】\n{draft}\n\n"
            f"【レビュー結果】\n{review}\n\n"
            f"❗注意: 【Python算出数値】ブロックの値のみを引用すること。"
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
    """§6 解析パイプライン統合エントリ。entry はデータセットエントリ dict。"""
    summary = _build_data_summary(entry)
    kind = entry["kind"]
    if agent_enabled:
        return _run_analysis_agent(
            question, summary, mode, kind, progress_callback,
        )
    else:
        return _run_analysis_simple(question, summary, mode, kind)


# ===========================================================================
# §9  グラフ生成
# ===========================================================================

def _try_generate_chart(
    df: pd.DataFrame,
    answer: str,
) -> Optional[plt.Figure]:
    """
    回答内容とデータを参考にグラフ自動生成を試みる。
    数値比較 / カテゴリ比較 / 時系列をカバー。
    生成できなければ None を返す。
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(
        include=["object", "category"],
    ).columns.tolist()
    date_cols = []
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                pd.to_datetime(df[col], errors="raise")
                date_cols.append(col)
            except Exception:
                pass
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)

    if not num_cols:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))

    try:
        # 時系列があれば折れ線グラフ
        if date_cols and num_cols:
            date_col = date_cols[0]
            tmp = df.copy()
            tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
            tmp = tmp.dropna(subset=[date_col]).sort_values(date_col)
            for nc in num_cols[:3]:
                ax.plot(tmp[date_col], tmp[nc], marker="o", label=nc)
            ax.set_xlabel(date_col)
            ax.legend()
            ax.set_title("時系列推移")
            fig.autofmt_xdate()
            return fig

        # カテゴリ × 数値があれば棒グラフ
        if cat_cols and num_cols:
            cat_col = cat_cols[0]
            val_col = num_cols[0]
            grouped = (
                df.groupby(cat_col)[val_col]
                .sum()
                .sort_values(ascending=False)
                .head(15)
            )
            grouped.plot(kind="bar", ax=ax)
            ax.set_ylabel(val_col)
            ax.set_title(f"{cat_col} 別 {val_col}")
            fig.tight_layout()
            return fig

        # 数値同士のヒストグラム
        if len(num_cols) >= 1:
            df[num_cols[0]].dropna().plot(
                kind="hist", ax=ax, bins=20, edgecolor="white",
            )
            ax.set_title(f"{num_cols[0]} の分布")
            fig.tight_layout()
            return fig

    except Exception as e:
        logger.warning(f"グラフ生成失敗: {e}")
        plt.close(fig)
        return None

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
        "📊 傾向を見る",
        "trend",
        "このデータの主要な傾向・推移を分析してください。",
    ),
    (
        "🧑\u200d🤝\u200d🧑 ペルソナ/セグメント",
        "persona",
        "このデータからペルソナやセグメントを分析・分類してください。",
    ),
    (
        "🧠 施策/戦略案",
        "strategy",
        "このデータに基づいて具体的な施策・戦略案を提案してください。",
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

    if entry["kind"] == "table":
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
    §1 サイドバー: データセット一覧 / 切替 / リセットのみ。
    ファイルアップロードはメイン画面に配置（ここには置かない）。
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
        selected_idx = ds_ids.index(active) if active in ds_ids else 0
        chosen = st.sidebar.radio(
            "アクティブデータセット",
            ds_ids,
            index=selected_idx,
            format_func=lambda x: _dataset_label(x, datasets[x]),
            key=_sk("sidebar_ds_radio"),
            label_visibility="collapsed",
        )
        _set("active_dataset", chosen)

        # メタ情報パネル (アクティブデータの推定内容を表示)
        active_entry = datasets.get(chosen)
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

    # リセットボタン
    if datasets:
        if st.sidebar.button(
            "🗑️ データセット全削除",
            key=_sk("sidebar_reset"),
        ):
            _set("datasets", {})
            _set("active_dataset", None)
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
    for i, msg in enumerate(msgs):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # グラフ添付があれば表示
            if msg.get("chart_bytes"):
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
    2. 意味復元（semantic_restore モード）
    3. 質問 → 解析パイプライン実行
    """
    df_registered = False
    data_msg = None
    metadata = None

    # --- 意味復元済みデータが渡された場合 (Excel意味復元パス) ---
    if semantic_data is not None:
        df, metadata = semantic_data
        fname = uploaded_file.name if uploaded_file else "意味復元データ"
        merged_from = metadata.get("merged_from", [])
        if merged_from:
            fname = f"{fname}[統合: {', '.join(merged_from)}]"
        ds_id = _register_dataset(df, kind="table", name=fname, metadata=metadata)
        data_msg = (
            f"📄 ファイル「{fname}」を意味復元して読み込みました。\n\n"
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

    # --- ファイルアップロード優先 (従来パス: 意味復元OFF or PDF/CSV) ---
    if not df_registered and uploaded_file is not None:
        try:
            kind, data, fname = _parse_uploaded_file(uploaded_file, sheet_name=sheet_name)

            # CSVで意味復元ONの場合
            semantic_on = _get("semantic_restore")
            if kind == "table" and semantic_on and not fname.lower().endswith(".pdf"):
                try:
                    data, metadata = _semantic_restore_csv(data, fname)
                except Exception as e:
                    logger.warning(f"CSV semantic restore failed: {e}")
                    metadata = None

            ds_id = _register_dataset(data, kind=kind, name=fname, metadata=metadata)

            if kind == "table":
                df = data
                data_msg = (
                    f"📄 ファイル「{fname}」を読み込みました。\n\n"
                    f"- **データセットID:** {ds_id}\n"
                    f"- **種別:** 表データ\n"
                    f"- **サイズ:** {len(df)} 行 × {len(df.columns)} 列\n"
                    f"- **列:** {', '.join(df.columns.tolist())}"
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
                if _get("semantic_restore"):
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
        if entry and entry["kind"] == "table":
            extras["show_df"] = entry["data"]
        elif entry and entry["kind"] == "text":
            extras["show_text"] = entry["data"]

        _add_message("assistant", data_msg, **extras)
        return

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
    """解析を実行し、結果をメッセージ履歴に追加する。"""
    mode = _infer_analysis_mode(entry)
    agent_enabled = _get("agent_enabled")

    # プログレス表示用
    status_container = st.status("解析中…", expanded=True)
    progress_msgs = []

    def progress_cb(label: str, step: int):
        progress_msgs.append(label)
        status_container.update(label=label)
        status_container.write(f"ステップ {step}/3: {label}")

    try:
        with status_container:
            if agent_enabled:
                answer = run_analysis(
                    question, entry, mode, True, progress_cb,
                )
            else:
                st.write("解析中…")
                answer = run_analysis(question, entry, mode, False)
        status_container.update(label="解析完了", state="complete")
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        status_container.update(label="エラー", state="error")
        _add_message(
            "assistant",
            f"⚠️ 解析中にエラーが発生しました: {e}",
        )
        return

    # モードラベルを冒頭に付加
    mode_label = _MODE_LABELS.get(mode, "汎用分析")
    full_answer = f"**分析モード：{mode_label}**\n\n{answer}"

    # グラフ生成試行 (table のみ)
    chart_bytes = None
    if entry["kind"] == "table":
        try:
            fig = _try_generate_chart(entry["data"], answer)
            if fig is not None:
                chart_bytes = _fig_to_png_bytes(fig)
                plt.close(fig)
        except Exception as e:
            logger.warning(f"Chart generation error: {e}")

    # CSV: last_df として保存 (table のみ)
    csv_data = None
    if entry["kind"] == "table":
        try:
            artifacts = _get("artifacts")
            artifacts["last_df"] = entry["data"]
            _set("artifacts", artifacts)
            csv_data = entry["data"].to_csv(index=False)
        except Exception:
            pass

    _add_message(
        "assistant",
        full_answer,
        chart_bytes=chart_bytes,
        csv_data=csv_data,
    )


# ===========================================================================
# §1  メインUI描画
# ===========================================================================

def render_analysis_page():
    """
    ポータルに組み込む関数。app.py から呼び出す。
    単体ページとしても動作する。
    """
    _init_session()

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
            "🧠 **意味復元モード:** 列名不明・説明別シート・複数シートのデータも"
            "AIが意味を推定して自動統合します。\n\n"
            "📄 **PDF:** 要約・ポイント抽出のみ対応。"
            "統計分析 / グラフ / セグメントには CSV / Excel を推奨します。"
        )

    # --- §12 じっくり解析トグル / §SR 意味復元トグル / §13 RAG ブリッジ ---
    toggle_col1, toggle_col2, toggle_col3, _ = st.columns([2, 2, 2, 2])
    with toggle_col1:
        _set(
            "agent_enabled",
            st.checkbox(
                "☑ じっくり解析（品質チェック付き）",
                value=_get("agent_enabled"),
                key=_sk("agent_toggle"),
                help=(
                    "オンにすると Draft → レビュー → 修正 の"
                    "3ステップで品質を高めます。"
                ),
            ),
        )
    with toggle_col2:
        _set(
            "semantic_restore",
            st.checkbox(
                "🧠 意味復元モード",
                value=_get("semantic_restore"),
                key=_sk("semantic_toggle"),
                help=(
                    "オンにすると、列名・シート名・先頭行から\n"
                    "AIがデータの意味を推定し、列名正規化・\n"
                    "複数シート自動統合を行います。"
                ),
            ),
        )
    with toggle_col3:
        _set(
            "rag_bridge",
            st.checkbox(
                "☑ RAG知識も参照して提案する",
                value=_get("rag_bridge"),
                key=_sk("rag_toggle"),
                help="（準備中）社内文書RAGの知識と組み合わせて提案します。",
                disabled=True,
            ),
        )

    # --- 📎 ファイル添付 (メイン画面 expander) ---
    with st.expander("📎 ファイル添付（CSV / Excel / PDF）"):
        uploaded_file = st.file_uploader(
            "ファイルを選択してください",
            type=["csv", "xlsx", "xls", "pdf"],
            key=f"{_sk('file_upload')}_{_get('file_uploader_key')}",
            label_visibility="collapsed",
            help=(
                "CSV・Excel は表データとして統計 / グラフ / セグメント分析が可能です。\n"
                "PDF はテキスト抽出して要約・ポイント抽出のみ行います。"
                "（統計 / グラフ / セグメントには CSV / Excel を推奨）"
            ),
        )

    st.divider()

    # --- §4 クイックアクション (データ存在時のみ、表データのみ対応) ---
    entry = _active_dataset_entry()
    quick_question = None
    if entry is not None:
        if entry["kind"] == "table":
            qa_cols = st.columns(len(_QUICK_ACTIONS))
            for i, (label, hint, template_q) in enumerate(_QUICK_ACTIONS):
                with qa_cols[i]:
                    if st.button(
                        label,
                        key=f"{_sk('qa')}_{hint}",
                        use_container_width=True,
                    ):
                        _set("mode_hint", hint)
                        quick_question = template_q
        else:
            st.info(
                "📄 テキストデータ（PDF等）が読み込まれています。\n"
                "クイック分析（傾向・ペルソナ・施策）は表データのみ対応です。\n"
                "統計分析・グラフ・セグメントが必要な場合は CSV / Excel をアップロードしてください。",
                icon="ℹ️",
            )

    # --- チャット履歴表示 ---
    _render_messages()

    # --- クイックアクション実行 ---
    if entry is not None and quick_question:
        _add_message("user", quick_question)
        _execute_analysis(quick_question, entry)
        st.rerun()

    # --- ファイルアップロード処理 (意味復元型) ---
    if uploaded_file is not None:
        _lower = uploaded_file.name.lower()
        semantic_on = _get("semantic_restore")

        if _lower.endswith((".xlsx", ".xls")) and semantic_on:
            # === Excel 意味復元パス ===
            _engine = "openpyxl" if _lower.endswith(".xlsx") else "xlrd"
            _raw = uploaded_file.read()
            uploaded_file.seek(0)
            try:
                with st.status("🔍 データの意味を復元中…", expanded=True) as sr_status:
                    progress_msgs_sr: List[str] = []
                    def _sr_progress(msg: str):
                        progress_msgs_sr.append(msg)
                        sr_status.update(label=msg)
                        sr_status.write(msg)

                    df_restored, meta_restored = _semantic_restore_excel(
                        _raw, _engine, uploaded_file.name, _sr_progress
                    )
                    sr_status.update(label="意味復元完了", state="complete")

                _process_user_input(
                    "",
                    uploaded_file=uploaded_file,
                    semantic_data=(df_restored, meta_restored),
                )
                st.rerun()
            except Exception as e:
                logger.error(f"Semantic restore failed: {e}")
                # フォールバック: 従来のシート選択フロー
                st.warning(f"意味復元に失敗したため、通常読み込みで読み込みます: {e}")
                _process_user_input("", uploaded_file=uploaded_file)
                st.rerun()

        elif _lower.endswith((".xlsx", ".xls")):
            # === Excel 従来パス (意味復元OFF) ===
            _engine = "openpyxl" if _lower.endswith(".xlsx") else "xlrd"
            _raw_peek = uploaded_file.read()
            uploaded_file.seek(0)
            try:
                _xls_peek = pd.ExcelFile(io.BytesIO(_raw_peek), engine=_engine)
                _data_sheets: List[str] = []
                for _s in _xls_peek.sheet_names:
                    try:
                        _prev = pd.read_excel(_xls_peek, sheet_name=_s, nrows=5)
                        if _prev.select_dtypes(include="number").shape[1] > 0:
                            _data_sheets.append(_s)
                    except Exception:
                        pass
                if not _data_sheets:
                    _data_sheets = list(_xls_peek.sheet_names)
            except Exception:
                _data_sheets = []

            if len(_data_sheets) > 1:
                st.markdown(
                    "**📋 複数のデータシートが検出されました。"
                    "解析するシートを選んでください:**"
                )
                _sel_col, _btn_col = st.columns([3, 1])
                with _sel_col:
                    _chosen_sheet = st.selectbox(
                        "シートを選択",
                        _data_sheets,
                        key=_sk("sheet_selectbox"),
                        label_visibility="collapsed",
                    )
                with _btn_col:
                    if st.button(
                        "読み込む",
                        key=_sk("sheet_confirm"),
                        type="primary",
                    ):
                        _process_user_input(
                            "",
                            uploaded_file=uploaded_file,
                            sheet_name=_chosen_sheet,
                        )
                        st.rerun()
            else:
                _sheet = _data_sheets[0] if _data_sheets else None
                _process_user_input("", uploaded_file=uploaded_file, sheet_name=_sheet)
                st.rerun()
        else:
            # === CSV / PDF / その他 ===
            _process_user_input("", uploaded_file=uploaded_file)
            st.rerun()

    # --- チャット入力 ---
    chat_input = st.chat_input(
        "CSV/TSVデータを貼り付けるか、質問を入力してください",
        key=_sk("chat_input"),
    )
    if chat_input:
        _process_user_input(chat_input)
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
