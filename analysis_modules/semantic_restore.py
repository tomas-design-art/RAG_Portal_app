"""
analysis_modules/semantic_restore.py — 意味復元ロジック（UI非依存）
===================================================================
§SR セクション: LLM メタ推定・シート分類・列名正規化・Excel復元。
st.write / st.warning / st.session_state に依存しない純粋関数群。

ログは戻り値またはコールバックで返す。
"""
from __future__ import annotations

import io
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from analysis_modules.merge import (
    normalize_name_token,
    normalize_merge_columns,
    ffill_category_columns,
    coerce_numeric_signal_columns,
    heuristic_repair_header_misalignment,
    find_merge_keys,
    apply_source_suffix,
    calc_nonnull_ratio,
    choose_best_single_sheet,
)

logger = logging.getLogger("analysis")

# ---------------------------------------------------------------------------
# LLM プロンプトテンプレート
# ---------------------------------------------------------------------------
SR_INFER_PROMPT = """\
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

SR_MERGE_PROMPT = """\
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

SR_DESC_EXTRACT_PROMPT = """\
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


# ---------------------------------------------------------------------------
# シート分類
# ---------------------------------------------------------------------------
def classify_sheet(
    df: pd.DataFrame,
    sheet_name: str = "",
    num_col_threshold: int = 1,
    num_ratio_threshold: float = 0.3,
    row_threshold: int = 3,
) -> str:
    """シートを 'data' または 'description' に分類する。"""
    _sn = normalize_name_token(sheet_name)
    if any(k in _sn for k in ("number", "rate", "asr", "detail", "pop")):
        return "data"

    if df.empty or df.shape[1] == 0:
        return "description"
    if len(df) < row_threshold:
        num_cols = df.select_dtypes(include="number").shape[1]
        if num_cols == 0:
            return "description"
    num_cols = df.select_dtypes(include="number").shape[1]
    ratio = num_cols / df.shape[1]
    if ratio >= num_ratio_threshold and num_cols >= num_col_threshold:
        return "data"
    if num_cols < num_col_threshold or ratio < num_ratio_threshold:
        return "description"
    return "data"


# ---------------------------------------------------------------------------
# LLM 呼び出し（純粋関数）
# ---------------------------------------------------------------------------
def llm_extract_description_context(
    filename: str,
    sheet_name: str,
    df: pd.DataFrame,
    llm_invoke: Callable = None,
    max_chars: int = 800,
) -> Dict[str, Any]:
    """説明シートから意味コンテキストを LLM で抽出する。

    GPT-5-mini + Pydantic Structured Outputs を使用。
    llm_invoke 引数は後方互換のため残すが、使用しない (deprecated)。
    """
    from analysis_modules.mapping_agent import generate_description_context

    result = generate_description_context(
        filename=filename,
        sheet_name=sheet_name,
        df=df,
        max_chars=max_chars,
    )
    return result.model_dump()


def llm_infer_sheet_metadata(
    filename: str,
    sheet_name: str,
    df: pd.DataFrame,
    llm_invoke: Callable = None,
    semantic_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """§SR-1: LLMでシートの意味を推定する。

    GPT-5-mini + Pydantic Structured Outputs を使用。
    llm_invoke 引数は後方互換のため残すが、使用しない (deprecated)。
    """
    from analysis_modules.mapping_agent import generate_mapping_schema

    result = generate_mapping_schema(
        filename=filename,
        sheet_name=sheet_name,
        df=df,
        semantic_context=semantic_context,
    )
    return result.model_dump()


def llm_judge_merge(
    sheets_meta: List[Dict[str, Any]],
    llm_invoke: Callable = None,
) -> Dict[str, Any]:
    """§SR-3: 複数シートの統合可否を判断する。

    GPT-5-mini + Pydantic Structured Outputs を使用。
    llm_invoke 引数は後方互換のため残すが、使用しない (deprecated)。
    """
    from analysis_modules.mapping_agent import generate_merge_judgment

    result = generate_merge_judgment(sheets_meta=sheets_meta)
    return result.model_dump()


# ---------------------------------------------------------------------------
# 列名正規化
# ---------------------------------------------------------------------------
def normalize_column_names(
    df: pd.DataFrame,
    col_mapping: Dict[str, str],
) -> pd.DataFrame:
    """§SR-4: 列名を意味付き英語名に正規化する。"""
    rename_map = {}
    for orig, semantic in col_mapping.items():
        if orig in df.columns and semantic and semantic != orig:
            rename_map[orig] = f"{semantic} ({orig})"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


# ---------------------------------------------------------------------------
# JSON/ヘッダー解析ユーティリティ
# ---------------------------------------------------------------------------
def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Gemini返答テキストから JSON オブジェクトを抽出する。"""
    if not text:
        return None

    candidates: List[str] = []

    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        candidates.append(m.group(1).strip())

    m2 = re.search(r"```\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m2:
        candidates.append(m2.group(1).strip())

    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and first < last:
        candidates.append(text[first:last + 1].strip())

    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def normalize_header_value(v: Any) -> Any:
    """header 引数に使える形 (int/list[int]) に正規化する。"""
    if isinstance(v, int):
        return v if v >= 0 else None
    if isinstance(v, str) and v.isdigit():
        return int(v)
    if isinstance(v, list):
        out: List[int] = []
        for x in v:
            if isinstance(x, int) and x >= 0:
                out.append(x)
            elif isinstance(x, str) and x.isdigit():
                out.append(int(x))
        if out:
            return out
    return None


def resolve_sheet_header_idx(
    header_spec: Dict[str, Any], sheet_name: str
) -> int | List[int]:
    """シート名優先で header_idx を解決する。"""
    if not header_spec:
        return 0

    normalized_name = normalize_name_token(sheet_name)

    if sheet_name in header_spec:
        v = normalize_header_value(header_spec.get(sheet_name))
        if v is not None:
            return v

    for k, raw_v in header_spec.items():
        if normalize_name_token(k) == normalized_name:
            v = normalize_header_value(raw_v)
            if v is not None:
                return v

    for k in ("_primary", "default"):
        v = normalize_header_value(header_spec.get(k))
        if v is not None:
            return v

    return 0


# ---------------------------------------------------------------------------
# SemanticRestoreResult — 復元結果のデータクラス
# ---------------------------------------------------------------------------
class SemanticRestoreResult:
    """semantic_restore_excel_core の戻り値。"""
    __slots__ = ("df", "metadata", "sheet_dfs", "log_messages", "warnings")

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.metadata: Dict[str, Any] = {}
        self.sheet_dfs: Dict[str, pd.DataFrame] = {}
        self.log_messages: List[str] = []
        self.warnings: List[str] = []


def semantic_restore_excel_core(
    raw_bytes: bytes,
    engine: str,
    filename: str,
    visual_context_text: str,
    llm_invoke: Callable,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> SemanticRestoreResult:
    """
    §SR メイン: Excel ファイルを意味復元する純粋ロジック。

    st.write / st.session_state を使わず、結果を SemanticRestoreResult で返す。

    Args:
        llm_invoke: LLM呼び出し関数 (messages) -> response_content_str
        progress_callback: 進捗コールバック (label) -> None
    """
    result = SemanticRestoreResult()

    xls = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
    all_sheets = xls.sheet_names

    # ---- 0. Gemini 返答から header_idx 抽出 ----
    header_spec: Dict[str, Any] = {}
    if visual_context_text:
        parsed = extract_json_from_text(visual_context_text)
        if parsed is None:
            result.warnings.append(
                "Geminiからヘッダー情報(JSON)を抽出できませんでした。デフォルトで読み込みます。"
            )
            logger.warning(
                "Gemini header JSON extraction failed; using default header=0"
            )
        else:
            h = parsed.get("header_idx", parsed)
            if isinstance(h, dict):
                header_spec = h
            else:
                hv = normalize_header_value(h)
                if hv is not None:
                    header_spec = {"_primary": hv}
                else:
                    result.warnings.append(
                        "Geminiからヘッダー情報(JSON)を抽出できませんでした。"
                        "デフォルトで読み込みます。"
                    )

    # ---- 1. 全シート読み込み + data/description 分類 ----
    sheet_dfs: Dict[str, pd.DataFrame] = {}
    data_sheets: List[str] = []
    desc_sheets: List[str] = []

    if progress_callback:
        progress_callback("シート構造を解析中…")

    for s in all_sheets:
        try:
            header_idx = resolve_sheet_header_idx(header_spec, s)
            df_s = pd.read_excel(xls, sheet_name=s, header=header_idx)
            df_s, _hdr_fix = heuristic_repair_header_misalignment(df_s)
            if _hdr_fix.get("applied"):
                result.log_messages.append(
                    f"{s} ヘッダー自己修復を適用: {_hdr_fix.get('rename_map')}"
                )
            df_s = normalize_merge_columns(df_s)
            df_s = ffill_category_columns(df_s)
            df_s = coerce_numeric_signal_columns(df_s)
            result.log_messages.append(
                f"{s} 読み込み行数: {len(df_s)}行 (header={header_idx})"
            )
            if progress_callback and header_spec:
                progress_callback(f"シート「{s}」を header={header_idx} で読み込み")
            if df_s.empty or df_s.shape[0] == 0:
                continue
            sheet_dfs[s] = df_s
            if classify_sheet(df_s, sheet_name=s) == "data":
                data_sheets.append(s)
            else:
                desc_sheets.append(s)
        except Exception as e:
            logger.warning(f"Sheet read failed with header hint ({s}): {e}")
            try:
                df_s = pd.read_excel(xls, sheet_name=s, header=0)
                df_s, _hdr_fix = heuristic_repair_header_misalignment(df_s)
                if _hdr_fix.get("applied"):
                    result.log_messages.append(
                        f"{s} ヘッダー自己修復を適用: {_hdr_fix.get('rename_map')}"
                    )
                df_s = normalize_merge_columns(df_s)
                df_s = ffill_category_columns(df_s)
                df_s = coerce_numeric_signal_columns(df_s)
                result.log_messages.append(
                    f"{s} 読み込み行数: {len(df_s)}行 (header=0 fallback)"
                )
                if df_s.empty or df_s.shape[0] == 0:
                    continue
                sheet_dfs[s] = df_s
                if classify_sheet(df_s, sheet_name=s) == "data":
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
        ctx = llm_extract_description_context(filename, s, sheet_dfs[s], llm_invoke)
        ctx["_sheet_name"] = s
        desc_contexts.append(ctx)

    if desc_contexts:
        for ctx in desc_contexts:
            for key in ("subject", "period", "region", "unit"):
                val = ctx.get(key, "")
                if val and val != "不明" and not semantic_context.get(key):
                    semantic_context[key] = val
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
        semantic_context["metrics"] = list(dict.fromkeys(all_metrics))
        semantic_context["definitions"] = all_defs
        semantic_context["notes"] = " / ".join(all_notes)
        semantic_context["source_sheets"] = [c["_sheet_name"] for c in desc_contexts]

    if not data_sheets:
        data_sheets = list(sheet_dfs.keys())

    # ---- 3. データシート → LLM メタ推定 ----
    sheets_meta: List[Dict[str, Any]] = []
    for s in data_sheets:
        if progress_callback:
            progress_callback(f"シート「{s}」の意味を推定中…")
        meta = llm_infer_sheet_metadata(
            filename, s, sheet_dfs[s], llm_invoke,
            semantic_context=semantic_context if semantic_context else None,
        )
        meta["_sheet_name"] = s
        meta["_rows"] = len(sheet_dfs[s])
        meta["_cols"] = len(sheet_dfs[s].columns)
        meta["_num_cols"] = sheet_dfs[s].select_dtypes(include="number").shape[1]
        sheets_meta.append(meta)

    # ---- 4. 複数シート統合判定 ----
    merged_df = None
    merge_info: Dict[str, Any] = {}
    merged_from: List[str] = []

    if len(sheets_meta) >= 2:
        if progress_callback:
            progress_callback("シート統合の判定中…")
        merge_info = llm_judge_merge(sheets_meta, llm_invoke)

        if merge_info.get("mergeable", False):
            target_dfs = {s: sheet_dfs[s] for s in data_sheets if s in sheet_dfs}
            from analysis_modules.merge import auto_merge_sheets_core
            merged_df, merge_logs, merge_warns = auto_merge_sheets_core(
                target_dfs, sheets_meta, merge_info,
            )
            result.log_messages.extend(merge_logs)
            result.warnings.extend(merge_warns)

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
        final_df = normalize_column_names(final_df, col_mapping)

    # ---- 7. metadata 生成 ----
    def _pick(key: str) -> str:
        v = semantic_context.get(key, "")
        if v and v != "不明":
            return v
        return primary_meta.get(key, "不明")

    metadata: Dict[str, Any] = {
        "subject": _pick("subject"),
        "region": _pick("region"),
        "period": _pick("period"),
        "unit": _pick("unit"),
        "population": primary_meta.get("population", "不明"),
        "summary": primary_meta.get("summary", ""),
        "col_mapping": col_mapping,
        "confidence": primary_meta.get("confidence", "low"),
        "merged_from": merged_from,
        "semantic_context": semantic_context,
        "desc_sheets": desc_sheets,
        "all_sheets_meta": [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in sheets_meta
        ],
        "merge_info": merge_info,
        "_sheet_dfs": sheet_dfs,
    }

    result.df = final_df
    result.metadata = metadata
    result.sheet_dfs = sheet_dfs
    return result


def semantic_restore_csv(
    df: pd.DataFrame,
    filename: str,
    llm_invoke: Callable,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """CSV / テキスト貼り付けデータに対する意味復元。"""
    meta = llm_infer_sheet_metadata(
        filename, "（CSVデータ）", df, llm_invoke,
    )

    col_mapping = meta.get("col_mapping", {})
    if col_mapping:
        df = normalize_column_names(df, col_mapping)

    metadata: Dict[str, Any] = {
        "subject": meta.get("subject", "不明"),
        "region": meta.get("region", "不明"),
        "period": meta.get("period", "不明"),
        "unit": meta.get("unit", "不明"),
        "population": meta.get("population", "不明"),
        "summary": meta.get("summary", ""),
        "col_mapping": col_mapping,
        "confidence": meta.get("confidence", "low"),
        "merged_from": [],
    }
    return df, metadata


def format_meta_message(metadata: Dict[str, Any], name: str) -> str:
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

    col_map = metadata.get("col_mapping", {})
    if col_map:
        lines.append("")
        lines.append("**列名の意味推定:**")
        for orig, semantic in list(col_map.items())[:15]:
            lines.append(f"  - `{orig}` → **{semantic}**")

    merged = metadata.get("merged_from", [])
    if merged:
        lines.append("")
        lines.append(f"📎 **シート統合:** {', '.join(merged)} を自動統合しました。")

    conf = metadata.get("confidence", "low")
    conf_label = {"high": "✅ 高", "medium": "⚠️ 中", "low": "❓ 低"}.get(conf, conf)
    lines.append(f"\n**推定信頼度:** {conf_label}")

    if conf in ("medium", "low"):
        lines.append(
            "\n> 💡 推定に不確実性があります。"
            "解析結果に違和感があれば、上記の推定内容をご確認ください。"
        )

    return "\n".join(lines)
