"""
analysis_modules/merge.py — データセット結合ロジック（UI非依存）
================================================================
§DS-MERGE セクションの純粋な計算・結合処理。
st.write / st.warning / st.session_state には一切依存しない。

ログメッセージは戻り値の一部として返し、呼び出し元（UI層）で表示する。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ---------------------------------------------------------------------------
# 列名正規化ユーティリティ
# ---------------------------------------------------------------------------
def normalize_col_token(col: Any) -> str:
    """列名揺れ吸収用の正規化トークンを作る。"""
    s = unicodedata.normalize("NFKC", str(col)).strip().lower()
    s = s.replace(" ", "").replace("\u3000", "")
    return s


def normalize_name_token(name: Any) -> str:
    """シート名・識別子の揺れ吸収用トークン。"""
    s = unicodedata.normalize("NFKC", str(name)).strip().lower()
    s = s.replace(" ", "").replace("\u3000", "")
    return s


_MERGE_COL_ALIASES: Dict[str, List[str]] = {
    "都道府県": ["都道府県", "都道府県名", "prefecture", "pref", "pref_name"],
    "年": ["年", "年次", "年度", "year", "yr"],
    "性別": ["性別", "男女", "sex", "gender"],
    "年齢階級": ["年齢", "年齢階級", "age", "agegroup", "age_group"],
    "部位": ["部位", "部位名", "site", "cancer_site"],
}


def normalize_merge_columns(df: pd.DataFrame) -> pd.DataFrame:
    """結合前に列名ゆれを吸収してキー一致率を上げる。"""
    rename_map: Dict[str, str] = {}
    token_to_col = {normalize_col_token(c): c for c in df.columns}
    for canonical, aliases in _MERGE_COL_ALIASES.items():
        target_col = None
        for a in aliases:
            t = normalize_col_token(a)
            if t in token_to_col:
                target_col = token_to_col[t]
                break
        if target_col and target_col != canonical:
            rename_map[target_col] = canonical
    if rename_map:
        return df.rename(columns=rename_map)
    return df


def ffill_category_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Excelのセル結合由来の空白をカテゴリ列で前方埋めする。"""
    out = df.copy()
    cat_cols = ["都道府県", "年", "性別", "部位", "年齢階級"]
    for c in cat_cols:
        if c in out.columns:
            out[c] = out[c].ffill()
    return out


def safe_suffix(name: str) -> str:
    """列サフィックスとして安全な文字列にする。"""
    s = re.sub(r"[^0-9A-Za-z_ぁ-んァ-ン一-龥]", "_", str(name))
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "src"


def apply_source_suffix(df: pd.DataFrame, keys: List[str], source_name: str) -> pd.DataFrame:
    """結合キー以外の列にソース名サフィックスを付与して衝突を回避する。"""
    out = df.copy()
    suffix = safe_suffix(source_name)
    rename_map: Dict[str, str] = {}
    for c in out.columns:
        if c in keys:
            continue
        if c.endswith(f"_{suffix}"):
            continue
        rename_map[c] = f"{c}_{suffix}"
    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def calc_nonnull_ratio(df: pd.DataFrame) -> float:
    """DataFrame全体の非NULL率を返す。"""
    if df.empty or df.shape[1] == 0:
        return 0.0
    total = df.shape[0] * df.shape[1]
    if total <= 0:
        return 0.0
    return float(df.notna().sum().sum()) / float(total)


def sheet_priority_score(sheet_name: str) -> int:
    """ロールバック時のシート優先順位。asr > rate > number。"""
    s = normalize_name_token(sheet_name)
    if "asr" in s:
        return 300
    if "rate" in s:
        return 200
    if "number" in s:
        return 100
    return 0


def choose_best_single_sheet(candidates: List[Tuple[str, pd.DataFrame]]) -> Optional[Tuple[str, pd.DataFrame]]:
    """品質劣化時に採用する最良単一シートを選ぶ。"""
    if not candidates:
        return None

    def _score(item: Tuple[str, pd.DataFrame]) -> Tuple[float, float, float, float]:
        name, df = item
        num_cols = df.select_dtypes(include="number").shape[1]
        return (
            float(sheet_priority_score(name)),
            float(num_cols),
            float(calc_nonnull_ratio(df)),
            float(len(df)),
        )

    return max(candidates, key=_score)


def coerce_numeric_signal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """rate/asr/count 系の列を数値型に寄せる。"""
    out = df.copy()
    numeric_hint = re.compile(
        r"(rate|asr|count|ratio|率|件数|人数|人口|罹患|死亡|発生|割合|全年齢"
        r"|0-4|5-9|10-14|15-19|20-24|25-29|30-34|35-39|40-44|45-49"
        r"|50-54|55-59|60-64|65-69|70-74|75-79|80-84|85\+?)",
        re.IGNORECASE,
    )
    for c in out.columns:
        cname = str(c)
        if not numeric_hint.search(cname):
            continue
        s = out[c]
        if pd.api.types.is_numeric_dtype(s):
            continue
        cleaned = s.astype(str)
        cleaned = cleaned.str.replace(r"\s+", "", regex=True)
        cleaned = cleaned.str.replace(",", "", regex=False).str.replace("%", "", regex=False)
        cleaned = cleaned.str.replace("＊", "", regex=False).str.replace("*", "", regex=False)
        cleaned = cleaned.str.replace("－", "-", regex=False).str.replace("—", "-", regex=False)
        cleaned = cleaned.str.replace(r"^<\s*\d+(?:\.\d+)?$", "", regex=True)
        cleaned = cleaned.str.replace(
            r"^(?:-|–|—|－|N/A|NA|nan|None|なし|不明|\.)$", "", regex=True
        )
        cleaned = cleaned.str.replace(r"[^0-9+\-.]", "", regex=True)
        cleaned = cleaned.replace({"": pd.NA, "+": pd.NA, "-": pd.NA, ".": pd.NA})
        out[c] = pd.to_numeric(cleaned, errors="coerce")
    return out


def is_year_like_scalar(v: Any) -> bool:
    """単一値が年(2010-2030)らしいかを判定する。"""
    try:
        n = int(float(str(v).strip()))
        return 2010 <= n <= 2030
    except Exception:
        return False


def detect_year_axis_by_values(df: pd.DataFrame) -> Optional[str]:
    """列名ではなく列値から年次列を推定する。"""
    best_col: Optional[str] = None
    best_score = 0.0
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        nonnull = s.dropna()
        if len(nonnull) < 3:
            continue
        in_range = ((nonnull >= 2010) & (nonnull <= 2030)).mean()
        nuniq = int(nonnull.nunique())
        score = float(in_range) + (0.1 if nuniq >= 2 else 0.0)
        if in_range >= 0.6 and nuniq >= 2 and score > best_score:
            best_score = score
            best_col = c
    return best_col


def heuristic_repair_header_misalignment(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """ヘッダーずれをヒューリスティックに自己修復する。"""
    info: Dict[str, Any] = {"applied": False, "reason": "", "rename_map": {}}
    if df is None or df.empty or df.shape[1] == 0:
        return df, info

    col_labels = [str(c).strip() for c in df.columns]
    has_year_label = any(
        re.fullmatch(r"\d{4}", c) and 2010 <= int(c) <= 2030 for c in col_labels
    )
    if not has_year_label:
        return df, info

    header_row = {c: str(c).strip() for c in df.columns}
    repaired = pd.concat([pd.DataFrame([header_row]), df], ignore_index=True)

    year_col = detect_year_axis_by_values(repaired)

    sex_col = None
    best_sex_ratio = 0.0
    sex_pat = re.compile(r"^(男|女|総数|計|both|male|female)$", re.IGNORECASE)
    for c in repaired.columns:
        ss = repaired[c].astype(str).str.strip()
        ratio = ss.apply(lambda x: bool(sex_pat.match(x))).mean()
        if ratio > best_sex_ratio and ratio >= 0.2:
            best_sex_ratio = float(ratio)
            sex_col = c

    count_col = None
    if year_col is not None:
        cols = list(repaired.columns)
        yi = cols.index(year_col)
        if yi + 1 < len(cols):
            right = cols[yi + 1]
            rr = pd.to_numeric(repaired[right], errors="coerce").dropna()
            if len(rr) >= 3 and rr.median() >= 1000:
                count_col = right

    rename_map: Dict[Any, str] = {}
    if year_col is not None:
        rename_map[year_col] = "year"
    if sex_col is not None and sex_col not in rename_map:
        rename_map[sex_col] = "sex"
    if count_col is not None and count_col not in rename_map:
        rename_map[count_col] = "count"

    if rename_map:
        repaired = repaired.rename(columns=rename_map)
        info["applied"] = True
        info["reason"] = "year-like column labels detected"
        info["rename_map"] = {str(k): v for k, v in rename_map.items()}

    return repaired, info


def find_merge_keys(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    sm_a: Optional[Dict[str, Any]] = None,
    sm_b: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """2つの DataFrame から共通結合キーを検出する。"""
    keys: List[str] = []

    axes_a = sm_a.get("axes", {}) if sm_a else {}
    axes_b = sm_b.get("axes", {}) if sm_b else {}
    for axis_key in ("prefecture", "year", "sex", "age", "site"):
        col_a = axes_a.get(axis_key)
        col_b = axes_b.get(axis_key)
        if col_a and col_b and col_a in df_a.columns and col_b in df_b.columns:
            if col_a == col_b:
                if col_a not in keys:
                    keys.append(col_a)
            else:
                df_b.rename(columns={col_b: col_a}, inplace=True)
                if col_a not in keys:
                    keys.append(col_a)

    key_whitelist = ["都道府県", "年", "性別", "部位", "年齢階級"]
    for c in key_whitelist:
        if c in df_a.columns and c in df_b.columns and c not in keys:
            keys.append(c)

    return keys


# ---------------------------------------------------------------------------
# MergeResult — 結合結果のデータクラス
# ---------------------------------------------------------------------------
class MergeResult:
    """merge_datasets_core / auto_merge_sheets_core の戻り値。"""
    __slots__ = ("merged_df", "all_sheets", "merged_sm", "merged_name",
                 "visual_reports", "log_messages", "warnings")

    def __init__(self):
        self.merged_df: Optional[pd.DataFrame] = None
        self.all_sheets: Dict[str, pd.DataFrame] = {}
        self.merged_sm: Dict[str, Any] = {}
        self.merged_name: str = ""
        self.visual_reports: Dict[str, str] = {}
        self.log_messages: List[str] = []
        self.warnings: List[str] = []


def merge_datasets_core(
    entries: List[Tuple[str, Dict[str, Any]]],
) -> Optional[MergeResult]:
    """複数のデータセットを結合する純粋ロジック。

    UI に依存せず、結果とログを MergeResult で返す。

    Args:
        entries: [(dataset_id, entry_dict), ...] のリスト

    Returns:
        MergeResult or None (結合不能時)
    """
    if len(entries) < 2:
        return None

    table_entries = [
        (did, e) for did, e in entries if e["kind"] in ("table", "excel")
    ]
    if len(table_entries) < 2:
        return None

    result = MergeResult()

    all_sheets: Dict[str, pd.DataFrame] = {}
    all_sm_sheets: Dict[str, Dict[str, Any]] = {}
    merged_axes: Dict[str, str] = {}
    merged_defaults: Dict[str, Any] = {}
    merged_special: Dict[str, Any] = {}
    merged_names: List[str] = []

    for did, entry in table_entries:
        sm = entry.get("schema_memory") or {}
        ename = entry.get("name", did)
        merged_names.append(ename)

        for ax, col in sm.get("axes", {}).items():
            if col and ax not in merged_axes:
                merged_axes[ax] = col

        for k, v in sm.get("defaults", {}).items():
            if k not in merged_defaults:
                merged_defaults[k] = v
        for k, v in sm.get("special", {}).items():
            if k not in merged_special:
                merged_special[k] = v

        if entry["kind"] == "excel" and entry.get("sheets"):
            for sn, sdf in entry["sheets"].items():
                key = sn
                if key in all_sheets:
                    key = f"{ename}_{sn}"
                normalized_df = sdf.copy() if hasattr(sdf, "copy") else sdf
                normalized_df = normalize_merge_columns(normalized_df)
                normalized_df = ffill_category_columns(normalized_df)
                normalized_df = coerce_numeric_signal_columns(normalized_df)
                all_sheets[key] = normalized_df
                si = sm.get("sheets", {}).get(sn, {})
                all_sm_sheets[key] = dict(si)
        else:
            df = entry.get("data")
            if df is not None:
                normalized_df = normalize_merge_columns(df.copy())
                normalized_df = ffill_category_columns(normalized_df)
                normalized_df = coerce_numeric_signal_columns(normalized_df)
                all_sheets[ename] = normalized_df
                for sn, si in sm.get("sheets", {}).items():
                    all_sm_sheets[ename] = dict(si)
                    break

    # --- メインDF結合 ---
    merge_candidates: List[Tuple[str, pd.DataFrame, Dict[str, Any]]] = []
    for sn, sdf in all_sheets.items():
        si = all_sm_sheets.get(sn, {})
        num_c = sdf.select_dtypes(include="number").columns.tolist()
        if num_c:
            merge_candidates.append((sn, sdf.copy(), si))

    merged_df: Optional[pd.DataFrame] = None
    merge_log: List[str] = []

    if merge_candidates:
        merge_candidates.sort(key=lambda x: len(x[1]), reverse=True)
        base_name, base_df, base_si = merge_candidates[0]
        merged_df = base_df.copy()
        before_ratio = calc_nonnull_ratio(merged_df)
        result.log_messages.append(f"結合ベース行数: {len(merged_df)}行")

        for i in range(1, len(merge_candidates)):
            add_name, add_df, add_si = merge_candidates[i]
            result.log_messages.append(f"結合対象 {add_name} 行数: {len(add_df)}行")
            keys = find_merge_keys(
                merged_df, add_df,
                {"axes": merged_axes},
                {"axes": merged_axes},
            )
            if keys:
                try:
                    add_df_for_merge = apply_source_suffix(add_df, keys, add_name)
                    merged_df = pd.merge(
                        merged_df, add_df_for_merge, on=keys, how="outer",
                    )
                    result.log_messages.append(f"結合後行数: {len(merged_df)}行")
                    merge_log.append(f"シート結合: キー {keys} で outer join")
                except Exception:
                    try:
                        merged_df = pd.concat(
                            [merged_df, add_df],
                            ignore_index=True, sort=False,
                        )
                        result.log_messages.append(f"concat後行数: {len(merged_df)}行")
                        merge_log.append("concat で結合")
                    except Exception as e2:
                        merge_log.append(f"結合失敗: {e2}")
            else:
                try:
                    merged_df = pd.concat(
                        [merged_df, add_df],
                        ignore_index=True, sort=False,
                    )
                    result.log_messages.append(f"concat後行数: {len(merged_df)}行")
                    merge_log.append("共通キーなし → concat で結合")
                except Exception as e:
                    merge_log.append(f"結合失敗: {e}")

        # 品質ゲート
        if merged_df is not None:
            merged_ratio = calc_nonnull_ratio(merged_df)
            result.log_messages.append(
                f"結合品質 nonnull_ratio={merged_ratio:.2%} "
                f"(base={before_ratio:.2%})"
            )
            if merged_ratio < 0.10:
                best = choose_best_single_sheet(
                    [(sn, df) for sn, df, _ in merge_candidates]
                )
                if best is not None:
                    best_name, best_df = best
                    result.warnings.append(
                        f"結合後の有効データ率が低すぎるため、"
                        f"高品質単一シート「{best_name}」へ自動ロールバックしました。"
                    )
                    merge_log.append(
                        f"品質ゲート作動: nonnull_ratio={merged_ratio:.2%} < 10%"
                    )
                    merged_df = best_df.copy()

    if merged_df is None or merged_df.empty:
        if all_sheets:
            first_key = next(iter(all_sheets))
            merged_df = all_sheets[first_key].copy()
        else:
            return None

    # --- schema_memory 再構築 ---
    merged_sm: Dict[str, Any] = {
        "sheets": {},
        "axes": merged_axes,
        "defaults": merged_defaults,
        "special": merged_special,
    }

    for sn, si in all_sm_sheets.items():
        merged_si = dict(si)
        if "columns" not in merged_si and sn in all_sheets:
            merged_si["columns"] = all_sheets[sn].columns.tolist()
        if "n_rows" not in merged_si and sn in all_sheets:
            merged_si["n_rows"] = len(all_sheets[sn])
        merged_sm["sheets"][sn] = merged_si

    merged_num_cols = merged_df.select_dtypes(include="number").columns.tolist()
    merged_value_cols: List[str] = []
    for si in all_sm_sheets.values():
        merged_value_cols.extend(si.get("value_cols", []))
    merged_value_cols = [
        c for c in dict.fromkeys(merged_value_cols) if c in merged_df.columns
    ]
    if not merged_value_cols:
        merged_value_cols = merged_num_cols[:5]

    merged_sm["sheets"]["_merged"] = {
        "role": "merged",
        "value_cols": merged_value_cols,
        "columns": merged_df.columns.tolist(),
        "n_rows": len(merged_df),
    }

    all_sheets["_merged"] = merged_df

    # visual_reports の収集
    visual_reports: Dict[str, str] = {}
    for did, entry in table_entries:
        ename = entry.get("name", did)
        _ev = (entry.get("metadata") or {}).get("visual_context", "")
        if _ev:
            visual_reports[ename] = _ev

    result.merged_df = merged_df
    result.all_sheets = all_sheets
    result.merged_sm = merged_sm
    result.merged_name = " + ".join(merged_names)
    result.visual_reports = visual_reports
    result.log_messages.extend(merge_log)
    return result


def auto_merge_sheets_core(
    sheet_dfs: Dict[str, pd.DataFrame],
    sheets_meta: List[Dict[str, Any]],
    merge_info: Dict[str, Any],
) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """共通キーで複数シートを自動統合する純粋ロジック。

    Returns:
        (merged_df_or_None, log_messages, warnings)
    """
    log_messages: List[str] = []
    warnings: List[str] = []

    if not merge_info.get("mergeable", False):
        return None, log_messages, warnings

    strategy = "outer"

    items = list(sheet_dfs.items())
    if len(items) < 2:
        return None, log_messages, warnings

    try:
        base_name, base_df = items[0]
        result = normalize_merge_columns(base_df)
        base_ratio = calc_nonnull_ratio(result)
        log_messages.append(f"自動結合ベース行数: {len(result)}行")
        for other_name, other_df in items[1:]:
            other_df = normalize_merge_columns(other_df)
            log_messages.append(f"自動結合対象行数: {len(other_df)}行")
            common_keys = find_merge_keys(result, other_df)
            if not common_keys:
                result = pd.concat([result, other_df], ignore_index=True, sort=False)
                log_messages.append(f"自動concat後行数: {len(result)}行")
                continue
            other_for_merge = apply_source_suffix(other_df, common_keys, other_name)
            result = result.merge(other_for_merge, on=common_keys, how=strategy)
            log_messages.append(f"自動outer結合後行数: {len(result)}行")

        merged_ratio = calc_nonnull_ratio(result)
        log_messages.append(
            f"自動結合品質 nonnull_ratio={merged_ratio:.2%} (base={base_ratio:.2%})"
        )
        if merged_ratio < 0.10:
            best = choose_best_single_sheet(list(sheet_dfs.items()))
            if best is not None:
                best_name, best_df = best
                warnings.append(
                    f"自動結合で有効データ率が低下したため、"
                    f"単一シート「{best_name}」へフォールバックしました。"
                )
                return best_df.copy(), log_messages, warnings
        return result, log_messages, warnings
    except Exception as e:
        import logging
        logging.getLogger("analysis").warning(f"Auto-merge failed: {e}")
        return None, log_messages, warnings
