"""
api/routers/analysis_router.py — 解析 API エンドポイント
========================================================
分離済みの analysis_modules/ を活用した RESTful エンドポイント。

エンドポイント:
  POST /api/analysis/suggest-mapping — ファイルアップロード → マッピングスキーマ
  POST /api/analysis/execute          — 確定マッピング + 質問 → 分析レポート
"""
from __future__ import annotations

import io
import logging
import os
import pickle
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from api.auth import require_api_key
from analysis_modules.gemini_vision import gemini_vision_parse_core
from analysis_modules.loaders import parse_uploaded_file_core
from analysis_modules.mapping_agent import (
    generate_mapping_schema,
    generate_merge_judgment,
)
from analysis_modules.report_agent import generate_report
from analysis_modules.schemas import (
    DescriptionContextSchema,
    MergeJudgmentSchema,
    SheetMetadataSchema,
)
from analysis_modules.semantic_restore import semantic_restore_excel_core

logger = logging.getLogger("analysis_api")
router = APIRouter(dependencies=[Depends(require_api_key)])


# ---------------------------------------------------------------------------
# ファイルベース セッションストア
# サーバー再起動後もセッションが消えないようにする。
# InMemory の _sessions dict はサーバー再起動で全消去され、
# suggest-mapping → execute の2ステップフローが 404 で壊れる問題を修正。
# ---------------------------------------------------------------------------
_SESSION_DIR = Path(os.getenv("PORTAL_SESSION_DIR", tempfile.gettempdir())) / "portal_analysis_sessions"
_SESSION_TTL_SECONDS = int(os.getenv("PORTAL_SESSION_TTL", "7200"))  # デフォルト2時間


def _get_session(session_id: str) -> Optional[Dict[str, Any]]:
    """ファイルからセッションを読み込む。TTL切れまたは存在しない場合は None を返す。"""
    path = _SESSION_DIR / f"{session_id}.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            record = pickle.load(f)
        if time.time() - record["_created_at"] > _SESSION_TTL_SECONDS:
            path.unlink(missing_ok=True)
            logger.info("セッション期限切れ: %s", session_id)
            return None
        return record["data"]
    except Exception as e:
        logger.warning("セッション読み込み失敗 (%s): %s", session_id, e)
        return None


def _set_session(session_id: str, data: Dict[str, Any]) -> None:
    """セッションデータをファイルに保存する。失敗してもサービスは継続する。"""
    try:
        _SESSION_DIR.mkdir(parents=True, exist_ok=True)
        path = _SESSION_DIR / f"{session_id}.pkl"
        with open(path, "wb") as f:
            pickle.dump(
                {"_created_at": time.time(), "data": data},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    except Exception as e:
        logger.warning("セッション保存失敗 (%s): %s", session_id, e)


# ---------------------------------------------------------------------------
# リクエスト / レスポンス スキーマ
# ---------------------------------------------------------------------------

class ColumnMapping(BaseModel):
    """1列分のマッピング情報。"""
    original_name: str = Field(description="元の列名")
    semantic_name: str = Field(default="", description="意味付き名称")
    role: str = Field(default="unknown", description="列の役割 (metric / axis / id / filter / unknown)")


class MappingResponse(BaseModel):
    """suggest-mapping の応答。"""
    session_id: str
    filename: str
    kind: str = Field(description="table | excel | text")
    sheets: List[str] = Field(default_factory=list, description="Excelシート名一覧")
    mapping: SheetMetadataSchema
    columns: List[ColumnMapping] = Field(default_factory=list)
    merge_judgment: Optional[MergeJudgmentSchema] = None
    vision_report: str = Field(default="", description="Gemini Vision レポート")
    logs: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class ExecuteRequest(BaseModel):
    """execute リクエストボディ。"""
    session_id: str = Field(description="suggest-mapping で取得した session_id")
    question: str = Field(description="ユーザーの質問")
    confirmed_mapping: Optional[SheetMetadataSchema] = Field(
        default=None,
        description="ユーザーが修正した最終マッピング（None なら AI 推定値をそのまま使用）",
    )
    confirmed_columns: Optional[List[ColumnMapping]] = Field(
        default=None,
        description="ユーザーが修正した列マッピング一覧",
    )


class DataFacts(BaseModel):
    """集計結果のデータファクト（チャート描画用）。"""
    total_rows: int = 0
    columns: List[str] = Field(default_factory=list)
    numeric_columns: List[str] = Field(default_factory=list)
    summary_stats: Dict[str, Any] = Field(default_factory=dict)
    top_values: List[Dict[str, Any]] = Field(default_factory=list)
    intent: str = Field(default="general_analysis")


class ExecuteResponse(BaseModel):
    """execute の応答。"""
    session_id: str
    report: str = Field(description="Markdown 形式の分析レポート")
    data_facts: DataFacts
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# POST /api/analysis/suggest-mapping
# ---------------------------------------------------------------------------
@router.post("/suggest-mapping", response_model=MappingResponse)
async def suggest_mapping(file: UploadFile = File(...)):
    """ファイルをアップロードし、AIが推測したマッピングスキーマを返却する。

    パイプライン:
      1. ファイル読み込み (loaders)
      2. Vision コンテキスト抽出 (Gemini 3 Flash) — Excel のみ
      3. 意味復元 (semantic_restore) — Excel のみ
      4. マッピング推論 (GPT-5-mini Structured Outputs)
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="ファイル名が必要です")

    raw_bytes = await file.read()
    filename = file.filename
    session_id = str(uuid.uuid4())
    logs: List[str] = []
    warnings: List[str] = []

    # --- 1. ファイルパース ---
    try:
        kind, data, name = parse_uploaded_file_core(raw_bytes, filename)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"ファイル読み込み失敗: {e}")

    sheet_names: List[str] = []
    primary_df: Optional[pd.DataFrame] = None
    sr_metadata: Dict[str, Any] = {}
    vision_report = ""
    all_sheets: Dict[str, pd.DataFrame] = {}

    if kind == "table" and isinstance(data, pd.DataFrame):
        primary_df = data
    elif kind == "text":
        raise HTTPException(
            status_code=422,
            detail="テキストファイルの解析マッピングは現在サポートされていません。",
        )

    # --- 2. Excel: Vision + 意味復元 ---
    is_excel = filename.lower().endswith((".xlsx", ".xls", ".xlsb"))
    if is_excel:
        # Vision コンテキスト
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if api_key:
            try:
                vr = gemini_vision_parse_core(raw_bytes, filename, api_key)
                vision_report = vr.report_text
                logs.extend(vr.log_messages)
                warnings.extend(vr.warnings)
            except Exception as e:
                logger.warning(f"Vision parse failed: {e}")
                warnings.append(f"Vision解析スキップ: {e}")

        # 意味復元
        try:
            engine = "openpyxl" if filename.lower().endswith(".xlsx") else "xlrd"
            sr_result = semantic_restore_excel_core(
                raw_bytes=raw_bytes,
                engine=engine,
                filename=filename,
                visual_context_text=vision_report,
                llm_invoke=lambda msgs: "",  # deprecated — mapping_agent が内部で使用
            )
            if sr_result.df is not None:
                primary_df = sr_result.df
            sr_metadata = sr_result.metadata or {}
            all_sheets = sr_result.sheet_dfs or {}
            sheet_names = list(all_sheets.keys())
            logs.extend(sr_result.log_messages)
            warnings.extend(sr_result.warnings)
        except Exception as e:
            logger.warning(f"Semantic restore failed: {e}")
            warnings.append(f"意味復元スキップ: {e}")
            # フォールバック: 直接読み込み
            try:
                xls = pd.ExcelFile(io.BytesIO(raw_bytes))
                sheet_names = xls.sheet_names
                for sn in sheet_names:
                    all_sheets[sn] = pd.read_excel(xls, sheet_name=sn)
                if sheet_names:
                    primary_df = all_sheets[sheet_names[0]]
            except Exception as e2:
                raise HTTPException(status_code=422, detail=f"Excel読み込み失敗: {e2}")

    if primary_df is None:
        raise HTTPException(status_code=422, detail="データを抽出できませんでした")

    # --- 3. マッピング推論 (GPT-5-mini Structured Outputs) ---
    semantic_context = sr_metadata if sr_metadata else None
    sheet_name_for_mapping = sheet_names[0] if sheet_names else filename

    mapping = generate_mapping_schema(
        filename=filename,
        sheet_name=sheet_name_for_mapping,
        df=primary_df,
        semantic_context=semantic_context,
    )

    # --- 4. 列マッピング一覧を構築 ---
    col_mapping_dict = mapping.col_mapping or {}
    columns: List[ColumnMapping] = []
    for col in primary_df.columns:
        col_str = str(col)
        columns.append(ColumnMapping(
            original_name=col_str,
            semantic_name=col_mapping_dict.get(col_str, ""),
            role=_infer_column_role(col_str, primary_df[col]),
        ))

    # --- 5. 複数シートの統合判定 ---
    merge_judgment = None
    if len(all_sheets) >= 2:
        sheets_meta = []
        for sn, sdf in list(all_sheets.items())[:5]:
            sm = generate_mapping_schema(filename, sn, sdf, semantic_context)
            meta = sm.model_dump()
            meta["_sheet_name"] = sn
            sheets_meta.append(meta)
        merge_judgment = generate_merge_judgment(sheets_meta)

    # --- セッションに保存 ---
    _set_session(session_id, {
        "filename": filename,
        "kind": "excel" if is_excel else kind,
        "primary_df": primary_df,
        "all_sheets": all_sheets,
        "mapping": mapping,
        "sr_metadata": sr_metadata,
        "vision_report": vision_report,
    })

    return MappingResponse(
        session_id=session_id,
        filename=filename,
        kind="excel" if is_excel else kind,
        sheets=sheet_names,
        mapping=mapping,
        columns=columns,
        merge_judgment=merge_judgment,
        vision_report=vision_report,
        logs=logs,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# POST /api/analysis/execute
# ---------------------------------------------------------------------------
@router.post("/execute", response_model=ExecuteResponse)
async def execute_analysis(req: ExecuteRequest):
    """確定マッピング + 質問を受け取り、集計 + レポートを返却する。

    パイプライン:
      1. セッションからデータ取得
      2. 確定マッピングを適用
      3. Python(Pandas) で集計 — AIに計算はさせない
      4. GPT-5.3 Instant でレポート生成
    """
    session = _get_session(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="セッションが見つかりません。先に suggest-mapping を呼んでください。")

    df = session["primary_df"]
    if df is None or df.empty:
        raise HTTPException(status_code=422, detail="解析対象のデータがありません")

    # --- 1. 確定マッピングの適用 ---
    mapping = req.confirmed_mapping or session["mapping"]
    schema_memory = mapping.model_dump() if isinstance(mapping, BaseModel) else mapping

    # 列名リネーム（confirmed_columns があれば適用）
    if req.confirmed_columns:
        rename_map = {}
        for cm in req.confirmed_columns:
            if cm.semantic_name and cm.semantic_name != cm.original_name:
                if cm.original_name in df.columns:
                    rename_map[cm.original_name] = f"{cm.semantic_name} ({cm.original_name})"
        if rename_map:
            df = df.rename(columns=rename_map)

    # --- 2. Python(Pandas) 集計 — AI に計算させない ---
    warnings: List[str] = []
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    all_columns = df.columns.tolist()

    summary_stats: Dict[str, Any] = {}
    top_values: List[Dict[str, Any]] = []

    if numeric_cols:
        desc = df[numeric_cols].describe()
        summary_stats = {
            col: {
                "count": int(desc.at["count", col]) if "count" in desc.index else 0,
                "mean": round(float(desc.at["mean", col]), 4) if "mean" in desc.index else None,
                "std": round(float(desc.at["std", col]), 4) if "std" in desc.index else None,
                "min": round(float(desc.at["min", col]), 4) if "min" in desc.index else None,
                "max": round(float(desc.at["max", col]), 4) if "max" in desc.index else None,
            }
            for col in numeric_cols
        }

        primary_metric = numeric_cols[0]
        if schema_memory.get("merge_keys"):
            primary_metric = numeric_cols[0]

        try:
            sorted_df = df.sort_values(by=primary_metric, ascending=False, na_position="last")
            top_n = sorted_df.head(10)
            top_values = top_n.to_dict(orient="records")
            for rec in top_values:
                for k, v in rec.items():
                    if pd.isna(v):
                        rec[k] = None
                    elif hasattr(v, "item"):
                        rec[k] = v.item()
        except Exception as e:
            warnings.append(f"トップ値の算出に失敗: {e}")

    data_facts = DataFacts(
        total_rows=len(df),
        columns=all_columns,
        numeric_columns=numeric_cols,
        summary_stats=summary_stats,
        top_values=top_values,
        intent="general_analysis",
    )

    # --- 3. レポート生成 (GPT-5.3 Instant) ---
    internal_evidence = _build_evidence_block(
        df=df,
        schema_memory=schema_memory,
        summary_stats=summary_stats,
        top_values=top_values,
    )

    system_prompt = (
        "あなたは DX支援AIポータルの分析コンサルタントです。\n"
        "Python が算出した確定数値（internal_evidence）のみに基づいてレポートを作成します。\n"
        "AIに計算はさせません。Python 確定値のみを自然言語で報告してください。\n"
        "回答は Markdown 形式で構造化し、根拠データを必ず引用してください。\n"
        "internal_evidence に存在しない数値は絶対に使わないでください。"
    )

    user_prompt = (
        f"【データ概要】\n"
        f"- ファイル名: {session['filename']}\n"
        f"- 対象: {schema_memory.get('subject', '不明')}\n"
        f"- 地域: {schema_memory.get('region', '不明')}\n"
        f"- 期間: {schema_memory.get('period', '不明')}\n"
        f"- 単位: {schema_memory.get('unit', '不明')}\n\n"
        f"{internal_evidence}\n\n"
        f"【ユーザーの質問】\n{req.question}\n\n"
        f"【最重要指示】\n"
        f"1. 数値は internal_evidence の確定値のみ使用\n"
        f"2. 根拠データの表を必ず含めること\n"
        f"3. 推測で断言しない。不明は「不明」と明記\n"
    )

    try:
        report = generate_report(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        report = f"⚠️ レポート生成に失敗しました: {e}"
        warnings.append(str(e))

    return ExecuteResponse(
        session_id=req.session_id,
        report=report,
        data_facts=data_facts,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------
def _infer_column_role(col_name: str, series: pd.Series) -> str:
    """列名とデータ型から役割を推論する簡易ヒューリスティック。"""
    name_lower = col_name.lower()

    id_hints = ("id", "code", "番号", "コード")
    if any(h in name_lower for h in id_hints):
        return "id"

    axis_hints = (
        "prefecture", "region", "area", "city", "year", "month", "date",
        "都道府県", "地域", "年", "月", "日付", "性別", "sex", "age", "年齢",
        "category", "カテゴリ", "分類",
    )
    if any(h in name_lower for h in axis_hints):
        return "axis"

    if pd.api.types.is_numeric_dtype(series):
        return "metric"

    return "unknown"


def _build_evidence_block(
    df: pd.DataFrame,
    schema_memory: Dict[str, Any],
    summary_stats: Dict[str, Any],
    top_values: List[Dict[str, Any]],
) -> str:
    """Python 集計結果から internal_evidence ブロックを構築する。"""
    parts = ["【internal_evidence（Python算出値 — 唯一の数値根拠）】"]

    parts.append(f"\n■ データ概要: {len(df)}行 × {len(df.columns)}列")
    parts.append(f"  列名: {', '.join(df.columns.astype(str).tolist()[:20])}")

    if summary_stats:
        parts.append("\n■ 基本統計量:")
        for col, stats in list(summary_stats.items())[:5]:
            parts.append(
                f"  {col}: count={stats.get('count')}, "
                f"mean={stats.get('mean')}, "
                f"min={stats.get('min')}, max={stats.get('max')}"
            )

    if top_values:
        parts.append(f"\n■ 上位 {len(top_values)} 件:")
        for i, rec in enumerate(top_values[:10], 1):
            vals = ", ".join(f"{k}={v}" for k, v in list(rec.items())[:6])
            parts.append(f"  [{i}] {vals}")

    return "\n".join(parts)
