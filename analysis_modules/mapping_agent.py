"""
analysis_modules/mapping_agent.py — Mapping Agent (GPT-5-mini)
==============================================================
Pydantic + OpenAI Structured Outputs を用いてスキーマ構造化を行う。

🚨 文字列パースによる JSON 抽出は一切行わない。
   response_format に Pydantic モデルを渡し、確実に型安全な結果を得る。

エージェント役割: Step 2 — スキーマ構造化（マッピング担当）
使用モデル: GPT-5-mini (AGENT_MODELS["mapping"])
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from analysis_modules.schemas import (
    AGENT_MODELS,
    DescriptionContextSchema,
    MergeJudgmentSchema,
    SheetMetadataSchema,
)

logger = logging.getLogger("analysis")


# ---------------------------------------------------------------------------
# OpenAI クライアント (遅延初期化)
# ---------------------------------------------------------------------------
def _get_openai_client():
    """OpenAI クライアントを取得する。"""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY", "")
    return OpenAI(api_key=api_key) if api_key else OpenAI()


# ---------------------------------------------------------------------------
# プロンプトテンプレート（Structured Outputs 用 — JSON形式指示は不要）
# ---------------------------------------------------------------------------
_MAPPING_SYSTEM = (
    "あなたはデータ分析の専門家です。"
    "Excelシートまたは表データの列名・先頭データから、データの意味を正確に推定してください。"
)

_MAPPING_USER_TEMPLATE = """\
以下のデータシートの意味を推定してください。

【入力】
- ファイル名: {filename}
- シート名: {sheet_name}
- 列名: {columns}
- 先頭行データ:
{sample_rows}

推定のヒント:
- number/count → 件数・罹患数
- rate → 率（罹患率, 割合）
- asr/age_adjusted → 年齢調整率
- pop/population → 人口
- 列名が不明な場合は先頭行の値パターンから推定
- col_mapping は元の列名をキーとし、意味付き英語名を値とすること
- merge_keys は統合キーとして使える列名（地域, 年, 性別, 分類 etc.）を指定
- confidence: 列名・シート名が明確なら "high", 曖昧なら "medium", 不明なら "low"
{context_note}"""

_MERGE_SYSTEM = (
    "あなたはデータ統合の専門家です。"
    "複数シートの情報を見て、統合可否を判断してください。"
)

_MERGE_USER_TEMPLATE = """\
以下の複数シートの情報を見て、これらが同一テーマのデータかどうか、
統合可能かどうかを判断してください。

【シート情報】
{sheets_info}

ルール:
- merge_keys は共通キー列の元の列名を指定
- merge_strategy は left / outer / inner のいずれか
- 統合不可能な場合は mergeable=false とし notes に理由を記載
"""

_DESC_SYSTEM = (
    "あなたはデータ説明構造解析エンジンです。"
    "Excel説明シートの内容から、データシートを解析する際に役立つ意味コンテキストを抽出してください。"
)

_DESC_USER_TEMPLATE = """\
以下のExcel説明シートの内容から、データシート解析に役立つ「意味コンテキスト」を抽出してください。

【ファイル名】{filename}
【シート名】{sheet_name}
【内容テキスト（先頭{max_chars}文字）】
{content}

ルール:
- definitions には用語とその定義を対応付けること
- metrics にはデータに含まれる指標名を列挙すること
- 不明な場合は "不明" と記載
"""


# ---------------------------------------------------------------------------
# generate_mapping_schema — メイン関数
# ---------------------------------------------------------------------------
def generate_mapping_schema(
    filename: str,
    sheet_name: str,
    df: pd.DataFrame,
    semantic_context: Optional[Dict[str, Any]] = None,
) -> SheetMetadataSchema:
    """GPT-5-mini + Structured Outputs でシートメタデータを推論する。

    🚨 Pydantic スキーマによる構造化出力を使用。文字列パースは一切行わない。

    Args:
        filename: ファイル名
        sheet_name: シート名
        df: データ DataFrame
        semantic_context: 説明シートから得た先行知識（任意）

    Returns:
        SheetMetadataSchema (Pydantic モデル)
    """
    config = AGENT_MODELS["mapping"]
    client = _get_openai_client()

    sample = df.head(5).to_string(index=False)
    columns = ", ".join(df.columns.astype(str).tolist())

    context_note = _build_context_note(semantic_context)

    user_prompt = _MAPPING_USER_TEMPLATE.format(
        filename=filename,
        sheet_name=sheet_name,
        columns=columns,
        sample_rows=sample,
        context_note=context_note,
    )

    try:
        response = client.beta.chat.completions.parse(
            model=config["model"],
            temperature=config["temperature"],
            messages=[
                {"role": "system", "content": _MAPPING_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            response_format=SheetMetadataSchema,
        )
        result = response.choices[0].message
        if result.refusal:
            logger.warning(f"Mapping agent refused: {result.refusal}")
            return SheetMetadataSchema(
                subject="不明",
                summary=f"推定拒否: {result.refusal}",
            )
        if result.parsed is None:
            raise ValueError("Structured output parsing returned None")
        return result.parsed
    except Exception as e:
        logger.warning(f"Mapping agent (generate_mapping_schema) failed: {e}")
        return SheetMetadataSchema(
            subject="不明",
            summary="メタ情報の推定に失敗しました。",
        )


# ---------------------------------------------------------------------------
# generate_merge_judgment
# ---------------------------------------------------------------------------
def generate_merge_judgment(
    sheets_meta: List[Dict[str, Any]],
) -> MergeJudgmentSchema:
    """GPT-5-mini + Structured Outputs でシート統合可否を判断する。"""
    config = AGENT_MODELS["mapping"]
    client = _get_openai_client()

    sheets_info = ""
    for i, m in enumerate(sheets_meta):
        sheets_info += (
            f"\n--- シート {i + 1}: {m.get('_sheet_name', '?')} ---\n"
            f"  subject: {m.get('subject', '?')}\n"
            f"  columns: {list(m.get('col_mapping', {}).keys())}\n"
            f"  merge_keys: {m.get('merge_keys', [])}\n"
            f"  summary: {m.get('summary', '?')}\n"
        )

    user_prompt = _MERGE_USER_TEMPLATE.format(sheets_info=sheets_info)

    try:
        response = client.beta.chat.completions.parse(
            model=config["model"],
            temperature=config["temperature"],
            messages=[
                {"role": "system", "content": _MERGE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            response_format=MergeJudgmentSchema,
        )
        result = response.choices[0].message
        if result.refusal or result.parsed is None:
            logger.warning(f"Merge judgment refused/empty")
            return MergeJudgmentSchema()
        return result.parsed
    except Exception as e:
        logger.warning(f"Mapping agent (generate_merge_judgment) failed: {e}")
        return MergeJudgmentSchema(notes=f"判定失敗: {e}")


# ---------------------------------------------------------------------------
# generate_description_context
# ---------------------------------------------------------------------------
def generate_description_context(
    filename: str,
    sheet_name: str,
    df: pd.DataFrame,
    max_chars: int = 800,
) -> DescriptionContextSchema:
    """GPT-5-mini + Structured Outputs で説明シートの意味コンテキストを抽出する。"""
    config = AGENT_MODELS["mapping"]
    client = _get_openai_client()

    flat_text = df.to_string(index=False)
    content = flat_text[:max_chars]
    if len(flat_text) > max_chars:
        content += f"\n... (全{len(flat_text)}文字, 先頭{max_chars}文字のみ表示)"

    user_prompt = _DESC_USER_TEMPLATE.format(
        filename=filename,
        sheet_name=sheet_name,
        max_chars=max_chars,
        content=content,
    )

    try:
        response = client.beta.chat.completions.parse(
            model=config["model"],
            temperature=config["temperature"],
            messages=[
                {"role": "system", "content": _DESC_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            response_format=DescriptionContextSchema,
        )
        result = response.choices[0].message
        if result.refusal or result.parsed is None:
            return DescriptionContextSchema()
        return result.parsed
    except Exception as e:
        logger.warning(f"Mapping agent (generate_description_context) failed: {e}")
        return DescriptionContextSchema()


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------
def _build_context_note(
    semantic_context: Optional[Dict[str, Any]],
) -> str:
    """semantic_context からプロンプト補足テキストを構築する。"""
    if not semantic_context:
        return ""
    ctx_parts: List[str] = []
    if semantic_context.get("subject") and semantic_context["subject"] != "不明":
        ctx_parts.append(f"対象: {semantic_context['subject']}")
    if semantic_context.get("metrics"):
        ctx_parts.append(
            f"指標: {', '.join(semantic_context['metrics'][:10])}"
        )
    if semantic_context.get("period") and semantic_context["period"] != "不明":
        ctx_parts.append(f"期間: {semantic_context['period']}")
    if semantic_context.get("region") and semantic_context["region"] != "不明":
        ctx_parts.append(f"地域: {semantic_context['region']}")
    if semantic_context.get("unit") and semantic_context["unit"] != "不明":
        ctx_parts.append(f"単位: {semantic_context['unit']}")
    if semantic_context.get("definitions"):
        defs_str = " / ".join(
            f"{k}={v}"
            for k, v in list(semantic_context["definitions"].items())[:10]
        )
        ctx_parts.append(f"用語定義: {defs_str}")
    if semantic_context.get("notes"):
        ctx_parts.append(f"備考: {semantic_context['notes'][:300]}")
    if not ctx_parts:
        return ""
    return "\n\n【説明シートから得た先行知識】\n" + "\n".join(ctx_parts)
