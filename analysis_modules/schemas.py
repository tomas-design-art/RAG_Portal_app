"""
analysis_modules/schemas.py — パイプライン共通 Pydantic スキーマ
================================================================
マルチエージェント・パイプラインの中間データを型安全に定義する。

エージェント構成:
  1. Vision   (Gemini 3.1 Flash-Lite GA)  — コンテキスト抽出
  2. Mapping  (GPT-5-mini)        — スキーマ構造化 (Structured Outputs)
  3. Calc     (Python / Pandas)   — データ集計 (AIなし)
  4. Report   (GPT-5.3 Instant)   — 戦略・レポート執筆
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# エージェント・モデル設定
# ---------------------------------------------------------------------------
AGENT_MODELS: Dict[str, Dict[str, Any]] = {
    "vision": {
        "model": os.getenv("VISION_MODEL", "gemini-3.1-flash-lite"),
        "provider": "gemini",
    },
    "mapping": {
        "model": os.getenv("MAPPING_MODEL", "gpt-5-mini"),
        "provider": "openai",
        "temperature": 0.1,
    },
    "report": {
        "model": os.getenv("REPORT_MODEL", "gpt-5.3-chat-latest"),
        "provider": "openai",
        "temperature": 0.5,
    },
}


# ---------------------------------------------------------------------------
# Step 2: Mapping Agent — スキーマ構造化 (GPT-5-mini Structured Outputs)
# ---------------------------------------------------------------------------
class SheetMetadataSchema(BaseModel):
    """シートメタデータ。generate_mapping_schema の戻り値。"""

    subject: str = Field(
        description="データの対象 (例: がん罹患数, 売上データ, 顧客情報)",
    )
    region: str = Field(
        default="不明",
        description="地域 (例: 日本全国, 都道府県別)",
    )
    period: str = Field(
        default="不明",
        description="期間 (例: 2010-2020年, 月次)",
    )
    unit: str = Field(
        default="不明",
        description="単位 (例: 人, 円, 件)",
    )
    population: str = Field(
        default="不明",
        description="集団 (例: 性別・年齢別, 全体)",
    )
    summary: str = Field(
        default="",
        description="データの概要 (1文)",
    )
    col_mapping: Dict[str, str] = Field(
        default_factory=dict,
        description="元の列名 → 意味付き英語名のマッピング",
    )
    confidence: str = Field(
        default="low",
        description="推論信頼度 (high / medium / low)",
    )
    merge_keys: List[str] = Field(
        default_factory=list,
        description="統合キーとして使える列名リスト",
    )


class MergeJudgmentSchema(BaseModel):
    """シート統合判定。generate_merge_judgment の戻り値。"""

    same_theme: bool = Field(
        default=False,
        description="同一テーマかどうか",
    )
    theme: str = Field(
        default="",
        description="共通テーマの説明",
    )
    mergeable: bool = Field(
        default=False,
        description="統合可能かどうか",
    )
    merge_keys: List[str] = Field(
        default_factory=list,
        description="共通キー列リスト (元の列名)",
    )
    merge_strategy: str = Field(
        default="outer",
        description="統合戦略 (left / outer / inner)",
    )
    notes: str = Field(
        default="",
        description="統合に関する注意事項",
    )


class DescriptionContextSchema(BaseModel):
    """説明シートから抽出した意味コンテキスト。"""

    subject: str = Field(
        default="不明",
        description="データの対象",
    )
    metrics: List[str] = Field(
        default_factory=list,
        description="指標名リスト",
    )
    period: str = Field(
        default="不明",
        description="期間",
    )
    region: str = Field(
        default="不明",
        description="地域・範囲",
    )
    unit: str = Field(
        default="不明",
        description="単位",
    )
    definitions: Dict[str, str] = Field(
        default_factory=dict,
        description="用語定義 (用語 → 説明)",
    )
    notes: str = Field(
        default="",
        description="その他解析に役立つ情報",
    )
    description: str = Field(
        default="",
        description="データ全体の概要 (1文)",
    )
