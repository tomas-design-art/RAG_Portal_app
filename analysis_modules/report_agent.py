"""
analysis_modules/report_agent.py — Report Agent (GPT-5.3 Instant)
=================================================================
Python が集計した正確なデータファクトを受け取り、
最終的な分析レポートや戦略提案を生成する。

エージェント役割: Step 4 — 戦略・レポート執筆（コンサル担当）
使用モデル: GPT-5.3 Instant (AGENT_MODELS["report"])

AIには計算させず、Python 確定値のみを文章化させる。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from analysis_modules.schemas import AGENT_MODELS

logger = logging.getLogger("analysis")


def _get_openai_client():
    """OpenAI クライアントを取得する。"""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY", "")
    return OpenAI(api_key=api_key) if api_key else OpenAI()


def generate_report(
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = None,
) -> str:
    """GPT-5.3 Instant で分析レポートを生成する。

    Python が算出した確定数値（internal_evidence）のみに基づいて
    自然言語レポートを生成する。AI に計算はさせない。

    Args:
        system_prompt: システムプロンプト（レポート形式・ルール指定）
        user_prompt: ユーザープロンプト（質問 + Python集計結果 + 証拠）
        temperature: 生成温度（None の場合は AGENT_MODELS 設定値を使用）

    Returns:
        レポートテキスト (Markdown)
    """
    config = AGENT_MODELS["report"]
    client = _get_openai_client()
    temp = temperature if temperature is not None else config["temperature"]

    try:
        response = client.chat.completions.create(
            model=config["model"],
            temperature=temp,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        if content is None:
            logger.warning("Report agent returned empty content")
            return ""
        return content
    except Exception as e:
        logger.error(f"Report agent (generate_report) failed: {e}")
        return f"⚠️ レポート生成に失敗しました: {e}"
