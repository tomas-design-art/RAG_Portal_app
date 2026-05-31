"""
api/schemas.py — 共通 Pydantic スキーマ（検索RAG・文書生成）
============================================================
各ルーターで共有するリクエスト/レスポンス型を定義する。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# =====================================================================
# 検索 RAG — リクエスト / レスポンス
# =====================================================================

class IngestRequest(BaseModel):
    """POST /api/search/ingest のリクエストボディ。"""
    full_rebuild: bool = Field(
        default=False,
        description="True=全再構築, False=差分インデックス",
    )


class IngestResponse(BaseModel):
    """POST /api/search/ingest の応答。"""
    status: str = Field(description="success | no_change | error")
    mode: str = Field(default="incremental", description="full | incremental")
    doc_count: int = Field(default=0, description="処理ドキュメント数")
    chunk_count: int = Field(default=0, description="生成チャンク数")
    added_files: int = Field(default=0)
    deleted_files: int = Field(default=0)
    fingerprint: str = Field(default="", description="コーパスフィンガープリント (先頭12文字)")
    message: Optional[str] = Field(default=None, description="エラーメッセージ")


class SourceInfo(BaseModel):
    """検索結果ソース1件。"""
    document: str = Field(default="", description="ドキュメントパス")
    page: Optional[int] = Field(default=None, description="PDFページ番号")
    quote: str = Field(default="", description="引用テキスト (先頭150文字)")
    context_text: str = Field(default="", description="コンテキスト (先頭500文字)")


class SearchQueryRequest(BaseModel):
    """POST /api/search/query のリクエストボディ。"""
    question: str = Field(description="検索クエリ")
    mode: str = Field(
        default="inquiry",
        description="search | inquiry | deep_search | deep_inquiry",
    )
    search_mode: str = Field(
        default="全文書",
        description="全文書 | 規程のみ | 議事録のみ | マニュアルのみ",
    )
    chat_history: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description='会話履歴 [{"role": "user"|"assistant", "content": "..."}]',
    )


class DebugInfo(BaseModel):
    """検索デバッグ情報。"""
    mode: str = ""
    search_mode: str = ""
    fetch_k: int = 0
    k: int = 0
    retrieved_docs: int = 0
    unique_sources: int = 0
    cached: bool = False


class SearchQueryResponse(BaseModel):
    """POST /api/search/query の応答。"""
    answer: str = Field(default="", description="RAG生成回答")
    sources: List[SourceInfo] = Field(default_factory=list, description="根拠ソース一覧")
    status: str = Field(default="success", description="success | cached | error")
    debug_info: Optional[DebugInfo] = None
    error: Optional[str] = None


# =====================================================================
# 文書生成 — リクエスト / レスポンス
# =====================================================================

class DocgenRequest(BaseModel):
    """POST /api/docgen/generate のリクエストボディ。"""
    text: str = Field(description="入力テキスト（原文）")
    mode: str = Field(
        default="要約",
        description="要約 | 生成 | 校正 | 変換 | 抽出 | ブラッシュアップ",
    )
    # --- 生成モード ---
    template: Optional[str] = Field(
        default="議事録",
        description="テンプレート (議事録 | メール | 提案書 | 報告書 | 手順書)",
    )
    requirements: Optional[str] = Field(
        default=None,
        description="生成時の追加要件",
    )
    # --- 校正モード ---
    focus: Optional[str] = Field(
        default="誤字脱字",
        description="校正観点 (誤字脱字 | 読みやすさ | トーン統一)",
    )
    tone: Optional[str] = Field(
        default="です・ます",
        description="トーン (です・ます | だ・である)",
    )
    # --- 変換モード ---
    transform_type: Optional[str] = Field(
        default="箇条書き→文章",
        description="変換種別",
    )
    extra: Optional[str] = Field(
        default=None,
        description="変換時の追加指示",
    )
    # --- 抽出モード ---
    target: Optional[str] = Field(
        default="ToDo",
        description="抽出対象 (ToDo | 日付 | 担当/人物 | 論点 | 数値 | 自由)",
    )
    custom: Optional[str] = Field(
        default=None,
        description="自由抽出時のカスタム指示",
    )
    # --- ブラッシュアップモード ---
    instruction: Optional[str] = Field(
        default=None,
        description="ブラッシュアップ指示",
    )
    walltalk_messages: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description="壁打ち会話履歴",
    )


class DocgenStats(BaseModel):
    """文書生成の統計情報。"""
    input_chars: int = 0
    output_chars: int = 0
    elapsed_sec: float = 0.0


class DocgenResponse(BaseModel):
    """POST /api/docgen/generate の応答。"""
    status: str = Field(default="success", description="success | error")
    output: Optional[str] = Field(default=None, description="生成された文書テキスト")
    warnings: List[str] = Field(default_factory=list)
    stats: DocgenStats = Field(default_factory=DocgenStats)
    error: Optional[str] = None
