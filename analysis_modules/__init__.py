"""
analysis_modules — なんでも解析さんの純粋ロジックモジュール群
============================================================
UI (Streamlit) に依存しないデータ処理・AI通信ロジックを格納する。

サブモジュール:
  - loaders          : データ読み込み・型検出
  - merge            : データセット結合ロジック
  - semantic_restore : 意味復元 (LLM メタ推定 / Gemini vision)
  - gemini_vision    : Gemini 視覚解析 API
  - schemas          : パイプライン共通 Pydantic スキーマ + モデル設定
  - mapping_agent    : GPT-5-mini — スキーマ構造化 (Structured Outputs)
  - report_agent     : GPT-5.3 Instant — 戦略・レポート執筆
"""
