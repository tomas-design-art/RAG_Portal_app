# Copilot Custom Instructions — DX支援AIポータル

## 作業前に必ず読むファイル

以下のファイルを作業開始前に必ず確認してください。
ここに書かれたルールに違反するコードは書かないでください。

1. `KNOWN_ISSUES.md` — 過去のバグと解決策。同じバグを再発させないこと
2. `CODING_RULES.md` — 禁止事項と必須事項。すべてのルールに従うこと
3. `INCIDENT_LOG.md` — 発生した障害・エラーの全件ログ。事実ベースで確認すること
4. `SAFETY.md` — ファイル操作の安全ルール。削除は許可範囲内のみ

## プロジェクト概要

Streamlit + Python で構築された社内向けAIポータル。3つの機能（ピラー）で構成。

- 検索ん（SearchRAG）：社内文書のRAG検索。rag_core/ に実装
- なんでも解析さん（Analysis）：ユーザー提供データの分析。analysis.py
- 文書作成ちゃん（Document）：文書の要約・生成・校正。document.py
- ポータル統合：app.py

## 技術スタック

- Python 3.11+
- Streamlit（UI）
- FastAPI（API層、現在スタブ）
- ChromaDB（ベクトルDB）
- OpenAI API（LLM）
- LangChain 0.3系（1.0系は使わない）

## 重要な禁止事項（抜粋）

- `st.text_area` で `value=` と `key=` を同時に指定しない
- テンプレ挿入に `st.chat_input()` を使わない
- ヘルプ表示に `st.popover("?")` を使わない
- 「詳細設定（上級者向け）」のUIを作らない
- `rag_core/*` のロジックをUI改修時に変更しない
- SAFETY.md の許可範囲外のファイルを削除しない

詳細は `CODING_RULES.md` を参照。

## session_state 接頭辞

- 検索ん: `rag_`
- 解析さん: `ana_`
- 文書作成ちゃん: `document_`

## バグを見つけたら

`KNOWN_ISSUES.md` に追記してください。フォーマットは同ファイル末尾を参照。
また、発生事象は必ず `INCIDENT_LOG.md` にも1件1行で追記してください。

## 仕上げチェック（必須）

コード変更後は `python scripts/regression_guard.py` を実行し、
既知バグの再発パターンが混入していないことを確認してください。
