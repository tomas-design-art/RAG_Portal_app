# SPEC_03_Document
文書生成ちゃん（Document Module）

## 目的
ユーザーが入力したテキストや資料から、
要約・生成・校正などの文書作成支援を行う。

本モジュールは「なんでも解析さん」とは独立した
文書生成専用ピラーとしてポータルに統合される。

---

# §1 UI構成

中央：
- 文書入力テキストエリア
- モード選択
- 実行ボタン
- 出力表示

サイドバー：
- 説明
- 将来拡張メニュー

---

# §2 文書モード

document_mode：

- summary（要約）
- generate（生成）
- proofread（校正）
- transform（変換）
- extract（抽出）

初期実装：
summary のみ有効  
他モードは「準備中」

---

# §3 セッション構造

document_state = {
    "mode": str,
    "input_text": str,
    "output_text": str
}

キーは document_ プレフィックス使用

---

# §4 要約仕様

入力テキストを議事録形式に構造化する

出力形式：

■ 概要  
■ 決定事項  
■ 主な議論  
■ ToDo（担当/期限）  
■ 次回予定  

---

# §5 LLMルール

- 入力にない内容は推測しない
- 不明は「不明」と記載
- 日本語で簡潔
- 箇条書き中心
- 冗長禁止

---

# §6 将来拡張

generate：
文章生成

proofread：
校正

transform：
形式変換

extract：
情報抽出

---

# §7 ポータル統合

app.py のサイドバー

📄 文書作成

選択時：
render_document_page()

---

# §8 セキュリティ

- セッションのみ保持
- 永続保存なし
- RAG非接続