# INCIDENT_LOG.md - 障害・エラー時系列ログ

> 目的: プロジェクトで発生したトラブルを時系列で漏れなく残す。
> 使い分け:
> - `INCIDENT_LOG.md`: 発生事象を全件記録（一次ログ）
> - `KNOWN_ISSUES.md`: 再発しやすい代表事象を整理（ナレッジ）

---

## 記録ルール

- 1インシデント1レコードで追記する
- 事実ベースで書く（推測は「仮説」と明記）
- 対応後は `status` を更新する
- 恒久対策ができたら `KNOWN_ISSUES.md` にも反映する

---

## ログ

| id | date | area | symptom | root_cause | action | status |
|---|---|---|---|---|---|---|
| INC-20260308-001 | 2026-03-08 | Search UI | ショートカット押下で入力欄にテンプレが入らない | `text_area(value,key)` の競合、および `chat_input` 制約 | `value=` 廃止、`on_click` で `session_state[key]` 直接更新 | fixed |
| INC-20260308-002 | 2026-03-08 | Search UI | `cannot be modified after widget is instantiated` 例外 | widget描画後に同一キーを同一実行で更新 | `*_clear_pending` で次回再描画時にクリア | fixed |
| INC-20260308-003 | 2026-03-08 | Evidence | 根拠表示で「ファイルが見つかりません」 | 旧絶対パス救済が `/data/corpus` 固定 | `/data/` 全体にマッピング拡張、探索範囲も `data/` に拡大 | fixed |
| INC-20260308-004 | 2026-03-08 | RAG answer policy | 一般情報が混ざる懸念 | `inquiry` プロンプトに一般情報許可文があった | 許可文削除、文脈ゼロ時の固定メッセージ追加 | fixed |
| INC-20260308-005 | 2026-03-08 | Ingest source | Web由来データ混入リスク | ingestにWeb URLロード経路が存在 | Web ingestをデフォルト無効化（明示フラグ化） | fixed |
| INC-20260308-006 | 2026-03-08 | DB admin UX | 更新失敗理由がUIに出ず原因不明 | `direct_ingest` 失敗時 `None` 返却、UI未表示 | `status=error` + `message` 返却、`st.error` 表示追加 | fixed |
| INC-20260308-007 | 2026-03-08 | Admin UI | 最終更新日時が長すぎて見切れる | ISO生文字列表示 | `YYYY/MM/DD HH:MM` の短いJST表示に統一 | fixed |
| INC-20260308-008 | 2026-03-08 | Document | 要約見出し警告が誤発火 | 見出し判定が完全一致で表記ゆれ未対応 | 正規表現で見出し表記ゆれを許容 | fixed |

---

## テンプレート

以下を末尾に追記:

```markdown
| INC-YYYYMMDD-XXX | YYYY-MM-DD | area | symptom | root_cause | action | open/fixed/monitoring |
```
