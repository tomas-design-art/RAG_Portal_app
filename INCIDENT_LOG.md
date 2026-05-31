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
| INC-20260312-001 | 2026-03-12 | Analysis | `KeyError: "ana_excel_header_dict"` | 新設したセッションキーの `_SESSION_DEFAULTS` への登録漏れ | `_SESSION_DEFAULTS` にキーを追加 | fixed |
| INC-20260312-002 | 2026-03-12 | Analysis UI | クイックアクションが自動送信される | `CODING_RULES.md` (ISSUE-002) のルール失念・古いコードへの先祖返り | 自動送信を廃止し、`chat_input` への挿入+ヒント表示に修正 | fixed |
| INC-20260312-003 | 2026-03-12 | Analysis | Gemini解析が実行されず精度低下 | `render_analysis_page` での呼び出しパスの結合漏れ（実装漏れ） | メインのExcelアップロードパスに `_gemini_vision_guided_parsing` を統合 | fixed |
| INC-20260312-004 | 2026-03-12 | Analysis | 複数ファイル結合時に `TypeError: 'NoneType' object does not support item assignment` | データセット登録時の `metadata` 初期値が `None` のままだった | 結合処理内で `metadata` が `None` の場合に `{}` で初期化する処理を追加 | fixed |
| INC-20260313-001 | 2026-03-13 | Analysis UI | クイックアクション押下でテンプレ挿入ではなく即時解析が再発 | クイックアクションの旧実装（`quick_question` 即実行経路）が残存し、`CODING_RULES.md` の「自動実行しない」に違反 | 即実行経路を削除し、ボタン押下時は `analysis_chat_input` へのテンプレ挿入のみ＋明示トースト表示に固定 | fixed |
| INC-20260316-001 | 2026-03-16 | Analysis (Gemini→Pandas) | Gemini視覚取得は成功するが、その後のDataFrameで値が `None` 多発・`0行化`/`nonnull_ratio=0.00%` 相当のデータ消失が再発。ログ上 `rate/asr` が説明シート扱いされ、プレビューで `*_x` 列が多く欠損が目立つ。 | 仮説: (1) `header_idx` 適用のシート別精度不足、(2) `rate/asr` のデータ判定ミス、(3) 結合キー過剰採用による outer 後の疎結合化、(4) 列名揺れ/単位行混入により数値列化が崩れる。複合要因の可能性が高い。 | ユーザー提供ログ・画面証跡を保全。根本原因を切り分けるため、シート別 `header_idx` 検証・分類ルール再設計・結合キー制約・前処理（単位行/注釈行除去）強化を次対応として起票。 | open |
| INC-20260316-002 | 2026-03-16 | Analysis (Metric Switch) | `rate/asr` シートを読み込んでいるのに `metric_switch_status=fallback` で「率指標が存在しない」と判定され、`total_incidence(count)` 固定で回答される。 | Excel登録時に `schema_memory` を `_primary` シートのみで生成しており、`rate/asr/pop` など他シート情報が指標検出器へ渡っていなかった。 | `_semantic_restore_excel` の metadata に全シートDFを保持し、登録時 `sheets=` と `schema_memory` 生成対象に全シートを渡すよう修正。 | fixed |
| INC-20260520-001 | 2026-05-20 | Frontend (Next.js dev server) | `/search` のタブ・ショートカット、`/docgen` のショートカットがクリックしても一切反応しない。 | `next dev` の HMR WebSocket (`/_next/webpack-hmr`) が `ERR_INVALID_HTTP_RESPONSE` で失敗し、React hydrate が途中停止して `onClick` がDOMへ接続されなかった。 | `npm run build` 後に `next start --port 3000` で本番モード起動へ切替。CDP実機検証で `/search` タブ/テンプレ挿入、`/docgen` ファイル添付後のボタン有効化/テンプレ挿入を確認。 | fixed |
| INC-20260520-002 | 2026-05-20 | Frontend UI contrast | `/search` 等の入力欄でテンプレが入っても薄い文字で表示され、placeholderのように見えて読めない。 | OS/ブラウザのダークモード時に `globals.css` の body foreground が薄色になり、白背景の textarea/input/select がその文字色を継承していた。 | `globals.css` でフォーム部品の背景/文字色を固定し、主要入力欄の薄いplaceholder指示を撤去して通常ラベルへ移動。CDPで `/search` テンプレ値と `rgb(17, 24, 39)` の文字色を確認。 | fixed |
| INC-20260521-001 | 2026-05-21 | Analysis API | `analysis/execute` がサーバー再起動後に 404 を返す | `analysis_router.py` の `_sessions` が in-memory dict のためサーバー再起動で全消去。2ステップフロー（suggest-mapping→execute）が壊れる | `_sessions` をファイルベースpickle + TTL（2h）ストアに置換（`_get_session`/`_set_session`）。再起動後もセッション維持 | fixed |
| INC-20260521-002 | 2026-05-21 | Analysis Streamlit | `st.chat_input()` が CODING_RULES.md 禁止事項に違反（ISSUE-002再発） | 前回セッションのanalysis.py改修で`st.chat_input()`が再導入された | `st.text_area` + 送信ボタンに置換。ISSUE-008準拠のclear_pendingフラグでクリア処理 | fixed |

---

## テンプレート

以下を末尾に追記:

```markdown
| INC-YYYYMMDD-XXX | YYYY-MM-DD | area | symptom | root_cause | action | open/fixed/monitoring |
```
