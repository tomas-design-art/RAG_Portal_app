# KNOWN_ISSUES.md ― 既知のバグ・ハマりどころ・解決策

> コパイロットへ：**作業を開始する前にこのファイルを必ず読んでください。**  
> ここに書かれている問題を再発させないこと。

---

## Streamlit関連

### ISSUE-001：st.text_area の value= が反映されない
- **発生日**：2026-03-08
- **症状**：ショートカットボタンを押しても、チャット入力欄にテンプレプロンプトが入らない
- **原因**：`st.text_area(value=..., key=...)` と書くと、`key=` で管理されるStreamlit内部ストアの値が `value=` より優先される。一度でもユーザーが入力すると、以降 `value=` は無視される
- **解決策**：`value=` を使わず、`on_click` コールバック内で `st.session_state[key名]` を直接書き換える
```python
# ❌ 動かない
prompt = st.text_area("質問", value=st.session_state.get("template", ""), key="prompt_input")

# ✅ 動く
def set_template(template):
    st.session_state["prompt_input"] = template  # keyと同じ名前を直接書き換え
st.button("ボタン", on_click=set_template, args=("テンプレ文",))
prompt = st.text_area("質問", key="prompt_input")  # value= は書かない
```
- **適用箇所**：app.py / analysis.py / document.py の全入力欄

---

### ISSUE-002：st.chat_input() にテンプレを事前挿入できない
- **発生日**：2026-03-08
- **症状**：`st.chat_input()` に初期値を入れたいが、`value` パラメータが存在しない
- **原因**：Streamlitの `st.chat_input()` は value/default の事前設定をサポートしていない（仕様）
- **解決策**：テンプレ挿入が必要な箇所では `st.chat_input()` を使わず、`st.text_area` + 送信ボタンに置き換える
- **注意**：チャット履歴の表示は `st.chat_message()` でそのまま使える。入力部分だけ変える

---

### ISSUE-003：st.popover("?") がホバーツールチップにならない
- **発生日**：2026-03-08
- **症状**：?ヘルプがドロップダウン矢印（↓）スタイルで表示される。期待はホバーで吹き出しが出る丸い?アイコン
- **原因**：`st.popover` はポップオーバー（クリックで開くパネル）であり、ツールチップではない
- **解決策**：`st.popover("?")` を使わず、ボタンやウィジェットの `help=` パラメータを使う
```python
# ❌ ドロップダウンスタイル
with st.popover("?"):
    st.write("ヘルプ")

# ✅ ホバーツールチップ（丸い?アイコン）
st.button("📖 規程を調べる", help="ここにヘルプテキスト")
st.checkbox("RAG知識も参照する", help="社内文書RAGの知識と組み合わせて提案します。")
```
- **適用箇所**：全ピラーの全ショートカットボタン、チェックボックス等

---

### ISSUE-004：深掘り検索が詳細設定に押し込められた
- **発生日**：2026-03-08
- **症状**：元々タブ切替（通常検索/深掘り検索）だった機能が「詳細設定（上級者向け）」expander内に移動してしまった
- **原因**：実装指示書の「手動モード選択は詳細設定に退避」を拡大解釈し、深掘り検索まで詳細設定に入れてしまった
- **解決策**：深掘り検索のタブ切替は元の位置に復元する。「詳細設定（上級者向け）」のexpander自体を削除する
- **教訓**：指示書に「変更してはいけないもの」を明記する。既存のUI要素を移動する場合は、移動元と移動先を具体的に書く

---

### ISSUE-005：文書要約の見出しチェックが誤検出する
- **発生日**：2026-03-08
- **症状**：出力にToDoセクションが実際に存在しているのに「⚠️ 見出し『ToDo』が出力に含まれていません」と警告が出る
- **原因（推定）**：出力後処理の見出しチェックが完全一致（例：`■ ToDo（担当/期限）`）で検索しており、LLMが若干異なるフォーマット（`■` なし、`*` 付き、括弧の全角/半角違い等）で出力すると検出に失敗する
- **解決策**：見出しチェックを部分一致または正規表現に変更する
```python
# ❌ 完全一致（LLMの出力ブレに弱い）
if "■ ToDo（担当/期限）" in output:

# ✅ 部分一致（表記ブレに強い）
import re
if re.search(r'ToDo|todo|TODO', output, re.IGNORECASE):
```
- **適用箇所**：document.py の出力後処理（§9.3相当）

---

## 設計・構成関連

### ISSUE-006：READMEと実ファイルの乖離
- **発生日**：開発初期から継続
- **症状**：README.mdに `requirements_windows.txt` や `main.py` への参照が残っているが、これらは `_unused/` に退避済み
- **解決策**：README.mdを現行構成に合わせて更新済み（2026-03-07）。今後は構成変更時にREADMEも同時に更新する

---

### ISSUE-007：.db_meta.json / manifest.json に旧パスが残存
- **発生日**：開発初期から継続
- **症状**：旧ワークスペース名（JISYUseisakuApp1）の絶対パスが残っている
- **影響**：実行上は動作するが、移設時の差分判定や運用可視性にリスク
- **解決策**：DB全再構築で新しいパスに更新される。移設時は手動で確認すること

---

### ISSUE-008：widget描画後の session_state 更新で StreamlitAPIException
- **発生日**：2026-03-08
- **症状**：`st.text_area(key=...)` を描画した後に同一キーへ代入すると、`cannot be modified after the widget ... is instantiated` が発生
- **原因**：同一実行サイクル内で widget 管理キーを書き換えた
- **解決策**：送信時に即クリアせず、`*_clear_pending` フラグを立て、次回再描画の入力欄描画前にクリアする
- **適用箇所**：app.py / analysis.py / document.py

---

### ISSUE-009：DB管理で更新失敗時の理由が表示されない
- **発生日**：2026-03-08
- **症状**：差分更新/全再構築が失敗しても画面に理由が出ず、操作が効いていないように見える
- **原因**：`direct_ingest()` 失敗時に `None` を返し、UI 側でエラー表示していなかった
- **解決策**：`{"status":"error", "message": ...}` を返すよう変更し、app.py で `st.error` に詳細を表示
- **適用箇所**：rag_direct.py / app.py

---

### ISSUE-010：根拠ファイル解決が `data/corpus` 固定で失敗する
- **発生日**：2026-03-08
- **症状**：旧ワークスペース絶対パスの根拠ファイルで「ファイルが見つかりません」が出る
- **原因**：救済ロジックが `/data/corpus/` 前提で、`/data/MTG議事録/...` などを解決できない
- **解決策**：`/data/` 全体を張り替え対象にし、フォールバック探索も `data/` 配下へ拡張
- **適用箇所**：app.py（`_resolve_source_file_path`）

---

## 記録ルール

新しいバグを見つけたら、以下のフォーマットで追記する：

```markdown
### ISSUE-011：新設した session_state キーによる KeyError
- **発生日**：2026-03-12
- **症状**：新機能実装後、再起動すると `st.session_state has no key "..."` が発生してファイル読み込みが止まる
- **原因**：`analysis.py` の `_SESSION_DEFAULTS` に新しいキーを追加し忘れたため、初回起動時やリセット時に初期化されなかった
- **解決策**：新しい session_state キーを導入する際は、必ず `_SESSION_DEFAULTS` にも追加する
- **適用箇所**：`analysis.py`（§2 セッション構造）

---

### ISSUE-012：クイックアクションの自動実行（先祖返り）
- **発生日**：2026-03-12
- **症状**：ショートカットボタンを押すと、編集なしで解析が勝手に始まってしまう
- **原因**：`CODING_RULES.md` の「自動実行禁止」ルールを失念し、古い「即実行型」のロジックで実装・上書きしてしまった
- **解決策**：ボタンには `on_click` で入力欄への文字列挿入のみを記述し、実際の実行はユーザーの送信アクションに委ねる
- **適用箇所**：`analysis.py`（クイックアクションUI部分）

---

### ISSUE-013：新機能（Gemini解析等）のメインパス結合漏れ
- **発生日**：2026-03-12
- **症状**：機能自体は実装されているが、実際のユーザー操作（ファイルアップロード）でその機能が動かず、以前の古い（精度の低い）処理が走る
- **原因**：独立した関数として実装したが、`render_analysis_page` などのメインUI側での呼び出し箇所の更新（インテグレーション）を忘れていた
- **解決策**：機能実装後は、必ずエントリーポイント（`render_analysis_page` や `st.file_uploader` 後の処理）で正しく呼び出されているか、結合テストレベルで確認する
- **適用箇所**：`analysis.py`（ファイルアップロード処理フロー）
```

---

### ISSUE-014：Next.js dev server の HMR 失敗で React のクリック処理が接続されない
- **発生日**：2026-05-20
- **症状**：`/search` の「深掘り検索」タブやショートカットボタン、`/docgen` のショートカットボタンをクリックしても一切反応しない。textareaにもテンプレが入らない。
- **原因**：`next dev` 実行時に `/_next/webpack-hmr` の WebSocket 接続が `ERR_INVALID_HTTP_RESPONSE` で失敗し、React の hydrate が途中停止する。HTMLは表示されるが `onClick` がDOMへ接続されないため、画面全体が「押せる見た目だが動かない」状態になる。
- **解決策**：動作確認・ユーザー確認時は `npm run build` 後、`next start --port 3000` で本番モード起動する。`next dev` で同症状が出た場合は、ボタン実装ではなくHMR/開発サーバーを疑う。
- **確認方法**：ブラウザConsoleまたはCDPログで `WebSocket connection to 'ws://127.0.0.1:3000/_next/webpack-hmr...' failed` が出ていないか確認する。

---

### ISSUE-015：ダークモード環境で白い入力欄の文字が薄くなり読めない
- **発生日**：2026-05-20
- **症状**：`/search` などでショートカットテンプレは入力欄に入っているが、薄いグレーで表示されるため placeholder のように見え、入力されたのか分からない。
- **原因**：`globals.css` の `prefers-color-scheme: dark` で body の文字色が薄色になり、白背景の `input` / `textarea` / `select` がその色を継承していた。
- **解決策**：フォーム部品はグローバルCSSで `background-color: #ffffff` と `color: #111827` を明示する。主要入力欄では、長い操作説明を placeholder に入れず、通常の濃いラベル/説明文として表示する。
- **確認方法**：ショートカット押下後、textarea の `value` にテンプレが入り、`getComputedStyle(textarea).color` が `rgb(17, 24, 39)` になることを確認する。

---

## FastAPI/Next.js 移行関連

### ISSUE-016：analysis/execute がサーバー再起動後に 404 を返す
- **発生日**：2026-05-21
- **症状**：`suggest-mapping` は成功するが、その後サーバーを再起動（またはデプロイ更新）すると `execute` が 404 「セッションが見つかりません」を返す
- **原因**：`analysis_router.py` のセッションストアが `_sessions: Dict[str, Dict[str, Any]] = {}` というインメモリ dict だった。サーバープロセスが終了すると全データが消える
- **解決策**：`_get_session()`/`_set_session()` によるファイルベースpickle + TTLストアに置換。保存先は `${PORTAL_SESSION_DIR:-tempdir}/portal_analysis_sessions/`、TTLは `PORTAL_SESSION_TTL` 秒（デフォルト7200=2h）
```python
# ✅ 正しい実装（analysis_router.py）
def _get_session(session_id: str) -> Optional[Dict[str, Any]]:
    path = _SESSION_DIR / f"{session_id}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        record = pickle.load(f)
    if time.time() - record["_created_at"] > _SESSION_TTL_SECONDS:
        path.unlink(missing_ok=True)
        return None
    return record["data"]
```
- **適用箇所**：`api/routers/analysis_router.py`
