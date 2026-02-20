# CHANGELOG.md

## [1.0.0] - 2026-02-19

### Added - 新アーキテクチャへのリファクタリング

#### rag_core/ パッケージ（RAG処理本体）
- **config.py**: RAG設定値を一元管理。環境変数対応。
- **ingest.py**: 文書読み込み（PDF/CSV/docx/txt/Web）。`initialize.py` から移植。
- **splitter.py**: テキスト分割（チャンク化）処理。
- **embedder.py**: 埋め込み生成 + ベクトルDB永続化 + DB世代管理（corpus_fingerprint）+ 安全スワップ。
- **retriever.py**: ベクトル検索 + BM25 ハイブリッド検索。
- **answerer.py**: 回答生成（LLM Chain + 根拠提示: 文書名・ページ・引用）。
- **cache_manager.py**: グローバルキャッシュ管理（質問・検索モード・DB世代等をキーに）。
- **reset_manager.py**: 安全リセット（SAFETY.md 許可範囲のみ削除）。

#### API層
- **api.py**: FastAPI エンドポイント
  - `POST /ask` — RAG回答生成
  - `POST /ingest` — 文書取り込み + DB構築
  - `POST /reset` — DB完全リセット
  - `GET /health` — ヘルスチェック + DB状態表示

#### UI層
- **app.py**: Streamlit 薄UI（APIを叩くだけ）
  - マスコット表示（kensakkuma/aiai/fukuron）
  - 進捗ステップ表示（検索中→根拠確認中→回答生成中）
  - DB状態のサイドバー表示（世代ID・文書数・更新日時）
  - DB構築/リセットボタン
  - session_state に `rag_` 接頭辞で衝突防止

### Preserved（削除禁止ファイル）
- `main.py` — 既存UIをそのまま残存（互換用）
- `initialize.py` — 既存初期化処理を残存
- `utils.py` — 既存ユーティリティを残存
- `constants.py` — 既存定数定義を残存
- `components.py` — 既存UIコンポーネントを残存

### Architecture
```
portal_app/
├── rag_core/          # RAG処理本体
│   ├── __init__.py
│   ├── config.py      # 設定一元管理
│   ├── ingest.py      # 文書読込
│   ├── splitter.py    # テキスト分割
│   ├── embedder.py    # 埋め込み+DB永続化+世代管理
│   ├── retriever.py   # 検索（ベクトル+BM25）
│   ├── answerer.py    # 回答生成+根拠提示
│   ├── cache_manager.py # キャッシュ管理
│   └── reset_manager.py # 安全リセット
├── api.py             # FastAPI API層
├── app.py             # Streamlit UI層（薄い）
├── main.py            # 旧UI（互換残存）
├── assets/mascots/    # マスコット画像
└── data/              # データ格納
    ├── corpus/
    └── vectorstore/   # 永続化ベクトルDB
```

### Safety
- SAFETY.md に従い以下のみ削除対象: `./data/vectorstore`, `./cache`, `./tmp`
- ソースコード（*.py, *.md等）の削除は一切行っていない
- reset_manager.py はパス安全チェックを実装
