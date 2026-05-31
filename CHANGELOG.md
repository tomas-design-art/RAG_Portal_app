# CHANGELOG.md

## [1.3.0] - 2026-05-19

### Added — F3-F5: フロント完成 / Streamlit 機能の完全移植 / 本番化スキャフォールド

#### F3: フロント機能パリティ
- **frontend/src/lib/searchShortcuts.ts** (新規): Streamlit `_SEARCH_SHORTCUTS` を React 用に移植。
  4種ショートカット（規程／議事録／マニュアル／なんでも）+ `SEARCH_MODES` / `AnswerMode` 型。
- **frontend/src/app/search/page.tsx** (全面リライト): Streamlit の検索ん UI を完全復元。
  - 🐻 マスコット「けんさっくま」ヘッダ
  - 通常検索 / 深掘り検索 タブ（`AnswerMode = "search" | "deep_search"`）
  - 4 ショートカット 2×2 グリッド（クリックでテンプレ挿入＋カテゴリ自動選択）
  - チャット履歴 UI（最大 20 件を `chat_history` で API に送出）
  - SSE ストリーミング表示（`apiPostStream`、▌カーソル）
  - 出典の `<details>` 展開、履歴クリア、Enter 送信 / Shift+Enter 改行
- **frontend/src/app/admin/page.tsx** (全面リライト): Streamlit `_view_admin` 機能パリティ。
  - DB 状態（世代 ID / チャンク数 / 最終更新 / 対象フォルダ）
  - マニフェスト差分（既存/新規/変更/削除/保留合計）
  - 差分更新ボタン / 全再構築ボタン / DB リセット（2 段確認）

#### F5 系: 管理 API / 本番化スキャフォールド
- **api/routers/admin_router.py** (新規): `/api/admin/health`, `/api/admin/manifest`,
  `/api/admin/reset` を提供。`direct_health` / `direct_manifest_status` / `direct_reset` を薄くラップ。
- **api/otel.py** (新規) + **requirements_otel.txt**: OpenTelemetry FastAPI 計装
  （`OTEL_ENABLED=true` で起動時に有効化、それ以外は無動作）。
- **frontend/src/lib/auth.example.ts.txt** (新規): NextAuth Credentials Provider のスケルトン
  （dev ダミー → 本番は Entra ID / Google に差替の構成例）。
- **frontend/playwright.config.ts** + **frontend/tests/e2e/smoke.spec.ts** (新規):
  Playwright E2E スモークテスト（home / search / admin）。
- **scripts/backup.sh**, **scripts/restore.sh** (新規): PostgreSQL `pg_dump` / リストア + 7 日ローテ。
- **k8s/helm/portal/** (新規): Helm chart スケルトン
  （`Chart.yaml`, `values.yaml`, `templates/{api,worker,frontend}-deployment.yaml` + Ingress）。

### Verified
- API: pytest `tests/test_api.py` 6/6 PASS。
- Frontend: `npm run build` 成功（全 8 ページ静的生成）。
- 起動確認: API `:8000`（`/api/admin/health` で db_exists=true, doc_count=366 を確認）+
  フロント `:3000`（`/`, `/search`, `/admin`, `/analysis`, `/docgen` ＝ 200 / 307）。

### Notes (本セッションで「スキャフォールド止まり」のもの)
- OIDC: NextAuth `auth.example.ts.txt` として配置（パッケージ未導入）。本番では `npm i next-auth` + Entra ID/Google プロバイダ差替が必要。
- OTel: 計装コードは追加済みだが `requirements_otel.txt` は別管理（本体に含めない）。
- k8s: Helm chart はテンプレ生成のみ。本番投入には Secret 管理 / HPA / NetworkPolicy / Cert-Manager 等の上乗せが必要。
- DR: `backup.sh` / `restore.sh` のみ。S3 versioning / WAL アーカイブ / 定期実行 (cron / k8s CronJob) は未設定。

## [1.2.0] - 2026-05-19

### Added — Web アプリ基盤整備（F1 API底上げ + F2 DB移行基盤）

#### F1: API 完成度の底上げ
- **api/logging_config.py** (新規): `python-json-logger` による JSON 構造化ログ。
  `request_id_var` ContextVar でリクエスト ID をログに自動付与。
- **api/middleware.py** (新規): `RequestContextMiddleware`。`X-Request-ID` 発行/伝播、
  アクセスログ、未捕捉例外の統一的なエラーレスポンス化。
- **api/auth.py** (新規): API キー認証 `require_api_key` Depends。
  環境変数 `PORTAL_API_KEYS`（カンマ区切り）未設定なら開発モードで認証スキップ。
- **api/errors.py** (新規): エラーレスポンス規約 `{code, message, request_id}`。
- **api/main.py**: ミドルウェア・例外ハンドラ・`/ready` を統合。version 0.3.0。
- **api/routers/search_router.py**: 全エンドポイントに認証 Depends 適用。
  `POST /api/search/query/stream` を SSE (sse-starlette) で追加。
- **api/routers/{analysis,docgen}_router.py**: 認証 Depends 適用。
- **tests/test_api.py** (新規): API レベル統合テスト 6 ケース。
- **requirements.txt**: `sse-starlette`, `python-json-logger` を追加。

#### F2: DB / ストレージ / ジョブ基盤（PostgreSQL + pgvector + Redis + S3 + Celery）
- **docker-compose.dev.yml** (新規): pgvector/pg16, redis:7, MinIO（バケット自動作成）の
  ローカル開発スタック。
- **db/** パッケージ (新規):
  - `config.py`: `DATABASE_URL` / `REDIS_URL` / S3 / `EMBEDDING_DIM=1536`。
  - `session.py`: SQLAlchemy 2.0 `Base`, `engine`, `SessionLocal`, `get_session()`,
    `set_tenant()`（RLS 用 `SET LOCAL app.tenant_id`）。
  - `models.py`: 全 ORM モデル（tenants / users / api_keys / corpus_documents /
    corpus_chunks (Vector(1536)) / ingest_jobs / search_queries / analysis_sessions /
    analysis_files / analysis_runs / docgen_runs / audit_logs）。
- **alembic.ini** + **db/migrations/** (新規):
  - 初回マイグレーション `0001_initial`: `CREATE EXTENSION vector / pgcrypto`、
    全テーブル作成、ivfflat インデックス、各テナント別テーブルに RLS ポリシー適用。
- **rag_core/vectorstore.py** (新規): ベクトルストア抽象化レイヤ。
  `PgVectorStore`（pgvector 実装、テナント分離）と Chroma フォールバック。
  環境変数 `RAG_VECTOR_BACKEND` で切替。
- **storage/s3.py** (新規): boto3 ベースの S3 互換クライアント。
  upload / presign / download / delete。
- **workers/celery_app.py** + **workers/tasks.py** (新規): Celery アプリと
  `ingest.full` / `sessions.purge_expired` タスク。`ingest_jobs` 進捗更新つき。
- **scripts/migrate_chroma_to_pgvector.py** (新規): 既存 Chroma → pgvector 移行
  （`--reembed` で再埋め込み対応）。
- **requirements.txt**: SQLAlchemy 2.0, alembic, psycopg[binary], pgvector, celery,
  redis, boto3 を追加。

### Notes
- Streamlit 系コードには手を加えていない。既存運用は継続可能。
- pgvector 本格利用は `RAG_VECTOR_BACKEND=pgvector` と Alembic マイグレーション適用後。

---

## [1.1.0] - 2026-05-19

### Added — Janome 形態素解析の導入（BM25 強化）
- **rag_core/tokenizer.py** (新規): Janome ベースの日本語トークナイザ。
  - 名詞・動詞・形容詞・副詞の基本形のみ抽出。ストップワード除去。
  - `Tokenizer()` をシングルトン化して初期化コストを抑制。
  - Janome 未インストール時は空白分割にフォールバック。
- **rag_core/config.py**: `BM25_TOKENIZER`（"janome" | "whitespace"、既定: janome）と
  `BM25_TOKENS_CACHE_FILE` を追加。
- **rag_core/retriever.py**: `bm25_search` を Janome トークナイザに対応。
  content-hash ベースのトークンキャッシュを参照し、クエリ時の解析コストを排除。
  スコア0以下のヒットは除外。
- **rag_core/embedder.py**: 全再構築 / 差分更新の両方で `data/vectorstore/bm25_tokens.pkl`
  にトークンキャッシュを書き出す。
- **requirements.txt**: `janome>=0.5.0` を追加。

### Notes
- 旧来の `str.split()` では日本語が1トークンに潰れて BM25 がほぼ機能していなかった。
  「有給休暇の付与日数は？」等の日本語キーワード検索でヒット精度が向上する。

---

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
