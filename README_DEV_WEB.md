# README_DEV.md — Web版（Next.js + FastAPI）開発ガイド

Streamlit 版から Next.js + FastAPI ベースの Web アプリへ移行しました。
以下は新しい開発ワークフローです。

## 構成

```
portal_app/
├── api/                  FastAPI（認証/SSE/構造化ログ統合済み）
│   ├── main.py
│   ├── middleware.py     X-Request-ID / アクセスログ
│   ├── auth.py           X-API-Key 認証（dev 時は無効）
│   ├── errors.py         統一エラー応答
│   └── routers/          search / docgen / analysis
├── rag_core/             RAG ロジック（Janome + BM25 + pgvector 抽象化）
├── db/                   SQLAlchemy 2.0 + Alembic + マルチテナント RLS
├── workers/              Celery アプリ + タスク
├── storage/              S3 互換クライアント
├── frontend/             Next.js 16 + React 19 + Tailwind 4
│   └── src/app/{search,docgen,analysis,admin}
├── scripts/              dev_start.ps1, migrate_chroma_to_pgvector.py 等
├── docker-compose.dev.yml    PG+pgvector / Redis / MinIO
├── docker-compose.prod.yml   上記 + api + worker + frontend
├── Dockerfile.api / Dockerfile.worker / frontend/Dockerfile
└── .github/workflows/ci.yml  pytest + Next build + Docker build
```

## 開発の起動（最短コース）

```powershell
# 1) 依存
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
cd frontend; npm install; cd ..

# 2) （任意）Postgres+pgvector / Redis / MinIO を立てる
docker compose -f docker-compose.dev.yml up -d
.\env\Scripts\python.exe -m alembic upgrade head

# 3) API と Next.js を同時起動
pwsh -File scripts/dev_start.ps1
```

- フロント: http://localhost:3000
- API:     http://localhost:8000  (Swagger: /docs)

## 環境変数（主要）

| 変数 | 既定 | 用途 |
|---|---|---|
| `OPENAI_API_KEY` | — | LLM・埋め込み |
| `PORTAL_API_KEYS` | （未設定） | カンマ区切り。未設定時は認証スキップ |
| `NEXT_PUBLIC_API_URL` | http://127.0.0.1:8000 | フロント→API |
| `NEXT_PUBLIC_API_KEY` | — | フロントが送信する X-API-Key |
| `DATABASE_URL` | （未設定なら SQLite） | 未設定時は `storage/portal_app.db`、設定時は PostgreSQL / Render の `postgresql://...` も自動対応 |
| `RAG_VECTOR_BACKEND` | chroma | chroma / pgvector |
| `BM25_TOKENIZER` | janome | janome / whitespace |

## テスト

```powershell
.\env\Scripts\python.exe -m pytest tests/test_api.py -q
.\env\Scripts\python.exe scripts/regression_guard.py
cd frontend; npm run build; cd ..
```

## 本番ビルド

```powershell
docker compose -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.prod.yml exec api alembic upgrade head
```

## 旧 Streamlit 版

`app.py` / `analysis.py` / `document.py` は移行期間中は残してあります。
パリティ確認が終わり次第、`_legacy/` へ退避予定（SAFETY.md に従い慎重に）。
