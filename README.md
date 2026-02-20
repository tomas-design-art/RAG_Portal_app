# 検索ん (SearchRAG) - Pillar #1

This repository implements the first pillar of the DX AI portal:
**SearchRAG ("検索ん")**: a RAG system that answers questions from PDFs with citations (document + page + quote).

## Quick Start (for humans)
- Main spec: `SPEC_01_SearchRAG.md`
- Safety rules: `SAFETY.md`

## ⚠ Safety Notice (MUST)
This project uses local vector databases and cache folders.
All agents MUST follow `SAFETY.md` before executing any file operations.

## Architecture (recommended)
- `rag_core/` : core RAG logic (ingest/retrieve/answer/cache)
- `api.py`    : FastAPI endpoints (`/ask`, `/ingest`, `/reset`)
- `app.py`    : Streamlit UI (thin client that calls the API)

## Setup & Launch

### 前提条件
- Python 3.10 以上
- Windows 10/11（PowerShell 5.1+）
- OpenAI APIキー

### 1. 仮想環境の作成と有効化（PowerShell）
```powershell
cd portal_app
python -m venv env
.\env\Scripts\Activate.ps1
```

### 2. 依存パッケージのインストール
```powershell
# 確定バージョン（推奨）
python -m pip install -r requirements_windows.txt

# または最小バージョン指定
python -m pip install -r requirements.txt
```

### 3. 環境変数設定
`.env` ファイルをプロジェクトルートに配置：
```
OPENAI_API_KEY=sk-proj-xxxxxxxxxx
```

### 4. APIサーバー起動
```powershell
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

### 5. ヘルスチェック確認（別ターミナル）
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### 6. 初回DB構築
APIサーバー起動後、以下のいずれかで実行：
```powershell
# PowerShellから
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ingest
```
または Streamlit UI のサイドバー「📥 DB構築/更新」ボタン

### 7. Streamlit UI 起動（別ターミナル）
```powershell
.\env\Scripts\Activate.ps1
python -m streamlit run app.py
```

### 8. 旧UI（互換用）
```powershell
python -m streamlit run main.py
```

### パッケージバージョン体系（重要）
本プロジェクトは **LangChain 0.3 系**で固定しています。
`langchain>=1.0` は API 互換性のない別系統のため、使用しないでください。
```
langchain        == 0.3.27
langchain-core   == 0.3.83
langchain-chroma == 0.2.6
```

## API Endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | /ask | RAG回答生成 |
| POST | /ingest | 文書取り込み+DB構築 |
| POST | /reset | DB完全リセット |
| GET | /health | ヘルスチェック+DB状態 |

## What to build first
Implement Pillar #1 according to `SPEC_01_SearchRAG.md`.
Do not modify architecture decisions without asking.
