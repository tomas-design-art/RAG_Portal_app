# README_DEV.md ― 開発者向けガイド

> ユーザー向けの使い方は `README.md` を参照してください。  
> このファイルは開発・保守・横展開を担当するエンジニア向けです。

---

## 1. アーキテクチャ

```
app.py（Streamlit UI：薄いクライアント）
  │
  ├─ rag_direct.py ─→ rag_core/*（現在のメイン経路）
  │
  └─ api.py（FastAPI）─→ rag_core/*（将来のメイン経路。現在スタブ）
```

3ピラー（検索ん / 解析さん / 文書作成ちゃん）は独立したモジュールとして実装。  
相互依存なし。共通ユーティリティのみ共有。

### ファイル構成

```
portal_app/
├─ app.py                    # ポータル本体（ピラー切替・DB管理UI）
├─ api.py                    # FastAPI（/ask /ingest /reset /health）
├─ rag_direct.py             # Streamlit → rag_core 直接呼び出し
├─ analysis.py               # ② なんでも解析さん（全機能1ファイル）
├─ document.py               # ③ 文書作成ちゃん（全機能1ファイル）
│
├─ rag_core/                 # ① 検索んコア
│  ├─ ingest.py              #    文書読み込み
│  ├─ splitter.py            #    チャンク分割
│  ├─ embedder.py            #    Chroma構築/更新
│  ├─ retriever.py           #    検索（通常/深掘り）
│  ├─ answerer.py            #    回答生成（根拠付き）
│  ├─ manifest.py            #    差分管理
│  ├─ cache_manager.py       #    グローバルキャッシュ
│  ├─ reset_manager.py       #    安全リセット
│  └─ config.py              #    設定
│
├─ data/
│  ├─ corpus/                # RAG対象文書
│  └─ vectorstore/           # ChromaDB + manifest + meta
├─ cache/                    # 回答キャッシュ（JSON）
├─ assets/mascots/           # マスコットGIF
│
├─ SPEC_01_SearchRAG.md      # 検索ん仕様
├─ SPEC_02_Analysis.md       # 解析さん仕様
├─ SPEC_03_Document.md       # 文書作成ちゃん仕様
├─ SPEC_UX_UNIFIED.md        # UX統一仕様
├─ SAFETY.md                 # 安全操作ガイド
├─ README.md                 # ユーザー向け
├─ README_DEV.md             # このファイル
└─ _unused/                  # 旧実装（参考用に退避）
```

---

## 2. 環境構築

### 前提条件
- Python 3.11 以上
- Windows 10/11（PowerShell 5.1+）
- OpenAI APIキー

### セットアップ

```powershell
cd portal_app
python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 環境変数

`.env` ファイルをプロジェクトルートに配置：
```
OPENAI_API_KEY=sk-proj-xxxxxxxxxx
```

### 起動（現行：直接呼び出しモード）

```powershell
.\env\Scripts\Activate.ps1
python -m streamlit run app.py
```

現在は `USE_LOCAL_API=False`（rag_direct.py 経由）がデフォルト。  
FastAPI経由モードはスタブ状態のため、APIサーバー起動は不要。

### 起動（将来：API経由モード）

```powershell
# ターミナル1: APIサーバー
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000

# ターミナル2: Streamlit UI
python -m streamlit run app.py
```

---

## 3. パッケージバージョン（重要）

**LangChain 0.3 系で固定**。`langchain>=1.0` は API互換性のない別系統。

```
langchain        == 0.3.27
langchain-core   == 0.3.83
langchain-chroma == 0.2.6
```

---

## 4. API エンドポイント

| Method | Path | Description | 状態 |
|--------|------|-------------|------|
| POST | /ask | RAG回答生成 | スタブ |
| POST | /ingest | 文書取り込み+DB構築 | スタブ |
| POST | /reset | DB完全リセット | スタブ |
| GET | /health | ヘルスチェック+DB状態 | スタブ |

※ 現在はスタブ。Phase 2 で実動作に仕上げる予定。

---

## 5. session_state 命名規則

ピラー間の衝突防止。

| ピラー | 接頭辞 | 例 |
|--------|--------|----|
| 検索ん | `rag_` | `rag_messages`, `rag_db_meta` |
| 解析さん | `ana_` | `ana_datasets`, `ana_active` |
| 文書作成ちゃん | `document_` | `document_mode`, `document_input_text` |

---

## 6. DB管理の仕組み

### corpus_fingerprint（DB世代管理）
- 対象フォルダのパス・更新時刻・サイズをハッシュ化
- fingerprint変化 → DB再構築 + キャッシュ無効化

### 安全スワップ
- `.db_all_building/` で構築 → 完了後 `.db_all/` に入替
- 失敗時は building を削除（既存DB無傷）

### リセット
- SAFETY.md の許可範囲内のみ削除
- `.db_all/`, `.db_all_building/`, `.db_meta.json` を削除
- `st.cache_data.clear()` → rerun

---

## 7. 横展開ガイド

別組織に導入する際の手順。

### やること
1. `data/corpus/` の中身を導入先の文書に差し替え
2. `.env` のAPIキーを導入先のものに変更
3. DB構築を実行（UI「全再構築」 or API `/ingest`）

### 確認すべき設定項目
- `rag_core/config.py` のモデル名・チャンクサイズ等
- `.db_meta.json` / `manifest.json` のパス（旧環境のパスが残っていないか）
- `data/corpus/` のサブフォルダ構成（規程/議事録/マニュアル等）

### 将来の課題
- config.py のハードコード値を環境変数 or 設定ファイルに外出しする
- analysis.py の分割（core / ui / prompts）
- API層の完成（UI非依存デプロイの前提条件）

---

## 8. ⚠ 安全規則

ファイル操作を行う前に、必ず `SAFETY.md` を確認すること。

- 削除はSAFETY.md許可範囲内のみ
- DB操作は安全スワップ手順に従う
- プロジェクト外のファイルには触れない

---

## 9. 設計文書一覧

| ファイル | 内容 |
|----------|------|
| SPEC_01_SearchRAG.md | 検索ん：文書検索RAGの仕様 |
| SPEC_02_Analysis.md | 解析さん：データ解析の仕様 |
| SPEC_03_Document.md | 文書作成ちゃん：文書生成の仕様 |
| SPEC_UX_UNIFIED.md | UX統一仕様：ボタン→プロンプト→Go |
| PORTAL_STATUS.md | プロジェクト現状整理 |
| PORTAL_EVALUATION.md | 総合評価・課題・展望 |
| SAFETY.md | 安全操作ガイド |

---

## 10. 旧ファイルについて

以下は `_unused/` に退避済み。現行構成では使用しない。

- `main.py`（旧エントリポイント）
- `requirements_windows.txt`（旧依存定義）

参考用に残しているが、新規開発では参照不要。
