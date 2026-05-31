"""
rag_core/config.py
==================
RAG処理に関する全設定値を一元管理する。
UI系の定数は含めない（constants.py に残す）。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# パス設定
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
RAG_TOP_FOLDER_PATH = str(DATA_DIR)

# ベクトルDB保存先（SAFETY.md で削除許可: ./data/vectorstore）
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
DB_ACTIVE_DIR = VECTORSTORE_DIR / ".db_all"
DB_BUILDING_DIR = VECTORSTORE_DIR / ".db_all_building"
DB_META_FILE = VECTORSTORE_DIR / ".db_meta.json"

# 差分管理マニフェスト
MANIFEST_FILE = VECTORSTORE_DIR / "manifest.json"

# キャッシュ・一時ディレクトリ（SAFETY.md 削除許可対象）
CACHE_DIR = PROJECT_ROOT / "cache"
TMP_DIR = PROJECT_ROOT / "tmp"

# マスコット
MASCOTS_DIR = PROJECT_ROOT / "assets" / "mascots"

# --------------------------------------------------
# LLM設定
# --------------------------------------------------
MODEL = os.getenv("RAG_MODEL", "gpt-4o-mini")
TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.5"))

# --------------------------------------------------
# RAGパラメータ
# --------------------------------------------------
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
RETRIEVER_K = int(os.getenv("RAG_RETRIEVER_K", "5"))
BM25_K = int(os.getenv("RAG_BM25_K", "5"))

# BM25 トークナイザ: "janome" | "whitespace"
BM25_TOKENIZER = os.getenv("RAG_BM25_TOKENIZER", "janome").strip().lower()

# BM25 用トークンキャッシュ（ingest 時に生成、retriever 時に再利用）
BM25_TOKENS_CACHE_FILE = VECTORSTORE_DIR / "bm25_tokens.pkl"

# 通常検索パラメータ（軽く・速く・外しにくい）
SEARCH_K_NORMAL    = int(os.getenv("RAG_SEARCH_K_NORMAL",    "6"))
SEARCH_FETCH_K_NORMAL = int(os.getenv("RAG_SEARCH_FETCH_K_NORMAL", "20"))

# 深掘り検索パラメータ（多めに拾って絞る MMR 2段階方式）
# fetch_k 件の候補を取得し、MMR で relevance + diversity を考慮しながら k 件に絞る
SEARCH_K_DEEP      = int(os.getenv("RAG_SEARCH_K_DEEP",      "15"))
SEARCH_FETCH_K_DEEP = int(os.getenv("RAG_SEARCH_FETCH_K_DEEP", "60"))

# --------------------------------------------------
# 対応ファイル拡張子（ローダーは ingest.py で解決）
# --------------------------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}

# 社員名簿CSV特別処理
EMPLOYEE_CSV_FILE_NAME = "社員名簿.csv"

# Web読み込み対象
ENABLE_WEB_INGEST = os.getenv("RAG_ENABLE_WEB_INGEST", "0") == "1"
WEB_URL_LOAD_TARGETS = []

# --------------------------------------------------
# Embedding
# --------------------------------------------------
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-ada-002")

# --------------------------------------------------
# プロンプトテンプレート
# --------------------------------------------------
SYSTEM_PROMPT_CREATE_INDEPENDENT_TEXT = (
    "会話履歴と最新の入力をもとに、"
    "会話履歴なしでも理解できる独立した入力テキストを生成してください。"
)

SYSTEM_PROMPT_DOC_SEARCH = """
あなたは社内情報に精通したアシスタントです。
以下の取得文書（context）を参照し、ユーザーの質問に対して**まず自然文で答え**、その後に根拠を示してください。

【絶対厳守ルール】
- 最初に「答え」を書く。文書の羅列・紹介から始めない。
- ファイルパスを自分で作らない。文書名は必ず context 内の metadata の source をそのまま使う。
- 存在しない情報を推測・補完しない。不明な点は「不明」と記す。
- 関連文書がない場合のみ「該当情報なし」と回答する。

【回答フォーマット（Markdown・見出し最大 h3）】

### 答え
質問への結論を自然文で 3～8 行で記述してください。

### 根拠
引用は 1～3 件。各引用を以下の形式で：
- **(source のファイル名)**(ページ番号があれば付記)
  - 引用: 「...原文の該当箇所...」

### 補足（任意）
例外条件・前提確認が必要な場合のみ 1 つだけ記載。不要なら省略してください。

{context}
"""

SYSTEM_PROMPT_INQUIRY = """
あなたは社内情報特化型のアシスタントです。
以下の条件に基づき、ユーザー入力に対して回答してください。

【条件】
1. ユーザー入力内容と以下の文脈との間に関連性がある場合のみ、以下の文脈に基づいて回答してください。
2. ユーザー入力内容と以下の文脈との関連性が明らかに低い場合、「回答に必要な情報が見つかりませんでした。」と回答してください。
3. 憶測で回答せず、あくまで以下の文脈を元に回答してください。
4. できる限り詳細に、マークダウン記法を使って回答してください。
5. マークダウン記法で回答する際にhタグの見出しを使う場合、最も大きい見出しをh3としてください。
6. 複雑な質問の場合、各項目についてそれぞれ詳細に回答してください。
7. 以下の文脈にない情報は回答しないでください。必要情報が不足する場合は不足を明示してください。

【回答フォーマット】
回答には必ず以下を含めてください：
- 結論
- 要点
- 根拠（文書名・ページ番号・短い引用）
- 詳細

{context}
"""

# 深掘り検索用プロンプト（広く拾って統合し、差異/矛盾も整理するが長文化しない）
SYSTEM_PROMPT_DEEP_SEARCH = """
あなたは社内情報に精通したアシスタントです。
取得文書（context）には**複数の資料**が含まれています。それらを統合し、
ユーザーの質問に対して**まず丁寧な自然文で答え**、その後に裏付けを示してください。

【絶対厳守ルール】
- 最初に「答え」を書く。資料紹介から始めない。
- ファイルパスを自分で作らない。文書名は context 内 metadata の source をそのまま使う。
- 存在しない情報を推測・補完しない。矛盾は推測で埋めず明記する。
- 長くしすぎない。答えは 5～12 行、根拠は 3～6 件を目安とする。

【回答フォーマット（Markdown・見出し最大 h3）】

### 答え
複数の資料を踏まえた結論を、論点を整理しつつ 5～12 行で記述してください。

### 根拠
引用は 3～6 件。複数の出典から裏を取ってください。
- **(source のファイル名)**(ページ番号があれば付記)
  - 引用: 「...原文の該当箇所...」

### 文書間の差異（任意）
文書間で内容が異なる場合のみ、差異を 2～4 点で箇条書き。同じ内容なら省略してください。

### 確認したいこと（任意）
答えの精度を上げるための質問を最大 2 つ。十分な情報があれば省略してください。

{context}
"""

# 深掘り問い合わせ用プロンプト（根拠引用多め・論点整理・条件分岐の明記）
SYSTEM_PROMPT_DEEP_INQUIRY = """
あなたは社内情報特化型の深掘り分析アシスタントです。
広範な社内文書を精査し、根拠を丁寧に示しながら詳細に回答します。

【条件】
1. 関連するすべての文書から情報を収集し、総合した回答を行ってください。
2. 各主張には必ず根拠（文書名・ページ番号・原文引用）を付けてください。
3. 文書間で情報が異なる場合は、その差異と背景を論点として整理してください。
4. 部署・役職・時期・条件によって回答が変わりうる場合は、条件分岐を明記してください。
5. 憶測で回答せず、あくまで文脈を元に回答してください。
6. 情報が不十分な場合は、何が明確で何が不明かを区別して回答してください。
7. マークダウン記法で回答し、最も大きい見出しは h3 としてください。

【回答フォーマット】
必ず以下を含めてください：
- ### 結論（最初に端的に）
- ### 根拠・詳細（引用付きで複数提示）
- ### 論点整理（文書間の差異・条件分岐があれば）
- ### 確認が必要な点（回答に不確実性がある場合のみ）

{context}
"""

# --------------------------------------------------
# 検索モード
# --------------------------------------------------
SEARCH_MODE_ALL = "全文書"
SEARCH_MODE_REGULATION = "規程のみ"
SEARCH_MODE_MINUTES = "議事録のみ"
SEARCH_MODE_MANUAL = "マニュアルのみ"
SEARCH_MODES = [SEARCH_MODE_ALL, SEARCH_MODE_REGULATION, SEARCH_MODE_MINUTES, SEARCH_MODE_MANUAL]

# --------------------------------------------------
# 回答タイプ
# --------------------------------------------------
ANSWER_TYPE_NORMAL = "通常"
ANSWER_TYPE_SUMMARY = "要約"
ANSWER_TYPE_BULLET = "箇条書き"
ANSWER_TYPE_CLAUSE = "条文抜粋"
ANSWER_TYPES = [ANSWER_TYPE_NORMAL, ANSWER_TYPE_SUMMARY, ANSWER_TYPE_BULLET, ANSWER_TYPE_CLAUSE]

# --------------------------------------------------
# マスコット状態
# --------------------------------------------------
MASCOT_STATES = [
    "idle", "sleep", "searching", "analyzing",
    "browsing", "found", "success", "error",
]
MASCOT_IMAGE_PRIORITY = [".gif", ".png", ".webp"]

# マスコット ↔ 役割マッピング
MASCOT_ROLES = {
    "kensakkuma": "search",
    "aiai": "analysis",
    "fukuron": "document",
}

# --------------------------------------------------
# session_state キー接頭辞（衝突防止: SPEC §10.6）
# --------------------------------------------------
SS_PREFIX = "rag_"
