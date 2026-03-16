"""
document.py — 文書作成ちゃん (Document Module)
================================================
SPEC_03 に準拠した文書作成支援モジュール。

ポータル三本柱の③として動作し、
①検索ん / ②なんでも解析さん と session_state を汚染し合わない。

6モード:
  - 要約 (summary)    : 議事録形式に構造化
  - 生成 (generate)   : テンプレ付き文書生成
  - 校正 (proofread)  : 修正版本文 + 修正ポイント
  - 変換 (transform)  : 形式変換（箇条書き↔文章、敬体↔常体 等）
  - 抽出 (extract)    : 固有情報抽出（ToDo/日付/担当/金額/論点）
    - ブラッシュアップ  : 複数資料 + 追加指示で新版文書を生成

ポータル統合:
  app.py から render_document_page() を呼び出す。

ウィジェットキー: すべて doc_ プレフィックス（衝突回避）
セッション保存:   すべて doc_ プレフィックス

セキュリティ:
  - セッション内のみ保持（永続保存なし）
  - RAG非接続 / 解析エンジン非接続
  - 入力本文をログに出さない（mode/文字数/実行時間のみ）
"""

from __future__ import annotations

import datetime
import logging
import os
import time
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from langchain_openai import ChatOpenAI

# PDF テキスト抽出 (PyMuPDF / fitz)
try:
    import fitz  # PyMuPDF
    _HAS_FITZ = True
except ImportError:
    _HAS_FITZ = False

# DOCX テキスト抽出 (python-docx)
try:
    import docx as _docx_mod  # python-docx
    _HAS_DOCX = True
except ImportError:
    _HAS_DOCX = False

# --------------------------------------------------
# ロガー / 定数
# --------------------------------------------------
logger = logging.getLogger("document")
_MASCOT_DIR = Path(__file__).parent / "assets" / "mascots" / "fukuron"
_IMAGE_PRIORITY = [".gif", ".png", ".webp"]

# --------------------------------------------------
# §3  セッション管理  (プレフィックス: doc_)
# --------------------------------------------------
_PFX = "doc_"

_DEFAULTS: Dict[str, Any] = {
    "mode":          "要約",
    "input":         "",
    "output":        "",
    "template":      "議事録",
    "gen_req":       "",
    "file_text":     "",       # アップロードファイルから抽出したテキスト
    "file_name":     "",       # アップロードファイル名
    "file_texts":    [],       # 複数ファイル抽出テキスト
    "file_names":    [],       # 複数ファイル名
    "uploader_key":  0,        # file_uploader リセット用カウンタ
    "warnings":      [],       # 生成時の注意/不足
    "stats":         {},       # 文字数・実行時刻など
    # 校正モード
    "proof_focus":   "誤字脱字",
    "proof_tone":    "です・ます",
    # 変換モード
    "transform_type": "箇条書き→文章",
    "transform_extra": "",
    # 抽出モード
    "extract_target": "ToDo",
    "extract_custom": "",
    # マスコット状態
    "mascot_state": "idle",   # idle/browsing/searching/found/sleep/success
    "last_action_ts": 0.0,     # 最後に状態更新した epoch 秒
    # ショートカットボタン用
    "prompt_input": "",        # テンプレプロンプト挿入先
    "prompt_clear_pending": False,  # 次回再描画時に prompt_input をクリア
    "show_hint": False,        # インラインヒント表示フラグ
    "walltalk_messages": [],   # ブラッシュアップ用の壁打ち履歴
    "walltalk_clear_pending": False,  # 次回再描画時に walltalk 入力をクリア
}


def _k(name: str) -> str:
    return f"{_PFX}{name}"


def _get(name: str):
    return st.session_state.get(_k(name), _DEFAULTS.get(name))


def _set(name: str, value):
    st.session_state[_k(name)] = value


def _init_session():
    for name, default in _DEFAULTS.items():
        k = _k(name)
        if k not in st.session_state:
            st.session_state[k] = default


# --------------------------------------------------
# マスコット表示
# --------------------------------------------------

def _get_mascot_image(state: str = "idle") -> Optional[str]:
    if not _MASCOT_DIR.exists():
        return None
    # typo指定も受け入れる（succcess -> success）
    if state == "succcess":
        state = "success"
    for try_state in [state, "idle"]:
        for ext in _IMAGE_PRIORITY:
            p = _MASCOT_DIR / f"{try_state}{ext}"
            if p.exists():
                return str(p)
    return None


_WORKING_MASCOT_BY_MODE = {
    "要約": "browsing",
    "生成": "browsing",
    "校正": "searching",
    "変換": "found",
    "抽出": "searching",
    "ブラッシュアップ": "browsing",
}


def _resolve_idle_mascot_state() -> str:
    """長時間無操作時は sleep、それ以外は直近状態を返す。"""
    state = str(_get("mascot_state") or "idle")
    last_ts = float(_get("last_action_ts") or 0.0)
    now = time.time()

    # 成功表示は短時間だけ見せ、その後 idle に戻す。
    if state == "success" and last_ts > 0 and (now - last_ts) >= 10:
        state = "idle"
        _set("mascot_state", state)
        _set("last_action_ts", now)
        last_ts = now

    # 長時間待機で sleep を使う（使えない場合は _get_mascot_image が idle にフォールバック）。
    if state in ("idle", "sleep") and last_ts > 0 and (now - last_ts) >= 300:
        state = "sleep"
        _set("mascot_state", state)
    elif state == "sleep" and last_ts > 0 and (now - last_ts) < 300:
        state = "idle"
        _set("mascot_state", state)

    return state


def _set_mascot_state(state: str):
    _set("mascot_state", state)
    _set("last_action_ts", time.time())


# --------------------------------------------------
# ファイルテキスト抽出
# --------------------------------------------------
_UPLOAD_TYPES = ["txt", "md", "csv", "tsv", "pdf", "docx", "xlsx", "xls"]

_ENCODING_CANDIDATES = ["utf-8", "utf-8-sig", "cp932", "shift_jis", "euc-jp", "iso-2022-jp"]


def _decode_bytes(raw: bytes) -> str:
    """複数エンコーディングを試行してテキストを返す。"""
    for enc in _ENCODING_CANDIDATES:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_text_from_file(uploaded_file) -> str:
    """アップロードファイルからテキストを抽出する。

    対応形式: txt, md, csv, tsv, pdf, docx, xlsx, xls
    """
    name: str = uploaded_file.name.lower()
    raw: bytes = uploaded_file.getvalue()

    # --- プレーンテキスト系 ---
    if name.endswith((".txt", ".md", ".csv", ".tsv")):
        return _decode_bytes(raw)

    # --- PDF ---
    if name.endswith(".pdf"):
        if not _HAS_FITZ:
            raise ImportError(
                "PDF読み込みには PyMuPDF が必要です。\n"
                "`pip install PyMuPDF` を実行してください。"
            )
        doc = fitz.open(stream=raw, filetype="pdf")
        pages: List[str] = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n\n".join(pages)

    # --- DOCX ---
    if name.endswith(".docx"):
        if not _HAS_DOCX:
            raise ImportError(
                "Word読み込みには python-docx が必要です。\n"
                "`pip install python-docx` を実行してください。"
            )
        from io import BytesIO
        document = _docx_mod.Document(BytesIO(raw))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

    # --- Excel (xlsx / xls) ---
    if name.endswith((".xlsx", ".xls")):
        from io import BytesIO
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        try:
            sheets = pd.read_excel(BytesIO(raw), sheet_name=None, engine=engine)
        except Exception as e:
            raise ValueError(f"Excel読み込みエラー: {e}")
        parts: List[str] = []
        for sheet_name, df in sheets.items():
            parts.append(f"【シート: {sheet_name}】")
            parts.append(df.to_string(index=False))
        return "\n\n".join(parts)

    raise ValueError(f"未対応のファイル形式です: {uploaded_file.name}")


# --------------------------------------------------
# LLM
# --------------------------------------------------

def _get_llm() -> ChatOpenAI:
    model = os.getenv("RAG_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("RAG_TEMPERATURE", "0.3"))
    return ChatOpenAI(model=model, temperature=temperature)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    llm = _get_llm()
    resp = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ])
    return resp.content


# --------------------------------------------------
# モード定義
# --------------------------------------------------
_MODE_LABELS = ["要約", "生成", "校正", "変換", "抽出", "ブラッシュアップ"]
_MODE_ICONS = {
    "要約": "📋", "生成": "✏️", "校正": "🔍", "変換": "🔄", "抽出": "📌", "ブラッシュアップ": "🧩",
}
_MODE_DESCRIPTIONS = {
    "要約": "会話ログや議事録を、構造化された議事録形式に要約します。",
    "生成": "入力内容をもとに、テンプレートに沿った文書を生成します。",
    "校正": "文章の誤字脱字・文法・読みやすさ・トーンを修正します。",
    "変換": "箇条書き⇔文章変換、敬体⇔常体変換など、形式を変換します。",
    "抽出": "テキストからToDo・日付・担当者・金額・論点などを抽出します。",
    "ブラッシュアップ": "複数文書と追加指示を統合し、新しい1本の文書として再構成します。",
}

_TEMPLATE_LABELS = ["議事録", "メール", "提案書", "報告書", "手順書"]

# 校正: 優先度
_PROOF_FOCUS_OPTIONS = ["誤字脱字", "読みやすさ", "トーン統一"]
# 校正: 口調
_PROOF_TONE_OPTIONS = ["です・ます", "だ・である"]

# 変換: タイプ
_TRANSFORM_TYPE_OPTIONS = [
    "箇条書き→文章",
    "文章→箇条書き",
    "敬体→常体",
    "常体→敬体",
    "短縮（要点のみ）",
    "構造化（見出し付与）",
]

# 抽出: 対象
_EXTRACT_TARGET_OPTIONS = [
    "ToDo",
    "日付",
    "担当/人物",
    "論点",
    "数値",
    "自由（下欄に指定）",
]

# --------------------------------------------------
# ショートカットボタン定義 (SPEC_UX_UNIFIED §3)
# --------------------------------------------------
_DOC_SHORTCUTS = [
    {
        "label": "📝 要約する",
        "mode": "要約",
        "caption": "議事録やメモを決定事項・ToDo付きで短くまとめます",
        "template": "この文章を、概要・決定事項・主な議論・ToDo・次回予定の形式で要約してください",
        "help": [
            "長い議事録も構造化して短くまとめます。",
            "「決定事項だけ」「3行で」のように指定もできます。",
        ],
    },
    {
        "label": "✉️ 文案を作る",
        "mode": "生成",
        "caption": "メール・案内文・提案書などの下書きを作成します → 例：保護者向け案内、お礼メール",
        "template": "この内容をもとに、「保護者向けの案内文」を作成してください（トーン：丁寧）",
        "help": [
            "「」内を用途に書き換えてください。",
            "トーンや宛先を追加するとより自然な文書になります。",
        ],
    },
    {
        "label": "✏️ 校正する",
        "mode": "校正",
        "caption": "誤字脱字・文法・読みやすさをチェックして修正版を出します",
        "template": "この文章の誤字脱字・文法・読みやすさを確認し、修正版と修正ポイントを出してください",
        "help": [
            "誤字脱字だけでなく、文法や読みやすさもチェックします。",
            "「敬語に統一」などの指定も可能です。",
        ],
    },
    {
        "label": "🔄 変換する",
        "mode": "変換",
        "caption": "文章の形式を変換します → 例：箇条書きに、敬語に、短くまとめる",
        "template": "この文章を「箇条書き」に変換してください",
        "help": [
            "「」内を変換先の形式に書き換えてください。",
            "「敬語に」「要点だけ3行で」なども可能です。",
        ],
    },
    {
        "label": "🔎 抽出する",
        "mode": "抽出",
        "caption": "文章からToDo・日付・担当者・数値などを自動で抜き出します",
        "template": "この文章から、ToDo・担当者・期限・重要な数値を抜き出してください",
        "help": [
            "ToDo・日付・担当者・金額など、指定した項目を自動で抜き出します。",
        ],
    },
    {
        "label": "🧩 ブラッシュアップする",
        "mode": "ブラッシュアップ",
        "caption": "複数文書と追加指示を統合し、新しい1本の文書として作り直します",
        "template": "以下の複数資料と追加指示を統合し、矛盾点を整理したうえで新版文書を作成してください",
        "help": [
            "壁打ちで要件を固めたあと、最後に指示文を編集して実行できます。",
            "複数資料の差分や不足点は『要確認』として明記します。",
        ],
    },
]


def _detect_mode_from_prompt(prompt: str) -> str:
    """テンプレプロンプトの内容からモードを自動判定する。"""
    prompt_lower = prompt.lower()
    if "ブラッシュアップ" in prompt or "改稿" in prompt or "統合" in prompt:
        return "ブラッシュアップ"
    if "要約" in prompt or "まとめ" in prompt:
        return "要約"
    if "作成" in prompt or "文案" in prompt or "案内文" in prompt or "メール" in prompt:
        return "生成"
    if "校正" in prompt or "誤字" in prompt or "修正版" in prompt:
        return "校正"
    if "変換" in prompt or "箇条書き" in prompt or "敬語" in prompt:
        return "変換"
    if "抽出" in prompt or "抜き出" in prompt or "ToDo" in prompt_lower:
        return "抽出"
    return "要約"  # デフォルト

# --------------------------------------------------
# §5  プロンプト (全モード共通ルール)
# --------------------------------------------------
_SYSTEM_BASE = (
    "あなたは優秀なビジネス文書アシスタントです。\n"
    "【ルール（厳守）】\n"
    "- 入力にない事実は推測しない。不明は「不明」と記載する。\n"
    "- 数値・固有名詞・日時を推測補完しない。\n"
    "- 断定しない（不明なものを確定扱いしない）。\n"
    "- 日本語で簡潔に。箇条書き中心。冗長禁止。\n"
    "- 事実と提案を混在させる場合は見出しで分ける。\n"
)

# --- §4 要約 ---
_SUMMARY_SYSTEM = (
    _SYSTEM_BASE +
    "\nあなたは議事録要約の専門家です。\n"
    "出力は 600〜900字以内に収めてください。\n"
    "長い入力でも圧縮すること。\n"
)

_SUMMARY_USER = """\
以下のテキストを議事録形式に構造化してください。
必ず以下の5つの見出しをこの順序で出力してください。

■ 概要
■ 決定事項
■ 主な議論
■ ToDo（担当/期限）
■ 次回予定

各見出しの内容について:
- 入力に根拠がない場合は「不明」と記載
- ToDoは（担当 / 期限 / 内容）の順で、判明分だけ埋める
- 「主な議論」は論点ごとの箇条書き

入力テキスト:
{text}"""

# --- §6.2 生成 ---
_GENERATE_SYSTEM = (
    _SYSTEM_BASE +
    "\nあなたは文書作成の専門家です。\n"
    "入力内容を元に、指定テンプレートに沿った文書を作成してください。\n"
    "不明な宛先・日付・数値が必要な場合は「（宛名）」「（日付）」等のプレースホルダを使用。\n"
)

_GENERATE_USER = """\
テンプレート: {template}
追加要件: {requirements}

{hint}

入力テキスト:
{text}

上記テンプレートに沿って文書を作成してください。
入力テキストにない情報は推測せず「不明」またはプレースホルダ（例:（宛名））と記載してください。"""

# テンプレごとの構造ヒント
_TEMPLATE_HINTS: Dict[str, str] = {
    "議事録": (
        "出力は以下の構造にしてください:\n"
        "■ 会議名\n■ 日時\n■ 参加者\n■ 議題\n"
        "■ 議論内容\n■ 決定事項\n■ ToDo（担当/期限）\n■ 次回予定\n"
    ),
    "メール": (
        "出力はビジネスメール形式にしてください:\n"
        "件名 / 宛先 / 本文（挨拶→要件→結び）/ 署名\n"
    ),
    "提案書": (
        "出力は以下の構造にしてください:\n"
        "■ タイトル\n■ 背景・課題\n■ 提案内容\n■ 期待効果\n■ スケジュール\n■ 備考\n"
    ),
    "報告書": (
        "出力は以下の構造にしてください:\n"
        "■ 報告タイトル\n■ 報告日\n■ 概要\n■ 詳細\n■ 結果・実績\n■ 今後の対応\n"
    ),
    "手順書": (
        "出力は以下の構造にしてください:\n"
        "■ 手順書タイトル\n■ 目的\n■ 前提条件\n■ 手順（番号付きステップ）\n■ 注意事項\n■ 問合せ先\n"
    ),
}

# --- §6.3 校正 ---
_PROOFREAD_SYSTEM = (
    _SYSTEM_BASE +
    "\nあなたはプロの校正者です。\n"
    "文章を校正し、修正版本文と修正ポイントの2ブロックに分けて出力します。\n"
    "内容や事実は変更しない。文法・表記・読みやすさのみ修正する。\n"
)

_PROOFREAD_USER = """\
以下の文章を校正してください。

校正の優先度: {focus}
統一する口調: {tone}

必ず以下の2つのブロックに分けて出力してください:

■ 修正版
（校正後の本文全文をここに記載）

■ 修正ポイント
（修正箇所と理由を箇条書きで列挙）

入力テキスト:
{text}"""

# --- §6.4 変換 ---
_TRANSFORM_SYSTEM = (
    _SYSTEM_BASE +
    "\nあなたは文書変換の専門家です。\n"
    "内容は一切変えず、形式・体裁のみを変換してください。\n"
    "情報の追加は禁止。言い換え・形式変更のみ行う。\n"
)

_TRANSFORM_USER = """\
以下の文章を指定された形式に変換してください。

変換タイプ: {transform_type}
追加指示: {extra}

内容は変えないでください。形式・表現のみを変換してください。

入力テキスト:
{text}"""

# --- §6.5 抽出 ---
_EXTRACT_SYSTEM = (
    _SYSTEM_BASE +
    "\nあなたは情報抽出の専門家です。\n"
    "テキストから指定された情報を正確に抽出してください。\n"
    "入力にない情報は推測しない。該当なしの場合は「該当なし」と記載。\n"
    "出力はMarkdown表または箇条書きで整理すること。\n"
)

_EXTRACT_USER = """\
以下のテキストから「{target}」に該当する情報を抽出してください。

{custom_instruction}

出力形式: Markdown表または箇条書きで整理してください。
該当する情報がない場合は「該当なし」と記載してください。

入力テキスト:
{text}"""

# --- ブラッシュアップ ---
_BRUSHUP_SYSTEM = (
    _SYSTEM_BASE +
    "\nあなたは文書改稿の専門家です。\n"
    "複数資料と追加指示を統合し、1本の新版文書を作成してください。\n"
    "資料間に不一致がある場合は、断定せず『要確認』として分離して提示してください。\n"
)

_BRUSHUP_USER = """\
以下の情報を使って、文書をブラッシュアップしてください。

実行指示:
{instruction}

壁打ちメモ（要約）:
{walltalk_summary}

統合対象テキスト:
{text}

必ず以下の3ブロックで出力してください:

■ 新版文書
（最終版として使える本文）

■ 反映した追加情報
（どの情報をどう取り込んだかを箇条書き）

■ 要確認（矛盾・不足）
（資料間で不一致または不足がある点）
"""


# --------------------------------------------------
# §9  入力バリデーション
# --------------------------------------------------

def _validate_input(text: str) -> List[str]:
    """入力テキストのバリデーション。警告リストを返す。

    空の場合は特殊文字列 "__EMPTY__" を含む警告を返す。
    """
    warnings: List[str] = []
    if not text or not text.strip():
        warnings.append("__EMPTY__")
        return warnings
    if len(text.strip()) < 20:
        warnings.append("入力が短いため精度が低下する可能性があります。")
    return warnings


# --------------------------------------------------
# §9.3  出力後処理
# --------------------------------------------------

def _postprocess_output(text: str, mode: str) -> tuple:
    """出力テキストの軽微な整形と見出しチェック。
    Returns: (cleaned_text, post_warnings)
    """
    import re
    post_warnings: List[str] = []

    def _has_heading(content: str, aliases: List[str]) -> bool:
        """見出しの表記ゆれ（#, ■, 箇条書き, 太字, 括弧補足）を許容して判定する。"""
        for line in content.splitlines():
            s = line.strip()
            if not s:
                continue

            # 先頭の装飾を除去（見出し記号・箇条書き・番号）
            s = re.sub(r"^[#＃\-\*・●■□▪︎▶\s]+", "", s)
            s = re.sub(r"^\d+[\.)、．]\s*", "", s)
            s = s.replace("**", "").strip()

            lower_s = s.lower()
            for alias in aliases:
                if lower_s.startswith(alias.lower()):
                    return True
        return False

    # 連続空行を2行以内に
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    # 要約: 5見出しの存在チェック
    if mode == "要約":
        required_sections = {
            "概要": ["概要", "要約", "サマリー"],
            "決定事項": ["決定事項", "決定内容"],
            "主な議論": ["主な議論", "主な論点", "議論ポイント", "論点"],
            "ToDo": ["ToDo", "TODO", "To-Do", "タスク", "アクション"],
            "次回予定": ["次回予定", "次回", "今後の予定", "次回アクション"],
        }
        for section_name, aliases in required_sections.items():
            if not _has_heading(text, aliases):
                post_warnings.append(f"見出し「{section_name}」が出力に含まれていません。")

    # 校正: 2ブロックの存在チェック
    if mode == "校正":
        if not _has_heading(text, ["修正版"]):
            post_warnings.append("「修正版」ブロックが出力に含まれていません。")
        if not _has_heading(text, ["修正ポイント", "修正点"]):
            post_warnings.append("「修正ポイント」ブロックが出力に含まれていません。")

    # ブラッシュアップ: 3ブロックの存在チェック
    if mode == "ブラッシュアップ":
        if not _has_heading(text, ["新版文書"]):
            post_warnings.append("「新版文書」ブロックが出力に含まれていません。")
        if not _has_heading(text, ["反映した追加情報"]):
            post_warnings.append("「反映した追加情報」ブロックが出力に含まれていません。")
        if not _has_heading(text, ["要確認"]):
            post_warnings.append("「要確認（矛盾・不足）」ブロックが出力に含まれていません。")

    return text, post_warnings


# --------------------------------------------------
# モード実行関数
# --------------------------------------------------

def _run_summary(text: str) -> str:
    return call_llm(_SUMMARY_SYSTEM, _SUMMARY_USER.format(text=text))


def _run_generate(text: str, template: str, requirements: str) -> str:
    hint = _TEMPLATE_HINTS.get(template, "")
    req_display = requirements.strip() if requirements.strip() else "なし"
    user_prompt = _GENERATE_USER.format(
        template=template,
        requirements=req_display,
        hint=hint,
        text=text,
    )
    return call_llm(_GENERATE_SYSTEM, user_prompt)


def _run_proofread(text: str, focus: str, tone: str) -> str:
    user_prompt = _PROOFREAD_USER.format(
        focus=focus,
        tone=tone,
        text=text,
    )
    return call_llm(_PROOFREAD_SYSTEM, user_prompt)


def _run_transform(text: str, transform_type: str, extra: str) -> str:
    extra_display = extra.strip() if extra.strip() else "なし"
    user_prompt = _TRANSFORM_USER.format(
        transform_type=transform_type,
        extra=extra_display,
        text=text,
    )
    return call_llm(_TRANSFORM_SYSTEM, user_prompt)


def _run_extract(text: str, target: str, custom: str) -> str:
    custom_instruction = ""
    if target == "自由（下欄に指定）" and custom.strip():
        custom_instruction = f"追加の抽出指示: {custom.strip()}"
    elif custom.strip():
        custom_instruction = f"追加の抽出指示: {custom.strip()}"

    user_prompt = _EXTRACT_USER.format(
        target=target,
        custom_instruction=custom_instruction,
        text=text,
    )
    return call_llm(_EXTRACT_SYSTEM, user_prompt)


def _walltalk_summary(messages: List[Dict[str, str]], limit: int = 8) -> str:
    """壁打ち履歴を短い要約テキストへ変換する。"""
    if not messages:
        return "（壁打ちメモなし）"
    recent = messages[-limit:]
    lines = []
    for m in recent:
        role = "ユーザー" if m.get("role") == "user" else "AI"
        content = str(m.get("content", "")).strip()
        if content:
            lines.append(f"- {role}: {content}")
    return "\n".join(lines) if lines else "（壁打ちメモなし）"


def _pick_relevant_snippet(source_text: str, query: str, max_chars: int = 2200) -> str:
    """クエリに関連しそうな行を優先して短い抜粋を作る。"""
    text = (source_text or "").strip()
    if not text:
        return ""

    # 単純なキーワード分割（短語は除外）
    sep_chars = [" ", "\n", "\t", "、", "。", "・", ",", "/", "?", "？"]
    q = query or ""
    for s in sep_chars:
        q = q.replace(s, " ")
    keywords = [w.strip() for w in q.split(" ") if len(w.strip()) >= 2]

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return text[:max_chars]

    scored: List[tuple[int, str]] = []
    for ln in lines:
        score = 0
        for kw in keywords:
            if kw in ln:
                score += 1
        if score > 0:
            scored.append((score, ln))

    if not scored:
        return text[:max_chars]

    scored.sort(key=lambda x: x[0], reverse=True)
    picked = []
    total = 0
    for _, ln in scored:
        if ln in picked:
            continue
        if total + len(ln) + 1 > max_chars:
            break
        picked.append(ln)
        total += len(ln) + 1

    snippet = "\n".join(picked)
    return snippet[:max_chars]


def _run_walltalk_reply(
    user_message: str,
    file_names: List[str],
    history: List[Dict[str, str]] | None = None,
    source_text: str = "",
) -> str:
    """ブラッシュアップ前の壁打ち用に短い応答を返す。"""
    if history is None:
        history = []

    cleaned = " ".join((user_message or "").strip().split())
    if not cleaned:
        cleaned = "資料の要点を整理して新版文書を作成"

    files = ", ".join(file_names) if file_names else "（資料未指定）"
    user_turns = len([m for m in history if m.get("role") == "user"]) + 1

    # 初手かつ資料なしの場合のみ、1回だけ確認質問する
    if user_turns <= 1 and not file_names:
        return (
            "了解です。先に統合対象の資料を1件以上アップロードすると精度が上がります。\n"
            "このまま進めるなら、対象資料名だけ指定してください。\n"
            "『対象資料: 「資料名を入力」 / 目的: 「作りたい文書」 / 必須情報: 「追記したい要点」』"
        )

    snippet = _pick_relevant_snippet(source_text, cleaned)
    history_text = _walltalk_summary(history, limit=4)
    system_prompt = (
        "あなたは文書ブラッシュアップ前の壁打ちアシスタント。\n"
        "不自然な定型文は使わず、会話として自然に返答すること。\n"
        "まず質問への短い回答を返し、その後にStep3へ進むための具体的指示文を1本だけ提示する。\n"
        "回答は最大4行。\n"
        "- 1-2行目: ユーザー質問への回答（資料に基づく。根拠が薄い場合はその旨を明記）\n"
        "- 3行目: 次に編集すべき観点を1つ\n"
        "- 4行目: Step3貼り付け用の指示文を『』で提示\n"
    )
    user_prompt = (
        f"対象資料: {files}\n"
        f"ユーザー発話: {cleaned}\n"
        f"直近の会話:\n{history_text}\n\n"
        f"資料抜粋:\n{snippet if snippet else '（抜粋なし）'}\n"
    )
    return call_llm(system_prompt, user_prompt)


def _build_brushup_prompt_example(file_names: List[str], walltalk_messages: List[Dict[str, str]]) -> str:
    """『反映』ボタン押下時に、編集可能な例文を入力欄へ挿入する。"""
    files = ", ".join(file_names) if file_names else "（添付ファイル名をここに記入）"
    memo = _walltalk_summary(walltalk_messages, limit=6)
    return (
        "次の資料を統合して、新版文書を作成してください。\n"
        f"対象資料: {files}\n"
        "[編集] 目的: 「ここを編集: 何のための新版か」\n"
        "[編集] 必須で追加したい情報: 「ここを編集: 追記したい事実・観点」\n"
        "[編集] 優先したい観点: 「ここを編集: 正確性/分かりやすさ/簡潔さ など」\n"
        "出力形式: 新版文書 / 反映した追加情報 / 要確認（矛盾・不足）\n"
        "\n"
        "壁打ちメモ（参考）:\n"
        f"{memo}"
    )


def _run_brushup(text: str, instruction: str, walltalk_messages: List[Dict[str, str]]) -> str:
    """複数資料 + 追加指示 + 壁打ちメモを統合して新版文書を生成する。"""
    inst = instruction.strip() if instruction.strip() else "（追加指示なし）"
    walltalk = _walltalk_summary(walltalk_messages)
    user_prompt = _BRUSHUP_USER.format(
        instruction=inst,
        walltalk_summary=walltalk,
        text=text,
    )
    return call_llm(_BRUSHUP_SYSTEM, user_prompt)


# --------------------------------------------------
# ダウンロード用ファイル名
# --------------------------------------------------

def _dl_filename(mode: str, template: str = "") -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    parts = ["document", mode]
    if template:
        parts.append(template)
    parts.append(ts)
    return "_".join(parts) + ".md"


# --------------------------------------------------
# §1  サイドバー描画
# --------------------------------------------------

def _render_sidebar():
    """サイドバー: モジュール説明・使い方・セキュリティ注記。"""
    st.sidebar.markdown("---")
    with st.sidebar.expander("💡 使い方", expanded=False):
        st.markdown(
            "1. **モードを選択** — 目的に合ったモードを選びます\n"
            "2. **テキストを入力** — 貼り付けまたはファイル添付\n"
            "3. **「▶ 実行」** — AIが処理します\n"
            "4. **結果をダウンロード** — Markdown形式で保存\n\n"
            "**入力例:**\n"
            "- 要約: 会議のメモや議事録\n"
            "- 生成: 「来週の会議案内を書いて」\n"
            "- 校正: 誤字脱字が気になる文章\n"
            "- 変換: 箇条書きを文章にしたい\n"
            "- 抽出: 「ToDoだけ抜き出して」"
        )
    st.sidebar.markdown(
        "<p style='margin:0.2rem 0 0.2rem 0; color:#111111; font-size:0.95rem; line-height:1.5;'>"
        "🔒 セッション内のみ保持（永続保存なし）<br>"
        "RAG・解析エンジンには接続しません。"
        "</p>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# render_document_page()  — 公開エントリポイント
# --------------------------------------------------

def render_document_page():
    """SPEC_03: 文書作成ちゃん メインページ。"""
    _init_session()
    _render_sidebar()

    # ========== ヘッダー (マスコット + タイトル) ==========
    mascot_col, info_col = st.columns([1, 5])
    with mascot_col:
        mascot_slot = st.empty()

    def _draw_mascot(state: str):
        img = _get_mascot_image(state)
        with mascot_slot.container():
            if img:
                st.image(img, width=110, caption="ふくろん")

    def _black_note(text: str):
        """caption より読みやすい黒字の補足文を表示する。"""
        st.markdown(
            f'<p style="margin:0.15rem 0 0.65rem 0; color:#111111; font-size:0.95rem; line-height:1.45;">{text}</p>',
            unsafe_allow_html=True,
        )

    # ヘッダーは常時の待機状態を見せる（作業中は下部ステータス枠に表示）。
    _header_state = _resolve_idle_mascot_state()
    if _header_state not in ("idle", "sleep"):
        _header_state = "idle"
    _draw_mascot(_header_state)

    with info_col:
        st.markdown("### 📄 文書作成ちゃん")
        st.info("議事録の要約・文書生成・校正・変換・抽出・ブラッシュアップを支援します。")

    st.divider()

    # ========== 入力エリア ==========
    _black_note("💡 ファイルをアップロードしてから、下のボタンを押してください。")
    if _get("mode") == "ブラッシュアップ":
        st.info(
            "🧩 ブラッシュアップモード\n\n"
            "1. 複数資料を投入\n"
            "2. 壁打ちで要件を整理\n"
            "3. 例文を編集して実行"
        )

    # --- ファイルアップロード ---
    uploaded_files = st.file_uploader(
        "📎 ファイルを添付（txt / md / csv / pdf / docx / xlsx）",
        type=_UPLOAD_TYPES,
        key=_k(f"upload_{_get('uploader_key')}"),
        accept_multiple_files=True,
    )

    if uploaded_files:
        current_names = [f.name for f in uploaded_files]
        prev_names = _get("file_names") or []
        # 選択ファイルが変わったときのみ再抽出する
        if current_names != prev_names:
            extracted_texts: List[str] = []
            ok_names: List[str] = []
            for f in uploaded_files:
                try:
                    t = _extract_text_from_file(f)
                    if t.strip():
                        extracted_texts.append(t)
                        ok_names.append(f.name)
                except Exception as e:
                    st.error(f"ファイル読み込みエラー ({f.name}): {e}")

            combined_parts = []
            for name, text in zip(ok_names, extracted_texts):
                combined_parts.append(f"【資料: {name}】\n{text}")

            _set("file_texts", extracted_texts)
            _set("file_names", ok_names)
            _set("file_name", " / ".join(ok_names))
            _set("file_text", "\n\n".join(combined_parts))
            if ok_names:
                try:
                    st.toast(
                        "✅ ファイルを読み込みました。処理の準備が完了しました。",
                        icon="✅",
                    )
                except Exception:
                    pass

        file_text = _get("file_text")
        file_names = _get("file_names") or []
        if file_text:
            char_count = len(file_text)
            st.success(
                f"📄 **{len(file_names)}件** を読み込みました（合計 {char_count:,} 文字）"
            )
            st.caption("読み込みファイル: " + ", ".join(file_names))
            with st.expander("📋 抽出テキストをプレビュー", expanded=False):
                preview = file_text[:3000]
                if len(file_text) > 3000:
                    preview += f"\n\n... (以降 {char_count - 3000:,} 文字省略)"
                st.text(preview)
    else:
        # ファイルが除去された場合にクリア
        if _get("file_name") or (_get("file_names") or []):
            _set("file_text", "")
            _set("file_name", "")
            _set("file_texts", [])
            _set("file_names", [])

    # ========== ショートカットボタン (SPEC_UX_UNIFIED §3) ==========
    # ファイルテキスト有無でボタンの有効/無効を切り替え
    _has_text = bool((_get("file_text") or "").strip())

    if not _has_text:
        _black_note("📝 ファイルを添付すると、下のボタンが使えるようになります。")

    def _set_doc_template(template: str, mode_val: str):
        """ショートカットボタン押下時のコールバック。"""
        _set("prompt_input", template)
        _set("show_hint", True)
        _set("mode", mode_val)
        try:
            st.toast("📝 テンプレートを入力欄にセットしました！", icon="📝")
        except Exception:
            pass

    # 上段2つ
    sc_col1, sc_col2 = st.columns(2)
    sc = _DOC_SHORTCUTS[0]
    with sc_col1:
        st.button(
            sc["label"],
            key=_k("sc_0"),
            help="\n".join(sc["help"]),
            on_click=_set_doc_template,
            args=(sc["template"], sc["mode"]),
            use_container_width=True,
            disabled=not _has_text,
        )
        _black_note(sc["caption"])
    sc = _DOC_SHORTCUTS[1]
    with sc_col2:
        st.button(
            sc["label"],
            key=_k("sc_1"),
            help="\n".join(sc["help"]),
            on_click=_set_doc_template,
            args=(sc["template"], sc["mode"]),
            use_container_width=True,
            disabled=not _has_text,
        )
        _black_note(sc["caption"])

    # 中段2つ
    sc_col3, sc_col4 = st.columns(2)
    sc = _DOC_SHORTCUTS[2]
    with sc_col3:
        st.button(
            sc["label"],
            key=_k("sc_2"),
            help="\n".join(sc["help"]),
            on_click=_set_doc_template,
            args=(sc["template"], sc["mode"]),
            use_container_width=True,
            disabled=not _has_text,
        )
        _black_note(sc["caption"])
    sc = _DOC_SHORTCUTS[3]
    with sc_col4:
        st.button(
            sc["label"],
            key=_k("sc_3"),
            help="\n".join(sc["help"]),
            on_click=_set_doc_template,
            args=(sc["template"], sc["mode"]),
            use_container_width=True,
            disabled=not _has_text,
        )
        _black_note(sc["caption"])

    # 下段2つ（抽出 / ブラッシュアップ）
    sc_col5, sc_col6 = st.columns(2)
    sc = _DOC_SHORTCUTS[4]
    with sc_col5:
        st.button(
            sc["label"],
            key=_k("sc_4"),
            help="\n".join(sc["help"]),
            on_click=_set_doc_template,
            args=(sc["template"], sc["mode"]),
            use_container_width=True,
            disabled=not _has_text,
        )
        _black_note(sc["caption"])
    sc = _DOC_SHORTCUTS[5]
    with sc_col6:
        st.button(
            sc["label"],
            key=_k("sc_5"),
            help="\n".join(sc["help"]),
            on_click=_set_doc_template,
            args=(sc["template"], sc["mode"]),
            use_container_width=True,
            disabled=not _has_text,
        )
        _black_note(sc["caption"])

    # --- ブラッシュアップ用の短い壁打ちチャット（専用スペース） ---
    mode = _get("mode")
    if mode == "ブラッシュアップ":
        st.markdown("#### 🧩 ブラッシュアップ専用スペース")
        st.caption("複数資料の統合に必要な要件を、短い対話で整理してから最終指示を編集します。")
        st.markdown(
            """
            <style>
            .walltalk-msg { margin: 0.15rem 0; padding: 0.35rem 0.5rem; border-radius: 0.4rem; line-height: 1.35; }
            .walltalk-user { background: #f5f8ff; border-left: 3px solid #5b8def; }
            .walltalk-ai { background: #f7f7f7; border-left: 3px solid #8d8d8d; }
            .walltalk-role { font-weight: 600; margin-right: 0.35rem; }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Step 1. 追加資料の確認")
        if (_get("file_names") or []):
            st.success(f"投入済み資料: {len(_get('file_names'))}件")
            st.caption(" / ".join(_get("file_names")))
        else:
            st.warning("資料が未投入です。上の添付欄で2〜3件以上の資料を投入してください。")

        st.markdown("##### Step 2. 壁打ち（短い対話）")
        st.caption("画面内で入力・送信できます（下部固定のチャット欄は使いません）。")

        messages = _get("walltalk_messages") or []
        with st.container():
            if messages:
                for m in messages[-12:]:
                    role = "あなた" if m.get("role") == "user" else "AI"
                    cls = "walltalk-user" if m.get("role") == "user" else "walltalk-ai"
                    body = str(m.get("content", "")).replace("\n", "<br>")
                    st.markdown(
                        f'<div class="walltalk-msg {cls}"><span class="walltalk-role">{role}:</span>{body}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("まだ壁打ち履歴はありません。1行で要件を投げるとAIが整理を返します。")

        # widget 描画前にクリア要求を反映（Streamlit の同一実行更新エラー回避）
        if _get("walltalk_clear_pending"):
            _set("walltalk_inline_input", "")
            _set("walltalk_clear_pending", False)

        walltalk_input = st.text_area(
            "壁打ち入力",
            key=_k("walltalk_inline_input"),
            height=70,
            placeholder="例: 受け手は新入社員。専門用語は減らし、実施期限と担当を明記したい",
        )
        walltalk_cols = st.columns([1, 1, 3])
        with walltalk_cols[0]:
            ask_walltalk = st.button("💬 送信", key=_k("walltalk_send"), use_container_width=True)
        with walltalk_cols[1]:
            clear_walltalk = st.button("🧹 履歴クリア", key=_k("walltalk_clear"), use_container_width=True)

        if clear_walltalk:
            _set("walltalk_messages", [])
            _set("walltalk_clear_pending", True)
            st.rerun()

        if ask_walltalk and walltalk_input and walltalk_input.strip():
            user_msg = walltalk_input.strip()
            messages.append({"role": "user", "content": user_msg})
            try:
                reply = _run_walltalk_reply(
                    user_msg,
                    _get("file_names") or [],
                    history=messages,
                    source_text=_get("file_text") or "",
                )
            except Exception as e:
                reply = f"壁打ち応答の生成でエラーが発生しました: {e}"
            messages.append({"role": "assistant", "content": reply})
            _set("walltalk_messages", messages)
            _set("walltalk_clear_pending", True)
            st.rerun()

        st.markdown("##### Step 3. 最終指示の下書きを作る")
        if st.button(
            "この内容をブラッシュアップ指示に反映（例文を入力）",
            key=_k("reflect_brushup_prompt"),
            use_container_width=True,
            disabled=not bool(messages),
            help="実行はしません。編集可能な例文を『AIへの指示』欄に挿入します。",
        ):
            example = _build_brushup_prompt_example(_get("file_names") or [], messages)
            _set("prompt_input", example)
            _set("show_hint", True)
            st.rerun()

    # --- インラインヒント ---
    if _get("show_hint"):
        if _get("mode") == "ブラッシュアップ":
            st.info('💡 [編集] 行の「ここを編集: ...」だけ書き換えて送信してください（他はそのままでOK）')
        else:
            st.info('💡「  」内を聞きたいことに書き換えて送信 ― そのままでもOK')

    # --- テンプレプロンプト表示 + 編集 + 送信 ---
    # 同一実行で widget キーを更新すると例外になるため、
    # 入力欄の描画前にクリア要求を反映する。
    if _get("prompt_clear_pending"):
        _set("prompt_input", "")
        _set("prompt_clear_pending", False)

    mode = _get("mode")

    with st.form(key=_k("exec_form"), clear_on_submit=False):
        prompt_text = st.text_area(
            "AIへの指示（編集可能）",
            height=220 if mode == "ブラッシュアップ" else 80,
            placeholder=(
                "例文を挿入後、目的・必須情報・文体を編集してから実行してください"
                if mode == "ブラッシュアップ"
                else "ボタンを押すと自動で指示文が入ります。そのまま送信でも、書き換えてからでもOK"
            ),
            key=_k("prompt_input"),
        )
        form_cols = st.columns([1, 1, 3])
        with form_cols[0]:
            run_clicked = st.form_submit_button(
                "▶ 実行", use_container_width=True,
            )
        with form_cols[1]:
            clear_clicked = st.form_submit_button(
                "🗑 クリア", use_container_width=True,
            )

    # テンプレプロンプトからモードを自動判定（ユーザーが編集した場合も対応）
    if run_clicked and prompt_text and prompt_text.strip():
        current_mode = _get("mode")
        if current_mode == "ブラッシュアップ":
            mode = "ブラッシュアップ"
        else:
            mode = _detect_mode_from_prompt(prompt_text)
        _set("mode", mode)

    # モード固有のデフォルト値（プロンプトから自動判定するため UI オプションは削除）
    template = ""
    gen_req = ""
    proof_focus = "誤字脱字"
    proof_tone = "です・ます"
    transform_type = "箇条書き→文章"
    transform_extra = ""
    extract_target = "ToDo"
    extract_custom = ""

    # ========== 実行ステータス表示（作業中マスコット） ==========
    # 検索/解析ピラー同様、実際の作業位置に近い場所へ表示する。
    activity_slot = st.empty()

    def _draw_activity_mascot(state: str, message: str = ""):
        img = _get_mascot_image(state)
        with activity_slot.container():
            cols = st.columns([1, 5])
            with cols[0]:
                if img:
                    st.image(img, width=100)
            with cols[1]:
                if message:
                    st.info(message)

    def _clear_activity_mascot():
        activity_slot.empty()

    def _show_start_popup(selected_mode: str):
        """実行開始時のポップアップ通知（解析さん相当）。"""
        start_labels = {
            "要約": "要約",
            "生成": "生成",
            "校正": "校正",
            "変換": "変換",
            "抽出": "抽出",
            "ブラッシュアップ": "ブラッシュアップ",
        }
        label = start_labels.get(selected_mode, selected_mode)
        msg = f"{label}を開始しました"
        try:
            st.toast(msg, icon="🚀")
        except Exception:
            # 古いStreamlit環境では toast が無い場合があるためフォールバック。
            st.info(f"🚀 {msg}")

    _current_state = str(_get("mascot_state") or "idle")
    if _current_state == "success":
        _draw_activity_mascot("success", "✅ 文書作成が完了しました。")

    # --- クリア ---
    if clear_clicked:
        for name in _DEFAULTS:
            _set(name, _DEFAULTS[name])
        _set("prompt_clear_pending", True)
        _set("show_hint", False)
        _set_mascot_state("idle")
        _clear_activity_mascot()
        # file_uploader もリセット (キーを変更して再描画)
        _set("uploader_key", _get("uploader_key") + 1)
        st.rerun()

    # --- 実行 ---
    if run_clicked:
        # ヒント・テンプレをクリア
        _set("prompt_clear_pending", True)
        _set("show_hint", False)

        # 入力ファイルから抽出したテキストを処理対象にする
        file_text = _get("file_text") or ""
        combined_text = file_text.strip()

        # §9.1 バリデーション
        input_warnings = _validate_input(combined_text)
        if "__EMPTY__" in input_warnings:
            st.warning("⚠️ ファイルを添付するか、テキストを入力してから実行してください。")
        else:
            # 入力短い警告は表示するが続行
            for w in input_warnings:
                st.warning(f"⚠️ {w}")

            _show_start_popup(mode)

            _spinner_labels = {
                "要約": "要約を生成中…",
                "生成": f"「{template}」を生成中…",
                "校正": "校正中…",
                "変換": f"「{transform_type}」に変換中…",
                "抽出": f"「{extract_target}」を抽出中…",
                "ブラッシュアップ": "複数資料を統合して新版文書を作成中…",
            }
            spinner_msg = _spinner_labels.get(mode, "処理中…")
            working_state = _WORKING_MASCOT_BY_MODE.get(mode, "searching")
            _set_mascot_state(working_state)
            _draw_activity_mascot(working_state, f"⏳ {spinner_msg}")

            start_time = time.time()
            with st.spinner(spinner_msg):
                try:
                    if mode == "要約":
                        result = _run_summary(combined_text)
                    elif mode == "生成":
                        result = _run_generate(combined_text, template, gen_req)
                    elif mode == "校正":
                        result = _run_proofread(combined_text, proof_focus, proof_tone)
                    elif mode == "変換":
                        result = _run_transform(combined_text, transform_type, transform_extra)
                    elif mode == "抽出":
                        result = _run_extract(combined_text, extract_target, extract_custom)
                    elif mode == "ブラッシュアップ":
                        result = _run_brushup(
                            combined_text,
                            instruction=prompt_text or "",
                            walltalk_messages=_get("walltalk_messages") or [],
                        )
                    else:
                        result = ""

                    # §9.3 出力後処理
                    result, post_warnings = _postprocess_output(result, mode)
                    all_warnings = input_warnings + post_warnings

                    elapsed = time.time() - start_time
                    stats = {
                        "input_chars": len(combined_text),
                        "output_chars": len(result),
                        "elapsed_sec": round(elapsed, 1),
                        "last_run": datetime.datetime.now().isoformat(),
                    }

                    _set("output", result)
                    _set("warnings", all_warnings)
                    _set("stats", stats)
                    _set_mascot_state("success")
                    _draw_activity_mascot("success", "✅ 文書作成が完了しました。")
                    try:
                        st.toast("🎉 文書作成が完了しました！", icon="🎉")
                    except Exception:
                        pass

                    # §8.2 ログ（入力本文は出さない）
                    logger.info(
                        "document: mode=%s input_chars=%d output_chars=%d elapsed=%.1fs",
                        mode, stats["input_chars"], stats["output_chars"], elapsed,
                    )

                except Exception as e:
                    logger.exception("文書生成エラー: mode=%s", mode)
                    st.error(f"エラーが発生しました: {e}\n\n再実行してください。")
                    _set("warnings", ["処理中にエラーが発生しました。再実行してください。"])
                    _set_mascot_state("idle")
                    _clear_activity_mascot()
                    # §9.2 出力は保持（上書きしない）

    # ========== 出力表示 ==========
    output = _get("output")
    if output:
        st.divider()
        st.markdown(f"#### {_MODE_ICONS.get(mode, '📝')} 結果")
        st.markdown(output)

        # 警告表示
        warnings = _get("warnings") or []
        for w in warnings:
            if w != "__EMPTY__":
                st.warning(f"⚠️ {w}")

        # 統計情報
        stats = _get("stats") or {}
        if stats:
            stat_cols = st.columns(3)
            stat_cols[0].metric("入力文字数", f"{stats.get('input_chars', 0):,}")
            stat_cols[1].metric("出力文字数", f"{stats.get('output_chars', 0):,}")
            stat_cols[2].metric("処理時間", f"{stats.get('elapsed_sec', 0)}秒")

        # ダウンロードボタン
        fname = _dl_filename(mode, template)
        st.download_button(
            label="📥 Markdown でダウンロード",
            data=output,
            file_name=fname,
            mime="text/markdown",
            key=_k("download"),
        )


# ===========================================================================
# §TEST  文書モジュール ユニットテスト
# ===========================================================================

def _run_document_tests() -> None:
    """文書作成ちゃんのユニットテストを実行する。"""
    _PASS = "✅ PASS"
    _FAIL = "❌ FAIL"
    results: List[str] = []

    def _check(name: str, condition: bool, detail: str = "") -> None:
        status = _PASS if condition else _FAIL
        msg = f"{status}  {name}"
        if detail:
            msg += f"  ({detail})"
        results.append(msg)
        if not condition:
            print(msg)

    # ---- テスト D-01: セッション初期値 ----
    test_defaults = {
        "mode": "要約", "input": "", "output": "",
        "template": "議事録", "gen_req": "",
        "file_text": "", "file_name": "", "uploader_key": 0,
        "file_texts": [], "file_names": [],
        "warnings": [], "stats": {},
        "proof_focus": "誤字脱字", "proof_tone": "です・ます",
        "transform_type": "箇条書き→文章", "transform_extra": "",
        "extract_target": "ToDo", "extract_custom": "",
        "walltalk_messages": [],
    }
    for name, expected in test_defaults.items():
        actual = _DEFAULTS.get(name)
        _check(f"D-01-{name}: デフォルト値",
               actual == expected,
               f"expected={expected!r}, actual={actual!r}")

    # ---- テスト D-02: キープレフィックス ----
    _check("D-02: プレフィックスが doc_",
           _k("mode") == "doc_mode",
           f"_k('mode')={_k('mode')}")

    # ---- テスト D-03: モード定義 ----
    expected_modes = ["要約", "生成", "校正", "変換", "抽出", "ブラッシュアップ"]
    _check("D-03: 6モードが定義されている",
           _MODE_LABELS == expected_modes,
           f"modes={_MODE_LABELS}")

    # ---- テスト D-04: テンプレート定義 ----
    expected_templates = ["議事録", "メール", "提案書", "報告書", "手順書"]
    _check("D-04: 5テンプレートが定義されている",
           _TEMPLATE_LABELS == expected_templates,
           f"templates={_TEMPLATE_LABELS}")

    # ---- テスト D-05: テンプレートヒント ----
    for t in _TEMPLATE_LABELS:
        _check(f"D-05-{t}: テンプレートヒントが存在",
               t in _TEMPLATE_HINTS,
               f"keys={list(_TEMPLATE_HINTS.keys())}")

    # ---- テスト D-06: 入力バリデーション — 空入力 ----
    w_empty = _validate_input("")
    _check("D-06a: 空入力 → __EMPTY__",
           "__EMPTY__" in w_empty,
           f"warnings={w_empty}")
    w_none = _validate_input("   ")
    _check("D-06b: 空白のみ → __EMPTY__",
           "__EMPTY__" in w_none,
           f"warnings={w_none}")

    # ---- テスト D-07: 入力バリデーション — 短い入力 ----
    w_short = _validate_input("短い")
    _check("D-07: 短い入力 → 警告あり",
           any("精度" in w for w in w_short),
           f"warnings={w_short}")

    # ---- テスト D-08: 入力バリデーション — 正常入力 ----
    w_ok = _validate_input("これは十分に長い入力テキストです。テストのための文章。")
    _check("D-08: 正常入力 → 警告なし",
           len(w_ok) == 0,
           f"warnings={w_ok}")

    # ---- テスト D-09: 出力後処理 — 連続空行圧縮 ----
    text_with_blanks = "行1\n\n\n\n\n\n行2"
    cleaned, _ = _postprocess_output(text_with_blanks, "生成")
    n_newlines = cleaned.count("\n")
    _check("D-09: 連続空行が3行以内に圧縮",
           n_newlines <= 3,
           f"newlines={n_newlines}, cleaned={cleaned!r}")

    # ---- テスト D-10: 出力後処理 — 要約見出しチェック ----
    good_summary = (
        "■ 概要\nテスト\n■ 決定事項\nテスト\n■ 主な議論\nテスト\n"
        "■ ToDo（担当/期限）\nテスト\n■ 次回予定\nテスト\n"
    )
    _, pw_good = _postprocess_output(good_summary, "要約")
    _check("D-10a: 要約5見出し全部あり → 警告なし",
           len(pw_good) == 0,
           f"warnings={pw_good}")

    bad_summary = "■ 概要\nテスト\n■ 決定事項\nテスト\n"
    _, pw_bad = _postprocess_output(bad_summary, "要約")
    _check("D-10b: 要約見出し欠落 → 警告あり",
           len(pw_bad) > 0,
           f"warnings={pw_bad}")

    # ---- テスト D-11: 出力後処理 — 校正ブロックチェック ----
    good_proof = "■ 修正版\n修正済みテキスト\n\n■ 修正ポイント\n- 修正1\n"
    _, pw_proof = _postprocess_output(good_proof, "校正")
    _check("D-11a: 校正2ブロックあり → 警告なし",
           len(pw_proof) == 0,
           f"warnings={pw_proof}")

    bad_proof = "修正しました。\n"
    _, pw_proof_bad = _postprocess_output(bad_proof, "校正")
    _check("D-11b: 校正ブロック欠落 → 警告あり",
           len(pw_proof_bad) >= 2,
           f"warnings={pw_proof_bad}")

    # ---- テスト D-12: ダウンロードファイル名 ----
    fn = _dl_filename("要約", "")
    _check("D-12a: ファイル名がdocument_で始まる",
           fn.startswith("document_"),
           f"fn={fn}")
    _check("D-12b: ファイル名が.mdで終わる",
           fn.endswith(".md"),
           f"fn={fn}")
    fn2 = _dl_filename("生成", "メール")
    _check("D-12c: テンプレート名がファイル名に含まれる",
           "メール" in fn2,
           f"fn2={fn2}")

    # ---- テスト D-13: プロンプトテンプレート ----
    _check("D-13a: SUMMARY_USER に5見出し含む",
           all(h in _SUMMARY_USER for h in ["■ 概要", "■ 決定事項", "■ 主な議論", "■ ToDo", "■ 次回予定"]),
           "")

    _check("D-13b: PROOFREAD_USER に2ブロック指定",
           "■ 修正版" in _PROOFREAD_USER and "■ 修正ポイント" in _PROOFREAD_USER,
           "")

    _check("D-13c: EXTRACT_USER に該当なし指示",
           "該当なし" in _EXTRACT_USER,
           "")

    _check("D-13d: BRUSHUP_USER に3ブロック指定",
           all(h in _BRUSHUP_USER for h in ["■ 新版文書", "■ 反映した追加情報", "■ 要確認"]),
           "")

    # ---- テスト D-14: モードアイコン・説明 ----
    for m in _MODE_LABELS:
        _check(f"D-14a-{m}: アイコン定義",
               m in _MODE_ICONS,
               f"keys={list(_MODE_ICONS.keys())}")
        _check(f"D-14b-{m}: 説明定義",
               m in _MODE_DESCRIPTIONS,
               f"keys={list(_MODE_DESCRIPTIONS.keys())}")

    # ---- テスト D-15: 校正オプション ----
    _check("D-15a: 校正優先度オプション",
           len(_PROOF_FOCUS_OPTIONS) == 3,
           f"options={_PROOF_FOCUS_OPTIONS}")
    _check("D-15b: 校正口調オプション",
           len(_PROOF_TONE_OPTIONS) == 2,
           f"options={_PROOF_TONE_OPTIONS}")

    # ---- テスト D-16: 変換オプション ----
    _check("D-16: 変換タイプ6種類",
           len(_TRANSFORM_TYPE_OPTIONS) == 6,
           f"options={_TRANSFORM_TYPE_OPTIONS}")

    # ---- テスト D-17: 抽出オプション ----
    _check("D-17a: 抽出対象6種類",
           len(_EXTRACT_TARGET_OPTIONS) == 6,
           f"options={_EXTRACT_TARGET_OPTIONS}")
    _check("D-17b: 自由抽出オプションあり",
           any("自由" in t for t in _EXTRACT_TARGET_OPTIONS),
           f"options={_EXTRACT_TARGET_OPTIONS}")

    # ---- テスト D-18: LLMシステムプロンプト共通ルール ----
    for prompt_name, prompt_text in [
        ("SUMMARY", _SUMMARY_SYSTEM),
        ("GENERATE", _GENERATE_SYSTEM),
        ("PROOFREAD", _PROOFREAD_SYSTEM),
        ("TRANSFORM", _TRANSFORM_SYSTEM),
        ("EXTRACT", _EXTRACT_SYSTEM),
        ("BRUSHUP", _BRUSHUP_SYSTEM),
    ]:
        _check(f"D-18-{prompt_name}: 推測禁止ルール含む",
               "推測しない" in prompt_text or "推測しない" in _SYSTEM_BASE,
               f"prompt[:100]={prompt_text[:100]}")

    # ---- テスト D-19: エンコーディング候補 ----
    _check("D-19: UTF-8が最初の候補",
           _ENCODING_CANDIDATES[0] == "utf-8",
           f"candidates={_ENCODING_CANDIDATES}")

    # ---- テスト D-20: _decode_bytes ----
    test_bytes = "テスト文字列".encode("utf-8")
    decoded = _decode_bytes(test_bytes)
    _check("D-20: UTF-8デコード成功",
           decoded == "テスト文字列",
           f"decoded={decoded!r}")

    # ---- テスト D-21: 他ピラーとの分離 ----
    import importlib
    doc_source = importlib.util.find_spec("document")
    if doc_source and doc_source.origin:
        with open(doc_source.origin, "r", encoding="utf-8") as f:
            source_lines = f.readlines()
        # テスト関数自体を除外して実コードのみチェック
        in_test_func = False
        code_lines: List[str] = []
        for line in source_lines:
            if "def _run_document_tests" in line:
                in_test_func = True
            if not in_test_func:
                code_lines.append(line)
        prod_code = "".join(code_lines)
        _rag = "rag" + "_core"
        _ana = "analy" + "sis"
        _check("D-21a: rag_core を import していない",
               f"from {_rag}" not in prod_code and f"import {_rag}" not in prod_code,
               "")
        _check("D-21b: analysis を import していない",
               f"from {_ana}" not in prod_code and f"import {_ana}" not in prod_code,
               "")
        _check("D-21c: セッションキーが doc_ プレフィックス",
               'doc_' in _PFX,
               f"_PFX={_PFX}")
    else:
        _check("D-21: モジュールソースの検査", False, "spec not found")

    # ---- テスト D-22: ファイル対応形式 ----
    expected_types = ["txt", "md", "csv", "tsv", "pdf", "docx", "xlsx", "xls"]
    _check("D-22: 対応ファイル形式",
           _UPLOAD_TYPES == expected_types,
           f"types={_UPLOAD_TYPES}")

    # ---- 結果表示 ----
    print("\n=== _run_document_tests 結果 ===")
    for r in results:
        print(r)
    failed = [r for r in results if r.startswith("❌")]
    if failed:
        print(f"\n⚠️  {len(failed)} 件失敗")
    else:
        print(f"\n🎉 全 {len(results)} 件パス")
