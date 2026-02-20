"""
document.py
===========
SPEC_03「文書作成ちゃん」モジュール。
議事録要約 + テンプレ付き文書生成を提供する。

ポータル統合:
  app.py から render_document_page() を呼び出す。

ウィジェットキー: すべて doc_ プレフィックス（衝突回避）
セッション保存:   すべて doc_ プレフィックス
"""

from __future__ import annotations

import datetime
import logging
import os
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
# セッション管理  (プレフィックス: doc_)
# --------------------------------------------------
_PFX = "doc_"

_DEFAULTS: Dict[str, Any] = {
    "mode":     "要約",
    "input":    "",
    "output":   "",
    "template": "議事録",
    "gen_req":  "",
    "file_text":     "",      # アップロードファイルから抽出したテキスト
    "file_name":     "",      # アップロードファイル名
    "uploader_key":  0,       # file_uploader リセット用カウンタ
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
    for try_state in [state, "idle"]:
        for ext in _IMAGE_PRIORITY:
            p = _MASCOT_DIR / f"{try_state}{ext}"
            if p.exists():
                return str(p)
    return None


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
_MODE_LABELS = ["要約", "生成", "校正", "変換", "抽出"]
_IMPLEMENTED = {"要約", "生成"}

_TEMPLATE_LABELS = ["議事録", "メール", "提案書", "報告書", "手順書"]

# --------------------------------------------------
# プロンプト
# --------------------------------------------------
_SYSTEM = (
    "あなたは優秀なビジネス文書アシスタントです。\n"
    "入力にない事実は推測しない。不明は「不明」と記載。\n"
    "日本語で簡潔に。"
)

_SUMMARY_USER = """\
以下を議事録として整理してください。

■ 概要
■ 決定事項
■ 主な議論
■ ToDo（担当/期限）
■ 次回予定

{text}"""

_GENERATE_USER = """\
テンプレート: {template}
追加要件: {requirements}
入力テキスト:
{text}

上記テンプレートに沿って文書を作成してください。
入力テキストにない情報は推測せず「不明」と記載してください。"""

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

# --------------------------------------------------
# モード実行
# --------------------------------------------------

def _run_summary(text: str) -> str:
    return call_llm(_SYSTEM, _SUMMARY_USER.format(text=text))


def _run_generate(text: str, template: str, requirements: str) -> str:
    hint = _TEMPLATE_HINTS.get(template, "")
    system = _SYSTEM + ("\n\n" + hint if hint else "")
    req_display = requirements.strip() if requirements.strip() else "なし"
    user_prompt = _GENERATE_USER.format(
        template=template,
        requirements=req_display,
        text=text,
    )
    return call_llm(system, user_prompt)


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
# render_document_page()  — 公開エントリポイント
# --------------------------------------------------

def render_document_page():
    """SPEC_03: 文書作成ちゃん メインページ。"""
    _init_session()

    # ========== ヘッダー (マスコット + タイトル) ==========
    mascot_col, info_col = st.columns([1, 5])
    with mascot_col:
        img = _get_mascot_image("idle")
        if img:
            st.image(img, width=110, caption="ふくろん")
    with info_col:
        st.markdown("### 📄 文書作成ちゃん")
        st.caption("議事録の要約・ビジネス文書の生成など、文書作成を支援します。")

    st.divider()

    # ========== モード選択 ==========
    mode = st.selectbox(
        "📌 モード選択",
        _MODE_LABELS,
        index=_MODE_LABELS.index(_get("mode")),
        key=_k("mode"),
    )

    # --- 未実装ガード ---
    if mode not in _IMPLEMENTED:
        st.info(f"🚧 「{mode}」モードは準備中です。今後のアップデートをお待ちください。")
        return

    # ========== 入力エリア ==========
    st.caption(
        "💡 ファイルをアップロード、またはテキストを貼り付けて「▶ 実行」を押してください。"
    )

    # --- ファイルアップロード ---
    uploaded = st.file_uploader(
        "📎 ファイルを添付（txt / md / csv / pdf / docx / xlsx）",
        type=_UPLOAD_TYPES,
        key=_k(f"upload_{_get('uploader_key')}"),
    )

    if uploaded is not None:
        # 新しいファイルが選択されたら抽出
        if uploaded.name != _get("file_name"):
            try:
                extracted = _extract_text_from_file(uploaded)
                _set("file_text", extracted)
                _set("file_name", uploaded.name)
            except Exception as e:
                st.error(f"ファイル読み込みエラー: {e}")
                _set("file_text", "")
                _set("file_name", "")

        file_text = _get("file_text")
        if file_text:
            char_count = len(file_text)
            st.success(
                f"📄 **{_get('file_name')}** を読み込みました（{char_count:,} 文字）"
            )
            with st.expander("📋 抽出テキストをプレビュー", expanded=False):
                preview = file_text[:3000]
                if len(file_text) > 3000:
                    preview += f"\n\n... (以降 {char_count - 3000:,} 文字省略)"
                st.text(preview)
    else:
        # ファイルが除去された場合にクリア
        if _get("file_name"):
            _set("file_text", "")
            _set("file_name", "")

    # --- テキスト直接入力 ---
    text = st.text_area(
        "入力テキスト（直接貼り付け / ファイルと併用可）",
        height=320,
        placeholder="ここに議事録 / 文章 / メモを貼り付けてください。ファイル添付との併用もOK",
        key=_k("input"),
    )

    # ========== 生成モード固有 UI ==========
    template = ""
    gen_req = ""
    if mode == "生成":
        st.markdown("##### テンプレート選択")
        t_col, r_col = st.columns([1, 2])
        with t_col:
            template = st.selectbox(
                "テンプレート",
                _TEMPLATE_LABELS,
                key=_k("template"),
            )
        with r_col:
            gen_req = st.text_area(
                "追加要件（任意: 宛先/トーン/前提など）",
                height=80,
                placeholder="例: 宛先は山田部長、丁寧語で",
                key=_k("gen_req"),
            )

    # ========== ボタン ==========
    btn_col, clear_col, _ = st.columns([1, 1, 3])
    with btn_col:
        run_clicked = st.button(
            "▶ 実行", type="primary", use_container_width=True, key=_k("run"),
        )
    with clear_col:
        clear_clicked = st.button(
            "🗑 クリア", use_container_width=True, key=_k("clear"),
        )

    # --- クリア ---
    if clear_clicked:
        for name in _DEFAULTS:
            _set(name, _DEFAULTS[name])
        # file_uploader もリセット (キーを変更して再描画)
        _set("uploader_key", _get("uploader_key") + 1)
        st.rerun()

    # --- 実行 ---
    if run_clicked:
        # ファイルテキスト + テキストエリアを結合
        file_text = _get("file_text") or ""
        input_parts = []
        if file_text.strip():
            input_parts.append(file_text.strip())
        if text and text.strip():
            input_parts.append(text.strip())
        combined_text = "\n\n".join(input_parts)

        if not combined_text:
            st.warning("⚠️ ファイルを添付するか、テキストを入力してから実行してください。")
        else:
            spinner_msg = (
                "要約を生成中…" if mode == "要約"
                else f"「{template}」を生成中…"
            )
            with st.spinner(spinner_msg):
                try:
                    if mode == "要約":
                        result = _run_summary(combined_text)
                    elif mode == "生成":
                        result = _run_generate(combined_text, template, gen_req)
                    else:
                        result = ""
                    _set("output", result)
                except Exception as e:
                    logger.exception("文書生成エラー")
                    st.error(f"エラーが発生しました: {e}")
                    _set("output", "")

    # ========== 出力 ==========
    output = _get("output")
    if output:
        st.divider()
        st.markdown("#### 📝 結果")
        st.markdown(output)

        # ダウンロードボタン
        fname = _dl_filename(mode, template)
        st.download_button(
            label="📥 Markdown でダウンロード",
            data=output,
            file_name=fname,
            mime="text/markdown",
            key=_k("download"),
        )
