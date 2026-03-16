"""
app.py
======
Streamlit UI 層（薄いクライアント）。
API を叩くだけ。マスコット表示・進捗ステップ表示を担当。
SPEC §2, §9 に準拠。

UI 基本方針:
  - 自由記述（chat_input）が主体。これを絶対に崩さない。
  - オプション（目的・出力形式等）は expander 内に置き、未選択でも動作する。
  - 画面常時表示は「入力欄・結果」のみ。設定は隠す。
  サイドバー : ピラー選択（3本柱 + 管理）のみ
  メイン    : ピラーごとにタブ切替（スマホ対応として selectbox も提供）
"""

import csv
import io
import os
import re
import time
import logging
from pathlib import Path
from typing import Optional

import requests
import streamlit as st
from analysis import render_analysis_page
from document import render_document_page

# --------------------------------------------------
# モード切替フラグ
# True  : FastAPI サーバー（localhost:8000）経由
# False : rag_core を直接呼び出し（Streamlit Cloud / サーバーレス環境用）
# --------------------------------------------------
USE_LOCAL_API = False  # TrueならFastAPI使用 / Falseなら直接rag_core呼び出し

# --------------------------------------------------
# rag_core 直接呼び出しモジュール
# --------------------------------------------------
from rag_direct import (
    direct_ask,
    direct_ingest,
    direct_reset,
    direct_manifest_status,
    direct_health,
)
from rag_core.config import (
    SEARCH_MODE_ALL,
    SEARCH_MODE_REGULATION,
    SEARCH_MODE_MINUTES,
    SEARCH_MODE_MANUAL,
)

# --------------------------------------------------
# 設定
# --------------------------------------------------
API_BASE = os.getenv("RAG_API_BASE", "http://127.0.0.1:8000")
APP_NAME = "社内情報特化型AIアプリ"
SS = "rag_"  # session_state 接頭辞（SPEC §10.6）

MASCOTS_DIR = Path(__file__).parent / "assets" / "mascots"

MASCOT_ROLES = {
    "kensakkuma": "search",
    "aiai": "analysis",
    "fukuron": "document",
}

IMAGE_PRIORITY = [".gif", ".png", ".webp"]

# 回答モード（後方互換のため維持）
ANSWER_MODE_SEARCH      = "社内文書検索"
ANSWER_MODE_DEEP_SEARCH = "深掘り検索"
ANSWER_MODE_INQUIRY     = "社内問い合わせ"

# ピラー定義
PILLAR_SEARCH   = "🔍 検索"
PILLAR_ANALYSIS = "🤖 解析"
PILLAR_DOCUMENT = "📝 文書作成"
PILLAR_ADMIN    = "⚙️ DB管理"
PILLARS = [PILLAR_SEARCH, PILLAR_DOCUMENT, PILLAR_ANALYSIS, PILLAR_ADMIN]

# 各ピラーのサブメニュー
SUBTASKS = {
    PILLAR_SEARCH:   ["通常検索", "深掘り検索"],  # タブ切替を復元
    PILLAR_ANALYSIS: [],  # SPEC_02: なんでも解析さん — サブタスク不要 (独立モジュール)
    PILLAR_DOCUMENT: [],  # SPEC_03: ショートカットボタン方式に移行
    PILLAR_ADMIN:    [],
}

# --------------------------------------------------
# ショートカットボタン定義 (SPEC_UX_UNIFIED.md)
# --------------------------------------------------
_SEARCH_SHORTCUTS = [
    {
        "label": "📖 規程を調べる",
        "caption": "調べたいことを入力 → 例：出張旅費、有給申請",
        "template": "私の会社の「休暇」制度について、該当する規程の条文と根拠を教えてください",
        "search_mode": SEARCH_MODE_REGULATION,
        "help": [
            "具体的なキーワードを入れるほど正確になります。",
            "「出張旅費 上限 2024年度」のように、年度や条件を足すのもおすすめです。",
        ],
    },
    {
        "label": "📋 議事録を探す",
        "caption": "話題やキーワードで過去の会議を検索 → 例：予算見直し、人事異動",
        "template": "私の会社の「社員教育制度」について、関連する議事録の内容と決定事項を教えてください",
        "search_mode": SEARCH_MODE_MINUTES,
        "help": [
            "会議名が分からなくてもOK。",
            "「予算見直しについて話した会議」のように、話題で検索できます。",
        ],
    },
    {
        "label": "📚 マニュアルを確認",
        "caption": "知りたい手順や操作を入力 → 例：経費精算の出し方、システムのログイン方法",
        "template": "「経費精算の出し方」について、マニュアルの該当箇所を教えてください",
        "search_mode": SEARCH_MODE_MANUAL,
        "help": [
            "操作手順や業務フローを調べたいときに。",
            "「経費精算」「出張申請」などの動作を入力してください。",
        ],
    },
    {
        "label": "🔍 なんでも検索",
        "caption": "調べたいことを入力 → 規程・議事録・マニュアルすべてから横断検索 → 例：テレワーク、コンプライアンス",
        "template": "「テレワーク」について、関連する情報を教えてください",
        "search_mode": SEARCH_MODE_ALL,
        "help": [
            "どのカテゴリか分からないときはこちら。",
            "すべての文書から横断的に探します。",
        ],
    },
]

# (削除済み: ANALYSIS_PURPOSE_OPTIONS / ANALYSIS_FORMAT_OPTIONS / ANALYSIS_PURPOSE_HINTS)
# §0-1: 解析ピラーはクイックボタン3個 + RAGチェックボックスのみ。
#       余計なトグル・オプションは設けない。
# 解析：出力形式→プロンプトヒント
ANALYSIS_FORMAT_HINTS = {
    "箇条書き": "出力は箇条書き形式にしてください。",
    "表":       "出力は表形式（Markdownテーブル）にしてください。",
    "グラフ":   "出力は表形式にしてください（グラフ化しやすい数値データが望ましい）。",
}

# 文書作成オプション（expander 内）
DOCUMENT_TASK_OPTIONS  = ["（指定なし）", "要約", "文書生成", "校正", "言い換え", "テンプレ化"]
DOCUMENT_STYLE_OPTIONS = ["（指定なし）", "ですます調", "だ・である調", "丁寧語", "カジュアル"]
DOCUMENT_LENGTH_OPTIONS = ["（指定なし）", "簡潔に", "標準", "詳しく"]

DOCUMENT_TASK_HINTS = {
    "要約":     "以下の内容を要約してください。",
    "文書生成": "以下の条件で文書を生成してください。",
    "校正":     "以下の文章を校正してください。",
    "言い換え": "以下の文章を別の表現に言い換えてください。",
    "テンプレ化": "以下の文書をテンプレートに変換してください。",
}
DOCUMENT_STYLE_HINTS = {
    "ですます調":    "文体はですます調にしてください。",
    "だ・である調":  "文体はだ・である調にしてください。",
    "丁寧語":        "丁寧な言葉遣いにしてください。",
    "カジュアル":    "カジュアルな表現にしてください。",
}
DOCUMENT_LENGTH_HINTS = {
    "簡潔に": "できるだけ簡潔にまとめてください。",
    "詳しく": "詳しく丁寧に説明してください。",
}

logger = logging.getLogger("app")

# --------------------------------------------------
# ページ設定
# --------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    menu_items={
        # 「Get help」「Report a bug」は None にすると非表示になる
        "Get Help":    None,
        "Report a bug": None,
        # About 欄にアプリ名だけ表示（最小限）
        "About": f"### {APP_NAME}\n社内情報特化型生成AI検索システム",
    },
)

# 全ピラー共通: 薄い補助テキスト（caption等）を可読な濃色に統一。
st.markdown(
    """
    <style>
    [data-testid="stCaptionContainer"] p {
        color: #111111 !important;
        opacity: 1 !important;
        font-size: 0.95rem !important;
        line-height: 1.45 !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #222222 !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
        color: #333333 !important;
        opacity: 1 !important;
    }
    /* ── Toast 通知: 薄い黄色背景で目立つようにする ── */
    [data-testid="stToast"] {
        background-color: #fffde7 !important;
        border: 1.5px solid #f9ca24 !important;
        box-shadow: 0 3px 12px rgba(0,0,0,0.18) !important;
        border-radius: 8px !important;
    }
    [data-testid="stToast"] p,
    [data-testid="stToast"] span {
        color: #222222 !important;
        font-size: 0.97rem !important;
        font-weight: 500 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# ヘルパー関数（既存ロジックを維持）
# --------------------------------------------------

def _api(method: str, path: str, **kwargs) -> Optional[dict]:
    """API にリクエストを送る共通ヘルパー（USE_LOCAL_API=True のときのみ使用）。"""
    url = f"{API_BASE}{path}"
    try:
        resp = getattr(requests, method)(url, timeout=120, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        # APIサーバーに接続できない場合のエラー表示（USE_LOCAL_API=True 時のみ到達）
        st.error("APIサーバーに接続できません。`uvicorn api:app` が起動しているか確認してください。")
        return None
    except requests.HTTPError as e:
        st.error(f"APIエラー: {e.response.status_code} - {e.response.text}")
        return None
    except Exception as e:
        st.error(f"通信エラー: {e}")
        return None


def _get_mascot_image(mascot_name: str, state: str) -> Optional[str]:
    """
    マスコット画像パスを取得する。
    SPEC §9.4: assets/mascots/<name>/<state>.(gif|png|webp)
    存在しない場合は idle にフォールバック。
    """
    mascot_dir = MASCOTS_DIR / mascot_name
    if not mascot_dir.exists():
        return None
    for try_state in [state, "idle"]:
        for ext in IMAGE_PRIORITY:
            img_path = mascot_dir / f"{try_state}{ext}"
            if img_path.exists():
                return str(img_path)
    return None


def _display_mascot(mascot_name: str, state: str, caption: str = ""):
    """マスコット画像を表示する。"""
    img_path = _get_mascot_image(mascot_name, state)
    if img_path:
        st.image(img_path, width=120, caption=caption)


def _init_session_state():
    """session_state の初期化（rag_ 接頭辞）。"""
    defaults = {
        f"{SS}messages":      [],
        f"{SS}chat_history":  [],
        f"{SS}mode":          ANSWER_MODE_SEARCH,
        f"{SS}initialized":   False,
        f"{SS}use_selectbox": False,
        f"{SS}dev_mode":      False,  # 開発者デバッグ表示（ウィジェットと分離して永続管理）
        f"{SS}debug_info":    {},    # 最近の検索のデバッグ情報
        f"{SS}search_mode":   SEARCH_MODE_ALL,
        f"{SS}prompt_input_normal": "",  # 通常検索タブのテンプレプロンプト挿入先
        f"{SS}prompt_input_deep":   "",  # 深掘り検索タブのテンプレプロンプト挿入先
        f"{SS}prompt_clear_target": None,  # 次回再描画時にクリアする入力キー
        f"{SS}show_hint":     False,  # インラインヒント表示フラグ
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _format_source_icon(source: str) -> str:
    """参照元に応じたアイコンを返す。"""
    if source.startswith("http"):
        return ":material/link: "
    return ":material/description: "


def _format_file_with_page(file_path: str, page: Optional[int] = None) -> str:
    """PDFの場合だけページ番号付きで表示。"""
    if file_path.lower().endswith(".pdf") and page is not None:
        return f"{file_path} (ページNo.{page + 1})"
    return file_path


# --------------------------------------------------
# 根拠表示ヘルパー（A: expander 表示 / B: ダウンロード）
# --------------------------------------------------

def can_download(doc_path: str, user=None) -> bool:
    """
    ダウンロード権限チェック（将来の権限制御に備えて関数化）。

    現在のルール:
      - 社内一般 DB（data/ 配下）のファイルはダウンロード可。
      - 将来は顧客 DB（data/顧客について/ 配下等）を彙くためのプレースホルダーとして機能する。
    """
    # 将来の制限例: 顧客DBパスを彙く場合は以下のコメントを解除
    # if "顧客について" in doc_path or "顧客DB" in doc_path:
    #     return False
    return True


def _resolve_source_file_path(doc_path: str) -> Optional[Path]:
    """根拠ファイルの実在パスを解決する（旧ワークスペース絶対パスを救済）。"""
    if not doc_path or doc_path == "不明":
        return None

    p = Path(doc_path)
    if p.exists():
        return p

    app_root = Path(__file__).parent.resolve()
    norm = doc_path.replace("\\", "/")

    # 旧絶対パスでも data 配下の相対パスが一致すれば現ワークスペースへ張り替える。
    # 例: .../portal_app/data/MTG議事録/... -> {app_root}/data/MTG議事録/...
    marker = "/data/"
    if marker in norm:
        rel_tail = norm.split(marker, 1)[1]
        candidate = app_root / "data" / rel_tail
        if candidate.exists():
            return candidate

    # 相対パスっぽい保存形式の救済。
    if norm.startswith("data/"):
        candidate = app_root / Path(norm)
        if candidate.exists():
            return candidate

    # 最後にファイル名のみで data 配下を探索（表示件数を絞っているため負荷は限定）。
    name = p.name
    data_dir = app_root / "data"
    if name and data_dir.exists():
        for hit in data_dir.rglob(name):
            if hit.exists():
                return hit

    return None


def _render_source_evidence(
    src: dict,
    idx: int,
    show_download: bool = False,
    key_prefix: str = "ev",
):
    """
    1件の根拠ソースを描画する。
    - **太字ファイル名** (ページ番号)
    - A: expander("根拠を見る") → context_text 表示
    - B: download_button（show_download=True かつファイルが存在する場合のみ）

    Args:
        key_prefix: download_button のキー重複を防ぐための一意なプレフィックス。
                    呼び出し元で「チャット履歴の連番」等を渡すこと。
    """
    doc_path = src.get("document", "不明")
    resolved_file = _resolve_source_file_path(doc_path)
    page = src.get("page")
    context_text = src.get("context_text") or src.get("quote") or ""
    file_name = Path(doc_path).name if doc_path != "不明" else "不明"

    # ファイル名を太字で表示
    display_name = _format_file_with_page(file_name, page)
    st.markdown(f"**{idx}. {display_name}**")

    # A: 根拠テキスト expander
    with st.expander("📖 根拠を見る"):
        st.caption(f"📄 ファイル: `{doc_path}`")
        if resolved_file and str(resolved_file) != doc_path:
            st.caption(f"📁 解決パス: `{resolved_file}`")
        if page is not None:
            st.caption(f"📑 ページ: {page + 1}")
        if context_text:
            st.markdown(context_text)
        else:
            st.caption("（検索結果にテキスト情報がありません）")

    # B: 原文ダウンロード（can_download チェックを通過した場合のみ）
    if show_download and can_download(doc_path):
        if resolved_file and resolved_file.exists():
            file_bytes = resolved_file.read_bytes()
            # MIME型を拡張子から推定
            suffix = resolved_file.suffix.lower()
            mime_map = {
                ".pdf":  "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                ".csv":  "text/csv",
                ".txt":  "text/plain",
            }
            mime = mime_map.get(suffix, "application/octet-stream")
            st.download_button(
                label=f"📥 原文ダウンロード ({file_name})",
                data=file_bytes,
                file_name=file_name,
                mime=mime,
                key=f"dl_{key_prefix}_{idx}_{file_name}",
            )
        else:
            st.caption(f"⚠️ ファイルが見つかりません: `{doc_path}`")


# --------------------------------------------------
# サブ機能ビュー（各タブから呼ばれる）
#   方針：自由記述（chat_input）が主体。オプションは expander に隠す。
# --------------------------------------------------

def _set_search_template(template: str, prompt_key: str, search_mode: str = SEARCH_MODE_ALL):
    """ショートカットボタン押下時のコールバック。"""
    st.session_state[prompt_key] = template
    st.session_state[f"{SS}search_mode"] = search_mode
    st.session_state[f"{SS}show_hint"] = True
    try:
        st.toast("📝 テンプレートをチャット欄にセットしました！", icon="📝")
    except Exception:
        pass


def _dark_note(text: str):
    """caption より可読性の高い補足テキスト表示。"""
    st.markdown(
        f'<p style="margin:0.2rem 0 0.8rem 0; color:#111111; font-size:0.96rem; line-height:1.45;">{text}</p>',
        unsafe_allow_html=True,
    )


def _view_search(subtask: str = ""):
    """
    検索ピラー。
    ショートカットボタン → テンプレプロンプト → 編集 → 送信 の統一フロー。
    """
    # タブから深掘り検索モードを判定
    if subtask == "深掘り検索":
        st.session_state[f"{SS}mode"] = ANSWER_MODE_DEEP_SEARCH
    else:
        st.session_state[f"{SS}mode"] = ANSWER_MODE_SEARCH

    mascot_col, info_col = st.columns([1, 4])
    with mascot_col:
        _display_mascot("kensakkuma", "idle", "けんさっくま")
    with info_col:
        st.markdown("### 🔍 検索ん")
        st.info(
            "社内文書をAIが検索し、根拠付きで回答します。\n\n"
            "下のボタンを押すと、AIへの質問文が自動で入ります。"
            "そのまま送信しても、書き換えてからでもOK。"
        )

    # --- ショートカットボタン (2×2 グリッド, help= ツールチップ) ---
    _tab_suffix = "_deep" if subtask == "深掘り検索" else "_normal"
    _prompt_key = f"{SS}prompt_input{_tab_suffix}"
    col1, col2 = st.columns(2)
    with col1:
        sc = _SEARCH_SHORTCUTS[0]
        st.button(
            sc["label"],
            key=f"{SS}sc_0{_tab_suffix}",
            help="\n".join(sc["help"]),
            on_click=_set_search_template,
            args=(sc["template"], _prompt_key, sc["search_mode"]),
            use_container_width=True,
        )
        _dark_note(sc["caption"])
    with col2:
        sc = _SEARCH_SHORTCUTS[1]
        st.button(
            sc["label"],
            key=f"{SS}sc_1{_tab_suffix}",
            help="\n".join(sc["help"]),
            on_click=_set_search_template,
            args=(sc["template"], _prompt_key, sc["search_mode"]),
            use_container_width=True,
        )
        _dark_note(sc["caption"])

    col3, col4 = st.columns(2)
    with col3:
        sc = _SEARCH_SHORTCUTS[2]
        st.button(
            sc["label"],
            key=f"{SS}sc_2{_tab_suffix}",
            help="\n".join(sc["help"]),
            on_click=_set_search_template,
            args=(sc["template"], _prompt_key, sc["search_mode"]),
            use_container_width=True,
        )
        _dark_note(sc["caption"])
    with col4:
        sc = _SEARCH_SHORTCUTS[3]
        st.button(
            sc["label"],
            key=f"{SS}sc_3{_tab_suffix}",
            help="\n".join(sc["help"]),
            on_click=_set_search_template,
            args=(sc["template"], _prompt_key, sc["search_mode"]),
            use_container_width=True,
        )
        _dark_note(sc["caption"])

    # 開発者デバッグパネル
    if st.session_state.get(f"{SS}dev_mode", False):
        with st.expander(f"🔧 [Dev] 最近の検索デバッグ情報", expanded=True, key=f"{SS}debug_exp{_tab_suffix}"):
            dbg = st.session_state.get(f"{SS}debug_info", {})
            if dbg:
                cols = st.columns(5)
                cols[0].metric("mode",           dbg.get("mode", "-"))
                cols[1].metric("fetch_k",        dbg.get("fetch_k", "-"))
                cols[2].metric("k",              dbg.get("k", "-"))
                cols[3].metric("retrieved_docs", dbg.get("retrieved_docs", "-"))
                cols[4].metric("unique_sources", dbg.get("unique_sources", "-"))
                if dbg.get("cached"):
                    st.info("ℹ️ キャッシュから返されました。")
            else:
                st.caption("まだ検索が実行されていません。検索を実行するとここに結果が表示されます。")

    _render_chat(key=f"search{_tab_suffix}", prompt_key=_prompt_key)


def _view_analysis(subtask: str = ""):
    """
    解析ピラー — SPEC_02「なんでも解析さん」。
    analysis.py モジュールに委譲する。
    """
    render_analysis_page()


def _view_document(subtask: str):
    """
    文書作成ピラー — SPEC_03「文書作成ちゃん」。
    document.py モジュールに委譲する。
    """
    render_document_page()


def _view_admin():
    """管理者専用：DB管理ビュー。"""
    st.markdown("#### DB管理")

    def _fmt_time_compact(iso_text: str) -> str:
        """ISO日時を見切れにくい短いJST表記へ整形する。"""
        if not iso_text:
            return "未記録"
        try:
            from datetime import datetime, timezone, timedelta
            dt = datetime.fromisoformat(str(iso_text).replace("Z", "+00:00"))
            jst = dt.astimezone(timezone(timedelta(hours=9)))
            return jst.strftime("%Y/%m/%d %H:%M")
        except Exception:
            return str(iso_text).replace("T", " ")[:16]

    # ------ リセット確認フラグ ------
    if f"{SS}reset_confirm" not in st.session_state:
        st.session_state[f"{SS}reset_confirm"] = False

    # ------ 差分ステータス取得 ------
    if USE_LOCAL_API:
        # mstatus = _api("get", "/manifest/status")
        mstatus = None
    else:
        mstatus = direct_manifest_status()

    # ------ 未反映ファイルのバナー表示 ------
    if mstatus:
        pend = mstatus.get("total_pending", 0)
        last_upd = mstatus.get("last_updated")

        last_upd_str = _fmt_time_compact(last_upd)

        col_s1, col_s2, col_s3 = st.columns(3)
        col_s1.metric("最終インデックス", last_upd_str)
        col_s2.metric("インデックス済みファイル", f"{mstatus.get('indexed_count', 0)} 件")
        if pend > 0:
            col_s3.metric(
                "未反映ファイル",
                f"{pend} 件",
                delta=f"新規:{mstatus.get('new_count',0)} 更新:{mstatus.get('modified_count',0)} 削除:{mstatus.get('deleted_count',0)}",
                delta_color="inverse",
            )
            st.warning(
                f"⚠ **{pend} 件のファイルが未反映です。**"
                f" (新規: {mstatus.get('new_count',0)} / 更新: {mstatus.get('modified_count',0)} / 削除: {mstatus.get('deleted_count',0)})"
                " 「差分更新」を実行してください。"
            )
        else:
            col_s3.metric("未反映ファイル", "0 件")
            st.success("✅ インデックスは最新状態です。")

    st.divider()

    # ------ 操作ボタン ------
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 差分更新", use_container_width=True, type="primary",
                     help="新規・変更・削除されたファイルのみ取り込みます（高速）"):
            with st.spinner("差分を取り込み中..."):
                if USE_LOCAL_API:
                    # result = _api("post", "/ingest", json={"full_rebuild": False})
                    result = None
                else:
                    result = direct_ingest(full_rebuild=False)
            if result:
                s = result.get("status", "")
                if s == "no_change":
                    st.info("ℹ 差分なし — インデックスは最新状態です。")
                elif s == "success":
                    st.success(
                        f"✅ 差分更新完了 : "
                        f"追加 {result.get('added_files',0)} ファイル / "
                        f"削除 {result.get('deleted_files',0)} ファイル / "
                        f"{result.get('chunk_count',0)} チャンク"
                    )
                    st.rerun()
                else:
                    st.error(
                        "❌ 差分更新に失敗しました。"
                        f" 詳細: {result.get('message', '不明なエラー')}"
                    )
            else:
                st.error("❌ 差分更新に失敗しました（結果が取得できませんでした）。")

    with col2:
        if st.button("🏗️ 全再構築", use_container_width=True,
                     help="全ファイルを読み込み直してDBを作り直します（低速・確実）"):
            with st.spinner("全文書を取り込み中..."):
                if USE_LOCAL_API:
                    # result = _api("post", "/ingest", json={"full_rebuild": True})
                    result = None
                else:
                    result = direct_ingest(full_rebuild=True)
            if result and result.get("status") == "success":
                st.success(
                    f"✅ 全再構築完了 : "
                    f"{result.get('doc_count',0)} 文書 / "
                    f"{result.get('chunk_count',0)} チャンク"
                )
                st.rerun()
            elif result:
                st.error(
                    "❌ 全再構築に失敗しました。"
                    f" 詳細: {result.get('message', '不明なエラー')}"
                )
            else:
                st.error("❌ 全再構築に失敗しました（結果が取得できませんでした）。")

    with col3:
        if not st.session_state[f"{SS}reset_confirm"]:
            if st.button("🗑️ DBリセット", use_container_width=True, type="secondary",
                         help="DBとマニフェストを完全削除します"):
                st.session_state[f"{SS}reset_confirm"] = True
                st.rerun()
        else:
            st.warning("⚠️ **本当にリセットしますか？** ベクトルDBと会話履歴が完全に削除されます。この操作は取り消せません。")
            yes_col, no_col = st.columns(2)
            with yes_col:
                if st.button("✅ はい、削除する", use_container_width=True, type="primary"):
                    if USE_LOCAL_API:
                        # result = _api("post", "/reset")
                        result = None
                    else:
                        result = direct_reset()
                    st.session_state[f"{SS}reset_confirm"] = False
                    if result and result.get("status") == "success":
                        st.session_state[f"{SS}messages"] = []
                        st.session_state[f"{SS}chat_history"] = []
                        st.success("✅ リセット完了")
                        st.rerun()
                    elif result:
                        st.error(
                            "❌ DBリセットに失敗しました。"
                            f" 詳細: {result.get('message', '不明なエラー')}"
                        )
                    else:
                        st.error("❌ DBリセットに失敗しました（結果が取得できませんでした）。")
            with no_col:
                if st.button("❌ キャンセル", use_container_width=True):
                    st.session_state[f"{SS}reset_confirm"] = False
                    st.rerun()

    # キャッシュ全消し（管理者のみ。st.cache_* 全体を山りたやすい）
    with st.expander("⚙️ アプリキャッシュ操作（管理者専用）"):
        st.caption(
            "`st.cache_data` / `st.cache_resource` の全キャッシュを削除します。"
            "通常ユーザーのリセットボタンとは別物です。"
        )
        if st.button("🧹 st.cache 全削除", use_container_width=True, type="secondary"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("✅ st.cache_data ・ st.cache_resource を消去しました。")

    # 開発者モード（検索デバッグ情報の表示切替）
    # widget の key を rag_dev_mode と分離し、常に session_state[“rag_dev_mode”] に書き戻す。
    # こうすることで rerun / ページ移動で1つのセッションキーに永続する。
    with st.expander("🔧 開発者オプション（管理者専用）"):
        st.caption(
            "オンにすると検索画面に「取得チャンク数・ユニークソース数・mode/fetch_k/k」が表示されます。"
            "本番運用時はオフにしてください。"
        )
        # value= でセッション値を明示指定、widget key は専用名"dev_dbg_w"を使い rag_dev_mode と分離する
        toggled = st.toggle(
            "🔍 検索デバッグ表示",
            value=st.session_state[f"{SS}dev_mode"],
            key="dev_dbg_w",
            help="検索画面にデバッグ情報を表示します（管理者のみ）",
        )
        # widget の出力を現在のリアル値としてセッションに反映する
        st.session_state[f"{SS}dev_mode"] = toggled

    st.divider()
    st.markdown("#### DB状態")
    if USE_LOCAL_API:
        # health = _api("get", "/health")
        health = None
    else:
        health = direct_health()
    if health:
        if health.get("db_exists"):
            st.markdown(f"**世代ID:** `{health.get('fingerprint', '---')}`")
            st.markdown(f"**チャンク数:** {health.get('doc_count', '---')}")
            st.markdown(f"**最終更新:** {_fmt_time_compact(health.get('updated_at'))}")
            st.markdown(f"**対象フォルダ:** {health.get('folder_path', '---')}")
        else:
            st.warning("⚠ ベクトルDBが未構築です。「差分更新」または「全再構築」を実行してください。")
    else:
        if USE_LOCAL_API:
            st.error("APIサーバー未接続")


# --------------------------------------------------
# チャット共通レンダラー
# --------------------------------------------------

def _render_chat(
    key: str = "default",
    prompt_key: str = f"{SS}prompt_input_normal",
    prompt_prefix: str = "",
    output_format: str = "テキスト",
):
    """
    会話ログ表示 + チャット入力。全ピラー共通。

    Args:
        key           : chat_input の一意キー（タブ重複ID防止のため必須）
        prompt_prefix : オプション選択から組み立てたプロンプト前置文字列。
                        空文字列なら何も付加しない（自由入力のみで完結）。
        output_format : 解析の出力形式（「表」のとき CSV ダウンロードを提供）。
    """
    # 初期メッセージ（説明文：追加・増量しない）
    with st.chat_message("assistant"):
        st.success(
            "**こんにちは。私は社内文書の情報をもとに回答する生成AIチャットボットです。"
            "下のチャット欄からメッセージを送信してください。**"
        )

    # 会話ログ表示
    # key_prefix にレンダーキー（タブ別固有）を含めることで
    # 複数タブが同じ履歴を描画しても download_button キーが重複しない。
    for hist_idx, msg in enumerate(st.session_state[f"{SS}messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _display_assistant_message(msg["data"], key_prefix=f"{key}_h{hist_idx}")

    # --- インラインヒント (SPEC_UX_UNIFIED §0.2) ---
    if st.session_state.get(f"{SS}show_hint", False):
        st.info('💡「  」内を聞きたいことに書き換えて送信 ― そのままでもOK')

    # 同一実行内で widget キーを書き換えると例外になるため、
    # 送信後のクリアは「次回再描画の先頭」で実施する。
    if st.session_state.get(f"{SS}prompt_clear_target") == prompt_key:
        st.session_state[prompt_key] = ""
        st.session_state[f"{SS}prompt_clear_target"] = None

    # 入力欄は key 管理のみを使い、テンプレ挿入は on_click コールバックで session_state を直接更新する。
    chat_message = st.text_area(
        "こちらからメッセージを送信してください。",
        key=prompt_key,
        placeholder="ここに質問を入力してください",
        height=100,
    )
    send_clicked = st.button(
        "検索を実行",
        key=f"send_{key}",
        use_container_width=True,
    )

    if send_clicked and chat_message.strip():
        chat_message = chat_message.strip()
        # 送信後にヒントとテンプレをクリア
        st.session_state[f"{SS}show_hint"] = False
        st.session_state[f"{SS}prompt_clear_target"] = prompt_key
        try:
            st.toast(f"{st.session_state[f'{SS}mode']}を開始しました", icon="🚀")
        except Exception:
            st.info(f"🚀 {st.session_state[f'{SS}mode']}を開始しました")
        with st.chat_message("user"):
            st.markdown(chat_message)

        with st.chat_message("assistant"):
            progress_placeholder = st.empty()
            mascot_placeholder   = st.empty()

            with mascot_placeholder.container():
                _display_mascot("kensakkuma", "searching", "検索中...")

            steps = ["🔍 検索中...", "📄 根拠確認中...", "✍️ 回答生成中..."]
            for i, step in enumerate(steps):
                progress_placeholder.info(step)
                if i < len(steps) - 1:
                    time.sleep(0.3)

            # オプション前置文字列を付加（空なら自由入力のみ）
            question_to_send = f"{prompt_prefix}{chat_message}" if prompt_prefix else chat_message
            # モードマッピング:
            #   ANSWER_MODE_SEARCH      → "search"      (通常検索: k=6, similarity)
            #   ANSWER_MODE_DEEP_SEARCH → "deep_search" (深掘り: fetch_k=60 → MMR → k=15)
            #   ANSWER_MODE_INQUIRY     → "inquiry"     (問い合わせ: k=6)
            _mode_map = {
                ANSWER_MODE_SEARCH:      "search",
                ANSWER_MODE_DEEP_SEARCH: "deep_search",
                ANSWER_MODE_INQUIRY:     "inquiry",
            }
            mode = _mode_map.get(st.session_state[f"{SS}mode"], "inquiry")

            api_history = [m for m in st.session_state[f"{SS}chat_history"] if isinstance(m, dict)]

            if USE_LOCAL_API:
                # result = _api("post", "/ask", json={
                #     "question": question_to_send,
                #     "mode": mode,
                #     "chat_history": api_history,
                # })
                pass
            else:
                result = direct_ask(
                    question=question_to_send,
                    mode=mode,
                    chat_history=api_history,
                    search_mode=st.session_state.get(f"{SS}search_mode", SEARCH_MODE_ALL),
                )

            progress_placeholder.empty()
            mascot_placeholder.empty()

            if result and result.get("status") in ("success", "cached"):
                _display_mascot("kensakkuma", "found", "見つけました！")

                # debug_info をセッションに永続保存（ページ移動後も展開パネルで参照できる）
                st.session_state[f"{SS}debug_info"] = result.get("debug_info", {})

                response_data = {
                    "mode":          st.session_state[f"{SS}mode"],
                    "answer":        result["answer"],
                    "sources":       result.get("sources", []),
                    "output_format": output_format,  # CSV ダウンロード判定用
                }
                _display_assistant_message(response_data, key_prefix=f"{key}_live")
                try:
                    st.toast("🎉 検索が完了しました！", icon="🎉")
                except Exception:
                    pass

                # 表示用ログ（ユーザーが入力した生テキストを保存）
                st.session_state[f"{SS}messages"].append({"role": "user",      "content": chat_message})
                st.session_state[f"{SS}messages"].append({"role": "assistant", "data":    response_data})
                # 履歴はAPIに送るためプレフィックス付き質問を保存
                st.session_state[f"{SS}chat_history"].append({"role": "user",      "content": question_to_send})
                st.session_state[f"{SS}chat_history"].append({"role": "assistant", "content": result["answer"]})
            else:
                _display_mascot(
                    "kensakkuma",
                    "error" if _get_mascot_image("kensakkuma", "error") else "idle",
                    "エラーが発生しました",
                )
                if USE_LOCAL_API:
                    st.error("回答の取得に失敗しました。APIサーバーの状態を確認してください。")
                else:
                    st.error("回答の取得に失敗しました。ベクトルDBが構築済みか、APIキーが設定されているか確認してください。")
    elif send_clicked:
        st.warning("質問を入力してから『検索を実行』を押してください。")


def _markdown_table_to_csv(text: str) -> Optional[str]:
    """
    Markdown テーブルを CSV 文字列に変換する。
    テーブルが見つからない場合は None を返す。
    """
    lines = [ln.strip() for ln in text.splitlines() if "|" in ln]
    # セパレータ行（|---|---|）を除去
    rows = [ln for ln in lines if not re.match(r"^[\|\s\-:]+$", ln)]
    if len(rows) < 2:
        return None
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in rows:
        cells = [c.strip() for c in row.split("|") if c.strip()]
        writer.writerow(cells)
    return buf.getvalue()


def _display_assistant_message(data: dict, key_prefix: str = "ev"):
    """
    アシスタントメッセージの統一表示。

    通常検索 (ANSWER_MODE_SEARCH):
        - LLM 出力（関連文書リスト・関連理由・引用）を Markdown 表示
        - 各ソースに expander("根拠を見る") を追加（ダウンロードなし）

    深堀り検索 (ANSWER_MODE_DEEP_SEARCH):
        - LLM 出力（回答本文→根拠）を Markdown 表示（レポート型）
        - 各ソースに expander("根拠を見る") + download_button を追加

    その他（問い合わせ・解析・文書作成）:
        - 回答テキスト表示 + CSV ダウンロード（表形式のとき）+ 情報源リスト

    Args:
        key_prefix: download_button キー重複回避用プレフィックス。
                    履歴再描画時はメッセージ連番を渡すこと（例: "h3"）。
    """
    mode          = data.get("mode", ANSWER_MODE_INQUIRY)
    answer        = data.get("answer", "")
    sources       = data.get("sources", [])
    output_format = data.get("output_format", "テキスト")

    if mode == ANSWER_MODE_SEARCH:
        # ── 通常検索: 文書カード型 ────────────────────────────
        if not sources and not answer:
            st.markdown(
                "入力内容と関連する社内文書が見つかりませんでした。\n"
                "入力内容を変更してください。"
            )
            return

        # LLM の回答（関連文書リスト・関連理由・引用）を表示
        if answer:
            st.markdown(answer)

        # 根拠ファイルセクション（expander + DLボタン）
        if sources:
            st.divider()
            st.markdown("##### 📎 根拠ファイル")
            max_visible = 5
            visible_sources = sources[:max_visible]
            for i, src in enumerate(visible_sources, start=1):
                _render_source_evidence(src, idx=i, show_download=True, key_prefix=key_prefix)
            if len(sources) > max_visible:
                st.caption(f"…ほか {len(sources) - max_visible} 件（表示を省略）")

    elif mode == ANSWER_MODE_DEEP_SEARCH:
        # ── 深堀り検索: レポート型 ────────────────────────────
        if not sources and not answer:
            st.markdown(
                "入力内容と関連する社内文書が見つかりませんでした。\n"
                "入力内容を変更してください。"
            )
            return

        # LLM の回答（回答本文→根拠）を表示
        if answer:
            st.markdown(answer)

        # 根拠ファイルセクション（expander + download_button）
        if sources:
            st.divider()
            st.markdown("##### 📎 根拠ファイル")
            max_visible = 5
            visible_sources = sources[:max_visible]
            for i, src in enumerate(visible_sources, start=1):
                _render_source_evidence(src, idx=i, show_download=True, key_prefix=key_prefix)
            if len(sources) > max_visible:
                st.caption(f"…ほか {len(sources) - max_visible} 件（表示を省略）")

    else:
        # ── 問い合わせ・解析・文書作成 ────────────────────────
        st.markdown(answer)

        # 出力形式が「表」または「グラフ」のとき CSV ダウンロードを提供
        if output_format in ("表", "グラフ"):
            csv_text = _markdown_table_to_csv(answer)
            if csv_text:
                st.download_button(
                    label="📥 CSV としてダウンロード",
                    data=csv_text.encode("utf-8-sig"),  # BOM付きでExcel対応
                    file_name="result.csv",
                    mime="text/csv",
                    key=f"csv_{key_prefix}",
                )
            else:
                st.download_button(
                    label="📥 テキストとしてダウンロード",
                    data=answer.encode("utf-8"),
                    file_name="result.txt",
                    mime="text/plain",
                    key=f"txt_{key_prefix}",
                )

        if sources:
            st.divider()
            st.markdown("##### 情報源")
            for i, src in enumerate(sources, start=1):
                icon = _format_source_icon(src["document"])
                display_text = _format_file_with_page(
                    Path(src["document"]).name if src["document"] != "不明" else "不明",
                    src.get("page"),
                )
                st.info(display_text, icon=icon)
                if src.get("quote"):
                    st.caption(f"📝 引用: {src['quote']}")


# --------------------------------------------------
# サブタスク選択ウィジェット（tabs / selectbox 切替）
# --------------------------------------------------

def _select_subtask(pillar: str) -> str:
    """
    ピラーのサブタスクを選択させる。

    メイン上部の小トグル（use_selectbox）により
    - False（デフォルト）: st.tabs で表示
    - True             : st.selectbox で表示（スマホ等の狭い画面向け）

    どちらの場合も同じ subtask 文字列を返し、下位ビューに渡す。
    """
    options = SUBTASKS[pillar]
    use_sel = st.session_state[f"{SS}use_selectbox"]

    if use_sel:
        # selectbox モード: セッションキーを pillar ごとに分けてタブ切替と独立させる
        ss_key = f"{SS}subtask_{pillar}"
        if ss_key not in st.session_state:
            st.session_state[ss_key] = options[0]
        subtask = st.selectbox(
            "メニュー",
            options,
            key=ss_key,
            label_visibility="collapsed",
        )
        return subtask
    else:
        # tabs モード: タブオブジェクトを返さず subtask 文字列で統一する
        tab_objs = st.tabs(options)
        # どのタブが「アクティブ」かを知る手段がないため、
        # 各タブ内でセッションキーを書き込む方式にする
        ss_key = f"{SS}subtask_{pillar}"
        if ss_key not in st.session_state:
            st.session_state[ss_key] = options[0]

        for i, (tab_obj, label) in enumerate(zip(tab_objs, options)):
            with tab_obj:
                # タブに入ったタイミングでセッションを更新してビューを描画
                st.session_state[ss_key] = label
                _dispatch_subtask(pillar, label)
        return st.session_state[ss_key]  # tabs モードでは dispatch 済みなので呼び出し元は再呼び出し不要


def _dispatch_subtask(pillar: str, subtask: str):
    """pillar + subtask の組み合わせに応じてビューを呼び出す。"""
    if pillar == PILLAR_SEARCH:
        _view_search(subtask)
    elif pillar == PILLAR_ANALYSIS:
        _view_analysis(subtask)
    elif pillar == PILLAR_DOCUMENT:
        _view_document(subtask)
    elif pillar == PILLAR_ADMIN:
        _view_admin()


# --------------------------------------------------
# メイン
# --------------------------------------------------

def main():
    _init_session_state()

    # ==========================================
    # サイドバー（3本柱 + 管理 のみ）
    # ==========================================
    with st.sidebar:
        st.markdown(f"### {APP_NAME}")
        st.divider()
        pillar = st.radio(
            label="機能選択",
            options=PILLARS,
            label_visibility="collapsed",
            key=f"{SS}pillar",
        )

        # 「初期状態に戻す」ボタン（一般ユーザー向け画面リセット）
        # APIキャッシュの全消しは行わず、会話履歴・表示のみクリアする。
        st.divider()
        if st.button(
            "🔄 初期状態に戻す",
            use_container_width=True,
            help="チャット履歴と画面をリセットします。DB・キャッシュは消えません。",
        ):
            # 会話履歴・メッセージ表示のみクリア（DB・アプリキャッシュは維持）
            for k in [f"{SS}messages", f"{SS}chat_history"]:
                st.session_state[k] = []
            st.rerun()

    # ==========================================
    # メイン画面
    # ==========================================
    st.markdown(f"## {APP_NAME}")

    # メイン上部: UI モード切替トグル（スイッチとラベルを近接配置）
    toggle_col, toggle_label_col, _ = st.columns([0.45, 2.55, 5], gap="small")
    with toggle_col:
        st.session_state[f"{SS}use_selectbox"] = st.toggle(
            "タブレット端末向け設定切替",
            value=st.session_state[f"{SS}use_selectbox"],
            label_visibility="collapsed",
            help="オンにすると タブ → プルダウン に切り替わります（タブレット端末・狭い画面向け）",
            key=f"{SS}mobile_menu_toggle",
        )
    with toggle_label_col:
        st.markdown(
            '<div style="white-space: nowrap; font-size: 0.9rem; margin-left: 0; padding-left: 0;">📱 タブレット端末向け設定</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ピラーごとに描画
    if pillar == PILLAR_ADMIN:
        _view_admin()
    elif pillar == PILLAR_ANALYSIS:
        _view_analysis()
    elif pillar == PILLAR_DOCUMENT:
        render_document_page()
    elif pillar == PILLAR_SEARCH:
        # 通常検索 / 深掘り検索 のタブ切替を復元
        subtasks = SUBTASKS[PILLAR_SEARCH]
        if subtasks:
            _select_subtask(PILLAR_SEARCH)
        else:
            _view_search()


if __name__ == "__main__":
    main()
