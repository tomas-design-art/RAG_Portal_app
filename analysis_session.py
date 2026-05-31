"""
analysis_session.py — 状態管理の抽象化レイヤー
=================================================
analysis.py の session_state 依存を解消するための Store 抽象。

- AnalysisStore : Protocol（インターフェース）
- StreamlitStore: Streamlit 本番用（st.session_state ベース）
- DictStore     : テスト / API 用（純粋 dict ベース）

全てのロジック関数は AnalysisStore 経由で状態を読み書きする。
"""
from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# セッションキーのプレフィックスとデフォルト値
# ---------------------------------------------------------------------------
PREFIX = "analysis_"

SESSION_DEFAULTS: Dict[str, Any] = {
    "datasets":        {},
    "active_dataset":  None,
    "messages":        [],
    "artifacts":       {},
    "mode_hint":       None,
    "rag_bridge":      False,
    "file_uploader_key": 0,
    "pdf_warned":      False,
    "excel_sheet_pick": None,
    "pending_meta_confirm": None,
    "last_query_plan": None,
    "last_result": None,
    "sm_debug": {},
    "forced_intent": None,
    "dev_mode": False,
    "selected_datasets": [],
    "merged_dataset_id": None,
    "supplementary_upload": False,
    "facts_cache": {},
    "run_log": [],
    "visual_context": "",
    "visual_context_files": {},
    "agent_enabled": True,
    "rag_selected_docs": [],
    "rag_search_results": [],
    "pending_merge_confirm": None,
    "multi_file_mode": False,
    "conversation_summary": "",
    "conversation_summary_turn": 0,
    "precision_kpi_history": [],
    "_pending_toast": None,
    "pending_mapping_review": None,
    "mapping_confirmed": False,
    "confirmed_mapping": None,
}


def sk(name: str) -> str:
    """session_state 用の完全修飾キーを返す。"""
    return f"{PREFIX}{name}"


# ---------------------------------------------------------------------------
# Protocol — 状態ストアのインターフェース
# ---------------------------------------------------------------------------
@runtime_checkable
class AnalysisStore(Protocol):
    """UI非依存な状態ストアインターフェース。"""

    def get(self, name: str) -> Any:
        """名前に対応する値を取得する。"""
        ...

    def set(self, name: str, value: Any) -> None:
        """名前に対応する値を設定する。"""
        ...

    def init_session(self) -> None:
        """セッションの初期化。未設定のキーにデフォルト値を投入する。"""
        ...

    def has(self, name: str) -> bool:
        """名前に対応するキーが存在するかチェックする。"""
        ...


# ---------------------------------------------------------------------------
# StreamlitStore — Streamlit 本番環境用
# ---------------------------------------------------------------------------
class StreamlitStore:
    """st.session_state をバックエンドとする AnalysisStore 実装。"""

    def get(self, name: str) -> Any:
        import streamlit as st
        return st.session_state[sk(name)]

    def set(self, name: str, value: Any) -> None:
        import streamlit as st
        st.session_state[sk(name)] = value

    def init_session(self) -> None:
        import streamlit as st
        for name, default in SESSION_DEFAULTS.items():
            key = sk(name)
            if key not in st.session_state:
                if isinstance(default, (dict, list)):
                    st.session_state[key] = type(default)()
                else:
                    st.session_state[key] = default

    def has(self, name: str) -> bool:
        import streamlit as st
        return sk(name) in st.session_state

    def get_raw(self, full_key: str) -> Any:
        """プレフィクスなしのフルキーで直接アクセス（互換用）。"""
        import streamlit as st
        return st.session_state.get(full_key)

    def set_raw(self, full_key: str, value: Any) -> None:
        """プレフィクスなしのフルキーで直接設定（互換用）。"""
        import streamlit as st
        st.session_state[full_key] = value


# ---------------------------------------------------------------------------
# DictStore — テスト / API 用
# ---------------------------------------------------------------------------
class DictStore:
    """純粋な dict をバックエンドとする AnalysisStore 実装。"""

    def __init__(self, initial: Dict[str, Any] | None = None):
        self._data: Dict[str, Any] = {}
        if initial:
            self._data.update(initial)

    def get(self, name: str) -> Any:
        key = sk(name)
        if key not in self._data:
            raise KeyError(f"DictStore has no key: {key!r}")
        return self._data[key]

    def set(self, name: str, value: Any) -> None:
        self._data[sk(name)] = value

    def init_session(self) -> None:
        for name, default in SESSION_DEFAULTS.items():
            key = sk(name)
            if key not in self._data:
                if isinstance(default, (dict, list)):
                    self._data[key] = type(default)()
                else:
                    self._data[key] = default

    def has(self, name: str) -> bool:
        return sk(name) in self._data

    def get_raw(self, full_key: str) -> Any:
        return self._data.get(full_key)

    def set_raw(self, full_key: str, value: Any) -> None:
        self._data[full_key] = value

    @property
    def data(self) -> Dict[str, Any]:
        """内部辞書への直接アクセス（テスト用）。"""
        return self._data


# ---------------------------------------------------------------------------
# デフォルトストアインスタンス（Streamlit環境用）
# ---------------------------------------------------------------------------
_default_store: AnalysisStore | None = None


def get_store() -> AnalysisStore:
    """現在のグローバルストアインスタンスを取得する。"""
    global _default_store
    if _default_store is None:
        _default_store = StreamlitStore()
    return _default_store


def set_store(store: AnalysisStore) -> None:
    """グローバルストアインスタンスを差し替える（テスト用）。"""
    global _default_store
    _default_store = store
