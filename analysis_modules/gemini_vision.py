"""
analysis_modules/gemini_vision.py — Gemini 視覚解析ロジック（UI非依存）
=====================================================================
§9 Gemini 視覚ルートの純粋な API 通信・ファイル処理ロジック。
st.write / st.error / st.session_state に依存しない。

結果・ログ・エラーは戻り値として返す。
"""
from __future__ import annotations

import io
import logging
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger("analysis")


def get_mime_type(filename: str) -> str:
    """ファイル拡張子から MIME タイプを判定する。"""
    ext = filename.lower()
    if ext.endswith(".xlsx"):
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    elif ext.endswith(".xls"):
        return "application/vnd.ms-excel"
    elif ext.endswith(".csv"):
        return "text/csv"
    elif ext.endswith(".pdf"):
        return "application/pdf"
    return "application/octet-stream"


class GeminiVisionResult:
    """gemini_vision_parse_core の戻り値。"""
    __slots__ = ("report_text", "log_messages", "warnings", "errors", "success")

    def __init__(self):
        self.report_text: str = ""
        self.log_messages: List[str] = []
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.success: bool = False


def gemini_vision_parse_core(
    file_bytes: bytes,
    filename: str,
    api_key: str = "",
) -> GeminiVisionResult:
    """
    Gemini API (AI Studio / File API) でファイルを視覚解析する純粋ロジック。

    セッション状態の更新は行わず、結果を GeminiVisionResult で返す。
    呼び出し元（UI層）が st.write / _set() 等で表示・永続化する。

    Args:
        file_bytes: ファイルのバイト列
        filename: 元ファイル名
        api_key: GEMINI_API_KEY（空の場合は環境変数から取得）

    Returns:
        GeminiVisionResult
    """
    from google.genai import Client

    result = GeminiVisionResult()

    result.log_messages.append(
        f"AI Studio API に {len(file_bytes):,} bytes を送信準備中…"
    )

    # --- 1. APIキー取得 ---
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        result.errors.append("GEMINI_API_KEY が .env に設定されていません")
        return result

    try:
        client = Client(api_key=api_key)
        result.log_messages.append("AI Studio クライアント初期化成功")
    except Exception as e:
        result.errors.append(f"Gemini クライアント初期化失敗: {e}")
        return result

    _lower = filename.lower()
    _is_excel = _lower.endswith(".xlsx") or _lower.endswith(".xls")
    tmp_path = None

    try:
        # --- 2. アップロード用ファイルの準備 ---
        if _is_excel:
            result.log_messages.append(
                "Excel → CSV テキストに変換中（全シート）…"
            )
            xls = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, header=None)
            csv_parts = []
            start_time = time.time()
            timeout_sec = 90
            timed_out = False
            for sheet_name, df in xls.items():
                if time.time() - start_time > timeout_sec:
                    timed_out = True
                    result.warnings.append(
                        "Excelの読み取りに時間がかかりすぎたため、一部のシートのみで解析を続行します。"
                    )
                    break
                csv_parts.append(f"==== SHEET NAME: {sheet_name} ====")
                row_count = len(df)
                if row_count <= 1000:
                    csv_parts.append(df.to_csv(index=False))
                else:
                    csv_parts.append(df.head(100).to_csv(index=False))
                    csv_parts.append(
                        f"... (中略: このシートは計 {row_count} 行のデータシートです) ..."
                    )
            csv_text = "\n".join(csv_parts)
            result.log_messages.append(
                f"変換完了 ({len(xls)} シート, {len(csv_text):,} 文字)"
            )

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".csv", mode="w", encoding="utf-8-sig"
            ) as tmp:
                tmp.write(csv_text)
                tmp_path = tmp.name
            upload_mime = "text/csv"
            data_note = (
                f"※ このデータは元々 Excel ファイル「{filename}」の全シートを "
                "CSV に変換したものです。シート区切りは '==== SHEET NAME: <名前> ====' "
                "で示されています。\n\n"
            )
            if timed_out:
                data_note += (
                    "※ 変換が長時間化したため、一部シートのみで解析しています。\n\n"
                )
        else:
            suffix = os.path.splitext(filename)[1] or ".bin"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            upload_mime = get_mime_type(filename)
            data_note = ""

        result.log_messages.append("Google サーバーへファイルをアップロード中…")
        uploaded_file = client.files.upload(
            file=tmp_path, config={"mime_type": upload_mime}
        )
        result.log_messages.append(
            f"アップロード成功！ (URI: {uploaded_file.uri})"
        )

        # --- 3. 軍師の解析スタート ---
        prompt = (
            "あなたは最強の軍師であり、データサイエンスの専門家です。\n"
            + data_note
            + "この資料ファイルを分析し、以下の2つを出力してください。\n\n"
            "【1. header_idx (JSON)】\n"
            "Pandas read_excel / read_csv で使うべきヘッダ行番号(0始まり)。\n"
            "複数シートがある場合はシート名をキーにした辞書形式で指定。\n"
            "セル結合・階層ヘッダがある場合はリストで複数行を指定。\n\n"
            "【2. 視覚コンテキストレポート】\n"
            "以下を網羅的に記述すること:\n"
            "- シート全体のレイアウト構造（データ範囲、タイトル行、注釈行の位置）\n"
            "- 複数シートがあればシート間の関係性の推定\n"
            "- 列の意味・単位の推定\n"
            "- データの主題（何のデータか）\n"
            "- ASR (年齢調整罹患率/死亡率) 等の率指標が存在するか否か\n"
            "- 数値列のスケール感（千人単位？率？実数？）\n\n"
            "出力フォーマット:\n"
            "```json\n{\"header_idx\": <int or dict[str,int|list]>}\n```\n"
            "---\n"
            "【視覚コンテキストレポート】\n"
            "（上記の項目について自由記述）"
        )

        response = client.models.generate_content(
            model=os.getenv("VISION_MODEL", "gemini-3.1-flash-lite"),
            contents=[uploaded_file, prompt],
        )

        # --- 4. Google サーバー上のファイルを削除 ---
        try:
            client.files.delete(name=uploaded_file.name)
        except Exception:
            pass

        report_text = response.text if response.text else ""

        if report_text:
            result.log_messages.append(
                f"Gemini 視覚レポート取得成功 ({len(report_text):,} 文字)"
            )
            result.report_text = report_text
            result.success = True
            logger.info(
                f"Gemini visual context: {len(report_text)} chars for {filename}"
            )
        else:
            result.warnings.append(
                f"Gemini から空の応答が返されました ({filename})"
            )

        return result

    except Exception as e:
        err_msg = f"Gemini 視覚解析失敗 [{filename}]: {e}"
        result.errors.append(err_msg)
        logger.warning(err_msg)
        return result
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
