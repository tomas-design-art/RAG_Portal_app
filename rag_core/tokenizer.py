"""
rag_core/tokenizer.py
=====================
日本語トークナイザ（BM25 用）。

- Janome を用いて名詞・動詞・形容詞・副詞のみを抽出し、基本形に正規化する。
- 1 文字のひらがな・ありがちな汎用語をストップワードとして除去する。
- `Tokenizer()` は初期化コストが大きいためモジュールレベルでシングルトン化。
- Janome が import できない環境では、空白分割にフォールバックする。

設定 `BM25_TOKENIZER` (`rag_core.config`) によって挙動を切り替える:
    - "janome"     : Janome を用いた日本語トークナイズ（既定）
    - "whitespace" : 旧来の str.split() 互換挙動
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, List

logger = logging.getLogger("rag_core.tokenizer")

# 抽出対象の品詞（Janomeの大分類）
_TARGET_POS_PREFIXES = ("名詞", "動詞", "形容詞", "副詞")

# ノイズになりやすい品詞細分類（除外）
_EXCLUDED_POS_DETAILS = {
    "非自立",
    "代名詞",
    "数",
    "接尾",
    "接続詞的",
    "副詞可能",
}

# 汎用的に頻出してスコアを歪めやすい語
_STOPWORDS = {
    "こと", "もの", "それ", "これ", "あれ", "ため", "よう", "とき",
    "とおり", "とおりに", "うえ", "うち", "ほう", "ところ",
    "する", "なる", "ある", "いる", "おる", "できる", "なる",
    "の", "が", "を", "に", "へ", "と", "より", "から", "まで",
    "は", "も", "や", "か", "ね", "よ", "わ", "ぞ", "さ",
    "です", "ます", "だ", "である",
}

# 半角/全角の記号類
_SYMBOL_RE = re.compile(
    r"[\s\u3000\.,。、!?！？:：;；'\"`´‘’“”\(\)\[\]\{\}<>《》【】「」『』"
    r"\-\—\–\_\/\\\|\*\+=~\^\$#@&%]"
)


class _JanomeWrapper:
    """Janome の Tokenizer をシングルトンで保持する。"""

    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            try:
                from janome.tokenizer import Tokenizer  # type: ignore
                cls._instance = Tokenizer()
                logger.info("Janome Tokenizer を初期化しました。")
            except Exception as e:  # pragma: no cover - 環境依存
                logger.warning(f"Janome 初期化失敗。空白分割にフォールバック: {e}")
                cls._instance = False  # 失敗マーク
        return cls._instance


def _is_meaningful(token_surface: str) -> bool:
    """1文字以下や記号のみのトークンを除外する。"""
    if not token_surface:
        return False
    if len(token_surface) <= 1 and not re.match(r"[一-龥]", token_surface):
        # 漢字1文字は許容、ひらがな1文字は除外
        return False
    if _SYMBOL_RE.fullmatch(token_surface):
        return False
    if token_surface in _STOPWORDS:
        return False
    return True


def tokenize_ja(text: str) -> List[str]:
    """日本語テキストを BM25 向けにトークン化する。

    - Janome 利用可能時: 名詞/動詞/形容詞/副詞の基本形を抽出
    - 不可時: 空白/記号分割にフォールバック
    """
    if not text:
        return []

    janome = _JanomeWrapper.get()
    if not janome:
        return tokenize_whitespace(text)

    tokens: List[str] = []
    try:
        for tok in janome.tokenize(text):
            pos_parts = tok.part_of_speech.split(",")
            major = pos_parts[0] if pos_parts else ""
            sub = pos_parts[1] if len(pos_parts) > 1 else ""

            if not major.startswith(_TARGET_POS_PREFIXES):
                continue
            if sub in _EXCLUDED_POS_DETAILS:
                continue

            base = getattr(tok, "base_form", None) or tok.surface
            if base == "*" or not base:
                base = tok.surface

            base = base.strip().lower()
            if _is_meaningful(base):
                tokens.append(base)
    except Exception as e:  # pragma: no cover
        logger.warning(f"Janome トークナイズ中に例外。フォールバック: {e}")
        return tokenize_whitespace(text)

    return tokens


def tokenize_whitespace(text: str) -> List[str]:
    """旧来互換: 記号/空白で分割するだけのトークナイザ。"""
    if not text:
        return []
    parts = _SYMBOL_RE.split(text)
    return [p.lower() for p in parts if p]


def get_tokenizer(name: str | None = None):
    """設定名からトークナイザ関数を返す。

    name:
        "janome"     -> tokenize_ja
        "whitespace" -> tokenize_whitespace
        None         -> config.BM25_TOKENIZER に従う
    """
    if name is None:
        try:
            from rag_core.config import BM25_TOKENIZER as _n
            name = _n
        except Exception:
            name = "janome"

    if name == "whitespace":
        return tokenize_whitespace
    return tokenize_ja


def tokenize_corpus(texts: Iterable[str]) -> List[List[str]]:
    """複数テキストを一括でトークン化する（キャッシュ生成用）。"""
    tok = get_tokenizer()
    return [tok(t) for t in texts]


__all__ = [
    "tokenize_ja",
    "tokenize_whitespace",
    "get_tokenizer",
    "tokenize_corpus",
]
