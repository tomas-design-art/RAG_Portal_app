"""
rag_core/answerer.py
====================
回答生成処理（LLM Chain + 根拠提示）。
utils.py の get_llm_response() を移植・拡張。
SPEC §6 に準拠: 結論・要点・根拠（文書名+ページ+引用）・詳細。
"""

import logging
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain.chains import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain

from rag_core.config import (
    MODEL,
    TEMPERATURE,
    SEARCH_MODE_ALL,
    SYSTEM_PROMPT_CREATE_INDEPENDENT_TEXT,
    SYSTEM_PROMPT_DOC_SEARCH,
    SYSTEM_PROMPT_INQUIRY,
    SYSTEM_PROMPT_DEEP_SEARCH,
    SYSTEM_PROMPT_DEEP_INQUIRY,
)
from rag_core.retriever import rerank_docs_by_search_mode

logger = logging.getLogger("rag_core.answerer")


def generate_answer(
    question: str,
    retriever,
    chat_history: List = None,
    mode: str = "inquiry",
    search_mode: str = SEARCH_MODE_ALL,
) -> Dict[str, Any]:
    """
    RAG回答を生成する。

    Args:
        question: ユーザーの質問
        retriever: ベクトルストアのretriever
        chat_history: 会話履歴（LLM用）
        mode: "search"（社内文書検索）または "inquiry"（社内問い合わせ）

    Returns:
        dict:
            - answer: str  回答テキスト
            - context: List[Document]  参照ドキュメント
            - sources: List[dict]  根拠情報（文書名・ページ・引用）
            - chat_history: List  更新された会話履歴
    """
    if chat_history is None:
        chat_history = []

    llm = ChatOpenAI(model_name=MODEL, temperature=TEMPERATURE)

    # 独立テキスト生成プロンプト
    question_generator_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT_CREATE_INDEPENDENT_TEXT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # モード別回答プロンプト
    # deep_search: fetch_k=60 で広く候補を取得し、詳細引用・論点整理を指示するプロンプト
    # deep_inquiry: 同上 + 条件分岐・追加確認を含む深い分析プロンプト
    if mode == "search":
        answer_template = SYSTEM_PROMPT_DOC_SEARCH
    elif mode == "deep_search":
        answer_template = SYSTEM_PROMPT_DEEP_SEARCH
    elif mode == "deep_inquiry":
        answer_template = SYSTEM_PROMPT_DEEP_INQUIRY
    else:
        answer_template = SYSTEM_PROMPT_INQUIRY

    question_answer_prompt = ChatPromptTemplate.from_messages([
        ("system", answer_template),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # Chain構築
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, question_generator_prompt
    )
    question_answer_chain = create_stuff_documents_chain(llm, question_answer_prompt)
    # 実行
    # 1) 履歴考慮リトリーバで候補取得
    # 2) search_mode に応じたソフト優先並べ替え
    # 3) 並べ替え後の context を使って回答生成
    context_docs = history_aware_retriever.invoke({
        "input": question,
        "chat_history": chat_history,
    })
    context_docs = rerank_docs_by_search_mode(context_docs, search_mode)

    answer_text = question_answer_chain.invoke({
        "input": question,
        "chat_history": chat_history,
        "context": context_docs,
    })

    # 会話履歴更新
    updated_history = chat_history + [
        HumanMessage(content=question),
        answer_text,
    ]

    # 根拠情報を構造化（SPEC §6.1）
    sources = _extract_sources(context_docs)

    # 文脈が取得できない場合は一般知識での補完回答を返さない。
    if not context_docs:
        return {
            "answer": "回答に必要な社内情報が見つかりませんでした。質問を具体化するか、対象文書を追加してください。",
            "context": [],
            "sources": [],
            "chat_history": updated_history,
            "retrieved_count": 0,
            "unique_sources": 0,
        }

    # 開発者デバッグ用: 取得チャンク数・ユニークソース数
    retrieved_count = len(context_docs)
    unique_sources_count = len({d.metadata.get("source", "") for d in context_docs})

    return {
        "answer":           answer_text,
        "context":          context_docs,
        "sources":          sources,
        "chat_history":     updated_history,
        "retrieved_count":  retrieved_count,
        "unique_sources":   unique_sources_count,
    }


def _extract_sources(context_docs: List[Document]) -> List[Dict[str, Any]]:
    """
    参照ドキュメントから根拠情報（文書名・ページ・引用・前後文脈）を抽出する。

    返す辞書:
        document     : str  - metadata["source"] のファイルパス
        page         : int  - PDFのページ番号（None の場合あり）
        quote        : str  - 先頭 150 文字の短い引用（回答テキスト内表示用）
        context_text : str  - 先頭 500 文字の文脈テキスト（expander 表示用）
    """
    sources = []
    seen = set()
    for doc in context_docs:
        source_path = doc.metadata.get("source", "不明")
        page = doc.metadata.get("page")

        # 短い引用（先頭 150 文字・LLM回答テキスト補助用）
        quote = doc.page_content[:150].strip()
        if quote and len(doc.page_content) > 150:
            quote += "..."

        # 前後文脈テキスト（先頭 500 文字・expander 表示用）
        context_text = doc.page_content[:500].strip()
        if len(doc.page_content) > 500:
            context_text += "..."

        # 重複防止キー（同一ソース+同一ページは 1 件のみ）
        key = f"{source_path}|{page}"
        if key in seen:
            continue
        seen.add(key)

        sources.append({
            "document":     source_path,
            "page":         page,
            "quote":        quote,
            "context_text": context_text,
        })

    return sources


async def generate_answer_stream(
    question: str,
    retriever,
    chat_history: List = None,
    mode: str = "inquiry",
    search_mode: str = SEARCH_MODE_ALL,
) -> AsyncGenerator[Tuple[str, Any], None]:
    """
    RAG 回答をトークン単位でストリーミング生成する。

    Yields:
        ("token",   str)        — LLM が出力したテキストチャンク
        ("sources", list)       — 参照文書リスト（ストリーム完了後に1回）
        ("done",    None)       — 終端シグナル
        ("error",   str)        — エラーメッセージ（例外時）
    """
    if chat_history is None:
        chat_history = []

    llm = ChatOpenAI(model_name=MODEL, temperature=TEMPERATURE, streaming=True)

    question_generator_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT_CREATE_INDEPENDENT_TEXT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    if mode == "search":
        answer_template = SYSTEM_PROMPT_DOC_SEARCH
    elif mode == "deep_search":
        answer_template = SYSTEM_PROMPT_DEEP_SEARCH
    elif mode == "deep_inquiry":
        answer_template = SYSTEM_PROMPT_DEEP_INQUIRY
    else:
        answer_template = SYSTEM_PROMPT_INQUIRY

    question_answer_prompt = ChatPromptTemplate.from_messages([
        ("system", answer_template),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, question_generator_prompt
    )
    question_answer_chain = create_stuff_documents_chain(llm, question_answer_prompt)

    # ドキュメント取得（LangChain の ainvoke はスレッドフォールバック付き）
    try:
        context_docs = await history_aware_retriever.ainvoke({
            "input": question,
            "chat_history": chat_history,
        })
    except Exception as e:
        logger.exception("generate_answer_stream: retriever 失敗")
        yield ("error", str(e))
        return

    context_docs = rerank_docs_by_search_mode(context_docs, search_mode)

    if not context_docs:
        yield ("token", "回答に必要な社内情報が見つかりませんでした。質問を具体化するか、対象文書を追加してください。")
        yield ("sources", [])
        yield ("done", None)
        return

    sources = _extract_sources(context_docs)

    try:
        async for chunk in question_answer_chain.astream({
            "input": question,
            "chat_history": chat_history,
            "context": context_docs,
        }):
            # create_stuff_documents_chain + StrOutputParser は str を yield する
            text = chunk.content if hasattr(chunk, "content") else str(chunk)
            if text:
                yield ("token", text)
    except Exception as e:
        logger.exception("generate_answer_stream: LLM ストリーム失敗")
        yield ("error", str(e))
        return

    yield ("sources", sources)
    yield ("done", None)
