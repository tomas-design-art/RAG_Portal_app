"""
rag_compare.py — RAG比較・照合・補強モジュール
================================================
解析結果（数値根拠）と社内RAGの知見（文献/計画/事例）を
**完全分離アーキテクチャ** で統合し、比較・検討・整合性評価・方針提案を行う。

禁止事項:
  - データ結合・DB統合・指標融合は一切行わない
  - RAGは比較・照合・補強のみで使用する
  - 既存 metric / segment / axis / evidence_level ロジックの変更禁止

公開API:
  compare_analysis_with_rag(result, intent, question) -> dict
    戻り値に以下のキーを含む:
      - rag_evidence     : RAGから取得した根拠情報リスト
      - rag_consistency  : 解析結果とRAG知見の整合性評価
      - integrated_insight : 統合インサイト（比較・検討・方針提案）
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("rag_compare")


# ---------------------------------------------------------------------------
# 公開API
# ---------------------------------------------------------------------------

def compare_analysis_with_rag(
    result: Dict[str, Any],
    intent: str,
    question: str = "",
) -> Dict[str, Any]:
    """解析結果とRAG知見を比較・照合・補強する。

    RAGと解析エンジンは完全分離。データ結合・DB統合・指標融合は一切行わない。
    RAGは比較・照合・補強のみで使用する。

    Args:
        result  : _execute_query_plan() の戻り値（解析facts）
        intent  : クエリプランの intent
        question: ユーザーの元質問

    Returns:
        dict with keys:
          rag_evidence        — RAGから取得した根拠情報
          rag_consistency     — 整合性評価（一致/矛盾/不明）
          integrated_insight  — 統合インサイト（方針提案含む）
    """
    output = {
        "rag_evidence": [],
        "rag_consistency": {
            "status": "unavailable",
            "matched": [],
            "conflicts": [],
            "unknowns": [],
        },
        "integrated_insight": "",
    }

    # --- 1. RAG DB 利用可能チェック ---
    try:
        from rag_direct import direct_ask, _ensure_db, _state
        _ensure_db()
        if _state.get("db") is None:
            output["rag_consistency"]["status"] = "db_not_available"
            output["integrated_insight"] = (
                "社内RAGのベクトルDBが未構築のため、RAG知識との統合ができません。"
                "DB管理画面からインデックスを構築してください。"
            )
            return output
    except Exception as e:
        logger.warning("RAG module unavailable: %s", e)
        output["rag_consistency"]["status"] = "module_error"
        output["integrated_insight"] = f"RAGモジュールの読み込みに失敗しました: {e}"
        return output

    # --- 2. 解析サマリ構築 ---
    analysis_summary = _build_analysis_summary(result, intent)

    # --- 3. RAG 検索クエリ生成 ---
    queries = _build_compare_queries(result, intent, question)
    if not queries:
        output["rag_consistency"]["status"] = "no_queries"
        output["integrated_insight"] = "比較用のRAG検索クエリを生成できませんでした。"
        return output

    # --- 4. RAG 検索実行 ---
    rag_results = _search_rag(queries)
    if not rag_results:
        output["rag_consistency"]["status"] = "no_results"
        output["integrated_insight"] = (
            "社内RAGから関連する文書が見つかりませんでした。"
            "社内文書にマッチする資料がない可能性があります。"
        )
        return output

    # --- 5. RAG evidence 構築 ---
    output["rag_evidence"] = _extract_evidence(rag_results)

    # --- 6. LLM で整合性評価 + 統合インサイト生成 ---
    rag_context = _format_rag_context(rag_results)
    consistency, insight = _evaluate_and_integrate(
        analysis_summary, rag_context, intent, question,
    )
    output["rag_consistency"] = consistency
    output["integrated_insight"] = insight

    return output


# ---------------------------------------------------------------------------
# 内部ヘルパー
# ---------------------------------------------------------------------------

def _build_analysis_summary(result: Dict[str, Any], intent: str) -> str:
    """解析 result からLLMに渡す比較用サマリを構築する。"""
    parts: List[str] = []

    # 使用指標
    sel = result.get("selected_metric") or {}
    if sel:
        parts.append(f"使用指標: {sel.get('col', '不明')} (タイプ: {sel.get('type', '不明')})")
    elif result.get("used_value_col"):
        parts.append(f"使用指標: {result['used_value_col']}")

    # 根拠レベル
    ev = result.get("strategy_evidence_level", "")
    if ev:
        parts.append(f"根拠レベル: {ev}")

    # TOP N ランキング
    topn = result.get("python_topn") or []
    if topn:
        top_items = [
            f"{r.get('label', '?')}={r.get('value', '?')}"
            for r in topn[:5]
        ]
        parts.append(f"TOP結果: {', '.join(top_items)}")

    # 年次推移
    trend = result.get("python_trend") or {}
    if trend:
        for series_name, points in trend.items():
            if points:
                years = [str(p.get("year", "")) for p in points if p.get("year")]
                if years:
                    parts.append(f"推移期間({series_name}): {years[0]}〜{years[-1]}")
            break

    # 年
    year_used = result.get("year_used")
    if year_used:
        parts.append(f"対象年: {year_used}")

    # トレンドfacts
    trend_facts = result.get("trend_facts") or {}
    byt = trend_facts.get("by_year_total", [])
    if byt:
        first = byt[0] if byt else {}
        last = byt[-1] if byt else {}
        parts.append(
            f"年次推移: {first.get('year', '?')}年={first.get('value', '?')} → "
            f"{last.get('year', '?')}年={last.get('value', '?')}"
        )

    # セグメントfacts
    seg_facts = result.get("segment_facts") or {}
    segments = seg_facts.get("segments", [])
    if segments:
        seg_names = [s.get("label", s.get("name", "?")) for s in segments[:5]]
        parts.append(f"主要セグメント: {', '.join(seg_names)}")

    # 戦略facts
    strat_facts = result.get("strategy_facts") or []
    if strat_facts:
        fact_strs = []
        for sf in strat_facts[:3]:
            if isinstance(sf, dict):
                fact_strs.append(
                    f"{sf.get('label', '?')}: {sf.get('value', '?')}"
                )
            else:
                fact_strs.append(str(sf))
        parts.append(f"戦略ファクト: {', '.join(fact_strs)}")

    # intent
    intent_labels = {
        "trend_summary": "傾向・推移分析",
        "persona_segment": "セグメント分析",
        "strategy_suggest": "施策・戦略提案",
        "general_analysis": "汎用分析",
    }
    parts.append(f"分析モード: {intent_labels.get(intent, intent)}")

    return "\n".join(parts) if parts else "（解析サマリなし）"


def _build_compare_queries(
    result: Dict[str, Any],
    intent: str,
    question: str,
) -> List[str]:
    """RAG比較用の検索クエリを生成する。"""
    queries: List[str] = []

    # ① ユーザー質問ベース
    if question:
        queries.append(question)

    # ② intent キーワード
    intent_kw = {
        "trend_summary": "傾向 推移 変化 実績",
        "persona_segment": "セグメント 分類 顧客層 対象者",
        "strategy_suggest": "施策 戦略 方針 計画 対策 目標",
        "general_analysis": "分析 評価 現状",
    }
    kw = intent_kw.get(intent, "分析 評価")

    # ③ 指標ベース
    metric_col = result.get("used_value_col", "")
    sel = result.get("selected_metric") or {}
    if sel:
        metric_col = sel.get("col", metric_col)

    if metric_col:
        queries.append(f"{metric_col} {kw}")

    # ④ TOP地域ベース
    topn = result.get("python_topn") or []
    top_labels = [r.get("label", "") for r in topn[:3] if r.get("label")]
    if top_labels:
        queries.append(f"{' '.join(top_labels[:2])} {kw}")

    # ⑤ 施策系の方針検索
    if intent == "strategy_suggest":
        queries.append("経営方針 事業計画 目標 KPI")
        if top_labels:
            queries.append(f"{top_labels[0]} 対策 計画 施策")

    return queries[:5]


def _search_rag(queries: List[str]) -> List[Dict[str, Any]]:
    """RAGに対して検索クエリを実行し、結果を返す。"""
    from rag_direct import direct_ask

    all_results: List[Dict[str, Any]] = []
    seen_sources: set = set()

    for q in queries:
        try:
            resp = direct_ask(question=q, mode="search")
            if resp and resp.get("status") in ("success", "cached"):
                # ソース重複を排除
                unique_sources = []
                for src in resp.get("sources", []):
                    doc = src.get("document", "")
                    if doc and doc not in seen_sources:
                        seen_sources.add(doc)
                        unique_sources.append(src)

                all_results.append({
                    "query": q,
                    "answer": resp.get("answer", ""),
                    "sources": unique_sources,
                })
        except Exception as e:
            logger.warning("RAG search failed for '%s': %s", q, e)
            continue

    return all_results


def _extract_evidence(rag_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """RAG検索結果からエビデンス（根拠情報）を抽出する。"""
    evidence: List[Dict[str, Any]] = []
    seen: set = set()

    for rr in rag_results:
        for src in rr.get("sources", []):
            doc = src.get("document", "")
            if doc in seen:
                continue
            seen.add(doc)

            from pathlib import Path
            fname = Path(doc).name if doc else "不明"
            evidence.append({
                "document": doc,
                "filename": fname,
                "page": src.get("page"),
                "context_text": src.get("context_text", ""),
                "query": rr.get("query", ""),
            })

    return evidence[:10]  # 最大10件


def _format_rag_context(rag_results: List[Dict[str, Any]]) -> str:
    """RAG検索結果をLLMに渡すコンテキスト文字列にフォーマットする。"""
    parts: List[str] = []
    for rr in rag_results:
        parts.append(
            f"【検索クエリ】{rr['query']}\n"
            f"【RAG回答】{rr['answer'][:800]}"
        )
    return "\n---\n".join(parts)


def _evaluate_and_integrate(
    analysis_summary: str,
    rag_context: str,
    intent: str,
    question: str,
) -> tuple:
    """LLMを使って整合性評価 + 統合インサイトを生成する。

    Returns:
        (consistency_dict, integrated_insight_str)
    """
    from langchain_openai import ChatOpenAI
    from dotenv import load_dotenv
    load_dotenv()

    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

        prompt = (
            "あなたはデータ解析結果と社内資料を比較・照合・補強する専門家です。\n"
            "以下の **解析結果サマリ** と **社内RAG検索結果** を比較し、\n"
            "3つの出力を JSON で返してください。\n\n"
            "【重要ルール】\n"
            "- データ結合・DB統合・指標融合は禁止。比較・照合・補強のみ行うこと。\n"
            "- 解析の数値を変更してはならない。RAGの情報はあくまで「参照」として扱うこと。\n"
            "- 推測禁止。裏付けが取れない場合は「不明」と明記すること。\n\n"
            f"【ユーザー質問】\n{question}\n\n"
            f"【解析結果サマリ】\n{analysis_summary}\n\n"
            f"【社内RAG検索結果】\n{rag_context}\n\n"
            "以下のJSONフォーマットで返してください（```json```で囲むこと）:\n"
            "{\n"
            '  "consistency": {\n'
            '    "status": "consistent|partial|inconsistent|unknown",\n'
            '    "matched": [\n'
            '      {"point": "一致点の説明", "source": "出典ファイル名", "quote": "引用"}\n'
            "    ],\n"
            '    "conflicts": [\n'
            '      {"point": "矛盾点の説明", "analysis_value": "解析の値", "rag_value": "RAGの値"}\n'
            "    ],\n"
            '    "unknowns": [\n'
            '      {"point": "判定不能な点", "reason": "理由"}\n'
            "    ]\n"
            "  },\n"
            '  "integrated_insight": "解析結果（数値根拠）とRAG知見（文献/計画/事例）を統合した方針提案・比較検討のテキスト（Markdown形式、300〜600字程度）"\n'
            "}\n\n"
            "ルール:\n"
            "- consistency.status は matched が多ければ consistent、conflicts 多ければ inconsistent、"
            "半々なら partial、情報不足なら unknown\n"
            "- integrated_insight には以下を含めること:\n"
            "  1. データ分析で判明した事実の要約\n"
            "  2. 社内資料との照合結果（一致点・矛盾点）\n"
            "  3. 両方を踏まえた方針提案・施策案\n"
            "  4. RAG根拠の出典\n"
            "- 解析の数値はそのまま引用し、RAGの情報は「社内資料によると」等で区別すること\n"
        )

        resp = llm.invoke([
            {"role": "system", "content":
             "あなたはデータの比較・照合を行う専門家です。JSONのみ出力してください。"},
            {"role": "user", "content": prompt},
        ])

        raw = resp.content.strip()
        if "```" in raw:
            m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            raw = m.group(1).strip() if m else "{}"

        parsed = json.loads(raw)

        consistency = parsed.get("consistency", {})
        # status を正規化
        if "status" not in consistency:
            consistency["status"] = "unknown"
        consistency.setdefault("matched", [])
        consistency.setdefault("conflicts", [])
        consistency.setdefault("unknowns", [])

        insight = parsed.get("integrated_insight", "")
        if not insight:
            insight = "統合インサイトの生成に失敗しました。"

        return consistency, insight

    except Exception as e:
        logger.warning("RAG compare LLM evaluation failed: %s", e)
        return (
            {
                "status": "error",
                "matched": [],
                "conflicts": [],
                "unknowns": [{"point": "LLM評価失敗", "reason": str(e)}],
            },
            f"LLMによる統合インサイト生成に失敗しました: {e}",
        )


# ---------------------------------------------------------------------------
# フォーマットヘルパー（app.py / analysis.py から呼び出し用)
# ---------------------------------------------------------------------------

def format_rag_compare_section(compare_result: Dict[str, Any]) -> str:
    """compare_analysis_with_rag の結果をMarkdownセクションにフォーマットする。

    3セクション構成:
      1. RAGエビデンス（根拠情報）
      2. 整合性評価
      3. 統合インサイト
    """
    lines: List[str] = []

    # === セクション1: RAGエビデンス ===
    lines.append("\n\n---\n### 📚 RAGエビデンス（社内知見からの根拠）\n")
    evidence = compare_result.get("rag_evidence", [])
    if evidence:
        for i, ev in enumerate(evidence, 1):
            fname = ev.get("filename", "不明")
            page = ev.get("page")
            page_str = f" (p.{page + 1})" if page is not None else ""
            lines.append(f"**{i}. {fname}{page_str}**")
            ctx = ev.get("context_text", "")
            if ctx:
                # 長すぎる場合は切り詰め
                lines.append(f"> {ctx[:300]}{'…' if len(ctx) > 300 else ''}\n")
            query = ev.get("query", "")
            if query:
                lines.append(f"  - 検索クエリ: {query}\n")
    else:
        lines.append("関連する社内文書は見つかりませんでした。\n")

    # === セクション2: 整合性評価 ===
    lines.append("\n### 🔍 RAG整合性評価\n")
    consistency = compare_result.get("rag_consistency", {})
    status = consistency.get("status", "unknown")
    status_labels = {
        "consistent": "✅ 整合（社内資料と一致）",
        "partial": "⚠️ 部分一致（一部矛盾あり）",
        "inconsistent": "❌ 不整合（矛盾あり）",
        "unknown": "❓ 判定不能（情報不足）",
        "db_not_available": "⚠️ RAG DB未構築",
        "module_error": "⚠️ RAGモジュールエラー",
        "no_queries": "⚠️ 検索クエリ生成不可",
        "no_results": "⚠️ 検索結果なし",
        "error": "⚠️ 評価エラー",
        "unavailable": "⚠️ 利用不可",
    }
    lines.append(f"**ステータス:** {status_labels.get(status, status)}\n")

    matched = consistency.get("matched", [])
    if matched:
        lines.append("#### ✅ 一致点\n")
        for m in matched:
            if isinstance(m, dict):
                lines.append(f"- {m.get('point', '')}")
                if m.get("source"):
                    lines.append(f"  - 出典: {m['source']}")
                if m.get("quote"):
                    lines.append(f"  - > {m['quote'][:200]}")
            else:
                lines.append(f"- {m}")

    conflicts = consistency.get("conflicts", [])
    if conflicts:
        lines.append("\n#### ⚠️ 矛盾点\n")
        for c in conflicts:
            if isinstance(c, dict):
                lines.append(f"- {c.get('point', '')}")
                if c.get("analysis_value"):
                    lines.append(f"  - 解析結果: {c['analysis_value']}")
                if c.get("rag_value"):
                    lines.append(f"  - 社内資料: {c['rag_value']}")
            else:
                lines.append(f"- {c}")

    unknowns = consistency.get("unknowns", [])
    if unknowns:
        lines.append("\n#### ❓ 補強が必要な情報\n")
        for u in unknowns:
            if isinstance(u, dict):
                lines.append(f"- {u.get('point', '')}")
                if u.get("reason"):
                    lines.append(f"  - 理由: {u['reason']}")
            else:
                lines.append(f"- {u}")

    # === セクション3: 統合インサイト ===
    lines.append("\n### 💡 統合インサイト（解析×RAG知見）\n")
    insight = compare_result.get("integrated_insight", "")
    if insight:
        lines.append(insight)
    else:
        lines.append("統合インサイトを生成できませんでした。")

    return "\n".join(lines)
