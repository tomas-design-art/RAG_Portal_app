"use client";

import { useState, useCallback } from "react";
import { apiPost, apiPostForm } from "@/lib/api";

/* ------------------------------------------------------------------ */
/* Types                                                               */
/* ------------------------------------------------------------------ */
interface ColumnMapping {
  original_name: string;
  semantic_name: string;
  role: string;
}

interface MappingResult {
  session_id: string;
  filename: string;
  kind: string;
  sheets: string[];
  mapping: {
    subject: string;
    region: string;
    period: string;
    unit: string;
    summary: string;
    confidence: string;
  };
  columns: ColumnMapping[];
  merge_judgment: {
    same_theme: boolean;
    mergeable: boolean;
    merge_strategy: string;
    notes: string;
  } | null;
  vision_report: string;
  logs: string[];
  warnings: string[];
}

interface DataFacts {
  total_rows: number;
  columns: string[];
  numeric_columns: string[];
  summary_stats: Record<string, Record<string, number | null>>;
  top_values: Record<string, unknown>[];
  intent: string;
}

interface ExecuteResult {
  session_id: string;
  report: string;
  data_facts: DataFacts;
  warnings: string[];
}

const ROLE_OPTIONS = [
  { value: "axis", label: "🏷️ 軸（地域・年次・分類）" },
  { value: "metric", label: "📊 指標（数値列）" },
  { value: "id", label: "🔑 ID・コード" },
  { value: "filter", label: "🔍 フィルタ" },
  { value: "unknown", label: "❓ 不明" },
];

/* ------------------------------------------------------------------ */
/* Component                                                           */
/* ------------------------------------------------------------------ */
export default function AnalysisPage() {
  // Phase states
  const [phase, setPhase] = useState<"upload" | "mapping" | "execute" | "result">("upload");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Upload state
  const [file, setFile] = useState<File | null>(null);

  // Mapping state
  const [mappingResult, setMappingResult] = useState<MappingResult | null>(null);
  const [columns, setColumns] = useState<ColumnMapping[]>([]);

  // Execute state
  const [question, setQuestion] = useState("");
  const [executeResult, setExecuteResult] = useState<ExecuteResult | null>(null);

  /* ---- Upload handler ---- */
  const handleUpload = useCallback(async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await apiPostForm<MappingResult>("/api/analysis/suggest-mapping", form);
      setMappingResult(res);
      setColumns(res.columns.map((c) => ({ ...c })));
      setPhase("mapping");
    } catch (e) {
      setError(e instanceof Error ? e.message : "アップロードに失敗しました");
    } finally {
      setLoading(false);
    }
  }, [file]);

  /* ---- Role change handler ---- */
  const handleRoleChange = (idx: number, newRole: string) => {
    setColumns((prev) => {
      const next = [...prev];
      next[idx] = { ...next[idx], role: newRole };
      return next;
    });
  };

  /* ---- Semantic name change handler ---- */
  const handleNameChange = (idx: number, newName: string) => {
    setColumns((prev) => {
      const next = [...prev];
      next[idx] = { ...next[idx], semantic_name: newName };
      return next;
    });
  };

  /* ---- Execute handler ---- */
  const handleExecute = useCallback(async () => {
    if (!mappingResult || !question.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await apiPost<ExecuteResult>("/api/analysis/execute", {
        session_id: mappingResult.session_id,
        question: question.trim(),
        confirmed_columns: columns,
      });
      setExecuteResult(res);
      setPhase("result");
    } catch (e) {
      setError(e instanceof Error ? e.message : "解析に失敗しました");
    } finally {
      setLoading(false);
    }
  }, [mappingResult, question, columns]);

  /* ---- Reset ---- */
  const handleReset = () => {
    setPhase("upload");
    setFile(null);
    setMappingResult(null);
    setColumns([]);
    setQuestion("");
    setExecuteResult(null);
    setError("");
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold text-gray-800">📊 なんでも解析さん</h1>
        {phase !== "upload" && (
          <button
            onClick={handleReset}
            className="rounded-md border border-gray-300 px-4 py-2 text-sm text-gray-600 hover:bg-gray-50"
          >
            🔄 最初からやり直す
          </button>
        )}
      </div>

      {/* Progress indicator */}
      <div className="flex items-center gap-2 text-sm">
        {(["upload", "mapping", "execute", "result"] as const).map((step, i) => {
          const labels = ["① アップロード", "② マッピング確認", "③ 質問・実行", "④ 結果"];
          const active = step === phase;
          const done =
            (step === "upload" && phase !== "upload") ||
            (step === "mapping" && (phase === "execute" || phase === "result")) ||
            (step === "execute" && phase === "result");
          return (
            <span key={step} className="flex items-center gap-1">
              {i > 0 && <span className="text-gray-300">→</span>}
              <span
                className={`rounded-full px-3 py-1 ${active
                    ? "bg-blue-600 text-white"
                    : done
                      ? "bg-green-100 text-green-700"
                      : "bg-gray-100 text-gray-400"
                  }`}
              >
                {labels[i]}
              </span>
            </span>
          );
        })}
      </div>

      {/* Error */}
      {error && (
        <div className="rounded-md bg-red-50 border border-red-200 p-4 text-sm text-red-700">
          ⚠️ {error}
        </div>
      )}

      {/* Phase 1: Upload */}
      {phase === "upload" && (
        <div className="rounded-lg border border-gray-200 bg-white p-8 shadow-sm">
          <div className="flex flex-col items-center gap-4">
            <div className="flex h-24 w-24 items-center justify-center rounded-full bg-blue-50 text-4xl">
              📂
            </div>
            <p className="text-sm text-gray-600">
              Excel (.xlsx/.xls) または CSV ファイルをアップロードしてください
            </p>
            <input
              type="file"
              accept=".xlsx,.xls,.csv,.tsv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="text-sm text-gray-500 file:mr-4 file:rounded-md file:border-0 file:bg-blue-50 file:px-4 file:py-2 file:text-sm file:font-medium file:text-blue-700 hover:file:bg-blue-100"
            />
            {file && (
              <div className="text-center">
                <p className="text-sm font-medium text-gray-700">📄 {file.name}</p>
                <p className="text-xs text-gray-500">
                  {(file.size / 1024).toFixed(1)} KB
                </p>
                <button
                  onClick={handleUpload}
                  disabled={loading}
                  className="mt-3 rounded-md bg-blue-600 px-8 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:bg-gray-400"
                >
                  {loading ? "解析中…" : "AIマッピング推論を開始"}
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Phase 2: Mapping editor */}
      {phase === "mapping" && mappingResult && (
        <div className="space-y-4">
          {/* File info */}
          <div className="rounded-lg border border-gray-200 bg-white p-4 shadow-sm">
            <div className="grid grid-cols-2 gap-4 text-sm md:grid-cols-4">
              <div>
                <span className="text-gray-500">ファイル:</span>{" "}
                <span className="font-medium">{mappingResult.filename}</span>
              </div>
              <div>
                <span className="text-gray-500">対象:</span>{" "}
                <span className="font-medium">{mappingResult.mapping.subject}</span>
              </div>
              <div>
                <span className="text-gray-500">期間:</span>{" "}
                <span className="font-medium">{mappingResult.mapping.period}</span>
              </div>
              <div>
                <span className="text-gray-500">信頼度:</span>{" "}
                <span
                  className={`font-medium ${mappingResult.mapping.confidence === "high"
                      ? "text-green-600"
                      : mappingResult.mapping.confidence === "medium"
                        ? "text-yellow-600"
                        : "text-red-600"
                    }`}
                >
                  {mappingResult.mapping.confidence}
                </span>
              </div>
            </div>
            {mappingResult.mapping.summary && (
              <p className="mt-2 text-xs text-gray-600">
                {mappingResult.mapping.summary}
              </p>
            )}
          </div>

          {/* Mapping table */}
          <div className="rounded-lg border border-gray-200 bg-white shadow-sm">
            <div className="border-b border-gray-200 px-4 py-3">
              <h2 className="text-sm font-semibold text-gray-700">
                🗂️ 列マッピング — 各列の役割を確認・修正してください
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="bg-gray-50">
                  <tr>
                    <th className="px-4 py-2 text-left font-medium text-gray-600">#</th>
                    <th className="px-4 py-2 text-left font-medium text-gray-600">
                      元の列名
                    </th>
                    <th className="px-4 py-2 text-left font-medium text-gray-600">
                      意味名称
                    </th>
                    <th className="px-4 py-2 text-left font-medium text-gray-600">
                      役割
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {columns.map((col, idx) => (
                    <tr
                      key={idx}
                      className="border-t border-gray-100 hover:bg-gray-50"
                    >
                      <td className="px-4 py-2 text-gray-400">{idx + 1}</td>
                      <td className="px-4 py-2 font-mono text-xs text-gray-800">
                        {col.original_name}
                      </td>
                      <td className="px-4 py-2">
                        <input
                          value={col.semantic_name}
                          onChange={(e) => handleNameChange(idx, e.target.value)}
                          className="w-full rounded border border-gray-200 px-2 py-1 text-xs focus:border-blue-400 focus:outline-none"
                          placeholder="（自動推定）"
                        />
                      </td>
                      <td className="px-4 py-2">
                        <select
                          value={col.role}
                          onChange={(e) => handleRoleChange(idx, e.target.value)}
                          className="w-full rounded border border-gray-200 px-2 py-1 text-xs focus:border-blue-400 focus:outline-none"
                        >
                          {ROLE_OPTIONS.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Merge judgment */}
          {mappingResult.merge_judgment && (
            <div className="rounded-lg border border-yellow-200 bg-yellow-50 p-4">
              <h3 className="text-sm font-semibold text-yellow-800">
                🔗 シート統合判定
              </h3>
              <p className="mt-1 text-xs text-yellow-700">
                統合可能: {mappingResult.merge_judgment.mergeable ? "✅ はい" : "❌ いいえ"}
                {mappingResult.merge_judgment.notes &&
                  ` — ${mappingResult.merge_judgment.notes}`}
              </p>
            </div>
          )}

          {/* Confirm button */}
          <div className="flex justify-end">
            <button
              onClick={() => setPhase("execute")}
              className="rounded-md bg-green-600 px-8 py-3 text-sm font-medium text-white hover:bg-green-700"
            >
              ✅ このマッピングで確定する
            </button>
          </div>
        </div>
      )}

      {/* Phase 3: Question + Execute */}
      {(phase === "execute" || phase === "result") && mappingResult && (
        <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold text-gray-700">
            💬 質問を入力してください
          </h2>
          <div className="flex gap-3">
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              aria-label="解析したい質問"
              rows={2}
              className="flex-1 rounded-md border border-gray-300 px-4 py-3 text-sm text-gray-900 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleExecute();
                }
              }}
            />
            <button
              onClick={handleExecute}
              disabled={loading || !question.trim()}
              className="self-end rounded-md bg-blue-600 px-6 py-3 text-sm font-medium text-white hover:bg-blue-700 disabled:bg-gray-400"
            >
              {loading ? "解析中…" : "🚀 解析を実行"}
            </button>
          </div>
        </div>
      )}

      {/* Phase 4: Results */}
      {phase === "result" && executeResult && (
        <div className="space-y-4">
          {/* Warnings */}
          {executeResult.warnings.length > 0 && (
            <div className="rounded-md bg-yellow-50 border border-yellow-200 p-3">
              {executeResult.warnings.map((w, i) => (
                <p key={i} className="text-xs text-yellow-700">⚠️ {w}</p>
              ))}
            </div>
          )}

          {/* Report */}
          <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-lg font-semibold text-gray-800">📝 分析レポート</h2>
            <div className="prose prose-sm max-w-none whitespace-pre-wrap text-gray-700">
              {executeResult.report}
            </div>
          </div>

          {/* Data Facts */}
          <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-sm font-semibold text-gray-700">
              📈 データファクト
            </h2>
            <div className="grid gap-4 text-xs md:grid-cols-3">
              <div className="rounded-md bg-blue-50 p-3">
                <div className="text-gray-500">総行数</div>
                <div className="text-xl font-bold text-blue-700">
                  {executeResult.data_facts.total_rows.toLocaleString()}
                </div>
              </div>
              <div className="rounded-md bg-green-50 p-3">
                <div className="text-gray-500">列数</div>
                <div className="text-xl font-bold text-green-700">
                  {executeResult.data_facts.columns.length}
                </div>
              </div>
              <div className="rounded-md bg-purple-50 p-3">
                <div className="text-gray-500">数値列</div>
                <div className="text-xl font-bold text-purple-700">
                  {executeResult.data_facts.numeric_columns.length}
                </div>
              </div>
            </div>

            {/* Summary stats table */}
            {Object.keys(executeResult.data_facts.summary_stats).length > 0 && (
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-gray-50">
                    <tr>
                      <th className="px-3 py-1.5 text-left font-medium text-gray-600">列名</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-600">件数</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-600">平均</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-600">最小</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-600">最大</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(executeResult.data_facts.summary_stats).map(
                      ([col, stats]) => (
                        <tr key={col} className="border-t border-gray-100">
                          <td className="px-3 py-1.5 font-mono text-gray-800">{col}</td>
                          <td className="px-3 py-1.5 text-right text-gray-600">
                            {stats.count?.toLocaleString() ?? "–"}
                          </td>
                          <td className="px-3 py-1.5 text-right text-gray-600">
                            {stats.mean?.toLocaleString() ?? "–"}
                          </td>
                          <td className="px-3 py-1.5 text-right text-gray-600">
                            {stats.min?.toLocaleString() ?? "–"}
                          </td>
                          <td className="px-3 py-1.5 text-right text-gray-600">
                            {stats.max?.toLocaleString() ?? "–"}
                          </td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {/* Top values */}
            {executeResult.data_facts.top_values.length > 0 && (
              <div className="mt-4">
                <h3 className="mb-2 text-xs font-semibold text-gray-600">
                  上位 {executeResult.data_facts.top_values.length} 件
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead className="bg-gray-50">
                      <tr>
                        <th className="px-3 py-1.5 text-left font-medium text-gray-600">
                          #
                        </th>
                        {executeResult.data_facts.columns.slice(0, 6).map((col) => (
                          <th
                            key={col}
                            className="px-3 py-1.5 text-left font-medium text-gray-600"
                          >
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {executeResult.data_facts.top_values.map((row, i) => (
                        <tr key={i} className="border-t border-gray-100">
                          <td className="px-3 py-1.5 text-gray-400">{i + 1}</td>
                          {executeResult.data_facts.columns.slice(0, 6).map((col) => (
                            <td
                              key={col}
                              className="px-3 py-1.5 text-gray-700"
                            >
                              {String(row[col] ?? "–")}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
