"use client";

import { useState, useEffect, useCallback } from "react";
import { apiGet, apiPost } from "@/lib/api";

interface HealthInfo {
  status: string;
  db_exists: boolean;
  fingerprint?: string | null;
  doc_count?: number | null;
  updated_at?: string | null;
  folder_path?: string | null;
  needs_rebuild?: boolean;
}

interface ManifestInfo {
  db_exists: boolean;
  indexed_count: number;
  new_count: number;
  modified_count: number;
  deleted_count: number;
  total_pending: number;
  last_updated?: string | null;
}

interface IngestResult {
  status: string;
  mode: string;
  doc_count: number;
  chunk_count: number;
  added_files: number;
  deleted_files: number;
  fingerprint: string;
  message?: string | null;
}

interface ResetReport {
  ok?: boolean;
  status?: string;
  [k: string]: unknown;
}

export default function AdminPage() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [manifest, setManifest] = useState<ManifestInfo | null>(null);
  const [ready, setReady] = useState<unknown>(null);
  const [ingesting, setIngesting] = useState(false);
  const [result, setResult] = useState<IngestResult | null>(null);
  const [resetting, setResetting] = useState(false);
  const [resetConfirm, setResetConfirm] = useState(false);
  const [resetReport, setResetReport] = useState<ResetReport | null>(null);
  const [error, setError] = useState("");

  const refreshStatus = useCallback(async () => {
    setError("");
    try {
      const [h, m, r] = await Promise.all([
        apiGet<HealthInfo>("/api/admin/health"),
        apiGet<ManifestInfo>("/api/admin/manifest"),
        apiGet<unknown>("/ready"),
      ]);
      setHealth(h);
      setManifest(m);
      setReady(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  const runIngest = async (fullRebuild: boolean) => {
    setIngesting(true);
    setError("");
    setResult(null);
    try {
      const res = await apiPost<IngestResult>("/api/search/ingest", {
        full_rebuild: fullRebuild,
      });
      setResult(res);
      await refreshStatus();
    } catch (e) {
      setError(e instanceof Error ? e.message : "取り込みに失敗しました");
    } finally {
      setIngesting(false);
    }
  };

  const runReset = async () => {
    setResetting(true);
    setError("");
    setResetReport(null);
    try {
      const res = await apiPost<ResetReport>("/api/admin/reset", {});
      setResetReport(res);
      setResetConfirm(false);
      await refreshStatus();
    } catch (e) {
      setError(e instanceof Error ? e.message : "リセットに失敗しました");
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold text-gray-800">🛠 管理コンソール</h1>
        <button
          onClick={refreshStatus}
          className="rounded-md border border-gray-300 px-3 py-1 text-xs text-gray-700 hover:bg-gray-50"
        >
          🔄 更新
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          ⚠️ {error}
        </div>
      )}

      {/* DB 状態 */}
      <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
        <h2 className="mb-4 text-lg font-semibold text-gray-800">📊 DB 状態</h2>
        {health ? (
          <div className="grid grid-cols-2 gap-4 text-sm md:grid-cols-4">
            <Stat label="世代ID" value={health.fingerprint || "---"} mono />
            <Stat label="チャンク数" value={String(health.doc_count ?? "---")} />
            <Stat
              label="最終更新"
              value={
                health.updated_at
                  ? new Date(health.updated_at).toLocaleString("ja-JP")
                  : "---"
              }
            />
            <Stat
              label="DB存在"
              value={health.db_exists ? "✅" : "❌"}
            />
            <div className="col-span-2 md:col-span-4">
              <div className="text-xs font-medium text-gray-500">対象フォルダ</div>
              <div className="mt-1 truncate font-mono text-xs text-gray-700">
                {health.folder_path || "---"}
              </div>
            </div>
          </div>
        ) : (
          <div className="text-sm text-gray-500">読み込み中…</div>
        )}
      </div>

      {/* マニフェスト差分 */}
      <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
        <h2 className="mb-4 text-lg font-semibold text-gray-800">📦 マニフェスト差分</h2>
        {manifest ? (
          <div className="grid grid-cols-2 gap-3 text-sm md:grid-cols-5">
            <Stat label="既存" value={String(manifest.indexed_count)} />
            <Stat label="新規" value={String(manifest.new_count)} accent="green" />
            <Stat
              label="変更"
              value={String(manifest.modified_count)}
              accent="yellow"
            />
            <Stat
              label="削除"
              value={String(manifest.deleted_count)}
              accent="red"
            />
            <Stat
              label="保留合計"
              value={String(manifest.total_pending)}
              accent={manifest.total_pending > 0 ? "blue" : undefined}
            />
          </div>
        ) : (
          <div className="text-sm text-gray-500">読み込み中…</div>
        )}
      </div>

      {/* 取り込み操作 */}
      <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
        <h2 className="mb-4 text-lg font-semibold text-gray-800">📥 取り込み操作</h2>
        <div className="grid gap-3 sm:grid-cols-2">
          <button
            onClick={() => runIngest(false)}
            disabled={ingesting}
            className="rounded-md bg-blue-600 px-4 py-3 text-sm font-medium text-white hover:bg-blue-700 disabled:bg-gray-400"
          >
            🔄 差分更新
          </button>
          <button
            onClick={() => runIngest(true)}
            disabled={ingesting}
            className="rounded-md border border-orange-300 bg-orange-50 px-4 py-3 text-sm font-medium text-orange-700 hover:bg-orange-100 disabled:opacity-50"
          >
            🏗 全再構築
          </button>
        </div>
        {ingesting && (
          <div className="mt-3 text-sm text-blue-600">⏳ 取り込み実行中…</div>
        )}
        {result && (
          <div className="mt-4 rounded-md border border-green-200 bg-green-50 p-4 text-sm">
            <div className="mb-2 font-semibold text-green-800">
              ✅ {result.status} ({result.mode})
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs text-gray-700 md:grid-cols-4">
              <div>docs: {result.doc_count}</div>
              <div>chunks: {result.chunk_count}</div>
              <div>added: {result.added_files}</div>
              <div>deleted: {result.deleted_files}</div>
            </div>
            {result.message && (
              <div className="mt-2 text-xs text-gray-600">{result.message}</div>
            )}
          </div>
        )}
      </div>

      {/* DB リセット（破壊的） */}
      <div className="rounded-lg border border-red-200 bg-red-50 p-6 shadow-sm">
        <h2 className="mb-3 text-lg font-semibold text-red-800">
          ⚠️ DB リセット（破壊的）
        </h2>
        <p className="mb-4 text-xs text-red-700">
          ベクトル DB / マニフェスト / 関連キャッシュをすべて削除します。
          原本ファイル（コーパス）には触りません。
        </p>
        {!resetConfirm ? (
          <button
            onClick={() => setResetConfirm(true)}
            className="rounded-md border border-red-300 bg-white px-4 py-2 text-sm font-medium text-red-700 hover:bg-red-100"
          >
            🗑 DB リセット…
          </button>
        ) : (
          <div className="flex gap-2">
            <button
              onClick={runReset}
              disabled={resetting}
              className="rounded-md bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-700 disabled:bg-gray-400"
            >
              {resetting ? "削除中…" : "✅ はい、削除する"}
            </button>
            <button
              onClick={() => setResetConfirm(false)}
              className="rounded-md border border-gray-300 bg-white px-4 py-2 text-sm text-gray-700 hover:bg-gray-50"
            >
              ❌ キャンセル
            </button>
          </div>
        )}
        {resetReport && (
          <pre className="mt-3 max-h-48 overflow-auto rounded bg-white p-3 text-xs text-gray-700">
            {JSON.stringify(resetReport, null, 2)}
          </pre>
        )}
      </div>

      {/* サービス状態（生 JSON） */}
      <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm">
        <h2 className="mb-3 text-sm font-semibold text-gray-700">
          🔧 サービス状態（Raw）
        </h2>
        <pre className="max-h-48 overflow-auto rounded bg-gray-50 p-3 text-xs text-gray-700">
          {ready ? JSON.stringify(ready, null, 2) : "loading..."}
        </pre>
      </div>
    </div>
  );
}

function Stat({
  label,
  value,
  mono,
  accent,
}: {
  label: string;
  value: string;
  mono?: boolean;
  accent?: "green" | "yellow" | "red" | "blue";
}) {
  const accentClass =
    accent === "green"
      ? "text-green-700"
      : accent === "yellow"
        ? "text-yellow-700"
        : accent === "red"
          ? "text-red-700"
          : accent === "blue"
            ? "text-blue-700"
            : "text-gray-800";
  return (
    <div className="rounded-md bg-gray-50 p-3">
      <div className="text-xs font-medium text-gray-500">{label}</div>
      <div
        className={`mt-1 font-semibold ${mono ? "font-mono text-sm" : "text-base"} ${accentClass}`}
      >
        {value}
      </div>
    </div>
  );
}
