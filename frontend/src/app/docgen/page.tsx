"use client";

import { useRef, useState } from "react";
import { apiPost, apiPostForm } from "@/lib/api";
import {
  DOC_SHORTCUTS,
  DocgenMode,
  UPLOAD_ACCEPT,
} from "@/lib/docgenShortcuts";

interface DocgenResult {
  status: string;
  output: string | null;
  warnings: string[];
  stats: { input_chars: number; output_chars: number; elapsed_sec: number };
  error?: string;
}

interface ExtractFileResult {
  name: string;
  ok: boolean;
  chars: number;
  error?: string;
}
interface ExtractResponse {
  status: string;
  files: ExtractFileResult[];
  combined_text: string;
  total_chars: number;
}

const TEMPLATES = ["議事録", "メール", "提案書", "報告書", "手順書"];
const FOCUS_OPTIONS = ["誤字脱字", "読みやすさ", "トーン統一"];
const TONE_OPTIONS = ["です・ます", "だ・である"];
const TRANSFORM_TYPES = [
  "箇条書き→文章",
  "文章→箇条書き",
  "敬体→常体",
  "常体→敬体",
  "短縮（要点のみ）",
  "構造化（見出し付与）",
];
const EXTRACT_TARGETS = [
  "ToDo",
  "日付",
  "担当/人物",
  "論点",
  "数値",
  "自由（下欄に指定）",
];

export default function DocGenPage() {
  const [text, setText] = useState("");
  const [uploadedFiles, setUploadedFiles] = useState<ExtractFileResult[]>([]);
  const [extracting, setExtracting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const promptTextareaRef = useRef<HTMLTextAreaElement>(null);

  const [mode, setMode] = useState<DocgenMode>("要約");
  const [prompt, setPrompt] = useState("");
  const [hint, setHint] = useState<string[]>([]);

  const [template, setTemplate] = useState("議事録");
  const [requirements, setRequirements] = useState("");
  const [focus, setFocus] = useState("誤字脱字");
  const [tone, setTone] = useState("です・ます");
  const [transformType, setTransformType] = useState("箇条書き→文章");
  const [extra, setExtra] = useState("");
  const [target, setTarget] = useState("ToDo");
  const [custom, setCustom] = useState("");
  const [instruction, setInstruction] = useState("");

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<DocgenResult | null>(null);
  const [error, setError] = useState("");

  const hasText = text.trim().length > 0 || uploadedFiles.some((f) => f.ok);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setExtracting(true);
    setError("");
    try {
      const form = new FormData();
      Array.from(files).forEach((f) => form.append("files", f, f.name));
      const res = await apiPostForm<ExtractResponse>(
        "/api/docgen/extract",
        form,
      );
      setUploadedFiles(res.files);
      setText(res.combined_text);
    } catch (e) {
      setError(e instanceof Error ? e.message : "ファイル抽出に失敗しました");
    } finally {
      setExtracting(false);
    }
  };

  const clearFiles = () => {
    setUploadedFiles([]);
    setText("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const applyShortcut = (idx: number) => {
    const sc = DOC_SHORTCUTS[idx];
    setMode(sc.mode);
    setPrompt(sc.template);
    setHint(sc.help);
    // Direct DOM update (belt-and-suspenders for React 19)
    if (promptTextareaRef.current) {
      promptTextareaRef.current.value = sc.template;
    }
    promptTextareaRef.current?.focus();
  };

  const handleGenerate = async () => {
    if (!hasText) return;
    if (text.trim().length === 0) {
      setError(
        "⚠️ テキストが取得できませんでした。画像PDFの場合はテキスト抽出ができません。テキストエリアに直接文章を貼り付けてから実行してください。"
      );
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const body: Record<string, unknown> = { text: text.trim(), mode };
      if (mode === "生成") {
        body.template = template;
        body.requirements = prompt || requirements;
      }
      if (mode === "校正") {
        body.focus = focus;
        body.tone = tone;
      }
      if (mode === "変換") {
        body.transform_type = transformType;
        body.extra = prompt || extra;
      }
      if (mode === "抽出") {
        body.target = target;
        body.custom = prompt || custom;
      }
      if (mode === "ブラッシュアップ") {
        body.instruction = prompt || instruction;
      }
      const res = await apiPost<DocgenResult>("/api/docgen/generate", body);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "生成に失敗しました");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4">
        <div className="text-5xl">📄</div>
        <div>
          <h1 className="text-3xl font-bold text-gray-800">文書作成ちゃん</h1>
          <p className="mt-1 text-base text-gray-600">
            議事録の要約・文書生成・校正・変換・抽出・ブラッシュアップを支援します。
          </p>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          {/* ファイルアップロード */}
          <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-base font-bold text-gray-700">
              📎 ファイル添付（txt / md / csv / pdf / docx / xlsx）
            </h2>
            <p className="mb-3 text-sm text-gray-600">
              💡 ファイルをアップロードしてから、下のボタンを押してください。
            </p>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept={UPLOAD_ACCEPT}
              onChange={handleFileChange}
              disabled={extracting}
              className="block w-full text-base text-gray-700
                file:mr-3 file:rounded-lg file:border-0 file:bg-blue-50
                file:px-4 file:py-2.5 file:text-base file:font-semibold
                file:text-blue-700 hover:file:bg-blue-100"
            />
            {extracting && (
              <p className="mt-2 text-sm text-blue-600">⏳ テキスト抽出中…</p>
            )}
            {uploadedFiles.length > 0 && (
              <div className="mt-3 space-y-1 text-sm">
                {uploadedFiles.map((f, i) => (
                  <div
                    key={i}
                    className={`flex items-center justify-between rounded-lg px-3 py-2 ${f.ok ? "bg-green-50 text-green-700" : "bg-red-50 text-red-700"
                      }`}
                  >
                    <span>
                      {f.ok ? "✅" : "⚠️"} {f.name}
                      {f.error && ` — ${f.error}`}
                    </span>
                    <span className="font-mono">
                      {f.chars.toLocaleString()} 文字
                    </span>
                  </div>
                ))}
                <button
                  onClick={clearFiles}
                  className="mt-1 text-sm text-gray-500 underline hover:text-gray-700"
                >
                  添付をクリア
                </button>
              </div>
            )}
          </div>

          {/* ショートカットボタン */}
          <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-base font-bold text-gray-700">
              ⚡ ショートカット
            </h2>
            {!hasText && (
              <p className="mb-3 text-sm text-gray-600">
                📝 ファイルを添付すると、下のボタンが使えるようになります。
              </p>
            )}
            <div className="grid grid-cols-2 gap-3">
              {DOC_SHORTCUTS.map((sc, i) => (
                <button
                  key={sc.label}
                  onClick={() => applyShortcut(i)}
                  disabled={!hasText}
                  title={sc.help.join("\n")}
                  className={`rounded-xl border px-4 py-4 text-left transition-colors ${!hasText
                      ? "cursor-not-allowed border-gray-200 bg-gray-50 text-gray-400"
                      : mode === sc.mode
                        ? "border-blue-500 bg-blue-50 text-blue-700 hover:bg-blue-100"
                        : "border-gray-300 bg-white text-gray-700 hover:bg-gray-50"
                    }`}
                >
                  <div className="text-base font-bold">{sc.label}</div>
                  <div className="mt-1 text-xs leading-snug text-gray-500">
                    {sc.caption}
                  </div>
                </button>
              ))}
            </div>
            {hint.length > 0 && (
              <div className="mt-3 rounded-xl bg-blue-50 p-4 text-sm text-blue-800">
                <div className="mb-1 font-bold">💡 ヒント</div>
                <ul className="list-inside list-disc space-y-1">
                  {hint.map((h, i) => (
                    <li key={i}>{h}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* プロンプト */}
          <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-base font-bold text-gray-700">
              📝 指示文（テンプレを編集して使えます）
            </h2>
            <textarea
              ref={promptTextareaRef}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              aria-label="文書作成の指示文"
              rows={4}
              className="w-full rounded-lg border border-gray-300 px-4 py-3 text-base text-gray-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-200"
            />
          </div>

          {/* モード詳細 */}
          <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-base font-bold text-gray-700">
              🎛 モード詳細：<span className="text-blue-600">{mode}</span>
            </h2>
            {mode === "要約" && (
              <p className="text-sm text-gray-500">
                オプションなし — テキストを5セクション構造で要約します。
              </p>
            )}
            {mode === "生成" && (
              <div className="space-y-3">
                <label className="block text-sm font-medium text-gray-700">テンプレート</label>
                <select
                  value={template}
                  onChange={(e) => setTemplate(e.target.value)}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base"
                >
                  {TEMPLATES.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                <label className="block text-sm font-medium text-gray-700">追加要件</label>
                <input
                  value={requirements}
                  onChange={(e) => setRequirements(e.target.value)}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base text-gray-900"
                />
              </div>
            )}
            {mode === "校正" && (
              <div className="flex gap-4">
                <div className="flex-1">
                  <label className="mb-1 block text-sm font-medium text-gray-700">観点</label>
                  <select
                    value={focus}
                    onChange={(e) => setFocus(e.target.value)}
                    className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base"
                  >
                    {FOCUS_OPTIONS.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex-1">
                  <label className="mb-1 block text-sm font-medium text-gray-700">トーン</label>
                  <select
                    value={tone}
                    onChange={(e) => setTone(e.target.value)}
                    className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base"
                  >
                    {TONE_OPTIONS.map((t) => (
                      <option key={t} value={t}>
                        {t}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}
            {mode === "変換" && (
              <div className="space-y-3">
                <label className="block text-sm font-medium text-gray-700">変換種別</label>
                <select
                  value={transformType}
                  onChange={(e) => setTransformType(e.target.value)}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base"
                >
                  {TRANSFORM_TYPES.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                <input
                  value={extra}
                  onChange={(e) => setExtra(e.target.value)}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base text-gray-900"
                />
              </div>
            )}
            {mode === "抽出" && (
              <div className="space-y-3">
                <label className="block text-sm font-medium text-gray-700">抽出対象</label>
                <select
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base"
                >
                  {EXTRACT_TARGETS.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                {target.includes("自由") && (
                  <input
                    value={custom}
                    onChange={(e) => setCustom(e.target.value)}
                    className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base text-gray-900"
                  />
                )}
              </div>
            )}
            {mode === "ブラッシュアップ" && (
              <div className="space-y-3">
                <p className="rounded-xl bg-blue-50 p-4 text-sm text-blue-800">
                  🧩 1) 複数資料を投入 → 2) 指示文で要件を整理 → 3) 実行
                </p>
                <input
                  value={instruction}
                  onChange={(e) => setInstruction(e.target.value)}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-base text-gray-900"
                />
              </div>
            )}
          </div>

          {/* テキスト */}
          <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
            <h2 className="mb-3 text-base font-bold text-gray-700">
              📄 入力テキスト（ファイル抽出結果 / 手入力可）
            </h2>
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              aria-label="入力テキスト"
              rows={8}
              className="w-full rounded-lg border border-gray-300 px-4 py-3 text-base text-gray-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-200"
            />
            <div className="mt-3 flex items-center justify-between">
              <span className="text-sm text-gray-500">
                {text.length.toLocaleString()} 文字
              </span>
              <button
                onClick={handleGenerate}
                disabled={loading || !hasText}
                className="rounded-lg bg-blue-600 px-8 py-2.5 text-base font-semibold text-white hover:bg-blue-700 disabled:bg-gray-400"
              >
                {loading ? "生成中…" : `${mode}を実行`}
              </button>
            </div>
          </div>
        </div>

        {/* 出力 */}
        <div className="space-y-4">
          {error && (
            <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-base text-red-700">
              ⚠️ {error}
            </div>
          )}

          {result && (
            <>
              {result.warnings.length > 0 && (
                <div className="rounded-xl border border-yellow-200 bg-yellow-50 p-4">
                  {result.warnings.map((w, i) => (
                    <p key={i} className="text-sm text-yellow-700">
                      ⚠️ {w}
                    </p>
                  ))}
                </div>
              )}
              <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-base font-bold text-gray-700">
                    📄 生成結果
                  </h2>
                  <span className="text-sm text-gray-500">
                    {result.stats.output_chars}文字 /{" "}
                    {result.stats.elapsed_sec}秒
                  </span>
                </div>
                {result.error ? (
                  <p className="text-base text-red-600">{result.error}</p>
                ) : (
                  <div className="whitespace-pre-wrap text-base leading-relaxed text-gray-700">
                    {result.output}
                  </div>
                )}
              </div>
            </>
          )}

          {!result && !error && (
            <div className="flex h-64 items-center justify-center rounded-xl border-2 border-dashed border-gray-200 text-base text-gray-500">
              ← ファイル添付 → ボタン選択 → 実行で、ここに結果が表示されます
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
