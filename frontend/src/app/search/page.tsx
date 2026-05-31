"use client";

import { useState, useRef, useEffect } from "react";
import { apiPostStream } from "@/lib/api";
import {
  SEARCH_SHORTCUTS,
  SEARCH_MODES,
  type SearchMode,
  type AnswerMode,
} from "@/lib/searchShortcuts";

interface Source {
  document: string;
  page: number | null;
  quote: string;
  context_text: string;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  mode?: AnswerMode;
  searchMode?: SearchMode;
  streaming?: boolean;
}

type SearchTab = "通常検索" | "深掘り検索";

export default function SearchPage() {
  const [tab, setTab] = useState<SearchTab>("通常検索");
  const [query, setQuery] = useState("");
  const [searchMode, setSearchMode] = useState<SearchMode>("全文書");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const currentMode: AnswerMode = tab === "深掘り検索" ? "deep_search" : "search";

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const applyShortcut = (idx: number) => {
    const sc = SEARCH_SHORTCUTS[idx];
    setQuery(sc.template);
    setSearchMode(sc.searchMode);
    // React state update + direct DOM update (belt-and-suspenders for React 19)
    if (textareaRef.current) {
      textareaRef.current.value = sc.template;
    }
    textareaRef.current?.focus();
  };

  const handleSend = async () => {
    const q = query.trim();
    if (!q || loading) return;
    setError("");
    const userMsg: ChatMessage = { role: "user", content: q };
    const placeholder: ChatMessage = {
      role: "assistant",
      content: "",
      sources: [],
      mode: currentMode,
      searchMode,
      streaming: true,
    };
    setMessages((prev) => [...prev, userMsg, placeholder]);
    setQuery("");
    setLoading(true);

    // チャット履歴を構築（直近20件まで、現在の入力は除く）
    const history = messages.slice(-20).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    let answerBuf = "";
    let sourcesBuf: Source[] = [];

    try {
      await apiPostStream(
        "/api/search/query/stream",
        {
          question: q,
          mode: currentMode,
          search_mode: searchMode,
          chat_history: history,
        },
        {
          onToken: (chunk) => {
            answerBuf += chunk;
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = { ...last, content: answerBuf };
              }
              return copy;
            });
          },
          onSources: (s) => {
            sourcesBuf = Array.isArray(s) ? (s as Source[]) : [];
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = { ...last, sources: sourcesBuf };
              }
              return copy;
            });
          },
          onDone: () => {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = {
                  ...last,
                  streaming: false,
                  sources: sourcesBuf,
                };
              }
              return copy;
            });
          },
          onError: (err) => {
            setError(err);
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = {
                  ...last,
                  streaming: false,
                  content: last.content || `エラー: ${err}`,
                };
              }
              return copy;
            });
          },
        }
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "検索に失敗しました");
    } finally {
      setLoading(false);
    }
  };

  const clearChat = () => {
    setMessages([]);
    setError("");
  };

  return (
    <div className="space-y-4">
      {/* Header with mascot */}
      <div className="flex items-start gap-5 rounded-xl border border-blue-200 bg-blue-50 p-6">
        <div className="flex h-20 w-20 flex-shrink-0 items-center justify-center rounded-full bg-white text-4xl shadow-sm">
          🐻
        </div>
        <div className="flex-1">
          <h1 className="text-3xl font-bold text-gray-800">🔍 検索ん（けんさっくま）</h1>
          <p className="mt-2 text-base text-gray-700">
            社内文書をAIが検索し、根拠付きで回答します。
            下のボタンを押すと質問文が自動で入ります。書き換えてから送信してもOK。
          </p>
        </div>
      </div>

      {/* Tab: 通常検索 / 深掘り検索 */}
      <div className="border-b border-gray-200">
        {(["通常検索", "深掘り検索"] as SearchTab[]).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-6 py-3 text-base font-semibold transition-colors ${tab === t
                ? "border-b-2 border-blue-600 text-blue-700"
                : "text-gray-500 hover:text-gray-700"
              }`}
          >
            {t}
          </button>
        ))}
        <span className="ml-3 text-sm text-gray-500">
          {tab === "深掘り検索"
            ? "fetch_k=60 → MMR → k=15（多角的に深掘り）"
            : "k=6 similarity（高速・標準）"}
        </span>
      </div>

      {/* 4 Shortcut buttons (2x2 grid) */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {SEARCH_SHORTCUTS.map((sc, i) => (
          <button
            key={sc.label}
            onClick={() => applyShortcut(i)}
            title={sc.help.join("\n")}
            className="rounded-xl border border-gray-200 bg-white p-5 text-left shadow-sm transition-all hover:border-blue-400 hover:shadow-md"
          >
            <div className="text-lg font-bold text-gray-800">{sc.label}</div>
            <div className="mt-1.5 text-sm text-gray-600">{sc.caption}</div>
          </button>
        ))}
      </div>

      {/* Chat history */}
      {messages.length > 0 && (
        <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 shadow-sm">
          {messages.map((m, i) => (
            <div
              key={i}
              className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
            >
              <div
                className={`max-w-[85%] rounded-xl px-5 py-4 text-base ${m.role === "user"
                    ? "bg-blue-600 text-white"
                    : "bg-gray-50 text-gray-800"
                  }`}
              >
                <div className="whitespace-pre-wrap leading-relaxed">
                  {m.content}
                  {m.streaming && <span className="ml-1 animate-pulse">▌</span>}
                </div>
                {m.sources && m.sources.length > 0 && (
                  <details className="mt-3">
                    <summary className="cursor-pointer text-sm font-semibold text-blue-600 hover:underline">
                      📎 根拠ソース ({m.sources.length}件)
                    </summary>
                    <div className="mt-2 space-y-2">
                      {m.sources.map((s, j) => (
                        <div
                          key={j}
                          className="rounded border border-gray-200 bg-white p-3 text-sm"
                        >
                          <div className="flex items-center gap-2">
                            <span className="rounded bg-blue-100 px-2 py-0.5 font-medium text-blue-700">
                              #{j + 1}
                            </span>
                            <span className="truncate font-medium text-gray-800">
                              {s.document.split(/[/\\]/).pop()}
                            </span>
                            {s.page !== null && (
                              <span className="text-gray-500">p.{s.page}</span>
                            )}
                          </div>
                          <p className="mt-1 leading-relaxed text-gray-600">
                            {s.context_text || s.quote}
                          </p>
                        </div>
                      ))}
                    </div>
                  </details>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-base text-red-700">
          ⚠️ {error}
        </div>
      )}

      {/* Input form */}
      <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
        <p className="mb-3 text-base font-semibold text-gray-800">
          質問文：ボタンを押すとここにテンプレが入ります。編集してから送信してください。
        </p>
        <textarea
          ref={textareaRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="検索する質問文"
          rows={4}
          className="w-full rounded-lg border border-gray-300 px-4 py-3 text-base text-gray-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-200"
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSend();
            }
          }}
        />
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <select
            value={searchMode}
            onChange={(e) => setSearchMode(e.target.value as SearchMode)}
            className="rounded-lg border border-gray-300 px-3 py-2 text-base"
          >
            {SEARCH_MODES.map((m) => (
              <option key={m} value={m}>
                📂 {m}
              </option>
            ))}
          </select>
          <span className="text-sm font-medium text-gray-600">
            モード: {tab === "深掘り検索" ? "🔬 深掘り" : "⚡ 通常"}
          </span>
          <div className="ml-auto flex gap-2">
            {messages.length > 0 && (
              <button
                onClick={clearChat}
                className="rounded-lg border border-gray-300 px-4 py-2 text-base text-gray-700 hover:bg-gray-50"
              >
                🗑 履歴クリア
              </button>
            )}
            <button
              onClick={handleSend}
              disabled={loading || !query.trim()}
              className="rounded-lg bg-blue-600 px-8 py-2 text-base font-semibold text-white hover:bg-blue-700 disabled:bg-gray-400"
            >
              {loading ? "検索中…" : "送信"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
