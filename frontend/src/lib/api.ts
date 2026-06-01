const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";

function authHeaders(extra: HeadersInit = {}): HeadersInit {
  const h: Record<string, string> = { ...(extra as Record<string, string>) };
  if (API_KEY) h["X-API-Key"] = API_KEY;
  return h;
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { headers: authHeaders() });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`API error ${res.status}: ${detail}`);
  }
  return res.json();
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`API error ${res.status}: ${detail}`);
  }
  return res.json();
}

export async function apiPostForm<T>(path: string, form: FormData): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`API error ${res.status}: ${detail}`);
  }
  return res.json();
}

/**
 * SSE ストリーミング。サーバから event:`token`/`done`/`error` を受信し、
 * onToken / onDone / onError を呼ぶ。EventSource は X-API-Key 付与不可なので
 * 認証必須環境では fetch + ReadableStream で代替する。
 */
export async function apiPostStream(
  path: string,
  body: unknown,
  handlers: {
    onToken?: (chunk: string) => void;
    onDone?: (payload: unknown) => void;
    onError?: (err: string) => void;
    onSources?: (sources: unknown) => void;
  }
): Promise<void> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json", Accept: "text/event-stream" }),
    body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) {
    handlers.onError?.(`API error ${res.status}`);
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";
  let currentEvent = "message";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() || "";
    for (const raw of lines) {
      const line = raw.trimEnd();
      if (!line) {
        currentEvent = "message";
        continue;
      }
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const data = line.slice(5).trim();
        if (currentEvent === "token") handlers.onToken?.(data);
        else if (currentEvent === "sources") {
          try {
            handlers.onSources?.(JSON.parse(data));
          } catch {
            /* ignore */
          }
        } else if (currentEvent === "done") {
          try {
            handlers.onDone?.(JSON.parse(data));
          } catch {
            handlers.onDone?.(data);
          }
        } else if (currentEvent === "error") handlers.onError?.(data);
      }
    }
  }
}
