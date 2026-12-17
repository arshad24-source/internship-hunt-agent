// Typed client for the FastAPI backend. Same-origin in production; proxied by Vite in dev.

export type Meta = {
  mode: "demo" | "personal";
  llm: string;
  candidate: string;
  spend_today_usd: number;
  daily_spend_cap_usd: number | null;
  rate_limit_per_minute: number;
};

export type EmailRow = {
  id: string;
  from: string;
  subject: string;
  received_at: string;
  status: string;
  label: string | null;
  confidence: number | null;
  company: string | null;
  role: string | null;
  needs_review: boolean;
  review_reasons: string[];
};

export type ActionType = "send_email" | "create_event" | "update_tracker" | "review_email";

export type Action = {
  id: number;
  email_id: string;
  type: ActionType;
  version: number;
  payload_hash: string;
  status: string;
  needs_review: boolean;
  review_note: string | null;
  payload: Record<string, unknown>;
  created_at: string | null;
  email_subject?: string | null;
  email_from?: string | null;
};

export type AuditEntry = {
  id: number;
  at: string | null;
  actor: string;
  event: string;
  email_id: string | null;
  action_id: number | null;
  details: Record<string, unknown>;
};

export type EmailDetail = {
  id: string;
  from: string;
  to: string;
  subject: string;
  body: string;
  received_at: string;
  actions: Action[];
  audit: AuditEntry[];
};

export type Application = {
  id: number;
  company: string;
  role: string;
  status: string;
  next_deadline: string | null;
  interview_at: string | null;
  updated_at: string | null;
  history: { from: string | null; to: string; outcome: string; email_id: string; at: string | null }[];
};

export type Outbox = {
  sent: { to: string; subject: string; body: string; sent_at: string | null; in_reply_to: string | null }[];
  events: { id: string; summary: string; start: string | null; end: string | null; link: string | null }[];
};

export type EvalRow = {
  name: string;
  model: string;
  dataset: string;
  n: number;
  accuracy: number | null;
  extraction: Record<string, number | null>;
  routing: { precision: number | null; recall: number | null };
  cost_per_email_usd: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
};

export type SyncReport = {
  picked_up: string[];
  skipped_duplicates: number;
  awaiting_approval: string[];
  failed: string[];
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const TOKEN_KEY = "hunt-token";
export const getToken = () => sessionStorage.getItem(TOKEN_KEY) ?? "";
export const setToken = (t: string) => sessionStorage.setItem(TOKEN_KEY, t);

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body) headers.set("Content-Type", "application/json");
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  meta: () => request<Meta>("/api/meta"),
  emails: () => request<{ emails: EmailRow[]; unprocessed: number }>("/api/emails"),
  email: (id: string) => request<EmailDetail>(`/api/emails/${encodeURIComponent(id)}`),
  actions: (all = false) =>
    request<{ actions: Action[] }>(`/api/actions${all ? "?status_filter=all" : ""}`),
  tracker: () => request<{ applications: Application[] }>("/api/tracker"),
  audit: (limit = 150) => request<{ entries: AuditEntry[] }>(`/api/audit?limit=${limit}`),
  outbox: () => request<Outbox>("/api/outbox"),
  evals: () => request<{ results: EvalRow[] }>("/api/evals"),
  sync: () => request<SyncReport>("/api/sync", { method: "POST" }),
  reset: () => request<{ ok: boolean }>("/api/demo/reset", { method: "POST" }),
  approve: (id: number, payload_hash: string) =>
    request(`/api/actions/${id}/approve`, { method: "POST", body: JSON.stringify({ payload_hash }) }),
  reject: (id: number, payload_hash: string) =>
    request(`/api/actions/${id}/reject`, { method: "POST", body: JSON.stringify({ payload_hash }) }),
  edit: (id: number, payload: Record<string, unknown>) =>
    request<Action>(`/api/actions/${id}`, { method: "PUT", body: JSON.stringify({ payload }) }),
};
