import { useCallback, useEffect, useState, type ReactNode } from "react";

export const LABEL_NAMES: Record<string, string> = {
  applied: "Applied",
  online_assessment: "Assessment",
  interview: "Interview",
  rejection: "Rejection",
  offer: "Offer",
  other: "Other",
};

export const ACTION_NAMES: Record<string, string> = {
  send_email: "Send reply",
  create_event: "Calendar event",
  update_tracker: "Tracker update",
  review_email: "Review needed",
};

export const REASON_NAMES: Record<string, string> = {
  low_confidence: "Low confidence",
  suspected_scam: "Possible scam",
  llm_refused: "Model declined",
  llm_failed: "Model call failed",
  timezone_ambiguous: "Timezone unclear",
  unparseable_date: "Date unreadable",
  missing_interview_time: "Interview time not found",
  missing_deadline: "Deadline not found",
  date_in_past: "Date in the past",
  invalid_link: "Invalid link",
  link_not_in_email: "Link not in email",
  draft_unverified_content: "Draft mentions unverified detail",
  agent_requested_clarification: "Agent asked for clarification",
  missing_company_or_role: "Company/role missing",
  tracker_transition_blocked: "Status change blocked",
  tracker_reopened: "Application reopened",
};

export function fmtDate(iso: string | null | undefined, withTime = true): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
    ...(withTime ? { hour: "numeric", minute: "2-digit" } : {}),
  });
}

export function pct(v: number | null | undefined): string {
  return v == null ? "n/a" : `${(v * 100).toFixed(1)}%`;
}

export function Pill({ tone = "neutral", children }: { tone?: string; children: ReactNode }) {
  return <span className={`pill pill-${tone}`}>{children}</span>;
}

export function LabelPill({ label }: { label: string | null }) {
  if (!label) return <Pill>—</Pill>;
  return <Pill tone={`label-${label}`}>{LABEL_NAMES[label] ?? label}</Pill>;
}

export function StatusPill({ status }: { status: string }) {
  const tone: Record<string, string> = {
    new: "neutral",
    processing: "info",
    awaiting_approval: "warn",
    done: "ok",
    processed: "ok",
    skipped: "neutral",
    needs_attention: "bad",
    failed: "bad",
    pending: "warn",
    approved: "info",
    executed: "ok",
    rejected: "neutral",
    unknown: "bad",
  };
  return <Pill tone={tone[status] ?? "neutral"}>{status.replace(/_/g, " ")}</Pill>;
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <p className="empty-title">{title}</p>
      {children && <p className="muted">{children}</p>}
    </div>
  );
}

export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null;
  return <div className="error-note">{error instanceof Error ? error.message : String(error)}</div>;
}

/** Load data, reload when `version` changes. */
export function useLoad<T>(load: () => Promise<T>, version: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const run = useCallback(() => {
    setLoading(true);
    load()
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch(setError)
      .finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version]);
  useEffect(run, [run]);
  return { data, error, loading, reload: run };
}
