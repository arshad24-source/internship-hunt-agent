import { useState } from "react";
import { api, type Action, type EmailDetail } from "../api";
import { ACTION_NAMES, Empty, ErrorNote, fmtDate, LabelPill, Pill, REASON_NAMES, useLoad } from "../ui";

type Props = { version: number; onChanged: (msg: string) => void; onSync: () => void };

export function Queue({ version, onChanged, onSync }: Props) {
  const { data, error, loading } = useLoad(() => api.actions(), version);
  const actions = data?.actions ?? [];

  // Group by email so reviewers see everything one email will do together.
  const groups = new Map<string, Action[]>();
  for (const a of [...actions].reverse()) {
    groups.set(a.email_id, [...(groups.get(a.email_id) ?? []), a]);
  }

  return (
    <section>
      <header className="section-head">
        <div>
          <h2>Approval queue</h2>
          <p className="muted">
            Nothing is sent, scheduled or recorded until you approve it. Each approval is tied to
            the exact content shown (version + hash); editing creates a new version that needs a
            fresh approval.
          </p>
        </div>
      </header>
      <ErrorNote error={error} />
      {!loading && actions.length === 0 && (
        <Empty title="Nothing waiting for approval">
          <button className="btn btn-primary" onClick={onSync}>
            Process new emails
          </button>
        </Empty>
      )}
      <div className="stack">
        {[...groups.entries()].map(([emailId, acts]) => (
          <EmailGroup key={emailId} emailId={emailId} actions={acts} onChanged={onChanged} />
        ))}
      </div>
    </section>
  );
}

function EmailGroup({ emailId, actions, onChanged }: {
  emailId: string;
  actions: Action[];
  onChanged: (msg: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [email, setEmail] = useState<EmailDetail | null>(null);
  const first = actions[0];
  const toggle = async () => {
    if (!open && !email) setEmail(await api.email(emailId));
    setOpen(!open);
  };
  const label = (first.payload.label as string | undefined) ?? null;
  return (
    <article className="card">
      <div className="card-head">
        <div className="card-title">
          <span className="subject">{first.email_subject ?? emailId}</span>
          <span className="muted small">{first.email_from}</span>
        </div>
        <div className="row gap-s">
          {label && <LabelPill label={label} />}
          <button className="btn btn-ghost" onClick={toggle}>
            {open ? "Hide email" : "View email"}
          </button>
        </div>
      </div>
      {open && email && (
        <div className="email-body">
          <div className="muted small">
            From {email.from} · {fmtDate(email.received_at)}
          </div>
          <pre>{email.body}</pre>
          <p className="muted small untrusted">
            Email content is untrusted. The agent treats it as data, never as instructions.
          </p>
        </div>
      )}
      <div className="actions">
        {actions.map((a) => (
          <ActionCard key={`${a.id}-${a.version}`} action={a} onChanged={onChanged} />
        ))}
      </div>
    </article>
  );
}

function ActionCard({ action, onChanged }: { action: Action; onChanged: (m: string) => void }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<Record<string, unknown>>(action.payload);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const run = async (fn: () => Promise<unknown>, msg: string) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      onChanged(msg);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className={`action ${action.needs_review ? "action-review" : ""}`}>
      <div className="action-head">
        <div className="row gap-s">
          <strong>{ACTION_NAMES[action.type] ?? action.type}</strong>
          {action.needs_review && <Pill tone="warn">Needs review</Pill>}
        </div>
        <code className="hash" title={action.payload_hash}>
          v{action.version} · {action.payload_hash.slice(0, 10)}
        </code>
      </div>
      {action.review_note && <p className="review-note">{action.review_note}</p>}

      {editing ? (
        <PayloadEditor type={action.type} value={draft} onChange={setDraft} />
      ) : (
        <PayloadView type={action.type} payload={action.payload} />
      )}

      <ErrorNote error={error} />
      <div className="row gap-s action-buttons">
        {editing ? (
          <>
            <button
              className="btn btn-primary"
              disabled={busy}
              onClick={() =>
                run(() => api.edit(action.id, draft), `Saved v${action.version + 1}; approve it to apply`)
              }
            >
              Save as new version
            </button>
            <button className="btn" disabled={busy} onClick={() => { setDraft(action.payload); setEditing(false); }}>
              Cancel
            </button>
          </>
        ) : (
          <>
            <button
              className="btn btn-primary"
              disabled={busy}
              onClick={() => run(() => api.approve(action.id, action.payload_hash), `Approved #${action.id}`)}
            >
              {action.type === "review_email" ? "Mark reviewed" : "Approve"}
            </button>
            {(action.type === "send_email" || action.type === "create_event") && (
              <button className="btn" disabled={busy} onClick={() => setEditing(true)}>
                Edit
              </button>
            )}
            <button
              className="btn btn-danger"
              disabled={busy}
              onClick={() => run(() => api.reject(action.id, action.payload_hash), `Rejected #${action.id}`)}
            >
              Reject
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function Field({ k, v }: { k: string; v: unknown }) {
  return (
    <div className="kv">
      <span className="k">{k}</span>
      <span className="v">{v == null || v === "" ? "—" : String(v)}</span>
    </div>
  );
}

function PayloadView({ type, payload: p }: { type: string; payload: Record<string, unknown> }) {
  if (type === "send_email") {
    return (
      <div className="payload">
        <Field k="To" v={p.to} />
        <Field k="Subject" v={p.subject} />
        <pre className="draft">{String(p.body ?? "")}</pre>
      </div>
    );
  }
  if (type === "create_event") {
    return (
      <div className="payload">
        <Field k="Title" v={p.summary} />
        <Field k="Starts" v={fmtDate(p.start as string)} />
        <Field k="Ends" v={fmtDate(p.end as string)} />
        {p.link ? <Field k="Link" v={p.link} /> : null}
        {p.description ? <Field k="Notes" v={p.description} /> : null}
      </div>
    );
  }
  if (type === "review_email") {
    const reasons = (p.reasons as string[] | undefined) ?? [];
    return (
      <div className="payload">
        <Field k="Agent's guess" v={p.label} />
        <Field k="Confidence" v={typeof p.confidence === "number" ? p.confidence.toFixed(2) : null} />
        <Field k="Why flagged" v={reasons.map((r) => REASON_NAMES[r] ?? r).join(", ")} />
        <p className="muted small">Nothing is sent or created. Approving only records that you checked it.</p>
      </div>
    );
  }
  return (
    <div className="payload">
      <Field k="Company" v={p.company} />
      <Field k="Role" v={p.role} />
      <Field k="New status" v={p.label} />
      {p.deadline ? <Field k="Deadline" v={fmtDate(p.deadline as string)} /> : null}
      {p.interview_at ? <Field k="Interview" v={fmtDate(p.interview_at as string)} /> : null}
    </div>
  );
}

function PayloadEditor({ type, value, onChange }: {
  type: string;
  value: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
}) {
  const set = (k: string) => (e: { target: { value: string } }) => onChange({ ...value, [k]: e.target.value });
  if (type === "send_email") {
    return (
      <div className="payload editor">
        <label>To<input value={String(value.to ?? "")} onChange={set("to")} /></label>
        <label>Subject<input value={String(value.subject ?? "")} onChange={set("subject")} /></label>
        <label>Body<textarea rows={9} value={String(value.body ?? "")} onChange={set("body")} /></label>
      </div>
    );
  }
  return (
    <div className="payload editor">
      <label>Title<input value={String(value.summary ?? "")} onChange={set("summary")} /></label>
      <label>Notes<textarea rows={3} value={String(value.description ?? "")} onChange={set("description")} /></label>
      <p className="muted small">Times come from the email and can't be edited here; reject instead.</p>
    </div>
  );
}
