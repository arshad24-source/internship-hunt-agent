import { useState } from "react";
import { api, type EmailDetail } from "../api";
import {
  ACTION_NAMES, Empty, ErrorNote, fmtDate, LabelPill, Pill, REASON_NAMES, StatusPill, useLoad,
} from "../ui";

export function Inbox({ version }: { version: number }) {
  const { data, error } = useLoad(() => api.emails(), version);
  const [selected, setSelected] = useState<EmailDetail | null>(null);
  const emails = data?.emails ?? [];

  return (
    <section>
      <header className="section-head">
        <div>
          <h2>Inbox</h2>
          <p className="muted">
            {data ? `${emails.length} emails, ${data.unprocessed} not processed yet.` : " "}
          </p>
        </div>
      </header>
      <ErrorNote error={error} />
      {data && emails.length === 0 && <Empty title="Inbox is empty" />}
      <div className="split">
        <table className="table">
          <thead>
            <tr>
              <th>Received</th>
              <th>Email</th>
              <th>Label</th>
              <th>Company / role</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {emails.map((e) => (
              <tr
                key={e.id}
                className={selected?.id === e.id ? "selected clickable" : "clickable"}
                onClick={async () => setSelected(await api.email(e.id))}
              >
                <td className="nowrap muted">{fmtDate(e.received_at, false)}</td>
                <td>
                  <div className="subject">{e.subject}</div>
                  <div className="muted small">{e.from}</div>
                </td>
                <td>
                  {e.label ? <LabelPill label={e.label} /> : <span className="muted">—</span>}
                  {e.confidence != null && (
                    <span className="muted small"> {Math.round(e.confidence * 100)}%</span>
                  )}
                </td>
                <td>
                  <div>{e.company ?? "—"}</div>
                  <div className="muted small">{e.role ?? ""}</div>
                </td>
                <td>
                  <StatusPill status={e.status} />
                  {e.needs_review && (
                    <div className="reasons">
                      {e.review_reasons.map((r) => (
                        <Pill key={r} tone="warn">{REASON_NAMES[r] ?? r}</Pill>
                      ))}
                    </div>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {selected && (
          <aside className="drawer">
            <div className="row space-between">
              <h3>{selected.subject}</h3>
              <button className="btn btn-ghost" onClick={() => setSelected(null)}>Close</button>
            </div>
            <div className="muted small">
              {selected.from} → {selected.to} · {fmtDate(selected.received_at)}
            </div>
            <pre className="email-pre">{selected.body}</pre>
            <h4>Proposed actions</h4>
            {selected.actions.length === 0 && <p className="muted">None.</p>}
            <ul className="plain">
              {selected.actions.map((a) => (
                <li key={a.id}>
                  {ACTION_NAMES[a.type]} · v{a.version} <StatusPill status={a.status} />
                </li>
              ))}
            </ul>
            <h4>Audit trail</h4>
            <ol className="timeline">
              {selected.audit.map((x) => (
                <li key={x.id}>
                  <span className="muted small">{fmtDate(x.at)}</span> <code>{x.event}</code>{" "}
                  <span className="muted small">{x.actor}</span>
                </li>
              ))}
            </ol>
          </aside>
        )}
      </div>
    </section>
  );
}
