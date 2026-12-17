import { Fragment, useState } from "react";
import { api } from "../api";
import { Empty, ErrorNote, fmtDate, LabelPill, pct, Pill, useLoad } from "../ui";

const STATUS_TO_LABEL: Record<string, string> = {
  applied: "applied",
  assessment: "online_assessment",
  online_assessment: "online_assessment",
  interviewing: "interview",
  interview: "interview",
  rejected: "rejection",
  offer: "offer",
};

export function Tracker({ version }: { version: number }) {
  const { data, error } = useLoad(() => api.tracker(), version);
  const [open, setOpen] = useState<number | null>(null);
  const apps = data?.applications ?? [];
  return (
    <section>
      <header className="section-head">
        <div>
          <h2>Application tracker</h2>
          <p className="muted">
            Status changes follow a fixed state machine in code. A rejection can't silently turn
            back into "applied", and reopenings are flagged for review.
          </p>
        </div>
      </header>
      <ErrorNote error={error} />
      {data && apps.length === 0 && (
        <Empty title="No applications yet">Approve tracker updates in the queue to fill this in.</Empty>
      )}
      {apps.length > 0 && (
        <table className="table">
          <thead>
            <tr>
              <th>Company</th>
              <th>Role</th>
              <th>Status</th>
              <th>Next date</th>
              <th>Updated</th>
            </tr>
          </thead>
          <tbody>
            {apps.map((a) => (
              <Fragment key={a.id}>
                <tr className="clickable" onClick={() => setOpen(open === a.id ? null : a.id)}>
                  <td className="subject">{a.company}</td>
                  <td>{a.role}</td>
                  <td><LabelPill label={STATUS_TO_LABEL[a.status] ?? a.status} /></td>
                  <td className="nowrap">
                    {a.interview_at ? `Interview ${fmtDate(a.interview_at)}` : a.next_deadline ? `Due ${fmtDate(a.next_deadline)}` : "—"}
                  </td>
                  <td className="nowrap muted">{fmtDate(a.updated_at)}</td>
                </tr>
                {open === a.id && (
                  <tr className="history-row">
                    <td colSpan={5}>
                      <ol className="timeline">
                        {a.history.map((h, i) => (
                          <li key={i}>
                            <span className="muted small">{fmtDate(h.at)}</span>{" "}
                            {h.from ?? "new"} → <strong>{h.to}</strong>{" "}
                            <Pill tone={h.outcome === "blocked" ? "bad" : h.outcome === "reopened" ? "warn" : "ok"}>
                              {h.outcome}
                            </Pill>
                          </li>
                        ))}
                      </ol>
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

export function Outbox({ version }: { version: number }) {
  const { data, error } = useLoad(() => api.outbox(), version);
  return (
    <section>
      <header className="section-head">
        <div>
          <h2>Outbox &amp; calendar</h2>
          <p className="muted">
            What approved actions actually did. In demo mode these go to a mock mailbox and a mock
            calendar; nothing leaves the server.
          </p>
        </div>
      </header>
      <ErrorNote error={error} />
      <div className="two-col">
        <div>
          <h3>Sent replies ({data?.sent.length ?? 0})</h3>
          {data && data.sent.length === 0 && <Empty title="Nothing sent">Only approved replies appear here.</Empty>}
          <div className="stack">
            {data?.sent.map((m, i) => (
              <article className="card compact" key={i}>
                <div className="subject">{m.subject}</div>
                <div className="muted small">to {m.to} · {fmtDate(m.sent_at)}</div>
                <pre className="draft">{m.body}</pre>
              </article>
            ))}
          </div>
        </div>
        <div>
          <h3>Calendar events ({data?.events.length ?? 0})</h3>
          {data && data.events.length === 0 && <Empty title="No events">Only approved events appear here.</Empty>}
          <div className="stack">
            {data?.events.map((e) => (
              <article className="card compact" key={e.id}>
                <div className="subject">{e.summary}</div>
                <div className="muted small">{fmtDate(e.start)} – {fmtDate(e.end)}</div>
                {e.link && <div className="small mono">{e.link}</div>}
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

export function Audit({ version }: { version: number }) {
  const { data, error } = useLoad(() => api.audit(), version);
  return (
    <section>
      <header className="section-head">
        <div>
          <h2>Audit log</h2>
          <p className="muted">Append-only. Holds ids, hashes and statuses, never email content.</p>
        </div>
      </header>
      <ErrorNote error={error} />
      <table className="table dense">
        <thead>
          <tr>
            <th>Time</th>
            <th>Actor</th>
            <th>Event</th>
            <th>Email</th>
            <th>Action</th>
            <th>Details</th>
          </tr>
        </thead>
        <tbody>
          {data?.entries.map((x) => (
            <tr key={x.id}>
              <td className="nowrap muted">{fmtDate(x.at)}</td>
              <td className="nowrap">{x.actor}</td>
              <td><code>{x.event}</code></td>
              <td className="mono small">{x.email_id ?? ""}</td>
              <td className="mono small">{x.action_id ?? ""}</td>
              <td className="mono small details">{Object.keys(x.details).length ? JSON.stringify(x.details) : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function Evals({ version }: { version: number }) {
  const { data, error } = useLoad(() => api.evals(), version);
  const rows = data?.results ?? [];
  return (
    <section>
      <header className="section-head">
        <div>
          <h2>Evals</h2>
          <p className="muted">
            Scored against synthetic, labelled emails. <code>synthetic_hard_v1</code> is
            paraphrased and full of keyword traps; <code>synthetic_v1</code> is the regression set.
          </p>
        </div>
      </header>
      <ErrorNote error={error} />
      {data && rows.length === 0 && <Empty title="No eval results committed yet" />}
      {rows.length > 0 && (
        <table className="table">
          <thead>
            <tr>
              <th>Run</th>
              <th>Dataset</th>
              <th className="num">n</th>
              <th className="num">Label acc.</th>
              <th className="num">Company</th>
              <th className="num">Role</th>
              <th className="num">Deadline</th>
              <th className="num">Interview</th>
              <th className="num">Review P / R</th>
              <th className="num">$ / email</th>
              <th className="num">p50 / p95</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.name}-${r.dataset}`}>
                <td>
                  <div className="subject">{r.name}</div>
                  <div className="muted small">{r.model}</div>
                </td>
                <td className="mono small">{r.dataset}</td>
                <td className="num">{r.n}</td>
                <td className="num strong">{pct(r.accuracy)}</td>
                <td className="num">{pct(r.extraction.company)}</td>
                <td className="num">{pct(r.extraction.role)}</td>
                <td className="num">{pct(r.extraction.deadline)}</td>
                <td className="num">{pct(r.extraction.interview_datetime)}</td>
                <td className="num">{pct(r.routing.precision)} / {pct(r.routing.recall)}</td>
                <td className="num">{r.cost_per_email_usd == null ? "n/a" : `$${r.cost_per_email_usd.toFixed(5)}`}</td>
                <td className="num nowrap">{r.latency_p50_ms} / {r.latency_p95_ms} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
