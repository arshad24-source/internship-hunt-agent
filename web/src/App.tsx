import { useCallback, useEffect, useState } from "react";
import { api, ApiError, setToken, type Meta } from "./api";
import { Inbox } from "./pages/Inbox";
import { Queue } from "./pages/Queue";
import { Audit, Evals, Outbox, Tracker } from "./pages/Views";

const TABS = ["queue", "inbox", "tracker", "outbox", "audit", "evals"] as const;
type Tab = (typeof TABS)[number];
const TAB_NAMES: Record<Tab, string> = {
  queue: "Approvals",
  inbox: "Inbox",
  tracker: "Tracker",
  outbox: "Outbox",
  audit: "Audit log",
  evals: "Evals",
};

function tabFromHash(): Tab {
  const h = window.location.hash.replace("#", "");
  return (TABS as readonly string[]).includes(h) ? (h as Tab) : "queue";
}

export default function App() {
  const [tab, setTab] = useState<Tab>(tabFromHash);
  const [version, setVersion] = useState(0);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [pending, setPending] = useState(0);
  const [toast, setToast] = useState<{ text: string; bad?: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const [needToken, setNeedToken] = useState(false);

  const refresh = useCallback(() => setVersion((v) => v + 1), []);
  const notify = useCallback((text: string, bad = false) => {
    setToast({ text, bad });
    window.setTimeout(() => setToast(null), 4000);
  }, []);

  useEffect(() => {
    const onHash = () => setTab(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    api.meta().then(setMeta).catch((e) => {
      if (e instanceof ApiError && e.status === 401) setNeedToken(true);
    });
    api.actions().then((d) => setPending(d.actions.length)).catch(() => undefined);
  }, [version]);

  const sync = async () => {
    setBusy(true);
    try {
      const r = await api.sync();
      notify(
        r.picked_up.length === 0
          ? "No new emails to process."
          : `Processed ${r.picked_up.length} email(s); ${r.awaiting_approval.length} waiting for approval.`,
      );
      refresh();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), true);
    } finally {
      setBusy(false);
    }
  };

  const reset = async () => {
    if (!window.confirm("Reset the demo inbox, tracker and outbox?")) return;
    setBusy(true);
    try {
      await api.reset();
      notify("Demo reset.");
      refresh();
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e), true);
    } finally {
      setBusy(false);
    }
  };

  const go = (t: Tab) => {
    window.location.hash = t;
    setTab(t);
  };

  if (needToken) return <TokenGate onSaved={() => { setNeedToken(false); refresh(); }} />;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden>✉</span>
          <div>
            <div className="brand-name">Internship Hunt Agent</div>
            <div className="muted small">
              Reads job emails, proposes replies, events and tracker updates. You approve.
            </div>
          </div>
        </div>
        <div className="row gap-s">
          {meta && (
            <div className="meta">
              <span className={`mode mode-${meta.mode}`}>{meta.mode === "demo" ? "Demo (fake inbox)" : "Personal"}</span>
              <span className="muted small">
                model: {meta.llm}
                {meta.daily_spend_cap_usd != null &&
                  ` · $${meta.spend_today_usd.toFixed(2)} / $${meta.daily_spend_cap_usd.toFixed(2)} today`}
              </span>
            </div>
          )}
          <button className="btn btn-primary" disabled={busy} onClick={sync}>
            {busy ? "Working…" : "Process new emails"}
          </button>
          {meta?.mode === "demo" && (
            <button className="btn" disabled={busy} onClick={reset}>Reset demo</button>
          )}
        </div>
      </header>

      <nav className="tabs">
        {TABS.map((t) => (
          <button key={t} className={`tab ${t === tab ? "tab-active" : ""}`} onClick={() => go(t)}>
            {TAB_NAMES[t]}
            {t === "queue" && pending > 0 && <span className="badge">{pending}</span>}
          </button>
        ))}
      </nav>

      <main className="content">
        {tab === "queue" && (
          <Queue version={version} onSync={sync} onChanged={(m) => { notify(m); refresh(); }} />
        )}
        {tab === "inbox" && <Inbox version={version} />}
        {tab === "tracker" && <Tracker version={version} />}
        {tab === "outbox" && <Outbox version={version} />}
        {tab === "audit" && <Audit version={version} />}
        {tab === "evals" && <Evals version={version} />}
      </main>

      {meta?.mode === "demo" && (
        <footer className="footer muted small">
          Demo mode: synthetic emails only, no Google account access, mock mailbox and calendar.
          Actions are rate-limited and LLM spend is capped per day.
        </footer>
      )}
      {toast && <div className={`toast ${toast.bad ? "toast-bad" : ""}`}>{toast.text}</div>}
    </div>
  );
}

function TokenGate({ onSaved }: { onSaved: () => void }) {
  const [value, setValue] = useState("");
  return (
    <div className="gate">
      <form
        className="card"
        onSubmit={(e) => {
          e.preventDefault();
          setToken(value.trim());
          onSaved();
        }}
      >
        <h2>Personal mode</h2>
        <p className="muted">Enter the API token configured on the server (HUNT_API_TOKEN).</p>
        <input type="password" autoFocus value={value} onChange={(e) => setValue(e.target.value)} />
        <button className="btn btn-primary" type="submit">Continue</button>
      </form>
    </div>
  );
}
