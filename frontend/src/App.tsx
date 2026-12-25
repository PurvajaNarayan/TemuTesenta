import { useEffect, useState } from "react";
import { api, type LLMStatus } from "./api";
import JobList from "./pages/Feed";
import UsagePage from "./pages/Usage";

function LimitBanner({ status, onResume }: { status: LLMStatus | null; onResume: () => void }) {
  if (!status?.paused) return null;
  const until = status.paused_until ? new Date(status.paused_until).toLocaleTimeString() : "later";
  return (
    <div role="alert" className="bg-amber-100 border-b border-amber-300 text-amber-900">
      <div className="mx-auto max-w-4xl px-4 py-2 flex flex-wrap items-center gap-3 text-sm">
        <strong>Claude usage limit reached.</strong>
        <span>Scoring is paused; queued jobs are kept. Retrying at {until}.</span>
        <button onClick={onResume} className="ml-auto underline">Retry now</button>
      </div>
    </div>
  );
}

export default function App() {
  const [showUsage, setShowUsage] = useState(false);
  const [status, setStatus] = useState<LLMStatus | null>(null);

  const refreshStatus = () => api.status().then(setStatus).catch(() => setStatus(null));
  useEffect(() => {
    refreshStatus();
    const t = setInterval(refreshStatus, 15000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="min-h-screen">
      <LimitBanner status={status} onResume={() => api.resume().then(refreshStatus)} />
      <main className="mx-auto max-w-4xl px-4 py-6">
        <div className="mb-4 flex items-baseline gap-3">
          <h1 className="text-xl font-semibold">{showUsage ? "LLM usage" : "Jobs"}</h1>
          <button onClick={() => setShowUsage(!showUsage)}
            className="ml-auto text-xs text-slate-500 hover:underline">
            {showUsage ? "← Back to jobs" : "LLM usage"}
          </button>
        </div>
        {showUsage ? <UsagePage status={status} /> : <JobList />}
      </main>
    </div>
  );
}
