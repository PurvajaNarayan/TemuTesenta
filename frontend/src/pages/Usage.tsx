import { useEffect, useMemo, useState } from "react";
import { api, type LLMStatus, type Usage } from "../api";

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg border bg-white p-4">
      <div className="text-xs uppercase tracking-wide text-slate-500">{label}</div>
      <div className="text-2xl font-semibold tabular-nums">{value}</div>
    </div>
  );
}

export default function UsagePage({ status }: { status: LLMStatus | null }) {
  const [days, setDays] = useState(14);
  const [usage, setUsage] = useState<Usage | null>(null);
  useEffect(() => { api.usage(days).then(setUsage); }, [days]);

  // Pivot per_day into rows = day, columns = task.
  const { dayRows, tasks } = useMemo(() => {
    const tasks = [...new Set(usage?.per_day.map((r) => r.task) ?? [])].sort();
    const byDay = new Map<string, Record<string, number>>();
    usage?.per_day.forEach((r) => {
      byDay.set(r.day, { ...(byDay.get(r.day) ?? {}), [r.task]: r.calls });
    });
    return { dayRows: [...byDay.entries()].sort((a, b) => b[0].localeCompare(a[0])), tasks };
  }, [usage]);

  if (!usage) return <p className="text-sm text-slate-500">Loading…</p>;
  const t = usage.totals;

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <h2 className="text-lg font-semibold">LLM usage</h2>
        <select value={days} onChange={(e) => setDays(Number(e.target.value))}
          className="rounded border px-2 py-1 text-sm">
          {[1, 7, 14, 30, 90].map((d) => <option key={d} value={d}>Last {d} day{d > 1 ? "s" : ""}</option>)}
        </select>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <Stat label="Model calls" value={t.real_calls} />
        <Stat label="Cache hits" value={t.cache_hits} />
        <Stat label="Failure rate" value={`${(t.failure_rate * 100).toFixed(1)}%`} />
        <Stat label="Limit errors" value={t.limit_errors} />
        <Stat label="Queue pending" value={status?.queue.pending ?? 0} />
      </div>

      <section>
        <h3 className="mb-2 font-medium">By task</h3>
        <div className="overflow-x-auto rounded-lg border bg-white">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-left text-slate-600">
              <tr>
                {["Task", "Route", "Calls", "Cache hits", "Failures", "Failure rate", "Limit errors",
                  "Avg latency", "Input chars", "Output chars"].map((h) => (
                  <th key={h} className="px-3 py-2 font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {usage.by_task.map((r) => (
                <tr key={`${r.task}-${r.provider}-${r.model}`} className="border-t">
                  <td className="px-3 py-2">{r.task}</td>
                  <td className="px-3 py-2 text-slate-500">{r.provider}:{r.model}</td>
                  <td className="px-3 py-2 tabular-nums">{r.real_calls}</td>
                  <td className="px-3 py-2 tabular-nums">{r.cache_hits}</td>
                  <td className="px-3 py-2 tabular-nums">{r.failures}</td>
                  <td className="px-3 py-2 tabular-nums">{(r.failure_rate * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2 tabular-nums">{r.limit_errors}</td>
                  <td className="px-3 py-2 tabular-nums">
                    {r.avg_latency_ms !== null ? `${(r.avg_latency_ms / 1000).toFixed(1)}s` : "—"}
                  </td>
                  <td className="px-3 py-2 tabular-nums">{r.input_chars.toLocaleString()}</td>
                  <td className="px-3 py-2 tabular-nums">{r.output_chars.toLocaleString()}</td>
                </tr>
              ))}
              {usage.by_task.length === 0 && (
                <tr><td colSpan={10} className="px-3 py-4 text-slate-500">No LLM calls yet.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <h3 className="mb-2 font-medium">Calls per day by task</h3>
        <div className="overflow-x-auto rounded-lg border bg-white">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-left text-slate-600">
              <tr>
                <th className="px-3 py-2 font-medium">Day</th>
                {tasks.map((task) => <th key={task} className="px-3 py-2 font-medium">{task}</th>)}
              </tr>
            </thead>
            <tbody>
              {dayRows.map(([day, counts]) => (
                <tr key={day} className="border-t">
                  <td className="px-3 py-2">{day}</td>
                  {tasks.map((task) => (
                    <td key={task} className="px-3 py-2 tabular-nums">{counts[task] ?? 0}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {status && (
        <section>
          <h3 className="mb-2 font-medium">Routing (from .env)</h3>
          <div className="flex flex-wrap gap-2 text-xs">
            {Object.entries(status.routes).map(([task, route]) => (
              <span key={task} className="rounded border bg-white px-2 py-1">
                {task} → <code>{route}</code>
              </span>
            ))}
            <span className="rounded border bg-white px-2 py-1">fallback → <code>{status.fallback}</code></span>
          </div>
        </section>
      )}

      {usage.recent_errors.length > 0 && (
        <section>
          <h3 className="mb-2 font-medium">Recent errors</h3>
          <ul className="space-y-1 text-sm">
            {usage.recent_errors.map((e, i) => (
              <li key={i} className="rounded border bg-white px-3 py-2">
                <span className="text-slate-500">{new Date(e.at).toLocaleString()} · {e.task}</span>
                {e.limit_error && <span className="ml-2 rounded bg-amber-100 px-1 text-amber-800">limit</span>}
                <div className="truncate text-slate-700">{e.error}</div>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
