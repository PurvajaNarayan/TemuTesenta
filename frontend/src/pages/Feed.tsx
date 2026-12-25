import { useEffect, useState } from "react";
import { api, type Job, type Profile } from "../api";

const TIER_STYLE: Record<string, string> = {
  A: "bg-emerald-100 text-emerald-800",
  B: "bg-sky-100 text-sky-800",
  hidden: "bg-slate-200 text-slate-600",
  unscored: "bg-slate-100 text-slate-500",
};

function ago(iso: string | null): string {
  if (!iso) return "";
  const h = (Date.now() - new Date(iso).getTime()) / 3.6e6;
  return h < 1 ? "<1h ago" : h < 48 ? `${Math.round(h)}h ago` : `${Math.round(h / 24)}d ago`;
}

export default function JobList() {
  const [window, setWindow] = useState<"24h" | "36h">("24h");
  const [showAll, setShowAll] = useState(false);
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.profile().then(setProfile).catch(() => {}); }, []);
  useEffect(() => {
    setJobs(null);
    api.jobs({ window, ...(showAll ? { tier: "all" } : {}) })
      .then(setJobs).then(() => setError(null)).catch((e) => setError(String(e)));
  }, [window, showAll]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-4 text-sm">
        <div className="inline-flex rounded border bg-white p-0.5">
          {(["24h", "36h"] as const).map((w) => (
            <button key={w} onClick={() => setWindow(w)}
              className={`px-3 py-1 rounded ${window === w ? "bg-slate-900 text-white" : ""}`}>
              Last {w}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
          Include low-score and unscored
        </label>
        <span className="ml-auto text-slate-500">{jobs ? `${jobs.length} jobs` : "Loading…"}</span>
      </div>

      {profile && (
        <p className="text-xs text-slate-500">
          Titles: {profile.titles.join(", ") || "none set"} · Resumes:{" "}
          {profile.resumes.join(", ") || "none yet"}
        </p>
      )}
      {profile && profile.resumes.length === 0 && (
        <p className="rounded border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
          Add your resumes to <code>{profile.resumes_dir}</code> so jobs can be matched and
          scored. They're picked up on the next discovery run.
        </p>
      )}
      {error && <p className="text-sm text-red-700">{error}</p>}
      {jobs && jobs.length === 0 && (
        <p className="text-sm text-slate-500">
          No matching jobs yet. Try "Last 36h" or "Include low-score and unscored".
        </p>
      )}

      <ul className="divide-y rounded-lg border bg-white">
        {(jobs ?? []).map((j) => (
          <li key={j.id} className="p-4">
            <div className="flex items-start gap-3">
              <div className="min-w-0 flex-1">
                <a href={j.apply_url} target="_blank" rel="noreferrer"
                  className="font-medium hover:underline">{j.title}</a>
                <div className="text-sm text-slate-600">
                  {j.company} · {j.location ?? "Unknown location"}{j.remote ? " · Remote" : ""}
                  {j.salary ? ` · ${j.salary}` : ""}
                </div>
                {j.one_line_reason && <p className="mt-1 text-sm">{j.one_line_reason}</p>}
                <div className="mt-1 text-xs text-slate-400">
                  {j.resume && <>Best resume: <span className="text-slate-600">{j.resume}</span> · </>}
                  posted {ago(j.posted_at) || "date unknown"}
                </div>
              </div>
              <div className="text-right">
                <div className="text-xl font-semibold tabular-nums">{j.match_score ?? "—"}</div>
                <span className={`rounded px-1.5 py-0.5 text-xs font-medium ${TIER_STYLE[j.tier]}`}>
                  {j.tier === "unscored" ? "not scored" : j.tier === "hidden" ? "low" : `Tier ${j.tier}`}
                </span>
              </div>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
