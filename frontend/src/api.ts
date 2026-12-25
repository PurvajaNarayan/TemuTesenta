// Typed client for the TemuTesenta backend (proxied at /api by Vite).

export type Tier = "A" | "B" | "hidden" | "unscored";

export interface Job {
  id: number;
  source: string;
  company: string;
  title: string;
  location: string | null;
  remote: boolean;
  apply_url: string;
  posted_at: string | null;
  first_seen_at: string;
  salary: string | null;
  similarity: number | null;
  resume: string | null;
  tier: Tier;
  match_score: number | null;
  matched_must_haves: string[];
  missing_must_haves: string[];
  dealbreakers: string[];
  one_line_reason: string | null;
  rule_reasons: string[];
}

export interface LLMStatus {
  paused: boolean;
  paused_until: string | null;
  reason: string | null;
  last_limit_at: string | null;
  queue: Record<string, number>;
  routes: Record<string, string>;
  fallback: string;
}

export interface UsageRow {
  task: string;
  provider: string;
  model: string;
  calls: number;
  real_calls: number;
  cache_hits: number;
  failures: number;
  failure_rate: number;
  limit_errors: number;
  avg_latency_ms: number | null;
  input_chars: number;
  output_chars: number;
}

export interface Usage {
  days: number;
  per_day: { day: string; task: string; calls: number }[];
  by_task: UsageRow[];
  totals: { calls: number; real_calls: number; cache_hits: number; failures: number;
            limit_errors: number; failure_rate: number };
  recent_errors: { at: string; task: string; error: string | null; limit_error: boolean }[];
}

export interface Profile {
  titles: string[];
  resumes: string[];
  profile_file: string;
  resumes_dir: string;
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  jobs: (params: Record<string, string>) =>
    req<Job[]>(`/jobs?${new URLSearchParams(params).toString()}`),
  status: () => req<LLMStatus>("/llm/status"),
  resume: () => req<{ status: string }>("/llm/resume", { method: "POST" }),
  usage: (days = 14) => req<Usage>(`/llm/usage?days=${days}`),
  profile: () => req<Profile>("/profile"),
};
