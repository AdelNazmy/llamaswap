// What the page asks the proxy for. Three open answers carry everything the page redraws every
// second — /health (role snapshots), /metrics (counters, unauthenticated by design for scrapers)
// and /v1/models (needs the key when one is set) — and /v1/events streams lifecycle events.

export interface RoleStatus {
  role?: string
  state: string
  model: string | null
  port?: number
  detail?: string
  idle_seconds?: number
  [k: string]: unknown
}

export interface Health {
  status: string
  current_model?: RoleStatus | null
  embedding?: RoleStatus | null
  audio?: Record<string, RoleStatus | null>
  image?: RoleStatus | null
  music?: RoleStatus | null
  video?: RoleStatus | null
  registry?: { degraded?: boolean; warnings?: string[] }
  [k: string]: unknown
}

export interface ModelEntry {
  id: string
  role: string
  description?: string
  family?: string
  capabilities?: string[] | Record<string, unknown>
  context_length?: number
  vram_gb?: number
  gpu?: string
  gpu_groups?: string[]
  idle_unload_seconds?: number
  state: string
  loaded?: boolean
  [k: string]: unknown
}

export interface RegistryInfo {
  models: string[]
  roles: Record<string, string[]>
  smallest_llm?: string | null
  llm_vram_mb?: number | null
  warnings?: string[]
  degraded?: boolean
}

/** One SSE lifecycle event, with the local arrival time attached. */
export interface LsEvent {
  event: string
  data: Record<string, unknown>
  at: number
}

let apiKey: string | null = null
try { apiKey = localStorage.getItem("llamaswap.key") } catch { /* storage may be blocked */ }
const listeners = new Set<() => void>()
let needKey = false
export const auth = {
  get needed() { return needKey },
  get key() { return apiKey },
  set(k: string) {
    apiKey = k || null
    try { if (k) localStorage.setItem("llamaswap.key", k); else localStorage.removeItem("llamaswap.key") } catch { /* as above */ }
    needKey = false
    listeners.forEach((f) => f())
  },
  subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
}

export function headers(admin = false): Record<string, string> {
  const h: Record<string, string> = {}
  if (apiKey) { h["X-Api-Key"] = apiKey; if (admin) h["X-Admin-Key"] = apiKey }
  return h
}

export class HttpError extends Error {
  status: number
  constructor(status: number, message: string) { super(message); this.status = status }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(new URL(path, document.baseURI), {
    cache: "no-store", ...init, headers: { ...headers(), ...(init?.headers as Record<string, string> | undefined) },
  })
  if (r.status === 401) {
    if (!needKey) { needKey = true; listeners.forEach((f) => f()) }
    throw new HttpError(401, "an API key is required")
  }
  if (!r.ok) {
    let msg = r.statusText
    try { const j = await r.json(); msg = j?.error?.message ?? msg } catch { /* not JSON */ }
    throw new HttpError(r.status, msg)
  }
  return (await r.json()) as T
}

/** Load or unload a model (admin). Answers with the post-action /health snapshot. */
export const modelAction = (model: string, op: "load" | "unload") =>
  api<Health>("/v1/models/" + encodeURIComponent(model) + "/" + op, { method: "POST", headers: headers(true) })

// -- /metrics ----------------------------------------------------------------

export type MetricLabels = Record<string, string>
export interface MetricSample { labels: MetricLabels; value: number }
/** name -> samples, from one /metrics scrape. */
export type Metrics = Map<string, MetricSample[]>

/** Parses Prometheus text exposition; the proxy's counters are all plain integers. */
export function parseMetrics(text: string): Metrics {
  const out: Metrics = new Map()
  for (const line of text.split("\n")) {
    if (!line || line[0] === "#") continue
    const brace = line.indexOf("{")
    const cut = brace < 0 ? line.indexOf(" ") : line.indexOf("} ")
    if (cut < 0) continue
    const name = (brace < 0 ? line.slice(0, cut) : line.slice(0, brace)).trim()
    const raw = brace < 0 ? line.slice(cut + 1) : line.slice(brace + 1, cut)
    const value = Number(line.slice(line.lastIndexOf(" ") + 1))
    if (!name || !Number.isFinite(value)) continue
    const labels: MetricLabels = {}
    if (brace >= 0) {
      for (const m of raw.matchAll(/(\w+)="([^"]*)"/g)) labels[m[1]] = m[2]
    }
    const list = out.get(name)
    if (list) list.push({ labels, value })
    else out.set(name, [{ labels, value }])
  }
  return out
}

export const metricSum = (m: Metrics, name: string, match?: (l: MetricLabels) => boolean): number => {
  let sum = 0
  for (const s of m.get(name) ?? []) if (!match || match(s.labels)) sum += s.value
  return sum
}

// -- /admin/settings ---------------------------------------------------------

/** One switch's spec as the proxy describes it: type, limits, and which card it sits in. */
export interface SettingSpec {
  key: string
  group: string
  type: "bool" | "int" | "float" | "enum"
  label: string
  description: string
  unit?: string
  min?: number
  max?: number
  step?: number
  options?: string[]
  nullable?: boolean
}

export type SettingValue = boolean | number | string | null

/** GET /admin/settings: the editable values, the env baseline under them, the stored
 *  overrides, and the boot-only settings the page shows read-only. */
export interface AdminSettings {
  settings: Record<string, SettingValue>
  defaults: Record<string, SettingValue>
  overrides: Record<string, SettingValue>
  specs: SettingSpec[]
  boot: Record<string, string | number | boolean>
}

/** Flips switches while the proxy runs; the answer carries the new full state. */
export const adminSettings = () => api<AdminSettings>("/admin/settings")
export const putAdminSettings = (patch: Record<string, SettingValue>) =>
  api<AdminSettings>("/admin/settings", {
    method: "PUT",
    headers: { ...headers(true), "content-type": "application/json" },
    body: JSON.stringify(patch),
  })
export const resetAdminSettings = () =>
  api<AdminSettings>("/admin/settings/reset", { method: "POST", headers: headers(true) })

/** Re-reads backend/*.yaml into the registry (per-model configs, warnings). */
export const registryReload = () =>
  api<{ reloaded: boolean; models: string[]; warnings?: string[]; degraded?: boolean }>(
    "/v1/registry/reload", { method: "POST", headers: headers(true) })

// -- /v1/events (SSE) --------------------------------------------------------

/** Reads the proxy's event stream with the key in a header (EventSource cannot send one). */
export function streamEvents(onEvent: (e: LsEvent) => void, onDown: () => void): () => void {
  let stop = false
  let ctl: AbortController | null = null
  const run = async () => {
    while (!stop) {
      ctl = new AbortController()
      try {
        const r = await fetch(new URL("/v1/events", document.baseURI), {
          headers: headers(), cache: "no-store", signal: ctl.signal,
        })
        if (!r.ok || !r.body) throw new HttpError(r.status, r.statusText)
        const reader = r.body.getReader()
        const decoder = new TextDecoder()
        let buf = ""
        for (;;) {
          const { done, value } = await reader.read()
          if (done) break
          buf += decoder.decode(value, { stream: true })
          for (let nl; (nl = buf.indexOf("\n\n")) >= 0;) {
            const chunk = buf.slice(0, nl)
            buf = buf.slice(nl + 2)
            for (const line of chunk.split("\n")) {
              const rest = line.startsWith("data: ") ? line.slice(6) : null
              if (rest === null) continue
              try {
                const j = JSON.parse(rest) as { event: string; data: Record<string, unknown> }
                if (j.event) onEvent({ ...j, at: Date.now() })
              } catch { /* keep-alive or malformed */ }
            }
          }
        }
      } catch (e) {
        if (stop) return
        if (!(e instanceof HttpError)) { onDown(); await new Promise((f) => setTimeout(f, 4000)); continue }
        if (e.status === 401) { if (!needKey) { needKey = true; listeners.forEach((f) => f()) } return }
        onDown(); await new Promise((f) => setTimeout(f, 4000))
      } finally {
        ctl?.abort()
        ctl = null
      }
    }
  }
  void run()
  return () => { stop = true; ctl?.abort() }
}
