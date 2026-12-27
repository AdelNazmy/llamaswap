// The page's copy of what the proxy remembers. One poll a second gathers the three answers that
// describe the whole process — /health, /v1/models and /metrics — and the SSE stream pushes
// lifecycle events as they happen. Counters become rates here (the page draws rates, the proxy
// keeps only totals), and each poll's model states are recorded so a view can draw the past.
import { useSyncExternalStore } from "react"
import { api, parseMetrics, streamEvents, type Health, type LsEvent, type Metrics, type ModelEntry, type RegistryInfo } from "./api"

const KEEP_S = 3600
const POLL_MS = 1000

export class Series {
  t: number[] = []
  c = new Map<string, (number | null)[]>()

  append(t: number, cols: Record<string, number | null>) {
    // Only what is later than everything held: a sample from before is not kept twice.
    if (t <= this.end) return
    this.t.push(t)
    const n = this.t.length
    for (const [k, v] of Object.entries(cols)) {
      let col = this.c.get(k)
      if (!col) { col = new Array(n - 1).fill(null); this.c.set(k, col) }
      col.push(v)
    }
    for (const col of this.c.values()) while (col.length < n) col.push(null)
    const cut = this.firstAfter(this.t[n - 1] - KEEP_S)
    if (cut > 64) { this.t.splice(0, cut); for (const col of this.c.values()) col.splice(0, cut) }
  }
  /** The first index whose time is later than `t`. */
  firstAfter(t: number): number {
    let lo = 0, hi = this.t.length
    while (lo < hi) { const m = (lo + hi) >> 1; if (this.t[m] <= t) lo = m + 1; else hi = m }
    return lo
  }
  col(k: string): (number | null)[] | undefined { return this.c.get(k) }
  has(k: string): boolean { const a = this.c.get(k); return !!a && a.some((v) => v !== null) }
  /** The latest value of a column among the last `within` samples. */
  last(k: string, within = 60): number | null {
    const a = this.c.get(k)
    if (a) for (let i = a.length - 1; i >= 0 && i >= a.length - within; --i) if (a[i] !== null) return a[i]
    return null
  }
  /** The latest nonzero value among the last `within` samples, so a tile holds
   *  the rate of the most recent activity instead of dropping to the zero an
   *  unchanged counter differences to. */
  lastNonZero(k: string, within = 60): number | null {
    const a = this.c.get(k)
    if (a) for (let i = a.length - 1; i >= 0 && i >= a.length - within; --i) if (a[i]) return a[i]
    return null
  }
  get end(): number { return this.t.length ? this.t[this.t.length - 1] : 0 }
}

// The proxy's model states, as the strip's codes: stopped, loading, ready, failed.
export const STATE_CODE: Record<string, number> = { stopped: 0, loading: 1, ready: 2, failed: 3 }
export const CODE_STATE: Record<number, string> = Object.fromEntries(Object.entries(STATE_CODE).map(([k, v]) => [v, k]))

/** A model's per-request rate extremes as the last scrape carried them:
 *  prefill (p) and decode (d), each as highest (Max) and lowest (Min) tok/s
 *  a backend reported since proxy start. Zero means none seen yet. */
export interface RateStats { pMax: number; pMin: number; dMax: number; dMin: number }

// Which chart class a request route belongs to; everything else the proxy serves is misc.
const CLASSES: [string, (route: string) => boolean][] = [
  ["gen", (r) => /^\/(v1\/(chat\/completions|completions|responses|messages)|completion)$/.test(r)],
  ["embed", (r) => /^\/(v1\/(embeddings|rerank(er)?s?|reranking)|api\/embed(dings)?|rerank)$/.test(r)],
  ["media", (r) => /^\/v1\/(audio|images|video)\//.test(r)],
]
const routeClass = (route: string) => CLASSES.find(([_, hit]) => hit(route))?.[0] ?? "misc"

// The token metric's direction label is input/output; the series and every page say in/out.
const TOKEN_DIR: Record<string, string> = { input: "in", output: "out" }

type Listener = () => void

class Store {
  series = new Series()
  live: Health | null = null
  models: ModelEntry[] | null = null
  registry: RegistryInfo | null = null
  /** Cumulative counters as the latest scrape carried them, for the tables. */
  metrics: Metrics | null = null
  /** Per-model per-request rate extremes (prefill/decode, max/min), from the latest scrape. */
  rateStats = new Map<string, RateStats>()
  /** The latest request's prefill / decode tok/s per model, as the backend reported them. */
  lastPrefill = new Map<string, number>()
  lastDecode = new Map<string, number>()
  events: LsEvent[] = []
  /** Seconds the last successful load of a model took, as its load event said. */
  lastLoad = new Map<string, number>()
  loaded = false
  error: string | null = null
  /** Null once /v1/models has answered; a message when the key is missing or the route refused. */
  modelsError: string | null = "Connecting…"
  version = 0
  private subs = new Set<Listener>()
  private timer: number | undefined
  private busy = false
  private users = 0
  private stopEvents: (() => void) | null = null
  private prev: { at: number; tokens: Map<string, number>; reqs: Map<string, number>; inTot: number; outTot: number } | null = null
  private registryAt = 0

  subscribe = (f: Listener) => {
    this.subs.add(f)
    if (++this.users === 1) this.start()
    return () => { this.subs.delete(f); if (--this.users === 0) this.stop() }
  }
  getVersion = () => this.version

  private start() {
    void this.poll()
    this.timer = window.setInterval(() => { if (!document.hidden) void this.poll() }, POLL_MS)
    document.addEventListener("visibilitychange", this.onVisible)
    this.stopEvents = streamEvents(this.onEvent, this.onDown)
  }
  private stop() {
    window.clearInterval(this.timer)
    document.removeEventListener("visibilitychange", this.onVisible)
    this.stopEvents?.()
    this.stopEvents = null
  }
  private onVisible = () => { if (!document.hidden) void this.poll() }
  private onDown = () => { /* the stream retries on its own; the footer shows freshness */ }

  private bump() { ++this.version; this.subs.forEach((f) => f()) }

  private onEvent = (e: LsEvent) => {
    this.events.push(e)
    if (this.events.length > 200) this.events.splice(0, this.events.length - 200)
    const model = typeof e.data.model === "string" ? e.data.model : null
    if (e.event === "model_loaded" && model) {
      const s = e.data.seconds
      if (typeof s === "number") this.lastLoad.set(model, s)
      void this.fetchRegistry()
    }
    if (e.event === "swap") void this.fetchRegistry()
    this.bump()
  }

  /** The models' role list is the registry's business; it changes on load/unload rarely enough
   *  that asking again per change is nothing. */
  private async fetchRegistry() {
    if (Date.now() - this.registryAt < 5000) return
    this.registryAt = Date.now()
    try { this.registry = await api<RegistryInfo>("/v1/registry/info") } catch { /* key or route */ }
    this.bump()
  }

  private async poll() {
    if (this.busy) return
    this.busy = true
    try {
      const [health, models, metricsText] = await Promise.all([
        api<Health>("/health"),
        api<{ data: ModelEntry[] }>("/v1/models").catch((e) => e),
        fetch(new URL("/metrics", document.baseURI), { cache: "no-store" }).then((r) => r.text()),
      ])
      this.live = health
      this.error = null
      if (models instanceof Error) {
        if (this.modelsError === null) this.modelsError = models.message
      } else {
        this.models = models.data
        this.modelsError = null
        void this.fetchRegistry()
      }
      this.ingest(metricsText)
      this.loaded = true
    } catch (e) {
      this.error = e instanceof Error ? e.message : String(e)
    } finally {
      this.busy = false
      this.bump()
    }
  }

  private ingest(text: string) {
    const metrics = parseMetrics(text)
    this.metrics = metrics
    const at = Date.now() / 1000
    const tokens = new Map<string, number>()
    for (const s of metrics.get("llamaswap_tokens_session_total") ?? []) {
      const model = s.labels.model, dir = TOKEN_DIR[s.labels.direction ?? ""]
      if (model && dir) tokens.set(dir + ":" + model, s.value)
    }
    const reqs = new Map<string, number>()
    // The routes the page itself polls never count: its own traffic would otherwise be the chart.
    const SELF = new Set(["/v1/models", "/api/v1/models", "/v1/registry/info", "/v1/registry/reload", "/v1/events", "/v1/model/info", "/admin/settings", "/admin/settings/reset"])
    for (const s of metrics.get("llamaswap_http_requests_total") ?? []) {
      const route = s.labels.route
      if (!route || SELF.has(route) || route === "/health" || route === "/metrics" || route === "/" || route === "/favicon.ico" || route === "/docs") continue
      const k = (s.labels.status && Number(s.labels.status) >= 400 ? "err" : routeClass(route))
      reqs.set(k, (reqs.get(k) ?? 0) + s.value)
    }
    // Per-request rate extremes, as the proxy's gauges carried them.
    const rateStats = new Map<string, RateStats>()
    for (const s of metrics.get("llamaswap_token_rate_tps") ?? []) {
      const model = s.labels.model
      if (!model) continue
      let e = rateStats.get(model)
      if (!e) { e = { pMax: 0, pMin: 0, dMax: 0, dMin: 0 }; rateStats.set(model, e) }
      const isMax = s.labels.stat === "max"
      if (s.labels.direction === "input") { if (isMax) e.pMax = s.value; else e.pMin = s.value }
      else { if (isMax) e.dMax = s.value; else e.dMin = s.value }
    }
    this.rateStats = rateStats
    const lastDecode = new Map<string, number>()
    for (const s of metrics.get("llamaswap_last_decode_tps") ?? [])
      if (s.labels.model) lastDecode.set(s.labels.model, s.value)
    this.lastDecode = lastDecode
    const lastPrefill = new Map<string, number>()
    for (const s of metrics.get("llamaswap_last_prefill_tps") ?? [])
      if (s.labels.model) lastPrefill.set(s.labels.model, s.value)
    this.lastPrefill = lastPrefill
    let inTot = 0, outTot = 0
    for (const [k, v] of tokens) {
      if (k.startsWith("in:")) inTot += v
      else outTot += v
    }
    const cols: Record<string, number | null> = {}
    if (this.prev) {
      const dt = Math.max(0.25, at - this.prev.at)
      const rate = (cur: number | undefined, old: number | undefined) =>
        cur !== undefined && old !== undefined && cur >= old ? (cur - old) / dt : null
      // Per model, plus the page-wide totals the overview draws.
      for (const [k, v] of tokens) {
        const r = rate(v, this.prev.tokens.get(k))
        if (r !== null) cols["tok_" + k] = Math.round(r * 100) / 100
      }
      const inR = rate(inTot, this.prev.inTot), outR = rate(outTot, this.prev.outTot)
      if (inR !== null) cols["tok_in"] = Math.round(inR * 100) / 100
      if (outR !== null) cols["tok_out"] = Math.round(outR * 100) / 100
      for (const [k, v] of reqs) {
        const r = rate(v, this.prev.reqs.get(k))
        if (r !== null) cols["req:" + k] = Math.round(r * 100) / 100
      }
    }
    // Each model's state, as a code the state strip can colour.
    for (const m of this.models ?? []) cols["s:" + m.id] = STATE_CODE[m.state] ?? 0
    this.series.append(at, cols)
    this.prev = { at, tokens, reqs, inTot, outTot }
  }
}

export const store = new Store()

/** Subscribes the component to the store; the store polls while anything is subscribed. */
export function useStore(): Store {
  useSyncExternalStore(store.subscribe, store.getVersion)
  return store
}
