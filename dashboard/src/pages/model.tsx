// One model: what it is, what the proxy has counted on it, and how its state and throughput moved
// over the window.
import { useState } from "react"
import { Chart, type Line } from "@/components/chart"
import { Empty, Kpi, Panel, StateDot, stateOf } from "@/components/bits"
import { Button } from "@/components/ui/button"
import { modelAction, type Metrics, type ModelEntry } from "@/lib/api"
import { fDur, fNum, fSig } from "@/lib/format"
import { CODE_STATE, useStore, type RateStats } from "@/lib/store"
import { useRange } from "@/lib/ui"
import { EventFeed, ROLE_LABEL } from "@/pages/overview"

export function ModelPage({ id, model }: { id: string; model?: ModelEntry }) {
  const s = useStore()
  const range = useRange()
  const [busy, setBusy] = useState<"load" | "unload" | null>(null)
  const known = s.models?.some((m) => m.id === id)
  const m = model ?? s.models?.find((x) => x.id === id)
  const c = counterFor(s.metrics, id)
  const lastLoad = s.lastLoad.get(id)
  const caps = capsOf(m)
  const tokLines: Line[] = [
    { key: "tok_in:" + id, label: "Input" },
    { key: "tok_out:" + id, label: "Output" },
  ]
  const tokIn = s.series.lastNonZero("tok_in:" + id) ?? 0
  const tokOut = s.series.lastNonZero("tok_out:" + id) ?? 0
  const act = async (op: "load" | "unload") => {
    if (busy) return
    setBusy(op)
    try { await modelAction(id, op) } catch { /* the feed says what failed */ } finally { setBusy(null) }
  }

  if (!known) {
    return <Empty className="m-6">{s.modelsError ? "Set the API key to see the models." : `The proxy does not list '${id}'.`}</Empty>
  }
  return (
    <div className="flex flex-col gap-4 p-4 md:p-6">
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <StateDot state={m?.state} />
            <h2 className="truncate text-lg font-semibold tracking-tight">{id}</h2>
            {m?.role && <span className="rounded bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">{ROLE_LABEL[m.role] ?? m.role}</span>}
          </div>
          {m?.description && <p className="mt-1 max-w-prose text-sm text-muted-foreground">{m.description}</p>}
        </div>
        <div className="flex gap-1.5">
          <Button variant="outline" size="sm" disabled={busy !== null || m?.state === "ready" || m?.state === "loading"} onClick={() => act("load")}>Load</Button>
          <Button variant="outline" size="sm" disabled={busy !== null || m?.state === "stopped"} onClick={() => act("unload")}>Unload</Button>
        </div>
      </div>

      {m?.state === "failed" && (
        <div className="flex flex-wrap items-baseline gap-x-2 rounded-lg border border-bad/40 bg-bad/10 px-3 py-2 text-sm">
          <span className="font-medium">This model failed to load</span>
          <span className="min-w-0 text-muted-foreground">{roleDetail(s, m.role) || "no reason was given"}</span>
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Kpi label="State" value={<span className="flex items-center gap-2"><StateDot state={m?.state} />{stateOf(m?.state).label}</span>} detail={m?.gpu ? `on ${m.gpu}` : undefined} />
        <Kpi label="Context" value={m?.context_length ? fNum(m.context_length) : "–"} unit={m?.context_length ? "tokens" : undefined} detail={m?.family ?? undefined} />
        <Kpi label="Configured VRAM" value={m?.vram_gb ?? "–"} unit={m?.vram_gb ? "GB" : undefined} detail={m?.gpu_groups?.length ? `groups: ${m.gpu_groups.join(", ")}` : "the guard's ranking uses this"} />
        <Kpi label="Idle unload" value={m?.idle_unload_seconds ? fDur(m.idle_unload_seconds) : "never"} detail={m?.idle_unload_seconds ? "after its last request" : "stays loaded until swapped"} />
        <Kpi label="Loads · unloads" value={`${c ? fNum(c.loads) : "–"} · ${c ? fNum(c.unloads) : "–"}`} detail={c?.failures ? `${fNum(c.failures)} failed` : "no failed loads"} />
        <Kpi label="Last load" value={lastLoad != null ? fDur(lastLoad) : "–"} detail={c?.loads ? `across ${fNum(c.loads)} load${c.loads === 1 ? "" : "s"}` : "as its load event said"} />
      </div>

      <Panel title="Throughput" description="Tokens per second while this model serves"
        action={<span className="num text-xs text-muted-foreground">{fSig(tokIn)} in · {fSig(tokOut)} out /s</span>}>
        <div className="flex flex-col gap-2.5">
          <Chart data={s.series} version={s.version} lines={tokLines} range={range} fmt={(v) => fSig(v)} stack height={190} />
          <RateExtremes stats={s.rateStats.get(id)} lastPrefill={s.lastPrefill.get(id)} lastDecode={s.lastDecode.get(id)} />
        </div>
      </Panel>

      <Panel title="State over time" description="This model's state across the time range">
        <StateRow s={s} id={id} range={range} />
      </Panel>

      {caps.length > 0 && (
        <Panel title="Capabilities">
          <div className="flex flex-wrap gap-1.5">
            {caps.map((cap) => <span key={cap} className="rounded bg-muted px-2 py-1 text-xs text-muted-foreground">{cap}</span>)}
          </div>
        </Panel>
      )}

      <Panel title="Events" description="Everything the proxy emitted about this model">
        <EventFeed s={s} limit={30} modelFilter={id} />
      </Panel>
    </div>
  )
}

function capsOf(m?: ModelEntry): string[] {
  const caps = m?.capabilities
  if (!caps) return []
  if (Array.isArray(caps)) return caps.map(String)
  return Object.entries(caps as Record<string, unknown>).filter(([, v]) => v !== false).map(([k]) => k)
}

/** The per-request prefill/decode extremes the proxy has recorded, under the chart. */
function RateExtremes({ stats, lastPrefill, lastDecode }: { stats?: RateStats; lastPrefill?: number; lastDecode?: number }) {
  const shown: [string, number, number][] = []
  if (stats && stats.pMax > 0) shown.push(["Prefill", stats.pMax, stats.pMin])
  if (stats && stats.dMax > 0) shown.push(["Decoding", stats.dMax, stats.dMin])
  if (shown.length === 0 && lastPrefill == null && lastDecode == null) return null
  return (
    <div className="flex flex-wrap items-baseline gap-x-6 gap-y-1 border-t pt-2.5 text-xs text-muted-foreground">
      {lastPrefill != null && (
        <span>Last prefill <span className="num text-foreground">{fNum(lastPrefill, 2)} t/s</span></span>
      )}
      {lastDecode != null && (
        <span>Last decode <span className="num text-foreground">{fNum(lastDecode, 2)} t/s</span></span>
      )}
      {shown.map(([label, max, min]) => (
        <span key={label}>
          {label} <span className="num text-foreground">{fSig(max)}</span> peak · <span className="num text-foreground">{fSig(min)}</span> low tok/s
        </span>
      ))}
      <span className="ml-auto">per request · since restart</span>
    </div>
  )
}

function counterFor(metrics: Metrics | null, id: string) {
  if (!metrics) return null
  const row = { loads: 0, unloads: 0, failures: 0 }
  const add = (name: string, key: "loads" | "unloads" | "failures") => {
    for (const sample of metrics.get(name) ?? []) if (sample.labels.model === id) row[key] += sample.value
  }
  add("llamaswap_model_loads_total", "loads")
  add("llamaswap_model_unloads_total", "unloads")
  add("llamaswap_model_load_failures_total", "failures")
  return row
}

function roleDetail(s: ReturnType<typeof useStore>, role?: string): string {
  const h = s.live
  if (!h || !role) return ""
  const st = role === "llm" ? h.current_model
    : role === "embedding" ? h.embedding
    : role === "image" ? h.image : role === "music" ? h.music : role === "video" ? h.video
    : h.audio?.[role]
  return st?.detail ?? ""
}

/** One model's state as coloured runs along the window. */
function StateRow({ s, id, range }: { s: ReturnType<typeof useStore>; id: string; range: number }) {
  const data = s.series
  const end = data.end, start = end - range
  const lo = data.firstAfter(start)
  const col = data.col("s:" + id) ?? []
  const runs: { a: number; b: number; code: number }[] = []
  for (let i = lo; i < data.t.length; ++i) {
    const v = col[i]
    if (v == null) continue
    const a = i === lo ? Math.max(start, data.t[i] - 1) : data.t[i - 1], b = data.t[i]
    const last = runs[runs.length - 1]
    if (last && last.code === v && a - last.b < 2.5) last.b = b
    else runs.push({ a, b, code: v })
  }
  const state = (code: number) => stateOf(CODE_STATE[code] ?? "stopped")
  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-[minmax(6rem,10rem)_1fr] items-center gap-x-3 gap-y-1.5">
        <span className="truncate text-sm">{id}</span>
        <div className="relative h-5 overflow-hidden rounded bg-muted/50">
          {runs.map((x, i) => (
            <div key={i} className="absolute inset-y-0" title={`${state(x.code).label} · ${fDur(x.b - x.a)}`}
              style={{ left: (100 * (x.a - start)) / range + "%", width: Math.max(0.3, (100 * (x.b - x.a)) / range) + "%", background: state(x.code).tone, opacity: x.code === 0 ? 0.35 : 0.9 }} />
          ))}
        </div>
        <div />
        <div className="num relative h-4 text-[11px] text-muted-foreground">
          {[0, 0.5, 1].map((p) => (
            <span key={p} className="absolute top-0 whitespace-nowrap" style={p === 0 ? { left: 0 } : p === 1 ? { right: 0 } : { left: p * 100 + "%", transform: "translateX(-50%)" }}>
              {end ? new Date((start + p * range) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : ""}
            </span>
          ))}
        </div>
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        {[2, 1, 0, 3].filter((c) => runs.some((r) => r.code === c)).map((code) => (
          <span key={code} className="inline-flex items-center gap-1.5"><StateDot state={CODE_STATE[code]} />{state(code).label}</span>
        ))}
      </div>
    </div>
  )
}
