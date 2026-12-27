// The whole proxy at a glance: what each role server is doing, what every configured model is,
// how traffic moved over the window, and the lifecycle events as they arrived.
import { useMemo, useState } from "react"
import { Chart, Legend, type Line } from "@/components/chart"
import { Empty, Kpi, Panel, RoleIcon, StateBadge } from "@/components/bits"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { modelAction, type Health, type LsEvent, type Metrics, type ModelEntry, type RoleStatus } from "@/lib/api"
import { bytesParts, fAgo, fClock, fDur, fNum, fSig } from "@/lib/format"
import { useStore } from "@/lib/store"
import { hrefOf, useRange } from "@/lib/ui"

const ROLE_LABEL: Record<string, string> = {
  llm: "Chat LLM", embedding: "Embedding", tts: "TTS", asr: "ASR", image: "Image", music: "Music", video: "Video",
}
export { ROLE_LABEL }
/** The role snapshots a /health snapshot carries, in the order the page shows them. */
export function roleSnapshots(h: Health): [string, string, RoleStatus][] {
  const out: [string, string, RoleStatus][] = []
  const push = (role: string, label: string, st: RoleStatus | null | undefined) => {
    if (st) out.push([role, label, st])
  }
  push("llm", ROLE_LABEL.llm, h.current_model)
  push("embedding", ROLE_LABEL.embedding, h.embedding)
  for (const [role, st] of Object.entries(h.audio ?? {}) as [string, RoleStatus | null][]) push(role, ROLE_LABEL[role] ?? role, st)
  push("image", ROLE_LABEL.image, h.image)
  push("music", ROLE_LABEL.music, h.music)
  push("video", ROLE_LABEL.video, h.video)
  return out
}

export function Overview() {
  const s = useStore()
  const range = useRange()
  if (!s.loaded) return <Empty className="m-6">{s.error ?? "Connecting…"}</Empty>
  const live = s.live!
  const models = s.models
  const ready = roleSnapshots(live).filter(([, , st]) => st.state === "ready")
  const failed = roleSnapshots(live).filter(([, , st]) => st.state === "failed")
  const tokIn = s.series.lastNonZero("tok_in") ?? 0
  const tokOut = s.series.lastNonZero("tok_out") ?? 0
  const gen = s.series.lastNonZero("req:gen") ?? 0
  const media = s.series.lastNonZero("req:media") ?? 0
  const embed = s.series.lastNonZero("req:embed") ?? 0
  const misc = s.series.lastNonZero("req:misc") ?? 0
  const errs = s.series.lastNonZero("req:err") ?? 0
  const served = gen + media + embed + misc
  const vramMb = s.registry?.llm_vram_mb
  const [vv, vu] = bytesParts(vramMb ? vramMb * 1024 * 1024 : null)
  const warnings = live.registry?.warnings ?? []

  return (
    <div className="flex flex-col gap-4 p-4 md:p-6">
      {failed.map(([role, label, st]) => (
        <div key={role} className="flex flex-wrap items-baseline gap-x-2 rounded-lg border border-bad/40 bg-bad/10 px-3 py-2 text-sm">
          <span className="font-medium">{label} server did not start{st.model ? ` (${st.model})` : ""}</span>
          <span className="min-w-0 text-muted-foreground">{st.detail || "no reason was given"}</span>
        </div>
      ))}
      {warnings.length > 0 && (
        <div className="flex flex-wrap items-baseline gap-x-2 rounded-lg border border-warn/40 bg-warn/10 px-3 py-2 text-sm">
          <span className="font-medium">Registry warnings</span>
          <span className="min-w-0 text-muted-foreground">{warnings.join(" · ")}</span>
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Kpi label="Role servers ready" value={`${ready.length}/${roleSnapshots(live).length}`} detail={failed.length ? `${failed.length} failed` : "the rest are not loaded"} />
        <Kpi label="Models registered" value={fNum(models?.length)} detail={s.registry ? `${Object.keys(s.registry.roles).length} roles` : "across all roles"} />
        <Kpi label="Requests" value={fSig(served)} unit="/s" detail={errs > 0 ? `${fSig(errs)}/s erroring` : "no errors in the window"} />
        <Kpi label="Tokens" value={fSig(tokIn + tokOut)} unit="/s" detail={`${fSig(tokIn)} in · ${fSig(tokOut)} out`} />
        <Kpi label="Chat LLM VRAM budget" value={vv} unit={vu} detail={s.registry?.smallest_llm ? `smallest: ${s.registry.smallest_llm}` : "the VRAM guard's ranking"} />
        <Kpi label="Proxy" value={live.status === "ok" ? "ok" : "degraded"} detail={live.status === "ok" ? "every resident server healthy" : "a role server is failed"} />
      </div>

      <div className="grid gap-3 xl:grid-cols-2">
        <Panel title="Requests" description="Per second, by route class" action={<Legend lines={REQ_LINES} />}>
          <Chart data={s.series} version={s.version} lines={REQ_LINES} range={range} fmt={(v) => fSig(v)} stack integer height={190} />
        </Panel>
        <Panel title="Tokens" description="Chat and completion tokens per second" action={<Legend lines={TOK_LINES} />}>
          <Chart data={s.series} version={s.version} lines={TOK_LINES} range={range} fmt={(v) => fSig(v)} stack height={190} />
        </Panel>
      </div>

      <Panel title="Role servers" description="What each role's manager holds right now">
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {roleSnapshots(live).map(([role, label, st]) => <RoleCard key={role} role={role} label={label} st={st} />)}
        </div>
      </Panel>

      {models ? (
        <Panel title="Models" flush description="Load and unload from here; the state follows the role's server">
          <ModelsTable s={s} />
        </Panel>
      ) : (
        <Panel title="Models">
          <Empty>{s.modelsError ?? "Set the API key to see the models."}</Empty>
        </Panel>
      )}

      <Panel title="Events" description="model_loaded · model_unloaded · swap · load_failed, as the proxy emits them">
        <EventFeed s={s} limit={40} />
      </Panel>
    </div>
  )
}

const REQ_LINES: Line[] = [
  { key: "req:gen", label: "Chat & completions" },
  { key: "req:embed", label: "Embeddings & rerank" },
  { key: "req:media", label: "Audio · image · video" },
  { key: "req:misc", label: "Other" },
  { key: "req:err", label: "Errors", dash: true },
]
const TOK_LINES: Line[] = [
  { key: "tok_in", label: "Input" },
  { key: "tok_out", label: "Output" },
]

function RoleCard({ role, label, st }: { role: string; label: string; st: RoleStatus }) {
  const [busy, setBusy] = useState(false)
  const active = st.state === "ready" || st.state === "loading"
  const unload = async () => {
    if (!st.model || busy) return
    setBusy(true)
    try { await modelAction(st.model, "unload") } catch { /* the feed says what failed */ } finally { setBusy(false) }
  }
  return (
    <div className="flex min-w-0 flex-col gap-2 rounded-xl border bg-card px-4 py-3.5">
      <div className="flex items-center gap-2">
        <RoleIcon role={role} className="text-muted-foreground" />
        <span className="text-sm font-medium">{label}</span>
        <span className="ml-auto"><StateBadge state={st.state} /></span>
      </div>
      <div className="min-w-0 text-sm">
        {st.model
          ? <a className="truncate font-medium hover:underline" href={hrefOf(st.model)}>{st.model}</a>
          : <span className="text-muted-foreground">nothing loaded</span>}
      </div>
      <div className="num flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-muted-foreground">
        {st.port && <span>:{st.port}</span>}
        {st.idle_seconds != null && <span>idle {fDur(st.idle_seconds)}</span>}
        {st.detail && <span className="min-w-0 truncate">{st.detail}</span>}
      </div>
      {st.model && active && (
        <div>
          <Button variant="outline" size="sm" className="h-7 text-xs" disabled={busy} onClick={unload}>Unload</Button>
        </div>
      )}
    </div>
  )
}

function ModelsTable({ s }: { s: ReturnType<typeof useStore> }) {
  const models = s.models!
  const counts = counterTable(s.metrics)
  return (
    <Table>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead className="pl-4">Model</TableHead>
          <TableHead>Role</TableHead>
          <TableHead>State</TableHead>
          <TableHead className="text-right">Context</TableHead>
          <TableHead className="text-right">VRAM</TableHead>
          <TableHead className="text-right">Idle unload</TableHead>
          <TableHead className="text-right">Loads</TableHead>
          <TableHead className="text-right">Unloads</TableHead>
          <TableHead className="text-right">Failures</TableHead>
          <TableHead className="text-right">Last load</TableHead>
          <TableHead className="text-right">Prefill t/s</TableHead>
          <TableHead className="text-right">Decode t/s</TableHead>
          <TableHead className="pr-4 text-right">Actions</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {models.map((m) => <ModelRow key={m.id} m={m} c={counts.get(m.id)} lastLoad={s.lastLoad.get(m.id)} prefill={s.lastPrefill.get(m.id)} decode={s.lastDecode.get(m.id)} />)}
      </TableBody>
    </Table>
  )
}

function ModelRow({ m, c, lastLoad, prefill, decode }: { m: ModelEntry; c?: { loads: number; unloads: number; failures: number }; lastLoad?: number; prefill?: number; decode?: number }) {
  const [busy, setBusy] = useState<"load" | "unload" | null>(null)
  const act = async (op: "load" | "unload") => {
    if (busy) return
    setBusy(op)
    try { await modelAction(m.id, op) } catch { /* the feed says what failed */ } finally { setBusy(null) }
  }
  const caps = typeof m.capabilities === "object" && m.capabilities !== null
    ? Object.keys(m.capabilities as Record<string, unknown>).filter((k) => (m.capabilities as Record<string, unknown>)[k])
    : Array.isArray(m.capabilities) ? m.capabilities : []
  return (
    <TableRow className="cursor-pointer" onClick={() => { location.hash = hrefOf(m.id) }}>
      <TableCell className="pl-4">
        <a href={hrefOf(m.id)} className="font-medium hover:underline" onClick={(e) => e.stopPropagation()}>{m.id}</a>
        {m.description && <div className="mt-0.5 max-w-72 truncate text-xs text-muted-foreground">{m.description}</div>}
        {caps.length > 0 && <div className="mt-0.5 flex flex-wrap gap-1">{caps.slice(0, 4).map((c) => <span key={c} className="rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">{c}</span>)}</div>}
      </TableCell>
      <TableCell>
        <span className="inline-flex items-center gap-1.5 text-muted-foreground"><RoleIcon role={m.role} />{ROLE_LABEL[m.role] ?? m.role}</span>
      </TableCell>
      <TableCell><StateBadge state={m.state} /></TableCell>
      <TableCell className="num text-right">{m.context_length ? fNum(m.context_length) : "–"}</TableCell>
      <TableCell className="num text-right">{m.vram_gb ? `${m.vram_gb} GB` : "–"}</TableCell>
      <TableCell className="num text-right">{m.idle_unload_seconds ? fDur(m.idle_unload_seconds) : "never"}</TableCell>
      <TableCell className="num text-right">{c ? fNum(c.loads) : "–"}</TableCell>
      <TableCell className="num text-right">{c ? fNum(c.unloads) : "–"}</TableCell>
      <TableCell className="num text-right">{c?.failures ? <span className="text-bad">{fNum(c.failures)}</span> : c ? "0" : "–"}</TableCell>
      <TableCell className="num pr-0 text-right">{lastLoad != null ? fDur(lastLoad) : "–"}</TableCell>
      <TableCell className="num text-right">{prefill != null ? fNum(prefill, 2) : "–"}</TableCell>
      <TableCell className="num text-right">{decode != null ? fNum(decode, 2) : "–"}</TableCell>
      <TableCell className="pr-4 text-right" onClick={(e) => e.stopPropagation()}>
        <div className="inline-flex justify-end gap-1.5">
          <Button variant="outline" size="sm" className="h-7 px-2.5 text-xs" disabled={busy !== null || m.state === "ready" || m.state === "loading"} onClick={() => act("load")}>Load</Button>
          <Button variant="outline" size="sm" className="h-7 px-2.5 text-xs" disabled={busy !== null || m.state === "stopped"} onClick={() => act("unload")}>Unload</Button>
        </div>
      </TableCell>
    </TableRow>
  )
}

/** Per-model cumulative counters from the latest scrape, as the tables read them. */
function counterTable(metrics: Metrics | null) {
  const out = new Map<string, { loads: number; unloads: number; failures: number }>()
  if (!metrics) return out
  const add = (name: string, key: "loads" | "unloads" | "failures") => {
    for (const sample of metrics.get(name) ?? []) {
      const model = sample.labels.model
      if (!model) continue
      const row = out.get(model) ?? { loads: 0, unloads: 0, failures: 0 }
      row[key] += sample.value
      out.set(model, row)
    }
  }
  add("llamaswap_model_loads_total", "loads")
  add("llamaswap_model_unloads_total", "unloads")
  add("llamaswap_model_load_failures_total", "failures")
  return out
}

export function EventFeed({ s, limit, modelFilter, className }: { s: ReturnType<typeof useStore>; limit: number; modelFilter?: string | null; className?: string }) {
  const now = Date.now()
  const rows = useMemo(() => {
    const all = [...s.events].reverse()
    return (modelFilter ? all.filter((e) => e.data.model === modelFilter || (e.event === "swap" && (e.data.from_model === modelFilter || e.data.to_model === modelFilter))) : all).slice(0, limit)
  }, [s.events, s.version, limit, modelFilter]) // eslint-disable-line react-hooks/exhaustive-deps
  const label = (e: LsEvent) => {
    const d = e.data
    switch (e.event) {
      case "model_loaded": return `loaded ${d.model}${typeof d.seconds === "number" ? ` in ${fDur(d.seconds)}` : ""}`
      case "model_unloaded": return `unloaded ${d.model}`
      case "swap": return `swapped ${d.from_model ?? "?"} → ${d.to_model ?? "?"}`
      case "load_failed": return `load failed: ${d.model} — ${d.error ?? "no reason given"}`
      case "settings_updated": return d.reset === true
        ? "settings reset to the environment defaults"
        : `settings changed: ${Array.isArray(d.changed) && d.changed.length ? d.changed.join(", ") : "nothing"}`
      default: return e.event + (d.model ? ` ${d.model}` : "")
    }
  }
  const tone = (e: LsEvent) => e.event === "model_loaded" ? "var(--ok)" : e.event === "load_failed" ? "var(--bad)" : e.event === "swap" ? "var(--series-1)" : e.event === "settings_updated" ? "var(--series-2)" : "var(--idle)"
  if (rows.length === 0) return <Empty className={className}>No events yet — load a model and the stream will tell.</Empty>
  return (
    <div className={"flex flex-col " + (className ?? "")}>
      {rows.map((e, i) => (
        <div key={e.at + ":" + i} className="flex items-baseline gap-3 border-b py-1.5 text-sm last:border-b-0">
          <span className="num w-14 shrink-0 text-xs text-muted-foreground">{fClock(e.at / 1000, true)}</span>
          <span className="w-24 shrink-0 text-xs" style={{ color: tone(e) }}>{e.event.replace("model_", "")}</span>
          <span className="num min-w-0 flex-1 truncate text-xs">{label(e)}</span>
          <span className="shrink-0 text-xs text-muted-foreground">{fAgo(e.at, now)}</span>
        </div>
      ))}
    </div>
  )
}
