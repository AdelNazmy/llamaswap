// The admin page: the proxy's runtime switches, flipped live — no env edit, no container
// redeploy. Every change PUTs to /admin/settings, applies on the running process, and persists
// to the overrides file (data/runtime-settings.json on the compose files' data volume), so the
// proxy comes back up with the same switches after a restart.
import { useCallback, useEffect, useState } from "react"
import { Check, RotateCcw } from "lucide-react"
import { Empty, Panel } from "@/components/bits"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  adminSettings, putAdminSettings, registryReload, resetAdminSettings,
  auth, type AdminSettings, type SettingSpec, type SettingValue,
} from "@/lib/api"

/** The cards, in the order the page lists them; specs from the proxy land in these. */
const GROUPS: [string, string, string][] = [
  ["lifecycle", "Idle lifecycle", "How long each role's server stays loaded after its last request."],
  ["guards-audio", "Audio guards", "How TTS/ASR share the GPU with chat LLMs."],
  ["guards-image", "Image guards", "How the image server shares the GPU with everything else."],
  ["guards-music", "Music guards", "How the music server shares the GPU with everything else."],
  ["guards-video", "Video guards", "A video render costs minutes, so chat evicts it only on request."],
  ["behavior", "Request behavior", "What the proxy does to requests as they pass through."],
  ["logging", "Logging", "How much the proxy says while it works."],
]

type SaveState = "saving" | "saved" | "error"

export function AdminPage() {
  const [data, setData] = useState<AdminSettings | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [marks, setMarks] = useState<Record<string, SaveState>>({})
  const [reloading, setReloading] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [resetting, setResetting] = useState(false)

  // The settings only change through this page (or a restart), so one fetch on mount —
  // plus again whenever the key dialog saves — is all the freshness needed.
  const load = useCallback(async () => {
    try { setData(await adminSettings()); setError(null) }
    catch (e) { setError(e instanceof Error ? e.message : String(e)) }
  }, [])
  useEffect(() => {
    void load()
    return auth.subscribe(() => void load())
  }, [load])

  const save = useCallback(async (patch: Record<string, SettingValue>) => {
    const keys = Object.keys(patch)
    setMarks(Object.fromEntries(keys.map((k) => [k, "saving"])))
    try {
      setData(await putAdminSettings(patch))
      setMarks(Object.fromEntries(keys.map((k) => [k, "saved"])))
      setError(null)
      window.setTimeout(() => {
        setMarks((m) => Object.fromEntries(Object.entries(m).filter(([k]) => !keys.includes(k))))
      }, 1600)
    } catch (e) {
      setMarks(Object.fromEntries(keys.map((k) => [k, "error"])))
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [])

  const doReset = useCallback(async () => {
    setResetting(true)
    try { setData(await resetAdminSettings()); setError(null) }
    catch (e) { setError(e instanceof Error ? e.message : String(e)) }
    finally { setResetting(false); setConfirming(false) }
  }, [])

  const reload = useCallback(async () => {
    setReloading(true)
    try { await registryReload(); await load() } catch { /* the button state says it failed */ }
    finally { setReloading(false) }
  }, [load])

  if (!data) return <Empty className="m-6">{error ?? "Connecting…"}</Empty>
  const overridden = Object.keys(data.overrides).length
  const grouped = new Map<string, SettingSpec[]>()
  for (const spec of data.specs) {
    const list = grouped.get(spec.group)
    if (list) list.push(spec)
    else grouped.set(spec.group, [spec])
  }
  const unknown = [...grouped.keys()].filter((g) => !GROUPS.some(([id]) => id === g))
  const order = [...GROUPS.map(([id]) => id), ...unknown]

  return (
    <div className="flex flex-col gap-4 p-4 md:p-6">
      {error && (
        <div className="rounded-lg border border-bad/40 bg-bad/10 px-3 py-2 text-sm">
          <span className="font-medium">A change did not stick: </span>
          <span className="text-muted-foreground">{error}</span>
        </div>
      )}

      <Panel
        title="Runtime settings"
        description={`Changes apply to the running proxy immediately and persist in ${data.boot.overrides_file}. ${overridden > 0 ? `${overridden} of ${data.specs.length} differ from the environment defaults.` : "Everything matches the environment defaults."}`}
        action={
          <div className="flex items-center gap-1.5">
            <Button variant="outline" size="sm" className="h-7 text-xs" disabled={reloading} onClick={reload}>
              <RotateCcw className={reloading ? "animate-spin" : ""} /> Reload registry
            </Button>
            <Button
              variant={confirming ? "destructive" : "outline"}
              size="sm"
              className="h-7 text-xs"
              disabled={resetting}
              onClick={() => {
                if (confirming) { void doReset() }
                else { setConfirming(true); window.setTimeout(() => setConfirming(false), 4000) }
              }}
            >
              {confirming ? "Reset everything?" : resetting ? "Resetting…" : "Reset to env defaults"}
            </Button>
          </div>
        }
      >
        <BootGrid boot={data.boot} />
      </Panel>

      {order.map((groupId) => {
        const meta = GROUPS.find(([id]) => id === groupId)
        const specs = grouped.get(groupId)!
        return (
          <Panel key={groupId} title={meta?.[1] ?? groupId} description={meta?.[2]}>
            <div className="flex flex-col">
              {specs.map((spec) => (
                <Row key={spec.key} spec={spec} data={data} mark={marks[spec.key]} onSave={save} />
              ))}
            </div>
          </Panel>
        )
      })}
    </div>
  )
}

/** Two-step confirm needs a redraw when the timer disarms it. */
function BootGrid({ boot }: { boot: Record<string, string | number | boolean> }) {
  const shown: [string, string][] = [
    ["Listener", `${boot.host}:${boot.port}`],
    ["Model configs", String(boot.backend_dir)],
    ["Boot/start/stop timeouts", `${boot.health_interval}s health · ${boot.startup_timeout}s boot · ${boot.stop_timeout}s stop`],
    ["Structured logs", boot.log_json ? "JSON lines" : "human-readable"],
    ["API key", boot.api_key_set ? "set" : "not set"],
    ["Admin key", boot.admin_key_set ? "set" : "not set"],
  ]
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-1.5 text-xs">
      {shown.map(([k, v]) => (
        <div key={k} className="flex gap-2">
          <span className="text-muted-foreground">{k}</span>
          <span className="num">{v}</span>
        </div>
      ))}
      <div className="flex gap-2">
        <span className="text-muted-foreground">These are fixed at boot —</span>
        <span className="text-muted-foreground/80">change them via env vars / compose and restart.</span>
      </div>
    </div>
  )
}

function fmtDefault(spec: SettingSpec, v: SettingValue): string {
  if (v === null || v === undefined) return "inherit"
  if (typeof v === "boolean") return v ? "on" : "off"
  if (typeof v === "number") return String(v) + (spec.unit ? " " + spec.unit : "")
  return String(v)
}

function Row({ spec, data, mark, onSave }: {
  spec: SettingSpec
  data: AdminSettings
  mark?: SaveState
  onSave: (patch: Record<string, SettingValue>) => void
}) {
  const value = data.settings[spec.key]
  const overridden = spec.key in data.overrides
  const disabled = mark === "saving"
  return (
    <div className="flex items-start justify-between gap-6 border-b py-3 last:border-b-0">
      <div className="min-w-0">
        <div className="flex items-center gap-2 text-sm font-medium">
          {spec.label}
          {overridden && <span className="size-1.5 rounded-full bg-primary" aria-label="saved override, differs from the environment" />}
        </div>
        <p className="mt-0.5 max-w-xl text-xs text-muted-foreground">{spec.description}</p>
        <p className="num mt-0.5 text-[11px] text-muted-foreground/70">default: {fmtDefault(spec, data.defaults[spec.key])}</p>
      </div>
      <div className="flex shrink-0 items-center gap-2 pt-1">
        {spec.type === "bool" ? (
          <Switch checked={value === true} disabled={disabled} onCheckedChange={(v) => onSave({ [spec.key]: v })} />
        ) : spec.type === "enum" ? (
          <ToggleGroup
            value={[String(value)]}
            onValueChange={(v) => { if (v.length) onSave({ [spec.key]: v[v.length - 1] }) }}
            variant="outline" size="sm" disabled={disabled}
          >
            {(spec.options ?? []).map((o) => (
              <ToggleGroupItem key={o} value={o} className="num px-2 text-[11px]">{o}</ToggleGroupItem>
            ))}
          </ToggleGroup>
        ) : (
          <NumberField spec={spec} value={value} disabled={disabled} onCommit={(v) => onSave({ [spec.key]: v })} />
        )}
        <SaveMark mark={mark} />
      </div>
    </div>
  )
}

/** A numeric input that keeps its own text and commits on blur/Enter; empty means
 *  "inherit" for the nullable per-role idle windows. */
function NumberField({ spec, value, disabled, onCommit }: {
  spec: SettingSpec
  value: SettingValue
  disabled?: boolean
  onCommit: (v: SettingValue) => void
}) {
  const show = (v: SettingValue) => (v == null ? "" : String(v))
  const [text, setText] = useState(show(value))
  useEffect(() => { setText(show(value)) }, [value])
  const commit = () => {
    const t = text.trim()
    if (t === "") {
      if (spec.nullable && value !== null) onCommit(null)
      else setText(show(value))
      return
    }
    const n = Number(t)
    if (!Number.isFinite(n) || n < (spec.min ?? -Infinity) || n > (spec.max ?? Infinity)) {
      setText(show(value))
      return
    }
    const out = spec.type === "int" ? Math.round(n) : n
    if (out === value) { setText(show(value)); return }
    onCommit(out)
  }
  return (
    <label className="flex items-center gap-1.5">
      <Input
        type="number" inputMode="decimal"
        className="num h-8 w-32 text-right"
        min={spec.min} max={spec.max} step={spec.step ?? (spec.type === "int" ? 1 : "any")}
        placeholder={spec.nullable ? "inherit" : undefined}
        value={text} disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur() }}
      />
      {spec.unit && <span className="w-3 text-xs text-muted-foreground">{spec.unit}</span>}
    </label>
  )
}

function SaveMark({ mark }: { mark?: SaveState }) {
  if (!mark) return null
  if (mark === "saved") return <Check className="size-3.5 text-ok" aria-label="saved" />
  return (
    <span className={"text-[11px] " + (mark === "error" ? "text-bad" : "text-muted-foreground")}>
      {mark === "error" ? "failed" : "…"}
    </span>
  )
}
