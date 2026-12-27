// Small pieces every view uses: a figure tile, a model's state, a row of a table's worth.
import type { ReactNode } from "react"
import { Card, CardContent, CardHeader, CardTitle, CardAction, CardDescription } from "@/components/ui/card"
import { cn } from "@/lib/utils"

export function Kpi({ label, value, unit, detail, className }: { label: string; value: ReactNode; unit?: string; detail?: ReactNode; className?: string }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-1 rounded-xl border bg-card px-4 py-3.5", className)}>
      <span className="truncate text-xs font-medium text-muted-foreground">{label}</span>
      <span className="num flex items-baseline gap-1 text-2xl leading-none font-semibold tracking-tight">
        <span>{value}</span>
        {unit && <span className="text-sm font-normal text-muted-foreground">{unit}</span>}
      </span>
      <span className="min-h-4 text-xs text-muted-foreground break-words [overflow-wrap:anywhere]">{detail}</span>
    </div>
  )
}

export function Panel({ title, description, action, children, className, flush }: { title?: ReactNode; description?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; flush?: boolean }) {
  return (
    <Card className={cn("min-w-0 gap-3 py-4 shadow-none", className)}>
      {(title || action) && (
        <CardHeader className="px-4">
          <CardTitle className="text-sm font-medium">{title}</CardTitle>
          {description && <CardDescription className="text-xs">{description}</CardDescription>}
          {action && <CardAction>{action}</CardAction>}
        </CardHeader>
      )}
      <CardContent className={flush ? "px-0" : "px-4"}>{children}</CardContent>
    </Card>
  )
}

// The proxy's model states, with the hue each wears everywhere on the page.
const STATES: Record<string, { label: string; tone: string }> = {
  ready: { label: "Ready", tone: "var(--ok)" },
  loading: { label: "Loading", tone: "var(--warn)" },
  stopped: { label: "Not loaded", tone: "var(--idle)" },
  failed: { label: "Failed", tone: "var(--bad)" },
}
export const stateOf = (s: string | undefined) => STATES[s ?? ""] ?? { label: s || "Unknown", tone: "var(--idle)" }
export const STATE_ORDER = ["ready", "loading", "stopped", "failed"]

export function StateDot({ state, className }: { state?: string; className?: string }) {
  const s = stateOf(state)
  return (
    <span className={cn("relative inline-flex size-2 shrink-0", className)} aria-label={s.label}>
      {state === "loading" && <span className="absolute inline-flex size-full animate-ping rounded-full opacity-60" style={{ background: s.tone }} />}
      <span className="relative inline-flex size-2 rounded-full" style={{ background: s.tone }} />
    </span>
  )
}

export function StateBadge({ state, detail }: { state?: string; detail?: string }) {
  const s = stateOf(state)
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium whitespace-nowrap" style={{ borderColor: `color-mix(in oklab, ${s.tone} 35%, transparent)`, background: `color-mix(in oklab, ${s.tone} 10%, transparent)` }}>
      <span className="size-1.5 rounded-full" style={{ background: s.tone }} />
      {detail || s.label}
    </span>
  )
}

export function Empty({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("grid min-h-28 place-items-center rounded-lg border border-dashed px-4 py-8 text-center text-sm text-muted-foreground", className)}>{children}</div>
}

export function RoleIcon({ role, className }: { role: string; className?: string }) {
  const cls = cn("size-3.5", className)
  // lucide picks by role; a role without one of its own wears a dot.
  const Icon = ({
    llm: MessageSquare,
    embedding: Braces,
    tts: AudioLines,
    asr: Mic,
    image: Image,
    music: Music,
    video: Video,
  } as Record<string, typeof MessageSquare>)[role] ?? Circle
  return <Icon className={cls} />
}

import { AudioLines, Braces, Circle, Image, MessageSquare, Mic, Music, Video } from "lucide-react"
