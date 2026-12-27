// The shell: the models down the side, the chosen view beside them, and the controls that apply
// to every view (the charts' window, the theme, the key of a proxy that asks for one).
import { useEffect, useState } from "react"
import { KeyRound, LayoutDashboard, Moon, Settings2, Sun } from "lucide-react"
import { Logo } from "@/components/logo"
import { StateDot } from "@/components/bits"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Sidebar, SidebarContent, SidebarFooter, SidebarGroup, SidebarGroupContent, SidebarGroupLabel, SidebarHeader, SidebarInset, SidebarMenu, SidebarMenuBadge, SidebarMenuButton, SidebarMenuItem, SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { TooltipProvider } from "@/components/ui/tooltip"
import { auth } from "@/lib/api"
import { useStore } from "@/lib/store"
import { ADMIN_HREF, RANGES, hrefOf, setRange, setTheme, useRange, useRoute, useTheme } from "@/lib/ui"
import { AdminPage } from "@/pages/admin"
import { ModelPage } from "@/pages/model"
import { Overview } from "@/pages/overview"

export default function App() {
  const s = useStore()
  const route = useRoute()
  const range = useRange()
  const theme = useTheme()
  const shown = route.model
  const models = s.models ?? []
  const model = models.find((m) => m.id === shown)
  const stale = s.loaded && s.error !== null
  const degraded = s.live?.registry?.degraded || Object.values(s.live ?? {}).some(
    (v) => v && typeof v === "object" && "state" in v && (v as { state?: string }).state === "failed")
  useEffect(() => {
    document.title = route.view === "admin" ? "Admin · llamaswap" : shown ? shown + " · llamaswap" : "llamaswap"
  }, [shown, route.view])

  return (
    <TooltipProvider delay={150}>
      <SidebarProvider>
        <Sidebar>
          <SidebarHeader>
            <a href={hrefOf(null)} className="flex items-center gap-2.5 px-2 py-1.5">
              <Logo className="size-7 text-primary" />
              <span className="text-[15px] font-semibold tracking-tight">llamaswap</span>
            </a>
          </SidebarHeader>
          <SidebarContent>
            <SidebarGroup>
              <SidebarGroupContent>
                <SidebarMenu>
                  <SidebarMenuItem>
                    <SidebarMenuButton isActive={route.view === "overview"} render={<a href={hrefOf(null)} />}><LayoutDashboard />Overview</SidebarMenuButton>
                  </SidebarMenuItem>
                  <SidebarMenuItem>
                    <SidebarMenuButton isActive={route.view === "admin"} render={<a href={ADMIN_HREF} />}><Settings2 />Admin</SidebarMenuButton>
                  </SidebarMenuItem>
                </SidebarMenu>
              </SidebarGroupContent>
            </SidebarGroup>
            <SidebarGroup>
              <SidebarGroupLabel>Models</SidebarGroupLabel>
              <SidebarGroupContent>
                <SidebarMenu>
                  {models.map((m) => (
                    <SidebarMenuItem key={m.id}>
                      <SidebarMenuButton isActive={shown === m.id} tooltip={m.id} render={<a href={hrefOf(m.id)} />}>
                        <span className="grid size-4 place-items-center"><StateDot state={m.state} /></span>
                        <span className="truncate">{m.id}</span>
                      </SidebarMenuButton>
                      {m.state === "loading" && <SidebarMenuBadge className="num">···</SidebarMenuBadge>}
                    </SidebarMenuItem>
                  ))}
                </SidebarMenu>
                {s.modelsError && (
                  <div className="px-2 py-1.5 text-xs text-muted-foreground">
                    {s.modelsError === "Connecting…" ? "Connecting…"
                      : "Set the key below to see the models."}
                  </div>
                )}
              </SidebarGroupContent>
            </SidebarGroup>
          </SidebarContent>
          <SidebarFooter>
            <div className="num flex items-center justify-between px-2 pb-1 text-xs text-muted-foreground">
              <span>{s.live ? `${(s.models ?? []).length} models · proxy ${s.live.status}` : stale ? "reconnecting…" : "Connecting…"}</span>
              {degraded && <span className="text-warn">degraded</span>}
            </div>
          </SidebarFooter>
        </Sidebar>
        <SidebarInset className="min-w-0">
          <header className="sticky top-0 z-20 flex h-13 shrink-0 items-center gap-2 border-b bg-background/85 px-3 backdrop-blur md:px-5">
            <SidebarTrigger className="-ml-1" />
            <span className="truncate text-sm font-medium">{route.view === "admin" ? "Admin" : shown ?? "Overview"}</span>
            <div className="ml-auto flex items-center gap-1.5">
              {route.view !== "admin" && (
                <ToggleGroup value={[String(range)]} onValueChange={(v) => { if (v.length) setRange(Number(v[v.length - 1])) }} variant="outline" size="sm" aria-label="Time range">
                  {RANGES.map(([s, label]) => <ToggleGroupItem key={s} value={String(s)} className="num px-2.5 text-xs">{label}</ToggleGroupItem>)}
                </ToggleGroup>
              )}
              <Button variant="ghost" size="icon-sm" aria-label="Switch theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? <Sun /> : <Moon />}</Button>
            </div>
          </header>
          <main className="min-w-0">
            {route.view === "admin"
              ? <AdminPage />
              : shown !== null
                ? <ModelPage key={shown} id={shown} model={model} />
                : <Overview />}
          </main>
        </SidebarInset>
      </SidebarProvider>
      <KeyDialog />
    </TooltipProvider>
  )
}

/** Asked once a request comes back refused: the proxy was started with an API key. */
function KeyDialog() {
  const [, bump] = useState(0)
  const [value, setValue] = useState("")
  useEffect(() => auth.subscribe(() => bump((n) => n + 1)), [])
  return (
    <Dialog open={auth.needed}>
      <DialogContent showCloseButton={false}>
        <form onSubmit={(e) => { e.preventDefault(); auth.set(value.trim()) }} className="contents">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2"><KeyRound className="size-4" />Enter API key</DialogTitle>
            <DialogDescription>This proxy requires an API key. It is saved in this browser only.</DialogDescription>
          </DialogHeader>
          <Input type="password" autoFocus value={value} onChange={(e) => setValue(e.target.value)} placeholder="API key" autoComplete="off" />
          <DialogFooter><Button type="submit" disabled={!value.trim()}>Save</Button></DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
