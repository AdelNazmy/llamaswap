# The dashboard's page

The page the proxy serves at `/`: React, Tailwind and shadcn/ui components on Base UI, charts on
uPlot — the same stack and look as the Radiance dashboard. Built by Vite into one document with its
script, style and type inlined (`dist/index.html`); `app/main.py` serves that file from disk when it
exists and falls back to its tiny inline page when it does not, so a runtime never needs Node.

```sh
npm ci
LLAMASWAP_ORIGIN=http://127.0.0.1:11434 npm run dev   # the page against a running proxy
npm run build                                         # writes dist/index.html (one file)
python3 dev/stub.py &                                 # or against a fake proxy with sample data
LLAMASWAP_ORIGIN=http://127.0.0.1:9955 npm run dev
```

The page asks its own origin only: `/health`, `/v1/models` and `/metrics` once a second while a
view is open (`src/lib/store.ts`), and `/v1/events` (SSE) for the lifecycle feed. The counters it
charts are rates it differences between scrapes; the proxy itself keeps only totals. The Admin
page additionally reads `GET /admin/settings` when opened and `PUT`s each change to it — every
flip applies on the running proxy and persists in its `data/runtime-settings.json`, so no env
edit or container recreation is needed to retune the guards and idle windows.

- `src/lib`: what the page asks for and keeps (`api.ts`, `store.ts`), number formats, view state.
- `src/components`: the chart, the small shared pieces, and `ui/` (shadcn components, as source).
- `src/pages`: Overview, a model's page, and Admin (the runtime switches).
- `dev/stub.py`: a stdlib-only fake proxy that answers the routes above (including the admin
  switches), for building the page where no GPU host is reachable.

When `LLAMASWAP_API_KEY` (or `LLAMASWAP_ADMIN_KEY`) is set, the page asks for the key once and keeps
it in this browser only; load/unload and the Admin page's changes need the admin key.
