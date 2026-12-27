import path from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"
import { viteSingleFile } from "vite-plugin-singlefile"

// The page builds into one document with its script, style and type inlined
// (dist/index.html), so `app/main.py` can serve it from disk with no asset
// requests and no Node at runtime. `npm run dev` runs it against a running
// proxy — a real one (LLAMASWAP_ORIGIN) or dashboard/dev/stub.py.
export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
  build: { target: "es2022", cssCodeSplit: false, assetsInlineLimit: 100000000, chunkSizeWarningLimit: 4000 },
  server: {
    port: 5199,
    proxy: Object.fromEntries(["/health", "/metrics", "/v1", "/admin"].map((p) => [p, process.env.LLAMASWAP_ORIGIN ?? "http://127.0.0.1:11434"])),
  },
})
