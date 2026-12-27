import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import App from "./App"
import "./index.css"

// The theme the viewer last chose, applied before the first paint.
const t = localStorage.getItem("llamaswap.theme")
if (t) document.documentElement.classList.toggle("dark", t === "dark")

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
