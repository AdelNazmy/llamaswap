#!/usr/bin/env python3
"""A fake llamaswap for building and demoing the dashboard where no GPU host is reachable.

Stdlib only. Serves the routes the page reads — /health, /v1/models, /v1/registry/info,
/metrics (counters that grow on a plausible rhythm, so the charts have something to draw),
/v1/events (SSE) and the load/unload actions. Run it, then point the page at it:

    python3 dev/stub.py &            # listens on 9955
    LLAMASWAP_ORIGIN=http://127.0.0.1:9955 npm run dev
"""

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

START = time.time()

MODELS = [
    {"id": "qwen3.8-27b-iq4r-v4", "role": "llm", "description": "Qwen3.8 27B IQ4_R, text chat 262k",
     "family": "qwen3", "context_length": 262144, "vram_gb": 30.5, "gpu": "R9700", "capabilities": {"chat": True, "vision": True}, "idle_unload_seconds": 0},
    {"id": "qwen3.5-9b", "role": "llm", "description": "Qwen3.5 9B, Vulkan llama.cpp",
     "family": "qwen3", "context_length": 131072, "vram_gb": 12.0, "gpu": "R9700", "capabilities": {"chat": True}, "idle_unload_seconds": 900},
    {"id": "inkling-2-mini", "role": "llm", "description": "Inkling 2 Mini (lucebox HIP)",
     "family": "inkling", "context_length": 65536, "vram_gb": 8.0, "gpu": "R9700", "capabilities": {"chat": True}, "idle_unload_seconds": 600},
    {"id": "bge-m3", "role": "embedding", "description": "BGE-M3 embeddings, persistent",
     "family": "bge", "context_length": 8192, "vram_gb": 2.2, "gpu": "R9700", "capabilities": {"embedding": True}, "idle_unload_seconds": 0},
    {"id": "qwen3-tts", "role": "tts", "description": "Qwen3 TTS voices", "family": "qwen3",
     "context_length": 0, "vram_gb": 6.0, "gpu": "R9700", "capabilities": {"tts": True}, "idle_unload_seconds": 300},
    {"id": "flux-2", "role": "image", "description": "Flux 2 image generation", "family": "flux",
     "context_length": 0, "vram_gb": 24.0, "gpu": "R9700", "capabilities": {"image": True}, "idle_unload_seconds": 240},
    {"id": "muse-2.5", "role": "music", "description": "Muse 2.5 music generation", "family": "muse",
     "context_length": 0, "vram_gb": 16.0, "gpu": "R9700", "capabilities": {"music": True}, "idle_unload_seconds": 240},
]

STATE = {m["id"]: ("ready" if m["id"] in ("qwen3.8-27b-iq4r-v4", "bge-m3") else "stopped") for m in MODELS}

LOCK = threading.Lock()

# Counters the page differences into rates, started part-way up so the charts open on life.
TOK = {("in", "qwen3.8-27b-iq4r-v4"): 18_400_000, ("out", "qwen3.8-27b-iq4r-v4"): 7_300_000,
       ("in", "bge-m3"): 4_100_000, ("out", "bge-m3"): 0}
REQ = {"/v1/chat/completions": 12_480, "/v1/embeddings": 5_210, "/v1/images/generations": 310,
       "/health": 40_000, "/v1/models": 9_900}
REQ["/v1/chat/completions:400"] = 23
LOADS = {"llm|qwen3.8-27b-iq4r-v4": 14, "llm|qwen3.5-9b": 6, "llm|inkling-2-mini": 3,
         "embedding|bge-m3": 1, "tts|qwen3-tts": 5, "image|flux-2": 8, "music|muse-2.5": 2}
UNLOADS = {"llm|qwen3.8-27b-iq4r-v4": 13, "llm|qwen3.5-9b": 6, "embedding|bge-m3": 0, "image|flux-2": 8}
FAILS = {"image|flux-2": 1}
LOAD_S = {"llm|qwen3.8-27b-iq4r-v4": 310.0, "embedding|bge-m3": 9.0, "image|flux-2": 64.0}

EVENTS = [{"event": "model_loaded", "data": {"role": "llm", "model": "qwen3.8-27b-iq4r-v4", "seconds": 47.3}, "at": time.time() - 900},
          {"event": "model_loaded", "data": {"role": "embedding", "model": "bge-m3", "seconds": 3.1}, "at": time.time() - 880}]

LAST_SERVED = {role: time.time() for role in ("llm", "embedding", "tts", "asr", "image", "music", "video")}


def tick() -> None:
    """One second of pretend traffic."""
    with LOCK:
        if STATE["qwen3.8-27b-iq4r-v4"] == "ready" and random.random() < 0.75:
            TOK[("in", "qwen3.8-27b-iq4r-v4")] += random.randint(120, 1400)
            TOK[("out", "qwen3.8-27b-iq4r-v4")] += random.randint(40, 620)
            REQ["/v1/chat/completions"] += 1
        if STATE["bge-m3"] == "ready" and random.random() < 0.4:
            TOK[("in", "bge-m3")] += random.randint(80, 900)
            REQ["/v1/embeddings"] += 1
        if STATE["flux-2"] == "ready" and random.random() < 0.12:
            REQ["/v1/images/generations"] += 1
        if random.random() < 0.02:
            REQ["/v1/chat/completions:400"] += 1


def metrics_text() -> str:
    with LOCK:
        def family(name: str, counter: dict[str, float], fmt: str = "{}") -> list[str]:
            out = [f"# TYPE {name} counter"]
            for k, v in sorted(counter.items()):
                r, m = k.split("|", 1)
                out.append(f'{name}{{role="{r}",model="{m}"}} ' + fmt.format(v))
            return out
        lines = ["# HELP llamaswap_model_loads_total Successful backend server loads."]
        lines += family("llamaswap_model_loads_total", LOADS)
        lines += family("llamaswap_model_load_duration_seconds_total", LOAD_S, "{:.3f}")
        lines += family("llamaswap_model_load_failures_total", FAILS)
        lines += family("llamaswap_model_unloads_total", UNLOADS)
        lines += ["# TYPE llamaswap_http_requests_total counter"]
        lines += [f'llamaswap_http_requests_total{{method="POST",route="{r.split(":")[0]}",status="{r.split(":")[1] if ":" in r else "200"}"}} {v}'
                  for r, v in sorted(REQ.items())]
        lines += ["# TYPE llamaswap_tokens_session_total counter"]
        lines += [f'llamaswap_tokens_session_total{{model="{m}",direction="{d}"}} {v}' for (d, m), v in sorted(TOK.items()) if v > 0]
        lines += [f"llamaswap_registered_models {len(MODELS)}", f"llamaswap_status {1.0 if STATE['flux-2'] == 'failed' else 0.0}"]
        return "\n".join(lines) + "\n"


def role_status(role: str, model_id: str | None, port: int | None = None) -> dict:
    if model_id is None:
        return {"role": role, "state": "stopped", "model": None, "detail": ""}
    st = {"role": role, "state": STATE.get(model_id, "stopped"), "model": model_id if STATE.get(model_id, "stopped") in ("ready", "loading", "failed") else None,
          "detail": ""}
    if port:
        st["port"] = port
    if st["state"] == "ready" and role in ("llm", "image"):
        st["idle_seconds"] = round(max(0.0, time.time() - LAST_SERVED[role]), 1)
    return st


def health() -> dict:
    return {
        "status": "degraded" if any(s == "failed" for s in STATE.values()) else "ok",
        "current_model": role_status("llm", "qwen3.8-27b-iq4r-v4", 8101),
        "embedding": role_status("embedding", "bge-m3", 8107),
        "audio": {"tts": role_status("tts", "qwen3-tts", 8103), "asr": role_status("asr", None)},
        "image": role_status("image", "flux-2", 8104),
        "music": role_status("music", "muse-2.5", 8105),
        "video": role_status("video", None),
        "registry": {"degraded": False, "warnings": []},
    }


def models_payload() -> dict:
    out = []
    for m in MODELS:
        e = {k: v for k, v in m.items()}
        e.update(object="model", created=0, owned_by="llamaswap", gpu_groups=[], state=STATE[m["id"]], loaded=STATE[m["id"]] == "ready")
        out.append(e)
    return {"object": "list", "data": out}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # keep the console readable
        pass

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/health":
            self._json(health())
        elif path == "/v1/models":
            self._json(models_payload())
        elif path == "/v1/registry/info":
            self._json({
                "models": [m["id"] for m in MODELS],
                "roles": {"llm": ["qwen3.8-27b-iq4r-v4", "qwen3.5-9b", "inkling-2-mini"], "embedding": ["bge-m3"],
                          "tts": ["qwen3-tts"], "image": ["flux-2"], "music": ["muse-2.5"]},
                "smallest_llm": "inkling-2-mini", "llm_vram_mb": 30.5 * 1024, "warnings": [], "degraded": False,
            })
        elif path == "/metrics":
            body = metrics_text().encode()
            self.send_response(200)
            self.send_header("content-type", "text/plain; version=0.0.4")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/v1/events":
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.end_headers()
            self.wfile.write(b"retry: 2000\n\n")
            seen = len(EVENTS)
            try:
                while True:
                    while seen < len(EVENTS):
                        e = EVENTS[seen]
                        self.wfile.write(f"data: {json.dumps({'event': e['event'], 'data': e['data']})}\n\n".encode())
                        seen += 1
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    time.sleep(1)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._json({"error": {"message": "not found", "type": "not_found"}}, 404)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["v1", "models"] and parts[3] in ("load", "unload"):
            model = parts[2]
            if model not in STATE:
                self._json({"error": {"message": f"model '{model}' not found", "type": "not_found"}}, 404)
                return
            role = next(m["role"] for m in MODELS if m["id"] == model)
            with LOCK:
                if parts[3] == "load":
                    STATE[model] = "loading"
                    timer = threading.Timer(1.5, lambda: STATE.__setitem__(model, "ready"))
                    timer.start()
                    def finish(model=model, role=role) -> None:
                        with LOCK:
                            STATE[model] = "ready"
                            LOADS[f"{role}|{model}"] = LOADS.get(f"{role}|{model}", 0) + 1
                            LOAD_S[f"{role}|{model}"] = LOAD_S.get(f"{role}|{model}", 0.0) + round(random.uniform(3, 50), 1)
                            LAST_SERVED[role] = time.time()
                            EVENTS.append({"event": "model_loaded", "data": {"role": role, "model": model, "seconds": round(random.uniform(3, 50), 1)}, "at": time.time()})
                    threading.Timer(1.5, finish).start()
                else:
                    STATE[model] = "stopped"
                    UNLOADS[f"{role}|{model}"] = UNLOADS.get(f"{role}|{model}", 0) + 1
                    EVENTS.append({"event": "model_unloaded", "data": {"role": role, "model": model}, "at": time.time()})
            self._json(health())
        else:
            self._json({"error": {"message": "not found", "type": "not_found"}}, 404)


if __name__ == "__main__":
    def tick_forever() -> None:
        while True:
            time.sleep(1)
            tick()
    threading.Thread(target=tick_forever, daemon=True).start()
    print("stub llamaswap on http://127.0.0.1:9955")
    ThreadingHTTPServer(("127.0.0.1", 9955), Handler).serve_forever()
