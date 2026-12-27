#!/usr/bin/env python3
"""A fake llamaswap for building and demoing the dashboard where no GPU host is reachable.

Stdlib only. Serves the routes the page reads — /health, /v1/models, /v1/registry/info,
/metrics (counters that grow on a plausible rhythm, so the charts have something to draw),
/v1/events (SSE), the load/unload actions and the /admin/settings switches. Run it, then
point the page at it:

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

# The runtime switches GET/PUT /admin/settings trades in (trimmed specs — same keys and
# groups as the proxy's, so the page's cards fill the same way).
ADMIN_DEFAULTS = {
    "idle_unload_seconds": 300, "idle_unload_audio_seconds": None, "idle_unload_image_seconds": 240,
    "idle_unload_music_seconds": None, "idle_unload_video_seconds": None,
    "audio_vram_guard": True, "block_audio_on_big_llm": True, "unload_audio_on_big_llm": True,
    "unload_on_image": True, "unload_image_on_llm": True, "unload_image_on_audio": True,
    "unload_image_on_music": True, "unload_on_music": True, "unload_music_on_llm": True,
    "unload_music_on_audio": True, "unload_on_video": True, "unload_video_on_llm": False,
    "unload_video_on_audio": True, "unload_image_on_video": True,
    "embedding_auto_start": False, "tool_reconcile": True, "tool_reconcile_min_ratio": 0.75,
    "context_trim": True, "context_trim_margin": 1024, "max_concurrency": 0,
    "log_level": "INFO",
}
ADMIN_SPECS = [
    {"key": "idle_unload_seconds", "group": "lifecycle", "type": "float", "min": 0, "step": 30, "unit": "s",
     "label": "Idle unload — chat", "description": "Unload the chat LLM after this many idle seconds. 0 keeps it loaded."},
    {"key": "idle_unload_audio_seconds", "group": "lifecycle", "type": "float", "min": 0, "step": 30, "unit": "s", "nullable": True,
     "label": "Idle unload — audio", "description": "Empty inherits the chat value; 0 keeps TTS/ASR loaded."},
    {"key": "idle_unload_image_seconds", "group": "lifecycle", "type": "float", "min": 0, "step": 30, "unit": "s", "nullable": True,
     "label": "Idle unload — image", "description": "Empty inherits the chat value; 0 keeps the image server loaded."},
    {"key": "idle_unload_music_seconds", "group": "lifecycle", "type": "float", "min": 0, "step": 30, "unit": "s", "nullable": True,
     "label": "Idle unload — music", "description": "Empty inherits the chat value; 0 keeps the music server loaded."},
    {"key": "idle_unload_video_seconds", "group": "lifecycle", "type": "float", "min": 0, "step": 300, "unit": "s", "nullable": True,
     "label": "Idle unload — video", "description": "Empty inherits the chat value. Video reloads cost minutes, so deployments often raise this."},
    {"key": "audio_vram_guard", "group": "guards-audio", "type": "bool", "label": "Audio VRAM guard",
     "description": "When TTS and ASR are both loaded, chat requests for a larger LLM are served by the smallest one instead."},
    {"key": "block_audio_on_big_llm", "group": "guards-audio", "type": "bool", "label": "Block audio on big LLM",
     "description": "While a big chat LLM is loaded, TTS/ASR requests are refused (409) instead of stacking onto its VRAM."},
    {"key": "unload_audio_on_big_llm", "group": "guards-audio", "type": "bool", "label": "Unload audio for big LLM",
     "description": "A big chat LLM request first stops the running TTS/ASR servers sharing its GPU."},
    {"key": "unload_on_image", "group": "guards-image", "type": "bool", "label": "Clear GPU for image",
     "description": "Before the image server loads, stop the chat LLM, TTS/ASR and embedding servers sharing its GPU."},
    {"key": "unload_image_on_llm", "group": "guards-image", "type": "bool", "label": "Evict image on chat",
     "description": "Chat requests first stop the image server."},
    {"key": "unload_image_on_audio", "group": "guards-image", "type": "bool", "label": "Evict image on audio",
     "description": "TTS/ASR requests first stop the image server."},
    {"key": "unload_image_on_music", "group": "guards-image", "type": "bool", "label": "Evict image on music",
     "description": "Music requests stop the image server, and image requests stop the music server."},
    {"key": "unload_on_music", "group": "guards-music", "type": "bool", "label": "Clear GPU for music",
     "description": "Before the music server loads, stop the chat LLM, TTS/ASR and embedding servers sharing its GPU."},
    {"key": "unload_music_on_llm", "group": "guards-music", "type": "bool", "label": "Evict music on chat",
     "description": "Chat requests first stop the music server."},
    {"key": "unload_music_on_audio", "group": "guards-music", "type": "bool", "label": "Evict music on audio",
     "description": "TTS/ASR requests first stop the music server."},
    {"key": "unload_on_video", "group": "guards-video", "type": "bool", "label": "Clear GPU for video",
     "description": "Before the video server loads, stop the chat LLM, TTS/ASR and embedding servers sharing its GPU."},
    {"key": "unload_video_on_llm", "group": "guards-video", "type": "bool", "label": "Evict video on chat",
     "description": "Off by default: a minutes-long video render is never evicted by chat — chat fails fast with 503 instead."},
    {"key": "unload_video_on_audio", "group": "guards-video", "type": "bool", "label": "Evict video on audio",
     "description": "TTS/ASR requests first stop the video server."},
    {"key": "unload_image_on_video", "group": "guards-video", "type": "bool", "label": "Evict image on video",
     "description": "Video and image requests stop each other's server."},
    {"key": "embedding_auto_start", "group": "behavior", "type": "bool", "label": "Embedding auto-start",
     "description": "After a chat load, bring the embedding server back up on its own."},
    {"key": "tool_reconcile", "group": "behavior", "type": "bool", "label": "Tool-call reconcile",
     "description": "Re-emit <tool_call> blocks whose name the model misspelled when exactly one declared name fits."},
    {"key": "tool_reconcile_min_ratio", "group": "behavior", "type": "float", "min": 0, "max": 1, "step": 0.05,
     "label": "Reconcile match ratio", "description": "Below this similarity a fuzzy tool-name match is not trusted at all."},
    {"key": "context_trim", "group": "behavior", "type": "bool", "label": "Context-window trim",
     "description": "On an upstream overflow error, drop the oldest droppable turns and retry."},
    {"key": "context_trim_margin", "group": "behavior", "type": "int", "min": 256, "step": 128,
     "label": "Trim completion margin", "description": "Tokens reserved for the answer when trimming."},
    {"key": "max_concurrency", "group": "behavior", "type": "int", "min": 0, "step": 1,
     "label": "Max concurrent requests", "description": "Global cap; extra requests get 429. 0 disables the limit."},
    {"key": "log_level", "group": "logging", "type": "enum", "options": ["DEBUG", "INFO", "WARNING", "ERROR"],
     "label": "Log level", "description": "How much the proxy says while it works."},
]
ADMIN_OVERRIDES: dict = {}


def admin_payload() -> dict:
    settings = {**ADMIN_DEFAULTS, **ADMIN_OVERRIDES}
    return {
        "settings": settings, "defaults": dict(ADMIN_DEFAULTS), "overrides": dict(ADMIN_OVERRIDES),
        "specs": ADMIN_SPECS,
        "boot": {"host": "0.0.0.0", "port": 9955, "backend_dir": "backend", "startup_timeout": 600,
                 "stop_timeout": 30, "health_interval": 1, "log_json": False, "audio_tmp_dir": "/tmp/llamaswap-audio",
                 "llm_tmp_dir": "/tmp/llamaswap-llm", "tokens_db": "", "api_key_set": False,
                 "admin_key_set": False, "overrides_file": "/tmp/stub-runtime-settings.json"},
    }


def admin_apply(patch: dict) -> dict | None:
    """Light validation (types only); returns an error message or None."""
    for key, value in patch.items():
        spec = next((s for s in ADMIN_SPECS if s["key"] == key), None)
        if spec is None:
            return f"'{key}' is not a runtime-editable setting"
        if spec["type"] == "bool" and not isinstance(value, bool):
            return f"{key}: expected true or false"
        if spec["type"] in ("int", "float"):
            nullable = spec.get("nullable", False)
            if nullable and (value is None or value == ""):
                ADMIN_OVERRIDES[key] = None
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return f"{key}: expected a number"
            if value < spec.get("min", float("-inf")) or value > spec.get("max", float("inf")):
                return f"{key}: out of range"
        if spec["type"] == "enum" and value not in spec["options"]:
            return f"{key}: expected one of {', '.join(spec['options'])}"
    for key, value in patch.items():
        spec = next(s for s in ADMIN_SPECS if s["key"] == key)
        if value == ADMIN_DEFAULTS[key]:
            ADMIN_OVERRIDES.pop(key, None)
        elif not (spec.get("nullable") and value in (None, "")):
            ADMIN_OVERRIDES[key] = float(value) if spec["type"] == "float" and value is not None else value
    EVENTS.append({"event": "settings_updated",
                   "data": {"changed": sorted(patch.keys()), "source": "dashboard"}, "at": time.time()})
    return None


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
        elif path == "/admin/settings":
            self._json(admin_payload())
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

    def do_PUT(self) -> None:
        path = self.path.split("?")[0]
        if path == "/admin/settings":
            try:
                length = int(self.headers.get("content-length") or 0)
                patch = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                patch = None
            if not isinstance(patch, dict):
                self._json({"error": {"message": "expected a JSON object", "type": "invalid_request_error"}}, 400)
                return
            problem = admin_apply(patch)
            if problem:
                self._json({"error": {"message": problem, "type": "invalid_request_error"}}, 400)
                return
            self._json(admin_payload())
            return
        self._json({"error": {"message": "not found", "type": "not_found"}}, 404)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path == "/admin/settings/reset":
            ADMIN_OVERRIDES.clear()
            EVENTS.append({"event": "settings_updated", "data": {"changed": [], "reset": True, "source": "dashboard"}, "at": time.time()})
            self._json(admin_payload())
            return
        if path == "/v1/registry/reload":
            self._json({"reloaded": True, "models": [m["id"] for m in MODELS], "warnings": [], "degraded": False})
            return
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
