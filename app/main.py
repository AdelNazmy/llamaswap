"""llamaswap — an OpenAI-compatible proxy in front of llama-server.

Model registry lives in backend/*.yaml; the requested model is launched
(or swapped in) transparently on demand. The embedding server boots on
first use like the other on-demand servers (set ``embedding_auto_start``
to true to start it at boot instead):

  * ``embedding`` — dedicated embedding llama-server (EmbeddingManager),
    started on the first /v1/embeddings request (or at boot when
    ``LLAMASWAP_EMBEDDING_AUTO_START=true``)
  * ``chat`` — one LLM at a time (ProcessManager), swapped on request and
    unloaded after ``idle_unload_seconds`` with no requests
  * ``tts`` / ``asr`` — audio servers (RoleServerManager) that boot on
    first use, swap between backends per request (e.g. qwen3-asr vs
    whisper-server) and idle-unload like the chat LLM; proxied through
    the OpenAI audio endpoints (/v1/audio/speech,
    /v1/audio/transcriptions, ...).
  * ``image`` — an image-generation server (RoleServerManager) that boots
    on first use, swaps between image models per request, and idle-unloads
    like the chat LLM; proxied through the OpenAI image endpoints
    (/v1/images/generations, /v1/images/edits).
  * ``music`` — a music-generation server (RoleServerManager) that boots
    on first use (e.g. MiniMax Music 3 via audio.cpp), swaps between
    music models per request, and idle-unloads like the other roles;
    proxied through /v1/audio/music (a JSON dialect translated to
    audio.cpp's generic /v1/tasks/run).
  * ``video`` — a video-generation server (RoleServerManager) that boots
    on first use (e.g. Wan2.2-S2V-14B GGUF via ComfyUI), swaps between
    video models per request, and idle-unloads like the other roles;
    proxied through /v1/video/generations (a JSON dialect translated to
    the backend's generic /v1/tasks/run, like music).

The OpenAI Responses API (``/v1/responses``) is proxied straight through to
llama-server's responses route, alongside ``/v1/chat/completions`` and
``/v1/completions``. llama.cpp's native surface is proxied onto the loaded
chat LLM too: ``/completion``, ``/tokenize``, ``/detokenize``,
``/apply-template``, ``/infill``, ``/props`` (GET/POST), ``/slots`` +
``/slots/{id}?action=save|restore|erase``, and ``/lora-adapters``
(GET/POST) — plus the Anthropic-compatible ``/v1/messages`` and the
reranking routes (``/v1/rerank``, ``/v1/reranking``, ``/rerank``). Those
requests carry no OpenAI ``model`` field, so the backend is resolved via
``?model=`` in the query string, the resident chat LLM, or the first
configured LLM. Ollama-compatible endpoints are served too:
``/api/tags``, ``/api/ps``, ``/api/show``, ``/api/version``, and the
``/api/chat``, ``/api/generate``, ``/api/embed`` and legacy
``/api/embeddings`` adapters (NDJSON streaming by default).

While tts AND asr are both loaded, a VRAM guard substitutes the smallest
chat LLM for any requested chat model (see Settings.audio_vram_guard).
Requesting a "big" chat LLM (any LLM other than the smallest by
weights-file size) unloads the running TTS/ASR servers first to free VRAM,
leaving the embedding server up (see Settings.unload_audio_on_big_llm);
conversely, while a big chat LLM is loaded, TTS/ASR requests are rejected
with 409 (see Settings.block_audio_on_big_llm).

Image generation is the heaviest workload, so it is guarded the same way:
before it loads, the chat LLM, TTS/ASR servers, and the embedding server
are stopped to free the whole GPU (see Settings.unload_on_image); before
any chat request the image server is stopped
(Settings.unload_image_on_llm); and any TTS/ASR request stops the image
server too (Settings.unload_image_on_audio). Video generation (Wan2.2-S2V
via ComfyUI, ~14 GiB peak) joins the same guard family:
Settings.unload_on_video / unload_video_on_llm / unload_video_on_audio /
unload_image_on_video, and /v1/video/generations is its endpoint.

Every unload guard is GPU-affinity aware: a resident server is only
stopped when its model declares a ``meta.gpu_group`` (backend/*.yaml)
that intersects the incoming model's groups. Models without a group —
or with an unresolvable resident config — conflict with everything (the
old, GPU-blind behavior). On a multi-GPU box this lets a music or image
load on one card proceed without evicting a chat LLM pinned to another
(see _gpu_conflicts / _conflicting_unloads in this module).
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import ollama as ollama_api
from .events import bus
from .metrics import metrics
from .server_manager import RoleServerLoadError, RoleServerManager
from .config import (
    RUNTIME_EDITABLE,
    SETTING_SPECS,
    Settings,
    coerce_override,
    env_baseline,
    get_settings,
    load_runtime_overrides,
    overrides_path,
    persist_runtime_overrides,
    runtime_overrides,
    set_runtime_overrides,
)
from .embedding_manager import EmbeddingLoadError, EmbeddingManager
from .process_manager import ModelLoadError, ProcessManager
from .proxy import (
    _is_json,
    extract_model,
    extract_response_format,
    extract_speech_format,
    extract_stream_flag,
    extract_text_field,
    format_transcription,
    json_inject_field,
    json_remove_key,
    multipart_inject_field,
    proxy_json,
    proxy_get_json,
    proxy_raw,
    proxy_raw_stream,
    proxy_stream,
    remove_audio_upload,
    save_audio_upload,
    transcode_audio,
)
from .registry import ModelConfig, Registry, RegistryError, UnknownModelError
from .token_store import token_store
from .tool_reconcile import StreamReconciler, apply_reconcile, declared_tool_names

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("llamaswap")


class _QuietAccessFilter(logging.Filter):
    """Drop the client-poll noise from uvicorn's access log.

    open-webui (and other ollama-style clients) poll /api/tags every few
    seconds and probe /api/v1/models (a path llamaswap does not serve —
    it lives on /v1/models), and host-side monitors / the dashboard poll
    /health, /v1/models, /metrics and /v1/registry/info, so these INFO
    lines drown the docker logs. Every OTHER request line still logs;
    flip a path to quiet it by adding it to QUIET_PATHS.
    """

    QUIET_PATHS = (
        "/api/tags",
        "/api/v1/models",
        "/health",
        "/v1/models",
        "/metrics",
        "/v1/registry/info",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn.access logs '%s - "%s %s HTTP/%s" %d' -> args =
        # (client_addr, method, path+query, http_version, status).
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3:
            method, path = args[1], args[2]
            if isinstance(path, str) and method == "GET" and \
                    path.split("?", 1)[0] in self.QUIET_PATHS:
                return False
        return True


# uvicorn configures its loggers before importing this module, so the
# filter is installed by the time the first request line can be logged.
# Importing outside of uvicorn (tests) just creates an inert logger.
logging.getLogger("uvicorn.access").addFilter(_QuietAccessFilter())


class _JsonFormatter(logging.Formatter):
    """One JSON object per log line (LLAMASWAP_LOG_JSON=true)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _error(status: int, message: str, etype: str = "invalid_request_error"):
    return status, {"error": {"message": message, "type": etype}}


def _fwd_headers(request: Request) -> dict[str, str]:
    return {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "accept-encoding")
    }


def _apply_pin(request: Request, *managers) -> None:
    """Honour ``X-Pin-Seconds`` by suppressing idle unload on the given
    managers for the requested number of seconds."""
    raw = request.headers.get("x-pin-seconds")
    if not raw:
        return
    try:
        seconds = float(raw)
    except ValueError:
        return
    for mgr in managers:
        mgr.pin(seconds)


def _runtime_state(request: Request, entry: dict) -> dict:
    """Attach ``state``/``loaded`` to a ``/v1/models`` entry from live
    manager status."""
    name = entry["id"]
    role = entry["role"]
    state = "stopped"
    if role == "llm":
        st = request.app.state.manager.status()
        if st.get("model") == name:
            state = st.get("state", "stopped")
    elif role == "embedding":
        emb: Optional[EmbeddingManager] = request.app.state.embedding_manager
        if emb is not None and emb.name == name:
            state = emb.status().get("state", "stopped")
    elif role in ("tts", "asr"):
        st = request.app.state.audio_managers[role].status()
        if st.get("model") == name:
            state = st.get("state", "stopped")
    elif role == "image":
        st = request.app.state.image_manager.status()
        if st.get("model") == name:
            state = st.get("state", "stopped")
    elif role == "music":
        st = request.app.state.music_manager.status()
        if st.get("model") == name:
            state = st.get("state", "stopped")
    elif role == "video":
        st = request.app.state.video_manager.status()
        if st.get("model") == name:
            state = st.get("state", "stopped")
    entry["state"] = state
    entry["loaded"] = state == "ready"
    return entry


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runtime overrides (saved by the admin dashboard) layer over the env
    # before anything reads a switch; invalid entries are skipped with a log.
    applied = load_runtime_overrides()
    settings = get_settings()
    if applied:
        logger.info(
            "applied %d runtime override(s) from %s", applied, overrides_path()
        )
    logging.basicConfig(level=settings.log_level.upper())
    if settings.log_json:
        formatter: logging.Formatter = _JsonFormatter()
        for handler in logging.root.handlers:
            handler.setFormatter(formatter)
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        for handler in logging.root.handlers:
            handler.setFormatter(formatter)
    backend_dir = Path(settings.backend_dir)
    if not backend_dir.is_absolute():
        backend_dir = ROOT / backend_dir
    app.state.settings = settings
    app.state.registry = Registry(backend_dir)
    app.state.manager = ProcessManager(
        startup_timeout=settings.startup_timeout,
        stop_timeout=settings.stop_timeout,
        health_interval=settings.health_interval,
        idle_unload_seconds=settings.idle_unload_seconds,
        config_dir=settings.llm_tmp_dir,
    )
    # Audio (tts/asr) managers: one per role, on-demand like the chat
    # LLM — nothing boots here, the first request launches a server
    # (see _route_audio and RoleServerManager.ensure_model).
    audio_idle = (
        settings.idle_unload_audio_seconds
        if settings.idle_unload_audio_seconds is not None
        else settings.idle_unload_seconds
    )
    app.state.audio_managers: dict[str, RoleServerManager] = {}
    for role in ("tts", "asr"):
        manager = RoleServerManager(
            role,
            startup_timeout=settings.startup_timeout,
            stop_timeout=settings.stop_timeout,
            health_interval=settings.health_interval,
            idle_unload_seconds=audio_idle,
            config_dir=settings.audio_tmp_dir,
        )
        manager.configure(app.state.registry.role_configs(role))
        app.state.audio_managers[role] = manager

    # Image-generation manager: one on-demand server (swapped among the
    # model configs of role "image"), routed through the OpenAI image
    # endpoints. Nothing boots here; the first /v1/images/* request
    # launches it (see _route_image).
    image_idle = (
        settings.idle_unload_image_seconds
        if settings.idle_unload_image_seconds is not None
        else settings.idle_unload_seconds
    )
    app.state.image_manager = RoleServerManager(
        "image",
        startup_timeout=settings.startup_timeout,
        stop_timeout=settings.stop_timeout,
        health_interval=settings.health_interval,
        idle_unload_seconds=image_idle,
        config_dir=settings.audio_tmp_dir,
    )
    app.state.image_manager.configure(app.state.registry.role_configs("image"))

    # Music-generation manager: one on-demand server (swapped among the
    # model configs of role "music", e.g. MiniMax Music 3 via audio.cpp),
    # routed through the /v1/audio/music endpoint (translated to the
    # backend's /v1/tasks/run). Nothing boots here; the first
    # /v1/audio/music request launches it (see _route_music).
    music_idle = (
        settings.idle_unload_music_seconds
        if settings.idle_unload_music_seconds is not None
        else settings.idle_unload_seconds
    )
    app.state.music_manager = RoleServerManager(
        "music",
        startup_timeout=settings.startup_timeout,
        stop_timeout=settings.stop_timeout,
        health_interval=settings.health_interval,
        idle_unload_seconds=music_idle,
        config_dir=settings.audio_tmp_dir,
    )
    app.state.music_manager.configure(app.state.registry.role_configs("music"))

    # Video-generation manager: one on-demand server (swapped among the
    # model configs of role "video", e.g. Wan2.2-S2V-14B via ComfyUI),
    # routed through the /v1/video/generations endpoint (translated to the
    # backend's /v1/tasks/run, like music). Nothing boots here; the first
    # /v1/video/generations request launches it (see _route_video).
    video_idle = (
        settings.idle_unload_video_seconds
        if settings.idle_unload_video_seconds is not None
        else settings.idle_unload_seconds
    )
    app.state.video_manager = RoleServerManager(
        "video",
        startup_timeout=settings.startup_timeout,
        stop_timeout=settings.stop_timeout,
        health_interval=settings.health_interval,
        idle_unload_seconds=video_idle,
        config_dir=settings.audio_tmp_dir,
    )
    app.state.video_manager.configure(app.state.registry.role_configs("video"))

    # Dedicated embedding server: boots on first use like the other
    # on-demand servers (chat, TTS/ASR, image); with
    # LLAMASWAP_EMBEDDING_AUTO_START=true it is launched at boot instead
    # and kept running for the proxy's lifetime (only stopped to free
    # VRAM for an LLM).
    app.state.embedding_manager = None
    emb_cfg = app.state.registry.embedding_config()
    if emb_cfg is not None:
        emb_manager = EmbeddingManager(
            emb_cfg,
            startup_timeout=settings.startup_timeout,
            stop_timeout=settings.stop_timeout,
            health_interval=settings.health_interval,
        )
        app.state.embedding_manager = emb_manager
        if settings.embedding_auto_start:
            try:
                await emb_manager.start()
            except EmbeddingLoadError as exc:
                logger.error(
                    "embedding server failed to start at boot: %s", exc
                )
        else:
            logger.info(
                "embedding server '%s' is on-demand (default); set "
                "LLAMASWAP_EMBEDDING_AUTO_START=true to start it at boot — "
                "it will launch on the first /v1/embeddings request",
                emb_cfg.name,
            )
    logger.info(
        "llamaswap ready on %s:%d (%d models)",
        settings.host, settings.port, len(app.state.registry.models),
    )
    # Install-lifetime token totals: the SQLite baseline behind
    # llamaswap_tokens_total; this session adds its own counts on top
    # (llamaswap_tokens_session_total) until the next restart.
    metrics.token_baseline.update(token_store.baseline)
    try:
        yield
    finally:
        token_store.flush()
        for manager in app.state.audio_managers.values():
            await manager.shutdown()
        await app.state.image_manager.shutdown()
        await app.state.music_manager.shutdown()
        await app.state.video_manager.shutdown()
        if app.state.embedding_manager is not None:
            await app.state.embedding_manager.shutdown()
        await app.state.manager.shutdown()


app = FastAPI(title="llamaswap", version="0.1.0", lifespan=lifespan)


def _health_snapshot(request: Request) -> dict:
    """Full proxy status: chat LLM, embedding, TTS/ASR, and image managers,
    plus registry-level warnings and degraded conditions."""
    embedding_manager: Optional[EmbeddingManager] = (
        request.app.state.embedding_manager
    )
    registry: Registry = request.app.state.registry
    degraded = any(
        mgr.status().get("state") == "failed"
        for mgr in list(request.app.state.audio_managers.values())
        + [request.app.state.image_manager, request.app.state.music_manager,
           request.app.state.video_manager, request.app.state.manager]
    ) or bool(registry.degraded)
    return {
        "status": "degraded" if degraded else "ok",
        "current_model": request.app.state.manager.status(),
        "embedding": (
            embedding_manager.status()
            if embedding_manager is not None
            else None
        ),
        "audio": {
            role: manager.status()
            for role, manager in request.app.state.audio_managers.items()
        },
        "image": request.app.state.image_manager.status(),
        "music": request.app.state.music_manager.status(),
        "video": request.app.state.video_manager.status(),
        "registry": {
            "degraded": registry.degraded,
            "warnings": registry.warnings,
        },
    }


@app.get("/health")
async def health(request: Request):
    return _health_snapshot(request)


# /api/v1/models: some ollama-style clients (open-webui's probe among
# them) look for the OpenAI listing under /api/v1/ — serve the same
# payload instead of a 404. The access-log filter in this module keeps
# the repeated poll line out of the docker logs.
@app.get("/v1/models")
@app.get("/api/v1/models")
async def list_models(request: Request):
    registry: Registry = request.app.state.registry
    data = [
        _runtime_state(request, entry)
        for entry in registry.list_openai()
    ]
    return {"object": "list", "data": data}


@app.get("/v1/models/{model}")
async def get_model(model: str, request: Request):
    registry: Registry = request.app.state.registry
    try:
        data = registry.to_openai(model)
    except UnknownModelError:
        status, body = _error(404, f"model '{model}' not found")
        return JSONResponse(status_code=status, content=body)
    return _runtime_state(request, data)


@app.get("/v1/model/info")
async def model_info(request: Request):
    """llama.cpp-compatibility model metadata (llama-server endpoint).

    Reports the chat LLM the client would be served next in llama-server's
    response shape: the currently loaded one if any, else the dedicated
    embedding model, else the first configured chat LLM. ``?model=NAME``
    selects explicitly. Extra ``llamaswap`` fields carry the live load state.
    """
    registry: Registry = request.app.state.registry
    name = request.query_params.get("model")
    if not name:
        st = request.app.state.manager.status()
        if st.get("model") and st.get("state") in ("loading", "ready"):
            name = st["model"]
    if not name:
        emb = registry.embedding_config()
        name = emb.name if emb else None
    if not name:
        llms = registry.role_configs("llm")
        name = llms[0].name if llms else None
    if not name:
        status, body = _error(404, "no models configured", "server_error")
        return JSONResponse(status_code=status, content=body)
    try:
        cfg = registry.get(name)
    except UnknownModelError:
        status, body = _error(404, f"model '{name}' not found")
        return JSONResponse(status_code=status, content=body)
    entry = _runtime_state(request, registry.to_openai(name))
    return {
        "model_path": registry.model_path(name),
        "models": [
            {
                "model": cfg.name,
                "endpoint": "/v1/chat/completions",
                "params": [],
            }
        ],
        "llamaswap": {
            "role": cfg.role,
            "state": entry["state"],
            "loaded": entry["loaded"],
        },
    }


@app.post("/v1/registry/reload")
async def reload_registry(request: Request):
    registry: Registry = request.app.state.registry
    try:
        registry.reload()
    except RegistryError as exc:
        status, body = _error(500, str(exc), "server_error")
        return JSONResponse(status_code=status, content=body)
    # Refresh per-role configs only — servers boot on first use and
    # are idle-unloaded, so never pre-start them here.
    for role, manager in request.app.state.audio_managers.items():
        manager.configure(registry.role_configs(role))
    request.app.state.image_manager.configure(registry.role_configs("image"))
    request.app.state.music_manager.configure(registry.role_configs("music"))
    request.app.state.video_manager.configure(registry.role_configs("video"))
    return {
        "reloaded": True,
        "models": request.app.state.registry.names(),
        "warnings": registry.warnings,
        "degraded": registry.degraded,
    }


@app.get("/v1/registry/info")
async def registry_info(request: Request):
    """Registry summary: models by role, load warnings, degraded conditions,
    and the VRAM ranking used by the guards."""
    registry: Registry = request.app.state.registry
    return {
        "models": registry.names(),
        "roles": {
            role: [c.name for c in registry.role_configs(role)]
            for role in ("llm", "embedding", "tts", "asr", "image", "music",
                         "video")
            if registry.role_configs(role)
        },
        "smallest_llm": registry.smallest_llm(),
        "llm_vram_mb": registry.llm_vram_mb(),
        "warnings": registry.warnings,
        "degraded": registry.degraded,
    }


# ---------------------------------------------------------------------------
# Runtime settings (the admin dashboard's switches)
# ---------------------------------------------------------------------------
# GET/PUT /admin/settings change switches while the proxy runs, so a
# deployment no longer edits env vars and recreates the container. Values
# persist to a JSON file (data/runtime-settings.json by default, on the
# compose files' data volume) and are re-applied at boot.

_ROLE_IDLE_FIELD = {
    "llm": "idle_unload_seconds",
    "tts": "idle_unload_audio_seconds",
    "asr": "idle_unload_audio_seconds",
    "image": "idle_unload_image_seconds",
    "music": "idle_unload_music_seconds",
    "video": "idle_unload_video_seconds",
}


def _effective_idle(settings: Settings, role: str) -> float:
    """The idle window a role's manager should run with: the role's
    override when set, else the chat value (mirrors the boot logic)."""
    value = getattr(settings, _ROLE_IDLE_FIELD[role])
    return settings.idle_unload_seconds if value is None else value


def _apply_runtime_settings(app: FastAPI) -> None:
    """Push the current Settings layer into everything that snapshots it:
    app.state, the loggers' level, and each manager's idle window."""
    settings = get_settings()
    app.state.settings = settings
    level = settings.log_level.upper()
    logging.getLogger().setLevel(level)
    for name in ("llamaswap", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).setLevel(level)
    app.state.manager.set_idle_unload_seconds(_effective_idle(settings, "llm"))
    for role, manager in app.state.audio_managers.items():
        manager.set_idle_unload_seconds(_effective_idle(settings, role))
    app.state.image_manager.set_idle_unload_seconds(
        _effective_idle(settings, "image"))
    app.state.music_manager.set_idle_unload_seconds(
        _effective_idle(settings, "music"))
    app.state.video_manager.set_idle_unload_seconds(
        _effective_idle(settings, "video"))


def _admin_settings_payload() -> dict:
    """Everything the admin page renders: editable values, the env baseline
    they overlay, the stored overrides, the field specs, and the boot-only
    settings (shown read-only; changing those still needs a redeploy)."""
    current = get_settings()
    baseline = env_baseline()
    boot = baseline  # boot-time fields are only ever env-defined
    return {
        "settings": {k: getattr(current, k) for k in RUNTIME_EDITABLE},
        "defaults": {k: getattr(baseline, k) for k in RUNTIME_EDITABLE},
        "overrides": runtime_overrides(),
        "specs": SETTING_SPECS,
        "boot": {
            "host": boot.host,
            "port": boot.port,
            "backend_dir": boot.backend_dir,
            "startup_timeout": boot.startup_timeout,
            "stop_timeout": boot.stop_timeout,
            "health_interval": boot.health_interval,
            "log_json": boot.log_json,
            "audio_tmp_dir": boot.audio_tmp_dir,
            "llm_tmp_dir": boot.llm_tmp_dir,
            "tokens_db": boot.tokens_db,
            "api_key_set": bool(boot.api_key),
            "admin_key_set": bool(boot.admin_key),
            "overrides_file": str(overrides_path()),
        },
    }


@app.get("/admin/settings")
async def admin_settings_get():
    return _admin_settings_payload()


@app.put("/admin/settings")
async def admin_settings_put(request: Request):
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content=_error(
            400, "expected a JSON object mapping setting names to values",
            "invalid_request_error",
        )[1])
    baseline = env_baseline()
    updates: dict = {}
    for key, raw in body.items():
        try:
            value = coerce_override(key, raw)
        except ValueError as exc:
            return JSONResponse(status_code=400, content=_error(
                400, str(exc), "invalid_request_error",
            )[1])
        updates[key] = value
    # Layer the accepted values over the stored overrides, then drop any
    # that merely restate the env baseline (no override is no override).
    merged = {**runtime_overrides(), **updates}
    merged = {
        k: v for k, v in merged.items() if v != getattr(baseline, k)
    }
    set_runtime_overrides(merged)
    persist_runtime_overrides()
    _apply_runtime_settings(request.app)
    bus.emit("settings_updated", changed=sorted(updates), source="dashboard")
    return _admin_settings_payload()


@app.post("/admin/settings/reset")
async def admin_settings_reset(request: Request):
    """Drop every runtime override: the switches return to what the
    environment (env vars / compose) defines."""
    set_runtime_overrides({})
    persist_runtime_overrides()
    _apply_runtime_settings(request.app)
    bus.emit("settings_updated", changed=[], reset=True, source="dashboard")
    return _admin_settings_payload()


@app.post("/v1/reset")
async def reset(request: Request):
    """Unload every loaded backend: chat LLM, TTS/ASR audio servers, the
    image server, and the persistent embedding server. Everything boots
    again on its next request (the embedding server also best-effort
    relaunches after a chat request, per its persistent role). Returns
    the full post-reset /health snapshot."""
    chat_manager = request.app.state.manager
    audio_managers = request.app.state.audio_managers
    image_manager = request.app.state.image_manager
    music_manager = request.app.state.music_manager
    video_manager = request.app.state.video_manager
    embedding_manager = request.app.state.embedding_manager

    await chat_manager.unload()
    for mgr in audio_managers.values():
        await mgr.unload()
    await image_manager.unload()
    await music_manager.unload()
    await video_manager.unload()
    await image_manager.unload()
    if embedding_manager is not None:
        await embedding_manager.stop()

    # Respond with the full post-reset /health snapshot.
    return _health_snapshot(request)


# ---------------------------------------------------------------------------
# GPU-affinity VRAM guards
# ---------------------------------------------------------------------------
# The guards unload a resident server only when it shares a physical GPU
# with the incoming model. Affinity comes from ``meta.gpu_group`` in
# backend/*.yaml — arbitrary per-deployment labels (CUDA device 0 and
# Vulkan device 2 may be the same card, so device indices are never
# compared). A model with NO groups, or a resident whose config cannot be
# resolved, counts as "unknown GPU" and conflicts with everything: the
# old, GPU-blind behavior. Only explicitly disjoint tags ever coexist, so
# the guards fail towards safety.

def _gpu_conflicts(target: ModelConfig, resident: Optional[ModelConfig]) -> bool:
    """True when ``resident`` shares a gpu_group with ``target``.

    An unknown GPU on either side (no ``meta.gpu_group``, unresolvable
    config) always conflicts, preserving the pre-GPU-aware behavior.
    """
    if resident is None:
        return True
    t, r = target.gpu_groups, resident.gpu_groups
    if not t or not r:
        return True
    return bool(t & r)


def _role_manager(request: Request, role: str):
    """The manager owning ``role`` (chat/tts/asr/image/music/video only)."""
    state = request.app.state
    if role == "llm":
        return state.manager
    if role == "image":
        return state.image_manager
    if role == "music":
        return state.music_manager
    if role == "video":
        return state.video_manager
    return state.audio_managers[role]


def _resident_config(request: Request, role: str) -> Optional[ModelConfig]:
    """Config of the model currently resident for ``role``, or None.

    Chat resolves through the registry (ProcessManager tracks a name);
    role managers expose their config directly. An unresolvable resident
    name returns None — the callers treat that as a conflict.
    """
    mgr = _role_manager(request, role)
    if role != "llm":
        return mgr.current_config
    name = mgr.current_name
    if not name:
        return None
    try:
        return request.app.state.registry.get(name)
    except UnknownModelError:
        return None


def _conflicting_unloads(
    request: Request, target: ModelConfig, roles: list[str],
) -> list:
    """Unload coroutines for every resident server in ``roles`` whose GPU
    conflicts with ``target``. Managers with nothing resident are skipped;
    the embedding server is stopped via stop_for_resources() like the
    pre-GPU guards did."""
    coros = []
    for role in roles:
        if role == "embedding":
            em: Optional[EmbeddingManager] = request.app.state.embedding_manager
            if em is not None and em.is_running and _gpu_conflicts(target, em.config):
                coros.append(em.stop_for_resources(reason=f"the {target.name} model"))
            continue
        mgr = _role_manager(request, role)
        if role == "llm":
            # ProcessManager has no is_running; an absent resident name
            # means nothing to unload. An unresolvable name (registry
            # reload race) returns None from _resident_config and
            # conflicts, so it is still unloaded.
            if not mgr.current_name:
                continue
            if _gpu_conflicts(target, _resident_config(request, role)):
                coros.append(mgr.unload())
            continue
        if not mgr.is_running:
            continue
        if _gpu_conflicts(target, mgr.current_config):
            coros.append(mgr.unload())
    return coros


async def _resolve_chat_model(
    request: Request, model: Optional[str], *, require_model: bool = True,
):
    """Resolve and load the chat LLM for a request.

    Shared by the OpenAI/native passthrough routes and the Ollama adapters.
    Returns ``(cfg, port, error_response)``; when ``error_response`` is not
    None the caller should return it directly. Model fallback (query
    parameter, resident LLM, first configured LLM) only applies when
    ``require_model`` is false.
    """
    registry: Registry = request.app.state.registry
    manager: ProcessManager = request.app.state.manager
    if model is None and not require_model:
        # Resident chat LLM first, then the first configured one.
        st = manager.status()
        if st.get("model") and st.get("state") in ("loading", "ready"):
            model = st["model"]
    if model is None and not require_model:
        llms = registry.role_configs("llm")
        model = llms[0].name if llms else None
    requested = model
    if requested and requested not in registry.models:
        base = requested.split(":", 1)[0]
        if base in registry.models:
            model = base
    if model is None:
        if require_model:
            status, payload = _error(
                400, "'model' is required in the request body"
            )
            return None, None, JSONResponse(status_code=status, content=payload)
        status, payload = _error(
            503, "no chat LLM is configured to serve llama.cpp native "
            "endpoints", "server_error",
        )
        return None, None, JSONResponse(status_code=status, content=payload)
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        known = ", ".join(exc.known)
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {known}"
        )
        return None, None, JSONResponse(status_code=status, content=payload)
    if cfg.role != "llm":
        if cfg.role == "embedding":
            hint = "use /v1/embeddings or /api/embed instead"
        elif cfg.role in ("tts", "asr"):
            hint = ("use /v1/audio/speech or /v1/audio/transcriptions "
                    "instead")
        else:
            hint = f"use the {cfg.role} endpoints instead"
        article = "an" if cfg.role in (
            "embedding", "asr", "image", "music"
        ) else "a"
        status, payload = _error(
            400,
            f"model '{requested or model}' is {article} {cfg.role} "
            f"model; {hint}",
        )
        return None, None, JSONResponse(status_code=status, content=payload)
    settings: Settings = request.app.state.settings
    smallest = registry.smallest_llm()
    # Big-model request: stop TTS/ASR first to free VRAM (the embedding
    # server stays up). The big model then loads instead of being
    # downgraded by the audio_vram_guard below. Disable via
    # LLAMASWAP_UNLOAD_AUDIO_ON_BIG_LLM=false. GPU-aware: only servers
    # sharing the requested LLM's gpu_group are stopped.
    if settings.unload_audio_on_big_llm and smallest is not None \
            and model != smallest:
        logger.info("big model '%s' requested; unloading TTS/ASR/music/video", model)
        roles = ["tts", "asr"]
        if settings.unload_on_music:
            roles.append("music")
        # Render priority: the big-LLM path obeys the SAME video protection
        # as the small-chat path (unload_video_on_llm, default False) — a
        # loaded video model is never evicted by an LLM request, small or
        # big. unload_on_video here governs only the video route's own
        # pre-take eviction (it must keep clearing the GPU for a take).
        if settings.unload_video_on_llm:
            roles.append("video")
        await asyncio.gather(*_conflicting_unloads(request, cfg, roles))
    # Image generation is the heaviest workload: stop the image server
    # before any chat request so the LLM fits (disable via
    # LLAMASWAP_UNLOAD_IMAGE_ON_LLM=false). Only when it sits on the
    # same GPU as the requested LLM.
    if settings.unload_image_on_llm:
        await asyncio.gather(*_conflicting_unloads(request, cfg, ["image"]))
    # Music generation is heavy too (MiniMax Music 3 peaks around 10 GiB):
    # stop the music server before any chat request (disable via
    # LLAMASWAP_UNLOAD_MUSIC_ON_LLM=false). Only when it sits on the
    # same GPU as the requested LLM.
    if settings.unload_music_on_llm:
        await asyncio.gather(*_conflicting_unloads(request, cfg, ["music"]))
    # Video generation is the heaviest workload of all (Wan2.2-S2V peaks
    # around 14 GiB with ComfyUI's streaming weights): stop the video
    # server before any chat request (disable via
    # LLAMASWAP_UNLOAD_VIDEO_ON_LLM=false). Only when it sits on the same
    # GPU as the requested LLM.
    if settings.unload_video_on_llm:
        await asyncio.gather(*_conflicting_unloads(request, cfg, ["video"]))
    # VRAM guard: while BOTH audio roles are loaded, only the smallest
    # chat LLM may be served (TTS + ASR + a big LLM may not fit on one
    # GPU). The requested model is transparently substituted and the swap
    # happens as usual; disable via LLAMASWAP_AUDIO_VRAM_GUARD=false.
    # GPU-aware: audio on another gpu_group than the requested LLM does
    # not trigger the downgrade.
    if settings.audio_vram_guard:
        tts_mgr = request.app.state.audio_managers["tts"]
        asr_mgr = request.app.state.audio_managers["asr"]
        if tts_mgr.is_running and asr_mgr.is_running:
            if smallest is not None and smallest != model and (
                _gpu_conflicts(cfg, tts_mgr.current_config)
                or _gpu_conflicts(cfg, asr_mgr.current_config)
            ):
                logger.warning(
                    "audio_vram_guard: tts+asr loaded; serving smallest "
                    "chat LLM '%s' instead of requested '%s'",
                    smallest, model,
                )
                model = smallest
                cfg = registry.get(smallest)
    embedding_manager: Optional[EmbeddingManager] = (
        request.app.state.embedding_manager
    )
    try:
        _, port = await manager.ensure_model(model, registry)
    except ModelLoadError as exc:
        # The model may not fit in VRAM while the embedding server is
        # running: free its VRAM and give the LLM launch one retry.
        # GPU-aware: skipped when the embedding server sits on another
        # gpu_group than the requested LLM (it cannot be the cause).
        if (embedding_manager is not None and embedding_manager.is_running
                and _gpu_conflicts(cfg, embedding_manager.config)):
            logger.info(
                "model load failed for '%s'; stopping embedding server to "
                "free resources and retrying", model,
            )
            await embedding_manager.stop_for_resources()
            try:
                _, port = await manager.ensure_model(model, registry)
            except ModelLoadError as retry_exc:
                logger.error("model load failed: %s", retry_exc)
                status, payload = _error(
                    503,
                    f"failed to load model '{model}': {retry_exc}",
                    "server_error",
                )
                return None, None, JSONResponse(status_code=status, content=payload)
        else:
            logger.error("model load failed: %s", exc)
            status, payload = _error(
                503, f"failed to load model '{model}': {exc}", "server_error"
            )
            return None, None, JSONResponse(status_code=status, content=payload)
    # The LLM is ready. Best-effort bring the embedding server back up if
    # it was stopped to make room for an LLM; never block the response.
    # Skipped when auto-start is disabled — then the embedding server only
    # boots on an explicit /v1/embeddings request, like other endpoints.
    if (settings.embedding_auto_start and embedding_manager is not None
            and not embedding_manager.is_running):
        asyncio.get_running_loop().create_task(
            embedding_manager.ensure_running()
        )
    _apply_pin(request, manager)
    return cfg, port, None


async def _ensure_and_route(
    request: Request, path: str, *, require_model: bool = True,
    native: bool = False, method: str = "POST", reconcile: bool = False,
):
    """Ensure the chat LLM named by the request is loaded, then proxy.

    With ``require_model=False`` (llama.cpp native endpoints, which carry
    no OpenAI ``model`` field) the model falls back to ``?model=`` in the
    query string, then the currently loaded chat LLM, then the first
    configured LLM — the same heuristic as ``/v1/model/info``.
    ``native=True`` strips the ``model`` field from the body before
    forwarding (llamaswap uses it only to pick the backend), and
    ``method`` selects GET vs POST forwarding; the incoming query string
    is always preserved (needed by ``/slots/{id}?action=save|restore``).
    ``reconcile=True`` additionally repairs tool calls the backend parsed
    but refused because their name was not declared (see
    ``app/tool_reconcile.py``); only the OpenAI chat route uses it.
    """
    body = await request.body()
    try:
        model = extract_model(body)
    except Exception:  # noqa: BLE001
        model = None
    if model is None:
        model = request.query_params.get("model") or None
    cfg, port, error = await _resolve_chat_model(
        request, model, require_model=require_model
    )
    if error is not None:
        return error
    if cfg is None or port is None:
        status, payload = _error(
            503, "chat backend unavailable", "server_error"
        )
        return JSONResponse(status_code=status, content=payload)
    headers = _fwd_headers(request)
    # Native llama.cpp endpoints carry no OpenAI `model` selector (it is
    # llamaswap's routing key only), so drop it before forwarding.
    if native:
        body = json_remove_key(body, "model")
    upstream_path = f"{path}?{request.url.query}" if request.url.query else path
    if method.upper() == "GET":
        status, data = await proxy_get_json(
            port, cfg.host, upstream_path, headers
        )
        return JSONResponse(status_code=status, content=data)
    settings = get_settings()
    enabled = reconcile and settings.tool_reconcile
    declared = declared_tool_names(body) if enabled else []
    if extract_stream_flag(body):
        gen = proxy_stream(
            port, cfg.host, upstream_path, body, cfg.name, headers
        )
        if enabled:
            gen = _reconcile_stream(gen, declared, settings.tool_reconcile_min_ratio, cfg.name)
        return StreamingResponse(
            gen,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )
    status, data = await proxy_json(
        port, cfg.host, upstream_path, body, cfg.name, headers
    )
    if enabled and isinstance(data, dict):
        _reconcile_json(data, declared, settings.tool_reconcile_min_ratio, cfg.name)
    return JSONResponse(status_code=status, content=data)


async def _reconcile_stream(
    gen, declared: list[str], min_ratio: float, model: str
):
    """Pass an SSE stream through a StreamReconciler (see tool_reconcile)."""
    reconciler = StreamReconciler(declared, min_ratio)
    try:
        async for chunk in gen:
            out = reconciler.feed(chunk)
            if out:
                yield out
        out = reconciler.finish()
        if out:
            yield out
    finally:
        _count_reconciliations(reconciler.records, model)


def _reconcile_json(
    data: dict, declared: list[str], min_ratio: float, model: str
) -> None:
    """Re-emit refused tool calls on a non-streaming response (in place)."""
    _count_reconciliations(
        apply_reconcile(data, declared, min_ratio), model,
    )


def _count_reconciliations(records, model: str = "") -> None:
    """One metrics increment per refused call; log only what was fixed."""
    for name, matched, outcome in records:
        metrics.inc_tool_call_reconcile(model, outcome)
        if outcome == "reconciled":
            logger.warning(
                "undeclared tool call %r re-emitted as %r (model %s)",
                name, matched, model,
            )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await _ensure_and_route(
        request, "/v1/chat/completions", reconcile=True
    )


@app.post("/v1/completions")
async def completions(request: Request):
    return await _ensure_and_route(request, "/v1/completions")


@app.post("/v1/responses")
async def responses(request: Request):
    return await _ensure_and_route(request, "/v1/responses")


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    """Anthropic Messages API passthrough (llama.cpp natively compatible)."""
    return await _ensure_and_route(request, "/v1/messages")


@app.post("/v1/rerank")
@app.post("/v1/reranking")
@app.post("/rerank")
async def rerank(request: Request):
    """Rerank documents against a query (Cohere/Jina-shaped).

    Served by a reranker model configured as a normal ``role: llm`` entry
    (launched with ``--embedding --pooling rank``); the body's ``model``
    field is optional, so the fallback model chain applies.
    """
    return await _ensure_and_route(
        request, "/v1/rerank", require_model=False, native=True
    )


# ---------------------------------------------------------------------------
# llama.cpp native API (target the loaded chat LLM)
# ---------------------------------------------------------------------------
# llama-server's native endpoints beyond the OpenAI surface. None carry an
# OpenAI ``model`` field: llamaswap resolves the backend via the fallback
# chain (``?model=`` query param → resident chat LLM → first configured
# LLM) and forwards, preserving query strings (slot save/restore/erase).

@app.post("/completion")
async def native_completion(request: Request):
    """Native completion with the full llama.cpp option set (streams SSE
    when ``stream: true``)."""
    return await _ensure_and_route(
        request, "/completion", require_model=False, native=True
    )


@app.post("/tokenize")
async def tokenize(request: Request):
    return await _ensure_and_route(
        request, "/tokenize", require_model=False, native=True
    )


@app.post("/detokenize")
async def detokenize(request: Request):
    return await _ensure_and_route(
        request, "/detokenize", require_model=False, native=True
    )


@app.post("/apply-template")
async def apply_template(request: Request):
    return await _ensure_and_route(
        request, "/apply-template", require_model=False, native=True
    )


@app.post("/infill")
async def infill(request: Request):
    return await _ensure_and_route(
        request, "/infill", require_model=False, native=True
    )


@app.get("/props")
async def props_get(request: Request):
    return await _ensure_and_route(
        request, "/props", require_model=False, native=True, method="GET"
    )


@app.post("/props")
async def props_set(request: Request):
    """Change global overridable properties (requires --props upstream)."""
    return await _ensure_and_route(
        request, "/props", require_model=False, native=True
    )


@app.get("/slots")
async def slots_get(request: Request):
    return await _ensure_and_route(
        request, "/slots", require_model=False, native=True, method="GET"
    )


@app.post("/slots/{id_slot}")
async def slots_action(id_slot: int, request: Request):
    """Slot KV-cache management: ``?action=save|restore|erase``."""
    return await _ensure_and_route(
        request, f"/slots/{id_slot}", require_model=False, native=True
    )


@app.get("/lora-adapters")
async def lora_adapters_get(request: Request):
    return await _ensure_and_route(
        request, "/lora-adapters", require_model=False, native=True,
        method="GET",
    )


@app.post("/lora-adapters")
async def lora_adapters_set(request: Request):
    """Set LoRA adapter scales at runtime."""
    return await _ensure_and_route(
        request, "/lora-adapters", require_model=False, native=True
    )


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    embedding_manager: Optional[EmbeddingManager] = (
        request.app.state.embedding_manager
    )
    if embedding_manager is not None:
        # Fast path: the dedicated embedding server never goes through the
        # LLM swap path, so the loaded chat model is left untouched.
        if not embedding_manager.is_running:
            # Temporarily down (e.g. stopped to free VRAM for an LLM):
            # try to bring it back before answering.
            if not await embedding_manager.ensure_running():
                status, payload = _error(
                    503, "embedding server is not running", "server_error"
                )
                return JSONResponse(status_code=status, content=payload)
        body = await request.body()
        content_type = request.headers.get("content-type", "")
        try:
            model = extract_model(body, content_type)
        except Exception:  # noqa: BLE001
            model = None
        if model is None:
            model = embedding_manager.name
        cfg = embedding_manager.config
        headers = _fwd_headers(request)
        if extract_stream_flag(body):
            gen = proxy_stream(
                cfg.port, cfg.host, "/v1/embeddings", body, model, headers
            )
            return StreamingResponse(
                gen,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )
        status, data = await proxy_json(
            cfg.port, cfg.host, "/v1/embeddings", body, model, headers
        )
        return JSONResponse(status_code=status, content=data)
    # No dedicated embedding server configured: fall back to the legacy
    # behaviour (swap an embedding-capable model in as the LLM).
    return await _ensure_and_route(request, "/v1/embeddings")


# ---------------------------------------------------------------------------
# OpenAI audio API (TTS / ASR)
# ---------------------------------------------------------------------------

def _apply_clone_reference(cfg: ModelConfig, body: bytes) -> bytes:
    """Inject backend clone-reference fields for voice-cloning TTS models.

    Clone-capable audio.cpp backends (``qwen3_tts`` base, ``outetts``, ...)
    synthesize from a reference WAV plus an optional transcript
    (``voice_ref`` / ``reference_text``). Those are upstream request fields,
    not OpenAI ``/v1/audio/speech`` parameters, so llamaswap keeps them off
    the public surface and supplies them internally from the model config
    (``meta.reference_voice`` / ``meta.reference_text``), only for models
    declaring the ``clone`` capability. Preset-voice TTS models never get
    them.

    Returns ``body`` unchanged when the model is not clone-capable or has no
    reference configured (or the client already supplied the field).
    """
    capabilities = getattr(cfg.meta, "capabilities", None) or []
    if "clone" not in capabilities:
        return body
    reference_voice = getattr(cfg.meta, "reference_voice", None)
    if reference_voice:
        voice_path = Path(reference_voice)
        voice_ref = str(
            voice_path if voice_path.is_absolute() else ROOT / voice_path
        )
        body = json_inject_field(body, "voice_ref", voice_ref)
    reference_text = getattr(cfg.meta, "reference_text", None)
    if reference_text:
        body = json_inject_field(body, "reference_text", reference_text)
    return body


async def _route_audio(
    request: Request, role: str, backend_path: str, *,
    expect_body_model: bool = True,
):
    """Route an OpenAI audio request to the on-demand ``role`` manager.

    ``role`` is "tts" or "asr". The request body may be JSON (speech) or
    multipart/form-data (transcriptions). The model field (JSON or form)
    selects which backend of the role to load; llamaswap starts the
    server on first use (or swaps the running one when the model differs)
    and idle-unloads it after ``idle_unload_seconds`` with no requests.
    """
    registry: Registry = request.app.state.registry
    manager: RoleServerManager = request.app.state.audio_managers[role]
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    try:
        model = extract_model(body, content_type)
    except Exception:  # noqa: BLE001
        model = None
    if model is None:
        if expect_body_model:
            status, payload = _error(
                400, "'model' is required in the request body"
            )
            return JSONResponse(status_code=status, content=payload)
        # Single configured model of this role: fall back to it.
        configs = registry.role_configs(role)
        if not configs:
            status, payload = _error(
                404, f"no {role} model configured", "server_error"
            )
            return JSONResponse(status_code=status, content=payload)
        model = configs[0].name
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)
    if cfg.role != role:
        status, payload = _error(
            400,
            f"model '{model}' is not a {role} model "
            f"(role: {cfg.role})",
        )
        return JSONResponse(status_code=status, content=payload)
    # Inverse VRAM guard: while a "big" chat LLM (anything other than the
    # smallest by weights-file size) is loaded — or mid-load — refuse audio
    # so TTS/ASR cannot stack on top of a large model. Disable via
    # LLAMASWAP_BLOCK_AUDIO_ON_BIG_LLM=false. GPU-aware: a big LLM on
    # another gpu_group than the audio model does not block.
    if request.app.state.settings.block_audio_on_big_llm:
        smallest = registry.smallest_llm()
        chat_status = request.app.state.manager.status()
        loaded = chat_status.get("model")
        state = chat_status.get("state")
        if (smallest is not None and loaded is not None
                and state in ("loading", "ready") and loaded != smallest):
            try:
                loaded_cfg = registry.get(loaded)
            except UnknownModelError:
                loaded_cfg = None
            if _gpu_conflicts(cfg, loaded_cfg):
                status, payload = _error(
                    409,
                    f"audio {role} is blocked while big chat model '{loaded}' "
                    f"is loaded; unload it (or wait for idle unload) before "
                    f"using {role}",
                    "server_error",
                )
                return JSONResponse(status_code=status, content=payload)
    # VRAM guard for image/music/video: a TTS/ASR request stops the image,
    # music, and video servers first so audio never stacks on top of a
    # diffusion model (FLUX etc. use most of the GPU; disable via
    # LLAMASWAP_UNLOAD_IMAGE_ON_AUDIO=false), a music model (MiniMax
    # Music 3 peaks around 10 GiB; disable via
    # LLAMASWAP_UNLOAD_MUSIC_ON_AUDIO=false), or a video model (Wan2.2-S2V
    # peaks around 14 GiB; disable via
    # LLAMASWAP_UNLOAD_VIDEO_ON_AUDIO=false). GPU-aware: only when they
    # share the audio model's gpu_group.
    if request.app.state.settings.unload_image_on_audio:
        await asyncio.gather(*_conflicting_unloads(request, cfg, ["image"]))
    if request.app.state.settings.unload_music_on_audio:
        await asyncio.gather(*_conflicting_unloads(request, cfg, ["music"]))
    if request.app.state.settings.unload_video_on_audio:
        await asyncio.gather(*_conflicting_unloads(request, cfg, ["video"]))
    try:
        cfg = await manager.ensure_model(model, registry)
    except RoleServerLoadError as exc:
        status, payload = _error(
            503, f"failed to load {role} model '{model}': {exc}",
            "server_error",
        )
        return JSONResponse(status_code=status, content=payload)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)

    _apply_pin(request, manager)
    headers = _fwd_headers(request)

    # Backends whose transcription API expects a server-side file path
    # (audio.cpp) instead of the OpenAI multipart upload: translate.
    # Applies to both /v1/audio/transcriptions and its streaming variant —
    # audio.cpp's transcriptions stream (OpenAI-style transcription SSE) is
    # driven by a `stream: true` flag on the same JSON-dialect route.
    translated: Optional[str] = None
    out_body = body
    if backend_path in ("/v1/audio/transcriptions",
                        "/v1/audio/transcriptions/stream") \
            and cfg.meta.request_format == "json_path":
        if "multipart/form-data" in content_type.lower():
            saved = save_audio_upload(body, content_type,
                                      request.app.state.settings.audio_tmp_dir)
            if saved is None:
                status, payload = _error(
                    400, "multipart request is missing a 'file' upload"
                )
                return JSONResponse(status_code=status, content=payload)
            translated = saved
            out_body = json.dumps({
                "model": model,
                "file": saved,
            }).encode()
            if backend_path == "/v1/audio/transcriptions/stream":
                out_body = json_inject_field(out_body, "stream", True)
            headers["Content-Type"] = "application/json"
        elif "application/json" in content_type.lower():
            # Client already sent the audio.cpp JSON dialect; pass through.
            pass

    # /v1/audio/translations: OpenAI semantics = transcribe + translate to
    # English. No backend exposes a dedicated translations route; those that
    # can translate accept a flag on their transcription route instead, so
    # rewrite the request to that route (meta.translation_target) with the
    # flag set. Backends without translation support get a clear error.
    if backend_path == "/v1/audio/translations":
        # pydantic extra="allow": unset extras raise AttributeError on
        # attribute access, so go through getattr.
        target = getattr(cfg.meta, "translation_target", None)
        if not target:
            status, payload = _error(
                400,
                f"model '{model}' does not support translation "
                f"(backend '{cfg.meta.family or cfg.name}' has no "
                "translate-capable route)",
            )
            return JSONResponse(status_code=status, content=payload)
        if "multipart/form-data" in content_type.lower():
            out_body = multipart_inject_field(
                body, content_type, "translate", "true"
            )
        elif "application/json" in content_type.lower():
            # JSON-dialect backend that translates: flag it in the body.
            try:
                obj = json.loads(body)
                obj["translate"] = True
                out_body = json.dumps(obj).encode()
            except (ValueError, TypeError):
                pass
        backend_path = target

    # audio.cpp clone-capable TTS backends clone a speaker from a reference
    # WAV + transcript. Those are upstream request fields, not part of the
    # OpenAI /v1/audio/speech surface, so they are injected internally here
    # from the model config — and only for models that declare the `clone`
    # capability (e.g. qwen3-tts, outetts). Preset-voice TTS models
    # (e.g. supertonic-3) never receive them.
    if backend_path in ("/v1/audio/speech", "/v1/audio/speech/stream") \
            and "application/json" in content_type.lower():
        out_body = _apply_clone_reference(cfg, out_body)

    # Whether a streaming relay branch took ownership of the staged-upload
    # cleanup (its generator's finally removes the file after the body
    # streams; a route-level finally would fire too early).
    streaming_cleanup = False
    try:
        if backend_path == "/v1/audio/transcriptions/stream":
            # Streaming transcription: audio.cpp's transcriptions route with
            # `stream: true` (mode=streaming ASR models) emits OpenAI-style
            # transcription SSE — segments/words deltas, then done. Multipart
            # backends (whisper-server) have no SSE surface: refuse clearly.
            if cfg.meta.request_format == "multipart":
                status, payload = _error(
                    400,
                    f"model '{model}' does not support streaming "
                    "transcription (multipart backend)",
                )
                return JSONResponse(status_code=status, content=payload)
            out_body = json_inject_field(out_body, "stream", True)

            # NOTE: the staged upload must outlive the streaming response —
            # a `finally` on the route coroutine runs when the
            # StreamingResponse is *returned*, i.e. before the body
            # streams and before the backend reads the file. Trail the
            # cleanup on the relayed generator instead (the finally below
            # only owns cleanup when no streaming relay took it over).
            gen = proxy_raw_stream(
                cfg.port, cfg.host, "/v1/audio/transcriptions",
                out_body, headers,
            )

            async def relay():
                try:
                    async for chunk in gen:
                        yield chunk
                finally:
                    remove_audio_upload(translated)
            streaming_cleanup = True
            return StreamingResponse(
                relay(), media_type="text/event-stream"
            )
        if backend_path == "/v1/audio/speech/stream":
            # Live chunked audio: stream bytes through without buffering.
            # audio.cpp decides streaming on the request flags of its
            # /v1/audio/speech route (stream+response_format=pcm on a
            # mode=streaming model), so rewrite the llamaswap verb onto
            # a fresh stream flag.
            # ``response_format`` transcoding is a buffered operation, so a
            # non-pcm format is ignored on the streaming path here and the
            # backend's native codec is relayed as-is.
            out_body = json_remove_key(out_body, "response_format")
            out_body = json_inject_field(out_body, "stream", True)
            gen = proxy_raw_stream(
                cfg.port, cfg.host, "/v1/audio/speech", out_body, headers
            )
            return StreamingResponse(
                gen, media_type="application/octet-stream"
            )
        if backend_path == "/v1/audio/speech":
            # ``response_format`` is an OpenAI-only construct: audio.cpp emits
            # WAV and does not understand it, so honour it locally via ffmpeg
            # instead of forwarding it upstream.
            speech_format = extract_speech_format(out_body)
            out_body = json_remove_key(out_body, "response_format")
            status, data, ctype = await proxy_raw(
                cfg.port, cfg.host, backend_path, out_body, headers
            )
            if status != 200:
                return JSONResponse(
                    status_code=status,
                    content=_maybe_json(data),
                )
            if speech_format and speech_format != "wav":
                transcoded = await transcode_audio(data, speech_format)
                if transcoded is not None:
                    data, ctype = transcoded
            return Response(content=data, media_type=ctype)
        # transcriptions / translations → normalise to the requested format
        status, data = await proxy_json(
            cfg.port, cfg.host, backend_path, out_body, model, headers
        )
        if status != 200:
            return JSONResponse(status_code=status, content=data)
        fmt = extract_response_format(body, content_type)
        language = extract_text_field(body, content_type, "language")
        content, ctype = format_transcription(data, fmt, language=language)
        if ctype == "application/json":
            return JSONResponse(status_code=status, content=content)
        return Response(
            content=content, media_type=ctype, status_code=status
        )
    finally:
        if not streaming_cleanup:
            remove_audio_upload(translated)


def _maybe_json(data: bytes):
    try:
        return json.loads(data)
    except (ValueError, TypeError):
        return {"error": {"message": data.decode(errors="replace")[:500]}}


@app.post("/v1/audio/speech")
async def audio_speech(request: Request):
    return await _route_audio(request, "tts", "/v1/audio/speech")


@app.post("/v1/audio/speech/stream")
async def audio_speech_stream(request: Request):
    return await _route_audio(request, "tts", "/v1/audio/speech/stream")


@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(request: Request):
    return await _route_audio(request, "asr", "/v1/audio/transcriptions")


@app.post("/v1/audio/transcriptions/stream")
async def audio_transcriptions_stream(request: Request):
    return await _route_audio(request, "asr", "/v1/audio/transcriptions/stream")


@app.post("/v1/audio/translations")
async def audio_translations(request: Request):
    # OpenAI semantics: transcribe *and* translate to English. Backends
    # don't expose a /v1/audio/translations route directly; models that can
    # translate (meta.translation_target set, e.g. whisper.cpp) get the
    # request rewritten onto their transcription route with the translate
    # flag set; models without translation support get a clear 400.
    return await _route_audio(request, "asr", "/v1/audio/translations")


@app.get("/v1/audio/voices")
async def audio_voices(request: Request, model: Optional[str] = None):
    """List voices from the TTS backend, booting the first configured TTS
    model on demand so the endpoint is immediately useful.

    ``?model=<id>`` selects which TTS backend to query (and boots it if
    needed) — families differ in what they report (e.g. supertonic lists
    preset voices F1..F5/M1..M5, outetts has no presets and only grows a
    cached-voice list via cloning).
    """
    manager: RoleServerManager = request.app.state.audio_managers["tts"]
    registry: Registry = request.app.state.registry
    cfg = manager.current_config
    if model:
        try:
            requested = registry.get(model)
        except UnknownModelError as exc:
            status, payload = _error(
                404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
            )
            return JSONResponse(status_code=status, content=payload)
        if requested.role != "tts":
            status, payload = _error(
                400, f"model '{model}' is not a tts model (role: {requested.role})"
            )
            return JSONResponse(status_code=status, content=payload)
    if not manager.is_running or cfg is None or (model and cfg.name != model):
        if model:
            # A different TTS backend than the resident one was requested.
            try:
                cfg = await manager.ensure_model(model, registry)
            except (RoleServerLoadError, UnknownModelError) as exc:
                status, payload = _error(
                    503, f"failed to load tts server: {exc}", "server_error"
                )
                return JSONResponse(status_code=status, content=payload)
        else:
            configs = registry.role_configs("tts")
            if not configs:
                status, payload = _error(
                    404, "no tts model configured", "server_error"
                )
                return JSONResponse(status_code=status, content=payload)
            try:
                cfg = await manager.ensure_model(
                    configs[0].name, registry
                )
            except (RoleServerLoadError, UnknownModelError) as exc:
                status, payload = _error(
                    503, f"failed to load tts server: {exc}", "server_error"
                )
                return JSONResponse(status_code=status, content=payload)
    headers = _fwd_headers(request)
    # Seed the response with preset voices declared in the model config
    # (e.g. supertonic's built-in F1..F5/M1..M5 styles — audio.cpp's
    # voices listing only covers cached/embeddings/voice-dir voices).
    preset_seed: Optional[list] = getattr(cfg.meta, "preset_voices", None)
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=5.0)
        ) as client:
            resp = await client.get(
                f"http://{cfg.host}:{cfg.port}/v1/audio/voices?model={cfg.name}",
                headers=headers,
            )
    except httpx.HTTPError as exc:
        status, payload = _error(502, f"voices lookup failed: {exc}")
        return JSONResponse(status_code=status, content=payload)
    voices_payload = resp.json() if _is_json(resp.content) else {}
    merged: list = voices_payload.get("voices", [])
    for v in preset_seed or []:
        if v not in merged:
            merged.append(v)
    return JSONResponse(status_code=resp.status_code,
                        content={"voices": merged})


# ---------------------------------------------------------------------------
# Music generation API (audio.cpp gen-task families via /v1/tasks/run)
# ---------------------------------------------------------------------------

async def _route_music(request: Request):
    """Route a music-generation request to the on-demand music server.

    Music models (audio.cpp ``minimax_music3``, ace_step, yue2, ...) are
    not TTS: they take a caption + lyrics and return full songs, so there
    is no OpenAI surface for them. llamaswap exposes a small JSON dialect
    at ``/v1/audio/music`` and translates it to audio.cpp's generic
    ``POST /v1/tasks/run``::

        {"model": "minimax-music3",          # llamaswap registry name
         "input":   "<music description>",   # caption (also: prompt|text)
         "lyrics":  "[verse] ...",           # optional
         "duration": 30,                     # optional (-> duration_sec)
         "seed": 0, "response_format": "wav", ...}

    Any other field is passed through as a backend ``request.options`` entry
    (num_inference_steps, guidance_scale, ar_guidance_scale, top_k, ...
    — audio.cpp request options), so new family options work without
    proxy changes. The response is binary audio (default WAV, transcoded
    via ffmpeg like the TTS route when ``response_format`` names a
    codec); the raw backend JSON is relayed when it carries no audio.

    The model field selects which music backend to load; the server boots
    on first use and idle-unloads like the other on-demand roles. Before
    a music request the chat LLM, TTS/ASR, embedding, and image servers
    are unloaded so the generator gets the whole GPU
    (Settings.unload_on_music / unload_image_on_music).
    """
    registry: Registry = request.app.state.registry
    manager: RoleServerManager = request.app.state.music_manager
    settings: Settings = request.app.state.settings
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    try:
        model = extract_model(body, content_type)
    except Exception:  # noqa: BLE001
        model = None
    if model is None:
        configs = registry.role_configs("music")
        if not configs:
            status, payload = _error(
                404, "no music model configured", "server_error"
            )
            return JSONResponse(status_code=status, content=payload)
        model = configs[0].name
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)
    if cfg.role != "music":
        status, payload = _error(
            400, f"model '{model}' is not a music model (role: {cfg.role})"
        )
        return JSONResponse(status_code=status, content=payload)

    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        status, payload = _error(400, "music request body must be a JSON object")
        return JSONResponse(status_code=status, content=payload)
    # Validate the caption HERE — before the VRAM guard tears down the
    # resident servers and before the (multi-GB) model load. A missing
    # caption must cost nothing.
    text = (
        obj.get("text")
        if obj.get("text") is not None
        else obj.get("input")
        if obj.get("input") is not None
        else obj.get("prompt")
    )
    text = str(text).strip() if text is not None else ""
    if not text:
        status, payload = _error(
            400,
            f"music request needs a caption ('input' — a music description, "
            f"genre/mood/vocals/arrangement; model '{model}' generates lyrics-"
            "conditioned songs; pass 'lyrics' too when you have one)",
        )
        return JSONResponse(status_code=status, content=payload)

    # VRAM guard: a music model wants most of the GPU, so stop the chat
    # LLM, TTS/ASR, the embedding server, and the image server first —
    # but only those sharing the music model's gpu_group (e.g. the chat
    # LLM on the R9700 survives a music load on the 4070 Ti). Disable via
    # LLAMASWAP_UNLOAD_ON_MUSIC / LLAMASWAP_UNLOAD_IMAGE_ON_MUSIC=false.
    if settings.unload_on_music:
        roles = ["llm", "tts", "asr", "embedding"]
        if settings.unload_image_on_music:
            roles.append("image")
        if settings.unload_on_video:
            roles.append("video")
        await asyncio.gather(*_conflicting_unloads(request, cfg, roles))
    try:
        cfg = await manager.ensure_model(model, registry)
    except RoleServerLoadError as exc:
        status, payload = _error(
            503, f"failed to load music model '{model}': {exc}",
            "server_error",
        )
        return JSONResponse(status_code=status, content=payload)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)

    _apply_pin(request, manager)
    headers = _fwd_headers(request)

    response_format = str(obj.get("response_format") or "wav").strip().lower()
    # Caption validated earlier (pre-guard); "text" alias resolved there.
    request_obj: dict[str, Any] = {
        k: v for k, v in obj.items()
        if k not in ("model", "input", "prompt", "text", "response_format")
    }
    request_obj["text"] = text
    raw_options = request_obj.pop("options", None)
    options = dict(raw_options) if isinstance(raw_options, dict) else {}
    for key in list(request_obj):
        if key in ("text", "audio", "audio_base64", "artifacts", "voice", "voice_ref"):
            continue
        options.setdefault(key, request_obj.pop(key))
    # OpenAI-ish duration alias (seconds) -> audio.cpp duration_sec.
    if "duration" in options:
        options.setdefault("duration_sec", options.pop("duration"))
    if options:
        request_obj["options"] = options
    upstream = json.dumps({"model": model, "request": request_obj}).encode()

    status, data = await proxy_json(
        cfg.port, cfg.host, "/v1/tasks/run", upstream, model, headers
    )
    if status != 200:
        if isinstance(data, dict):
            return JSONResponse(status_code=status, content=data)
        return JSONResponse(status_code=status, content=_maybe_json(
            data if isinstance(data, (bytes, bytearray)) else data.encode()
        ))
    audio_b64 = data.get("audio") if isinstance(data, dict) else None
    if not isinstance(audio_b64, str) or not audio_b64:
        # No audio output (errors, future text/artifact families): relay.
        return JSONResponse(status_code=status, content=data)
    audio = base64.b64decode(audio_b64)
    if response_format and response_format not in ("wav", "b64_json", "json"):
        transcoded = await transcode_audio(audio, response_format)
        if transcoded is not None:
            audio, ctype = transcoded
            return Response(content=audio, media_type=ctype)
    return Response(content=audio, media_type="audio/wav")


@app.post("/v1/audio/music")
async def audio_music(request: Request):
    return await _route_music(request)


# Video generation runs for minutes (20 steps of a 14B model); the 600 s
# UPSTREAM_TIMEOUT default would cut a slow take off mid-flight. Measured
# per-step costs set the floor: 43.9 s/step (480p, Q4 streamed on a 16 GB
# CUDA card) ≈ 15 min/take, and 200 s/step (720p, Q5 resident on the
# R9700 over ROCm) ≈ 67 min/take — the wrapper's own per-generation
# budget (--timeout, yaml-controlled) stays below this so a backend
# timeout reports as a clean 504 instead of a proxy-side 502.
_VIDEO_UPSTREAM_TIMEOUT = 7200.0


async def _route_video(request: Request):
    """Route a video-generation request to the on-demand video server.

    Video models (Wan2.2-S2V-14B via ComfyUI, ...) are not an OpenAI
    surface: they take a first frame + driving audio and return a lip-synced
    clip, so there is no OpenAI endpoint for them. llamaswap exposes a
    small JSON dialect at ``/v1/video/generations`` and translates it to the
    backend's generic ``POST /v1/tasks/run`` (the same task shape audio.cpp
    uses for music)::

        {"model": "wan-s2v-14b",        # llamaswap registry name (optional;
                                        #   "ltx-2.5" picks the LTX lane)
         "image": "<path|data:URL|base64>",   # first frame (REQUIRED for
                                        #   audio-driven models; optional —
                                        #   i2v first frame — for LTX-2.5)
         "audio": "<path|data:URL|base64>",   # driving speech/song (REQUIRED
                                        #   for audio-driven models only)
         "prompt": "...",               # optional scene/action description
         "negative_prompt": "...",      # optional
         "duration": 5.0,               # seconds -> chunk count (or "duration_sec")
         "chunks": 1,                   # explicit chunk count (wins over duration)
         "width": 832, "height": 480,   # multiples of 16 (or resolution "480p"/"720p")
         "steps": 20, "cfg": 6.0, "seed": 12345,
         "lora": "<distill file>",      # OPTIONAL Lightning 4-step fast path
         "lora_strength": 1.0,          #   (drafts; finals omit this)
         "response_format": "mp4"}      # mp4 (default, binary) | b64_json | json

    Any other field is passed through to the backend (the wrapper validates
    and defaults it). The default response is the binary mp4
    (``video/mp4``); ``b64_json``/``json`` return the backend's JSON
    ({"video": "<base64>", width, height, fps, frames, duration_sec, seed,
    chunks, elapsed_sec, ...}); backend errors are relayed unchanged.

    The model field selects which video backend to load; the server boots
    on first use and idle-unloads like the other on-demand roles. Before a
    video request the chat LLM, TTS/ASR, embedding, image, and music
    servers are unloaded so the generator gets the whole GPU
    (Settings.unload_on_video / unload_image_on_video). A modelless request
    lands on the video model whose yaml declares ``meta.default: true``
    (currently wan-s2v-14b — the original, audio-driven lane), falling back
    to the alphabetically first video model when no yaml pins it.

    REQUIRED FIELDS ARE PER-MODEL: a model whose capabilities include
    "audio-driven" (wan-s2v-14b) needs BOTH "image" and "audio" — it
    lip-syncs to supplied speech. Models WITHOUT that capability (LTX-2.5:
    text-to-video + image-to-video + native generated audio) take an
    OPTIONAL "image" (present = image-to-video first frame; absent =
    text-to-video) and NO driving audio — the soundtrack is generated and
    muxed into the mp4. The backend validates whatever the request carries.

    LENGTH: the model samples in chunks of 77 frames at 16 fps (>= 73
    required), so the shortest take is ~5.0 s; a duration request is rounded
    UP to whole chunks (the response's duration_sec is the actual clip
    length — trim in the cut stage). Audio stays in sync across chunk
    boundaries (the backend buckets the audio embedding per chunk).

    SPEED: naming a distill LoRA ("lora": a file inside the backend's
    loras dir, e.g. the LightX2V rank64, with "steps": 4, "cfg": 1.0)
    runs the Lightning fast path (~5x fewer steps — drafts). The DEFAULT
    request has no LoRA and runs the full quality path; never add the
    LoRA implicitly.
    """
    registry: Registry = request.app.state.registry
    manager: RoleServerManager = request.app.state.video_manager
    settings: Settings = request.app.state.settings
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    try:
        model = extract_model(body, content_type)
    except Exception:  # noqa: BLE001
        model = None
    if model is None:
        configs = registry.role_configs("video")
        if not configs:
            status, payload = _error(
                404, "no video model configured", "server_error"
            )
            return JSONResponse(status_code=status, content=payload)
        # Modelless requests land on the yaml that pins meta.default: true
        # (wan-s2v-14b owns the plain name), else the alphabetically first.
        model = next(
            (c.name for c in configs if getattr(c.meta, "default", None)),
            configs[0].name,
        )
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)
    if cfg.role != "video":
        status, payload = _error(
            400, f"model '{model}' is not a video model (role: {cfg.role})"
        )
        return JSONResponse(status_code=status, content=payload)

    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        status, payload = _error(400, "video request body must be a JSON object")
        return JSONResponse(status_code=status, content=payload)
    # Validate the media HERE — before the VRAM guard tears down the
    # resident servers and before the minutes-long generation. The film kit
    # should send base64/data URLs: the container only sees /opt/models and
    # its own staging dirs, so host paths mostly won't resolve.
    # Only audio-driven models (wan-s2v-14b: first frame + driving speech)
    # REQUIRE both fields; text-to-video-capable models (LTX-2.5) take an
    # optional "image" and no audio — their backend validates the rest.
    capabilities = set(cfg.meta.capabilities or [])
    required_media = ("image", "audio") if "audio-driven" in capabilities else ()
    for field in required_media:
        value = obj.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            status, payload = _error(
                400,
                f"video request needs '{field}' (a file path visible inside "
                "the container, a data: URL, or base64 — the film kit should "
                "send base64)",
            )
            return JSONResponse(status_code=status, content=payload)

    # VRAM guard: a video model wants most of the GPU, so stop the chat
    # LLM, TTS/ASR, the embedding server, the image server, and the music
    # server first — but only those sharing the video model's gpu_group
    # (e.g. an R9700-pinned video model leaves a 4070 Ti chat LLM alone).
    # Disable via LLAMASWAP_UNLOAD_ON_VIDEO / LLAMASWAP_UNLOAD_IMAGE_ON_VIDEO.
    if settings.unload_on_video:
        roles = ["llm", "tts", "asr", "embedding"]
        if settings.unload_image_on_video:
            roles.append("image")
        if settings.unload_on_music:
            roles.append("music")
        await asyncio.gather(*_conflicting_unloads(request, cfg, roles))
    try:
        cfg = await manager.ensure_model(model, registry)
    except RoleServerLoadError as exc:
        status, payload = _error(
            503, f"failed to load video model '{model}': {exc}",
            "server_error",
        )
        return JSONResponse(status_code=status, content=payload)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)

    _apply_pin(request, manager)
    headers = _fwd_headers(request)

    response_format = str(obj.get("response_format") or "mp4").strip().lower()
    request_obj = {
        k: v for k, v in obj.items() if k not in ("model", "response_format")
    }
    upstream = json.dumps({"model": model, "request": request_obj}).encode()

    status, data = await proxy_json(
        cfg.port, cfg.host, "/v1/tasks/run", upstream, model, headers,
        timeout=_VIDEO_UPSTREAM_TIMEOUT,
    )
    if status != 200:
        if isinstance(data, dict):
            return JSONResponse(status_code=status, content=data)
        return JSONResponse(status_code=status, content=_maybe_json(
            data if isinstance(data, (bytes, bytearray)) else data.encode()
        ))
    video_b64 = data.get("video") if isinstance(data, dict) else None
    if not isinstance(video_b64, str) or not video_b64:
        # No video output (errors, future metadata-only responses): relay.
        return JSONResponse(status_code=status, content=data)
    if response_format in ("json", "b64_json"):
        return JSONResponse(status_code=status, content=data)
    video = base64.b64decode(video_b64)
    return Response(content=video, media_type="video/mp4")


@app.post("/v1/video/generations")
async def video_generations(request: Request):
    return await _route_video(request)


# ---------------------------------------------------------------------------
# OpenAI image API (text-to-image / image edit)
# ---------------------------------------------------------------------------

async def _route_image(request: Request, path: str):
    """Route an OpenAI image request to the on-demand image server.

    The ``model`` field (JSON body, or multipart form for /v1/images/edits)
    selects which image backend to load; llamaswap starts the server on
    first use (or swaps the running one when the model differs) and
    idle-unloads it like the other on-demand roles. sd-server speaks the
    OpenAI image dialect natively, so this is a near pass-through.
    """
    registry: Registry = request.app.state.registry
    manager: RoleServerManager = request.app.state.image_manager
    settings: Settings = request.app.state.settings
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    try:
        model = extract_model(body, content_type)
    except Exception:  # noqa: BLE001
        model = None
    if model is None:
        configs = registry.role_configs("image")
        if not configs:
            status, payload = _error(
                404, "no image model configured", "server_error"
            )
            return JSONResponse(status_code=status, content=payload)
        model = configs[0].name
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)
    if cfg.role != "image":
        status, payload = _error(
            400, f"model '{model}' is not an image model (role: {cfg.role})"
        )
        return JSONResponse(status_code=status, content=payload)

    # VRAM guard: a diffusion model wants the whole GPU, so stop the chat
    # LLM, TTS/ASR, and the embedding server first — but only those
    # sharing the image model's gpu_group (FLUX spans the 4070 Ti AND the
    # R9700 via its vulkan1 text encoder, so it evicts both; a
    # CUDA-only image model leaves the R9700 chat LLM alone). Disable via
    # LLAMASWAP_UNLOAD_ON_IMAGE=false.
    if settings.unload_on_image:
        roles = ["llm", "tts", "asr", "embedding"]
        if settings.unload_on_music:
            roles.append("music")
        if settings.unload_on_video:
            roles.append("video")
        await asyncio.gather(*_conflicting_unloads(request, cfg, roles))
    try:
        cfg = await manager.ensure_model(model, registry)
    except RoleServerLoadError as exc:
        status, payload = _error(
            503, f"failed to load image model '{model}': {exc}",
            "server_error",
        )
        return JSONResponse(status_code=status, content=payload)
    except UnknownModelError as exc:
        status, payload = _error(
            404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=payload)

    _apply_pin(request, manager)
    headers = _fwd_headers(request)
    # The backend's schema doesn't carry the OpenAI `model` selector
    # (llamaswap uses it only to pick the backend), so drop it first.
    out_body = body
    if "application/json" in content_type.lower():
        out_body = json_remove_key(body, "model")
    status, data, ctype = await proxy_raw(
        cfg.port, cfg.host, path, out_body, headers
    )
    if status != 200:
        return JSONResponse(status_code=status, content=_maybe_json(data))
    return Response(content=data, media_type=ctype)


@app.post("/v1/images/generations")
async def images_generations(request: Request):
    return await _route_image(request, "/v1/images/generations")


@app.post("/v1/images/edits")
async def images_edits(request: Request):
    return await _route_image(request, "/v1/images/edits")


# ---------------------------------------------------------------------------
# Ollama compatibility surface (/api/tags, /api/ps)
# ---------------------------------------------------------------------------
# llamaswap listens on Ollama's default port, so it also serves the two most
# commonly probed Ollama endpoints. /api/tags lists the registry (one entry
# per backend/*.yaml model, Ollama-shaped); /api/ps lists the backends that
# are actually resident right now (chat LLM, embedding, TTS/ASR, image).

# Go's zero time: what Ollama emits for a model that never expires.
_NEVER_EXPIRES = "0001-01-01T00:00:00Z"

_PARAM_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*[bB]\b")
_QUANT_RE = re.compile(r"(?i)\b(Q[2-8](?:_[A-Z0-9]+)*|F16|F32|BF16)\b")


def _parameter_size(name: str) -> str:
    """Best-effort parameter-size label from a model name (e.g. "27B")."""
    m = _PARAM_RE.search(name)
    return f"{m.group(1)}B" if m else ""


def _quantization_level(name: str) -> str:
    """Quantization token from a model name (Q4_K_M, Q8_0, F16, ...), if any."""
    m = _QUANT_RE.search(name)
    return m.group(1).upper() if m else ""


def _model_digest(name: str) -> str:
    # Stable synthetic digest. Ollama digests are a real hash over the blob;
    # hashing multi-GB GGUF weights on every list call would be far too slow,
    # so llamaswap derives a deterministic digest from the model name instead.
    return "sha256:" + hashlib.sha256(name.encode()).hexdigest()


def _model_file_info(registry: Registry, cfg: ModelConfig) -> tuple[int, str]:
    """(size_bytes, modified_at_rfc3339) for a model's weights file."""
    size = 0
    modified_at = "1970-01-01T00:00:00Z"
    path = registry.model_path(cfg.name)
    if path:
        try:
            st = Path(path).stat()
            size = st.st_size
            modified_at = datetime.fromtimestamp(
                st.st_mtime, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z")
        except OSError:
            pass
    return size, modified_at


def _ollama_details(cfg: ModelConfig) -> dict:
    family = cfg.meta.family or cfg.name
    return {
        "parent_model": "",
        "format": "gguf",
        "family": family,
        "families": [family],
        "parameter_size": _parameter_size(cfg.name),
        "quantization_level": _quantization_level(cfg.name),
    }


def _ollama_tag_entry(registry: Registry, cfg: ModelConfig) -> dict:
    """One Ollama /api/tags entry (a registry model)."""
    size, modified_at = _model_file_info(registry, cfg)
    return {
        "name": cfg.name,
        "model": cfg.name,
        "modified_at": modified_at,
        "size": size,
        "digest": _model_digest(cfg.name),
        "details": _ollama_details(cfg),
    }


def _ollama_process_entry(registry: Registry, cfg: ModelConfig,
                          expires_at: str) -> dict:
    """One Ollama /api/ps entry (a currently resident model)."""
    size, _ = _model_file_info(registry, cfg)
    return {
        "name": cfg.name,
        "model": cfg.name,
        "size": size,
        "size_vram": size,
        "digest": _model_digest(cfg.name),
        "details": _ollama_details(cfg),
        "expires_at": expires_at,
    }


def _expires_at(status: dict) -> str:
    """Idle-unload deadline from a manager status dict, Ollama-expiry style.

    Returns Go-zero-time (never expires) when the manager has no idle unload
    configured or is already past its deadline.
    """
    idle_unload = status.get("idle_unload_seconds")
    if idle_unload:
        idle = status.get("idle_seconds", 0.0)
        remaining = float(idle_unload) - float(idle)
        if remaining > 0:
            expiry = datetime.now(timezone.utc) + timedelta(seconds=remaining)
            return expiry.isoformat().replace("+00:00", "Z")
    return _NEVER_EXPIRES


@app.get("/api/tags")
async def api_tags(request: Request):
    """Ollama-style model list: one entry per registry model."""
    registry: Registry = request.app.state.registry
    models = [
        _ollama_tag_entry(registry, cfg)
        for cfg in sorted(registry.models.values(), key=lambda c: c.name)
    ]
    return {"models": models}


@app.get("/api/ps")
async def api_ps(request: Request):
    """Ollama-style running-processes list: every backend resident now."""
    registry: Registry = request.app.state.registry
    models: list[dict] = []

    def add(name: Optional[str], status: dict) -> None:
        if not name:
            return
        cfg = registry.models.get(name)
        if cfg is None:
            return
        models.append(_ollama_process_entry(registry, cfg, _expires_at(status)))

    st = request.app.state.manager.status()
    if st.get("state") == "ready":
        add(st.get("model"), st)

    emb: Optional[EmbeddingManager] = request.app.state.embedding_manager
    if emb is not None and emb.is_running:
        add(emb.name, {})

    for mgr in request.app.state.audio_managers.values():
        st = mgr.status()
        if st.get("state") == "ready":
            add(st.get("model"), st)

    st = request.app.state.image_manager.status()
    if st.get("state") == "ready":
        add(st.get("model"), st)

    st = request.app.state.music_manager.status()
    if st.get("state") == "ready":
        add(st.get("model"), st)

    st = request.app.state.video_manager.status()
    if st.get("state") == "ready":
        add(st.get("model"), st)

    return {"models": models}


# ---------------------------------------------------------------------------
# Ollama chat / generate / embed adapters
# ---------------------------------------------------------------------------

def _ollama_error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def _ollama_error_message(payload: Any) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or err)
        if err is not None:
            return str(err)
        return json.dumps(payload, default=str)
    return str(payload)


def _ollama_error_from(response: JSONResponse) -> JSONResponse:
    try:
        payload = json.loads(response.body)
    except (ValueError, TypeError):
        return _ollama_error(response.status_code, "request failed")
    return _ollama_error(response.status_code, _ollama_error_message(payload))


def _ollama_upstream_error(status: int, payload: Any) -> JSONResponse:
    return _ollama_error(status, _ollama_error_message(payload))


async def _ollama_json(request: Request) -> Optional[dict]:
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        return None
    return payload if isinstance(payload, dict) else None


def _ollama_model(registry: Registry, value: Any) -> str:
    name = str(value or "").strip()
    if not name:
        return ""
    if name in registry.models:
        return name
    base = name.split(":", 1)[0]
    if base in registry.models:
        return base
    return name


def _ollama_headers(request: Request) -> dict[str, str]:
    headers = _fwd_headers(request)
    headers["content-type"] = "application/json"
    return headers


def _ollama_body_bytes(payload: dict) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode()


def _ollama_stream_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }


def _ollama_capabilities(cfg: ModelConfig) -> list[str]:
    caps: list[str] = []
    if cfg.role == "llm":
        caps.append("completion")
    elif cfg.role == "embedding":
        caps.append("embedding")
    if "vision" in cfg.meta.capabilities:
        caps.append("vision")
    if cfg.role == "llm" and any(
        arg in ("--jinja", "--chat-template") for arg in cfg.command.args
    ):
        caps.append("tools")
    return list(dict.fromkeys(caps))


def _ollama_model_info(cfg: ModelConfig) -> dict[str, Any]:
    info: dict[str, Any] = {}
    family = cfg.meta.family or cfg.name
    info["general.architecture"] = family
    if cfg.meta.context_length:
        info[f"{family}.context_length"] = cfg.meta.context_length
        info["general.context_length"] = cfg.meta.context_length
    return info


def _ollama_embedding_input(obj: dict, *, legacy: bool) -> Optional[list[str]]:
    value = obj.get("input")
    if value is None and legacy:
        value = obj.get("prompt")
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value and all(
        isinstance(item, str) for item in value
    ):
        return value
    return None


def _ollama_embedding_payload(
    data: Any, *, model: str, load_ns: int, total_ns: int,
) -> dict[str, Any]:
    vectors: list[list[float]] = []
    entries = data.get("data") if isinstance(data, dict) else None
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict):
                embedding = entry.get("embedding")
                if isinstance(embedding, list):
                    vectors.append(embedding)
    usage = data.get("usage") if isinstance(data, dict) else {}
    if not isinstance(usage, dict):
        usage = {}
    return {
        "model": model,
        "embeddings": vectors,
        "total_duration": int(total_ns),
        "load_duration": int(load_ns),
        "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
    }


@app.get("/api/version")
async def api_version():
    """Ollama version probe (clients use this to detect the API)."""
    return {"version": "0.5.0"}


@app.post("/api/show")
async def api_show(request: Request):
    """Ollama model metadata: details, context length and capabilities."""
    obj = await _ollama_json(request)
    if obj is None:
        return _ollama_error(400, "invalid JSON body")
    registry: Registry = request.app.state.registry
    requested = _ollama_model(registry, obj.get("model"))
    if not requested:
        return _ollama_error(400, "model is required")
    try:
        cfg = registry.get(requested)
    except UnknownModelError as exc:
        return _ollama_error(
            404,
            f"model '{exc.name}' not found; available: {', '.join(exc.known)}",
        )
    _, modified_at = _model_file_info(registry, cfg)
    return {
        "license": "",
        "modelfile": f"FROM {cfg.name}\n",
        "parameters": "",
        "template": "",
        "details": _ollama_details(cfg),
        "model_info": _ollama_model_info(cfg),
        "capabilities": _ollama_capabilities(cfg),
        "modified_at": modified_at,
    }


@app.post("/api/chat")
async def api_chat(request: Request):
    """Ollama chat completion adapter (NDJSON stream by default)."""
    obj = await _ollama_json(request)
    if obj is None:
        return _ollama_error(400, "invalid JSON body")
    registry: Registry = request.app.state.registry
    requested = _ollama_model(registry, obj.get("model"))
    if not requested:
        return _ollama_error(400, "model is required")
    messages = obj.get("messages")
    if not isinstance(messages, list) or not messages:
        return _ollama_error(400, "messages must be a non-empty array")
    started = time.perf_counter()
    cfg, port, error = await _resolve_chat_model(request, requested)
    load_ns = int((time.perf_counter() - started) * 1e9)
    if error is not None:
        return _ollama_error_from(error)
    if cfg is None or port is None:
        return _ollama_error(503, "chat backend unavailable")
    obj["model"] = cfg.name
    _, body, stream = ollama_api.openai_chat_body(obj)
    body["model"] = cfg.name
    headers = _ollama_headers(request)
    created_at = ollama_api.now_rfc3339()
    if stream:
        sse = proxy_stream(
            port, cfg.host, "/v1/chat/completions",
            _ollama_body_bytes(body), cfg.name, headers,
        )
        ndjson = ollama_api.stream_response(
            sse, cfg.name, generate=False, created_at=created_at,
            started=started, load_ns=load_ns,
        )
        return StreamingResponse(
            ndjson, media_type="application/x-ndjson",
            headers=_ollama_stream_headers(),
        )
    status, data = await proxy_json(
        port, cfg.host, "/v1/chat/completions",
        _ollama_body_bytes(body), cfg.name, headers,
    )
    total_ns = int((time.perf_counter() - started) * 1e9)
    if status != 200:
        return _ollama_upstream_error(status, data)
    return JSONResponse(
        status_code=200,
        content=ollama_api.chat_response(
            data, cfg.name, created_at=created_at,
            load_ns=load_ns, total_ns=total_ns,
        ),
    )


@app.post("/api/generate")
async def api_generate(request: Request):
    """Ollama text-generation adapter (NDJSON stream by default)."""
    obj = await _ollama_json(request)
    if obj is None:
        return _ollama_error(400, "invalid JSON body")
    registry: Registry = request.app.state.registry
    requested = _ollama_model(registry, obj.get("model"))
    if not requested:
        return _ollama_error(400, "model is required")
    started = time.perf_counter()
    cfg, port, error = await _resolve_chat_model(request, requested)
    load_ns = int((time.perf_counter() - started) * 1e9)
    if error is not None:
        return _ollama_error_from(error)
    if cfg is None or port is None:
        return _ollama_error(503, "chat backend unavailable")
    obj["model"] = cfg.name
    _, body, stream, path = ollama_api.openai_generate_body(obj)
    body["model"] = cfg.name
    headers = _ollama_headers(request)
    created_at = ollama_api.now_rfc3339()
    if stream:
        sse = proxy_stream(
            port, cfg.host, path, _ollama_body_bytes(body),
            cfg.name, headers,
        )
        ndjson = ollama_api.stream_response(
            sse, cfg.name, generate=True, created_at=created_at,
            started=started, load_ns=load_ns,
        )
        return StreamingResponse(
            ndjson, media_type="application/x-ndjson",
            headers=_ollama_stream_headers(),
        )
    status, data = await proxy_json(
        port, cfg.host, path, _ollama_body_bytes(body),
        cfg.name, headers,
    )
    total_ns = int((time.perf_counter() - started) * 1e9)
    if status != 200:
        return _ollama_upstream_error(status, data)
    return JSONResponse(
        status_code=200,
        content=ollama_api.generate_response(
            data, cfg.name, created_at=created_at,
            load_ns=load_ns, total_ns=total_ns,
        ),
    )


async def _ollama_embed_impl(request: Request, *, legacy: bool):
    obj = await _ollama_json(request)
    if obj is None:
        return _ollama_error(400, "invalid JSON body")
    registry: Registry = request.app.state.registry
    requested = _ollama_model(registry, obj.get("model"))
    if not requested:
        return _ollama_error(400, "model is required")
    try:
        cfg = registry.get(requested)
    except UnknownModelError as exc:
        return _ollama_error(
            404,
            f"model '{exc.name}' not found; available: {', '.join(exc.known)}",
        )
    if cfg.role != "embedding":
        return _ollama_error(
            400, f"model '{requested}' is not an embedding model"
        )
    embedding_manager: Optional[EmbeddingManager] = (
        request.app.state.embedding_manager
    )
    if embedding_manager is None:
        return _ollama_error(503, "no embedding model is configured")
    inputs = _ollama_embedding_input(obj, legacy=legacy)
    if inputs is None:
        return _ollama_error(
            400, "input must be a string or an array of strings"
        )
    started = time.perf_counter()
    load_ns = 0
    if not embedding_manager.is_running:
        load_started = time.perf_counter()
        try:
            running = await embedding_manager.ensure_running()
        except EmbeddingLoadError as exc:
            return _ollama_error(
                503,
                f"failed to load embedding model "
                f"'{embedding_manager.name}': {exc}",
            )
        if not running:
            return _ollama_error(503, "embedding server is not running")
        load_ns = int((time.perf_counter() - load_started) * 1e9)
    body = {"model": embedding_manager.name, "input": inputs}
    headers = _ollama_headers(request)
    status, data = await proxy_json(
        embedding_manager.config.port,
        embedding_manager.config.host,
        "/v1/embeddings",
        _ollama_body_bytes(body),
        embedding_manager.name,
        headers,
    )
    total_ns = int((time.perf_counter() - started) * 1e9)
    if status != 200:
        return _ollama_upstream_error(status, data)
    payload = _ollama_embedding_payload(
        data, model=embedding_manager.name,
        load_ns=load_ns, total_ns=total_ns,
    )
    if legacy:
        vectors = payload["embeddings"]
        if not vectors:
            return _ollama_error(
                502, "embedding backend returned no embeddings"
            )
        return JSONResponse(status_code=200, content={"embedding": vectors[0]})
    return JSONResponse(status_code=200, content=payload)


@app.post("/api/embed")
async def api_embed(request: Request):
    """Ollama embedding adapter (``embeddings`` array)."""
    return await _ollama_embed_impl(request, legacy=False)


@app.post("/api/embeddings")
async def api_embeddings(request: Request):
    """Legacy Ollama embedding endpoint (single ``embedding`` array)."""
    return await _ollama_embed_impl(request, legacy=True)


# ---------------------------------------------------------------------------
# Ops surface: metrics, events, model preload/unload, admin dashboard
# ---------------------------------------------------------------------------

@app.get("/metrics")
async def get_metrics(request: Request):
    """Prometheus text exposition (unauthenticated, scrape-friendly)."""
    registry: Registry = request.app.state.registry
    metrics.set_gauge("llamaswap_registered_models", float(len(registry.models)))
    degraded = bool(registry.degraded) or any(
        m.status().get("state") == "failed"
        for m in list(request.app.state.audio_managers.values())
        + [request.app.state.image_manager, request.app.state.music_manager,
           request.app.state.video_manager, request.app.state.manager]
    )
    metrics.set_gauge("llamaswap_status", 1.0 if degraded else 0.0)
    return Response(
        metrics.render(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/v1/events")
async def events_stream(request: Request):
    """Server-sent events: model_loaded / model_unloaded / swap / load_failed."""
    async def gen():
        q = bus.subscribe()
        try:
            yield "retry: 2000\n\n"
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            bus.unsubscribe(q)
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/v1/models/{model}/load")
async def load_model(model: str, request: Request):
    """Preload/warm a model in the background (admin)."""
    registry: Registry = request.app.state.registry
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        status, body = _error(
            404, f"model not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=body)
    try:
        if cfg.role == "llm":
            await request.app.state.manager.ensure_model(model, registry)
        elif cfg.role == "embedding":
            emb: Optional[EmbeddingManager] = request.app.state.embedding_manager
            if emb is None or emb.name != model:
                status, body = _error(
                    400, f"model '{model}' is not the configured embedding server"
                )
                return JSONResponse(status_code=status, content=body)
            if not await emb.ensure_running():
                status, body = _error(
                    503, f"embedding server '{model}' failed to start",
                    "server_error",
                )
                return JSONResponse(status_code=status, content=body)
        elif cfg.role in ("tts", "asr"):
            await request.app.state.audio_managers[cfg.role].ensure_model(
                model, registry
            )
        elif cfg.role == "image":
            await request.app.state.image_manager.ensure_model(model, registry)
        elif cfg.role == "music":
            await request.app.state.music_manager.ensure_model(model, registry)
        elif cfg.role == "video":
            await request.app.state.video_manager.ensure_model(model, registry)
    except (ModelLoadError, RoleServerLoadError) as exc:
        status, body = _error(
            503, f"failed to load model '{model}': {exc}", "server_error"
        )
        return JSONResponse(status_code=status, content=body)
    return _health_snapshot(request)


@app.post("/v1/models/{model}/unload")
async def unload_model(model: str, request: Request):
    """Unload the model currently resident for this model's role (admin)."""
    registry: Registry = request.app.state.registry
    try:
        cfg = registry.get(model)
    except UnknownModelError as exc:
        status, body = _error(
            404, f"model not found; available: {', '.join(exc.known)}"
        )
        return JSONResponse(status_code=status, content=body)
    if cfg.role == "llm":
        await request.app.state.manager.unload()
    elif cfg.role == "embedding":
        emb: Optional[EmbeddingManager] = request.app.state.embedding_manager
        if emb is not None and emb.name == model:
            await emb.stop()
        else:
            status, body = _error(
                400, f"model '{model}' is not the configured embedding server"
            )
            return JSONResponse(status_code=status, content=body)
    elif cfg.role in ("tts", "asr"):
        await request.app.state.audio_managers[cfg.role].unload()
    elif cfg.role == "image":
        await request.app.state.image_manager.unload()
    elif cfg.role == "music":
        await request.app.state.music_manager.unload()
    elif cfg.role == "video":
        await request.app.state.video_manager.unload()
    return _health_snapshot(request)


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llamaswap</title>
<style>
:root { color-scheme: dark; }
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
       background: #101418; color: #e6edf3; margin: 0; padding: 24px; }
h1 { font-size: 20px; margin: 0 0 4px; }
.sub { color: #8b949e; font-size: 13px; margin-bottom: 20px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }
.card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px 16px; }
.card h2 { font-size: 14px; margin: 0 0 8px; text-transform: uppercase; letter-spacing: .06em; color: #8b949e; }
.row { display: flex; justify-content: space-between; font-size: 13px; padding: 3px 0; }
.badge { padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.ready { background: #11351f; color: #3fb950; }
.loading { background: #2e2a0f; color: #d29922; }
.stopped { background: #21262d; color: #8b949e; }
.failed { background: #4d1d24; color: #f85149; }
input { background: #0d1117; color: #e6edf3; border: 1px solid #30363d;
        border-radius: 6px; padding: 6px 8px; font-size: 13px; margin-bottom: 12px; width: 260px; }
button { background: #238636; border: 0; color: #fff; border-radius: 6px; padding: 6px 10px;
         font-size: 12px; cursor: pointer; margin-right: 6px; }
button.off { background: #21262d; color: #c9d1d9; }
a { color: #79c0ff; }
#log { font: 12px/1.5 ui-monospace, monospace; color: #8b949e; white-space: pre-wrap; }
</style>
</head>
<body>
<h1>llamaswap</h1>
<div class="sub">OpenAI-compatible model proxy · <a href="/health">/health</a> · <a href="/metrics">/metrics</a> · <a href="/docs">/docs</a> · <a href="/v1/events">/v1/events</a></div>
<input id="key" type="password" placeholder="admin/api key (if enabled)" />
<div class="grid" id="grid"></div>
<pre id="log"></pre>
<script>
const $ = (id) => document.getElementById(id);
function badge(state) { return '<span class="badge ' + (state||'stopped') + '">' + (state||'stopped') + '</span>'; }
async function refresh() {
  const key = $('key').value;
  const hdr = key ? { 'X-Api-Key': key, 'X-Admin-Key': key } : {};
  let health;
  try { health = await (await fetch('/health')).json(); } catch (e) { $('grid').innerHTML = 'unreachable'; return; }
  const snap = {
    'chat LLM': health.current_model,
    'embedding': health.embedding,
    'TTS': health.audio && health.audio.tts,
    'ASR': health.audio && health.audio.asr,
    'image': health.image,
  };
  let html = '';
  for (const [label, st] of Object.entries(snap)) {
    if (!st) continue;
    const state = st.state || 'stopped';
    html += '<div class="card"><h2>' + label + '</h2>' +
      '<div class="row"><span>state</span>' + badge(state) + '</div>' +
      '<div class="row"><span>model</span><span>' + (st.model || '—') + '</span></div>' +
      (st.port ? '<div class="row"><span>port</span><span>' + st.port + '</span></div>' : '') +
      (st.idle_seconds != null ? '<div class="row"><span>idle</span><span>' + st.idle_seconds + 's</span></div>' : '') +
      (st.detail ? '<div class="row"><span>detail</span><span>' + st.detail + '</span></div>' : '') +
      '</div>';
  }
  $('grid').innerHTML = html;
  try {
    const models = await (await fetch('/v1/models', { headers: hdr })).json();
    let rows = '<div class="card"><h2>models</h2>';
    for (const m of (models.data || [])) {
      rows += '<div class="row"><span>' + m.id + ' <i style="color:#6e7681">(' + m.role + ')</i></span>' +
        '<span>' + badge(m.state) + ' ' +
        '<button onclick="act(\'' + m.id + '\', \'load\')">load</button>' +
        '<button class="off" onclick="act(\'' + m.id + '\', \'unload\')">unload</button></span></div>';
    }
    rows += '</div>';
    $('grid').insertAdjacentHTML('beforeend', rows);
  } catch (e) { $('log').textContent = 'set the API/admin key above to manage models.'; }
}
async function act(model, op) {
  const key = $('key').value;
  const hdr = key ? { 'X-Api-Key': key, 'X-Admin-Key': key } : {};
  try {
    await fetch('/v1/models/' + model + '/' + op, { method: 'POST', headers: hdr });
  } catch (e) {}
  refresh();
}
refresh(); setInterval(refresh, 3000);
</script>
</body>
</html>"""


# The built dashboard page (dashboard/dist/index.html, one self-contained document) is served
# from disk when the repo carries it; a runtime without the build falls back to the inline page.
_DASHBOARD_BUILT_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "dist" / "index.html"
_DASHBOARD_BUILT: Optional[str] = None
if _DASHBOARD_BUILT_PATH.is_file():
    _DASHBOARD_BUILT = _DASHBOARD_BUILT_PATH.read_text(encoding="utf-8")


@app.get("/")
async def dashboard(request: Request):
    """Admin dashboard (the built page from dashboard/ when present, else the inline one)."""
    if _DASHBOARD_BUILT is not None:
        return Response(
            _DASHBOARD_BUILT,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )
    return Response(
        _DASHBOARD_HTML,
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.exception_handler(UnknownModelError)
async def unknown_model_handler(request: Request, exc: UnknownModelError):
    status, payload = _error(
        404, f"model '{exc.name}' not found; available: {', '.join(exc.known)}"
    )
    return JSONResponse(status_code=status, content=payload)


@app.exception_handler(ModelLoadError)
async def model_load_handler(request: Request, exc: ModelLoadError):
    status, payload = _error(503, str(exc), "server_error")
    return JSONResponse(status_code=status, content=payload)


@app.exception_handler(RoleServerLoadError)
async def role_server_load_handler(request: Request, exc: RoleServerLoadError):
    status, payload = _error(503, str(exc), "server_error")
    return JSONResponse(status_code=status, content=payload)


# ---------------------------------------------------------------------------
# Gateway middleware (auth + backpressure + request metrics)
# ---------------------------------------------------------------------------

class _GatewayMiddleware:
    """Pure-ASGI wrapper (not Starlette BaseHTTPMiddleware, so SSE and
    streaming responses pass through untouched) that enforces optional API/
    admin key auth, caps concurrent in-flight requests, and counts requests
    for /metrics.
    """

    def __init__(self, app) -> None:
        self.app = app
        self._inflight = 0

    @staticmethod
    def _headers(scope: dict) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in scope.get("headers") or []:
            out.setdefault(k.decode("latin-1").lower(), v.decode("latin-1"))
        return out

    @staticmethod
    def _is_admin(path: str) -> bool:
        return (
            path in ("/v1/reset", "/v1/registry/reload")
            or path.startswith("/admin/settings")
            or (path.startswith("/v1/models/")
                and (path.endswith("/load") or path.endswith("/unload")))
        )

    @staticmethod
    def _provided_key(headers: dict[str, str]) -> str:
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return (
            headers.get("x-api-key")
            or headers.get("x-admin-key")
            or ""
        ).strip()

    def _authorized(self, settings, path: str, headers: dict[str, str]) -> bool:
        if self._is_admin(path):
            required = settings.admin_key or settings.api_key
        else:
            required = settings.api_key
        if not required:
            return True
        provided = self._provided_key(headers)
        return bool(provided) and hmac.compare_digest(provided, required)

    async def _json(self, send, status: int, payload: dict) -> None:
        body = json.dumps(payload, default=str).encode()
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = get_settings()
        method = scope.get("method", "GET")
        path = scope.get("path", "/")
        headers = self._headers(scope)
        status_holder = {"status": 200}

        # Auth (health + metrics stay open for scrapers/probes).
        if path not in ("/health", "/metrics") \
                and not self._authorized(settings, path, headers):
            status_holder["status"] = 401
            _, body = _error(
                401, "unauthorized: missing or invalid API key",
                "authentication_error",
            )
            await self._json(send, 401, body)
            metrics.inc_request(method, path, 401)
            return

        # Backpressure: reject fast when over the concurrency cap.
        limited = False
        if settings.max_concurrency > 0:
            if self._inflight >= settings.max_concurrency:
                limited = True
            else:
                self._inflight += 1
        if limited:
            status_holder["status"] = 429
            _, body = _error(
                429,
                "too many concurrent requests; retry shortly",
                "rate_limit_error",
            )
            await self._json(send, 429, body)
            metrics.inc_request(method, path, 429)
            return

        async def send_wrapper(message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message.get("status", 200)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            if settings.max_concurrency > 0 and not limited:
                self._inflight -= 1
            metrics.inc_request(method, path, status_holder["status"])


# Wrap the ASGI app with the gateway middleware. (Everything above was
# registered on the inner FastAPI app; this wrapper sits in front of it.)
app = _GatewayMiddleware(app)
