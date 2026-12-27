"""Application settings, overridable via env vars prefixed LLAMASWAP_.

A subset of the switches can also be changed while the proxy runs (the
admin dashboard's ``PUT /admin/settings``): values there are kept in
``_runtime_overrides``, layered over the env-derived Settings on every
``get_settings()`` call, and persisted to a JSON file so they survive
restarts without editing the container's environment.
"""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLAMASWAP_", env_file=".env", extra="ignore"
    )

    # Proxy (OpenAI-compatible) listener
    host: str = "0.0.0.0"
    port: int = 11434

    # Model registry
    backend_dir: str = "backend"

    # Process lifecycle
    startup_timeout: float = 600.0
    stop_timeout: float = 30.0
    health_interval: float = 1.0
    # Unload the loaded LLM / audio server after this many seconds with no
    # requests. 0 disables idle unload (default).
    idle_unload_seconds: float = 300
    # When both audio roles (tts AND asr) are loaded, only the smallest
    # chat LLM (smallest weights file) may be served — TTS + ASR + a big
    # LLM may not fit on one GPU. The requested chat model is substituted
    # with the smallest one and the swap happens as usual; set false to
    # disable. GPU-aware: the downgrade fires only when the audio servers
    # share the requested LLM's meta.gpu_group.
    audio_vram_guard: bool = True
    # Inverse guard: while a "big" chat LLM (any LLM other than the
    # smallest by weights-file size) is loaded, TTS/ASR requests are
    # rejected with 409 so audio cannot stack on top of a large model.
    # Set false to allow audio alongside a big LLM. GPU-aware: a big LLM
    # on another meta.gpu_group than the audio model does not block.
    block_audio_on_big_llm: bool = True
    # When a "big" chat LLM (any LLM other than the smallest by
    # weights-file size) is requested, stop the running TTS/ASR servers
    # first to free VRAM (the embedding server stays up). Set false to
    # keep audio loaded instead — then audio_vram_guard may downgrade
    # the request. GPU-aware: only same-gpu_group servers are stopped.
    unload_audio_on_big_llm: bool = True
    # Image-generation VRAM guard. Diffusion models (e.g. FLUX) can use
    # most of the GPU, so by default:
    #   * before loading the image server, stop the chat LLM, TTS/ASR,
    #     and embedding servers first to free the whole GPU
    #   * before serving any chat request, stop the image server
    #   * before serving any TTS/ASR request, stop the image server
    # GPU-aware: every unload hits only servers sharing the incoming
    # model's meta.gpu_group (untagged = conflicts with everything).
    unload_on_image: bool = True
    unload_image_on_llm: bool = True
    unload_image_on_audio: bool = True
    # Music-generation VRAM guard. Music models (e.g. MiniMax Music 3, peak
    # ~10 GiB with the Q4 component mix) need most of the GPU, so by
    # default:
    #   * before loading the music server, stop the chat LLM, TTS/ASR,
    #     and embedding servers first to free the whole GPU
    #   * before serving any chat request, stop the music server
    #   * before serving any TTS/ASR request, stop the music server
    #   * before serving any image request, stop the music server
    #     (and vice versa: an image request stops the music server too)
    # GPU-aware: every unload hits only servers sharing the incoming
    # model's meta.gpu_group (untagged = conflicts with everything).
    unload_on_music: bool = True
    unload_music_on_llm: bool = True
    unload_music_on_audio: bool = True
    unload_image_on_music: bool = True
    # Video-generation VRAM guard. Wan2.2-S2V-14B (GGUF via ComfyUI, peak
    # ~14 GiB with streaming weights) needs most of the GPU, so by
    # default:
    #   * before loading the video server, stop the chat LLM, TTS/ASR,
    #     and embedding servers first to free the whole GPU
    #   * before serving any TTS/ASR request, stop the video server
    #   * before serving any image or music request, stop the video server
    #     (and vice versa: an image/music load evicts the video server too,
    #     gated by LLAMASWAP_UNLOAD_ON_VIDEO — the same cross-role gating
    #     the image route uses for music)
    # RENDER PRIORITY: a loaded video model is NOT evicted by chat LLM
    # requests — small or big (both paths check unload_video_on_llm). A
    # take costs minutes of render and cannot be resumed; a chat LLM
    # reloads in seconds and simply fails with a 503 while the video lane
    # holds the GPU, succeeding on retry after the lane idles out or is
    # unloaded. Set LLAMASWAP_UNLOAD_VIDEO_ON_LLM=true to restore
    # chat-eviction priority.
    # GPU-aware: every unload hits only servers sharing the incoming
    # model's meta.gpu_group (untagged = conflicts with everything).
    unload_on_video: bool = True
    unload_video_on_llm: bool = False
    unload_video_on_audio: bool = True
    unload_image_on_video: bool = True
    # The embedding server (role: embedding, e.g. octen-embedding) is
    # launched automatically at boot and kept running for the lifetime of
    # the proxy (only stopped to free VRAM for an LLM or the image server).
    # Set true to boot it at proxy start instead of on first use — like the
    # chat / TTS / ASR / image endpoints, nothing holds VRAM until a
    # request names it.
    embedding_auto_start: bool = False
    # Where the proxy stages uploaded audio files for backends whose
    # transcription API takes a server-side path (audio.cpp). Must be
    # writable by llamaswap AND readable by the backend process.
    audio_tmp_dir: str = "/tmp/llamaswap-audio"
    # Where the proxy renders per-model config files for chat backends
    # launched from a structured config (strata serve --profile). Must be
    # writable by llamaswap AND readable by the backend process.
    llm_tmp_dir: str = "/tmp/llamaswap-llm"
    log_level: str = "INFO"

    # Per-role idle-unload overrides. None inherits idle_unload_seconds;
    # 0 disables idle unload for that role (chat always uses
    # idle_unload_seconds). Useful because a diffusion server or TTS server
    # wants a much shorter residency than a chat LLM.
    idle_unload_audio_seconds: Optional[float] = None
    idle_unload_image_seconds: Optional[float] = None
    idle_unload_music_seconds: Optional[float] = None
    # A video reload means a ComfyUI boot + re-reading a ~13 GiB GGUF off
    # disk — minutes, not seconds. docker-compose.video.yml (the image's
    # video layer) defaults this to 14400.
    idle_unload_video_seconds: Optional[float] = None

    @field_validator(
        "idle_unload_audio_seconds", "idle_unload_image_seconds",
        "idle_unload_music_seconds", "idle_unload_video_seconds",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value):
        # docker-compose passes ``${VAR:-}`` as an empty string when the
        # variable is unset; treat that the same as "not set" (None).
        if value is None or value == "":
            return None
        return value

    # Optional authentication. When api_key is set, every /v1/* request (and
    # the admin dashboard at /) must present it as
    # ``Authorization: Bearer <key>`` or ``X-Api-Key: <key>``. /health and
    # /metrics stay open for health-checking and scraping.
    api_key: str = ""
    # Admin key gating the destructive/admin endpoints (/v1/reset,
    # /v1/registry/reload, /v1/models/{model}/load|unload). When unset it
    # falls back to api_key; if both are unset those endpoints are open.
    admin_key: str = ""

    # Global request backpressure: maximum concurrently in-flight requests
    # before the proxy answers 429 + Retry-After. 0 disables the limit.
    max_concurrency: int = 0

    # Emit structured JSON logs (one JSON object per line) instead of the
    # default human-readable format.
    log_json: bool = False

    # Tool-call recovery. A backend that parses <tool_call> blocks rejects names
    # the request never declared and leaves them in the answer as text
    # (Strata reports them as ``strata_rejected_tool_calls``); the agent
    # loop then burns a step re-reading files. When exactly one declared
    # name fits, llamaswap re-emits the call. Set false to disable.
    tool_reconcile: bool = True
    # Below this similarity a fuzzy name match is not trusted at all.
    tool_reconcile_min_ratio: float = 0.75

    # Context-window overflow trim. Upstream chat backends refuse a prompt
    # that leaves no room to answer ("... request exceeds the context
    # window: prompt (N tokens) ... in the context (M); requests are
    # never truncated"), so an agent session that grows past n_ctx fails
    # forever. When the error names both counts, llamaswap drops the oldest
    # droppable message turns (never the leading system block or the last
    # message) and retries upstream, so stale history ages out instead of
    # dead-ending the client. Set false to pass the 400 through unchanged.
    context_trim: bool = True
    # Token budget reserved for the completion when trimming. The request's
    # own max_tokens wins when present; this is the fallback. Clamped to
    # >= 256.
    context_trim_margin: int = 1024

    # SQLite file holding the install-lifetime token totals behind
    # llamaswap_tokens_total (GET /metrics). The session-scoped
    # llamaswap_tokens_session_total stays in memory and resets on restart.
    # Empty = the data/ directory next to the checkout (mounted into the
    # container by the compose files, so totals survive recreation).
    tokens_db: str = ""

    # Where the admin dashboard's runtime overrides persist as JSON.
    # Empty = data/runtime-settings.json next to the checkout. Env-only:
    # read once at boot (and by the save path); itself never overridden
    # at runtime.
    overrides_file: str = ""


@lru_cache
def get_settings() -> Settings:
    base = Settings()
    if _runtime_overrides:
        return base.model_copy(update=dict(_runtime_overrides))
    return base


# ---------------------------------------------------------------------------
# Runtime-editable switches (the admin dashboard's PUT /admin/settings)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

# One entry per runtime-editable field, in the order the dashboard lists
# them. ``group`` sections the admin page; the rest feed the row's control.
SETTING_SPECS: list[dict[str, Any]] = [
    # -- VRAM guards: audio --------------------------------------------------
    {"key": "audio_vram_guard", "group": "guards-audio", "type": "bool",
     "label": "Audio VRAM guard",
     "description": "When TTS and ASR are both loaded, chat requests for a larger LLM are served by the smallest one instead."},
    {"key": "block_audio_on_big_llm", "group": "guards-audio", "type": "bool",
     "label": "Block audio on big LLM",
     "description": "While a big chat LLM is loaded, TTS/ASR requests are refused (409) instead of stacking onto its VRAM."},
    {"key": "unload_audio_on_big_llm", "group": "guards-audio", "type": "bool",
     "label": "Unload audio for big LLM",
     "description": "A big chat LLM request first stops the running TTS/ASR servers sharing its GPU."},
    # -- VRAM guards: image --------------------------------------------------
    {"key": "unload_on_image", "group": "guards-image", "type": "bool",
     "label": "Clear GPU for image",
     "description": "Before the image server loads, stop the chat LLM, TTS/ASR and embedding servers sharing its GPU."},
    {"key": "unload_image_on_llm", "group": "guards-image", "type": "bool",
     "label": "Evict image on chat",
     "description": "Chat requests first stop the image server."},
    {"key": "unload_image_on_audio", "group": "guards-image", "type": "bool",
     "label": "Evict image on audio",
     "description": "TTS/ASR requests first stop the image server."},
    {"key": "unload_image_on_music", "group": "guards-image", "type": "bool",
     "label": "Evict image on music",
     "description": "Music requests stop the image server, and image requests stop the music server."},
    # -- VRAM guards: music --------------------------------------------------
    {"key": "unload_on_music", "group": "guards-music", "type": "bool",
     "label": "Clear GPU for music",
     "description": "Before the music server loads, stop the chat LLM, TTS/ASR and embedding servers sharing its GPU."},
    {"key": "unload_music_on_llm", "group": "guards-music", "type": "bool",
     "label": "Evict music on chat",
     "description": "Chat requests first stop the music server."},
    {"key": "unload_music_on_audio", "group": "guards-music", "type": "bool",
     "label": "Evict music on audio",
     "description": "TTS/ASR requests first stop the music server."},
    # -- VRAM guards: video --------------------------------------------------
    {"key": "unload_on_video", "group": "guards-video", "type": "bool",
     "label": "Clear GPU for video",
     "description": "Before the video server loads, stop the chat LLM, TTS/ASR and embedding servers sharing its GPU."},
    {"key": "unload_video_on_llm", "group": "guards-video", "type": "bool",
     "label": "Evict video on chat",
     "description": "Off by default: a minutes-long video render is never evicted by chat — chat fails fast with 503 instead. True restores chat priority."},
    {"key": "unload_video_on_audio", "group": "guards-video", "type": "bool",
     "label": "Evict video on audio",
     "description": "TTS/ASR requests first stop the video server."},
    {"key": "unload_image_on_video", "group": "guards-video", "type": "bool",
     "label": "Evict image on video",
     "description": "Video and image requests stop each other's server."},
    # -- Idle lifecycle ------------------------------------------------------
    {"key": "idle_unload_seconds", "group": "lifecycle", "type": "float",
     "min": 0, "step": 30, "unit": "s",
     "label": "Idle unload — chat",
     "description": "Unload the chat LLM after this many seconds without requests. 0 keeps it loaded."},
    {"key": "idle_unload_audio_seconds", "group": "lifecycle", "type": "float",
     "min": 0, "step": 30, "unit": "s", "nullable": True,
     "label": "Idle unload — audio",
     "description": "Empty inherits the chat value; 0 keeps TTS/ASR loaded."},
    {"key": "idle_unload_image_seconds", "group": "lifecycle", "type": "float",
     "min": 0, "step": 30, "unit": "s", "nullable": True,
     "label": "Idle unload — image",
     "description": "Empty inherits the chat value; 0 keeps the image server loaded."},
    {"key": "idle_unload_music_seconds", "group": "lifecycle", "type": "float",
     "min": 0, "step": 30, "unit": "s", "nullable": True,
     "label": "Idle unload — music",
     "description": "Empty inherits the chat value; 0 keeps the music server loaded."},
    {"key": "idle_unload_video_seconds", "group": "lifecycle", "type": "float",
     "min": 0, "step": 300, "unit": "s", "nullable": True,
     "label": "Idle unload — video",
     "description": "Empty inherits the chat value. Video reloads cost minutes, so deployments often raise this."},
    # -- Request behavior ----------------------------------------------------
    {"key": "embedding_auto_start", "group": "behavior", "type": "bool",
     "label": "Embedding auto-start",
     "description": "After a chat load, bring the embedding server back up on its own. Off: it only boots on an explicit request."},
    {"key": "tool_reconcile", "group": "behavior", "type": "bool",
     "label": "Tool-call reconcile",
     "description": "Re-emit <tool_call> blocks whose name the model misspelled when exactly one declared name fits."},
    {"key": "tool_reconcile_min_ratio", "group": "behavior", "type": "float",
     "min": 0, "max": 1, "step": 0.05,
     "label": "Reconcile match ratio",
     "description": "Below this similarity a fuzzy tool-name match is not trusted at all."},
    {"key": "context_trim", "group": "behavior", "type": "bool",
     "label": "Context-window trim",
     "description": "On an upstream overflow error, drop the oldest droppable turns and retry instead of failing the request."},
    {"key": "context_trim_margin", "group": "behavior", "type": "int",
     "min": 256, "step": 128,
     "label": "Trim completion margin",
     "description": "Tokens reserved for the answer when trimming. The request's own max_tokens wins when present."},
    {"key": "max_concurrency", "group": "behavior", "type": "int",
     "min": 0, "step": 1,
     "label": "Max concurrent requests",
     "description": "Global cap; extra requests get 429 + Retry-After. 0 disables the limit."},
    # -- Logging -------------------------------------------------------------
    {"key": "log_level", "group": "logging", "type": "enum",
     "options": ["DEBUG", "INFO", "WARNING", "ERROR"],
     "label": "Log level",
     "description": "Applies to the proxy's loggers immediately."},
]

RUNTIME_EDITABLE: frozenset[str] = frozenset(s["key"] for s in SETTING_SPECS)
# The overrides file itself comes from the env-only settings field, so
# reading it via a fresh Settings() cannot recurse through the overrides.
OVERRIDES_FILE_ENV = "LLAMASWAP_OVERRIDES_FILE"

# Values applied on top of the env-derived Settings, kept process-wide.
_runtime_overrides: dict[str, Any] = {}


def overrides_path() -> Path:
    """Where runtime overrides persist (default: data/ next to the checkout,
    which the compose files mount, so settings survive recreation)."""
    configured = os.environ.get(OVERRIDES_FILE_ENV, "").strip()
    if not configured:
        configured = Settings().overrides_file
    if not configured:
        return ROOT / "data" / "runtime-settings.json"
    path = Path(configured)
    return path if path.is_absolute() else ROOT / path


def runtime_overrides() -> dict[str, Any]:
    """A copy of the currently applied runtime overrides."""
    return dict(_runtime_overrides)


def coerce_override(key: str, value: Any) -> Any:
    """Validate and coerce one incoming value against its Settings field.

    Raises ValueError for an unknown key, a wrong type, or an out-of-range
    number — the caller maps that to a 400.
    """
    if key not in RUNTIME_EDITABLE:
        raise ValueError(f"'{key}' is not a runtime-editable setting")
    spec = next(s for s in SETTING_SPECS if s["key"] == key)
    field = Settings.model_fields[key]
    ann = field.annotation
    if spec["type"] == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off", ""):
                return False
        raise ValueError(f"{key}: expected true or false, got {value!r}")
    if spec["type"] in ("int", "float"):
        nullable = spec.get("nullable", False)
        if nullable and (value is None or (isinstance(value, str) and not value.strip())):
            return None
        if isinstance(value, bool):
            raise ValueError(f"{key}: expected a number, got {value!r}")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key}: expected a number, got {value!r}") from None
        if spec["type"] == "int":
            if num != int(num):
                raise ValueError(f"{key}: expected an integer, got {value!r}")
            num = int(num)
        low, high = spec.get("min"), spec.get("max")
        if low is not None and num < low:
            raise ValueError(f"{key}: must be >= {low}")
        if high is not None and num > high:
            raise ValueError(f"{key}: must be <= {high}")
        return num
    if spec["type"] == "enum":
        text = str(value).strip().upper()
        if text not in spec["options"]:
            raise ValueError(f"{key}: expected one of {', '.join(spec['options'])}")
        return text
    # Plain string fields.
    if not isinstance(value, str):
        raise ValueError(f"{key}: expected a string, got {value!r}")
    return value


def set_runtime_overrides(values: dict[str, Any]) -> None:
    """Replace the override layer and invalidate the cached Settings."""
    bad = set(values) - RUNTIME_EDITABLE
    if bad:
        raise ValueError(f"not runtime-editable: {', '.join(sorted(bad))}")
    _runtime_overrides.clear()
    _runtime_overrides.update(values)
    get_settings.cache_clear()


def load_runtime_overrides() -> int:
    """Load persisted overrides at boot; values that no longer validate are
    skipped (the file may predate a rename). Returns how many applied."""
    path = overrides_path()
    if not path.is_file():
        return 0
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logging.getLogger("llamaswap.config").warning(
            "ignoring unreadable runtime overrides %s: %s", path, exc)
        return 0
    applied: dict[str, Any] = {}
    for key, value in (stored.get("overrides") if isinstance(stored, dict) else stored).items() \
            if isinstance(stored, dict) else []:
        try:
            applied[key] = coerce_override(key, value)
        except ValueError as exc:
            logging.getLogger("llamaswap.config").warning(
                "skipping runtime override %s: %s", key, exc)
    set_runtime_overrides(applied)
    return len(applied)


def persist_runtime_overrides() -> Path:
    """Write the override layer as JSON (atomically) and return the path."""
    path = overrides_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"overrides": _runtime_overrides}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
    return path


def env_baseline() -> Settings:
    """Settings as the environment alone defines them (no runtime layer)."""
    return Settings()
