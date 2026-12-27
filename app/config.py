"""Application settings, overridable via env vars prefixed LLAMASWAP_."""

from functools import lru_cache
from typing import Optional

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
