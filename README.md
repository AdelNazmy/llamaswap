# LlamaSwap

An OpenAI-compatible proxy in front of `llama-server` (llama.cpp) with a
YAML-driven model registry. Point any OpenAI client at it and switch chat
models per request — the backend chat `llama-server` is stopped and
relaunched transparently with the launch command of the requested model.

A dedicated embedding `llama-server` runs persistently on its own port, so
`/v1/embeddings` does not disturb the currently loaded chat model.

The OpenAI **audio API** is served by per-role TTS/ASR servers
(`/v1/audio/speech`, `/v1/audio/transcriptions`) that can be switched
between backends per request — e.g. audio.cpp's Qwen3-ASR vs
whisper.cpp's whisper-server — without touching the loaded chat LLM.

**Image generation** (`/v1/images/generations`, `/v1/images/edits`) is
served by an on-demand diffusion server (stable-diffusion.cpp's `sd-server`)
with switchable backends (FLUX.1-schnell, Qwen-Image 2.1). **Music
generation** (MiniMax Music 3) is served by `/v1/audio/music`, a small JSON
dialect translated to audio.cpp's generic generation endpoint (caption +
lyrics in, WAV song out). **Video generation** (Wan2.2-S2V-14B GGUF via
ComfyUI) is served by `/v1/video/generations`, another small JSON dialect
(a first-frame image + driving speech/song audio in, lip-synced 16 fps mp4
out) — see "Video generation in Docker" below.

**The embedding server is on-demand by default** (set
`LLAMASWAP_EMBEDDING_AUTO_START=true` to boot it at startup and keep it
persistent). The chat LLM and every TTS/ASR server are on-demand: nothing
boots until a request names them, and each is stopped again after
`LLAMASWAP_IDLE_UNLOAD_SECONDS` (default 300 s) with no requests — the
same idle-unload policy everywhere.

A three-part VRAM policy keeps the GPU from being oversubscribed:
requesting a "big" chat LLM (any model larger than the smallest) unloads
the running TTS/ASR/music servers first — the embedding server stays up — so
the big model fits; while both TTS and ASR are loaded, chat is served by the
smallest LLM; and while a big chat LLM is loaded, audio requests are
rejected with `409` (see `LLAMASWAP_UNLOAD_AUDIO_ON_BIG_LLM`,
`LLAMASWAP_AUDIO_VRAM_GUARD`, `LLAMASWAP_BLOCK_AUDIO_ON_BIG_LLM`). Heavier
still: the image, music, and video servers evict everyone, and yield to
every other workload in turn.

## The dashboard at a glance

The proxy serves its own browser dashboard at `/` — no extra service, it
talks to the same origin as the API.

![llamaswap dashboard — overview](docs/images/dashboard-overview.png)
**Overview** — KPI tiles (role servers ready, requests/s, tokens/s, VRAM
budget, proxy health), request and token charts over a selectable window,
a card per role showing what its manager holds right now, and the models
table with load/unload actions plus per-model Prefill/Decode t/s columns.

![llamaswap dashboard — Admin page](docs/images/dashboard-admin.png)
**Admin** (`#/admin`) — the proxy's switches as grouped cards (idle
lifecycle, audio guards, behavior, logging) with per-control save state and
env-baseline defaults, a registry-reload button, and a two-step "Reset to
env defaults". Changes apply to the running process without a redeploy
(see "Runtime settings" below).

## How it works

```text
OpenAI client (port 11434)
        │  /v1/chat/completions, /v1/embeddings,
        │  /v1/audio/speech(+ /stream), /v1/audio/transcriptions(+ /stream),
        │  /v1/audio/music, /v1/images/generations, /v1/images/edits, /v1/models,
        │  /v1/video/generations,
        │  /v1/responses, /v1/messages, /v1/rerank,
        │  /completion, /tokenize, /detokenize, /apply-template, /infill,
        │  /props, /slots[/{id}], /lora-adapters (llama.cpp native)
        ▼
llamaswap (FastAPI)
  • model registry        ← backend/*.yaml
  • LLM process manager   ← start / stop / swap chat llama-server (on-demand)
  • embedding manager     ← persistent embedding llama-server
  • audio managers        ← on-demand per-role TTS/ASR servers (t+r)
  • image manager         ← on-demand per-role image server
  • music manager         ← on-demand per-role music server
  • video manager         ← on-demand per-role video server
        │  HTTP (streaming pass-through / binary pass-through)
        ├── llama-server chat   (127.0.0.1:8101, on-demand + idle unload)
        ├── llama-server embed (127.0.0.1:8102, persistent)
        ├── audiocpp_server TTS (127.0.0.1:8103+, on-demand, swappable)
        ├── audiocpp_server ASR (127.0.0.1:8104+, on-demand, swappable)
        ├── whisper-server ASR  (127.0.0.1:8105, on-demand, swappable)
        ├── sd-server image     (127.0.0.1:8109, on-demand, swappable)
        ├── audiocpp_server music (127.0.0.1:8110, on-demand, swappable)
        └── wan_s2v_server video (127.0.0.1:8115, on-demand — ComfyUI child,
                                 R9700 ROCm)
```

## The flow, simplified

![llamaswapv2.2 — five tenants incl. music](docs/images/llamaswap-v22-simplified.png)
Read it left to right:

1. **One door, one dialect.** Any OpenAI client talks to `:11434/v1` — chat,
   embeddings, audio, images, models — nothing else changes.
2. **CHAT** = single `llama-server`. A request for a *different* model stops
   the running one, boots the new one from its YAML, waits for `/health`,
   then serves. A 13 GB model never needs to fit twice.
3. **EMBED** = its own persistent process on its own port, so embeddings
   never disturb — and are never evicted by — the loaded chat model.
4. **AUDIO** = per-role TTS and ASR servers that boot on first use and swap
   backends per request (Qwen3-ASR ↔ whisper.cpp; OuteTTS ↔ Supertonic ↔
   Qwen3-TTS voice clone). Ollama has none of this natively.
5. **IMAGE** = one on-demand diffusion server (stable-diffusion.cpp's
   `sd-server`) behind `/v1/images/generations` and `/v1/images/edits`. It
   swaps image models per request (FLUX.1-schnell ↔ Qwen-Image 2.1) and
   idle-unloads like everything else.
6. **MUSIC** = one on-demand music-generation server (audio.cpp's
   `minimax_music3` family) behind `/v1/audio/music` — structured caption +
   lyrics in, full-song WAV out.
7. **VIDEO** = one on-demand video-generation server (Wan2.2-S2V-14B GGUF
   via ComfyUI, `backend/wan_s2v_server.py`) behind
   `/v1/video/generations` — a first frame + driving audio in, lip-synced
   16 fps mp4 out. Baked into the image's video layer (ROCm torch — the
   lane runs on the R9700; the CUDA video role on the 4070 Ti was retired
   2026-12-25) — see "Video generation in Docker".
8. **VRAM guard** — a set of deterministic rules (below) instead of hoping
   the GPU evicts the right thing.

### The VRAM guard — complete behavior

**One invariant drives everything, Heaviness decides who loses.**
The video
server (Wan2.2-S2V-14B ≈ 14 GiB peak with ComfyUI's streaming weights) is
the heaviest tenant — it evicts whoever is resident when *it* loads, and it
is evicted by every *other* request. The image
server (FLUX ≈ 12 GB) sits just below it, then the
music server (MiniMax Music 3 ≈ 10 GiB peak) with the same whole-GPU
behavior in both directions. A
"big" chat LLM (anything larger than the smallest weights file, ≈ 7–13 GB)
evicts audio but is never evicted *by* audio — audio is simply refused
(`409`) while a big LLM holds the GPU. The embedding server (≈ 0.7 GB) is
the most persistent: it survives chat/audio swaps and only yields to the
image, music, or video servers (or a failed big-LLM load).

**Every eviction above is GPU-affinity aware.** Each backend declares the
physical card(s) it places VRAM on with `meta.gpu_group` in its YAML
(`gpu_group: r9700`, `gpu_group: 4070ti`, or a list for backends that span
cards — FLUX puts its text encoder on a second GPU via `te=vulkan1`). A
guard only stops a resident whose groups intersect the incoming model's:
music loading on the 4070 Ti leaves a chat LLM pinned to the R9700 alone.
A backend with **no** `meta.gpu_group` counts as an unknown GPU and
conflicts with everything — the old, GPU-blind behavior — so untagged
deployments keep today's semantics and only explicitly disjoint tags ever
coexist. Labels are free-form per-deployment names (never device indices:
CUDA 0 and Vulkan 2 may be the same card).

#### The six residents

| Tenant    | Manager                   | Lifetime                                                                      |
| --------- | ------------------------- | ----------------------------------------------------------------------------- |
| Embedding | `EmbeddingManager`      | on-demand by default; persistent when `LLAMASWAP_EMBEDDING_AUTO_START=true` |
| Chat LLM  | `ProcessManager`        | on-demand, one at a time, idle-unloaded                                       |
| TTS / ASR | `RoleServerManager` ×2 | on-demand per role, idle-unloaded                                             |
| Image     | `RoleServerManager` ×1 | on-demand, idle-unloaded                                                      |
| Music     | `RoleServerManager` ×1 | on-demand, idle-unloaded                                                      |
| Video     | `RoleServerManager` ×1 | on-demand, idle-unloaded (`LLAMASWAP_IDLE_UNLOAD_VIDEO_SECONDS` — a reload reboots ComfyUI + re-reads a ~13 GiB GGUF; the video overlay defaults it to 14400) |

`LLAMASWAP_IDLE_UNLOAD_SECONDS` (default **300**) is the baseline: except
embedding, every loaded server is shut down after that many seconds with no
requests (`0` disables idle unload). A model can override the window for
itself with `meta.idle_unload_seconds` in its YAML — `0` keeps that model
resident until something else needs the VRAM, and a longer window (e.g.
14400) protects backends whose load is expensive (the 176.9B Strata pack
reloads in ~2.5 min of disk thrash, so it stays resident for 4 h instead
of being evicted on the 300 s default).

#### Rules by request type

Every "stop/unload" step below applies only to residents that share the
incoming model's `meta.gpu_group` (see above) — cross-GPU residents are
left running, and untagged residents are treated as same-GPU.

**Chat** (`/v1/chat/completions`, `/v1/completions`) — in order:

1. Big LLM requested → stop TTS/ASR/music/video first (embedding stays up).
   `unload_audio_on_big_llm` + `unload_on_music` + `unload_on_video`
   (all true)
2. Always unload the image server first (no-op if not loaded).
   `unload_image_on_llm` (true)
3. Always unload the music server first (no-op if not loaded).
   `unload_music_on_llm` (true)
4. Always unload the video server first (no-op if not loaded).
   `unload_video_on_llm` (true)
5. If TTS *and* ASR are both still resident → serve the smallest LLM
   instead of the requested one. `audio_vram_guard` (true)
6. Load the requested (or substituted) LLM. On load failure while embedding
   is running: stop embedding, retry once, then best-effort relaunch
   embedding in the background.

**Note:** the `audio_vram_guard` downgrade only fires when audio was *not*
evicted — i.e. `unload_audio_on_big_llm=false` keeps audio resident, or the
smallest LLM was requested while both audio roles hold VRAM. With the
defaults, a big LLM evicts audio at step 1 and is never downgraded.

**Audio** (`/v1/audio/speech`, `/v1/audio/transcriptions`,
`/v1/audio/translations`) — in order:

1. Reject `409` if a big LLM is loaded or mid-load.
   `block_audio_on_big_llm` (true)
2. Unload the image server first (no-op if not loaded).
   `unload_image_on_audio` (true)
3. Unload the music server first (no-op if not loaded).
   `unload_music_on_audio` (true)
4. Unload the video server first (no-op if not loaded).
   `unload_video_on_audio` (true)
5. Load/swap the requested audio role.

This is the only path that returns `409` — and only against a big chat LLM,
never against the image, music, or video servers.

**Image** (`/v1/images/generations`, `/v1/images/edits`):

1. Stop chat LLM + TTS/ASR + embedding — free the whole GPU.
   `unload_on_image` (true)
2. Stop the music server too.
   `unload_on_music` (true)
3. Stop the video server too.
   `unload_on_video` (true)
4. Load/swap the image server.

**Music** (`/v1/audio/music`):

1. Stop chat LLM + TTS/ASR + embedding — free the whole GPU.
   `unload_on_music` (true)
2. Stop the image server first as well.
   `unload_image_on_music` (true)
3. Stop the video server first as well.
   `unload_on_video` (true)
4. Load/swap the music server.

**Video** (`/v1/video/generations`):

1. Stop chat LLM + TTS/ASR + embedding — free the whole GPU.
   `unload_on_video` (true)
2. Stop the image server first as well.
   `unload_image_on_video` (true)
3. Stop the music server first as well.
   `unload_on_music` (true)
4. Load/swap the video server, then generate (minutes per take — the
   proxy's upstream timeout for this route is 3900 s, not the 600 s
   default).

**Embedding** (`/v1/embeddings`): served directly by the dedicated server,
never disturbs anything; if it was evicted it self-heals via
`ensure_running()`.

#### The fourteen toggles

| Setting                     | Default  | Meaning                                                                   |
| --------------------------- | -------- | ------------------------------------------------------------------------- |
| `unload_audio_on_big_llm` | `true` | big LLM request → evict TTS/ASR first                                    |
| `audio_vram_guard`        | `true` | TTS + ASR both loaded → serve smallest LLM only                          |
| `block_audio_on_big_llm`  | `true` | big LLM loaded → audio gets `409`                                      |
| `unload_on_image`         | `true` | image load → evict chat + audio + embedding                              |
| `unload_image_on_llm`     | `true` | chat request → evict image                                               |
| `unload_image_on_audio`   | `true` | audio request → evict image                                              |
| `unload_on_music`         | `true` | music load → evict chat + audio + embedding; also evicted by image and video loads |
| `unload_music_on_llm`     | `true` | chat request → evict music                                               |
| `unload_music_on_audio`   | `true` | audio request → evict music                                              |
| `unload_image_on_music`   | `true` | music request → evict image                                              |
| `unload_on_video`         | `true` | video load → evict chat + audio + embedding; also evicted by image and music loads |
| `unload_video_on_llm`     | `true` | chat request → evict video                                               |
| `unload_video_on_audio`   | `true` | audio request → evict video                                              |
| `unload_image_on_video`   | `true` | video request → evict image                                              |

All evictions are scoped to residents sharing the incoming model's
`meta.gpu_group`; untagged models conflict with everything (see above).

#### Embedding server — the special case

The embedding server boots with the proxy and is **never** idle-unloaded. It
is evicted in exactly four cases — an image, music, or video request frees
the whole GPU, and a big-LLM load fails and needs the VRAM for a retry — and it
self-heals on the next `/v1/embeddings` request (directly) or the next chat
request (background relaunch).

#### Worked examples

- **FLUX after chat:** a resident ~13 GB chat LLM is stopped, plus embedding;
  FLUX q8 (~12 GB) loads with its text encoders on CPU.
- **Chat right after FLUX:** the FLUX server is unloaded, the LLM loads, and
  embedding restarts in the background.
- **TTS right after FLUX:** the FLUX server is unloaded, then TTS boots — no
  `409`.
- **Both audio roles loaded, then a big LLM:** default = audio evicted, the
  big LLM loads. With `unload_audio_on_big_llm=false`, the request is instead
  downgraded to the smallest LLM.
- **Big LLM loaded, then audio:** audio is refused with `409`. With
  `block_audio_on_big_llm=false`, audio is allowed to stack and risks OOM.
- **Music after chat:** the chat LLM, TTS/ASR, embedding, and image servers
  are all stopped; MiniMax Music 3 loads with the whole GPU and generates
  the song. The next chat/image/audio request unloads it again.
- **Video after chat:** the chat LLM, TTS/ASR, embedding, image, and music
  servers are all stopped; Wan2.2-S2V loads with the whole GPU and renders
  the take (minutes). The next chat/image/audio/music request unloads it —
  otherwise it stays resident for the video overlay's 4-hour idle window.
- **Music after chat, two GPUs:** the chat LLM lives on the R9700
  (`gpu_group: r9700`) while music targets the 4070 Ti
  (`gpu_group: 4070ti`) — the chat LLM **stays resident** and only the
  same-card tenants (TTS/ASR/image/embedding) are stopped for MiniMax
  Music 3. A FLUX request still stops the chat LLM, because FLUX spans
  both cards (`gpu_group: [4070ti, r9700]` for its `te=vulkan1` text
  encoder).

No OOM roulette, no hidden GPU-driver eviction: every resident backend is
either supported by an explicit rule, evicted by an explicit rule, or
refused with `409`.

## The flow detailed

- **One chat LLM at a time.** A 13 GB model does not fit twice on a 16 GB
  GPU, so when a request names a different chat model than the one currently
  loaded, the proxy gracefully stops the running chat `llama-server`, spawns
  a new one from that model's YAML config, and waits for its `/health`
  endpoint before forwarding the request.
- **Persistent embeddings.** If the registry contains a model with
  `role: embedding`, llamaswap launches it at startup and keeps it running
  for the lifetime of the proxy. `/v1/embeddings` goes directly to that
  server, leaving the loaded chat model untouched.
- **Resource fallback.** If a chat model fails to load while the embedding
  server is running, llamaswap stops the embedding server, retries the chat
  load once, and then best-effort relaunches embeddings in the background.
- **VRAM policy (unload on big request).** When a request names a "big"
  chat LLM (any model other than the smallest by weights-file size),
  llamaswap stops the running TTS/ASR servers first to free VRAM — the
  embedding server stays up — then loads the big model. Controlled by
  `LLAMASWAP_UNLOAD_AUDIO_ON_BIG_LLM` (default true).
- **VRAM guard (chat direction).** While tts AND asr servers are both
  loaded, only the smallest chat LLM (smallest weights file on disk) is
  served — a request for a bigger chat model transparently loads the
  smallest one instead. (By default the unload rule above frees the audio
  first, so this downgrade mainly applies when
  `LLAMASWAP_UNLOAD_AUDIO_ON_BIG_LLM=false`.) Controlled by
  `LLAMASWAP_AUDIO_VRAM_GUARD` (default true).
- **VRAM guard (audio direction).** While a "big" chat LLM (any model
  other than the smallest by weights-file size) is loaded — or mid-load —
  `/v1/audio/*` requests are rejected with `409` so TTS/ASR cannot stack
  on top of a large model. Audio works again once the big LLM idle-unloads
  or the smallest model is served. Controlled by
  `LLAMASWAP_BLOCK_AUDIO_ON_BIG_LLM` (default true).
- **VRAM guard (image direction).** Image generation is the heaviest
  tenant: a `/v1/images/*` request stops the chat LLM, TTS/ASR, and
  embedding servers first to free the whole GPU; and any chat or TTS/ASR
  request stops the image server instead of stacking on it. Controlled by
  `LLAMASWAP_UNLOAD_ON_IMAGE`, `LLAMASWAP_UNLOAD_IMAGE_ON_LLM`, and
  `LLAMASWAP_UNLOAD_IMAGE_ON_AUDIO` (all default true).
- **VRAM guard (music direction).** Music generation (MiniMax Music 3,
  ≈ 10 GiB peak with the Q4 component mix) gets the same whole-GPU
  treatment as image: a `/v1/audio/music` request stops chat, TTS/ASR,
  embedding, and the image server first; the next chat/audio/image request
  stops the music server in turn. Controlled by `LLAMASWAP_UNLOAD_ON_MUSIC`,
  `LLAMASWAP_UNLOAD_MUSIC_ON_LLM`, `LLAMASWAP_UNLOAD_MUSIC_ON_AUDIO`, and
  `LLAMASWAP_UNLOAD_IMAGE_ON_MUSIC` (all default true).
- **VRAM guard (video direction).** Video generation (Wan2.2-S2V-14B,
  ≈ 14 GiB peak with ComfyUI's streaming weights) is the heaviest tenant of
  all: a `/v1/video/generations` request stops chat, TTS/ASR, embedding,
  image, and music servers first; the next chat/audio/image/music request
  stops the video server in turn. Controlled by `LLAMASWAP_UNLOAD_ON_VIDEO`,
  `LLAMASWAP_UNLOAD_VIDEO_ON_LLM`, `LLAMASWAP_UNLOAD_VIDEO_ON_AUDIO`, and
  `LLAMASWAP_UNLOAD_IMAGE_ON_VIDEO` (all default true).
- **Streaming TTS/ASR.** Backends configured with audio.cpp's
  `mode: streaming` answer OpenAI-shaped SSE surfaces: `/v1/audio/speech/stream`
  (audio chunks `speech.audio.delta` → `speech.audio.done`) and
  `/v1/audio/transcriptions/stream` (transcription deltas). llamaswap
  relays both unbuffered; offline backends are refused with a clear error
  instead of degrading silently.
- **Registry.** Every file in `backend/` is one model: the exact
  binary + arguments + env + port. Add a file, reload, done. Works for any
  OpenAI-compatible backend, not just llama-server.
- **OpenAI compatible.** llama-server already speaks the OpenAI protocol; the
  proxy passes it through (SSE streams included) and rewrites response
  `model` fields to the model named in the request.
- **TTS / ASR with a switch.** A `role: tts` or `role: asr` model is
  on-demand: the first request of a role boots its server, a request
  naming a different audio model of the same role stops the running server
  and launches the requested one, and after `idle_unload_seconds` with no
  requests it is stopped again — e.g. `/v1/audio/transcriptions` with
  `model: "whisper-asr"` loads whisper.cpp, with `model: "qwen3-asr"`
  loads audio.cpp. Both appear in `/v1/models`; whichever is requested
  gets loaded.
- **Backend dialect translation.** whisper.cpp's whisper-server speaks the
  OpenAI multipart upload natively (`request_format: multipart`);
  audio.cpp's transcription endpoint takes a server-side file path
  (`request_format: json_path`), so llamaswap saves the uploaded audio and
  rewrites the request. Clients always talk plain OpenAI.

### Request flow

![llamaswap request flow](docs/images/llamaswap-request-flow.png)

## Layout

```text
llamaswap/
├── backend/                  # model registry — one YAML per model
│   ├── octen-embedding.yaml  # persistent embedding server
│   ├── qwen3.8-27b.yaml      # chat LLMs
│   ├── outetts-tts.yaml      # TTS: OuteTTS via audio.cpp (role: tts)
│   ├── qwen3-tts.yaml        # TTS: Qwen3-TTS 12Hz 0.6B (voice clone) via audio.cpp
│   ├── supertonic-3.yaml     # TTS: Supertonic 3 (preset voices) via audio.cpp
│   ├── qwen3-asr.yaml        # ASR: Qwen3-ASR via audio.cpp (role: asr)
│   ├── nemotron-asr.yaml     # ASR: Nemotron 3.5 ASR Streaming via audio.cpp
│   ├── whisper-asr.yaml      # ASR: Whisper via whisper.cpp (role: asr)
│   ├── flux-schnell.yaml     # image: FLUX.1-schnell via sd-server (role: image)
│   ├── qwen-image-2.1-uc.yaml# image: Qwen-Image 2.1 Uncensored via sd-server (role: image)
│   ├── minimax-music3.yaml   # music: MiniMax Music 3 via audio.cpp (role: music)
│   ├── wan-s2v-r9700.yaml    # video: Wan2.2-S2V-14B Q5_K_M via ComfyUI on
│   │                         #   the R9700 (ROCm) — the ONLY video lane
│   │                         #   (role: video; baked into the image by
│   │                         #   Dockerfile.video + docker-compose.video.yml;
│   │                         #   the CUDA video role was retired 2026-12-25)
│   └── wan_s2v_server.py     # video wrapper: FastAPI in front of a ComfyUI child
├── app/
│   ├── config.py             # settings (env prefix LLAMASWAP_)
│   ├── registry.py           # YAML → validated ModelConfig objects
│   ├── process_manager.py    # chat backend lifecycle (llama-server, Strata, ...) + health checks
│   ├── embedding_manager.py  # persistent embedding llama-server lifecycle
│   ├── server_manager.py     # on-demand per-role TTS/ASR/image/music/video lifecycle + swap + idle unload
│   ├── proxy.py              # async reverse proxy (stream / raw / multipart)
│   ├── metrics.py            # Prometheus counters/gauges + token & rate accounting
│   └── main.py               # FastAPI routes (OpenAI API)
├── scripts/
│   ├── download-models.sh    # fetch TTS/ASR/image model weights
│   └── sample-qwen3-tts.sh   # sample the Qwen3-TTS voice clone
├── data/                     # local audio (gitignored): recordings, reference clips, samples
├── requirements.txt
├── docs/images/              # screenshots referenced by this README
└── README.md
```

## Model config format

```yaml
name: qwen3.8-27b                    # model id used in API requests
description: "human readable"
role: llm                            # llm (default) or embedding
command:
  binary: /opt/llama.cpp/build/bin/llama-server
  args:
    - "--model"
    - "/opt/models/Qwen3.8-27B-UD-Q3_K_XL.gguf"
    - "--ctx-size"
    - "8192"
    - "--n-gpu-layers"
    - "99"
    - "--jinja"
  env:                               # optional, merged over os.environ
    CUDA_VISIBLE_DEVICES: "0"
host: 127.0.0.1                      # internal binding (enforced)
port: 8101                           # internal port (enforced)
meta:
  context_length: 8192
  family: qwen
  capabilities: [chat]
  vram_gb: 13.0      # optional: declared VRAM footprint (scheduler uses this)
  gpu: 0             # optional: pin CUDA_VISIBLE_DEVICES to this card
  idle_unload_seconds: 14400  # optional: per-model idle-unload window (overrides the global one; 0 = never unload)
```

`meta.vram_gb` (optional) declares the model's VRAM footprint in GiB and is
used by the audio/image VRAM guards instead of the on-disk weights-file
size — set it wherever the weights live on a remote/streamed mount or the
file-size estimate is misleading. Chat LLMs whose launch names no single
`--model` weights file (Strata's `--pack`/`--native` shards, exl3's
loader) **must** declare it: there is no file to stat, and without an
estimate the guards are disabled (surfaced as a `warnings` entry in
`/health` and `/v1/registry/info`). `meta.gpu` (optional) pins the backend
to a specific GPU (`CUDA_VISIBLE_DEVICES`) so chat/embed/audio/image can
run concurrently on different cards of a multi-GPU box.

`role` can be:

| role          | manager           | swaps per request        | example                                          |
| ------------- | ----------------- | ------------------------ | ------------------------------------------------ |
| `llm`       | ProcessManager    | yes                      | `qwen3.8-27b`                                  |
| `embedding` | EmbeddingManager  | no (single)              | `octen-embedding-0.6b`                         |
| `tts`       | RoleServerManager | yes (among tts models)   | `outetts`, `qwen3-tts`, `supertonic-3`     |
| `asr`       | RoleServerManager | yes (among asr models)   | `whisper-asr`, `qwen3-asr`, `nemotron-asr` |
| `image`     | RoleServerManager | yes (among image models) | `flux-schnell`                                 |
| `music`     | RoleServerManager | yes (among music models) | `minimax-music3`                               |
| `video`     | RoleServerManager | yes (among video models) | `wan-s2v-14b`                                  |

`role: llm` models are swapped on request by the normal path. A single
`role: embedding` model runs persistently on its own port (usually `8102`)
and should pass `--embedding` in `args`.

`role: tts` / `role: asr` models are on-demand per-role servers: nothing
boots with the proxy — the first request of a role launches its first
configured model, a request naming a different audio model of the same
role swaps the server (`/v1/audio/speech` → the `tts` role;
`/v1/audio/transcriptions` → the `asr` role), and the server is stopped
after `LLAMASWAP_IDLE_UNLOAD_SECONDS` with no requests (same policy as
the chat LLM). Each audio model needs its own port (`8103`+ recommended).

`role: image` works the same way through `/v1/images/generations` and
`/v1/images/edits` (see `flux-schnell.yaml`; port `8109`), with the image
VRAM guard unloading chat/audio before it — and vice-versa — so a
diffusion model never shares the GPU.

`role: music` works through `/v1/audio/music`, a small JSON dialect
translated to audio.cpp's generic `POST /v1/tasks/run`:
`{"model": "minimax-music3", "input": "<music caption>", "lyrics": "...", "duration": 30, "response_format": "wav"}` — any other field (seed,
num_inference_steps, guidance_scale, ...) passes through to the backend
request. The response is binary audio (`audio/wav` by default; other
`response_format` codecs are transcoded via ffmpeg like `/v1/audio/speech`).

`role: video` works through `/v1/video/generations`, the same task shape
translated to the backend's `POST /v1/tasks/run`:
`{"model": "wan-s2v-14b", "image": "<base64|data:URL|path>", "audio": "<base64|data:URL|path>", "duration": 5.0, ...}` —
first frame + driving speech/song audio in, lip-synced 16 fps mp4 out
(`response_format`: `mp4` binary by default, or `b64_json`/`json` for the
backend's metadata JSON). See `backend/wan-s2v-r9700.yaml` and the
"/v1/video/generations" API section below; the role needs the image's
video layer (Dockerfile.video + docker-compose.video.yml — torch +
ComfyUI + GGUF nodes, see "Video generation in Docker").

`role: image` edits (`/v1/images/edits`) need vision weights for models
whose text encoder is a GGUF — add `--llm_vision .../mmproj...gguf` to the
YAML in that case. `qwen-image-2.1-uc` supports editing out of the box (its
safetensors Qwen3-VL text encoder carries the full vision weights);
`flux-schnell` as shipped is text-to-image only.

`meta.request_format` tells the proxy which request dialect the backend
speaks (default `json`):

- `json` — JSON body in, JSON/audio out (llama-server, audio.cpp speech)
- `multipart` — OpenAI multipart uploads pass through (whisper.cpp)
- `json_path` — JSON body takes a server-side file path; the proxy saves
  the uploaded audio to `LLAMASWAP_AUDIO_TMP_DIR` and rewrites the request
  (audio.cpp `/v1/audio/transcriptions`)

`command.config_json` (optional) is rendered to a temp file at launch for
structured-config backends (audio.cpp's server, Strata's
`strata serve --profile`). Placeholders `{host}`, `{port}`, `{name}`,
`{config_path}` are substituted (a value that is wholly a placeholder
renders back to its native type, so `{port}` becomes a JSON number), and
`host`/`port` always follow the enforced YAML values — no hand-written
JSON files needed. The rendered file lands in `LLAMASWAP_LLM_TMP_DIR`
(chat role) or `LLAMASWAP_AUDIO_TMP_DIR` (other roles) and is deleted when
the backend stops.

`host`/`port` are always enforced by the proxy (any `--host`/`--port` in
`args` is stripped, and audio.cpp configs are rewritten) so models never
fight over the internal port.

# Installation

## Quick start — from the Docker Hub image (no local build)

The published image already contains the proxy, the llama.cpp / audio.cpp /
whisper.cpp / sd-server backends, the video layer (torch + ComfyUI, for
`/v1/video/generations`), and ffmpeg — nothing is compiled locally.
It bases on `ubuntu:26.04` (the deployment host's distro: the host-built
backend binaries are glibc-2.43-linked and refuse to load on older glibc),
and ships the ROCm runtime libs the HIP builds load at start — GPU access
itself comes from the per-vendor overlay (see below).
Run it from a checkout of this repo: `docker-compose.hub.yml` bind-mounts
this tree's `app/`, `backend/`, `opencode/`, the entrypoint, and `scripts/`
over the image, so an older Hub image still uses the current model configs
and proxy code.

The image does **not** contain model weights. They must exist on the host
under `/opt/models` (override with `MODEL_ROOT`). The `models-init` one-shot
downloads the default TTS/ASR/music bundles only; LLM GGUFs are not in that
script and must be copied or downloaded separately. Image-generation weights
are a separate optional download.

```bash
# 1) pull and start (weights mount come with the compose file; GPU access is
#    the per-vendor overlay — see "GPU access (per-vendor overlay)")
docker compose -f docker-compose.hub.yml up -d

# 2) download the audio/music weights (~30 GB default bundle set: TTS/ASR/music)
#    into the shared model root (one-shot; needs this repo checkout for ./scripts)
docker compose -f docker-compose.hub.yml run --rm models-init

# 3) optional: the image-generation weights (FLUX + Qwen-Image 2.1 encoders)
MODEL_ROOT=/opt/models ./scripts/download-models.sh flux-schnell flux-vae flux-clip_l flux-t5xxl \
    qwen-image-2.1-uc qwen-image-2.1-te qwen-image-2.1-vae
```

Requirements: Docker, a checkout of this repo, and the model weights volume
(default `/opt/models`, override with `MODEL_ROOT`). For GPU inference stack
the vendor overlays (`docker-compose.gpu-rocm.yml` on AMD/ROCm hosts,
`docker-compose.gpu-nvidia.yml` + nvidia-container-toolkit on NVIDIA hosts;
a dual-vendor host stacks BOTH — see "GPU access (per-vendor overlay)");
without one the image still runs, its GPU backends start CPU-only.
Keys/settings come from the same `.env` surface as the local build
(`LLAMASWAP_API_KEY`, `LLAMASWAP_PORT`, ...).

### Updating the published image

The Hub image is refreshed, not rebuilt: `Dockerfile.update` layers the
source that changes between releases (`app/`, `backend/`, `opencode/`, the
opencode installer, the entrypoint) on top of the existing published image,
keeping its compiled backend binaries and Python dependency layers. One
command, from a clean tree:

```bash
./scripts/update-image.sh            # build + smoke-test + push to Docker Hub
./scripts/update-image.sh --no-push  # build + smoke-test only
```

The script refuses a dirty work tree (the image must match a commit),
warns when `HEAD` is not pushed, smoke-tests the built image itself
(import + uvicorn boot + `/health`), and pushes `adelnazmy2002/llamaswap:rocm_cuda`
(override with `LLAMASWAP_IMAGE` / `LLAMASWAP_TAG`; `--pull` re-pulls the
base image first so an update builds on the newest published state). A
genuine rebuild from scratch — new binaries or dependency changes — stays
with `./scripts/deploy.sh --build-only` (or a full `./scripts/deploy.sh`)
on a machine that has the `/opt` host builds, then
`./scripts/deploy.sh --publish` (same as
`docker tag llamaswap:local adelnazmy2002/llamaswap:rocm_cuda && docker push adelnazmy2002/llamaswap:rocm_cuda`).

### Model weights on a new machine

The two built-in downloaders cover different deployments:

| Deployment  | Command                                                           | What it downloads                                                                                                                                                   |
| ----------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hub image   | `docker compose -f docker-compose.hub.yml run --rm models-init` | default TTS/ASR/music bundle set                                                                                                                                    |
| From source | `./scripts/deploy.sh`                                           | checks `MODEL_ROOT` and downloads missing TTS/ASR/FLUX weights before starting; the compose `models-init` then fills in the default TTS/ASR/music set on `up` |

`deploy.sh` is for the from-source stack (`docker-compose.yml` + overlays), not
the Hub image. It skips downloads with `--build-only`; `--no-audio` and
`--no-image` remove those bundles from the check. Neither downloader fetches
LLM, embedding, or Strata weights — get LLM/embedding GGUFs with the Hugging
Face CLI:

```bash
# one-time: install the HF CLI if you do not have it
pip install -U huggingface_hub
mkdir -p /opt/models

# qwen3.5-9b (text + vision projector; backend expects qwen3.5-mmproj.gguf)
hf download DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF \
    Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-MTP-Q4_K_M.gguf \
    mmproj-BF16.gguf --local-dir /opt/models
mv /opt/models/mmproj-BF16.gguf /opt/models/qwen3.5-mmproj.gguf

# qwen3.6-35b
hf download unsloth/Qwen3.6-35B-A3B-GGUF \
    Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf --local-dir /opt/models

# qwen3.8-27b-ridge (mmproj is optional; this config uses text only)
hf download empero-ai/Qwen3.8-27B-Ridge-GGUF \
    Qwen3.8-27B-Ridge-3.7bpw.gguf \
    mmproj-Qwen3.8-27B-BF16.gguf --local-dir /opt/models

# octen embedding
hf download mykor/Octen-Embedding-0.6B-GGUF \
    Octen-Embedding-0.6B-Q8_0.gguf --local-dir /opt/models
```

At minimum, provide one chat LLM GGUF. The exact filenames are the ones
referenced by `backend/*.yaml`; if your download has a different name, either
rename it or edit the matching YAML. To reuse an existing install, copy the
same files from its `/opt/models` instead of downloading them again.

### Strata (optional)

llamaswap does **not** install Strata, download its engine or pack, extract
experts, or create `expert-profile-coder.bin`. Set up Strata with its own
installer/setup first, then let llamaswap manage the installed copy:

- Install location: `~/.local/share/strata` (override with `STRATA_HOME`),
  containing `components/` and `terminal/<version>/` (including
  `data/expert-profile-coder.bin`).
- Weights: `/opt/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M/` containing the
  two `IQ1_M` shards, `STRATA/packs/coder-iq1_m`, `STRATA/mtp/rt`, and
  `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (override the model root with
  `STRATA_MODELS`).
- Stop any standalone `strata serve` before using the managed model; it holds
  the same ~15.2 GiB of VRAM.

`docker-compose.hub.yml` mounts the install read-only at a fixed container path
and the entrypoint sniffs the installed terminal/engine versions. Without the
install, llamaswap still runs and the two Strata models simply remain unusable;
`deploy.sh --strata` treats them as a hard requirement, while the default
deploy auto-skips Strata when its files are missing.

### opencode (optional)

opencode is host-side tooling, not part of the image. When
`~/.config/opencode` is mounted (the Hub compose does this by default), the
entrypoint installs/refreshes the llamaswap provider and the artist /
music-composer skills through `scripts/install-opencode.py`.

### Published ports

One listener (container `11434`), three host aliases:

| Port      | Purpose                                                                                         |
| --------- | ----------------------------------------------------------------------------------------------- |
| `11434` | OpenAI-compatible API + admin dashboard (Ollama-style port; overridable via `LLAMASWAP_PORT`) |
| `1234`  | llama.cpp's default port — point llama.cpp clients straight at it                              |
| `9090`  | legacy graphify port kept for existing integrations                                             |

Verify:

```bash
curl -s localhost:11434/health | jq '.status, .music, .image'
curl -s localhost:11434/v1/models | jq -r '.data[].id'
```

## Manual build

## LLMs download

```bash
mkdir -p /opt/models
hf download hf://unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf --local-dir /opt/models
hf download hf://unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf --local-dir /opt/models
```

### Getting and compiling llama.cpp

llamaswap does not bundle llama.cpp — each model YAML in `backend/` points at
a `llama-server` binary you compile (or install) yourself. The default
configs expect it at `/opt/llama.cpp/build/bin/llama-server`.

Prerequisites for both backends: git, cmake (≥ 3.13) and a C++17 compiler
(`g++`/`clang++`).

One heads-up: if you ever re-run `make` or `cmake --build` in
`/opt/llama.cpp/build`, it will detect the missing binaries as out-of-date
targets and rebuild them. You can configure the build with
`-DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF`
to only build the server/cli going forward.

### CUDA (NVIDIA)

Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
(`nvcc`) and your GPU driver, then:

For Bonsai low weights Models

```bash
mkdir
git clone https://github.com/PrismML-Eng/llama.cpp.git
mv llama.cpp llama_prism.cpp
cd llama_prism.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release -j $(($(nproc) * 7 / 10)) 
```

For Normal GGUF Models

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release -j $(($(nproc) * 7 / 10)) 
```

### Vulkan (vendor-agnostic fallback / second card)

A third tree compiled with `GGML_VULKAN=ON` (`glslc` from shaderc needed)
stamps into the image as `llama-vulkan-server` (build context
`llamacpp-vulkan-bin: /opt/llama_vulkan.cpp/build/bin`). It sees every GPU
the Vulkan loader exposes — in-container order: `vulkan0` = Intel iGPU,
`vulkan1` = R9700 (RADV), `vulkan2` = GeForce — and is pinned per-model via
`GGML_VK_VISIBLE_DEVICES` in the backend yaml (`qwen3.5-9b.yaml` pins `1`
so it serves on the R9700). It supports the same flags as the CUDA build
(`--spec-type draft-mtp`, `--reasoning-budget`, `--mmproj`, ...).

```bash
git clone https://github.com/ggml-org/llama.cpp llama_vulkan.cpp
cd llama_vulkan.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --config Release -j $(($(nproc) * 7 / 10)) 
```

### ROCm (AMD)

Install [ROCm](https://rocm.docs.amd.com/) (`hipcc`) and your GPU driver,
then:

For Bonsai low weights Models

```bash
git clone https://github.com/PrismML-Eng/llama.cpp.git
mv llama.cpp llama_prism.cpp
cd llama_prism.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_HIPBLAS=ON
cmake --build build --config Release -j $(($(nproc) * 7 / 10)) 
```

For Normal GGUF Models

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_HIPBLAS=ON
cmake --build build --config Release -j $(($(nproc) * 7 / 10)) 
```

### Embedding model tensores download amd GGUF convert

```bash
hf download Octen/Octen-Embedding-0.6B --local-dir /opt/models/Octen-Embedding-0.6B

python3 /opt/llama.cpp/convert_hf_to_gguf.py \
  /opt/models/Octen-Embedding-0.6B \
  --outtype q8_0 \
  --outfile /opt/models/Octen-Embedding-0.6B-Q8_0.gguf
```

### Building audio.cpp (TTS + ASR)

The `outetts-tts.yaml` and `qwen3-asr.yaml` configs point at audio.cpp's
`audiocpp_server` (a single native ggml binary for TTS/ASR — think
llama-server, but for audio). The project lives at
`https://github.com/0xShug0/audio.cpp` (release `v0.7.0`).

**Prerequisites**

* GPU + current driver, one of:
  * NVIDIA: Compute Capability ≥ 7.5 (Turing / RTX 20-series or newer);
    verify with `nvidia-smi`.
  * AMD/ROCm: [ROCm](https://rocm.docs.amd.com/) (`hipcc`) installed, e.g.
    at `/opt/rocm`; verify with `rocm-smi`.
* The matching toolkit to compile the ggml kernels:
  * NVIDIA: [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
    (`nvcc`), `ENGINE_ENABLE_CUDA=ON`.
  * AMD: ROCm's `hipcc`, `-DGGML_HIP=1`.
* CMake ≥ 3.24 (older versions lack the `native` CUDA-arch fallback that
  audio.cpp's build uses).
* A C++20 compiler: `g++-13` or newer (or `clang++-17+`).
* `git` + `curl` (audio.cpp pulls its submodules from GitHub).
* ~10 GB free disk space for clone + build artifacts.
* ~16 GB RAM (kernel compilation is memory-hungry; 32 GB is comfortable).

```bash
mkdir -p /opt/audio.cpp
cd /opt/audio.cpp
git clone --depth 1 --branch v0.7.0 https://github.com/0xShug0/audio.cpp .
git submodule update --init --recursive
# Only the compiled model loaders below ship in the binary, which keeps
# the build time and binary small. Drop AUDIOCPP_MODEL_SET /
# AUDIOCPP_MODELS to build the full model set instead.

#For CDUA
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=ON -DBUILD_SHARED_LIBS=OFF \
    -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS="outetts,qwen3_asr,qwen3_tts,supertonic,nemotron_asr"


# For Rocm 
cmake -S .  -B build -DGGML_HIP=1  -DCMAKE_BUILD_TYPE=Release  -DBUILD_SHARED_LIBS=OFF \
-DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS="outetts,qwen3_asr,qwen3_tts,supertonic,nemotron_asr"
# Cap at 70% of available cores so nvcc does not saturate the host
# (28 threads -> -j19; 20 cores -> -j14).
cmake --build build --parallel $(($(nproc) * 7 / 10)) --target audiocpp_server
```

**Note — backend/vendor match.** The `backend:` field in
`command.config_json` of every audio.cpp YAML must match the build: `rocm`
(alias `hip`) for a ROCm build, `cuda` for a CUDA build.
`audiocpp_server --version` prints the enabled backends, and a mismatch
fails the launch with *"HIP/CUDA backend requested but it is not registered
in this build"*. **The YAMLs in this tree are set to `cuda`** (this
deployment's audiocpp_server is the CUDA build on the 4070 Ti).
`audiocpp_server` also NEEDs `libcufft.so.12` at load time —
`scripts/stamp-cuda-closure.sh` stages it into the image alongside
libcudart/libcublas. A rebuild or backend flip means re-running
`./scripts/deploy.sh` (restage + restamp) **and** `docker restart
llamaswap` (the registry parses the YAMLs at startup).

The custom model set above only compiles the `outetts` + `qwen3_tts` + `qwen3_asr` + `supertonic` + `nemotron_asr`
loaders (small binary, fast build). To use the higher-quality families
below (Higgs Audio, IndexTTS, VibeVoice, VoxCPM2, Nemotron/Parakeet ASR,
...), build with the **full model set** instead — drop the
`AUDIOCPP_MODEL_SET` / `AUDIOCPP_MODELS` flags entirely (larger binary,
~2-3x longer compile):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=ON \
    -DAUDIOCPP_DEPLOYMENT_BUILD=ON
cmake --build build --parallel $(($(nproc) * 9 / 10)) --target audiocpp_server
```

### Voice quality: recommended model families

audio.cpp (v0.7.0) ships **62 model families / 85+ variants**. Which one
sounds best is subjective, but these are the strongest voices per the
project's own model catalog. TTS families support the same GGUF loading
path and the llamaswap YAML wiring (
`family:` + `path:` in `command.config_json.models[]`); ASR families work
the same way through `request_format: json_path`.

**TTS — top naturalness / expressiveness (larger, needs VRAM):**

| Family              | Model                     | Notes                                                |
| ------------------- | ------------------------- | ---------------------------------------------------- |
| `higgs_audio_tts` | Higgs Audio v3 TTS 4B     | Flagship TTS+clone+control; best overall naturalness |
| `voxcpm2`         | VoxCPM2-2B                | 48 kHz output, Clone/Design/Ctrl, multilingual       |
| `vibevoice`       | VibeVoice 1.5B / 7B       | Dialogue-grade expressive TTS (en, zh)               |
| `index_tts2`      | IndexTTS-2 / 2.5          | Strong clone + style control (zh,en,ja,es,ar)        |
| `fish_audio`      | Fish Audio S2 Pro         | auto/en/zh, Clone + Ctrl                             |
| `fireredtts3`     | FireRedTTS3 Base/Instruct | 24 langs + 21 zh dialects, Designs voices            |

**TTS — best quality per GB / small-footprint (VRAM-friendly):**

| Family         | Model                         | Notes                                                                                                                                              |
| -------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `qwen3_tts`  | Qwen3-TTS 12Hz 0.6B/1.7B Base | Best size/quality ratio; the 12Hz 0.6B Base config here is a voice-clone model (reference audio required, no preset voice) (script: `tts-qwen3`) |
| `omnivoice`  | OmniVoice (Qwen3-0.6B)        | 646+ languages, Clone/Design/Ctrl                                                                                                                  |
| `magpie_tts` | NVIDIA MagpieTTS 357M         | Tiny, crisp, multilingual (12 langs)                                                                                                               |
| `supertonic` | Supertonic 3                  | Very fast (200x+ real-time on CUDA), en + 31 langs                                                                                                 |
| `miotts`     | MioTTS-1.7B                   | Clean en/ja voice, Clone                                                                                                                           |
| `neutts`     | NeuTTS 2E                     | Emotion control, streaming                                                                                                                         |
| `pocket_tts` | PocketTTS-100M                | Tiniest TTS that still sounds good (en,de,it,pt,es)                                                                                                |
| `outetts`    | OuteTTS 1.0 1B                | Current default (script: `tts`); community port, Clone                                                                                           |

**TTS — community ports (also very high quality):** `glm_tts` (GLM-TTS,
zh/en clone), `f5_tts` (F5-TTS flow-matching DiT, en/ar), `vietneu_tts`
(VieNeu-TTS v3, vi/en), `dots_tts` (DotTTS SOAR, multilingual Edit/Ctrl).

**ASR — highest accuracy:** `voxtral_realtime` (Voxtral-Mini-4B-Realtime,
state-of-the-art but 4B), `nemotron_asr` (Nemotron 3.5 ASR Streaming 0.6B,
100+ languages, streaming), community `parakeet_tdt` (NVIDIA Parakeet-TDT
0.6B, offline + streaming), `fun_asr_nano` (Fun-ASR-Nano-2512). The
current default `qwen3_asr` (script: `asr`) remains the best accuracy/speed
trade-off for zh/en.

**Kokoro note** (from the audio.cpp catalog): `kokoro_tts` is listed as
"integration" only — no loader is wired into the runtime, so it cannot
load Kokoro GGUFs today. Use a supported family above instead.

**VRAM:** the flagship families (4B Higgs Audio, Voxtral 4B) need several
GB on top of the chat model. Load a smaller chat model (e.g.
`qwen3.5-9b`) alongside them, or swap chat models per request — llamaswap
keeps only the requested model loaded per role.

**Model downloads:** `download-models.sh` only covers the default bundles
(`tts`, `asr`, `whisper`, `tts-qwen3`). For any other family use audio.cpp's
model manager `audiocpp_model_manager install <package>` (see
[audio.cpp README](https://github.com/0xShug0/audio.cpp)) or grab the GGUF
from [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)
into `/opt/models`, then add a `backend/<family>.yaml` mirroring
`outetts-tts.yaml` with the matching `family:` + `path:`.

```bash
# Models (downloads the missing weights into /opt/models; re-run to fetch
# anything missing, e.g. after adding a new backend yaml):
#   tts             OuteTTS 1.0 1B Q8_0 (family `outetts`)
#   tts-qwen3       Qwen3-TTS 12Hz 0.6B Base Q8_0 (family `qwen3_tts`)
#   supertonic_3    Supertonic 3 Q8_0 (family `supertonic`)
#   asr             Qwen3-ASR 0.6B Q8_0 (family `qwen3_asr`)
#   nemotron_asr    Nemotron 3.5 ASR Streaming 0.6B Q8_0 (family `nemotron_asr`)
#   whisper         ggml-base.en (whisper.cpp)
#   whisper-multi   ggml-base (multilingual whisper.cpp)
#   flux-schnell    FLUX.1-schnell q8_0 GGUF (stable-diffusion.cpp)
#   flux-vae        FLUX VAE (ae.safetensors)
#   flux-clip_l     FLUX clip_l text encoder
#   flux-t5xxl      FLUX t5xxl text encoder (~10 GB)
#   qwen-image-2.1-uc  Qwen-Image 2.1 Uncensored diffusion Q4_K_M GGUF (stable-diffusion.cpp)
#   qwen-image-2.1-te  Qwen3-VL-8B int8 ConvRot text encoder (~9.35 GB)
#   qwen-image-2.1-vae Qwen Image 2.1 VAE bf16
#   music3-*        MiniMax Music 3 component package (config + GGUFs, ~7 GB)
#   s2v-q4          Wan2.2-S2V-14B Q4_K_M GGUF (~10 GB, video role)
#   s2v-q5          Wan2.2-S2V-14B Q5_K_M GGUF (~11.7 GB, higher quality)
#   s2v-umt5        umt5-xxl encoder Q5_K_M GGUF (~6.3 GB, Wan text encoder)
#   s2v-vae         Wan 2.1 VAE (~250 MB)
#   s2v-wav2vec2    wav2vec2-large-xlsr-53-english (~1.2 GB, audio encoder)
#   s2v-workflow    QuantStack reference workflow json (docs only)
./scripts/download-models.sh tts tts-qwen3 supertonic_3 asr nemotron_asr whisper

# image generation (FLUX.1-schnell + shared encoders)
./scripts/download-models.sh flux-schnell flux-vae flux-clip_l flux-t5xxl

# Qwen-Image 2.1 (alternative image backend)
./scripts/download-models.sh qwen-image-2.1-uc qwen-image-2.1-te qwen-image-2.1-vae

# video generation (Wan2.2-S2V-14B via ComfyUI; the video layer is baked
# into the image by Dockerfile.video + docker-compose.video.yml — see
# "Video generation in Docker" below; deploy.sh checks these automatically)
./scripts/download-models.sh s2v-q4 s2v-umt5 s2v-vae s2v-wav2vec2
```

The binary ends up at `build/bin/audiocpp_server`. The Docker overlay
(below) stamps this host-built binary into the image — nothing is compiled
inside the build.

### Building whisper.cpp (ASR)

The `whisper-asr.yaml` config points at whisper.cpp's `whisper-server`
(OpenAI multipart dialect, `--inference-path` remapped to
`/v1/audio/transcriptions`).

**Prerequisites**

* NVIDIA GPU + driver and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
  (`nvcc`) — required for `GGML_CUDA=ON`; the same toolkit as llama.cpp/
  audio.cpp works.
* CMake ≥ 3.24 and a C++17 compiler (`build-essential`/`g++`) — same
  toolchain as the llama.cpp build above.
* `git` — to clone whisper.cpp.
* `ffmpeg` — only needed to convert audio with `whisper-cli --convert`;
  NOT required to run `whisper-server` (llamaswap's proxy pre-converts
  uploads to wav and hands the server a file path).
* ~5 GB free disk space for clone + CUDA build artifacts.

```bash
mkdir -p /opt/whisper.cpp
cd /opt/whisper.cpp
git clone https://github.com/ggml-org/whisper.cpp .
# GGML_CUDA is the current CUDA flag (WHISPER_CUBLAS is a deprecated alias).
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
# Cap at 70% of available cores so nvcc does not saturate the host.

#For ROCm
cmake -B build -DGGML_HIP=1  -DCMAKE_BUILD_TYPE=Release   -DBUILD_SHARED_LIBS=OFF

cmake --build build --config Release --target whisper-server \
    --parallel $(($(nproc) * 9 / 10))

# model (any size; configs use base.en)
./scripts/download-models.sh whisper
```

The binary ends up at `build/bin/whisper-server`. The Docker overlay
(below) stamps this host-built binary into the image — nothing is compiled
inside the build. `--convert` needs `ffmpeg` (only for local conversion;
llamaswap's proxy pre-converts uploads to wav itself).

### Building stable-diffusion.cpp (image)

The `flux-schnell.yaml` config points at stable-diffusion.cpp's `sd-server`
binary, which natively speaks the OpenAI image API (`/v1/images/generations`,
`/v1/images/edits`), so llamaswap is a near pass-through.

**Prerequisites**

* NVIDIA GPU + driver and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
  (`nvcc`) — the same toolkit used for llama.cpp / audio.cpp / whisper.cpp.
* CMake ≥ 3.16 and a C++17 compiler — same toolchain as the other backends.
* `git` — to clone stable-diffusion.cpp and pull its submodules
  (`ggml`, `thirdparty/libwebp`, `thirdparty/libwebm`, the server webui).
* ~25 GB free disk space for the FLUX weights plus build artifacts.

```bash
mkdir -p /opt/stable-diffusion.cpp
cd /opt/stable-diffusion.cpp
git clone https://github.com/leejet/stable-diffusion.cpp .
# ggml (plus libwebp/libwebm and the optional webui) is a git submodule;
# skip this and the ggml/ tree is empty, so CMake fails with
# "does not contain a CMakeLists.txt".
git submodule update --init --recursive

#CUDA + Vulkan dual build (this deployment). CUDA runs diffusion+VAE on
#the 4070 Ti (`cuda0`); the Vulkan backend exposes the R9700 (`vulkan1`,
#RADV) so the T5-XXL text encoder of flux-schnell runs there
#(`--backend diffusion=cuda0,vae=cuda0,te=vulkan1`) instead of on the CPU.
#The server needs libEGL + libxcb-glx at init on the NVIDIA ICD side —
#both are installed in the image. The server example builds as `sd-server`;
#the web frontend is optional (off below, which skips the pnpm toolchain).

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_VULKAN=ON -DSD_SERVER_BUILD_FRONTEND=OFF

#For ROCm
cmake -S . -B build -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release  -DBUILD_SHARED_LIBS=OFF  -DSD_SERVER_BUILD_FRONTEND=OFF

# Cap at 70% of available cores so nvcc does not saturate the host.
cmake --build build --config Release --target sd-server \
    --parallel $(($(nproc) * 9 / 10))

# FLUX.1-schnell q8_0 GGUF + VAE + text encoders
./scripts/download-models.sh flux-schnell flux-vae flux-clip_l flux-t5xxl
```

Backend assignment lives in the image YAMLs (`flux-schnell.yaml`,
`qwen-image-2.1-uc.yaml`) as `--backend diffusion=cuda0,vae=cuda0,te=vulkan1`
(FlUX; the T5 TE verified on the R9700) and
`diffusion=cuda0,vae=cuda0,te=cpu` for qwen-image — its Qwen3-VL int8
ConvRot TE **segfaults on the RADV/Vulkan path** (upstream limitation,
re-try `te=vulkan1` after a stable-diffusion.cpp upgrade). Vulkan device
order inside the container is stable: `vulkan0` = Intel iGPU, `vulkan1` =
R9700, `vulkan2` = GeForce.

**Note:** if any model download failed it may require your login —
the 401 Unauthorized error occurs because the FLUX.1-dev model is a gated
repository on Hugging Face, requiring you to accept their terms and
authenticate your download request.

* Step 1: Accept the Terms on Hugging Face

  1. Log into your Hugging Face account.
  2. Visit the [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) repository page.
  3. Agree to the user conditions and submit the access request form.
* Step 2: Create a Read Token

  1. Go to your Hugging Face Account Settings.
  2. Click on Access Tokens in the left sidebar.
  3. Generate a new token with Read permissions.
  4. Copy the generated token string.
* Step 3: Pass the Token via wget
  Modify your wget command to include an authorization header containing your token:

  wget --header="Authorization: Bearer YOUR_HF_TOKEN_HERE" https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/ae.safetensors

**Alternative: Use the huggingface-cli (Recommended)**
Since you are already working inside a virtual environment (.venv), using the official Hugging Face CLI tool handles authentication and large downloads much more reliably than wget.

1. Install the CLI tool:

   pip install huggingface_hub
2. Log into your account:

   huggingface-cli login

   (Paste your Read token when prompted)
3. Download the specific file directly to your current directory:

   huggingface-cli download black-forest-labs/FLUX.1-dev ae.safetensors --local-dir .

The binary ends up at `build/bin/sd-server`. The Docker overlay (below)
stamps this host-built binary into the image — nothing is compiled inside
the build. A single `flux-schnell` model of `role: image` is included; add
more (e.g. SDXL) as extra `backend/*.yaml` files on port `8110`+.

### Enabling TTS/ASR in Docker (optional overlay)

The base image stays buildable without any audio backends. The
`Dockerfile.audio` overlay does **not** compile anything — audio.cpp and
whisper.cpp are built on the **host** (`/opt/audio.cpp/build/bin`,
`/opt/whisper.cpp/build/bin`; see the two build sections above) and the
overlay simply *stamps* those binaries into the image via build contexts,
exactly like llama.cpp (`llamacpp-bin`). The overlay also adds a
`models-init` one-shot service that downloads the missing model weights
into the shared `/opt/models` directory before llamaswap starts:

```bash
# 1. build the base image first (any llamaswap:local build works)
docker compose up --build
# 2. build + start with the audio stack (host-built binaries stamped in,
#    models downloaded into /opt/models, then llamaswap starts)
docker compose -f docker-compose.yml -f docker-compose.audio.yml up -d --build
```

If you rebuild the binaries and want llamaswap to pick them up, just rerun
step 2 (`up -d --build`) — the copy layer rebuilds because the context
changed. From then on, use the two-file invocation (or replace it with a
`COMPOSE_FILE` env: `docker-compose.yml:docker-compose.audio.yml`).

To fetch the models without going through compose, run the same script on
the host:

```bash
./scripts/download-models.sh          # tts asr whisper
./scripts/download-models.sh tts-qwen3  # optional: Qwen3-TTS 0.6B backend
```

Without the overlay the audio YAMLs in `backend/` simply fail to spawn
their (missing) binaries — the proxy keeps running and reports the roles
as stopped in `/health`. Delete the audio YAMLs to hide them from
`/v1/models` entirely.

### Enabling image generation in Docker (optional overlay)

Like the audio stack, the image backend is an opt-in overlay: it does not
compile anything, stamps the host-built `sd-server` binary into the image
via the `sdcpp-bin` build context, and an `image-models-init` one-shot
downloads the FLUX weights before llamaswap starts. The init-service name
is distinct from the audio overlay's `models-init`, so the two overlays
can be stacked:

```bash
# 1. build the base image first
 docker compose up --build
# 2. build + start with image generation (FLUX weights downloaded +
#    binary stamped in, then llamaswap starts)
docker compose -f docker-compose.yml -f docker-compose.image.yml up -d --build
# 3. or everything at once (audio + image)
docker compose -f docker-compose.yml -f docker-compose.audio.yml \
               -f docker-compose.image.yml up -d --build
```

Without the overlay the `flux-schnell.yaml` model simply fails to spawn
its (missing) binary — the proxy keeps running and reports the image role
as stopped in `/health`. Delete the image YAML to hide it from `/v1/models`.

### Video generation in Docker (baked into the image)

Video generation (Wan2.2-S2V-14B GGUF lip-sync: a first frame + driving
speech/song audio in, a 16 fps mp4 out) is the one role that does NOT fit
the host-built-binary pattern — its engine is ComfyUI + ComfyUI-GGUF +
PyTorch, all pip-installed. It ships as the image's FOURTH layer:
`Dockerfile.video` builds FROM `llamaswap:local` (installs a pinned torch +
torchvision pair, then ComfyUI v0.50.0 and the GGUF custom nodes, then
re-copies `app/` + `backend/` so the video-role code is baked in), and
`docker-compose.video.yml` wires that layer into the main stack: build
args select the torch pair, `shm_size: 8gb` for ComfyUI, and
`LLAMASWAP_IDLE_UNLOAD_VIDEO_SECONDS=14400` by default (a video reload is
a ComfyUI boot + a multi-GiB GGUF re-read, not a 300 s eviction). One
image, one container, shared VRAM guards — the former standalone video
containers (ports 11440/11441) are retired.

- **DEFAULT (ROCm, R9700)** — owner decision 2026-12-25: the video lane is
  the AMD R9700 (32 GiB) ONLY; the CUDA video role on the 4070 Ti was
  retired (it streamed Q4 weights at 45 s/step and wedged the card off
  the bus twice). The layer ships the ROCm torch pair by default
  (`torch==2.14.1+rocm7.2 torchvision==0.29.1+rocm7.2`, cp314 wheels from
  download.pytorch.org — ROCm 7.2 matching a 7.2.x host, gfx1201/RDNA4 in
  the wheel's target list; self-contained, never mount the host's
  `/opt/rocm`) and serves model `wan-s2v-14b` via
  `backend/wan-s2v-r9700.yaml` (Q5_K_M fully resident,
  `HIP_VISIBLE_DEVICES` + `gpu_group: r9700`), with `/dev/kfd` +
  `/dev/dri` from the gpu-rocm overlay. Measured on the R9700
  (2026-12-25): 480p Lightning drafts ~1 min per 5 s chunk warm (peak
  27.2 GiB fully resident), 480p quality finals 17.3 min, 720p ~67 min.
  The 4070 Ti card stays in service for the CUDA roles that don't use
  torch: music (audio.cpp), image (sd.cpp), chat/TTS/ASR.
- **CUDA rebuild** (only for a rig where video itself runs on an NVIDIA
  card again) — same file, two build args swap the ROCm torch pair for
  the CUDA one; set via .env or shell:
  TORCH_INDEX_URL=""
  TORCH_SPEC="torch==2.16.0 torchvision==0.29.1"
  The nvidia-* pip deps bundle the CUDA runtime, only `libcuda.so.1`
  comes from the host driver via nvidia-container-toolkit (the
  gpu-nvidia overlay). For reference, the retired 4070 Ti video lane
  measured (2026-12-25, Q4_K_M streamed): 43.6 s/step at 832×480, ~15
  min per 5 s take, VRAM peak ~13.5 GiB.
- **exl3 conflict** — `Dockerfile.exl3` pins torch 2.9.0+cu128, which the
  video layer's torch 2.14.1 cannot coexist with. Build exl3 with
  `deploy.sh --no-video`; never stack both.

The wrapper `backend/wan_s2v_server.py` manages a ComfyUI child process:
at boot it converts the HF wav2vec2 audio encoder into ComfyUI's
single-file `audio_encoders` format and rewrites `extra_model_paths.yaml`
to point at the GGUF weights (and the distill-LoRA dir at `loras:`); per
request it builds the official Wan2.2-S2V graph (chunked: 77-frame chunks
at 16 fps, ≥ 73 required, so the shortest take is one chunk = 5.0 s and a
`duration` rounds to whole chunks), streams the prompt, and returns the
mp4 — with the driving audio muxed in as the take's own soundtrack, which
is exactly what a sync-as-path aligner consumes.

**Sung takes, the film-kit way** (the recipe's "a model that hears the
song", for free): feed the lead-vocal stem — cut to exactly the take's
length (whole seconds, 4–15), opening on ~0.7 s of silence, everything
outside the shot's lines silenced — as `audio`, and a first frame of her
(lips closed or just parted) as `image`. One or two lines per take. Draft
with the Lightning 4-step LoRA (`"lora": "...rank64...",
"lora_strength": 1.0, "steps": 4, "cfg": 1.0` — ~5 min per take), pick by
ear, re-render keepers at the full 20 steps. Identity rides on the first
frame alone (S2V takes one image — no reference-sheet input), so use a
good image-model first frame and keep takes short.

```bash
# weights (~18 GB: Q4 GGUF + umt5 encoder + VAE + wav2vec2 + rank64 LoRA;
# deploy.sh checks these automatically — this is only needed standalone)
./scripts/download-models.sh s2v-q4 s2v-umt5 s2v-vae s2v-wav2vec2 s2v-lora-rank64

# build the four layers (deploy.sh does exactly this; base first —
# Dockerfile.video starts FROM llamaswap:local)
docker compose -f docker-compose.yml build
docker compose -f docker-compose.yml -f docker-compose.audio.yml build
docker compose -f docker-compose.yml -f docker-compose.image.yml build
docker compose -f docker-compose.yml -f docker-compose.video.yml build
docker compose -f docker-compose.yml -f docker-compose.video.yml up -d

# verify (video role boots on FIRST /v1/video/generations request, not at
# container start — /health answers as soon as the proxy is up)
curl -s localhost:11434/health | jq '{roles: .roles | keys}'
```

Quick smoke test (smallest legal take: one 77-frame chunk ≈ 5.0 s of
audio, 480p):

```bash
# any ~5 s speech/song clip + a portrait first frame; base64 is the safe
# encoding — the container only sees /opt/models and its own temp dirs
AUDIO_B64=$(base64 -w0 speech.wav)
IMAGE_B64=$(base64 -w0 portrait.png)
curl -s localhost:11434/v1/video/generations \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"wan-s2v-14b\", \"image\": \"$IMAGE_B64\", \"audio\": \"$AUDIO_B64\", \"duration\": 5, \"resolution\": \"480p\"}" \
  -o take.mp4
ffprobe -v error -show_entries stream=nb_frames,r_frame_rate -of csv take.mp4
# expect ~80 frames @ 16 fps
```

Deployment notes:

- **One container for everything.** Video lives in the main container on
  the main port (11434/9090/1234 aliases) with the shared VRAM guard: a
  video load evicts chat/audio/embedding/image/music; every other
  request evicts video in turn.
- **Build order is load order.** Each layer re-tags `llamaswap:local`
  FROM the previous one, so the four `build` commands above must run in
  order — rebuilding the base out of order silently drops the layers
  stamped after it.

### GPU access (per-vendor overlay)

`docker-compose.yml` reserves no GPU by itself — the host-built binaries are
compiled per vendor, so GPU exposure is a set of vendor-specific overlays
(stacked with `-f`, like the audio/image overlays). A host can carry SEVERAL
vendors at once, and every matching overlay is stacked:

```bash
# NVIDIA host (needs nvidia-container-toolkit — it injects the driver
# userland + the NVIDIA Vulkan ICD at runtime, scoped by
# NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics in the overlay):
#   sudo apt-get install -y nvidia-container-toolkit
#   sudo nvidia-ctk runtime configure --runtime=docker
#   sudo systemctl restart docker
docker compose -f docker-compose.yml -f docker-compose.gpu-nvidia.yml up -d
# AMD/ROCm host (/dev/kfd + /dev/dri only; the ROCm userland is BAKED into
# the image from the host's install via scripts/stamp-rocm-closure.sh, so
# the overlay must not mount the host's /opt/rocm):
docker compose -f docker-compose.yml -f docker-compose.gpu-rocm.yml up -d
# Dual-vendor host (this deployment: AMD R9700 + RTX 4070 Ti SUPER):
docker compose -f docker-compose.yml -f docker-compose.gpu-nvidia.yml \
               -f docker-compose.gpu-rocm.yml up -d
```

The vendor runtimes sort the backends by themselves — no GPU pinning needed:

- GGML_CUDA servers (`llama-server`, prism, audiocpp, whisper, sd-server)
  see only the NVIDIA card; their CUDA runtime closure (libcudart/libcublas/
  libcublasLt) is baked from the host toolkit via
  `scripts/stamp-cuda-closure.sh` — re-stamp on CUDA upgrades.
- HIP servers (radiance, lucebox/Inkling) see only the AMD card through the
  baked ROCm closure.
- The Vulkan build (`llama-vulkan-server`, stamped from
  `/opt/llama_vulkan.cpp`) sees both: RADV (baked via mesa-vulkan-drivers)
  on the AMD card, the toolkit-injected NVIDIA ICD on the GeForce. Pin
  per-model with `GGML_VK_VISIBLE_DEVICES` in the backend yaml.
- The sd-server is a **dual CUDA+Vulkan build**, so one image request can
  use both cards at once (FLUX: diffusion+VAE on `cuda0`, T5 text encoder
  on `vulkan1` = the R9700 — see the stable-diffusion build section).

Verified placement (every backend YAML live-tested Dec 2026):

| role | model → engine → card |
|---|---|
| chat (llm) | `qwen3.5-9b` → Vulkan llama.cpp (`GGML_VK_VISIBLE_DEVICES=1`) → R9700 · `Inkling-2-Mini` → lucebox HIP → R9700 · `qwen3.8-27b-iq4r-v4` → radiance HIP → R9700 · `qwen3.8-flash-next-coder-iq1_m(-vision)` → strata HIP → R9700 |
| embedding | `octen-embedding-0.6b` → llama.cpp CUDA → 4070 Ti (separate role, stays resident next to a big LLM — this is the built-in one-model-per-GPU pairing) |
| music | `minimax-music3` → audio.cpp CUDA (`libcufft` in the closure) → 4070 Ti |
| image | `flux-schnell` → sd.cpp CUDA+Vulkan: diffusion/VAE `cuda0` (4070 Ti), T5 TE `vulkan1` (R9700) · `qwen-image-2.1-uc` → same binary, TE stays `cpu` (ConvRot TE segfaults on RADV) |
| tts | `outetts`, `qwen3-tts`, `supertonic-3(-stream)` → audio.cpp CUDA → 4070 Ti |
| asr | `whisper-asr` (whisper.cpp CUDA), `qwen3-asr(-stream)`, `nemotron-asr(-stream)` (audio.cpp CUDA) → 4070 Ti |

Two operational notes: backend YAML edits need `docker restart llamaswap`
(the registry parses at startup), and the chat LLMs share one role —
requesting one swaps the other, so the simultaneous two-GPU pairing is
chat-on-R9700 + embedding-on-4070-Ti.

`./scripts/deploy.sh` detects each vendor independently (nvidia-smi /
rocm-smi / amd-smi) and stacks every matching overlay. Without any overlay
the stack still runs — the GPU backends just start CPU-only.

### LlamaSwap Docker Installation

```bash
cd ~
git clone https://github.com/AdelNazmy/llamaswap.git
cd llamaswap
# GPU overlay per "GPU access" above; deploy.sh picks it automatically
docker compose up --build
```

The container publishes the proxy on **two host ports**:

- `11434` — the repo default (overridable via `LLAMASWAP_PORT`);
- `9090` — a convenience alias for tooling already pointed at it
  (e.g. `http://127.0.0.1:9090/v1`).

Both map to the container's internal `11434`, so the examples below work
against either one (`localhost:11434` ↔ `localhost:9090`).

Notes:

- The image builds the admin dashboard (`dashboard/` — the browser UI served
  at `/`) in a `node:22` stage and bakes the one-file output in at
  `/app/dashboard/dist/index.html`; the container needs no Node at runtime.
  The page talks to its own origin (`/health`, `/v1/models`, `/metrics`,
  `/v1/events`), so the published ports above serve it unchanged (served
  `Cache-Control: no-store`, so a new build shows up on refresh). The model
  pages show per-model throughput: the latest request's prefill / decode
  tok/s and the peak / low extremes recorded since proxy start.
  `Dockerfile.update` carries the identical stage, so update images and full
  rebuilds ship the same page.
- The binary ends up at `build/bin/llama-server`; either run llama.cpp from
  its clone location or move it and update `binary:` in the model YAMLs.
- Verify the GPU backend before pointing llamaswap at it — the server logs
  `CUDA is initialized` (or the ROCm equivalent) on startup. The proxy
  mirrors those lines into its own log, so a missing/wrong backend shows up
  there as `llama-server[<model>]: ...`.
- The Docker image in this repo ships the `llama-server` built on the
  deployment host (ROCm/HIP or CUDA depending on the vendor, see the
  "Building ..." sections), so the steps above are only for that host build.

## Local Run

### Install Prerequisites

```bash
cd ~
pip install uv
uv venv .venv -p3.12 --seed
source .venv/bin/activate
uv pip install -r ~/llamaswap/requirements.txt
```

### Launch Application

```bash
cd ~/llamaswap
~/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 11434
```

Or with an explicit python:

```bash
~/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 11434
```

Environment overrides (prefix `LLAMASWAP_`): `LLAMASWAP_PORT`,
`LLAMASWAP_BACKEND_DIR`, `LLAMASWAP_STARTUP_TIMEOUT`,
`LLAMASWAP_STOP_TIMEOUT`, `LLAMASWAP_LOG_LEVEL`, `LLAMASWAP_LOG_JSON`,
`LLAMASWAP_IDLE_UNLOAD_SECONDS`,
`LLAMASWAP_IDLE_UNLOAD_AUDIO_SECONDS`, `LLAMASWAP_IDLE_UNLOAD_IMAGE_SECONDS`,
`LLAMASWAP_AUDIO_VRAM_GUARD`, `LLAMASWAP_BLOCK_AUDIO_ON_BIG_LLM`,
`LLAMASWAP_UNLOAD_AUDIO_ON_BIG_LLM`, `LLAMASWAP_EMBEDDING_AUTO_START`,
`LLAMASWAP_API_KEY`, `LLAMASWAP_ADMIN_KEY`, `LLAMASWAP_MAX_CONCURRENCY`,
`LLAMASWAP_TOOL_RECONCILE`, `LLAMASWAP_TOOL_RECONCILE_MIN_RATIO`,
`LLAMASWAP_CONTEXT_TRIM`, `LLAMASWAP_CONTEXT_TRIM_MARGIN`,
`LLAMASWAP_TOKENS_DB`.

## Voice cloning with Qwen3-TTS

The `qwen3-tts` backend (Qwen3-TTS 12Hz 0.6B *Base*) is a **voice-clone**
model: it has no preset voices and synthesizes from a short reference clip
(`voice_ref`) plus its **exact** transcript (`reference_text`). llamaswap
keeps both off the OpenAI API surface and injects them from the model
config, so `/v1/audio/speech` only needs `input` (see
`_apply_clone_reference` in `app/main.py`).

### 1. Prepare a reference clip

Qwen3-TTS clones best from a **3–10 second** clip of clean speech — a single
natural phrase cut at a pause. This repo ships with the reference used by
`backend/qwen3-tts.yaml` (`data/script_scarlette_ref.wav`, a ≈4.7 s clip cut
from the first clean phrase of the 8-minute `data/script_scarlette.wav`).
Both files are gitignored (local only — your voice is not committed).

```bash
# The shipped reference is the opening 4.68 s of the 8-minute recording — the
# first clean phrase, cut at its natural pause. It starts at 0:00, so -ss may
# be omitted (or written as -ss 0 -to 4.68).
ffmpeg -y -i data/script_scarlette.wav \
  -t 4.68 \
  -ar 24000 -ac 1 -c:a pcm_s16le \
  data/script_scarlette_ref.wav

# For a new voice, point -i at your recording and trim your own 3-10 s window:
#   ffmpeg -y -i data/my_recording.wav \
#     -ss 00:00:10 -to 00:00:15 \
#     -ar 24000 -ac 1 -c:a pcm_s16le \
#     data/my_voice_ref.wav
```

Transcribe the clip **exactly** (punctuation included). The transcript is
required — Qwen3-TTS's in-context-learning (ICL) clone mode throws
`"Qwen3 voice clone ICL mode requires reference text"` without it:

```text
Today I'm excited to introduce a significant advancement in our software testing capabilities.
```

**Note:** keep the reference ≤ ~10 s; longer input is accepted but can
dilute the timbre. 24 kHz mono 16-bit is the format of the shipped
reference.

### 2. Wire the reference into the model

`backend/qwen3-tts.yaml` already points at the clip above under `meta`:

```yaml
meta:
  family: qwen3_tts
  capabilities: [tts, clone]
  reference_voice: data/script_scarlette_ref.wav   # relative to the repo root
  reference_text: "Today I'm excited to introduce a significant advancement in our software testing capabilities."
```

To clone a different voice, replace `reference_voice` (your clip) and
`reference_text` (its exact transcript), then reload the registry:

```bash
curl -s -X POST localhost:11434/v1/registry/reload
```

### 3. Sample the clone

`scripts/sample-qwen3-tts.sh` synthesizes through the configured voice, or
an ad-hoc reference you pass in:

```bash
# sample the voice configured in backend/qwen3-tts.yaml
./scripts/sample-qwen3-tts.sh "Hello from the cloned voice"
# -> data/qwen3-tts-sample.wav

# override the reference with a local clip (base64-inlined to the server)
./scripts/sample-qwen3-tts.sh \
  --reference-audio data/my_voice_ref.wav \
  --reference-text "The exact words spoken in that clip." \
  --out /tmp/my_clone.wav \
  "Say this in the new voice."
```

The script is a thin wrapper over the OpenAI audio endpoint; the equivalent
`curl` is:

```bash
curl -s localhost:11434/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-tts", "input": "Hello from a cloned voice!"}' \
  -o qwen3tts.wav
```

The default mode relies on the server-injected reference; `-t`/`--text`
sets the text, `-a`/`--reference-audio` + `-T`/`--reference-text` override
the reference, and `-o`/`--out` sets the output. Run
`./scripts/sample-qwen3-tts.sh --help` for every flag.

## API

| Endpoint                                                              | Description                                                                                                                                                        |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `GET /`                                                             | Admin dashboard (the built page in `dashboard/` — overview, role servers, live events, per-model views, one-click load/unload, and the Admin page for the runtime switches; falls back to a tiny inline page when `dashboard/dist/index.html` is absent) |
| `GET /v1/models`                                                    | List models from the registry (OpenAI shape) with live `state`/`loaded`                                                                                        |
| `GET /v1/models/{model}`                                            | One model entry (with live `state`/`loaded`)                                                                                                                   |
| `POST /v1/models/{model}/load`                                      | Preload/warm a model (admin)                                                                                                                                       |
| `POST /v1/models/{model}/unload`                                    | Unload the model resident for this model's role (admin)                                                                                                            |
| `POST /v1/chat/completions`                                         | Chat; `stream: true` for SSE. `X-Pin-Seconds` suppresses idle unload                                                                                           |
| `POST /v1/completions`                                              | Text completions                                                                                                                                                   |
| `POST /v1/responses`                                                | OpenAI Responses API; proxies to llama-server's `/v1/responses` (streaming via `stream: true`). Requires a llama-server build that exposes the responses route |
| `POST /v1/embeddings`                                               | Embeddings; uses the persistent embedding server if configured, otherwise the normal model-swap path                                                               |
| `POST /v1/messages`                                                 | Anthropic Messages API passthrough (llama.cpp speaks it natively; `model` is required as usual)                                                                  |
| `POST /v1/rerank` (also `/v1/reranking`, `/rerank`)             | Rerank documents against a query — served by a `role: llm` reranker entry (launched with `--embedding --pooling rank`); `model` is optional                 |
| `POST /completion`                                                  | llama.cpp native completion with the full option set (token arrays, `n_probs`, `id_slot`, per-request LoRA, …); `stream: true` for SSE                      |
| `POST /tokenize` · `POST /detokenize`                            | Convert between text and tokens (native)                                                                                                                           |
| `POST /apply-template`                                              | Apply the model's chat template without running inference (native)                                                                                                 |
| `POST /infill`                                                      | Fill-in-the-middle completion (native; deprecated upstream)                                                                                                        |
| `GET /props` · `POST /props`                                     | Server/model properties (context size, chat template, modalities); POST changes overridable props (requires `--props` upstream)                                  |
| `GET /slots` · `POST /slots/{id_slot}?action=save\|restore\|erase` | Slot monitoring and KV-cache management (save/restore need `--slot-save-path` upstream)                                                                          |
| `GET /lora-adapters` · `POST /lora-adapters`                     | List and set LoRA adapter scales at runtime                                                                                                                        |

**Native-endpoint model selection.** The llama.cpp native routes
(`/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/infill`,
`/props`, `/slots*`, `/lora-adapters`) and `/v1/rerank` carry no OpenAI
`model` field. llamaswap resolves the backend via ``?model=`` in the query
string, then the currently loaded chat LLM, then the first configured LLM
(booting it on demand). All VRAM guards and `X-Pin-Seconds` apply exactly
as for chat.

| `POST /v1/audio/speech` | TTS (`role: tts`); JSON in, binary audio out. `response_format` (mp3/opus/aac/flac/pcm/wav) is transcoded from WAV internally via ffmpeg |
| `POST /v1/audio/speech/stream` | Streaming TTS: relays audio.cpp's OpenAI-shaped audio SSE (`speech.audio.delta` base64-PCM chunks → `speech.audio.done`) unbuffered; needs a `mode: streaming` backend (e.g. `supertonic-3-stream`) — offline backends get a clear refusal |
| `POST /v1/audio/transcriptions` | ASR (`role: asr`); OpenAI multipart upload → `{"text": ...}`. `response_format` = `json`/`text`/`srt`/`vtt`/`verbose_json` is honoured by the proxy regardless of backend |
| `POST /v1/audio/transcriptions/stream` | Streaming ASR: OpenAI-shaped transcription SSE (`transcript.text.delta` → `transcript.text.done`); `mode: streaming` backends (e.g. `nemotron-asr-stream`, `qwen3-asr-stream`); multipart-only backends refused with 400 |
| `POST /v1/audio/music` | Music generation (`role: music`, e.g. `minimax-music3` via audio.cpp): structured caption + lyrics in, binary WAV out; extras (seed, num_inference_steps, ...) pass through to the backend |
| `POST /v1/video/generations` | Video generation (`role: video`, e.g. `wan-s2v-14b` via ComfyUI): `{"image": <base64\|data:URL\|path>, "audio": <...>, "duration"?, "resolution"?, ...}` in, lip-synced 16 fps binary mp4 out (`response_format: b64_json`/`json` for the metadata JSON instead). Boots the video server on first use; runs for minutes |
| `POST /v1/audio/translations` | ASR translate-to-English (whisper.cpp supports via a `translate` form field; others pass through). Same `response_format` normalisation as transcriptions |
| `GET /v1/audio/voices` | List TTS voices; `?model=<id>` selects/boots a specific backend — supertonic-3 reports built-ins F1..F5/M1..M5, clone models grow cached/voice-dir lists |
| `POST /v1/registry/reload` | Re-read `backend/*.yaml` (admin) |
| `GET /v1/registry/info` | Registry summary: roles, VRAM ranking, warnings, degraded conditions |
| `GET /admin/settings` | The runtime-editable switches: current values, env baseline, stored overrides, field specs, and the boot-only settings (admin) |
| `PUT /admin/settings` | Change switches while the proxy runs (admin): applies immediately, persists to `data/runtime-settings.json`, and survives restarts. Unknown keys, wrong types, and out-of-range values are refused with 400 |
| `POST /admin/settings/reset` | Drop every runtime override — the switches return to what the environment defines (admin) |
| `POST /v1/reset` | Unload everything — chat LLM, TTS/ASR audio servers, the image, music, and video servers, and the persistent embedding server (admin). Returns the full post-reset `/health` snapshot; each backend boots again on its next request |
| `GET /health` | Proxy, chat llama-server, embedding, TTS/ASR, image, music, and video status, plus registry warnings/degraded |
| `GET /metrics` | Prometheus text metrics (load/unload/swap counts, durations, failures, HTTP requests, recovered tool calls, context-overflow trims, token usage, per-request prefill/decode tok/s) |
| `GET /v1/events` | Server-sent events (`model_loaded` / `model_unloaded` / `swap` / `load_failed` / `settings_updated`) |
| `GET /api/version` | Ollama version probe (`{"version": "0.5.0"}`) |
| `GET /api/tags` | Ollama-compatible model list (one entry per registry model, with `size`, `digest`, `details`) |
| `GET /api/ps` | Ollama-compatible running-models list (chat LLM, embedding, TTS/ASR, image, music, and video that are resident now, with `expires_at` from the idle unloader) |
| `POST /api/show` | Ollama model metadata: `details`, `model_info` (context length), `capabilities`, `modified_at` |
| `POST /api/chat` | Ollama chat adapter; NDJSON stream by default (`"stream": false` for one JSON object). Supports `messages`, `images` (base64), `tools`, `format`, and common `options` |
| `POST /api/generate` | Ollama generate adapter around `prompt`/`system`/`images`; NDJSON stream by default; `raw` uses `/v1/completions` |
| `POST /api/embed` | Ollama embeddings (`input` string or array) via the persistent embedding server |
| `POST /api/embeddings` | Legacy Ollama single embedding (`prompt` or `input`) |

### Examples

```bash
# list models
curl -s localhost:11434/v1/models | jq

# Ollama-compatible: list models (tags), running models (ps), version
curl -s localhost:11434/api/tags | jq
curl -s localhost:11434/api/ps | jq
curl -s localhost:11434/api/version | jq

# Ollama-compatible chat (NDJSON stream by default)
curl -N localhost:11434/api/chat -d '{
  "model": "qwen3.5-9b",
  "messages": [{"role": "user", "content": "Say hello in one word."}]
}' | jq -c .

# Ollama-compatible generate (add "stream": false for one JSON object)
curl -s localhost:11434/api/generate -d '{
  "model": "qwen3.5-9b",
  "prompt": "Say hello in one word.",
  "stream": false
}' | jq

# Ollama-compatible embeddings
curl -s localhost:11434/api/embed -d '{
  "model": "octen-embedding-0.6b",
  "input": ["hello", "world"]
}' | jq

# OpenAI Responses API (non-streaming)
curl -s localhost:11434/v1/responses -d '{
  "model": "qwen3.8-27b",
  "input": "Say hello in one word."
}'

# chat (non-streaming) — first call loads the model (can take minutes)
curl -s localhost:11434/v1/chat/completions -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Say hello in one word."}],
  "max_tokens": 32
}'

# streaming
curl -N localhost:11434/v1/chat/completions -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Count to five."}],
  "stream": true
}'

# switch model — the proxy swaps the backend for you
curl -s localhost:11434/v1/chat/completions -d '{
  "model": "qwen3.6-35b",
  "messages": [{"role": "user", "content": "Who are you?"}],
  "max_tokens": 64
}'

# vision
curl -s localhost:11434/v1/chat/completions -d '{
  "model": "qwen3.6-35b-vision",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What do you see?"},
    {"type": "image_url", "image_url": {"url": "http://.../cat.jpg"}}
  ]}]
}'

# embeddings — served by the persistent embedding server
curl -s localhost:11434/v1/embeddings -d '{
  "model": "octen-embedding-0.6b",
  "input": "hello world"
}'

# llama.cpp native — tokenize/detokenize round-trip (no model field needed;
# add ?model=<id> to target a specific LLM, else the resident one is served)
curl -s localhost:11434/tokenize -d '{"text": "hello world"}'
curl -s localhost:11434/detokenize -d '{"tokens": [15339, 1917]}'

# llama.cpp native — server/model properties and slot monitoring
curl -s localhost:11434/props | jq '.default_generation_settings.n_ctx'
curl -s 'localhost:11434/slots?id_slot=0' | jq '.[0] | {id, state, model}'

# llama.cpp native — raw completion (streams SSE like the OpenAI routes)
curl -sN localhost:11434/completion -d '{
  "prompt": "Building a website can be done in 10 simple steps:",
  "n_predict": 64,
  "stream": true
}'

# rerank — served by a role: llm reranker (bge-reranker-v2-m3 style,
# launched with --embedding --pooling rank)
curl -s localhost:11434/v1/rerank -d '{
  "model": "bge-reranker-v2-m3",
  "query": "What is a panda?",
  "documents": ["A panda is a bear", "A panda is not a car"]
}'

# TTS — boots on first use, then idle-unloads like the chat LLM (audio.cpp / outetts)
curl -s localhost:11434/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "outetts", "input": "Hello from llamaswap!", "voice": "af_sky"}' \
  -o out.wav

# TTS — switch to another audio.cpp backend per request (voice_id = preset voice)
curl -s localhost:11434/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "supertonic-3", "input": "Hello!", "voice": "F1"}' \
  -o supertonic.wav

# TTS — Supertonic preset voices: F1..F5, M1..M5 (31 languages)
curl -s localhost:11434/v1/audio/voices

# qwen3-tts is the Qwen3-TTS 12Hz 0.6B *Base* variant: a voice-clone model
# with no preset voices. llamaswap injects the reference clip + transcript
# configured in backend/qwen3-tts.yaml (data/script_scarlette_ref.wav), so a
# plain OpenAI `input` is all you send — see "Voice cloning with Qwen3-TTS".
curl -s localhost:11434/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-tts", "input": "Hello from a cloned voice!"}' \
  -o qwen3tts.wav

# ASR — multipart upload; the `model` field picks the ASR backend and
# llamaswap swaps it in transparently (whisper.cpp vs audio.cpp qwen3-asr / nemotron-asr)
curl -s localhost:11434/v1/audio/transcriptions \
  -F 'model=whisper-asr' -F 'file=@speech.wav' -F 'response_format=json'

# same upload, different backend — llamaswap stops whisper-server and
# starts audio.cpp qwen3-asr, then forwards the file internally
curl -s localhost:11434/v1/audio/transcriptions \
  -F 'model=qwen3-asr' -F 'file=@speech.wav'

# Nemotron 3.5 ASR Streaming 0.6B — 40 language-locales, punctuation/
# capitalization, automatic language detection (audio.cpp json_path dialect)
curl -s localhost:11434/v1/audio/transcriptions \
  -F 'model=nemotron-asr' -F 'file=@speech.wav' -F 'response_format=json'

# image generation — boots sd-server on first use, then idle-unloads;
# returns {created, data:[{b64_json}]} (decode b64 to save the PNG)
curl -s localhost:11434/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "flux-schnell", "prompt": "a cat piloting a tiny spaceship", "size": "1024x1024", "n": 1}'

# Qwen-Image 2.1 — same endpoint, different backend (swaps FLUX out)
curl -s localhost:11434/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen-image-2.1-uc", "prompt": "a red bicycle leaning on a brick wall", "size": "512x512"}'

# music generation (MiniMax Music 3 via audio.cpp) — caption + lyrics in,
# binary WAV out (unload_on_music frees the whole GPU before it loads).
# Use the official MiniMax structured caption + capitalized section tags on
# their own lines: with a loose caption the AR stage drifts to Chinese vocals.
curl -s localhost:11434/v1/audio/music \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "minimax-music3",
    "input": "Genre: pop rock. BPM: 128. Key: E major. Bright, energetic, polished studio production. Vocals: clear male lead, English vocal language. Arrangement: clean drums, crisp rhythm guitars, wide stereo choruses.",
    "lyrics": "[Verse]\nCity lights are shining low\n[Chorus]\nTurn it up and let it fly",
    "duration": 30,
    "seed": 7,
    "response_format": "wav"
  }' -o song.wav

# video generation (Wan2.2-S2V-14B via ComfyUI, baked into this image —
# see "Video generation in Docker"): first frame + driving audio in,
# lip-synced 16 fps mp4 out. image/audio accept base64, data: URLs, or
# paths visible INSIDE the container (base64 is the safe one). duration is
# rounded to whole generation chunks (one chunk = 80 frames = 5.0 s at
# 16 fps, the shortest legal take); the response's duration_sec is the
# actual length — trim in the cut stage. For film-kit sung takes, audio is
# the lead-vocal stem cut to exactly the take's length (whole seconds,
# ~0.7 s of silence first); drafts can opt into the 4-step Lightning LoRA.
AUDIO_B64=$(base64 -w0 speech.wav)
IMAGE_B64=$(base64 -w0 portrait.png)
curl -s localhost:11434/v1/video/generations \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"wan-s2v-14b\",
    \"image\": \"$IMAGE_B64\",
    \"audio\": \"$AUDIO_B64\",
    \"prompt\": \"a person talking to the camera, subtle head movement\",
    \"duration\": 5,
    \"resolution\": \"480p\",
    \"seed\": 12345
  }" -o take.mp4

# ... or the metadata JSON instead of the binary:
curl -s localhost:11434/v1/video/generations \
  -H 'Content-Type: application/json' \
  -d "{\"image\": \"$IMAGE_B64\", \"audio\": \"$AUDIO_B64\", \"duration\": 5, \"response_format\": \"json\"}" | jq 'del(.video)'
# -> {width, height, fps: 16, frames, duration_sec, seed, chunks,
#     chunk_length, steps, cfg, elapsed_sec, model}

# FAST DRAFTS: the Lightning 4-step distill LoRA (downloaded by deploy.sh;
# s2v-lora-rank64). Per-request opt-in only — the default path never
# touches it (finals keep the full 20 steps). Note: the LoRA was not
# trained for S2V upstream; expect motion/quality loss — previews and
# pacing checks, then re-render keepers in full quality.
curl -s localhost:11434/v1/video/generations \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"wan-s2v-14b\", \"image\": \"$IMAGE_B64\", \"audio\": \"$AUDIO_B64\", \"duration\": 5, \"resolution\": \"480p\", \"lora\": \"lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors\", \"lora_strength\": 1.0, \"steps\": 4, \"cfg\": 1.0}" \
  -o draft.mp4
```

**Ollama compatibility notes.** Any client that speaks the Ollama API should
work against `:11434`: `GET /api/tags`, `/api/ps`, `/api/version`,
`POST /api/show`, `/api/chat`, `/api/generate`, `/api/embed` and legacy
`/api/embeddings` are implemented. `/api/chat` and `/api/generate` stream
NDJSON by default (`"stream": false` returns one JSON object), accept
`images` as base64 strings, `tools`, `format`, and the common `options`
(`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `num_predict`,
`presence_penalty`, `frequency_penalty`, `repeat_penalty`, ...). Models are
the ones defined in `backend/*.yaml`; Ollama model-management endpoints
(`/api/pull`, `/api/create`, `/api/delete`, `/api/copy`, `/api/push`) and
per-request `num_ctx`/`keep_alive`/`template`/`suffix` are not implemented
because the model and its context are fixed at launch time.

OpenAI SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")
resp = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)

emb = client.embeddings.create(
    model="octen-embedding-0.6b",
    input="hello world",
)
print(emb.data[0].embedding[:8])

# TTS
with client.audio.speech.with_streaming_response.create(
    model="outetts", voice="af_sky", input="Hello from llamaswap",
) as resp:
    resp.stream_to_file("out.wav")

# ASR — swap backends per request via the `model` field
with open("speech.wav", "rb") as fh:
    tr = client.audio.transcriptions.create(
        model="whisper-asr", file=fh, response_format="json",
    )
    print(tr.text)

# image generation
img = client.images.generate(
    model="qwen-image-2.1-uc",
    prompt="a cat piloting a tiny spaceship",
    size="1024x1024",
)
open("cat.png", "wb").write(base64.b64decode(img.data[0].b64_json))

# music generation (no OpenAI SDK surface — plain JSON endpoint)
import requests
r = requests.post("http://localhost:11434/v1/audio/music", json={
    "model": "minimax-music3",
    "input": "A bright pop rock song with clean drums and a clear male vocal.",
    "lyrics": "[verse] City lights are shining low.\n[chorus] Turn it up and let it fly.",
    "duration": 30,
})
open("song.wav", "wb").write(r.content)

# video generation (the image's video layer, same port)
import base64, requests
r = requests.post("http://localhost:11434/v1/video/generations", json={
    "model": "wan-s2v-14b",
    "image": base64.b64encode(open("portrait.png", "rb").read()).decode(),
    "audio": base64.b64encode(open("speech.wav", "rb").read()).decode(),
    "duration": 5,
    "resolution": "480p",
})
r.raise_for_status()
open("take.mp4", "wb").write(r.content)
```

## Authentication, metrics & operations

**Auth (optional).** Set `LLAMASWAP_API_KEY` to require
`Authorization: Bearer <key>` (or `X-Api-Key`) on every `/v1/*` request and
the `/` dashboard; set `LLAMASWAP_ADMIN_KEY` to gate the admin endpoints
(`/v1/reset`, `/v1/registry/reload`, `/v1/models/{model}/load|unload`,
`/admin/settings*`) behind
a separate key (falls back to `api_key`). `/health` and `/metrics` stay open
for probes and Prometheus scraping — firewall them if exposed beyond
localhost.

**Runtime settings (no redeploy for the switches).** The dashboard's Admin
page (`GET`/`PUT /admin/settings`) changes the proxy's switches while it
runs — the VRAM guards, per-role idle-unload windows, tool-call reconcile,
context trim, max concurrency, and the log level — so tuning no longer
means editing env vars and recreating the container. Changes apply to the
running process immediately and persist to `data/runtime-settings.json`
(on the compose files' `data/` volume, so they survive recreation; move it
with `LLAMASWAP_OVERRIDES_FILE`). A value that merely restates the
environment baseline is dropped from the file, `POST /admin/settings/reset`
returns everything to the env defaults, and the settings change is echoed
on the `/v1/events` stream as `settings_updated`. Boot-time facts (ports,
timeouts, temp dirs, keys) stay env-only — the Admin page shows them
read-only (screenshot: "The dashboard at a glance" above).

**Observability.** `GET /metrics` exposes Prometheus text counters
(model loads/unloads/swaps, load durations, load failures, HTTP requests by
route/status, tool-call outcomes, context-overflow trims, token usage by
model, and per-request prefill/decode token rates). Token usage comes as
two counter families:
`llamaswap_tokens_session_total` counts since proxy start (resets on
restart), and `llamaswap_tokens_total` the total since installation
(session + SQLite-persisted totals, surviving restarts and container
recreation) — e.g.

    llamaswap_tokens_session_total{model="qwen3.5-9b",direction="input"} 1054
    llamaswap_tokens_total{model="qwen3.5-9b",direction="input"} 1793

Scrape with any Prometheus (`/metrics` is unauthenticated, like `/health`):

    scrape_configs:
      - job_name: llamaswap
        static_configs:
          - targets: ["llamaswap-host:11434"]  # LLAMASWAP_PORT (9090 also published)

`GET /v1/events` streams `model_loaded` / `model_unloaded` /
`swap` / `load_failed` as server-sent events. `LLAMASWAP_LOG_JSON=true` emits
one JSON object per log line for log shippers. Access-log lines for the
polling endpoints (`/health`, `/v1/models`, `/metrics`,
`/v1/registry/info`, plus open-webui's `/api/tags` and `/api/v1/models`)
are suppressed so they don't drown the docker logs — every other request
still logs one INFO line.

**Preload / unload.** `POST /v1/models/{model}/load` warms a model ahead of
time (so the first real request is instant); `POST /v1/models/{model}/unload`
frees its role. Any chat/audio/image request can also carry the
`X-Pin-Seconds: <n>` header to keep the just-loaded model resident for `n`
seconds, overriding the idle-unload timer.

**Registry validation.** On load (and `/v1/registry/reload`), the registry
rejects duplicate model names, cross-role listen-port collisions (two
*different* roles on one port), and unknown `request_format` values; it
emits warnings for missing binaries and a `degraded` notice when no chat
LLM has a known VRAM estimate (weights missing / no `meta.vram_gb`), which
is surfaced in `/health`, `/v1/registry/info`, and `GET /metrics`
(`llamaswap_status`).

**Backpressure.** Set `LLAMASWAP_MAX_CONCURRENCY` to cap in-flight requests;
when exceeded the proxy answers `429` with a `Retry-After` rather than
piling up on a slow model load.

**Tool-call recovery.** A chat backend that parses `<tool_call>` blocks validates the
name against the tools the request declared, and when the model writes a
name that was not declared it leaves the block in the answer as text
(Strata reports it as `strata_rejected_tool_calls`) — the agent loop sees
prose, no call, and spends the turn re-reading files. The common cause is
prefix drift: clients such as opencode register MCP tools as
`<serverName>_<toolName>`, so a server whose tools are already called
`unity_*` is declared as `unity_unity_list_instances` while the project's
own docs tell the model `unity_list_instances`. `app/tool_reconcile.py`
maps such a call onto a declared tool when exactly one fits and re-emits it
as a normal `tool_calls` entry, for both `/v1/chat/completions` modes
(the streaming path appends the reconciled delta just before the events
that end the stream, so reasoning still streams at full speed). Nothing is
invented and no text is rewritten: `reconciled` is the only outcome that
executes anything, while `ambiguous` / `unmatched` are counted
(`llamaswap_tool_call_reconciliations_total{model=,outcome=}`) and left to
the agent. Set `LLAMASWAP_TOOL_RECONCILE=false` to disable, and raise
`LLAMASWAP_TOOL_RECONCILE_MIN_RATIO` (default `0.75`) to stop trusting
fuzzy name matches. The Ollama `/api/chat` adapter and the native
llama.cpp routes are not rewritten.

**Context-window overflow trim.** Chat backends refuse any prompt that
leaves no room for an answer (strata: *"request exceeds the context window:
prompt (N tokens) leaves no room to answer in the context (M)"*; llama-server
wording similarly), so an agent conversation that grows past `n_ctx` fails
on every turn forever. When the upstream error names both counts,
llamaswap drops the oldest droppable turns — whole tool-call turns, never
the leading system block or the last message, one short marker noting the
drop — and retries upstream instead of dead-ending the client with the
400. The upstream's own token counts decide how much to drop, and the
retry is bounded (three trim rounds per request). Disabled passes the 400
through unchanged: `LLAMASWAP_CONTEXT_TRIM=false`, and
`LLAMASWAP_CONTEXT_TRIM_MARGIN` (default `1024`) reserves completion room.
Retried requests are counted in
`llamaswap_context_trims_total{model=,outcome=}`.

**Token usage accounting.** Every proxied chat/completion response counts
its input and output tokens per model, exposed as two counter families on
`GET /metrics`: `llamaswap_tokens_session_total{model=,direction=input|output}`
covers the current proxy run, and `llamaswap_tokens_total{model=,direction=}`
accumulates across restarts in a small SQLite database
(`data/llamaswap_tokens.db`,
path override via `LLAMASWAP_TOKENS_DB`, mounted into the container by the
compose files) — written in debounced batches and flushed at shutdown, so
totals survive restarts and container recreation. Exact counts come from
the upstream `usage` object when the backend provides one (strata always;
llama-server for non-streaming, and for streams only when the request sets
`stream_options.include_usage`); otherwise a chars/4 estimate of the
request messages and the streamed text, the same estimator the overflow
trim uses. Embeddings, TTS/ASR, image, and music traffic is not counted.

**Per-request token rates.** When a backend reports its own timing for a
response, the proxy records the prefill (prompt-eval) and decode tok/s per
model on three gauge families on `GET /metrics`:
`llamaswap_last_prefill_tps{model=}` / `llamaswap_last_decode_tps{model=}`
hold the latest request's rates, and
`llamaswap_token_rate_tps{model=,direction=input|output,stat=max|min}` the
highest / lowest single-request rate seen since proxy start. Rates are read
from a llama.cpp-style `timings` object (`prompt_per_second` /
`predicted_per_second`) or an exl3-style `usage` object
(`prompt_tokens_per_sec` / `completion_tokens_per_sec`), on streamed and
non-streamed responses alike; a backend that reports no timing contributes
nothing (a missing timing is never recorded as a zero rate). The dashboard's
model page and the overview's models table surface the same numbers.

## Notes

- The embedding server boots on first use by default, like the chat LLM,
  TTS/ASR, and image servers, which always start on first use instead of
  booting with the proxy. If it fails to start, the proxy still starts
  and reports the embedding state in `/health`. Set
  `LLAMASWAP_EMBEDDING_AUTO_START=true` to launch it with the proxy and
  keep it resident.
- Requesting a "big" chat LLM (anything other than the smallest by
  weights-file size) unloads any running TTS/ASR servers first to free
  VRAM — the embedding server is left running. Disable with
  `LLAMASWAP_UNLOAD_AUDIO_ON_BIG_LLM=false` (then the
  `LLAMASWAP_AUDIO_VRAM_GUARD` downgrade applies instead).
- While a "big" chat LLM (anything other than the smallest by
  weights-file size) is loaded, the proxy answers `/v1/audio/speech`,
  `/v1/audio/speech/stream`, `/v1/audio/transcriptions` and
  `/v1/audio/translations` with `409` and a message telling you to unload
  the chat model first. This is the inverse of
  `LLAMASWAP_AUDIO_VRAM_GUARD`, and it only blocks *new* requests — an
  audio server that was already resident keeps running until its idle
  timeout. Disable with `LLAMASWAP_BLOCK_AUDIO_ON_BIG_LLM=false`.
- The chat LLM, TTS/ASR, and image servers are stopped after
  `LLAMASWAP_IDLE_UNLOAD_SECONDS` with no requests (`/health` shows
  `idle_seconds`); only the embedding server stays up. Switching between
  backends of the same role (e.g. `whisper-asr` ↔ `qwen3-asr`) stops the
  previous server and starts the requested one — a few seconds.
- Image generation is guarded the same way: a `/v1/images/*` request stops
  the chat LLM, TTS/ASR, and embedding servers first — freeing the whole
  GPU — so FLUX fits; and any chat or TTS/ASR request stops the image
  server. Toggles: `LLAMASWAP_UNLOAD_ON_IMAGE`,
  `LLAMASWAP_UNLOAD_IMAGE_ON_LLM`, `LLAMASWAP_UNLOAD_IMAGE_ON_AUDIO`.
- `/v1/audio/speech` returns whatever the backend returns (audio.cpp
  returns WAV; Kokoro-FastAPI would return mp3 — the proxy passes the
  `Content-Type` through) **unless** the request asks for a different
  `response_format`, in which case llamaswap transcodes the WAV to
  mp3/opus/aac/flac/pcm locally with `ffmpeg` (falls back to WAV if
  `ffmpeg` is not installed).
- Transcriptions always honour `response_format` (json/text/srt/vtt/
  verbose_json): whisper.cpp renders these natively, audio.cpp backends get
  the conversion done inside the proxy, so clients see plain-OpenAI output
  whichever `model:` is selected. `srt`/`vtt` on a backend without timing
  data degrade to plain text.
- Whisper.cpp's whisper-server needs `ffmpeg` for `--convert` (ships in the
  Docker image). The first ASR request after boot loads the model.
- Chat model first request loads it (13 GB → VRAM); expect 1–3 minutes.
  Subsequent requests for the *same* model are instant.
- Switching back and forth re-loads the model each time (that is the
  price of one-model-at-a-time on 16 GB VRAM).
- If a chat model cannot load while embeddings are running, the embedding
  server is stopped and the chat load is retried once. If the retry
  succeeds, embeddings are relaunched in the background; if it fails, the
  error is returned and embeddings remain stopped until a later successful
  chat load or an embedding request restarts them.
- Model load failures are surfaced as `503` with the last llama-server
  log lines in the server console; the proxy stays up.
- A chat backend's output (stdout AND stderr — Strata's server logs to
  stdout, llama-server to stderr) is mirrored to the proxy log as
  `llama-server[<model>]: ...`; embedding server lines are tagged
  `llama-server[embed <model>]: ...`.

## Utilization and logs

  ![llama-server starting with the CUDA backend](docs/images/llama-server-cuda.png)
