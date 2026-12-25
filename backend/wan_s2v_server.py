"""Wan2.2-S2V audio-driven video backend for llamaswap (role: video).

A thin FastAPI wrapper that manages a ComfyUI subprocess and exposes the
generic ``POST /v1/tasks/run`` task dialect audio.cpp uses, so llamaswap's
``/v1/video/generations`` route (a ``_route_music`` sibling) can proxy to it
with nothing but a timeout override:

    POST /v1/tasks/run
    {"model": "<registry name>",
     "request": {
        "image":  "<file path | data:URL | base64>",   # first frame (required)
        "audio":  "<file path | data:URL | base64>",   # driving speech/song (required)
        "prompt": "...",             # optional scene/action description
        "negative_prompt": "...",    # optional (sensible Wan default baked in)
        "duration": 5.0,             # seconds -> chunk count (also: duration_sec)
        "chunks": 1,                 # OR explicit chunk count (wins over duration)
        "width": 832, "height": 480, # multiples of 16 (also: resolution "480p"/"720p")
        "steps": 20, "cfg": 6.0, "seed": 12345,
        "chunk_length": 77,
        "lora": "lightx2v_..._rank64_bf16.safetensors",  # optional distill
        "lora_strength": 1.0}}                           #   (4-step fast path)
    -> 200 {"video": "<base64 mp4>", "width", "height", "fps": 16,
            "frames", "duration_sec", "seed", "chunks", "elapsed_sec", "model"}
    -> error: {"error": {"message": "...", "type": "..."}} with a 4xx/5xx status

The graph is the official ComfyUI Wan2.2-S2V template (comfy.org hub
"wan2-2-s2v-audio-driven-video-generation") with the safetensors loaders
swapped for ComfyUI-GGUF loaders:

  UnetLoaderGGUF -> ModelSamplingSD3(shift 8) -> KSampler per chunk
  CLIPLoaderGGUF(umt5, type "wan") -> CLIPTextEncode pos/neg
  VAELoader(wan_2.1_vae) ; AudioEncoderLoader(staged wav2vec2) -> AudioEncoderEncode(LoadAudio)
  chunk 0: WanSoundImageToVideo -> KSampler
  chunk k: WanSoundImageToVideoExtend(video_latent = concat(..., prev chunk))
           -> KSampler -> LatentConcat(dim t, prev full, new chunk)
  first-frame fix (template's "stupid hack" against the VAE overbaking the
  first frame): LatentCut(first latent) -> LatentConcat(dup, full) ->
  VAEDecode -> ImageFromBatch(batch_index = n_chunks) drops the baked frames.
  CreateVideo(fps 16, audio = full input audio) -> SaveVideo(mp4)

Frame math (16 fps, chunk_length 77): each chunk is latent_t = 20 -> the
concatenated latent decodes to 80*n+1 frames; the first-frame fix + skip
leaves 79*n+1 output frames (n=1 -> 80 frames = 5.0 s). The model needs at
least 73 frames per chunk, so ~5 s is the shortest possible take; requests
shorter than that still produce one chunk (trim in the cut stage). Audio is
bucketed per chunk by the node itself (frame_offset = latent_t*4 per chunk),
so chunks must run in order — ComfyUI's queue guarantees that within one
prompt graph.

The bundled wav2vec2 audio encoder (Wan-AI/Wan2.2-S2V-14B's
wav2vec2-large-xlsr-53-english/model.safetensors) is HuggingFace
Wav2Vec2ForCTC format; ComfyUI's loader would silently half-load it
(strict=False). This server CONVERTS it at startup into ComfyUI's
audio_encoders layout (see _convert_audio_encoder) and stages the result
into <ComfyUI>/models/audio_encoders/.

Lifecycle: launched by RoleServerManager like every other backend —
``--host/--port`` are appended and always win; SIGTERM (idle unload) shuts
uvicorn down, whose lifespan terminates the ComfyUI child (VRAM freed).
The wrapper's own /health only answers 200 once ComfyUI is serving, so the
manager's readiness probe gates on the whole stack.

Args (besides --host/--port):
  --comfyui-dir      ComfyUI checkout (default /opt/ComfyUI)
  --models-root      shared model root (default /opt/models)
  --unet-gguf        Wan2.2-S2V GGUF (abs path, or relative to --models-root)
  --clip-gguf        umt5-xxl encoder GGUF (abs, or relative to --models-root)
  --vae              wan_2.1 VAE safetensors (abs, or relative to --models-root)
  --audio-encoder    wav2vec2 DIRECTORY (abs, or relative to --models-root)
  --loras-dir        distill-LoRA DIRECTORY (published to ComfyUI 'loras')
  --lora             default distill LoRA file name (request 'lora' wins;
                     absent everywhere = the quality path, no LoRA)
  --lora-strength    LoRA strength (default 1.0)
  --comfyui-port     ComfyUI port (default: first free 127.0.0.1 port)
  --timeout          per-generation budget in seconds (default 3000)
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import socket
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("wan-s2v")

# ---------------------------------------------------------------------------
# Defaults (Wan2.2-S2V official + QuantStack GGUF workflow)
# ---------------------------------------------------------------------------

DEFAULT_PROMPT = (
    "The person in the image speaks naturally, lips moving in sync with the "
    "audio, with subtle head movements, natural blinking and realistic hand "
    "gestures. The camera is static."
)
# QuantStack's workflow negative prompt (Chinese — what the model was tuned
# against; keep verbatim).
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
FPS = 16
CHUNK_LENGTH = 77          # official default; model needs >= 73 frames/chunk
DEFAULT_WIDTH, DEFAULT_HEIGHT = 832, 480
RESOLUTIONS = {"480p": (832, 480), "720p": (1280, 720)}
STAGED_ENCODER_NAME = "wav2vec2-large-xlsr-53-english.safetensors"
GENERATION_TIMEOUT = 3000.0  # seconds; llamaswap's proxy timeout must exceed this
COMFY_READY_TIMEOUT = 300.0  # seconds to wait for the ComfyUI boot probe


def log(msg: str) -> None:
    # stderr: llamaswap tails the backend's stderr into its own log.
    print(f"[wan-s2v] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Audio-encoder conversion (HF Wav2Vec2ForCTC -> ComfyUI audio_encoders)
# ---------------------------------------------------------------------------

def _expected_encoder_keys(num_layers: int = 24) -> set[str]:
    """Every key ComfyUI's Wav2Vec2Model (large config) loads by name."""
    keys: set[str] = set()
    for i in range(7):  # ConvFeatureEncoder: 7 LayerNormConv blocks
        keys.add(f"feature_extractor.conv_layers.{i}.conv.weight")
        keys.add(f"feature_extractor.conv_layers.{i}.conv.bias")
        keys.add(f"feature_extractor.conv_layers.{i}.layer_norm.weight")
        keys.add(f"feature_extractor.conv_layers.{i}.layer_norm.bias")
    keys.add("feature_projection.layer_norm.weight")
    keys.add("feature_projection.layer_norm.bias")
    keys.add("feature_projection.projection.weight")
    keys.add("feature_projection.projection.bias")
    keys.add("masked_spec_embed")
    keys.add("encoder.pos_conv_embed.conv.weight_g")
    keys.add("encoder.pos_conv_embed.conv.weight_v")
    keys.add("encoder.pos_conv_embed.conv.bias")
    keys.add("encoder.layer_norm.weight")
    keys.add("encoder.layer_norm.bias")
    for i in range(num_layers):
        p = f"encoder.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            keys.add(f"{p}.attention.{proj}.weight")
            keys.add(f"{p}.attention.{proj}.bias")
        keys.add(f"{p}.layer_norm.weight")
        keys.add(f"{p}.layer_norm.bias")
        keys.add(f"{p}.feed_forward.intermediate_dense.weight")
        keys.add(f"{p}.feed_forward.intermediate_dense.bias")
        keys.add(f"{p}.feed_forward.output_dense.weight")
        keys.add(f"{p}.feed_forward.output_dense.bias")
        keys.add(f"{p}.final_layer_norm.weight")
        keys.add(f"{p}.final_layer_norm.bias")
    return keys


# HF -> ComfyUI renames, applied after stripping the "wav2vec2." prefix.
_ENCODER_RENAMES = {
    "self_attn": "attention",
    "self_attn_layer_norm": "layer_norm",
    "fc1": "feed_forward.intermediate_dense",
    "fc2": "feed_forward.output_dense",
}
# HF keys with no ComfyUI counterpart (CTC head, quantizer, rel-attention
# positional bias) — dropped, ComfyUI loads with strict=False anyway.
_ENCODER_DROP_PREFIXES = ("proj_out.", "lm_head.", "quantizer.", "wav2vec2.")


def _convert_audio_encoder(src: Path, dst: Path) -> None:
    """Convert the bundled HF wav2vec2 checkpoint to ComfyUI's layout.

    The Wan-AI repo ships ``model.safetensors`` in HuggingFace
    Wav2Vec2ForCTC format (keys prefixed ``wav2vec2.``). ComfyUI's
    ``load_audio_encoder_from_sd`` only strips that prefix and loads with
    ``strict=False`` — the transformer layers (self_attn/fc1/fc2 naming)
    would silently stay at random init. Map the names onto ComfyUI's
    Wav2Vec2Model module tree, validate every required key is present, cast
    to fp16 (the official Comfy-Org encoder file is fp16 too) and write the
    single staged file.
    """
    import torch  # heavy: imported lazily so --help stays fast
    from safetensors.torch import load_file, save_file

    log(f"converting audio encoder {src} -> {dst}")
    sd = load_file(str(src))
    out: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    for key, tensor in sd.items():
        if key.startswith("wav2vec2."):
            key = key[len("wav2vec2."):]
        if any(key.startswith(p) for p in _ENCODER_DROP_PREFIXES):
            dropped.append(key)
            continue
        # self_attn.pos_bias_u/v have no ComfyUI counterpart (its attention
        # uses optimized_attention_masked without relative-position bias).
        if ".pos_bias_u" in key or ".pos_bias_v" in key:
            dropped.append(key)
            continue
        new_key = f".{key}"
        for old, new in _ENCODER_RENAMES.items():
            # Replace the module segment only (".self_attn." -> ".attention.",
            # trailing ".fc1." -> ".feed_forward.intermediate_dense.", ...).
            # The patterns are disjoint, so applying them all in order is
            # safe even when a key needs exactly one rename.
            new_key = new_key.replace(f".{old}.", f".{new}.")
        new_key = new_key[1:]
        if new_key.startswith(_ENCODER_DROP_PREFIXES):
            dropped.append(key)
            continue
        if tensor.is_floating_point():
            tensor = tensor.to(torch.float16)
        out[new_key] = tensor.contiguous()

    missing = _expected_encoder_keys() - set(out)
    if missing:
        sample = ", ".join(sorted(missing)[:8])
        raise RuntimeError(
            f"audio encoder conversion: {len(missing)} required key(s) missing "
            f"from {src.name} (e.g. {sample}); is this the Wan2.2-S2V "
            "wav2vec2-large-xlsr-53-english checkpoint?"
        )
    unexpected = set(out) - _expected_encoder_keys()
    if unexpected:
        log(f"warning: {len(unexpected)} unmapped key(s) kept anyway: "
            f"{', '.join(sorted(unexpected)[:6])}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst), metadata={"format": "pt"})
    log(f"audio encoder ready: {dst} ({dst.stat().st_size / 2**20:.0f} MiB, "
        f"{len(dropped)} HF-only key(s) dropped)")


# ---------------------------------------------------------------------------
# extra_model_paths.yaml (points ComfyUI at the shared /opt/models tree)
# ---------------------------------------------------------------------------

def _write_extra_model_paths(comfyui_dir: Path, models_root: Path,
                             unet_gguf: Path, clip_gguf: Path, vae: Path,
                             loras_dir: Optional[Path] = None) -> Path:
    """Write <comfyui>/extra_model_paths.yaml mapping the shared model root.

    ComfyUI reads this file at import time; the wrapper rewrites it on every
    boot so the YAML's --unet-gguf/--clip-gguf/--vae args stay the single
    source of truth. ``audio_encoders`` deliberately stays on ComfyUI's
    default dir: the converted single-file encoder is staged there (the raw
    HF directory must NOT be listed — its model.safetensors would be
    listable but load as garbage). ``loras`` lists the distill-LoRA
    directory when --loras-dir is configured (request-level "lora" needs
    ComfyUI to see the files).
    """
    def rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(models_root.resolve()))
        except ValueError:
            return str(p)  # absolute path outside the models root

    path = comfyui_dir / "extra_model_paths.yaml"
    text = (
        "# Managed by backend/wan_s2v_server.py — rewritten on every boot.\n"
        "wan_s2v:\n"
        f"    base_path: {models_root}\n"
        f"    unet: {rel(unet_gguf.parent)}\n"
        f"    diffusion_models: {rel(unet_gguf.parent)}\n"
        f"    clip: {rel(clip_gguf.parent)}\n"
        f"    text_encoders: {rel(clip_gguf.parent)}\n"
        f"    vae: {rel(vae.parent)}\n"
    )
    if loras_dir is not None:
        text += f"    loras: {rel(loras_dir)}\n"
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------
# ComfyUI subprocess
# ---------------------------------------------------------------------------

class ComfyUI:
    """The ComfyUI child process + the HTTP client that talks to it."""

    def __init__(self, comfyui_dir: Path, port: int):
        self.comfyui_dir = comfyui_dir
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        argv = [
            sys.executable, str(self.comfyui_dir / "main.py"),
            "--listen", "127.0.0.1",
            "--port", str(self.port),
            "--disable-auto-launch",
        ]
        log(f"launching ComfyUI: {' '.join(argv)}")
        self.proc = subprocess.Popen(
            argv, cwd=str(self.comfyui_dir),
            stdout=sys.stderr, stderr=sys.stderr,
        )

    def wait_ready(self, timeout: float = COMFY_READY_TIMEOUT) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    f"ComfyUI exited early (code {self.proc.returncode}); "
                    "see the log above"
                )
            try:
                r = httpx.get(f"{self.base_url}/system_stats", timeout=2.0)
                if r.status_code == 200:
                    log(f"ComfyUI ready on port {self.port}")
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        raise RuntimeError(f"ComfyUI not ready after {timeout:.0f}s")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        log("stopping ComfyUI")
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            log("ComfyUI did not exit on SIGTERM; killing")
            self.proc.kill()
            self.proc.wait(timeout=10)

    # -- prompt API helpers --------------------------------------------------

    async def interrupt(self) -> None:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as c:
                await c.post("/interrupt")
        except httpx.HTTPError:
            pass

    async def clear_history(self) -> None:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as c:
                await c.post("/history", json={"clear": True})
        except httpx.HTTPError:
            pass


# ---------------------------------------------------------------------------
# Request staging (image/audio bytes -> ComfyUI input dir)
# ---------------------------------------------------------------------------

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"RIFF", ".wav"),        # refined below (WAV vs webp vs ... )
    (b"OggS", ".ogg"),
    (b"fLaC", ".flac"),
    (b"ID3", ".mp3"),
    (b"\xff\xfb", ".mp3"),
    (b"\xff\xf3", ".mp3"),
)


def _sniff_ext(data: bytes) -> str:
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            if ext == ".wav" and data[8:12] == b"WEBP":
                return ".webp"
            return ext
    return ""


def _decode_media(value: Any, kind: str) -> tuple[bytes, str]:
    """Resolve an image/audio request field to (bytes, suggested_ext).

    Accepts a data: URL, a raw base64 string, or a path that exists inside
    this container (the film kit should send base64 — the container only
    sees /opt/models and its own staging dirs).
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{kind}' is required (path, data: URL, or base64)")
    value = value.strip()
    if value.startswith("data:"):
        head, _, b64 = value.partition(",")
        mime = head[5:].split(";")[0]
        ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg",
               "image/webp": ".webp", "audio/wav": ".wav",
               "audio/x-wav": ".wav", "audio/mpeg": ".mp3",
               "audio/mp3": ".mp3", "audio/flac": ".flac",
               "audio/ogg": ".ogg"}.get(mime, "")
        try:
            return base64.b64decode(b64, validate=True), ext
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"'{kind}' data URL is not valid base64: {exc}")
    candidate = Path(value)
    if candidate.is_file():
        return candidate.read_bytes(), candidate.suffix.lower()
    # Not a path in this container: try base64.
    try:
        data = base64.b64decode(value, validate=True)
    except Exception:  # noqa: BLE001
        raise ValueError(
            f"'{kind}' is neither an existing file in this container, a "
            "data: URL, nor valid base64"
        )
    if not data:
        raise ValueError(f"'{kind}' decoded to zero bytes")
    return data, _sniff_ext(data)


def _stage(data: bytes, ext: str, input_dir: Path, req_id: str,
           kind: str) -> str:
    """Write one media blob into ComfyUI's input dir; returns its filename."""
    if not ext:
        ext = {"image": ".png", "audio": ".wav"}.get(kind, ".bin")
    name = f"llamaswap_{kind}_{req_id}{ext}"
    (input_dir / name).write_bytes(data)
    return name


# ---------------------------------------------------------------------------
# Workflow graph builder
# ---------------------------------------------------------------------------

def build_graph(*, req_id: str, unet_name: str, clip_name: str,
                vae_name: str, encoder_name: str, image_name: str,
                audio_name: str, prompt: str, negative_prompt: str,
                width: int, height: int, chunk_length: int, n_chunks: int,
                steps: int, cfg: float, seed: int) -> dict[str, Any]:
    """The official Wan2.2-S2V template graph, GGUF loaders, n chunks.

    Node ids are plain strings; the extend chain + first-frame fix follow
    the comfy.org hub template exactly (batch_index = n_chunks, the
    template's "Batch sizes" primitive).
    """
def build_graph(*, req_id: str, unet_name: str, clip_name: str,
                vae_name: str, encoder_name: str, image_name: str,
                audio_name: str, prompt: str, negative_prompt: str,
                width: int, height: int, chunk_length: int, n_chunks: int,
                steps: int, cfg: float, seed: int,
                lora_name: Optional[str] = None,
                lora_strength: float = 1.0) -> dict[str, Any]:
    """The official Wan2.2-S2V template graph, GGUF loaders, n chunks.

    Node ids are plain strings; the extend chain + first-frame fix follow
    the comfy.org hub template exactly (batch_index = n_chunks, the
    template's "Batch sizes" primitive).

    ``lora_name`` (optional) splices a LoraLoaderModelOnly between
    ModelSamplingSD3 and every KSampler — the Lightning 4-step distill
    path (request "lora"/"lora_strength" or --lora/--lora-strength). The
    default graph has NO LoRA: finals run the untouched quality path.
    """
    g: dict[str, Any] = {}
    g["1"] = {"class_type": "UnetLoaderGGUF",
              "inputs": {"unet_name": unet_name}}
    g["2"] = {"class_type": "CLIPLoaderGGUF",
              "inputs": {"clip_name": clip_name, "type": "wan"}}
    g["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}}
    g["4"] = {"class_type": "AudioEncoderLoader",
              "inputs": {"audio_encoder_name": encoder_name}}
    g["5"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    g["6"] = {"class_type": "LoadAudio", "inputs": {"audio": audio_name}}
    g["7"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": prompt, "clip": ["2", 0]}}
    g["8"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": negative_prompt, "clip": ["2", 0]}}
    g["9"] = {"class_type": "ModelSamplingSD3",
              "inputs": {"shift": 8, "model": ["1", 0]}}
    # Model source for the samplers: straight from ModelSamplingSD3, or
    # through the LoRA loader when a distill LoRA is requested.
    model_ref = ["9", 0]
    if lora_name:
        g["13"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["9", 0], "lora_name": lora_name,
                              "strength_model": lora_strength}}
        model_ref = ["13", 0]
    g["10"] = {"class_type": "AudioEncoderEncode",
               "inputs": {"audio_encoder": ["4", 0], "audio": ["6", 0]}}
    g["11"] = {"class_type": "WanSoundImageToVideo", "inputs": {
        "positive": ["7", 0], "negative": ["8", 0], "vae": ["3", 0],
        "width": width, "height": height, "length": chunk_length,
        "batch_size": 1, "audio_encoder_output": ["10", 0],
        "ref_image": ["5", 0]}}
    g["12"] = {"class_type": "KSampler", "inputs": {
        "seed": seed, "steps": steps, "cfg": cfg,
        "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0,
        "model": model_ref, "positive": ["11", 0], "negative": ["11", 1],
        "latent_image": ["11", 2]}}

    # Extend chain: chunk k conditions on ALL previous latents (motion
    # continuity via ref_motion_latent) and continues the audio bucket at
    # frame_offset = latent_t_so_far * 4 (the node computes it itself).
    prev_full = "12"  # node whose output carries the full latent so far
    for k in range(1, n_chunks):
        ext_id = str(20 + k)
        g[ext_id] = {"class_type": "WanSoundImageToVideoExtend", "inputs": {
            "positive": ["7", 0], "negative": ["8", 0], "vae": ["3", 0],
            "length": chunk_length, "video_latent": [prev_full, 0],
            "audio_encoder_output": ["10", 0], "ref_image": ["5", 0]}}
        ks_id = str(40 + k)
        g[ks_id] = {"class_type": "KSampler", "inputs": {
            "seed": (seed + k) % (2 ** 32), "steps": steps, "cfg": cfg,
            "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0,
            "model": model_ref, "positive": [ext_id, 0],
            "negative": [ext_id, 1], "latent_image": [ext_id, 2]}}
        if k < n_chunks - 1:
            cat_id = str(60 + k)
            g[cat_id] = {"class_type": "LatentConcat", "inputs": {
                "dim": "t", "samples1": [prev_full, 0],
                "samples2": [ks_id, 0]}}
            prev_full = cat_id
        else:
            prev_full = ks_id  # last chunk: nothing left to concat with

    # First-frame fix (template note: "Stupid hack to fix the first frame
    # being overbaked by the VAE, double the first frame and remove it after
    # decoding.") — duplicate latent frame 0, decode, drop the first
    # n_chunks decoded frames.
    g["90"] = {"class_type": "LatentCut", "inputs": {
        "dim": "t", "index": 0, "amount": 1, "samples": [prev_full, 0]}}
    g["91"] = {"class_type": "LatentConcat", "inputs": {
        "dim": "t", "samples1": ["90", 0], "samples2": [prev_full, 0]}}
    g["92"] = {"class_type": "VAEDecode", "inputs": {
        "samples": ["91", 0], "vae": ["3", 0]}}
    g["93"] = {"class_type": "ImageFromBatch", "inputs": {
        "image": ["92", 0], "batch_index": n_chunks, "length": 4096}}
    g["94"] = {"class_type": "CreateVideo", "inputs": {
        "fps": FPS, "images": ["93", 0], "audio": ["6", 0],
        "bit_depth": "auto", "color_space": "sRGB",
        "chroma_subsampling": "auto", "codec": "none"}}
    g["95"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["94", 0], "filename_prefix": f"wan_s2v/{req_id}",
        "format": "auto", "format.codec": "auto"}}
    return g


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

class VideoBackend:
    def __init__(self, args):
        self.args = args
        self.comfy = ComfyUI(args.comfyui_dir, args.comfyui_port)
        self.gen_lock = asyncio.Lock()  # ComfyUI queues serially anyway
        self.encoder_name = STAGED_ENCODER_NAME

    # -- startup -------------------------------------------------------------

    def prepare(self) -> None:
        """Convert the audio encoder + write extra_model_paths, pre-launch."""
        a = self.args
        encoder_src = a.audio_encoder_dir / "model.safetensors"
        if not encoder_src.is_file():
            raise RuntimeError(
                f"audio encoder not found: {encoder_src} "
                "(scripts/download-models.sh s2v-wav2vec2)"
            )
        encoder_dst = a.comfyui_dir / "models" / "audio_encoders" / STAGED_ENCODER_NAME
        if not encoder_dst.is_file() or \
                encoder_src.stat().st_mtime > encoder_dst.stat().st_mtime:
            _convert_audio_encoder(encoder_src, encoder_dst)
        else:
            log(f"audio encoder already staged: {encoder_dst}")
        _write_extra_model_paths(
            a.comfyui_dir, a.models_root, a.unet_gguf, a.clip_gguf, a.vae,
            loras_dir=a.loras_dir,
        )
        for label, path in (("unet GGUF", a.unet_gguf), ("CLIP GGUF", a.clip_gguf),
                            ("VAE", a.vae)):
            if not path.is_file():
                raise RuntimeError(f"{label} not found: {path}")

    def start(self) -> None:
        self.comfy.start()
        self.comfy.wait_ready()

    def shutdown(self) -> None:
        self.comfy.stop()

    # -- generation ------------------------------------------------------------

    async def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        a = self.args
        req_id = uuid.uuid4().hex[:12]
        req = body.get("request")
        if not isinstance(req, dict):
            raise ValueError("request body must be a JSON object with a 'request' object")

        # --- resolve + validate inputs (before any GPU work) ---
        img_bytes, img_ext = _decode_media(req.get("image"), "image")
        aud_bytes, aud_ext = _decode_media(req.get("audio"), "audio")

        width = int(req.get("width") or 0)
        height = int(req.get("height") or 0)
        resolution = str(req.get("resolution") or "").strip().lower()
        if not width and not height and resolution:
            if resolution not in RESOLUTIONS:
                raise ValueError(
                    f"unknown resolution '{resolution}' (known: "
                    f"{', '.join(sorted(RESOLUTIONS))})"
                )
            width, height = RESOLUTIONS[resolution]
        width = width or DEFAULT_WIDTH
        height = height or DEFAULT_HEIGHT
        if width % 16 or height % 16:
            raise ValueError("width and height must be multiples of 16")

        chunk_length = int(req.get("chunk_length") or CHUNK_LENGTH)
        if chunk_length < 73 or chunk_length % 4 != 1:
            raise ValueError(
                "chunk_length must be >= 73 and = 1 (mod 4) — the model's "
                "minimum is 73 frames per chunk"
            )
        if req.get("chunks") is not None:
            n_chunks = max(1, int(req["chunks"]))
        else:
            duration = req.get("duration", req.get("duration_sec"))
            if duration is None:
                duration = 5.0
            duration = float(duration)
            if duration <= 0:
                raise ValueError("duration must be positive")
            # Frames out for n chunks = n * (chunk_length + 2) + 1 (the
            # first-frame fix adds 2 frames per chunk, see module
            # docstring), so the chunk count is the ceiling of the
            # requested frame count minus that per-chunk contribution.
            # duration 5.0 @ 16 fps = 80 frames = exactly 1 chunk.
            per_chunk = chunk_length + 2
            n_chunks = max(1, -(-(int(duration * FPS) - 1) // per_chunk))

        steps = int(req.get("steps") or 20)
        cfg = float(req.get("cfg") if req.get("cfg") is not None else 6.0)
        seed = int(req.get("seed")) if req.get("seed") is not None \
            else int.from_bytes(os.urandom(4), "big")

        # Optional Lightning distill LoRA (4-step fast path). The request
        # field wins over the server default; absent from both = no LoRA
        # (the quality path). The name is a file inside the configured
        # loras dir (extra_model_paths.yaml "loras:") — no paths allowed.
        lora = str(req.get("lora") or a.lora or "").strip()
        if lora in ("/", ".", "..") or "/" in lora or "\\" in lora:
            raise ValueError(
                f"invalid lora name '{lora}' (a file name inside the "
                "server's loras dir, not a path)"
            )
        lora_strength = float(req.get("lora_strength")
                              if req.get("lora_strength") is not None
                              else a.lora_strength)
        prompt = str(req.get("prompt") or DEFAULT_PROMPT)
        negative_prompt = str(
            req.get("negative_prompt")
            if req.get("negative_prompt") is not None
            else DEFAULT_NEGATIVE_PROMPT
        )

        # --- stage inputs into ComfyUI's input dir ---
        input_dir = a.comfyui_dir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        image_name = _stage(img_bytes, img_ext, input_dir, req_id, "image")
        audio_name = _stage(aud_bytes, aud_ext, input_dir, req_id, "audio")

        graph = build_graph(
            req_id=req_id,
            unet_name=a.unet_gguf.name, clip_name=a.clip_gguf.name,
            vae_name=a.vae.name, encoder_name=self.encoder_name,
            image_name=image_name, audio_name=audio_name,
            prompt=prompt, negative_prompt=negative_prompt,
            width=width, height=height, chunk_length=chunk_length,
            n_chunks=n_chunks, steps=steps, cfg=cfg, seed=seed,
            lora_name=lora or None, lora_strength=lora_strength,
        )

        out_frames = 80 * n_chunks + 1 - n_chunks  # see module docstring
        expected_seconds = out_frames / FPS

        log(f"request {req_id}: {width}x{height}, {n_chunks} chunk(s) "
            f"x {chunk_length} frames, steps={steps} cfg={cfg} seed={seed}"
            + (f" lora={lora}@{lora_strength}" if lora else "")
            + f" -> ~{out_frames} frames ({expected_seconds:.2f}s)")
        t0 = time.monotonic()
        try:
            async with self.gen_lock:
                prompt_id = await self._submit(graph)
                entry = await self._poll(prompt_id, a.timeout)
                video_path = self._collect_output(req_id, entry)
                video_bytes = video_path.read_bytes()
        finally:
            for name in (image_name, audio_name):
                try:
                    (input_dir / name).unlink()
                except OSError:
                    pass
            await self.comfy.clear_history()

        elapsed = time.monotonic() - t0
        log(f"request {req_id}: done in {elapsed:.1f}s "
            f"({video_path.stat().st_size / 2**20:.1f} MiB mp4)")
        return {
            "video": base64.b64encode(video_bytes).decode(),
            "width": width, "height": height, "fps": FPS,
            "frames": out_frames, "duration_sec": round(expected_seconds, 3),
            "seed": seed, "chunks": n_chunks, "chunk_length": chunk_length,
            "steps": steps, "cfg": cfg,
            "elapsed_sec": round(elapsed, 1),
            "model": body.get("model") or "wan2.2-s2v",
            **({"lora": lora, "lora_strength": lora_strength} if lora else {}),
        }

    async def _submit(self, graph: dict[str, Any]) -> str:
        async with httpx.AsyncClient(
            base_url=self.comfy.base_url, timeout=60.0,
        ) as client:
            resp = await client.post(
                "/prompt",
                json={"prompt": graph, "client_id": "llamaswap-video"},
            )
        if resp.status_code != 200:
            try:
                err = resp.json()
            except ValueError:
                err = {"error": resp.text[:500]}
            detail = err.get("error") or {}
            node_errors = err.get("node_errors") or {}
            msg = detail.get("message") if isinstance(detail, dict) else str(detail)
            if node_errors:
                msg = f"{msg}; node errors: {json.dumps(node_errors)[:800]}"
            raise RuntimeError(f"ComfyUI rejected the graph: {msg}")
        prompt_id = resp.json().get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI returned no prompt_id: {resp.text[:300]}")
        return prompt_id

    async def _poll(self, prompt_id: str, timeout: float) -> dict[str, Any]:
        """Poll /history/<prompt_id> until the run finishes."""
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(
            base_url=self.comfy.base_url, timeout=30.0,
        ) as client:
            while time.monotonic() < deadline:
                resp = await client.get(f"/history/{prompt_id}")
                if resp.status_code == 200:
                    hist = resp.json()
                    if prompt_id in hist:
                        entry = hist[prompt_id]
                        status = (entry.get("status") or {}).get("status_str")
                        if status == "success":
                            return entry
                        if status == "error":
                            messages = (entry.get("status") or {}).get("messages") or []
                            detail = "; ".join(
                                str(m.get("data", {}).get("exception_message")
                                    or m)
                                for m in messages if m
                            )
                            raise RuntimeError(
                                f"generation failed: {detail[:800] or 'unknown ComfyUI error'}"
                            )
                elif resp.status_code == 404:
                    # Prompt vanished from history (server restart?) — treat
                    # as failure rather than polling forever.
                    pass
                await asyncio.sleep(2.0)
            await self.comfy.interrupt()
            raise TimeoutError(
                f"generation exceeded the {timeout:.0f}s budget; interrupted"
            )

    def _collect_output(self, req_id: str, entry: dict[str, Any]) -> Path:
        """Find the mp4 SaveVideo wrote for this request (unique prefix)."""
        out_dir = self.args.comfyui_dir / "output" / "wan_s2v"
        candidates = sorted(out_dir.glob(f"{req_id}_*.mp4"))
        if candidates:
            return candidates[-1]
        # Fall back to whatever the history claims (subfolder variants).
        for node_out in (entry.get("outputs") or {}).values():
            for video in node_out.get("gifs") or node_out.get("videos") or []:
                sub = video.get("subfolder") or ""
                name = video.get("filename") or ""
                p = out_dir.parent / sub / name if sub else out_dir / name
                if p.is_file():
                    return p
        raise RuntimeError(
            f"ComfyUI reported success but no mp4 under {out_dir}/{req_id}_*.mp4"
        )


backend: Optional[VideoBackend] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if backend is not None:
        backend.shutdown()


app = FastAPI(lifespan=lifespan)


def oai_error(status: int, message: str, etype: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": etype}}, status_code=status,
    )


@app.get("/health")
def health():
    """200 once ComfyUI is serving; 503 while starting or if it died."""
    if backend is None:
        return JSONResponse({"status": "starting"}, status_code=503)
    proc = backend.comfy.proc
    alive = proc is not None and proc.poll() is None
    if not alive:
        code = proc.returncode if proc is not None else None
        return JSONResponse(
            {"status": "degraded", "comfyui": {"ready": False, "exit_code": code}},
            status_code=503,
        )
    return {
        "status": "ok",
        "comfyui": {"ready": True, "port": backend.comfy.port},
        "models_root": str(backend.args.models_root),
    }


@app.post("/v1/tasks/run")
async def tasks_run(request: Request):
    """audio.cpp-style task dialect: {"model", "request": {...}} -> {"video": b64}."""
    if backend is None:
        return oai_error(503, "video backend is not ready", "server_error")
    try:
        body = await request.json()
    except (ValueError, TypeError):
        return oai_error(400, "request body must be JSON")
    if not isinstance(body, dict):
        return oai_error(400, "request body must be a JSON object")
    try:
        result = await backend.generate(body)
    except ValueError as exc:
        return oai_error(400, str(exc))
    except TimeoutError as exc:
        return oai_error(504, str(exc), "server_error")
    except Exception as exc:  # noqa: BLE001
        log(f"generation error: {exc!r}")
        return oai_error(500, str(exc), "server_error")
    return result


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _resolve(path_str: str, models_root: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = models_root / p
    return p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # --host/--port are appended by llamaswap's build_argv() and always win.
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--comfyui-dir", type=Path,
                        default=Path("/opt/ComfyUI"))
    parser.add_argument("--models-root", type=Path,
                        default=Path("/opt/models"))
    parser.add_argument("--unet-gguf", type=str, required=True,
                        help="Wan2.2-S2V GGUF (abs, or relative to --models-root)")
    parser.add_argument("--clip-gguf", type=str, required=True,
                        help="umt5-xxl encoder GGUF (abs, or relative)")
    parser.add_argument("--vae", type=str, required=True,
                        help="wan_2.1 VAE safetensors (abs, or relative)")
    parser.add_argument("--audio-encoder", type=str, required=True,
                        help="wav2vec2 DIRECTORY (abs, or relative) holding "
                             "model.safetensors")
    parser.add_argument("--comfyui-port", type=int, default=0,
                        help="0 = first free 127.0.0.1 port")
    parser.add_argument("--loras-dir", type=str, default=None,
                        help="DIRECTORY (abs, or relative to --models-root) "
                             "of distill LoRA files, published to ComfyUI "
                             "via extra_model_paths.yaml 'loras:'")
    parser.add_argument("--lora", type=str, default=None,
                        help="default distill LoRA file name (inside "
                             "--loras-dir) applied when a request omits "
                             "'lora'; requests can also name their own")
    parser.add_argument("--lora-strength", type=float, default=1.0,
                        help="strength for the LoRA path (default 1.0)")
    parser.add_argument("--timeout", type=float, default=GENERATION_TIMEOUT,
                        help="per-generation budget in seconds")
    return parser


def main() -> None:
    global backend
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    args.models_root = args.models_root.resolve()
    args.unet_gguf = _resolve(args.unet_gguf, args.models_root)
    args.clip_gguf = _resolve(args.clip_gguf, args.models_root)
    args.vae = _resolve(args.vae, args.models_root)
    args.audio_encoder_dir = _resolve(args.audio_encoder, args.models_root)
    args.loras_dir = (_resolve(args.loras_dir, args.models_root)
                      if args.loras_dir else None)
    args.comfyui_port = args.comfyui_port or _free_port()

    backend = VideoBackend(args)
    try:
        backend.prepare()
        backend.start()
    except Exception as exc:  # noqa: BLE001
        # Fail loudly: RoleServerManager reports the exit as a load failure
        # instead of health-probing a dead port forever.
        log(f"FATAL: {exc}")
        backend.shutdown()
        sys.exit(1)

    # uvicorn owns SIGTERM/SIGINT; its lifespan shutdown stops ComfyUI, so
    # an idle-unload SIGTERM frees the GPU (same contract as every other
    # llamaswap backend).
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()