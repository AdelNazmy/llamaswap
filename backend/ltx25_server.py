"""Lightricks LTX-2.5 audio-video backend for llamaswap (role: video).

A thin FastAPI wrapper that manages a ComfyUI subprocess and exposes the
generic ``POST /v1/tasks/run`` task dialect, so llamaswap's
``/v1/video/generations`` route can proxy to it exactly like it does to the
wan-s2v backend. ADDITIVE to wan-s2v-14b — a request chooses between the two
by model name; modelless requests keep landing on wan-s2v-14b (its yaml
declares ``meta.default: true``).

    POST /v1/tasks/run
    {"model": "<registry name>",
     "request": {
        "prompt": "...",             # scene description; ALSO drives the
                                     # generated audio (dialogue, SFX, score)
        "negative_prompt": "...",    # optional (official template default)
        "image": "<file|data:URL|b64>",  # OPTIONAL — presence switches to
                                         # image-to-video (first frame)
        "duration": 5.0,             # seconds (also: duration_sec) -> frames
        "fps": 24,                   # native rate
        "width": 1280, "height": 704,    # multiples of 32 (or "resolution"
                                         # "480p" -> 832x480, "720p" -> 1280x704)
        "steps": 8,                  # stage-1 steps (distilled default)
        "upscale": false,            # DEFAULT: single stage. true = official
                                     #   two-stage recipe (2x latent upsample
                                     #   + "steps2": 3 refine — sharp but slow)
        "cfg": 1.0, "audio_cfg": 1.0,    # LTXVDualCFGGuider per-modality scales
                                         #   (distilled: 1/1; dev model: 3/3)
        "image_strength": 0.7,       # i2v first-frame strength (stage 1)
        "seed": 12345,
        "separate_audio": false,     # true -> also return "audio" (mp3, b64)
     }}
    -> 200 {"video": "<base64 mp4 WITH the generated audio track>",
            "width", "height", "fps": 24, "frames", "duration_sec", "seed",
            "steps", "steps2", "cfg", "audio_cfg", "has_audio": true,
            "elapsed_sec", "model" [, "audio": "<base64 mp3>"]}
    -> error: {"error": {"message": "...", "type": "..."}} with a 4xx/5xx status

AUDIO: LTX-2.5 is an audio-video DiT — the sampled AV latent carries the
soundtrack. The mp4 returned in "video" ALWAYS contains the generated audio
muxed in (CreateVideo); "has_audio" says so. "separate_audio": true adds an
"audio" field with the same soundtrack as a standalone mp3 (SaveAudioAdvanced)
for callers that want it without demuxing.

The graph is the official ComfyUI "Text to Video (LTX-2.5)" / "Image to Video
(LTX-2.5)" templates (baked into the image as blueprints, converted to API
prompt format here), with the template's UNETLoader swapped for
ComfyUI-GGUF's UnetLoaderGGUF (unsloth/LTX-2.5-GGUF, distilled Q6_K) and the
template's first-frame resize done in this wrapper with PIL (drops the
DynamicCombo ResizeImageMaskNode):

  UnetLoaderGGUF ; CLIPLoader(gemma4-12b-with-proj, type "ltxv") ;
  VAELoader(video vae) ; VAELoader(audio vae) ; LatentUpscaleModelLoader(x2)
  CLIPTextEncode pos/neg -> LTXVConditioning(frame_rate)
  EmptyLTXVLatentVideo(w,h,length=fps*duration+1)
    [i2v: LoadImage(staged, pre-resized) -> LTXVPreprocess(18) ->
          LTXVImgToVideoInplace(strength 0.7)]
  LTXVEmptyLatentAudio(length, frame_rate, audio_vae)
  LTXVConcatAVLatent -> SamplerCustomAdvanced        # stage 1: 8 sigmas
    [RandomNoise(seed) ; KSamplerSelect(euler_ancestral) ;
     ManualSigmas("1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725,
                   0.421875, 0.0") ; LTXVDualCFGGuider(cfg, audio_cfg)]
  LTXVSeparateAVLatent -> video -> LTXVLatentUpsampler(x2, vae)
    [i2v: LTXVImgToVideoInplace(strength 1.0)]
  -> LTXVConcatAVLatent(audio from the split) -> SamplerCustomAdvanced  # 3 sigmas
    [RandomNoise(seed+1) ; ManualSigmas("0.85, 0.7250, 0.4219, 0.0") ;
     LTXVDualCFGGuider(cfg, audio_cfg)]
  LTXVSeparateAVLatent -> VAEDecodeTiled(512/64/64/16) ; LTXVAudioVAEDecode
  CreateVideo(images, audio, fps) -> SaveVideo(mp4)

The template hardcodes the stage-2 noise seed at 42; this wrapper derives it
from the request seed (seed+1) so takes stay reproducible per seed.

Length math: LTX-2.5 samples AV latents of ((length-1)//8)+1 frames; the
template's length = fps*duration + 1 exactly (24 fps * 5 s = 121 frames ->
5.042 s of video). Requests round duration*fps; the response's duration_sec
is frames/fps — trim in the cut stage.

Prompt enhancement (the template's optional TextGenerateLTX2Prompt with a
gemma4-e2b model) is deliberately NOT wired: the caller supplies a full
prompt, and the enhancer would need a second 4.8 GB model resident.

RDNA3 NOTE: an RX 7900 XTX user reported a text-encoder attention bug that
broke speech-following (garbled/absent generated dialogue). The known
workaround is running the text encoder on CPU: request
"text_encoder_device": "cpu" (or --text-encoder-device on the server). The
R9700 is RDNA4 and was NOT affected as of the verification takes, but the
hook stays for safety.

Model staging: the wrapper SYMLINKS the configured weights into ComfyUI's
model dirs at every boot (unet_gguf merges "diffusion_models"/"unet", plus
text_encoders/, vae/, latent_upscale_models/) and wipes the links it owns on
shutdown — no extra_model_paths.yaml section, so it cannot clobber the
wan-s2v backend's mapping (that wrapper rewrites the yaml wholesale on boot).

Lifecycle: launched by RoleServerManager like every other backend —
``--host/--port`` are appended and always win; SIGTERM (idle unload) shuts
uvicorn down, whose lifespan terminates the ComfyUI child (VRAM freed). The
wrapper's /health only answers 200 once ComfyUI is serving.

Args (besides --host/--port):
  --comfyui-dir           ComfyUI checkout (default /opt/ComfyUI)
  --models-root           shared model root (default /opt/models)
  --unet-gguf             distilled LTX-2.5 GGUF (abs, or relative to root)
  --clip                  gemma4-12b-with-proj text encoder (abs, or rel)
  --video-vae             ltx-2.5 video VAE safetensors (abs, or rel)
  --audio-vae             ltx-2.5 audio VAE safetensors (abs, or rel)
  --upscaler              latent-spatial-upscaler-x2 safetensors (abs, or rel)
  --text-encoder-device   "default" (GPU) or "cpu" (RDNA3 workaround);
                          request "text_encoder_device" wins
  --comfyui-port          ComfyUI port (default: first free 127.0.0.1 port)
  --timeout               per-generation budget in seconds (default 3000)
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

logger = logging.getLogger("ltx-2.5")

# ---------------------------------------------------------------------------
# Defaults — the official ComfyUI LTX-2.5 distilled templates
# ---------------------------------------------------------------------------

DEFAULT_PROMPT = (
    "Dynamic cinematic close-up of high-tech modular machinery self-assembling "
    "in midair, precision robotic parts, magnetic connectors, and glowing "
    "circuits clicking together, subtle smoke and light flares, extremely "
    "detailed titanium textures. The final product is a functional intricate "
    "device. The camera slowly orbits around the assembly as ambient "
    "mechanical clicks and soft electronic hum fill the air."
)
# Official template's negative prompt, verbatim.
DEFAULT_NEGATIVE_PROMPT = "pc game, console game, video game, cartoon, childish, ugly"

FPS = 24
# Distilled two-stage recipe (unsloth: "8 + 3 two-stage steps, CFG 1");
# ManualSigmas strings straight from the official templates, both stages.
SIGMAS_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
SIGMAS_STAGE2 = "0.85, 0.7250, 0.4219, 0.0"
DEFAULT_STEPS = 8      # stage-1 steps (the sigmas above are 8 intervals)
DEFAULT_STEPS2 = 3     # stage-2 refine steps (ONLY when "upscale": true)
# Default recipe: SINGLE-STAGE (8 steps at base res) — the 2x latent
# upsample + refine is quadratically expensive on this card (measured Dec-27
# on the R9700: stage 2 alone ran 380 s/it GGUF / 291 s/it INT8 at 720p, vs
# 16-22 s/it stage 1 — a 24-minute 8 s clip). Owners opt INTO the official
# two-stage recipe per request with "upscale": true when they want the
# sharpest spatial detail and can wait.
DEFAULT_UPSCALE = False
DEFAULT_WIDTH, DEFAULT_HEIGHT = 1280, 704
RESOLUTIONS = {"480p": (832, 480), "720p": (1280, 704)}
# i2v first-frame preprocessing (official template chain, done in-wrapper):
# resize longer dimension to 1536 (lanczos) before LTXVPreprocess.
I2V_RESIZE_LONGER = 1536
I2V_PREPROCESS_COMPRESSION = 18
I2V_STAGE1_STRENGTH = 0.7   # official: first latent not fully imposed at base res
I2V_STAGE2_STRENGTH = 1.0   # official: fully imposed after the 2x upsample
MAX_FRAMES = 481            # ~20 s @ 24 fps — a VRAM guard, not a model limit
GENERATION_TIMEOUT = 3000.0
COMFY_READY_TIMEOUT = 300.0


def log(msg: str) -> None:
    # stderr: llamaswap tails the backend's stderr into its own log.
    print(f"[ltx-2.5] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Request staging (image bytes -> ComfyUI input dir, PIL first-frame resize)
# ---------------------------------------------------------------------------

_MAGIC = ((b"\x89PNG\r\n\x1a\n", ".png"), (b"\xff\xd8\xff", ".jpg"),
          (b"RIFF", ".webp"))
_AUDIO_MAGIC = ((b"RIFF", ".wav"), (b"OggS", ".ogg"), (b"fLaC", ".flac"),
                (b"ID3", ".mp3"), (b"\xff\xfb", ".mp3"), (b"\xff\xf3", ".mp3"))


def _sniff_ext(data: bytes) -> str:
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            return ext
    return ""


def _decode_image(value: Any) -> tuple[bytes, str]:
    """Resolve an image request field to (bytes, suggested_ext)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "'image' must be a path visible inside this container, a data: "
            "URL, or base64 (omit it entirely for text-to-video)"
        )
    value = value.strip()
    if value.startswith("data:"):
        head, _, b64 = value.partition(",")
        mime = head[5:].split(";")[0]
        ext = {"image/png": ".png", "image/jpeg": ".jpg",
               "image/jpg": ".jpg", "image/webp": ".webp"}.get(mime, "")
        try:
            return base64.b64decode(b64, validate=True), ext
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"'image' data URL is not valid base64: {exc}")
    candidate = Path(value)
    if candidate.is_file():
        return candidate.read_bytes(), candidate.suffix.lower()
    try:
        data = base64.b64decode(value, validate=True)
    except Exception:  # noqa: BLE001
        raise ValueError(
            "'image' is neither an existing file in this container, a "
            "data: URL, nor valid base64"
        )
    if not data:
        raise ValueError("'image' decoded to zero bytes")
    return data, _sniff_ext(data)


def _decode_audio(value: Any) -> tuple[bytes, str]:
    """Resolve an audio request field (a2v / lip sync) to (bytes, ext)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "'audio' must be a path visible inside this container, a data: "
            "URL, or base64 (omit it entirely to let LTX compose the "
            "soundtrack from the prompt)"
        )
    value = value.strip()
    if value.startswith("data:"):
        head, _, b64 = value.partition(",")
        mime = head[5:].split(";")[0]
        ext = {"audio/wav": ".wav", "audio/x-wav": ".wav",
               "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
               "audio/flac": ".flac", "audio/ogg": ".ogg"}.get(mime, "")
        try:
            data = base64.b64decode(b64, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"'audio' data URL is not valid base64: {exc}")
        if not data:
            raise ValueError("'audio' decoded to zero bytes")
        if not ext:
            # generic mime (application/octet-stream): sniff the bytes
            ext = next((e for m, e in _AUDIO_MAGIC if data.startswith(m)), "")
            if not ext:
                raise ValueError(
                    "'audio' bytes do not look like wav/mp3/flac/ogg")
        return data, ext
    candidate = Path(value)
    if candidate.is_file():
        return candidate.read_bytes(), candidate.suffix.lower()
    try:
        data = base64.b64decode(value, validate=True)
    except Exception:  # noqa: BLE001
        raise ValueError(
            "'audio' is neither an existing file in this container, a "
            "data: URL, nor valid base64"
        )
    if not data:
        raise ValueError("'audio' decoded to zero bytes")
    ext_ok = next((e for m, e in _AUDIO_MAGIC if data.startswith(m)), "")
    if not ext_ok:
        raise ValueError("'audio' bytes do not look like wav/mp3/flac/ogg")
    return data, ext_ok


def _resize_first_frame(data: bytes, longer: int) -> bytes:
    """Official i2v chain: resize so the LONGER edge is `longer` px (lanczos).

    Replaces the template's ResizeImageMaskNode('scale longer dimension',
    1536, lanczos) — same op, done with PIL before staging.
    """
    from io import BytesIO

    from PIL import Image

    img = Image.open(BytesIO(data))
    img = img.convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest and longest != longer:
        scale = longer / longest
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                         Image.LANCZOS)
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _stage(data: bytes, ext: str, input_dir: Path, req_id: str,
           kind: str) -> str:
    """Write one media blob into ComfyUI's input dir; returns its filename.

    ``kind`` ('image' | 'audio') names the file — the SAME request can stage
    both, and they must never share a name (a shared name made the audio
    overwrite the first frame and LoadImage fail with 'No video stream
    found', the Dec-27 a2v take).
    """
    if not ext:
        ext = {"image": ".png", "audio": ".wav"}.get(kind, ".bin")
    name = f"llamaswap_{kind}_{req_id}{ext}"
    (input_dir / name).write_bytes(data)
    return name


# ---------------------------------------------------------------------------
# Workflow graph builder — official LTX-2.5 distilled templates
# ---------------------------------------------------------------------------

def duration_to_frames(duration: float, fps: float) -> int:
    """Video frames for a duration request, snapped to the LTX-2.5 grid.

    LTX-2.5 latents compress 8x temporally: a latent of t frames decodes to
    ((t-1)*8)+1 pixel frames, so length must be 8k+1 and the frame COUNT a
    multiple of 8 for the request to come out exact. The official template
    computes length = fps*duration + 1 (5 s @ 24 fps -> 121) — that lands on
    the grid for every whole-second duration at 24 fps (24 = 8*3); fractional
    durations snap DOWN to the nearest multiple of 8 and the response's
    duration_sec reports the real length. Minimum 9 frames (the i2v node's
    floor), capped below MAX_FRAMES.
    """
    frames = int(round(float(duration) * float(fps)))
    frames -= frames % 8  # snap down to the 8k grid (decode stays exact)
    cap = (MAX_FRAMES - 2) // 8 * 8  # the cap must sit on the grid too
    return max(8, min(frames, cap))


def build_graph(*, req_id: str, unet_name: str, unet_class: str,
                clip_name: str, video_vae_name: str, audio_vae_name: str,
                upscaler_name: str, prompt: str, negative_prompt: str,
                width: int, height: int, frames: int, fps: float,
                steps2: int, cfg: float, audio_cfg: float, seed: int,
                image_name: Optional[str] = None,
                image_strength: float = I2V_STAGE1_STRENGTH,
                text_encoder_device: str = "default",
                audio_name: Optional[str] = None,
                audio_start: float = 0.0) -> dict[str, Any]:
    """The official LTX-2.5 two-stage distilled graph (GGUF unet loader).

    ``image_name`` (staged file) switches to image-to-video: the first frame
    is imposed INTO the empty video latent by LTXVImgToVideoInplace at both
    stages (strength 0.7 then 1.0), exactly like the official template.
    ``steps2 <= 0`` or an empty upscaler name drops stage 2 (single stage).

    ``unet_class`` picks the DiT loader: "UnetLoaderGGUF" (default — the
    unsloth Q6_K quant, mmap'd, dequantized per-op) or "UNETLoader" (the
    Lightricks INT8-convrot safetensors, fully resident in VRAM — the fast
    path at high resolution; request "unet": "int8").

    NOTE on step counts: the distilled sigma schedules are FIXED official
    lists (8 stage-1 intervals, 3 stage-2), not a parametric scheduler — the
    caller validates steps/steps2 against them rather than interpolating.

    Frame math: latent t = ((length-1)//8)+1 with length = frames+1, and the
    video VAE decodes ((t-1)*8)+1 = length pixel frames back. The AV latent
    is a 2-batch stack: video latent + audio latent, concatenated by
    LTXVConcatAVLatent and split again by LTXVSeparateAVLatent (slot 0 =
    video, slot 1 = audio). Stage 2 refines BOTH modalities — the split's
    audio latent feeds stage 2's concat unchanged in content but the sampler
    re-denoises it from sigma 0.85 (official template behavior).
    """
    g: dict[str, Any] = {}
    # DiT loader: UnetLoaderGGUF (quantized blocks stay mmap'd, dequantized
    # per-op — small RAM, slow at high res) or UNETLoader (INT8-convrot
    # safetensors, fully decompressed and VRAM-resident — the fast path).
    if unet_class == "UNETLoader":
        g["1"] = {"class_type": "UNETLoader",
                  "inputs": {"unet_name": unet_name,
                             "weight_dtype": "default"}}
    else:
        g["1"] = {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": unet_name}}
    g["2"] = {"class_type": "CLIPLoader",
              "inputs": {"clip_name": clip_name, "type": "ltxv",
                         "device": text_encoder_device}}
    g["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name}}
    g["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name}}
    g["6"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": prompt, "clip": ["2", 0]}}
    g["7"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": negative_prompt, "clip": ["2", 0]}}
    g["8"] = {"class_type": "LTXVConditioning",
              "inputs": {"positive": ["6", 0], "negative": ["7", 0],
                         "frame_rate": fps}}
    length = frames + 1
    g["9"] = {"class_type": "EmptyLTXVLatentVideo",
              "inputs": {"width": width, "height": height,
                         "length": length, "batch_size": 1}}

    # First-frame conditioning (image-to-video): the template resizes the
    # longer edge to 1536 (done in this wrapper), LTXV-preprocesses it
    # (compression 18), then imposes it into the empty latent (strength 0.7).
    i2v = image_name is not None
    if i2v:
        g["15"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        g["17"] = {"class_type": "LTXVPreprocess",
                   "inputs": {"image": ["15", 0],
                              "img_compression": I2V_PREPROCESS_COMPRESSION}}
        g["18"] = {"class_type": "LTXVImgToVideoInplace",
                   "inputs": {"vae": ["3", 0], "image": ["17", 0],
                              "latent": ["9", 0],
                              "strength": image_strength, "bypass": False}}
        stage1_video_ref = ["18", 0]
    else:
        stage1_video_ref = ["9", 0]

    # Audio: GENERATED (LTXVEmptyLatentAudio — the model composes the
    # soundtrack from the prompt) or SUPPLIED (audio-to-video / lip sync:
    # LoadAudio -> TrimAudioDuration -> LTXVAudioVAEEncode ->
    # SetLatentNoiseMask(SolidMask 0) FREEZES the song's tokens — the
    # sampler leaves them untouched at every sigma, so the video moves to
    # the music. The muxed soundtrack is the ORIGINAL waveform, never
    # decoded from the latent (official A2V template behavior).
    if audio_name is not None:
        g["40"] = {"class_type": "LoadAudio", "inputs": {"audio": audio_name}}
        g["41"] = {"class_type": "TrimAudioDuration",
                   "inputs": {"audio": ["40", 0], "start_index": audio_start,
                              "duration": length / fps}}
        g["42"] = {"class_type": "LTXVAudioVAEEncode",
                   "inputs": {"audio": ["41", 0], "audio_vae": ["4", 0]}}
        g["43"] = {"class_type": "SolidMask",
                   "inputs": {"value": 0.0, "width": 1024, "height": 1024}}
        g["44"] = {"class_type": "SetLatentNoiseMask",
                   "inputs": {"samples": ["42", 0], "mask": ["43", 0]}}
        stage1_audio_ref = ["44", 0]           # frozen song latent
        final_audio_ref = ["41", 0]            # ORIGINAL waveform for the mux
    else:
        g["10"] = {"class_type": "LTXVEmptyLatentAudio",
                   "inputs": {"frames_number": length, "frame_rate": fps,
                              "batch_size": 1, "audio_vae": ["4", 0]}}
        stage1_audio_ref = ["10", 0]
        final_audio_ref = None                 # filled after the last split

    # Stage 1: base resolution, 8-step distilled schedule.
    g["19"] = {"class_type": "LTXVConcatAVLatent",
               "inputs": {"video_latent": stage1_video_ref,
                          "audio_latent": stage1_audio_ref}}
    g["11"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    g["12"] = {"class_type": "KSamplerSelect",
               "inputs": {"sampler_name": "euler_ancestral"}}
    g["13"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS_STAGE1}}
    g["14"] = {"class_type": "LTXVDualCFGGuider",
               "inputs": {"model": ["1", 0], "positive": ["8", 0],
                          "negative": ["8", 1], "video_cfg": cfg,
                          "audio_cfg": audio_cfg}}
    g["20"] = {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["11", 0], "guider": ["14", 0],
                          "sampler": ["12", 0], "sigmas": ["13", 0],
                          "latent_image": ["19", 0]}}
    g["21"] = {"class_type": "LTXVSeparateAVLatent",
               "inputs": {"av_latent": ["20", 0]}}

    # Stage 2: 2x latent spatial upsample + 3-step refine (official two-stage
    # recipe). The split's audio latent rides along unchanged into the concat.
    two_stage = steps2 > 0 and bool(upscaler_name)
    if two_stage:
        g["22"] = {"class_type": "LatentUpscaleModelLoader",
                   "inputs": {"model_name": upscaler_name}}
        g["23"] = {"class_type": "LTXVLatentUpsampler",
                   "inputs": {"samples": ["21", 0], "upscale_model": ["22", 0],
                              "vae": ["3", 0]}}
        stage2_video_ref = ["23", 0]
        if i2v:
            g["24"] = {"class_type": "LTXVImgToVideoInplace",
                       "inputs": {"vae": ["3", 0], "image": ["17", 0],
                                  "latent": ["23", 0],
                                  "strength": I2V_STAGE2_STRENGTH,
                                  "bypass": False}}
            stage2_video_ref = ["24", 0]
        # A2V: the stage-1 split's audio latent (the frozen song, carried
        # through sampling) must be RE-MASKED with zeros before stage 2 —
        # the sampler output does not carry noise masks, so stage 2 would
        # otherwise re-noise the song from sigma 0.85. Official A2V
        # template re-applies SolidMask(0) here.
        if audio_name is not None:
            g["45"] = {"class_type": "SetLatentNoiseMask",
                       "inputs": {"samples": ["21", 1], "mask": ["43", 0]}}
            stage2_audio_ref = ["45", 0]
        else:
            stage2_audio_ref = ["21", 1]
        g["25"] = {"class_type": "LTXVConcatAVLatent",
                   "inputs": {"video_latent": stage2_video_ref,
                              "audio_latent": stage2_audio_ref}}
        g["26"] = {"class_type": "RandomNoise",
                   "inputs": {"noise_seed": (seed + 1) % (2 ** 64)}}
        g["27"] = {"class_type": "ManualSigmas",
                   "inputs": {"sigmas": SIGMAS_STAGE2}}
        g["28"] = {"class_type": "LTXVDualCFGGuider",
                   "inputs": {"model": ["1", 0], "positive": ["8", 0],
                              "negative": ["8", 1], "video_cfg": cfg,
                              "audio_cfg": audio_cfg}}
        g["29"] = {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["26", 0], "guider": ["28", 0],
                              "sampler": ["12", 0], "sigmas": ["27", 0],
                              "latent_image": ["25", 0]}}
        g["30"] = {"class_type": "LTXVSeparateAVLatent",
                   "inputs": {"av_latent": ["29", 0]}}
        video_ref, audio_ref = ["30", 0], ["30", 1]
    else:
        video_ref, audio_ref = ["21", 0], ["21", 1]

    # Decode + mux: video always decodes from the latent. The soundtrack is
    # GENERATED in t2v/i2v (LTXVAudioVAEDecode of the sampled audio latent —
    # it IS always in the mp4) or SUPPLIED in a2v (the trimmed ORIGINAL
    # waveform — no audio decode at all).
    g["31"] = {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": video_ref, "vae": ["3", 0],
                          "tile_size": 512, "overlap": 64,
                          "temporal_size": 64, "temporal_overlap": 16}}
    if audio_name is None:
        g["32"] = {"class_type": "LTXVAudioVAEDecode",
                   "inputs": {"samples": audio_ref, "audio_vae": ["4", 0]}}
        create_audio_ref = ["32", 0]
    else:
        create_audio_ref = final_audio_ref
    g["33"] = {"class_type": "CreateVideo",
               "inputs": {"images": ["31", 0], "fps": fps,
                          "audio": create_audio_ref}}
    g["34"] = {"class_type": "SaveVideo",
               "inputs": {"video": ["33", 0],
                          "filename_prefix": f"ltx25/{req_id}",
                          "format": "auto", "format.codec": "auto"}}
    return g


def add_separate_audio_node(graph: dict[str, Any], req_id: str) -> None:
    """Splice SaveAudioMP3 onto the decoded soundtrack.

    Called only for "separate_audio": true requests, after build_graph: the
    node reuses the audio decode output (node "32") — no extra compute.
    SaveAudioMP3 (flat audio/filename_prefix/quality inputs) is used instead
    of SaveAudioAdvanced: the DynamicCombo 'format' input does not survive
    the API prompt path on this ComfyUI build (execute() receives no
    'format' kwarg — TypeError, see the Dec-27 verification).
    """
    graph["35"] = {"class_type": "SaveAudioMP3",
                   "inputs": {"audio": ["32", 0],
                              "filename_prefix": f"ltx25_audio/{req_id}",
                              "quality": "V0"}}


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
                r = httpx.get(f"{self.base_url}/api/system_stats", timeout=2.0)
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

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_alive(self) -> None:
        """Restart the child if a previous request crashed it.

        A GPU fault aborts ComfyUI dead ('Memory access fault by GPU
        node-1 ... Page not present' killed it mid-request on Dec-27) and
        every later request would otherwise 500 against the dead port.
        poll() inside alive()/stop() reaps the zombie before relaunch.
        """
        if self.alive():
            return
        code = self.proc.returncode if self.proc is not None else None
        log(f"ComfyUI child is dead (exit code {code}); restarting it")
        self.stop()
        self.start()
        self.wait_ready()

    async def free_models(self) -> None:
        """Best-effort unload of resident models + VRAM release AFTER a take.

        The Dec-27 fault pattern: the ~20 GiB DiT stayed resident for take
        N, take N+1's AudioVAE load made ComfyUI evict it, and the DiT
        reload hit 'Memory access fault ... Page not present' (aborting the
        process). Starting every take from an EMPTY GPU — the state every
        fresh-process load has already proven good — avoids that
        evict-and-reload cycle at the cost of a DiT reload per take.
        """
        payload = {"unload_models": True, "free_memory": True}
        try:
            async with httpx.AsyncClient(base_url=self.base_url,
                                         timeout=30.0) as c:
                r = await c.post("/api/free", json=payload)
                if r.status_code == 404:  # older builds: unprefixed route
                    await c.post("/free", json=payload)
        except httpx.HTTPError:
            pass

    # -- prompt API helpers --------------------------------------------------

    async def clear_queue(self) -> None:
        """Drop any PENDING jobs — a killed take leaves zombie queue entries
        that would silently run ahead of the next request."""
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as c:
                await c.post("/api/queue", json={"clear": True})
        except httpx.HTTPError:
            pass

    async def clear_history(self) -> None:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as c:
                await c.post("/api/history", json={"clear": True})
        except httpx.HTTPError:
            pass

    async def interrupt(self) -> None:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as c:
                await c.post("/api/interrupt")
        except httpx.HTTPError:
            pass


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

class VideoBackend:
    def __init__(self, args):
        self.args = args
        self.comfy = ComfyUI(args.comfyui_dir, args.comfyui_port)
        self.gen_lock = asyncio.Lock()  # ComfyUI queues serially anyway
        self._staged_links: list[Path] = []  # symlinks this boot owns

    # -- startup -------------------------------------------------------------

    def prepare(self) -> None:
        """Validate weights + stage symlinks into ComfyUI's model dirs."""
        a = self.args
        if a.unet_gguf and not a.unet_gguf.is_file():
            # The GGUF lane is OPT-IN — a missing file must not take the
            # whole role down (requests fall back to the default 'int8').
            log(f"warning: --unet-gguf file not found ({a.unet_gguf}); "
                "request 'unet': 'gguf' is disabled until it exists")
            a.unet_gguf = None
        pairs = (
            (a.unet_int8, "diffusion_models"),
            (a.unet_gguf, "unet") if a.unet_gguf else None,
            (a.clip, "text_encoders"),
            (a.video_vae, "vae"), (a.audio_vae, "vae"),
            (a.upscaler, "latent_upscale_models") if a.upscaler else None,
        )
        for pair in pairs:
            if pair is None:
                continue
            path, folder = pair
            if not path.is_file():
                raise RuntimeError(f"model file not found: {path}")
            target_dir = a.comfyui_dir / "models" / folder
            target_dir.mkdir(parents=True, exist_ok=True)
            link = target_dir / path.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(path.resolve())
            self._staged_links.append(link)
            log(f"staged {folder}/{path.name} -> {path}")

    def start(self) -> None:
        self.comfy.start()
        self.comfy.wait_ready()
        # Zombie-queue hygiene (memory/video-generation.md): a killed take
        # can leave a queued ComfyUI job that would run ahead of the next
        # request — clear before trusting logs. (No loop is running yet.)
        asyncio.run(self.comfy.clear_queue())

    def shutdown(self) -> None:
        self.comfy.stop()
        # Unstage exactly the symlinks this boot created, so a later
        # image-layer rebuild never ships stale links.
        for link in self._staged_links:
            try:
                if link.is_symlink():
                    link.unlink()
            except OSError:
                pass

    # -- generation ------------------------------------------------------------

    async def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        a = self.args
        req_id = uuid.uuid4().hex[:12]
        req = body.get("request")
        if not isinstance(req, dict):
            raise ValueError("request body must be a JSON object with a 'request' object")
        # A previous take may have crashed ComfyUI (GPU fault) — revive the
        # child BEFORE staging so this request hits a live server.
        self.comfy.ensure_alive()

        # --- image (OPTIONAL: absent = text-to-video) ---
        image_name = None
        if req.get("image") is not None and str(req.get("image")).strip():
            img_bytes, img_ext = _decode_image(req["image"])
            img_bytes = _resize_first_frame(img_bytes, I2V_RESIZE_LONGER)
            input_dir = a.comfyui_dir / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            image_name = _stage(img_bytes, img_ext, input_dir, req_id, "image")

        # --- audio (OPTIONAL: present = a2v / lip sync — the video moves
        # to the supplied track, whose ORIGINAL waveform is muxed in) ---
        audio_name = None
        if req.get("audio") is not None and str(req.get("audio")).strip():
            aud_bytes, aud_ext = _decode_audio(req["audio"])
            input_dir = a.comfyui_dir / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            audio_name = _stage(aud_bytes, aud_ext, input_dir, req_id, "audio")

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
        # LTX-2.5 latents compress 32x spatially — every dimension must be a
        # multiple of 32 or the VAE decode loses the remainder.
        if width % 32 or height % 32:
            raise ValueError("width and height must be multiples of 32")

        fps = float(req.get("fps") if req.get("fps") is not None else FPS)
        if not 8.0 <= fps <= 60.0:
            raise ValueError("fps must be between 8 and 60 (native: 24)")

        duration = req.get("duration", req.get("duration_sec"))
        if duration is None:
            duration = 5.0
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration must be positive")
        frames = duration_to_frames(duration, fps)
        length = frames + 1

        steps = int(req.get("steps") or DEFAULT_STEPS)
        if steps != DEFAULT_STEPS:
            raise ValueError(
                f"steps must be {DEFAULT_STEPS} on the distilled recipe — the "
                "stage-1 sigma schedule is the official fixed 8-interval list "
                "(set 'steps': 8 or omit the field)"
            )
        # Two-stage is OPT-IN (see DEFAULT_UPSCALE): "upscale": true adds the
        # 2x latent upsample + 3-step refine. An explicit "steps2" implies
        # the two-stage intent.
        upscale = req.get("upscale")
        steps2 = req.get("steps2")
        if upscale is None and steps2 is None:
            upscale = DEFAULT_UPSCALE
            steps2 = DEFAULT_STEPS2 if upscale else 0
        else:
            upscale = bool(upscale) if upscale is not None else True
            steps2 = int(steps2) if steps2 is not None else DEFAULT_STEPS2
            if not upscale:
                steps2 = 0
        if steps2 not in (0, DEFAULT_STEPS2):
            raise ValueError(
                f"steps2 must be 0 (single stage) or {DEFAULT_STEPS2} — the "
                "stage-2 refine schedule is the official fixed 3-interval list"
            )
        cfg = float(req.get("cfg") if req.get("cfg") is not None else 1.0)
        audio_cfg = float(req.get("audio_cfg") if req.get("audio_cfg") is not None
                          else 1.0)
        seed = int(req.get("seed")) if req.get("seed") is not None \
            else int.from_bytes(os.urandom(8), "big") % (2 ** 64)

        text_encoder_device = str(
            req.get("text_encoder_device") if req.get("text_encoder_device") is not None
            else a.text_encoder_device
        ).strip().lower()
        if text_encoder_device not in ("default", "cpu"):
            raise ValueError(
                "text_encoder_device must be 'default' or 'cpu' "
                "('cpu' is the RDNA3 speech-following workaround)"
            )

        # DiT loader: "int8" (default — Lightricks INT8-convrot safetensors,
        # VRAM-resident via UNETLoader) or "gguf" (opt-in mmap'd Q6_K,
        # dequantized per-op; requires --unet-gguf on the server).
        unet = str(req.get("unet") if req.get("unet") is not None
                   else "int8").strip().lower()
        if unet == "int8":
            unet_name, unet_class = a.unet_int8.name, "UNETLoader"
        elif unet == "gguf":
            if not a.unet_gguf:
                raise ValueError(
                    "unet 'gguf' requested but the server has no GGUF "
                    "configured (--unet-gguf / distilled/"
                    "ltx-2.5-22b-distilled-Q6_K.gguf)"
                )
            unet_name, unet_class = a.unet_gguf.name, "UnetLoaderGGUF"
        else:
            raise ValueError("unet must be 'int8' or 'gguf'")

        prompt = str(req.get("prompt") or DEFAULT_PROMPT)
        negative_prompt = str(
            req.get("negative_prompt")
            if req.get("negative_prompt") is not None
            else DEFAULT_NEGATIVE_PROMPT
        )
        image_strength = float(req.get("image_strength")
                               if req.get("image_strength") is not None
                               else I2V_STAGE1_STRENGTH)
        separate_audio = bool(req.get("separate_audio") or False)
        audio_start = float(req.get("audio_start")
                            if req.get("audio_start") is not None else 0.0)
        if audio_name is not None and separate_audio:
            # a2v muxes the ORIGINAL song segment — a standalone mp3 of the
            # same audio is redundant; demux the mp4 if needed.
            log("separate_audio ignored in a2v mode (the mp4 carries the "
                "original supplied audio)")
            separate_audio = False

        graph = build_graph(
            req_id=req_id,
            unet_name=unet_name, unet_class=unet_class,
            clip_name=a.clip.name,
            video_vae_name=a.video_vae.name, audio_vae_name=a.audio_vae.name,
            upscaler_name=(a.upscaler.name if (a.upscaler and steps2 > 0)
                           else ""),
            prompt=prompt, negative_prompt=negative_prompt,
            width=width, height=height, frames=frames, fps=fps,
            steps2=steps2, cfg=cfg, audio_cfg=audio_cfg,
            seed=seed, image_name=image_name,
            image_strength=image_strength,
            text_encoder_device=text_encoder_device,
            audio_name=audio_name, audio_start=audio_start,
        )
        if separate_audio:
            add_separate_audio_node(graph, req_id)

        duration_sec = length / fps
        if audio_name is not None:
            mode = "a2v+i2v" if image_name else "a2v"
        else:
            mode = "i2v" if image_name else "t2v"
        log(f"request {req_id}: {mode}, {width}x{height}, {length} frames "
            f"({duration_sec:.2f}s) @ {fps:.0f} fps, unet={unet}, "
            f"steps={steps}+{steps2}, cfg={cfg}/{audio_cfg}, "
            f"te={text_encoder_device}, seed={seed}")
        t0 = time.monotonic()
        try:
            async with self.gen_lock:
                await self.comfy.clear_queue()
                prompt_id = await self._submit(graph)
                entry = await self._poll(prompt_id, a.timeout)
                video_path = self._collect_output(req_id, entry, "ltx25", ".mp4")
                video_bytes = video_path.read_bytes()
                audio_bytes = None
                if separate_audio:
                    audio_path = self._collect_output(req_id, entry,
                                                      "ltx25_audio", ".mp3")
                    audio_bytes = audio_path.read_bytes()
        finally:
            if image_name:
                try:
                    (a.comfyui_dir / "input" / image_name).unlink()
                except OSError:
                    pass
            await self.comfy.clear_history()

        elapsed = time.monotonic() - t0
        log(f"request {req_id}: done in {elapsed:.1f}s "
            f"({video_path.stat().st_size / 2**20:.1f} MiB mp4"
            + (f", audio {len(audio_bytes) / 2**20:.1f} MiB mp3"
               if audio_bytes is not None else "") + ")")
        # Reset model state so the NEXT take starts from an empty GPU
        # (avoids the evict-and-reload fault cycle between back-to-back
        # takes; see ComfyUI.free_models).
        await self.comfy.free_models()
        return {
            "video": base64.b64encode(video_bytes).decode(),
            "width": width, "height": height, "fps": int(fps) if fps == int(fps) else fps,
            "frames": length, "duration_sec": round(duration_sec, 3),
            "seed": seed, "steps": steps, "steps2": steps2, "upscale": upscale,
            "cfg": cfg, "audio_cfg": audio_cfg, "unet": unet,
            "mode": mode, "has_audio": True,
            "elapsed_sec": round(elapsed, 1),
            "model": body.get("model") or "ltx-2.5",
            "text_encoder_device": text_encoder_device,
            **({"audio": base64.b64encode(audio_bytes).decode()}
               if audio_bytes is not None else {}),
        }

    async def _submit(self, graph: dict[str, Any]) -> str:
        async with httpx.AsyncClient(
            base_url=self.comfy.base_url, timeout=60.0,
        ) as client:
            resp = await client.post(
                "/api/prompt",
                json={"prompt": graph, "client_id": "llamaswap-ltx25"},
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
                try:
                    resp = await client.get(f"/api/history/{prompt_id}")
                except httpx.HTTPError as exc:
                    if not self.comfy.alive():
                        code = (self.comfy.proc.returncode
                                if self.comfy.proc is not None else None)
                        raise RuntimeError(
                            "ComfyUI died mid-generation (exit code "
                            f"{code}; a 'Memory access fault' in the role "
                            "log means a GPU fault) — it restarts on the "
                            "next request"
                        ) from exc
                    continue  # live server, transient hiccup: keep polling
                if resp.status_code == 200:
                    hist = resp.json()
                    if prompt_id in hist:
                        entry = hist[prompt_id]
                        status = (entry.get("status") or {}).get("status_str")
                        if status == "success":
                            return entry
                        if status == "error":
                            messages = (entry.get("status") or {}).get("messages") or []
                            # Status messages are ["execution_error", {...}]
                            # PAIRS (or plain dicts on older builds) — handle
                            # both, and never let formatting itself crash.
                            parts = []
                            for m in messages:
                                data = m[1] if isinstance(m, list) and len(m) > 1 \
                                    else (m if isinstance(m, dict) else {})
                                if isinstance(data, dict):
                                    parts.append(str(
                                        data.get("exception_message")
                                        or data.get("node_message")
                                        or data))
                                else:
                                    parts.append(str(m))
                            detail = "; ".join(parts)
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

    def _collect_output(self, req_id: str, entry: dict[str, Any],
                        subdir: str, suffix: str) -> Path:
        """Find the output file SaveVideo/SaveAudioAdvanced wrote (unique prefix)."""
        out_dir = self.args.comfyui_dir / "output" / subdir
        candidates = sorted(out_dir.glob(f"{req_id}_*{suffix}"))
        if candidates:
            return candidates[-1]
        # Fall back to whatever the history claims (subfolder variants).
        for node_out in (entry.get("outputs") or {}).values():
            if not isinstance(node_out, dict):
                continue  # some nodes emit list-shaped outputs
            for key in ("gifs", "videos", "audio"):
                for item in node_out.get(key) or []:
                    sub = item.get("subfolder") or ""
                    name = item.get("filename") or ""
                    if not name.endswith(suffix):
                        continue
                    p = out_dir.parent / sub / name if sub else out_dir / name
                    if p.is_file():
                        return p
        raise RuntimeError(
            f"ComfyUI reported success but no {suffix} under "
            f"{out_dir}/{req_id}_*{suffix}"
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
        # A bare str() can be EMPTY (ReadTimeout('') on a dead ComfyUI) —
        # never send the caller a blank message.
        return oai_error(500, str(exc) or repr(exc) or type(exc).__name__,
                         "server_error")

    return result


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _resolve(path_str: str, models_root: Path) -> Optional[Path]:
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
    parser.add_argument("--unet-int8", type=str, required=True,
                        help="the Lightricks INT8-convrot distilled safetensors "
                             "(abs, or relative) — the DEFAULT DiT (UNETLoader, "
                             "VRAM-resident)")
    parser.add_argument("--unet-gguf", type=str, default="",
                        help="OPTIONAL: the unsloth distilled Q6_K GGUF (abs, or "
                             "relative) — enables request 'unet': 'gguf' "
                             "(mmap'd, dequantized per-op; slower)")
    parser.add_argument("--clip", type=str, required=True,
                        help="gemma4-12b-with-proj text encoder (abs, or relative)")
    parser.add_argument("--video-vae", type=str, required=True,
                        help="ltx-2.5 video VAE safetensors (abs, or relative)")
    parser.add_argument("--audio-vae", type=str, required=True,
                        help="ltx-2.5 audio VAE safetensors (abs, or relative)")
    parser.add_argument("--upscaler", type=str, default="",
                        help="latent-spatial-upscaler-x2 safetensors (abs, or "
                             "relative); empty disables the two-stage recipe")
    parser.add_argument("--text-encoder-device", type=str, default="default",
                        choices=["default", "cpu"],
                        help="'cpu' = the RDNA3 text-encoder workaround "
                             "(request 'text_encoder_device' wins)")
    parser.add_argument("--comfyui-port", type=int, default=0,
                        help="0 = first free 127.0.0.1 port")
    parser.add_argument("--timeout", type=float, default=GENERATION_TIMEOUT,
                        help="per-generation budget in seconds")
    return parser


def main() -> None:
    global backend
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    args.models_root = args.models_root.resolve()
    args.unet_int8 = _resolve(args.unet_int8, args.models_root)
    args.unet_gguf = _resolve(args.unet_gguf, args.models_root) if args.unet_gguf else None
    args.clip = _resolve(args.clip, args.models_root)
    args.video_vae = _resolve(args.video_vae, args.models_root)
    args.audio_vae = _resolve(args.audio_vae, args.models_root)
    args.upscaler = _resolve(args.upscaler, args.models_root) if args.upscaler else None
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

    # Take ownership of SIGTERM: when the VRAM guard evicts this server
    # MID-TAKE, uvicorn's graceful shutdown would otherwise wait out the
    # in-flight request (minutes), the manager's stop timeout fires, and
    # the SIGKILL leaks the ComfyUI child with its ~20+ GiB of VRAM (the
    # Dec-27 orphan that blocked the next model load). Stopping the child
    # FIRST frees the GPU immediately; uvicorn then finishes its own
    # shutdown whenever it gets to it.
    import signal

    def _on_sigterm(signum, frame):
        log("SIGTERM: stopping the ComfyUI child before uvicorn shutdown")
        backend.comfy.stop()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, _on_sigterm)

    # uvicorn owns SIGINT; its lifespan shutdown stops ComfyUI, so an
    # idle-unload SIGTERM (or the handler above) frees the GPU (same
    # contract as every other llamaswap backend).
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
