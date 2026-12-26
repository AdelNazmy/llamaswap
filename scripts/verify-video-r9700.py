#!/usr/bin/env python3
"""verify-video-r9700.py — reproduce the R9700 ROCm video-layer verification.

Proves the video lane (wan-s2v-14b — the ONLY video role after the CUDA lane
was retired, owner decision 2026-12-25) renders a FULL multi-chunk take
untruncated, and records peak VRAM + timing on the AMD R9700 (ROCm).

Recipe: Lightning distill LoRA
(lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors), 4 steps,
cfg 1, 480p (832x480, the server default). Runs a 1-chunk warm-up then the
full 20s take back-to-back (one cold model load), sampling R9700 VRAM
throughout. The sampler separates the chat-LLM phase (resident until the
video load evicts it — same gpu_group r9700) from the video phase (model
fully resident).

A 20s request resolves to 5 chunks (77-frame chunks at 16 fps, rounding UP
to whole chunks): ~396 frames / 24.75s. It must NOT come back as one 5s
chunk — that truncation (last-chunk LatentConcat drop) is the bug this lane
fixed (commit a1199e0). The server logs the resolved chunk count so any
truncation is impossible to miss.

Inputs (pilot assets): first-frame.png + song-20s.wav (shape per make-take.py).
Outputs: take-warmup-5s.mp4 + take-20s.mp4 in the pilot dir.

Usage:
  python3 scripts/verify-video-r9700.py
  python3 scripts/verify-video-r9700.py --pilot DIR --api http://host:11434
"""
import argparse
import base64
import json
import pathlib
import subprocess
import threading
import time
import urllib.request

GIB = 1073741824
LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
DEFAULT_PILOT = "/home/adnathan/llamaswap/data/nightshift/pilot"
DEFAULT_API = "http://localhost:11434"


def vram_used_bytes():
    """Current R9700 VRAM used in bytes, or None if rocm-smi is unavailable."""
    try:
        r = subprocess.run(["rocm-smi", "--showmeminfo", "vram"],
                           capture_output=True, text=True, timeout=5)
        for line in r.stdout.splitlines():
            if "VRAM Total Used" in line:
                return int(line.split()[-1])
    except Exception:
        pass
    return None


def b64(path):
    return ("data:application/octet-stream;base64,"
            + base64.b64encode(path.read_bytes()).decode())


def post_take(api, frame, audio, duration, out_path):
    """POST one video take; return elapsed seconds, or None on failure."""
    payload = {"model": "wan-s2v-14b", "image": b64(frame), "audio": b64(audio),
               "duration": duration, "lora": LORA, "lora_strength": 1.0,
               "steps": 4, "cfg": 1}
    req = urllib.request.Request(api, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            body = r.read()
            el = time.monotonic() - t0
            if "json" in r.headers.get("Content-Type", ""):
                print(f"  json response after {el:.1f}s: "
                      f"{body[:400].decode(errors='replace')}")
                return None
            out_path.write_bytes(body)
            print(f"  OK {out_path.name}  {len(body)} bytes  {el:.1f}s")
            return el
    except urllib.error.HTTPError as e:
        el = time.monotonic() - t0
        print(f"  HTTP {e.code} after {el:.1f}s: "
              f"{e.read()[:400].decode(errors='replace')}")
        return None


def mp4_duration(path):
    if not path.exists():
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of",
                        "default=noprint_wrappers=1:nokey=1", str(path)],
                       capture_output=True, text=True, timeout=30)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default=DEFAULT_PILOT, help="pilot assets dir")
    ap.add_argument("--api", default=DEFAULT_API, help="llamaswap base URL")
    args = ap.parse_args()

    pilot = pathlib.Path(args.pilot)
    frame = pilot / "first-frame.png"
    song20 = pilot / "song-20s.wav"
    song5 = pilot / "song-5s.wav"
    out_warm = pilot / "take-warmup-5s.mp4"
    out_full = pilot / "take-20s.mp4"
    api = args.api.rstrip("/") + "/v1/video/generations"

    for required in (frame, song20):
        if not required.exists():
            raise SystemExit(f"missing pilot asset: {required}")
    if not song5.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(song20),
                        "-t", "5", "-c", "copy", str(song5)], check=True)

    # Threaded VRAM sampler: (elapsed_s, vram_bytes). Started before the
    # first take so it catches the resident chat LLM, then the video phase.
    samples, lock = [], threading.Lock()
    stop, t_start = threading.Event(), time.time()

    def sampler():
        while not stop.is_set():
            v = vram_used_bytes()
            if v is not None:
                with lock:
                    samples.append((time.time() - t_start, v))
            stop.wait(2)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    print("=== warm-up: 1 chunk, 5s (cold model load + boot) ===")
    warm = post_take(api, frame, song5, 5, out_warm)
    if warm is None:
        stop.set()
        raise SystemExit("warm-up failed — aborting before the full take")
    print(f"  duration: {mp4_duration(out_warm)}s (expect ~5.0)")

    print("\n=== full take: multi-chunk, 20s (warm) ===")
    full = post_take(api, frame, song20, 20, out_full)
    stop.set()
    th.join(timeout=5)
    if full is None:
        raise SystemExit("full take failed")
    fd = mp4_duration(out_full)
    print(f"  duration: {fd}s (expect ~24.75 = 5 chunks x 79 + 1 frames @ 16fps; "
          f"covers 20s, NOT truncated to 5s)")

    # Server-side proof of multi-chunk resolution.
    print("\n=== server chunk-count log ===")
    logs = subprocess.run(["docker", "logs", "llamaswap", "--since", "40m"],
                          capture_output=True, text=True)
    for line in (logs.stderr + logs.stdout).splitlines():
        if "chunk(s)" in line:
            print("  " + line.strip())

    # VRAM: split the chat phase (>= 30 GiB) from the video phase (< 30 GiB).
    with lock:
        vals = [v for (_, v) in samples]
    print(f"\n=== R9700 VRAM ({len(samples)} samples) ===")
    if not vals:
        print("  sampler produced no samples")
    else:
        split = 30 * GIB
        video = [v for v in vals if v < split]
        chat = [v for v in vals if v >= split]
        print(f"  max overall:        {max(vals)/GIB:6.2f} GiB")
        if video:
            print(f"  VIDEO peak (<30G):   {max(video)/GIB:6.2f} GiB "
                  f"({len(video)} samples)  <- the video model")
        if chat:
            print(f"  chat peak  (>=30G):  {max(chat)/GIB:6.2f} GiB "
                  f"({len(chat)} samples)  <- resident LLM, pre-eviction")

    print("\n=== SUMMARY ===")
    print(f"  warm-up render:  {warm:.1f}s (cold load + boot)")
    print(f"  full 20s render: {full:.1f}s (warm)")
    print(f"  full mp4:        {fd}s"
          + ("  UNTRUNCATED, multi-chunk" if fd and fd > 6 else "  CHECK TRUNCATION"))


if __name__ == "__main__":
    main()
