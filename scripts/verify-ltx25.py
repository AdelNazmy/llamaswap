#!/usr/bin/env python3
"""verify-ltx25.py — reproduce the LTX-2.5 (role ltx-2.5) verification takes.

Proves the SECOND video lane renders end-to-end on the R9700 (ROCm) and
records wall time, peak VRAM, and the sampler's steps/it for each take.
Takes run in a fixed order — the AUDIO SANITY TAKE FIRST, because a known
RDNA3 issue (text-encoder attention bug breaking speech-following) must be
caught before investing GPU time in anything else. The sanity take's
soundtrack is transcribed with llamaswap's own whisper-asr role and CHECKED
against the scripted line, so speech-following is verified mechanically, not
by ear.

Takes (all two-stage distilled: 8 steps base res -> 2x latent upsample ->
3-step refine, CFG 1, 24 fps, native generated audio muxed into the mp4):

  audio    t2v  832x480, 5 s  — the model speaks a scripted line; the mp4's
                                audio is transcribed and matched.
  physics  t2v 1280x704, 8 s  — Base-Reality-style physics visualization
                                (electron through a double slit), cinematic
                                and narration-friendly.
  race     i2v 1280x704, 8 s  — first frame /tmp/opencode/bullet-race/
                                frame-3.jpg (matte-red armed racer), low
                                tracking camera accelerating down a coastal
                                road.

Outputs land in data/ltx-2.5/ (this worktree's data dir — bind-mounted into
the container as /app/data): <take>.mp4 (audio muxed), <take>.audio.mp3
(soundtrack alone), <take>.meta.json (response metadata + VRAM peak).

Usage:
  python3 scripts/verify-ltx25.py                # all three, in order
  python3 scripts/verify-ltx25.py --take audio   # one take
  python3 scripts/verify-ltx25.py --take race --te-device cpu
                                                 # RDNA3 workaround retry
"""
import argparse
import base64
import json
import pathlib
import re
import subprocess
import threading
import time
import urllib.request

GIB = 1073741824
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "ltx-2.5"
DEFAULT_API = "http://localhost:11434"
RACE_FRAME = "/tmp/opencode/bullet-race/frame-3.jpg"

AUDIO_PROMPT = (
    'A close-up of a friendly woman with short dark hair in a warmly lit '
    'living room, looking straight into the camera and clearly saying: '
    '"Hello, this is LTX speaking. Can you hear me clearly?" She speaks '
    'calmly with a slight smile, natural daylight, shallow depth of field. '
    'Soft room tone underneath her voice.'
)
AUDIO_EXPECTED_WORDS = ["hello", "ltx", "hear", "clearly"]

PHYSICS_PROMPT = (
    "A cinematic physics visualization: a single glowing electron is fired "
    "toward a double-slit apparatus in a dark experimental chamber, its "
    "wavefunction splitting through both slits and blooming into an "
    "interference pattern of luminous fringes on the far detection screen. "
    "Moody volumetric light, deep blue laboratory shadows, faint measurement "
    "grid dissolving into particles of light, ultra-detailed, slow "
    "monumental camera push-in, an airy sci-fi hum rising into shimmering "
    "chimes as the pattern resolves."
)
RACE_PROMPT = (
    "Cinematic low tracking camera beside a matte-red armed race car "
    "accelerating away down a coastal road, motion blur stretching the "
    "guardrail and ocean, heat shimmer over the asphalt, golden hour "
    "sunlight flaring off the bodywork, engine roar building with a "
    "tire-squeal gear shift, the car carving into the distance along the "
    "cliffside."

)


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


def run_take(api, name, request, meta_out):
    """POST one take (response_format json for the metadata + audio), save
    the mp4 + standalone soundtrack, return the response dict."""
    payload = dict(request, model="ltx-2.5", response_format="json",
                   separate_audio=True)
    req = urllib.request.Request(
        api, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  HTTP {e.code} after {time.monotonic() - t0:.1f}s: "
              f"{e.read()[:500].decode(errors='replace')}")
        return None
    wall = time.monotonic() - t0
    mp4_path = OUT_DIR / f"{name}.mp4"
    mp4_path.write_bytes(base64.b64decode(data["video"]))
    audio_path = None
    if data.get("audio"):
        audio_path = OUT_DIR / f"{name}.audio.mp3"
        audio_path.write_bytes(base64.b64decode(data["audio"]))
    vram = [v for (_, v) in SAMPLES] if SAMPLES else []
    meta = {k: v for k, v in data.items() if k not in ("video", "audio")}
    meta.update(wall_sec=round(wall, 1),
                vram_peak_gib=round(max(vram) / GIB, 2) if vram else None,
                mp4=str(mp4_path),
                soundtrack=str(audio_path) if audio_path else None)
    meta_out.write_text(json.dumps(meta, indent=2))
    print(f"  OK {mp4_path.name}  {mp4_path.stat().st_size / 2**20:.1f} MiB  "
          f"wall {wall:.1f}s (server elapsed {data.get('elapsed_sec')}s)  "
          f"vram peak {meta['vram_peak_gib']} GiB  "
          f"{data.get('frames')} frames @ {data.get('fps')} fps")
    if audio_path:
        print(f"  soundtrack: {audio_path.name}  "
              f"{audio_path.stat().st_size / 2**20:.1f} MiB")
    return meta


def mp4_audio_tracks(path):
    """(audio stream count, duration) for a rendered mp4."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=30)
    try:
        d = json.loads(r.stdout or "{}")
        streams = [s.get("codec_type") for s in d.get("streams", [])]
        return streams.count("audio"), float(d.get("format", {}).get("duration") or 0)
    except (ValueError, KeyError):
        return 0, None


def transcribe(api, wav_path):
    """Transcribe a wav through llamaswap's whisper-asr role."""
    boundary = "----ltx25verify"
    body = bytearray()
    body += (f"--{boundary}\r\n"
             f'Content-Disposition: form-data; name="model"\r\n\r\n'
             f"whisper-asr\r\n"
             f"--{boundary}\r\n"
             f'Content-Disposition: form-data; name="file"; '
             f'filename="{wav_path.name}"\r\n'
             f"Content-Type: audio/wav\r\n\r\n").encode()
    body += wav_path.read_bytes()
    body += f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        api.rsplit("/v1/", 1)[0] + "/v1/audio/transcriptions", data=bytes(body),
        headers={"Content-Type":
                 f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read()).get("text", "")


def check_speech_following(api, mp4_path, words):
    """Extract the mp4 soundtrack, transcribe it, match the scripted words."""
    wav = OUT_DIR / f"{mp4_path.stem}.check.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4_path),
                    "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    text = transcribe(api, wav).strip()
    wav.unlink(missing_ok=True)
    print(f"  transcript: \"{text}\"")
    hit = [w for w in words if re.search(re.escape(w), text, re.I)]
    ok = len(hit) >= max(1, len(words) - 1)
    print(f"  speech-following: {'PASS' if ok else 'FAIL'} "
          f"({len(hit)}/{len(words)} scripted words heard: {hit})")
    return ok, text


def sampler_loop(stop, lock):
    while not stop.is_set():
        v = vram_used_bytes()
        if v is not None:
            with lock:
                SAMPLES.append((time.time(), v))
        stop.wait(2)


SAMPLES = []


def print_sampler_log(take_started_at):
    """The sampler's steps/it lines from the container log for one take."""
    logs = subprocess.run(["docker", "logs", "llamaswap",
                           "--since", f"{int(time.time() - take_started_at) + 5}s"],
                          capture_output=True, text=True)
    lines = [l.strip() for l in (logs.stderr + logs.stdout).splitlines()
             if re.search(r"\d+/\d+ \[|it/s|s/it", l)]
    for l in lines[-14:]:
        print("    " + l)


def main():
    global SAMPLES
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default=DEFAULT_API, help="llamaswap base URL")
    ap.add_argument("--take", choices=["audio", "physics", "race", "all"],
                    default="all")
    ap.add_argument("--te-device", default="default",
                    help="text_encoder_device ('cpu' = RDNA3 workaround)")
    ap.add_argument("--unet", default="gguf", choices=["gguf", "int8"],
                    help="DiT loader: gguf (mmap'd Q6_K, default) or int8 "
                         "(VRAM-resident safetensors fast path)")
    args = ap.parse_args()
    api = args.api.rstrip("/") + "/v1/video/generations"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    takes = {
        "audio": dict(request={
            "prompt": AUDIO_PROMPT, "resolution": "480p", "duration": 5},
            check="speech"),
        "physics": dict(request={
            "prompt": PHYSICS_PROMPT, "resolution": "720p", "duration": 8},
            check=None),
        "race": dict(request={
            "prompt": RACE_PROMPT, "resolution": "720p", "duration": 8,
            "image": b64(pathlib.Path(RACE_FRAME))}, check=None),
    }
    if args.unet != "gguf":
        for t in takes.values():
            t["request"]["unet"] = args.unet
    order = ["audio", "physics", "race"]
    if args.take != "all":
        order = [args.take]

    stop, lock = threading.Event(), threading.Lock()
    th = threading.Thread(target=sampler_loop, args=(stop, lock), daemon=True)
    th.start()

    results = {}
    for name in order:
        print(f"\n=== take: {name} ===")
        t_start = time.time()
        meta = run_take(api, name, takes[name]["request"],
                        OUT_DIR / f"{name}.meta.json")
        print_sampler_log(t_start)
        if meta is None:
            results[name] = "FAILED"
            continue
        results[name] = "OK"
        tracks, dur = mp4_audio_tracks(OUT_DIR / f"{name}.mp4")
        print(f"  mp4: {dur:.2f}s, audio streams: {tracks} "
              f"({'generated audio muxed' if tracks else 'NO AUDIO TRACK'})")
        if takes[name]["check"] == "speech":
            ok, _ = check_speech_following(api, OUT_DIR / f"{name}.mp4",
                                           AUDIO_EXPECTED_WORDS)
            results[name] = "OK (speech-following PASS)" if ok else \
                "OK (SPEECH-FOLLOWING FAIL — try --te-device cpu)"

    stop.set()
    th.join(timeout=5)
    print("\n=== SUMMARY ===")
    for name, res in results.items():
        print(f"  {name:8s} {res}")


if __name__ == "__main__":
    main()
