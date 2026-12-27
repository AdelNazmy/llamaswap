#!/usr/bin/env python3
"""Verification takes against llamaswap /v1/video/generations (R9700 lane).

Same request shape as make-take.py (first frame + song audio, Lightning
rank64 LoRA, 4 steps, 480p default) with two deliberate differences:
  * "cfg": 1.0 is sent EXPLICITLY — the Lightning distill recipe (the
    route docs in app/main.py pin steps 4 + cfg 1.0). make-take.py omits
    cfg and the server then defaults to 6.0, which is wrong for the
    distill LoRA and doubles compute (CFG > 1 adds the uncond pass).
  * "response_format": "json" so the backend's metadata (frames, chunks,
    duration_sec, elapsed_sec) comes back and is checked, and ffprobe
    counts the mp4's real video frames.

Modes:
  warmup — 1-chunk draft (duration 5): proves the wiring and warms the
           model; must return 80 frames / 5.0 s / 1 chunk.
  take   — THE full 20 s request: duration 20 (no chunks field — the
           bug scenario), which the server must round UP to whole
           77-frame chunks: 5 chunks -> 79*5+1 = 396 frames = 24.75 s
           (>= the 20 s song; the cut stage trims the tail).
"""
import base64, json, pathlib, subprocess, sys, urllib.request

PILOT = pathlib.Path("/home/adnathan/llamaswap/data/nightshift/pilot")
FRAME = PILOT / "first-frame.png"
SONG = PILOT / "song-chunk.wav"
SONG_FULL = PILOT / "song-20s.wav"
LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"

MODE = sys.argv[1] if len(sys.argv) > 1 else "take"
if MODE == "warmup":
    OUT = PILOT / "warmup-1chunk.mp4"
    BODY = {"duration": 5}
else:
    OUT = PILOT / "verify-20s-r9700.mp4"
    BODY = {"duration": 20}

if not SONG.exists():
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(SONG_FULL),
                    "-t", "20", "-c", "copy", str(SONG)], check=True)


def b64(path):
    return "data:application/octet-stream;base64," + \
        base64.b64encode(path.read_bytes()).decode()


payload = {"model": "wan-s2v-14b", "image": b64(FRAME), "audio": b64(SONG),
           "lora": LORA, "lora_strength": 1.0, "steps": 4, "cfg": 1.0,
           "response_format": "json", **BODY}
req = urllib.request.Request(
    "http://localhost:9090/v1/video/generations",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=5400) as r:
        body = json.loads(r.read())
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read()[:800].decode(errors="replace"))
    sys.exit(1)

video = base64.b64decode(body.pop("video"))
OUT.write_bytes(video)
print("response metadata:", json.dumps(body, indent=2))
print("saved", OUT, len(video), "bytes")

probe = json.loads(subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
     "-show_entries", "stream=nb_read_frames,r_frame_rate,width,height,duration",
     "-of", "json", str(OUT)],
    capture_output=True, text=True, check=True).stdout)
stream = probe["streams"][0]
aprobe = json.loads(subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "a:0",
     "-show_entries", "stream=codec_name,duration",
     "-of", "json", str(OUT)],
    capture_output=True, text=True, check=True).stdout)
print("ffprobe video:", json.dumps(stream))
print("ffprobe audio:", json.dumps(aprobe["streams"]))

got = int(stream["nb_read_frames"])
chunks = body.get("chunks")
if MODE == "warmup":
    ok = got == 80 and chunks == 1
    print(f"RESULT: {'PASS' if ok else 'FAIL'} "
          f"(expected 80 frames / 1 chunk; mp4={got}, chunks={chunks})")
else:
    expected = 79 * (chunks or 0) + 1
    ok = chunks == 5 and got == expected == 396 and body.get("frames") == 396
    print(f"RESULT: {'PASS' if ok else 'FAIL'} "
          f"(expected 5 chunks -> 396 frames (~24.75 s, covers the 20 s "
          f"song); mp4={got}, response={body.get('frames')}, "
          f"chunks={chunks})")
sys.exit(0 if ok else 1)
