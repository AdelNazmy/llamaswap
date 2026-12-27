#!/usr/bin/env python3
"""Build and POST the pilot video-take request to llamaswap /v1/video/generations."""
import base64, json, urllib.request, pathlib, subprocess

PILOT = pathlib.Path("/home/adnathan/llamaswap/data/nightshift/pilot")
frame = PILOT / "first-frame.png"
song = PILOT / "song-20s.wav"
out = PILOT / "take-1.mp4"
SECONDS = 20  # full song: lip sync and animation for the whole 20s (owner correction)

def b64(path):
    return "data:application/octet-stream;base64," + base64.b64encode(path.read_bytes()).decode()

chunk = PILOT / "song-chunk.wav"
if not chunk.exists():
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(song), "-t", str(SECONDS), "-c", "copy", str(chunk)], check=True)

payload = {"model": "wan-s2v-14b", "image": b64(frame), "audio": b64(chunk),
           "duration": 20,
           "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
           "lora_strength": 1.0, "steps": 4}
req = urllib.request.Request("http://localhost:9090/v1/video/generations",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        body = r.read()
        ct = r.headers.get("Content-Type", "")
        if "json" in ct:
            print(body[:1000].decode(errors="replace"))
        else:
            out.write_bytes(body)
            print("saved", out, len(body), "bytes", ct)
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read()[:800].decode(errors="replace"))
