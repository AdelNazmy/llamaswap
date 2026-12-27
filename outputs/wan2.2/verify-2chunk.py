#!/usr/bin/env python3
"""GPU verification for the multi-chunk truncation fix (Orca item 11).

A 2-chunk wan-s2v take on the fast lane (480p, Lightning 4-step LoRA):
the fixed extend chain must decode 79*n+1 = 159 frames (9.94 s) for n=2,
not the 76-frame single-chunk truncation of the Dec-25 bug (where the
final chunk REPLACED the accumulated latent instead of joining it).

Checks both the response metadata (frames/duration_sec/chunks) and an
ffprobe frame count of the saved mp4's video stream. The 19.98 s audio
is sent as-is: the backend buckets only the first 160 frames (10 s) for
2 chunks, and the muxer keeps the longer audio track (harmless; the cut
stage trims).
"""
import base64, json, pathlib, subprocess, sys, urllib.request

PILOT = pathlib.Path("/home/adnathan/llamaswap/data/nightshift/pilot")
frame = PILOT / "first-frame.png"
song = PILOT / "song-chunk.wav"
out = PILOT / "verify-2chunk.mp4"
CHUNKS = 2
EXPECTED_FRAMES = 79 * CHUNKS + 1  # 159 (template math; n=1 -> the proven 80)


def b64(path):
    return "data:application/octet-stream;base64," + base64.b64encode(path.read_bytes()).decode()


payload = {
    "model": "wan-s2v-14b",
    "image": b64(frame),
    "audio": b64(song),
    "chunks": CHUNKS,  # explicit chunk count (wins over duration)
    "response_format": "json",
    "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    "lora_strength": 1.0,
    "steps": 4,
}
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
out.write_bytes(video)
print("response metadata:", json.dumps(body, indent=2))
print("saved", out, len(video), "bytes")

probe = json.loads(subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
     "-show_entries", "stream=nb_read_frames,r_frame_rate,width,height",
     "-of", "json", str(out)],
    capture_output=True, text=True, check=True).stdout)
stream = probe["streams"][0]
got = int(stream["nb_read_frames"])
print("ffprobe video stream:", json.dumps(stream))
ok_frames = got == EXPECTED_FRAMES
ok_meta = body.get("frames") == EXPECTED_FRAMES and body.get("chunks") == CHUNKS
print(f"RESULT: {'PASS' if ok_frames and ok_meta else 'FAIL'} "
      f"(expected {EXPECTED_FRAMES} frames, response={body.get('frames')}, "
      f"mp4={got})")
sys.exit(0 if ok_frames and ok_meta else 1)