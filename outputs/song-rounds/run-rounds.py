#!/usr/bin/env python3
"""Song rounds: audition the full NIGHT SHIFT lyric on the three local generators."""
import json, pathlib, subprocess, sys

ROUNDS = pathlib.Path("/home/adnathan/llamaswap/data/nightshift/song-rounds")
lyrics = (ROUNDS / "lyrics-full.txt").read_text().strip()
DURATION = 200  # upper bound; the model ends when the lyric ends

CAPTION = ("Genre: midnight deep house pop. BPM: 90. Key: D minor. Nocturnal, warm, wry studio "
           "production with tape hiss. Vocals: warm female lead, English vocal language, "
           "half-spoken verses, sung chorus. Arrangement: muted disco bass, Rhodes electric piano, "
           "telegraph-pulse percussion, soft backbeat claps.")

JOBS = [
    ("music3", "minimax-music3"),
    ("yue2", "yue2-3b"),
    ("ace", "ace-step-xl-turbo"),
]

for tag, model in JOBS:
    payload = {"model": model, "input": CAPTION, "lyrics": lyrics,
               "duration": DURATION, "response_format": "wav"}
    req_file = ROUNDS / f"request-{tag}.json"
    req_file.write_text(json.dumps(payload))
    out = ROUNDS / f"take-{tag}.wav"
    print(f"=== {model} -> {out.name}", flush=True)
    r = subprocess.run(
        ["curl", "-s", "-X", "POST", "http://localhost:9090/v1/audio/music",
         "-H", "Content-Type: application/json", "-d", f"@{req_file}", "-o", str(out),
         "--max-time", "3000"],
        capture_output=True, text=True)
    head = out.read_bytes()[:200] if out.exists() else b""
    if head.startswith(b"{"):
        print(f"ERROR from {model}: {head.decode(errors='replace')[:400]}", flush=True)
    else:
        dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", str(out)], capture_output=True, text=True)
        print(f"OK {model}: {out.stat().st_size} bytes, {dur.stdout.strip()} s", flush=True)
print("ALL ROUNDS DONE", flush=True)
