#!/usr/bin/env python3
"""CUDA role checks after the rebuild: the 4070 Ti must keep serving
image (sd.cpp) and music (audio.cpp) while video moved to the R9700."""
import json, subprocess, sys, urllib.request, pathlib

OUT = pathlib.Path("/home/adnathan/llamaswap/data/nightshift/pilot")
BASE = "http://localhost:9090"


def post(path, payload, out, ctype="application/json"):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            data = r.read()
            ct = r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:400].decode(errors="replace"))
        return 1
    out.write_bytes(data)
    print(f"{path} -> {out.name}: {len(data)} bytes ({ct or 'no ct'})")
    return 0


mode = sys.argv[1]
if mode == "image":
    rc = post("/v1/images/generations",
              {"model": "flux-schnell",
               "prompt": "a small red cube on a white table, product photo",
               "size": "512x512", "n": 1, "response_format": "b64_json"},
              OUT / "role-check-image.png")
    if rc == 0:
        try:
            env = json.loads((OUT / "role-check-image.png").read_text())
            import base64 as _b64
            png = _b64.b64decode(env["data"][0]["b64_json"])
            (OUT / "role-check-image.png").write_bytes(png)
            print("image: decoded OpenAI b64_json envelope ->", len(png), "bytes")
        except (ValueError, KeyError, IndexError):
            print("image: response was raw bytes (no envelope)")
elif mode == "music":
    rc = post("/v1/audio/music",
              {"model": "minimax-music3",
               "input": "a gentle 8 second piano jingle, warm and simple",
               "duration": 8},
              OUT / "role-check-music.wav")
    if rc == 0:
        probe = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration,format_name", "-of", "json",
             str(OUT / "role-check-music.wav")],
            capture_output=True, text=True).stdout)
        print("music probe:", json.dumps(probe.get("format", {})))
else:
    print("mode must be image|music")
    rc = 2
sys.exit(rc)
