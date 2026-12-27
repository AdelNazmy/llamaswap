#!/bin/sh
# NIGHT SHIFT — one minute of lip-synced song via LTX-2.5 a2v, as four
# ~15.04 s segment takes (the model's practical window) stitched losslessly.
# Same first frame everywhere (character continuity), per-section shots so
# the cuts read as camera changes.
#
# Lives in the repo and resolves the workspace root from its own location,
# so it runs from any cwd. Preflight-checks the song, the first frame and
# the llamaswap endpoint before spending GPU time.
#
# Usage: scripts/nightshift-minute.sh
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/ltx-2.5"
SONG="$ROOT/outputs/nightshift-draft1.wav"
FRAME="/home/adnathan/llamaswap/data/nightshift/pilot/first-frame.png"

[ -f "$SONG" ]  || { echo "song missing: $SONG"; exit 1; }
[ -f "$FRAME" ] || { echo "first frame missing: $FRAME"; exit 1; }
curl -fsS -m 5 http://localhost:11434/health >/dev/null \
  || { echo "llamaswap endpoint not healthy on :11434"; exit 1; }
mkdir -p "$OUT"
export NS_ROOT="$ROOT"

python3 - <<'PYEOF'
import base64, json, os, pathlib, subprocess, time, urllib.request

ROOT = pathlib.Path(os.environ["NS_ROOT"])
OUT = ROOT / "data" / "ltx-2.5"
SONG = str(ROOT / "outputs" / "nightshift-draft1.wav")
FRAME = "/home/adnathan/llamaswap/data/nightshift/pilot/first-frame.png"
SEG = 15            # seconds per segment (360 frames + 1, on the 8-frame grid)
TRIM = 361 / 24     # exact trim duration = video length

def b64(p):
    return "data:application/octet-stream;base64," + base64.b64encode(
        pathlib.Path(p).read_bytes()).decode()

SHOTS = [
    # 0-15s: verse 1, spoken at the console
    "A close-up of a young woman with short dark hair wearing a radio "
    "operator headset in a warm lamp-lit crisis-line booth at night, speaking "
    "calmly into the microphone, lips following the words exactly, eyes "
    "scanning a small patch panel, moody practical lamplight, shallow depth "
    "of field, static intimate camera.",
    # 15-30s: pre-chorus, the lamp and the patch cables
    "The same young woman in the radio operator headset leans toward the "
    "patch panel and plugs a cable home, lips moving softly in song, the "
    "desk lamp turning slowly, her fingers precise on the connectors, warm "
    "nocturnal glow, slow camera push-in over her shoulder.",
    # 30-45s: chorus, bright
    "The same young woman leans back and sings brightly into the headset "
    "mic, lips following the melody exactly, subtle head sway with the beat, "
    "booth lights pulsing softly to the music, tape-saturated warmth, slow "
    "intimate orbiting camera.",
    # 45-60s: chorus continues, wider booth shot
    "A wider shot through the booth window: the same young woman in the "
    "radio headset sings the hook with quiet conviction, city lights and "
    "soft radio-room glow behind her, her lips locked to the song, gentle "
    "hand on the mixer fader, slow lateral tracking camera.",
]

seg_files = []
for i, shot in enumerate(SHOTS):
    f = OUT / f"nightshift-seg{i}.mp4"
    # Resume support: a completed segment is kept (the Dec-27 run lost
    # segment 1 to a GPU fault with segment 0 already rendered). Delete the
    # seg file to re-render that segment.
    if f.is_file() and f.stat().st_size > 0 \
            and (OUT / f"nightshift-seg{i}.meta.json").is_file():
        print(f"segment {i}: {f.name} exists — skipping (delete it to re-render)")
        seg_files.append(f)
        continue
    start = round(i * TRIM, 4)
    req = {
        "model": "ltx-2.5",
        "prompt": shot,
        "image": b64(FRAME),
        "audio": b64(SONG),
        "audio_start": start,
        "resolution": "720p", "duration": SEG, "seed": 304,
        "response_format": "json",
    }
    r = urllib.request.Request(
        "http://localhost:11434/v1/video/generations",
        data=json.dumps(req).encode(),
        headers={"Content-Type": "application/json"})
    # A GPU fault kills the ComfyUI child mid-take; the wrapper's
    # ensure_alive() restarts it, so the retry lands on a fresh process —
    # the state every successful take so far has run in. Up to 3 attempts.
    for attempt in range(1, 4):
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(r, timeout=3600) as resp:
                data = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            detail = e.read()[:200].decode(errors="replace")
            if attempt == 3:
                print(f"segment {i}: giving up after 3 attempts — HTTP",
                      e.code, detail)
                raise SystemExit(1)
            print(f"segment {i}: attempt {attempt} failed (HTTP {e.code} "
                  f"{detail}) — child restarts; retrying in 20s")
            time.sleep(20)
        except urllib.error.URLError as e:
            if attempt == 3:
                print(f"segment {i}: giving up after 3 attempts — {e.reason}")
                raise SystemExit(1)
            print(f"segment {i}: attempt {attempt} unreachable "
                  f"({e.reason}) — retrying in 20s")
            time.sleep(20)
    wall = time.monotonic() - t0
    f = OUT / f"nightshift-seg{i}.mp4"
    f.write_bytes(base64.b64decode(data["video"]))
    seg_files.append(f)
    meta = {k: v for k, v in data.items() if k not in ("video", "audio")}
    meta.update(wall_sec=round(wall, 1), mp4=str(f), audio_start=start,
                song=SONG, first_frame=FRAME)
    (OUT / f"nightshift-seg{i}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"segment {i} OK: {f.name} {f.stat().st_size / 2**20:.1f} MiB "
          f"wall {wall:.1f}s (start {start}s, {data.get('frames')} frames)")

# stitch losslessly
lst = OUT / "nightshift-concat.txt"
lst.write_text("".join(f"file '{f}'\n" for f in seg_files))
r = subprocess.run(
    ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
     "-i", str(lst), "-c", "copy", str(OUT / "nightshift-minute.mp4")],
    capture_output=True, text=True)
if r.returncode != 0:
    print("concat failed:", r.stderr[:400])
    raise SystemExit(1)
print("STITCHED: nightshift-minute.mp4",
      round((OUT / "nightshift-minute.mp4").stat().st_size / 2**20, 1), "MiB")
PYEOF

ffprobe -v error -show_entries format=duration \
  -of default=noprint_wrappers=1:nokey=1 "$OUT/nightshift-minute.mp4"
