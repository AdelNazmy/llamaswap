# LTX-2.5 as a second video role in llamaswap — verification report

Branch: `ltx-2.5` (worktree `/home/adnathan/orca/workspaces/llamaswap/ltx-2.5`),
based on `origin/local-video-backend` (df0ce8d). 10 commits, 84 tests green,
no merge to main, no push.

## What was built

- `backend/ltx25_server.py` — ComfyUI wrapper (role `ltx-2.5`, port 8116)
  building the official LTX-2.5 distilled template as an API graph:
  t2v + i2v (first frame imposed at both stages), native generated audio
  always muxed into the mp4 (`separate_audio: true` also returns an mp3),
  two-stage OR single-stage distilled recipe, GGUF or resident-INT8 DiT.
- `backend/ltx-2.5-r9700.yaml` — role on the r9700 gpu group,
  `HIP_VISIBLE_DEVICES=0`, capabilities `[video, text-to-video,
  image-to-video, native-audio]` (no `audio-driven` → image/audio optional).
- `app/main.py` — modelless video requests keep landing on wan-s2v-14b
  (`meta.default: true` on its yaml); required image/audio fields are now
  capability-driven (only `audio-driven` models require them).
- `docker-compose.video.yml` — LTX weights ride the base /opt/models mount.
- `scripts/deploy.sh` — warns + prints fetch commands when the license-gated
  LTX weights are missing; `docker-compose.yml` pins compose project name
  `llamaswap` (worktree dirs with dots were invalid project names).
- `scripts/verify-ltx25.py` + `tests/test_ltx25_graph.py` (9 graph tests).

ComfyUI support was NATIVE — the pinned v0.50.0 ships the LTX-2.5 nodes and
the pinned ComfyUI-GGUF (6ea2651) accepts the `ltxv` GGUF arch. No custom
node, no image-layer changes.

## How to call it

Text-to-video (default recipe, single-stage INT8):
```json
{"model": "ltx-2.5",
 "prompt": "A cinematic physics visualization: an electron fired at a double slit...",
 "resolution": "720p", "duration": 8, "seed": 42}
```
Image-to-video (first frame; base64/data URL/path in-container):
```json
{"model": "ltx-2.5",
 "image": "data:image/jpeg;base64,...",
 "prompt": "Cinematic low tracking camera beside a matte-red armed race car...",
 "resolution": "720p", "duration": 8, "seed": 42}
```
Response: binary mp4 by default (`response_format: "json"` for metadata +
optional `"audio"` mp3). Options: `"upscale": true` (official two-stage
8+3 recipe — sharpest, ~5x slower), `"unet": "gguf"|"int8"`,
`"text_encoder_device": "cpu"` (RDNA3 workaround), `"fps": 24`,
`"width"/"height"` (multiples of 32), `"separate_audio": true`.
`POST http://localhost:11434/v1/video/generations`.

## Verification (all artifacts in `data/ltx-2.5/`)

| take | recipe | unet | wall | VRAM peak | s/it |
|---|---|---|---|---|---|
| audio sanity 5s 480p t2v | two-stage | GGUF | 233.8 s | 30.58 GiB | 4.0 / 26.2 |
| physics 8s 720p t2v | two-stage | GGUF | 1504.4 s | 31.84 GiB | 21.7 / 380.0 |
| physics 8s 720p t2v | single-stage (NEW DEFAULT) | INT8 | 314.2 s | 28.26 GiB | 15.8 / — |
| race 8s 720p i2v | single-stage (NEW DEFAULT) | INT8 | 178.6 s | 31.80 GiB | ~15.5 / — |

- `audio.mp4` 5.042 s — whisper transcription of its soundtrack read the
  scripted line verbatim ("Hello, this is LTX speaking. Can you hear me
  clearly?", 4/4 words) → the RDNA3 text-encoder speech bug does NOT
  reproduce on the R9700 (RDNA4).
- `physics.mp4` 8.042 s, `race.mp4` 8.042 s — both ship the generated
  soundtrack muxed in; `race` is i2v from `/tmp/opencode/bullet-race/frame-3.jpg`.
- NOTE: the INT8 single-state takes overwrote `physics.mp4` (the two-stage
  GGUF artifact); its numbers are in the table above.

## Timing findings

- The 2×-refine stage of the two-stage recipe is the wall: 380 s/it GGUF /
  291 s/it INT8 at 2560×1408 vs 16–22 s/it stage 1. Resident INT8 weights
  (`"unet": "int8"`) buy ~1.3–1.4× per step; the recipe change
  (single-stage default) is what makes takes ~3–5 min.
- The wrapper clears the ComfyUI queue at boot and before every take
  (zombie-job hygiene) and uses the `/api/`-prefixed ComfyUI routes.

## Owner decisions / leftovers

1. Recipe default is single-stage (owner call mid-task); two-stage is
   opt-in via `"upscale": true`.
2. INT8 resident weights are the fast path; the 20 GB file lives at
   `/opt/models/ltx-2.5/diffusion_models/` (downloaded by owner).
3. `wan_s2v_server.py` still uses ComfyUI's deprecated unprefixed routes
   (warning-only on the pinned v0.50.0) — left untouched to keep wan
   behavior unchanged.
4. The old megamouth compose project was replaced by project `llamaswap`
   (deployed from this worktree; stack healthy: llamaswap + open-webui +
   portainer).
