"""Graph-structure tests for backend/ltx25_server.py (LTX-2.5, role video).

The graph must reproduce the official ComfyUI LTX-2.5 distilled templates
("Text to Video (LTX-2.5)" / "Image to Video (LTX-2.5)", baked into the image
as blueprints) with the template's UNETLoader swapped for ComfyUI-GGUF's
UnetLoaderGGUF and the template's first-frame resize done in the wrapper.

What the tests pin down (walking the emitted dict; no torch, no GPU):

  LAYOUT    loaders -> conditioning -> AV latents -> stage 1 (8-step
            ManualSigmas schedule) -> separate -> 2x latent upsample ->
            stage 2 (3-step refine schedule) -> separate -> tiled video
            decode + audio decode -> CreateVideo -> SaveVideo
  AV LATENT LTXVConcatAVLatent joins the video and audio latents into the
            2-batch stack the model samples; LTXVSeparateAVLatent splits it
            back (slot 0 = video, slot 1 = audio) after EVERY stage, and
            stage 2's concat must carry the stage-1 split's AUDIO latent
            through (the refine re-denoises it from sigma 0.85).
  I2V       an image request imposes the first frame INTO the latent at BOTH
            stages: LTXVImgToVideoInplace(strength 0.7) after the empty
            latent, LTXVImgToVideoInplace(strength 1.0) after the upsample.
            Text-to-video omits the inplace nodes entirely.
  LENGTH    length = frames + 1 (official math: 5 s @ 24 fps -> 121) flows
            into BOTH EmptyLTXVLatentVideo.length and
            LTXVEmptyLatentAudio.frames_number.
  DECODE    VAEDecodeTiled consumes the video slot and LTXVAudioVAEDecode
            the audio slot of the LAST separate node; CreateVideo muxes both.
  SEEDS     stage 2's noise derives from the request seed (seed + 1) so a
            take stays reproducible (the template hardcodes 42 — deliberate
            deviation, see the wrapper docstring).
"""

import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent


def _load_server_module():
    """Import backend/ltx25_server.py (no __init__.py; heavy imports lazy)."""
    path = _REPO / "backend" / "ltx25_server.py"
    spec = importlib.util.spec_from_file_location("ltx25_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SERVER = _load_server_module()

GRAPH_KWARGS = dict(
    req_id="test00000001", unet_name="ltx-2.5-22b-distilled-transformer-"
    "comfy-int8-convrot.safetensors", unet_class="UNETLoader",
    clip_name="gemma4-12b-with-proj.safetensors",
    video_vae_name="video-vae.safetensors",
    audio_vae_name="audio-vae.safetensors",
    upscaler_name="upscaler-x2.safetensors",
    prompt="p", negative_prompt="n",
    width=1280, height=704, frames=120, fps=24,
    steps2=3, cfg=1.0, audio_cfg=1.0, seed=1234,
)


def _build(**overrides) -> dict:
    kwargs = dict(GRAPH_KWARGS)
    kwargs.update(overrides)
    return _SERVER.build_graph(**kwargs)


def _classes(graph: dict) -> list[str]:
    return [node["class_type"] for node in graph.values()]


def _find(graph: dict, cls: str) -> list[tuple[str, dict]]:
    return [(nid, node["inputs"]) for nid, node in graph.items()
            if node["class_type"] == cls]


def test_official_two_stage_recipe_is_pinned():
    """The distilled recipe: 8-step + 3-step official sigma lists, dual-CFG
    guiders at cfg 1, euler_ancestral, tiled decode, SaveVideo output."""
    g = _build()
    sigmas = {inp["sigmas"] for _, inp in _find(g, "ManualSigmas")}
    assert sigmas == {_SERVER.SIGMAS_STAGE1, _SERVER.SIGMAS_STAGE2}, (
        "the stage schedules must be the official ManualSigmas strings")
    # 8 stage-1 intervals, 3 stage-2 intervals (trailing 0 terminates each).
    assert len(_SERVER.SIGMAS_STAGE1.split(",")) == 9
    assert len(_SERVER.SIGMAS_STAGE2.split(",")) == 4
    for _, inp in _find(g, "LTXVDualCFGGuider"):
        assert inp["video_cfg"] == 1.0 and inp["audio_cfg"] == 1.0, (
            "distilled LTX-2.5 samples at CFG 1 on both modalities")
    assert {inp["sampler_name"] for _, inp in _find(g, "KSamplerSelect")} == \
        {"euler_ancestral"}
    assert "UNETLoader" in _classes(g) and "UnetLoaderGGUF" not in _classes(g)
    assert _classes(g)[-1] == "SaveVideo"
    decode = _find(g, "VAEDecodeTiled")[0][1]
    assert (decode["tile_size"], decode["overlap"],
            decode["temporal_size"], decode["temporal_overlap"]) == \
        (512, 64, 64, 16)


def test_default_unet_is_resident_int8():
    """The DEFAULT DiT is the INT8-convrot safetensors via UNETLoader
    (VRAM-resident — no per-op GGUF dequant, no stage-to-stage thrash)."""
    g = _build()
    unet = _find(g, "UNETLoader")
    assert len(unet) == 1 and _find(g, "UnetLoaderGGUF") == []
    assert unet[0][1]["weight_dtype"] == "default"
    assert unet[0][1]["unet_name"].endswith("comfy-int8-convrot.safetensors")
    # the guiders consume the same loader output slot
    assert _find(g, "LTXVDualCFGGuider")[0][1]["model"] == [unet[0][0], 0]


def test_gguf_loader_is_opt_in():
    """'unet': 'gguf' swaps the loader for UnetLoaderGGUF on the Q6_K file —
    everything downstream identical (the GGUF lane is opt-in; no GGUF ships
    by default since the owner removed the distilled Q6_K)."""
    g = _build(unet_name="ltx-2.5-22b-distilled-Q6_K.gguf",
               unet_class="UnetLoaderGGUF")
    assert len(_find(g, "UnetLoaderGGUF")) == 1 and _find(g, "UNETLoader") == []
    assert _find(g, "UnetLoaderGGUF")[0][1]["unet_name"].endswith("Q6_K.gguf")


def test_official_two_stage_chain_shape():
    """concat -> stage 1 -> separate -> upsample -> concat -> stage 2 ->
    separate -> decode, with the stage-1 AUDIO latent riding into stage 2."""
    g = _build()
    (cat1, cat1_in) = _find(g, "LTXVConcatAVLatent")[0]
    (s1, _) = _find(g, "SamplerCustomAdvanced")[0]
    (sep1, sep1_in) = _find(g, "LTXVSeparateAVLatent")[0]
    (ups, _) = _find(g, "LTXVLatentUpsampler")[0]
    (cat2, cat2_in) = _find(g, "LTXVConcatAVLatent")[1]
    (s2, _) = _find(g, "SamplerCustomAdvanced")[1]
    (sep2, _) = _find(g, "LTXVSeparateAVLatent")[1]

    assert cat1_in["video_latent"] == ["9", 0]      # empty video latent
    assert cat1_in["audio_latent"] == ["10", 0]     # empty audio latent
    assert _find(g, "SamplerCustomAdvanced")[0][1]["latent_image"] == [cat1, 0]
    assert sep1_in["av_latent"] == [s1, 0]
    assert _find(g, "LTXVLatentUpsampler")[0][1]["samples"] == [sep1, 0]
    # stage 2's concat takes the UP-SAMPLED video and stage 1's AUDIO
    # (separate slot 1) — the refine re-denoises both modalities.
    assert cat2_in["video_latent"] == [ups, 0]
    assert cat2_in["audio_latent"] == [sep1, 1]
    assert _find(g, "SamplerCustomAdvanced")[1][1]["latent_image"] == [cat2, 0]
    assert _find(g, "LTXVSeparateAVLatent")[1][1]["av_latent"] == [s2, 0]


def test_decode_muxes_video_and_generated_audio():
    """VAEDecodeTiled gets the video slot, LTXVAudioVAEDecode the audio slot
    of the SAME (last) separate node; CreateVideo muxes them at the fps."""
    g = _build()
    (sep_last, _) = _find(g, "LTXVSeparateAVLatent")[-1]
    decode = _find(g, "VAEDecodeTiled")[0][1]
    audio_decode = _find(g, "LTXVAudioVAEDecode")[0][1]
    create = _find(g, "CreateVideo")[0][1]
    assert decode["samples"] == [sep_last, 0]
    assert audio_decode["samples"] == [sep_last, 1]
    assert create["images"] == [_find(g, "VAEDecodeTiled")[0][0], 0]
    assert create["audio"] == [_find(g, "LTXVAudioVAEDecode")[0][0], 0]
    assert create["fps"] == 24


def test_length_math_matches_official_template():
    """length = frames + 1 lands on BOTH the video latent and the audio
    latent (the official template wires fps*duration+1 into both nodes)."""
    for frames in (120, 192, 49):   # 5 s, 8 s, 2 s @ 24 fps
        g = _build(frames=frames)
        assert _find(g, "EmptyLTXVLatentVideo")[0][1]["length"] == frames + 1
        assert _find(g, "LTXVEmptyLatentAudio")[0][1]["frames_number"] == \
            frames + 1


def test_i2v_imposes_first_frame_at_both_stages():
    """Image-to-video: Preprocess -> Inplace(0.7) at stage 1 and
    Inplace(1.0) after the upsample, all fed by the same preprocessed image;
    t2v has NO inplace nodes at all."""
    g = _build(image_name="llamaswap_image_test00000001.png")
    inplaces = _find(g, "LTXVImgToVideoInplace")
    assert [inp["strength"] for _, inp in inplaces] == \
        [_SERVER.I2V_STAGE1_STRENGTH, _SERVER.I2V_STAGE2_STRENGTH]
    assert all(inp["bypass"] is False for _, inp in inplaces)
    (_, pre_in) = _find(g, "LTXVPreprocess")[0]
    assert _find(g, "LoadImage")[0][0] == pre_in["image"][0]
    # stage-1 inplace sits between the empty latent and the concat
    (cat1_in,) = [inp for _, inp in _find(g, "LTXVConcatAVLatent")[:1]]
    assert cat1_in["video_latent"] == [inplaces[0][0], 0]
    assert inplaces[0][1]["latent"] == ["9", 0]
    # stage-2 inplace re-imposes the frame INTO the upsampled latent
    (ups_id, _) = _find(g, "LTXVLatentUpsampler")[0]
    assert inplaces[1][1]["latent"] == [ups_id, 0]

    g_t2v = _build()
    assert _find(g_t2v, "LTXVImgToVideoInplace") == []
    assert not _find(g_t2v, "LoadImage")
    assert _find(g_t2v, "LTXVConcatAVLatent")[0][1]["video_latent"] == ["9", 0]


def test_single_stage_drops_the_upscale_chain():
    """upscale=false (steps2=0) removes the upscaler, stage-2 inplace,
    second concat/sampler/separate AND the upscaler loader; the decoders
    then consume the STAGE-1 split."""
    g = _build(steps2=0, upscaler_name="")
    classes = _classes(g)
    for cls in ("LTXVLatentUpsampler", "LatentUpscaleModelLoader",
                "SamplerCustomAdvanced"):
        assert classes.count(cls) == (1 if cls == "SamplerCustomAdvanced" else 0)
    assert _classes(g).count("LTXVSeparateAVLatent") == 1
    (sep1_id, _) = _find(g, "LTXVSeparateAVLatent")[0]
    assert _find(g, "VAEDecodeTiled")[0][1]["samples"] == [sep1_id, 0]
    assert _find(g, "LTXVAudioVAEDecode")[0][1]["samples"] == [sep1_id, 1]


def test_stage2_noise_follows_the_request_seed():
    """The stage-2 RandomNoise is seed+1 (template hardcodes 42; deviation is
    deliberate — see module docstring). Stage 1 gets the request seed."""
    g = _build(seed=987654321)
    noises = [inp["noise_seed"] for _, inp in _find(g, "RandomNoise")]
    assert noises == [987654321, 987654322]


def test_separate_audio_splice_consumes_the_decoded_soundtrack():
    """'separate_audio': true adds SaveAudioMP3 on the audio decode output —
    no extra sampling, the same soundtrack as the muxed mp4. (Flat inputs:
    SaveAudioAdvanced's DynamicCombo 'format' does not survive the API
    prompt path on this ComfyUI build.)"""
    g = _build()
    (audio_dec_id, _) = _find(g, "LTXVAudioVAEDecode")[0]
    _SERVER.add_separate_audio_node(g, "reqabc123")
    (save, inp) = _find(g, "SaveAudioMP3")[0]
    assert inp["audio"] == [audio_dec_id, 0]
    assert inp["filename_prefix"].startswith("ltx25_audio/reqabc123")
    assert inp["quality"] == "V0"


def test_a2v_freezes_the_supplied_song():
    """audio-to-video (lip sync): LoadAudio -> TrimAudioDuration ->
    LTXVAudioVAEEncode -> SetLatentNoiseMask(SolidMask 0) freezes the song's
    tokens; the mux uses the ORIGINAL waveform and NO audio decode runs."""
    g = _build(audio_name="llamaswap_audio_test00000001.wav", audio_start=12.5)
    trim = _find(g, "TrimAudioDuration")[0][1]
    assert trim["start_index"] == 12.5
    assert abs(trim["duration"] - 121 / 24) < 1e-9   # matches the video length
    (enc_id, enc_in) = _find(g, "LTXVAudioVAEEncode")[0]
    assert enc_in["audio"] == [_find(g, "TrimAudioDuration")[0][0], 0]
    mask = _find(g, "SetLatentNoiseMask")[0][1]
    assert _find(g, "SolidMask")[0][1]["value"] == 0.0
    assert mask["samples"] == [enc_id, 0]
    # stage-1 concat carries the FROZEN latent; stage-2 RE-MASKS the split
    assert _find(g, "LTXVConcatAVLatent")[0][1]["audio_latent"] == \
        [_find(g, "SetLatentNoiseMask")[0][0], 0]
    assert _find(g, "LTXVConcatAVLatent")[1][1]["audio_latent"] == \
        [_find(g, "SetLatentNoiseMask")[1][0], 0]
    assert len(_find(g, "SetLatentNoiseMask")) == 2
    # the mux takes the trimmed ORIGINAL waveform; no audio decode node
    assert _find(g, "CreateVideo")[0][1]["audio"] == \
        [_find(g, "TrimAudioDuration")[0][0], 0]
    assert _find(g, "LTXVAudioVAEDecode") == []
    # and there is no empty-audio latent in a2v
    assert _find(g, "LTXVEmptyLatentAudio") == []


def test_t2v_keeps_the_generated_audio_path():
    """Without 'audio', the graph keeps the generated soundtrack: empty
    audio latent -> sample -> audio decode -> mux, no a2v nodes."""
    g = _build()
    assert len(_find(g, "LTXVEmptyLatentAudio")) == 1
    assert _find(g, "LoadAudio") == [] and _find(g, "TrimAudioDuration") == []
    assert _find(g, "LTXVAudioVAEDecode")[0][1]["samples"] == \
        [_find(g, "LTXVSeparateAVLatent")[-1][0], 1]
    assert _find(g, "SetLatentNoiseMask") == []


def test_duration_to_frames_rounds_and_clamps():
    """round(duration*fps) snapped DOWN to the 8k grid, min 8 frames, capped
    below MAX_FRAMES (whole seconds @ 24 fps land exactly on the grid)."""
    f = _SERVER.duration_to_frames
    assert f(5.0, 24) == 120
    assert f(8.0, 24) == 192
    assert f(0.5, 24) == 8           # 12 -> snaps down to 8
    assert f(0.1, 24) == 8           # clamped up to the floor
    assert f(5.5, 24) == 128         # 132 -> snaps down to the grid
    assert f(999, 24) == (481 - 2) // 8 * 8  # clamped down, still on-grid
    # every snapped count decodes to exactly length = frames + 1 pixels
    for frames in (120, 128, 192, f(999, 24)):
        t = frames // 8 + 1
        assert (t - 1) * 8 + 1 == frames + 1
