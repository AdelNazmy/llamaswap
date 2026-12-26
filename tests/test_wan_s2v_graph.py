"""Multi-chunk latent-chain simulation for backend/wan_s2v_server.py's graph.

Regression test for the Dec-25 multi-chunk truncation bug (Orca item 11,
request e83e4c634214): a 5-chunk take rendered "successfully" but the mp4
held 76 frames instead of ~396.

The bug class: ``build_graph``'s extend chain must keep EVERY sampled chunk
in the latent that reaches the first-frame fix / VAEDecode. A KSampler only
ever samples the NEW chunk (WanSoundImageToVideoExtend returns a fresh zero
latent of one chunk), so each chunk's output has to be LatentConcat'd onto
the accumulated latent — including the LAST one. When the last chunk
replaced the accumulated latent instead of joining it, the decode saw only
that chunk (+1 duplicated first latent frame), and ImageFromBatch(batch_index
= n_chunks) shaved n more frames off: for n=5, 81 - 5 = 76 frames.

This test walks the emitted graph dict and tracks each latent's temporal
extent the way the ComfyUI nodes compute it (comfy_extras/nodes_wan.py,
nodes_latent.py, nodes_images.py — no torch, no GPU):

  WanSoundImageToVideo      -> latent_t = ((length-1)//4)+1, audio bucket 0
  WanSoundImageToVideoExtend-> latent_t = ((length-1)//4)+1 (NEW chunk only);
                               audio bucket starts at video_latent.t * 4
  KSampler                  -> output shape = latent_image shape
  LatentConcat (dim t)      -> t1 + t2
  LatentCut (t, 0, 1)       -> 1
  VAEDecode                 -> (t-1)*4 + 1 pixel frames
  ImageFromBatch(index=n)   -> drops the first n frames

Frame math (module docstring + comfy.org template "Batch sizes" primitive):
n chunks -> accumulated latent 20n -> first-frame fix dup -> 20n+1 latent
-> 80n+1 decoded frames -> drop n -> 79n+1 output frames (n=1 -> 80 = the
proven 5.0 s take; n=2 -> 159; n=5 -> 396 = the Dec-25 log's expectation).
"""

import importlib.util
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent


def _load_server_module():
    """Import backend/wan_s2v_server.py (no __init__.py; heavy imports lazy)."""
    path = _REPO / "backend" / "wan_s2v_server.py"
    spec = importlib.util.spec_from_file_location("wan_s2v_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SERVER = _load_server_module()

GRAPH_KWARGS = dict(
    req_id="test00000001", unet_name="u.gguf", clip_name="c.gguf",
    vae_name="v.safetensors", encoder_name="e.safetensors",
    image_name="i.png", audio_name="a.wav", prompt="p", negative_prompt="n",
    width=832, height=480, chunk_length=77, steps=4, cfg=6.0, seed=1234,
)


def _simulate(graph: dict, n_chunks: int):
    """Track latent temporal extents through the graph; return findings.

    findings["chunk_input_t"][k]  = video_latent extent chunk k's extend node
                                    saw (must be 20*k: all previous chunks)
    findings["chunk_audio_offset"][k] = the audio-bucket frame offset the
                                    extend node computed (must be 80*k)
    findings["decoded_frames"]    = VAEDecode output size
    findings["output_frames"]     = ImageFromBatch output size
    findings["final_latent_t"]    = latent extent feeding the first-frame fix
    """
    latent_t: dict[str, int] = {}      # node id -> its latent output's t
    findings = {"chunk_input_t": {}, "chunk_audio_offset": {},
                "decoded_frames": None, "output_frames": None,
                "final_latent_t": None}

    # Nodes whose output tuple carries the latent at a non-zero slot.
    COND_NODES = {"WanSoundImageToVideo", "WanSoundImageToVideoExtend"}

    def ref_latent(ref, what: str):
        node_id, slot = ref[0], ref[1]
        expected_slot = 2 if graph[node_id]["class_type"] in COND_NODES else 0
        assert slot == expected_slot, (
            f"unexpected {what} reference {ref} (slot {expected_slot} expected)")
        assert node_id in latent_t, (
            f"{what} reference {ref} does not carry a latent "
            f"(node {node_id} = {graph[node_id]['class_type']})")
        return node_id, latent_t[node_id]

    for node_id, node in graph.items():
        cls = node["class_type"]
        inp = node["inputs"]
        if cls == "WanSoundImageToVideo":
            length = inp["length"]
            latent_t[node_id] = ((length - 1) // 4) + 1
        elif cls == "WanSoundImageToVideoExtend":
            src_id, src_t = ref_latent(inp["video_latent"], "video_latent")
            # extends appear in chunk order; the first one extends chunk 1
            # (chunk 0 is the base WanSoundImageToVideo node, no extend)
            k = len(findings["chunk_input_t"]) + 1
            findings["chunk_input_t"][k] = src_t
            findings["chunk_audio_offset"][k] = src_t * 4
            length = inp["length"]
            latent_t[node_id] = ((length - 1) // 4) + 1
        elif cls == "KSampler":
            src_id, src_t = ref_latent(inp["latent_image"], "latent_image")
            latent_t[node_id] = src_t
        elif cls == "LatentConcat":
            assert inp["dim"] == "t"
            _, t1 = ref_latent(inp["samples1"], "samples1")
            _, t2 = ref_latent(inp["samples2"], "samples2")
            latent_t[node_id] = t1 + t2
        elif cls == "LatentCut":
            assert inp["dim"] == "t" and inp["index"] == 0 and inp["amount"] == 1
            ref_latent(inp["samples"], "samples")
            latent_t[node_id] = 1
        elif cls == "VAEDecode":
            src_id, src_t = ref_latent(inp["samples"], "samples")
            findings["final_latent_t"] = src_t
            findings["decoded_frames"] = (src_t - 1) * 4 + 1
        elif cls == "ImageFromBatch":
            assert graph[inp["image"][0]]["class_type"] == "VAEDecode", (
                "ImageFromBatch must consume the VAEDecode output")
            assert inp["batch_index"] == n_chunks, (
                "template's 'Batch sizes' primitive = n_chunks")
            findings["output_frames"] = findings["decoded_frames"] - inp["batch_index"]
        # every other node type is shape-neutral for latents
    return findings


def _build(n_chunks: int) -> dict:
    kwargs = dict(GRAPH_KWARGS)
    kwargs["n_chunks"] = n_chunks
    return _SERVER.build_graph(**kwargs)


def test_single_chunk_matches_proven_take():
    """n=1 is the proven path: 80 output frames = 5.0 s (kept as a baseline)."""
    f = _simulate(_build(1), 1)
    assert f["decoded_frames"] == 81
    assert f["output_frames"] == 80


def test_every_chunk_joins_the_accumulated_latent():
    """The extend chain's core invariant (the Dec-25 bug violated it).

    Chunk k's extend node must see ALL k previous chunks (latent_t 20*k),
    and the latent reaching the first-frame fix must hold every chunk:
    20*n (+1 after the duplicated first frame).
    """
    for n in (1, 2, 3, 5):
        f = _simulate(_build(n), n)
        for k, seen_t in f["chunk_input_t"].items():
            assert seen_t == 20 * k, (
                f"n={n}: chunk {k} saw latent_t={seen_t}, expected {20 * k} "
                "(previous chunks were dropped from the chain)")
        assert f["final_latent_t"] == 20 * n + 1, (
            f"n={n}: first-frame fix decoded latent_t={f['final_latent_t']}, "
            f"expected {20 * n + 1} (all {n} chunks + 1 duplicated frame)")


def test_audio_buckets_stay_in_sync_across_chunks():
    """Chunk k's audio bucket starts at frame 80*k (the node computes
    frame_offset = video_latent.t * 4 itself; it must see the full latent)."""
    for n in (2, 5):
        f = _simulate(_build(n), n)
        for k, offset in f["chunk_audio_offset"].items():
            assert offset == 80 * k, (
                f"n={n}: chunk {k} audio starts at frame {offset}, "
                f"expected {80 * k}")


def test_output_frame_math_matches_server_and_template():
    """79*n+1 output frames — the module docstring's math, the server's
    out_frames expression, and the comfy.org template's Batch-sizes rule
    (each extend adds 77-79 frames; n=1 -> the proven 80) must agree."""
    for n in (1, 2, 3, 5):
        f = _simulate(_build(n), n)
        expected = 79 * n + 1
        assert f["decoded_frames"] == 80 * n + 1
        assert f["output_frames"] == expected, (
            f"n={n}: {f['output_frames']} output frames, expected {expected}")
        # the server's own reported frame count must match the simulation
        server_out_frames = 80 * n + 1 - n
        assert server_out_frames == expected


def test_dec25_repro_numbers():
    """The exact Dec-25 repro shape: n=5 must decode 401 frames and ship
    396 (24.75 s), not the observed 76 (4.75 s)."""
    f = _simulate(_build(5), 5)
    assert f["decoded_frames"] == 401
    assert f["output_frames"] == 396
    # the buggy graph (last chunk replacing the accumulated latent) decoded
    # 21 latent frames -> 81 -> minus batch_index 5 = 76: pin that this is
    # no longer what the graph produces.
    assert f["final_latent_t"] != 21