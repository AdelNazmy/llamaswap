#!/usr/bin/env sh
# Download the TTS/ASR model weights used by the llamaswap audio backends
# into the shared model root (/opt/models by default — the same directory
# docker-compose mounts into the container).
#
# Existing files are skipped ("download the *missing* models"), so this
# script is idempotent and safe to re-run.
#
# Usage:
#   ./scripts/download-models.sh [bundle ...]
#
# Bundles (no args = default set: tts asr whisper):
#   tts      OuteTTS 1.0 1B Q8_0 GGUF  (audio.cpp -> /opt/audio.cpp
#            family `outetts`, used by backend/outetts-tts.yaml)
#   tts-qwen3 Qwen3-TTS 12Hz 0.6B Q8_0 (audio.cpp family `qwen3_tts`,
#            alternative TTS backend)
#   asr      Qwen3-ASR 0.6B Q8_0 GGUF  (audio.cpp family `qwen3_asr`,
#            used by backend/qwen3-asr.yaml)
#   whisper  ggml-base.en (whisper.cpp, used by backend/whisper-asr.yaml)
#   whisper-multi  ggml-base (multilingual whisper.cpp; enables real
#            translation for /v1/audio/translations — point whisper-asr.yaml's
#            -m at ggml-base.bin to use it)
#   flux-schnell FLUX.1-schnell q8_0 GGUF  (stable-diffusion.cpp,
#            used by backend/flux-schnell.yaml)
#   flux-vae  FLUX VAE ae.safetensors     (shared FLUX auxiliary)
#   flux-clip_l FLUX clip_l text encoder  (shared FLUX auxiliary)
#   flux-t5xxl FLUX t5xxl text encoder    (shared FLUX auxiliary, ~10 GB)
#   qwen-image-2.1-uc  Qwen-Image 2.1 Uncensored diffusion Q4_K_M GGUF
#            (stable-diffusion.cpp, used by backend/qwen-image-2.1-uc.yaml)
#   qwen-image-2.1-te  Qwen3-VL-8B int8 ConvRot text encoder (~9.35 GB)
#   qwen-image-2.1-vae Qwen Image 2.1 VAE bf16
#   music3-config   MiniMax Music 3 package metadata (config.json)
#   music3-cfg-*    MiniMax Music 3 per-component config JSONs
#   music3-tok-*    MiniMax Music 3 tokenizer files
#   music3-lm       MiniMax Music 3 Qwen3-8B language model q4_0 (~6 GB)
#   music3-depth    MiniMax Music 3 RVQ depth decoder q8_0
#   music3-cond     MiniMax Music 3 condition encoder
#   music3-tr       MiniMax Music 3 flow transformer q4_0
#   music3-vocoder  MiniMax Music 3 vocoder
#            (all from hf.co/audio-cpp/MiniMax-Music3-GGUF, used by
#            backend/minimax-music3.yaml)
#   s2v-q4      Wan2.2-S2V-14B Q4_K_M GGUF (~10 GB, ComfyUI + GGUF node,
#            used by backend/wan-s2v.yaml — video role, /v1/video/generations)
#   s2v-q5      Wan2.2-S2V-14B Q5_K_M GGUF (~11.7 GB, same model, higher
#            quality; point wan-s2v*.yaml's --unet-gguf at it instead)
#   s2v-umt5    umt5-xxl encoder Q5_K_M GGUF (~6.3 GB, text encoder for
#            Wan2.2-S2V — required alongside s2v-q4/s2v-q5)
#   s2v-vae     Wan 2.1 VAE safetensors (~250 MB, shared Wan aux)
#   s2v-wav2vec2  wav2vec2-large-xlsr-53-english model.safetensors (~1.2 GB,
#            audio encoder; backend/wan_s2v_server.py converts it to the
#            ComfyUI audio_encoders format at boot — only the
#            model.safetensors file is read, no HF config jsons needed)
#   s2v-workflow   QuantStack reference workflow json (small; the graph the
#            wrapper reproduces — keep for documentation, not required)
#   s2v-lora-rank64 / s2v-lora-rank128
#            LightX2V cfg-step distill LoRAs (738 MB / 1.5 GB, bf16) for the
#            optional Lightning 4-step fast path on Wan2.2-S2V — request
#            {"lora": "<file>", "steps": 4, "cfg": 1.0} on /v1/video/
#            generations. NOT trained for S2V upstream: expect motion/
#            quality loss (ComfyUI docs) — drafts only, finals stay 20-step.
#            (hf.co/Comfy-Org/Wan-Animate-2 and hf.co/Kijai/WanVideo_comfy)
#            (Wan2.2-S2V weights from hf.co/QuantStack/Wan2.2-S2V-14B-GGUF,
#            hf.co/city96/umt5-xxl-encoder-gguf, hf.co/Comfy-Org and
#            hf.co/Wan-AI — NOT in the default set: they are 15+ GB and the
#            video role is opt-in via docker-compose.video.yml)
#   yue2-3b    YuE2 3B main GGUF q8_0 (audio.cpp family `yue2`, used by
#            backend/yue2.yaml)
#   yue2-3b-bf16  YuE2 3B main GGUF bf16 (alternative main model)
#   yue2-vae   YuE2 VAE f16 GGUF
#   yue2-ftw   YuE2 rs-ftw-4.6b-v2 q8_0 (optional component)
#   yue2-cfg / yue2-gen-cfg / yue2-tiktoken / yue2-vae-cfg
#            YuE2 required sidecars (sidecars/ in the package dir)
#            (all from hf.co/audio-cpp/Yue2-3B-GGUF; NOT in the default set)
#   ace-xl-*   ACE-Step 1.5 XL Turbo transformers snapshot (config, config
#            py, modeling py, safetensors index, 4 shards ~5 GB each,
#            silence latent) — used by backend/ace-step-xl.yaml with
#            ace_step.dit_weight_type=bf16 (from
#            hf.co/ACE-Step/acestep-v15-xl-turbo; NOT in the default set;
#            the self-contained audio.cpp GGUF alternative lives at
#            hf.co/CaptainArni/audio.cpp-gguf)
#
# Env:
#   MODEL_ROOT  model directory (default: /opt/models)
#   NO_RESUME   set to 1 to restart a partial download instead of resuming
#
# Requires: aria2 (the aria2c binary). (No huggingface_hub / hf CLI needed.)

set -u

# Default matches the header docs and every caller (deploy.sh exports it;
# the compose models-init service sets it). A '.' default would dump
# multi-GB weights into whatever directory the script is run from.
MODEL_ROOT="${MODEL_ROOT:-/opt/models}"

# bundle -> "url|relative/path"
BUNDLES='
tts|https://huggingface.co/mirek190/audio.cpp/resolve/main/Text%20to%20audio%20(TTS)/Llama-OuteTTS-1.0-1B_Q8.gguf|Llama-OuteTTS-1.0-1B_Q8/Text to audio (TTS)/Llama-OuteTTS-1.0-1B_Q8.gguf
tts-qwen3|https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf|Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf
asr|https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf|Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf
whisper|https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin|ggml-base.en.bin
whisper-multi|https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin|ggml-base.bin
nemotron_asr|https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf|Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf
supertonic_3|https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Supertonic-3-GGUF/supertonic-3-q8_0.gguf|Supertonic-3-GGUF/supertonic-3-q8_0.gguf
flux-schnell|https://huggingface.co/leejet/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-q8_0.gguf|FLUX.1-schnell-gguf/flux1-schnell-q8_0.gguf
flux-vae|https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/ae.safetensors|FLUX.1-common/ae.safetensors
flux-clip_l|https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors|FLUX.1-common/clip_l.safetensors
flux-t5xxl|https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors|FLUX.1-common/t5xxl_fp16.safetensors
qwen-image-2.1-uc|https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-Quantized/resolve/main/qwen-image-2.1-UC-Q4_K_M.gguf|Qwen-Image-2.1-Uncensored-Quantized/qwen-image-2.1-UC-Q4_K_M.gguf
qwen-image-2.1-te|https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-Quantized/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors|Qwen-Image-2.1-Uncensored-Quantized/text_encoders/qwen3vl_8b_int8_convrot.safetensors
qwen-image-2.1-vae|https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-Quantized/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors|Qwen-Image-2.1-Uncensored-Quantized/vae/qwen_image_2.1_vae_bf16.safetensors
music3-config|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/config.json|MiniMax-Music3-GGUF/config.json
music3-cfg-lm|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/config/language_model.json|MiniMax-Music3-GGUF/config/language_model.json
music3-cfg-depth|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/config/rvq_depth_decoder.json|MiniMax-Music3-GGUF/config/rvq_depth_decoder.json
music3-cfg-cond|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/config/condition_encoder.json|MiniMax-Music3-GGUF/config/condition_encoder.json
music3-cfg-tr|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/config/transformer.json|MiniMax-Music3-GGUF/config/transformer.json
music3-cfg-voc|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/config/vocoder.json|MiniMax-Music3-GGUF/config/vocoder.json
music3-tok|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/tokenizer/tokenizer.json|MiniMax-Music3-GGUF/tokenizer/tokenizer.json
music3-tok-cfg|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/tokenizer/tokenizer_config.json|MiniMax-Music3-GGUF/tokenizer/tokenizer_config.json
music3-lm|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/language_model_q4_0.gguf|MiniMax-Music3-GGUF/language_model_q4_0.gguf
music3-depth|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/rvq_depth_decoder_q8_0.gguf|MiniMax-Music3-GGUF/rvq_depth_decoder_q8_0.gguf
music3-cond|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/condition_encoder.gguf|MiniMax-Music3-GGUF/condition_encoder.gguf
music3-tr|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/transformer_q4_0.gguf|MiniMax-Music3-GGUF/transformer_q4_0.gguf
music3-vocoder|https://huggingface.co/audio-cpp/MiniMax-Music3-GGUF/resolve/main/vocoder.gguf|MiniMax-Music3-GGUF/vocoder.gguf
s2v-q4|https://huggingface.co/QuantStack/Wan2.2-S2V-14B-GGUF/resolve/main/Wan2.2-S2V-14B-Q4_K_M.gguf|Wan2.2-S2V-14B-GGUF/Wan2.2-S2V-14B-Q4_K_M.gguf
s2v-q5|https://huggingface.co/QuantStack/Wan2.2-S2V-14B-GGUF/resolve/main/Wan2.2-S2V-14B-Q5_K_M.gguf|Wan2.2-S2V-14B-GGUF/Wan2.2-S2V-14B-Q5_K_M.gguf
s2v-umt5|https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q5_K_M.gguf|umt5-xxl-encoder-gguf/umt5-xxl-encoder-Q5_K_M.gguf
s2v-vae|https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors|Wan2.1-common/wan_2.1_vae.safetensors
s2v-wav2vec2|https://huggingface.co/Wan-AI/Wan2.2-S2V-14B/resolve/main/wav2vec2-large-xlsr-53-english/model.safetensors|wav2vec2-large-xlsr-53-english/model.safetensors
s2v-workflow|https://huggingface.co/QuantStack/Wan2.2-S2V-14B-GGUF/resolve/main/workflow/QuantStack%20-%20Wan2.2%20S2V%20%28GGUF%29.json|Wan2.2-S2V-14B-GGUF/workflow/QuantStack - Wan2.2 S2V (GGUF).json
s2v-lora-rank64|https://huggingface.co/Comfy-Org/Wan-Animate-2/resolve/main/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors|Wan2.2-Lightning-Loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors
s2v-lora-rank128|https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors|Wan2.2-Lightning-Loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors
yue2-3b|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/yue2-3b-q8_0.gguf|Yue2-3B-GGUF/yue2-3b-q8_0.gguf
yue2-3b-bf16|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/yue2-3b-bf16.gguf|Yue2-3B-GGUF/yue2-3b-bf16.gguf
yue2-vae|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/yue2-vae-f16.gguf|Yue2-3B-GGUF/yue2-vae-f16.gguf
yue2-ftw|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/rs-ftw-4.6b-v2/yue2-rs-ftw-4.6b-v2-q8_0.gguf|Yue2-3B-GGUF/rs-ftw-4.6b-v2/yue2-rs-ftw-4.6b-v2-q8_0.gguf
yue2-cfg|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/sidecars/yue2-model-config.json|Yue2-3B-GGUF/sidecars/yue2-model-config.json
yue2-gen-cfg|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/sidecars/yue2-generation-config.json|Yue2-3B-GGUF/sidecars/yue2-generation-config.json
yue2-tiktoken|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/sidecars/yue2-qwen.tiktoken|Yue2-3B-GGUF/sidecars/yue2-qwen.tiktoken
yue2-vae-cfg|https://huggingface.co/audio-cpp/Yue2-3B-GGUF/resolve/main/sidecars/yue2-vae-config.json|Yue2-3B-GGUF/sidecars/yue2-vae-config.json
ace-xl-config|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/config.json|acestep-v15-xl-turbo/config.json
ace-xl-config-py|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/configuration_acestep_v15.py|acestep-v15-xl-turbo/configuration_acestep_v15.py
ace-xl-modeling-py|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/modeling_acestep_v15_xl_turbo.py|acestep-v15-xl-turbo/modeling_acestep_v15_xl_turbo.py
ace-xl-index|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/model.safetensors.index.json|acestep-v15-xl-turbo/model.safetensors.index.json
ace-xl-shard1|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/model-00001-of-00004.safetensors|acestep-v15-xl-turbo/model-00001-of-00004.safetensors
ace-xl-shard2|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/model-00002-of-00004.safetensors|acestep-v15-xl-turbo/model-00002-of-00004.safetensors
ace-xl-shard3|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/model-00003-of-00004.safetensors|acestep-v15-xl-turbo/model-00003-of-00004.safetensors
ace-xl-shard4|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/model-00004-of-00004.safetensors|acestep-v15-xl-turbo/model-00004-of-00004.safetensors
ace-xl-silence|https://huggingface.co/ACE-Step/acestep-v15-xl-turbo/resolve/main/silence_latent.pt|acestep-v15-xl-turbo/silence_latent.pt
'

resolve() { # name -> url|relpath
    printf '%s\n' "$BUNDLES" | awk -F'|' -v n="$1" '$1 == n { print $2 "|" $3; exit; }'
}

# is_present <relpath> -> 0 if the file exists and is non-empty
is_present() {
    [ -f "$MODEL_ROOT/$1" ] && [ -s "$MODEL_ROOT/$1" ]
}

# list_missing <bundle...> -> print each bundle whose file is missing.
# Exits 0 so callers can capture the list via command substitution.
list_missing() {
    for name in "$@"; do
        spec=$(resolve "$name")
        if [ -z "$spec" ]; then
            echo "  [error] unknown bundle '$name'" >&2
            continue
        fi
        rel="${spec#*|}"
        if ! is_present "$rel"; then
            printf '%s\n' "$name"
        fi
    done
    return 0
}

download_one() {
    url="$1"; rel="$2"
    dest="$MODEL_ROOT/$rel"
    if [ -f "$dest" ] && [ -s "$dest" ]; then
        echo "  [skip] $rel (already present)"
        return
    fi
    mkdir -p "$(dirname "$dest")"
    echo "  [get ] $rel"
    aria2c -x 16 -s 16 -m 3 --retry-wait=5 \
    ${NO_RESUME:+-c} \
    -o "$dest" "$url" \
        || { echo "  [error] failed downloading $rel" >&2; rm -f "$dest"; return 1; }
    echo "  [done] $(du -h "$dest" | cut -f1) -> $dest"
}

main() {
    missing_only=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --missing) missing_only=1; shift ;;
            --) shift; break ;;
            -*) echo "download-models: unknown option '$1'" >&2; exit 2 ;;
            *) break ;;
        esac
    done

    if [ $# -eq 0 ]; then
        set -- tts asr whisper whisper-multi tts-qwen3 nemotron_asr supertonic_3 \
            music3-config music3-cfg-lm music3-cfg-depth music3-cfg-cond \
            music3-cfg-tr music3-cfg-voc music3-tok music3-tok-cfg \
            music3-lm music3-depth music3-cond music3-tr music3-vocoder
    fi

    if [ "$missing_only" = 1 ]; then
        list_missing "$@"
        return 0
    fi

    echo "Model root: $MODEL_ROOT"
    rc=0
    for name in "$@"; do
        spec=$(resolve "$name")
        if [ -z "$spec" ]; then
            echo "  [error] unknown bundle '$name' (known: tts tts-qwen3 asr whisper whisper-multi nemotron_asr supertonic_3 flux-schnell flux-vae flux-clip_l flux-t5xxl qwen-image-2.1-uc qwen-image-2.1-te qwen-image-2.1-vae music3-config music3-cfg-lm music3-cfg-depth music3-cfg-cond music3-cfg-tr music3-cfg-voc music3-tok music3-tok-cfg music3-lm music3-depth music3-cond music3-tr music3-vocoder s2v-q4 s2v-q5 s2v-umt5 s2v-vae s2v-wav2vec2 s2v-workflow s2v-lora-rank64 s2v-lora-rank128 yue2-3b yue2-3b-bf16 yue2-vae yue2-ftw yue2-cfg yue2-gen-cfg yue2-tiktoken yue2-vae-cfg ace-xl-config ace-xl-config-py ace-xl-modeling-py ace-xl-index ace-xl-shard1 ace-xl-shard2 ace-xl-shard3 ace-xl-shard4 ace-xl-silence)" >&2
            rc=1
            continue
        fi
        url="${spec%%|*}"; rel="${spec#*|}"
        download_one "$url" "$rel" || rc=1
    done
    if [ "$rc" -eq 0 ]; then
        echo "All requested models are in place under $MODEL_ROOT"
    else
        echo "One or more downloads failed." >&2
    fi
    exit "$rc"
}

main "$@"
