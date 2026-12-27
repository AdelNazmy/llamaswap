#!/bin/bash
# Complete the acestep-v15-xl-turbo install: shared text encoder + VAE from the base repo.
set -e
BASE=https://huggingface.co/ACE-Music/Ace-Step1.5/resolve/main
ROOT=/opt/models/acestep-v15-xl-turbo
mkdir -p "$ROOT/Qwen3-Embedding-0.6B" "$ROOT/vae"
for f in added_tokens.json chat_template.jinja config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  echo "Qwen3-Embedding-0.6B/$f"
  curl -sL "$BASE/Qwen3-Embedding-0.6B/$f" -o "$ROOT/Qwen3-Embedding-0.6B/$f"
done
for f in config.json diffusion_pytorch_model.safetensors; do
  echo "vae/$f"
  curl -sL "$BASE/vae/$f" -o "$ROOT/vae/$f"
done
ls -la "$ROOT/Qwen3-Embedding-0.6B" "$ROOT/vae"
echo DOWNLOADS-DONE
