#!/bin/sh
# stamp-cuda-closure.sh — materialize the HOST CUDA runtime closure into
# build/cuda-closure/, which docker-compose.yml points the 'cuda-closure'
# build context at and the Dockerfile stamps into /usr/local/cuda/lib64.
#
# The host-built llama.cpp / llama_prism.cpp / audio.cpp / whisper.cpp /
# stable-diffusion.cpp servers are GGML_CUDA builds (CUDA 13.5 toolkit at
# /usr/local/cuda) whose SONAME NEEDEDs (libcudart.so.13, libcublas.so.13,
# libcublasLt.so.13 — audiocpp/whisper/sd carry the cublas pair) resolve at
# LOAD time, so those libs must be inside the image or every CUDA backend
# aborts before its first request ("error while loading shared libraries:
# libcudart.so.13").
#
# libcuda.so.1 is deliberately NOT staged: it is the DRIVER userland, bound
# to the host kernel module (580.196.07), and nvidia-container-toolkit
# injects the matching version at runtime (docker-compose.gpu-nvidia.yml
# reservation + NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics).
# Stamping it would pin the image to one driver and break on upgrade.
#
# The closure is flat and tiny: cudart/cublas/cublasLt's remaining ldd deps
# are glibc + libstdc++, which the ubuntu:26.04 base provides. Re-run on
# CUDA toolkit upgrades — same caveat as the host-built binaries.
set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SRC=/usr/local/cuda/lib64
DEST="$ROOT/build/cuda-closure"

if [ ! -d "$SRC" ]; then
    echo "stamp-cuda-closure: $SRC not found (non-CUDA host); staging nothing"
    mkdir -p "$DEST"
    exit 0
fi

rm -rf "$DEST"
mkdir -p "$DEST"

# Flat runtime libs — cp -L dereferences the unversioned symlinks; cublas's
# libcublasLt NEEDED resolves inside the same flat dir (ldconfig'd by the
# Dockerfile). cufft is audiocpp_server's FFT stage (music/AR pipelines).
for so in libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcufft.so.12; do
    [ -e "$SRC/$so" ] || { echo "stamp-cuda-closure: missing $SRC/$so" >&2; exit 1; }
    cp -L "$SRC/$so" "$DEST/$so"
done

echo "stamp-cuda-closure: staged $(du -sh "$DEST" | cut -f1) -> $DEST"
