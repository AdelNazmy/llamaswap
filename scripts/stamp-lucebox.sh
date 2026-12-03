#!/bin/sh
# stamp-lucebox.sh — stage the lucebox runtime (Inkling-2-Mini engine) into
# build/lucebox-closure/, which docker-compose.yml points the 'lucebox-build'
# context at and the Dockerfile stamps into the image.
#
# luce_server is a GGML_HIP build (NEEDED libggml-hip.so.0 + libamdhip64.so.7
# + libhipblaslt.so.1). Its RPATH is ABSOLUTE and lists
# /opt/lucebox/server/build-hip/deps/llama.cpp/ggml/src{,/ggml-hip} — so the
# in-container tree MUST sit at exactly that path (the yaml's binary path
# matches it) — plus /opt/rocm/lib and /opt/rocm/core-10.2/lib/llvm/...,
# which the image's ROCm closure provides (same host build; see
# stamp-rocm-closure.sh: the flat libomp.so + llvm/lib/libomp.so copies).
#
# The build-hip tree is ~300 MB but almost all of it is CMake junk; the
# runtime is the server binary, the ggml .so families (unversioned + soname
# symlinks intact — libggml-hip.so.0.9.11 carries the HIP code objects,
# ~135 MB), and the two share/ dirs the binary reads relative to its own
# location at runtime (build-hip/share: status.html + deepseek41; the
# source tree's share/model_cards, i.e. <binary>/../../share). Stamped into
# ./server/ (-> /opt/lucebox/server/build-hip) and ./source-share/
# (-> /opt/lucebox/share). Re-run on rebuilds of build-hip — same caveat as
# the other host-built binaries.
set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SRC=/opt/lucebox/server/build-hip
SRC_SHARE=/opt/lucebox/share
DEST="$ROOT/build/lucebox-closure"

if [ ! -x "$SRC/luce_server" ]; then
    echo "stamp-lucebox: $SRC/luce_server not found (no lucebox build); staging nothing"
    mkdir -p "$DEST"
    exit 0
fi

rm -rf "$DEST"
mkdir -p "$DEST/server/deps/llama.cpp/ggml/src/ggml-hip" \
         "$DEST/server/share" "$DEST/source-share"

# Server binary — keep the executable bit.
cp -a "$SRC/luce_server" "$DEST/server/luce_server"

# ggml runtime closure, RPATH layout preserved ($ORIGIN-free absolute
# paths, so the in-container tree must match /opt/lucebox/server/build-hip).
# cp -a keeps the unversioned + soname symlinks.
cp -a "$SRC/deps/llama.cpp/ggml/src/"*.so* \
      "$DEST/server/deps/llama.cpp/ggml/src/"
cp -a "$SRC/deps/llama.cpp/ggml/src/ggml-hip/"*.so* \
      "$DEST/server/deps/llama.cpp/ggml/src/ggml-hip/"

# build-tree share (status.html, deepseek41 pack).
cp -a "$SRC/share/." "$DEST/server/share/"

# Source-tree share (model cards) — <binary>/../../share at runtime.
if [ -d "$SRC_SHARE" ]; then
    cp -a "$SRC_SHARE/." "$DEST/source-share/"
fi

echo "stamp-lucebox: staged $(du -sh "$DEST" | cut -f1) -> $DEST"
