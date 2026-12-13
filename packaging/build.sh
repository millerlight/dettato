#!/usr/bin/env bash
# Build the dettato app for Linux (one-dir bundle: packaging/dist/dettato/).
#
#   packaging/build.sh              the weights download themselves on first start
#   packaging/build.sh --offline    the ~110 MB of weights ride inside the bundle (no network on the target)
#   packaging/build.sh --gpu        NVIDIA variant: CUDA torch inside, output packaging/dist-gpu/ instead of dist/
#
# Builds for the platform it runs on: run this on Linux for Linux, build.ps1 on Windows for Windows.
# A --gpu bundle uses the GPU automatically on every machine with an NVIDIA GPU and a current driver, and still
# runs on CPU everywhere else. ROCm is never bundled (size) - for AMD GPUs install dettato from source.
set -euo pipefail
cd "$(dirname "$0")/.."

OFFLINE=0 GPU=0
for arg in "$@"; do
    case "$arg" in
        --offline) OFFLINE=1 ;;
        --gpu) GPU=1 ;;
        *) echo "unknown option: $arg (known: --offline, --gpu)" >&2; exit 1 ;;
    esac
done

if [[ $GPU -eq 1 ]]; then
    BASE=.venv-pack-gpu               # own environment: CUDA wheels must not evict the CPU torch from .venv-pack
    TORCH_INDEX=https://download.pytorch.org/whl/cu130
    DIST=packaging/dist-gpu
    export DETTATO_GPU=cuda           # the spec keeps torch_cuda/cudnn only under this flag
else
    BASE=.venv-pack                   # a build environment of its own: the project's .venv holds a ROCm torch
    TORCH_INDEX=https://download.pytorch.org/whl/cpu
    DIST=packaging/dist
fi
# build-linux-docker.sh runs this same script in an old-glibc container and separates its venvs by suffix
VENV="${BASE}${DETTATO_VENV_SUFFIX:-}"
# inside the container pip filters the manylinux tags by itself, so PySide6 lands on the newest old-enough Qt
PY="$VENV/bin/python"
if [[ ! -x "$PY" ]]; then
    python3 -m venv "$VENV"
    "$PY" -m pip install --upgrade pip
fi

# CPU wheel by default: a ROCm torch from this build machine would never run on the target. --gpu ships CUDA.
"$PY" -m pip install --index-url "$TORCH_INDEX" torch
"$PY" -m pip install -e '.[gui]' pyinstaller

"$PY" packaging/make_icons.py
if [[ $OFFLINE -eq 1 ]]; then "$PY" packaging/fetch_weights.py; fi

rm -rf "$DIST" packaging/build
"$PY" -m PyInstaller --noconfirm --distpath "$DIST" --workpath packaging/build packaging/dettato.spec   # dettato: console - CLI and window in one file
cp packaging/dettato.desktop "$DIST/dettato/"
BUNDLE="$(cd "$DIST/dettato" && pwd)"
sed -i "s|@BUNDLE@|$BUNDLE|g" "$DIST/dettato/dettato.desktop"     # a launcher that finds its own icon and binary
cp packaging/icon.png "$DIST/dettato/"
# GPU build proof: without these libraries the target could never reach the NVIDIA GPU.
if [[ $GPU -eq 1 ]]; then
    for needle in libtorch_cuda libcudnn; do
        [[ -n "$(find "$DIST/dettato/_internal" -iname "${needle}*" -print -quit)" ]] \
            || { echo "GPU bundle is missing $needle" >&2; exit 1; }
    done
fi
if [[ $OFFLINE -eq 1 ]]; then export HF_HUB_OFFLINE=1; fi
"$PY" packaging/smoke.py "$DIST/dettato/dettato"
du -sh "$DIST/dettato"
echo "done: $DIST/dettato/dettato - command line with arguments, window without them, $( [[ $GPU -eq 1 ]] && echo NVIDIA GPU variant || echo CPU variant )"
