#!/usr/bin/env bash
# Build the Windows app on Linux with Wine + Windows Python + Windows PyInstaller.
#
#   packaging/build-windows-wine.sh           # downloads weights on the target's first start
#   packaging/build-windows-wine.sh --offline # carries the four models inside the bundle
#   packaging/build-windows-wine.sh --gpu     # NVIDIA variant: CUDA torch inside, own Windows venv
#
# Output: packaging/dist-windows/dettato/ + dettato-windows.zip (CPU) or
#         packaging/dist-windows-gpu/dettato/ + dettato-windows-gpu.zip (NVIDIA).
# The Linux bundle in packaging/dist/ is deliberately left untouched.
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
for tool in wine curl zip; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 1; }
done
if [[ -z "${DISPLAY:-}" ]]; then
    command -v xvfb-run >/dev/null || { echo "missing xvfb-run (needed by the headless Wine installer)" >&2; exit 1; }
fi

ROOT="$(pwd)"
export WINEPREFIX="$ROOT/.wine-pack"       # isolated: neither the user's Wine prefix nor .venv is changed
export WINEARCH=win64
export WINEDEBUG=-all
# Every Wine child that imports torch needs this (including PyInstaller's isolated module scanner).
# Wine lacks GetNumaNodeProcessorMaskEx; native Windows has it. This does not alter the bundled app.
export KMP_AFFINITY=disabled
CACHE=packaging/.cache
PYTHON_VERSION="${PYTHON_VERSION:-3.13.11}"
PYTHON_MM="${PYTHON_VERSION%.*}"
PYTHON_TAG="${PYTHON_MM//./}"
INSTALLER="$CACHE/python-$PYTHON_VERSION-amd64.exe"
PY="$WINEPREFIX/drive_c/Python$PYTHON_TAG/python.exe"

wine_cmd() {
    if [[ -n "${DISPLAY:-}" ]]; then
        wine "$@"
    else
        xvfb-run -a wine "$@"
    fi
}
winpy() { wine_cmd "${WIN_PY:-$PY}" "$@"; }

if [[ ! -f "$PY" ]]; then
    mkdir -p "$CACHE"
    if [[ ! -f "$INSTALLER" ]]; then
        curl -fL --retry 3 -o "$INSTALLER" \
            "https://www.python.org/ftp/python/$PYTHON_VERSION/python-$PYTHON_VERSION-amd64.exe"
    fi
    [[ -d "$WINEPREFIX" ]] || wine_cmd wineboot -u
    wine_cmd "$INSTALLER" /quiet InstallAllUsers=1 "TargetDir=C:\\Python$PYTHON_TAG" \
        Include_pip=1 Include_test=0 Include_doc=0 Include_launcher=0 PrependPath=0 Shortcuts=0
    wineserver -w
fi
[[ -f "$PY" ]] || { echo "Windows Python was not installed at $PY" >&2; exit 1; }

# Current Windows torch needs the full Microsoft VC++ runtime (including VCRUNTIME140_THREADS.dll).
# Wine's built-in placeholders are insufficient and PyInstaller deliberately excludes them.
VCREDIST="$CACHE/vc_redist.x64.exe"
if [[ ! -f "$WINEPREFIX/drive_c/windows/system32/vcruntime140_threads.dll" ]]; then
    [[ -f "$VCREDIST" ]] || curl -fL --retry 3 -o "$VCREDIST" https://aka.ms/vs/17/release/vc_redist.x64.exe
    wine_cmd "$VCREDIST" /quiet /norestart
    wineserver -w
fi

winpy -m pip install --upgrade pip
if [[ $GPU -eq 1 ]]; then
    # the NVIDIA variant lives in its own Windows venv, so CUDA torch never overwrites the CPU build environment
    [[ -x "$WINEPREFIX/drive_c/venv-gpu/Scripts/python.exe" ]] || winpy -m venv 'C:\venv-gpu'
    WIN_PY="$WINEPREFIX/drive_c/venv-gpu/Scripts/python.exe"
    winpy -m pip install --upgrade pip
    winpy -m pip install --index-url https://download.pytorch.org/whl/cu130 torch
else
    winpy -m pip install --index-url https://download.pytorch.org/whl/cpu torch
fi
winpy -m pip install -e '.[gui]' pyinstaller

# Qt6Core imports Windows' system icuuc.dll. Wine 11 does not provide it, although Windows 10/11 does.
# Do not execute Qt in Wine just to paint the icons: Linux Qt produces the same PNG/ICO build products.
HOST_PY=
for candidate in .venv-pack/bin/python .venv/bin/python; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import PySide6' >/dev/null 2>&1; then
        HOST_PY="$candidate"
        break
    fi
done
if [[ -n "$HOST_PY" ]]; then
    "$HOST_PY" packaging/make_icons.py
elif [[ ! -f packaging/icon.png || ! -f packaging/icon.ico ]]; then
    echo "need Linux PySide6 in .venv-pack/.venv to make icons (or pre-existing packaging/icon.{png,ico})" >&2
    exit 1
fi
if [[ $OFFLINE -eq 1 ]]; then
    # Reuse the Linux HF cache when available; the copied files are ordinary, platform-independent safetensors.
    if [[ -x .venv/bin/python ]]; then
        .venv/bin/python packaging/fetch_weights.py
    else
        winpy 'packaging\fetch_weights.py'
    fi
fi

if [[ $GPU -eq 1 ]]; then
    DIST='packaging\dist-windows-gpu';        DIST_UNIX=packaging/dist-windows-gpu
    BUILD='packaging\build-windows-gpu';      BUILD_UNIX=packaging/build-windows-gpu
    TWIN='packaging\dist-windows-gpu-twin';   TWIN_UNIX=packaging/dist-windows-gpu-twin
    ZIP=dettato-windows-gpu.zip
    export DETTATO_GPU=cuda                    # the spec keeps torch_cuda/cudnn only under this flag
else
    DIST='packaging\dist-windows';            DIST_UNIX=packaging/dist-windows
    BUILD='packaging\build-windows';          BUILD_UNIX=packaging/build-windows
    TWIN='packaging\dist-windows-twin';       TWIN_UNIX=packaging/dist-windows-twin
    ZIP=dettato-windows.zip
fi
rm -rf "$DIST_UNIX" "$TWIN_UNIX" "$BUILD_UNIX" "$BUILD_UNIX-twin"
winpy -m PyInstaller --noconfirm --distpath "$DIST" --workpath "$BUILD" 'packaging\dettato.spec'
export DETTATO_NAME=dettato-gui DETTATO_CONSOLE=0
winpy -m PyInstaller --noconfirm --distpath "$TWIN" --workpath "$BUILD-twin" 'packaging\dettato.spec'
unset DETTATO_NAME DETTATO_CONSOLE
cp "$TWIN_UNIX/dettato-gui/dettato-gui.exe" "$DIST_UNIX/dettato/"
rm -rf "$TWIN_UNIX"

# PyInstaller excludes Wine's built-in VC++ placeholders. Copy the installed native Microsoft runtime explicitly.
SYSTEM32="$WINEPREFIX/drive_c/windows/system32"
cp "$SYSTEM32"/vcruntime140*.dll "$SYSTEM32"/msvcp140*.dll "$SYSTEM32"/concrt140.dll \
    "$DIST_UNIX/dettato/_internal/"
QWINDOWS="$DIST_UNIX/dettato/_internal/PySide6/plugins/platforms/qwindows.dll"
[[ -f "$QWINDOWS" ]] || { echo "Windows GUI plugin missing from bundle: $QWINDOWS" >&2; exit 1; }

# GPU build proof: without these DLLs the target could never reach the NVIDIA GPU.
if [[ $GPU -eq 1 ]]; then
    for needle in torch_cuda cudnn; do
        [[ -n "$(find "$DIST_UNIX/dettato/_internal" -iname "${needle}*.dll" -print -quit)" ]] \
            || { echo "GPU bundle is missing ${needle}.dll" >&2; exit 1; }
    done
fi

# Execute the actual Windows binaries under Wine: CLI startup, all imports, models and a tiny CPU transcription.
[[ $OFFLINE -eq 1 ]] && export HF_HUB_OFFLINE=1
winpy 'packaging\smoke.py' "$DIST\\dettato\\dettato.exe"
(cd "$DIST_UNIX" && zip -q -r "$ZIP" dettato)
du -sh "$DIST_UNIX/dettato" "$DIST_UNIX/$ZIP"
echo "done: $DIST_UNIX/dettato/dettato.exe (CLI), dettato-gui.exe (window), $ZIP"
