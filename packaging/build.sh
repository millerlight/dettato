#!/usr/bin/env bash
# Build the dettato app for Linux (one-dir bundle: packaging/dist/dettato/).
#
#   packaging/build.sh              the weights download themselves on first start
#   packaging/build.sh --offline    the ~110 MB of weights ride inside the bundle (no network on the target)
#
# Builds for the platform it runs on: run this on Linux for Linux, build.ps1 on Windows for Windows.
set -euo pipefail
cd "$(dirname "$0")/.."

OFFLINE=0
[[ "${1:-}" == "--offline" ]] && OFFLINE=1

VENV=.venv-pack                       # a build environment of its own: the project's .venv holds a ROCm torch
PY="$VENV/bin/python"
if [[ ! -x "$PY" ]]; then
    python3 -m venv "$VENV"
    "$PY" -m pip install --upgrade pip
fi

# CPU-only torch: a CUDA/ROCm torch would triple the bundle and only work on the machine that built it.
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
"$PY" -m pip install -e '.[gui]' pyinstaller

"$PY" packaging/make_icons.py
[[ $OFFLINE -eq 1 ]] && "$PY" packaging/fetch_weights.py

DIST=packaging/dist
rm -rf "$DIST" packaging/build
"$PY" -m PyInstaller --noconfirm --distpath "$DIST" --workpath packaging/build packaging/dettato.spec   # dettato: console - CLI and window in one file
cp packaging/dettato.desktop "$DIST/dettato/"
BUNDLE="$(cd "$DIST/dettato" && pwd)"
sed -i "s|@BUNDLE@|$BUNDLE|g" "$DIST/dettato/dettato.desktop"     # a launcher that finds its own icon and binary
cp packaging/icon.png "$DIST/dettato/"
[[ $OFFLINE -eq 1 ]] && export HF_HUB_OFFLINE=1
"$PY" packaging/smoke.py "$DIST/dettato/dettato"
du -sh "$DIST/dettato"
echo "done: $DIST/dettato/dettato - command line with arguments, window without them"
