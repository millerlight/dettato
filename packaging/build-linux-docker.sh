#!/usr/bin/env bash
# Build the LINUX app inside an old-glibc Debian container so ONE bundle loads on many distributions.
#
#   packaging/build-linux-docker.sh                CPU variant -> packaging/dist/
#   packaging/build-linux-docker.sh --offline      weights ride inside
#   packaging/build-linux-docker.sh --offline --gpu  NVIDIA CUDA variant -> packaging/dist-gpu/
#
# Why: PyInstaller collects system libraries (libglib, liblcms2, libmvec, ...) WITH the build host's glibc
# symbols. A host at glibc 2.43 breaks Ubuntu 24.04 (2.39) with a misleading "install PySide6" error.
# Debian 11 (bullseye, glibc 2.31) as build base covers Ubuntu 22.04 (2.35), Ubuntu 24.04 (2.39), Debian 12+
# and current Fedora. pip inside the container filters too-new manylinux wheels (e.g. PySide6 >= 6.12 wants
# 2_34) by itself and picks a compatible Qt; the wheels' own floors are manylinux_2_28 anyway.
#
# The smoke test runs INSIDE the container - if the bundle starts on glibc 2.31 it starts on anything newer.
# Windows is built separately (build.ps1 / build-windows-wine.sh) and is not affected by glibc at all.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${DETTATO_BUILD_IMAGE:-python:3.13-bullseye}"
GLIBC_MAX="${DETTATO_GLIBC_MAX:-2.31}"          # the container's glibc: nothing in the bundle may ask for more
command -v docker >/dev/null || { echo "docker is required for this build" >&2; exit 1; }

MOUNTS=(-v "$PWD":/src -v "$HOME/.cache/pip":/root/.cache/pip)
[[ -d "$HOME/.cache/huggingface" ]] && MOUNTS+=(-v "$HOME/.cache/huggingface":/root/.cache/huggingface)

GPU=0; for arg in "$@"; do case "$arg" in --gpu) GPU=1 ;; esac; done
[[ $GPU -eq 1 ]] && DIST=packaging/dist-gpu || DIST=packaging/dist

docker run --rm "${MOUNTS[@]}" -w /src \
    -e GLIBC_MAX="$GLIBC_MAX" -e DETTATO_VENV_SUFFIX=-bullseye -e DIST="$DIST" \
    "$IMAGE" bash -euc '
        . /etc/os-release
        if [ "${VERSION_CODENAME:-}" = bullseye ]; then
            # Debian 11 left the main mirrors - the archive keeps exactly the old packages this build needs
            printf "deb [check-valid-until=no] http://archive.debian.org/debian bullseye main\ndeb [check-valid-until=no] http://archive.debian.org/debian-security bullseye-security main\n" > /etc/apt/sources.list
        fi
        apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
            binutils libglib2.0-0 libgl1 libegl1 libfontconfig1 libxkbcommon0 libdbus-1-3 > /dev/null
        export QT_QPA_PLATFORM=offscreen
        packaging/build.sh "$@"
        # proof: no collected library may demand a newer glibc symbol than this container provides,
        # otherwise older targets show the misleading PySide6 import error again
        max=$(find "$DIST/dettato/_internal" -name "*.so*" -print0 \
              | xargs -0 --no-run-if-empty objdump -T 2>/dev/null \
              | grep -o "GLIBC_2\.[0-9]*" | sort -V | tail -1 | cut -d_ -f2)
        echo "bundle needs glibc >= ${max:-unknown} (builder supplies ${GLIBC_MAX})"
        [ "$(printf "%s\n%s\n" "$max" "$GLIBC_MAX" | sort -V | tail -1)" = "$GLIBC_MAX" ] \
            || { echo "bundle demands a newer glibc than the container - build is not portable" >&2; exit 1; }
        # the pip cache is a host bind-mount: hand it back to the host user
        chown -R "$(stat -c "%u:%g" /src)" /root/.cache/pip || true
    ' _ "$@"
echo "done: portable Linux bundle in $DIST (built in ${IMAGE}, glibc floor ${GLIBC_MAX})"
