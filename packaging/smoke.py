"""Smoke-test a built app: --help plus a three-second CPU transcription.

Run with the build Python and pass the executable (including .exe on Windows):
    python packaging/smoke.py packaging/dist/dettato/dettato
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


def run(command: list[str], timeout: int) -> str:
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"command failed ({proc.returncode}): {command}\n{proc.stdout[-8000:]}")
    return proc.stdout


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python packaging/smoke.py PATH_TO_BUILT_EXECUTABLE")
    app = sys.argv[1]
    if "usage:" not in run([app, "--help"], 120).lower():
        raise RuntimeError("the app's --help output has no usage line")
    with tempfile.TemporaryDirectory(prefix="dettato-smoke-") as tmp:
        root = Path(tmp)
        tone = root / "tone.wav"
        # 3 s of silence: enough to decode audio and run every model without making the test expensive.
        with wave.open(str(tone), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(44100)
            wav.writeframes(b"\0\0" * (44100 * 3))
        out = root / "out"
        env = os.environ.copy()  # callers set HF_HUB_OFFLINE=1 when checking an offline bundle
        proc = subprocess.run([app, str(tone), "--device", "cpu", "-o", str(out)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        if proc.returncode:
            raise RuntimeError(f"CPU transcription failed ({proc.returncode}):\n{proc.stdout[-8000:]}")
        for suffix in (".mid", ".json"):
            result = out / ("tone" + suffix)
            if not result.is_file() or result.stat().st_size == 0:
                raise RuntimeError(f"missing or empty smoke-test output: {result}")
    print(f"smoke test passed: {app} (--help and 3-s CPU transcription)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
