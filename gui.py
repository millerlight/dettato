#!/usr/bin/env python3
"""Start the dettato window straight from this checkout - nothing to install.

    ./gui.py

If a .venv sits next to this file, the script restarts itself with that venv's
python, because a bare system python has neither torch nor PySide6. The package
is taken from src/, so an editable install is not needed either.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
if VENV.exists() and Path(sys.executable).resolve() != VENV.resolve():
    os.execv(str(VENV), [str(VENV), str(ROOT / "gui.py")])         # same file, right interpreter

sys.path.insert(0, str(ROOT / "src"))                              # the package lives here, not in site-packages
from dettato.gui import main                                       # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
