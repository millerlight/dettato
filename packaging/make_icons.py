"""Make the packaging icons out of the icon the window already paints (dettato.gui.make_icon).

    .venv/bin/python packaging/make_icons.py

Writes ``packaging/icon.png`` (the Linux .desktop icon) and ``packaging/icon.ico`` (the Windows executable icon).
Both are build products - they stay out of git. Runs headless: the offscreen platform plugin needs no display.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from PySide6.QtGui import QGuiApplication                # noqa: E402
from dettato.gui import make_icon                  # noqa: E402



def main() -> int:
    QGuiApplication([])                             # painting a QPixmap needs an application object
    png = HERE / "icon.png"
    if not make_icon(256).pixmap(256, 256).save(str(png)):     # the Linux .desktop icon
        raise SystemExit(f"could not write {png}")

    ico = HERE / "icon.ico"                          # the Windows executable icon (Qt ships the .ico writer)
    if not make_icon(256).pixmap(256, 256).save(str(ico), "ICO"):
        raise SystemExit(f"could not write {ico} - PyInstaller may take the .png instead")
    print(f"{png} and {ico} written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
