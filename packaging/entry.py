"""The entry point of the packaged app - one file for both modes.

``dettato song.mp3`` transcribes, ``dettato`` (no arguments) opens the window: that is already how
``dettato.cli:main`` behaves, so the frozen app needs nothing but a plain script to start from.
"""
from dettato.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
