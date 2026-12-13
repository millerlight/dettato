"""Model weights: downloaded from the Hugging Face Hub on first use and cached there.

Each stage has its own model repo:

    transcriber  kobimusic/dettato
    evidence     kobimusic/dettato-evidence
    grouper      kobimusic/dettato-grouper
    drums        kobimusic/dettato-drums

Set ``DETTATO_WEIGHTS=/some/dir`` to load from local copies instead (``/some/dir/dettato/config.json``,
``/some/dir/dettato-grouper/model.safetensors``, ...), for example on a machine without network access.
A packaged app may carry the same layout inside itself - see ``bundled_dir()``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPOS = {
    "transcriber": "kobimusic/dettato",
    "evidence": "kobimusic/dettato-evidence",
    "grouper": "kobimusic/dettato-grouper",
    "drums": "kobimusic/dettato-drums",
}


def bundled_dir() -> Path | None:
    """The weights folder carried inside a frozen app, or ``None`` when running from a normal Python.

    A PyInstaller one-dir bundle keeps its data in ``_internal`` next to the executable - that is what
    ``sys._MEIPASS`` points at. The layout under ``weights/`` is the ``DETTATO_WEIGHTS`` layout, so the same
    lookup works for a bundle built with ``packaging/build.sh --offline``."""
    if not getattr(sys, "frozen", False):
        return None
    roots = []
    if getattr(sys, "_MEIPASS", None):
        roots.append(Path(sys._MEIPASS))
    roots.append(Path(sys.executable).resolve().parent / "_internal")
    roots.append(Path(sys.executable).resolve().parent)
    for root in roots:
        d = root / "weights"
        if d.is_dir():
            return d
    return None


def fetch(stage: str, filename: str, revision: str | None = None) -> str:
    """Local path of ``filename`` in the stage's model repo - from the HF cache without any network call when the file
    is already there (a second start never asks the Hub, so it never gets rate-limit warnings either), downloaded
    once when it is not. ``DETTATO_WEIGHTS`` wins over both, weights inside a packaged app win over the cache."""
    repo = REPOS[stage]
    name = repo.split("/", 1)[1]
    local = os.environ.get("DETTATO_WEIGHTS")
    if local:
        path = Path(local).expanduser() / name / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} (DETTATO_WEIGHTS is set, so the Hub is not used)")
        return str(path)
    bundled = bundled_dir()
    if bundled is not None:
        path = bundled / name / filename
        if path.exists():
            return str(path)                                     # not bundled? the cache and the Hub still work
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(repo, filename, revision=revision or "main")
    if isinstance(cached, str):                      # pure local lookup: no request, not even an update check
        return cached
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, revision=revision)


def all_cached() -> bool:
    """True when every stage's ``config.json`` and ``model.safetensors`` already sit in the HF cache."""
    from huggingface_hub import try_to_load_from_cache

    return all(isinstance(try_to_load_from_cache(repo, f), str)
               for repo in REPOS.values() for f in ("config.json", "model.safetensors"))


def load_config(stage: str, filename: str = "config.json") -> dict:
    with open(fetch(stage, filename)) as fh:
        return json.load(fh)


def pick(overrides: dict | None, keys: tuple) -> dict:
    """Only the entries of ``overrides`` that this stage reads (``keys``). Names of other stages are left out:
    one override dict goes to every stage; a name in no stage at all is rejected by ``pipeline.Dettato.from_pretrained``."""
    return {k: v for k, v in (overrides or {}).items() if k in keys}


def load_state(stage: str, filename: str = "model.safetensors") -> dict:
    from safetensors.torch import load_file

    return load_file(fetch(stage, filename))
