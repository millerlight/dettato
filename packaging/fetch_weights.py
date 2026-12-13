"""Copy the four model repos into ``packaging/weights/`` so a build can carry them (the offline variant).

    .venv/bin/python packaging/fetch_weights.py

Uses dettato.hub, so it takes whatever already sits in the local Hugging Face cache and downloads only real gaps
(~110 MB in total). The layout matches ``DETTATO_WEIGHTS``: ``weights/<repo>/config.json|model.safetensors``, which
is what ``dettato.hub.bundled_dir()`` looks for inside a frozen app.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dettato import hub                                              # noqa: E402
from dettato.hub import REPOS, fetch                                 # noqa: E402

OUT = Path(__file__).resolve().parent / "weights"


def main() -> int:
    for stage in REPOS:
        target = OUT / REPOS[stage].split("/", 1)[1]
        target.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "model.safetensors"):
            src = Path(fetch(stage, f))
            dst = target / f
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                dst.write_bytes(src.read_bytes())
            print(f"{stage}: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
