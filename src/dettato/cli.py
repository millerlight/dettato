"""dettato FILE_OR_FOLDER ... -o OUT_DIR

Writes OUT_DIR/<name>.mid (one track per instrument + a drum track) and OUT_DIR/<name>.json (a summary) for every audio file.
Folders are searched recursively and their structure is kept under OUT_DIR."""
from __future__ import annotations

import argparse
import os
import sys
import time

from .audio import EXTENSIONS, AudioError
from .tempo import BPM_CEIL, BPM_FLOOR, parse_time_sig
from .tuning import PROFILES, resolve


def gather(inputs):
    out = []
    for p in inputs:
        if os.path.isdir(p):
            for root, _, files in sorted(os.walk(p)):
                for f in sorted(files):
                    if f.lower().endswith(EXTENSIONS):
                        full = os.path.join(root, f)
                        out.append((os.path.splitext(os.path.relpath(full, p))[0], full))
        else:
            out.append((os.path.splitext(os.path.basename(p))[0], p))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dettato", description="Audio to multi-track MIDI.")
    ap.add_argument("inputs", nargs="*", help="audio files or folders (with none, the window opens)")
    ap.add_argument("-o", "--out", default="dettato_out", help="output folder (default: dettato_out)")
    ap.add_argument("--gui", action="store_true", help="open the window instead of transcribing")
    ap.add_argument("--web", action="store_true",
                    help="serve the browser interface (Gradio) instead of the window: http://127.0.0.1:7860")
    ap.add_argument("--host", default="127.0.0.1", help="with --web: address to listen on (0.0.0.0 = whole LAN)")
    ap.add_argument("--port", type=int, default=7860, help="with --web: port (default 7860)")
    ap.add_argument("--share", action="store_true", help="with --web: also publish a public gradio.live link")
    ap.add_argument("--root", default="", help="with --web: the only folder whose files the page serves "
                                               "(previews, downloads; default: the home of this machine)")
    ap.add_argument("--device", default=None, help="cuda, mps, cpu, cuda:1, ... (default: cuda if available, else mps, else cpu)")
    ap.add_argument("--bpm", type=float, default=None, metavar="Zahl",
                    help="the tempo the MIDI declares (default: what the file name says, e.g. song_168_4-4.wav, else 120)")
    ap.add_argument("--time-sig", default=None, metavar="N/D",
                    help="the meter the MIDI declares, like 4/4 or 6/8 (default: what the file name says, else 4/4)")
    g = ap.add_argument_group("fine-tuning (thresholds only; the models themselves stay as shipped)")
    g.add_argument("--profile", choices=sorted(PROFILES), default="normal",
                   help="clean: fewer, safer notes - catch: keep as much as possible - noisy: live or noisy recordings "
                        "- normal: the shipped values (default)")
    g.add_argument("--notes", choices=("less", "normal", "more"), default=None,
                   help="override the profile: how many notes to gather (default: whatever the profile sets)")
    g.add_argument("--min-confidence", type=float, default=None, metavar="0..1",
                   help="how sure the transcriber must be about an onset for it to count (default: 0.25; "
                        "the MIDI velocities follow this anchor, they do not all get louder)")
    g.add_argument("--stem-separation", choices=("low", "normal", "high"), default=None,
                   help="override the profile: high keeps instruments apart, low merges them into fewer tracks")
    g.add_argument("--drum-detail", choices=("normal", "dense", "max"), default="normal",
                   help="how many single strokes the drum track may keep: dense also takes hits 40 ms apart, "
                        "max one every 20 ms (fast drum passages, snare rolls) - each step down lowers the hit "
                        "threshold a little too, so more ghost hits appear (default: normal, the shipped 60 ms)")
    g.add_argument("--drum-dynamics", choices=("normal", "wide", "wide+", "maxi"), default="normal",
                   help="how wide the drum track's dynamic range is written: the model crowds its velocities into "
                        "the middle-high (most land in MIDI 90..118), wide spreads them around the track's own "
                        "mean by x1.5, wide+ by x1.9, maxi by x2.3 - soft hits get softer, hard hits harder, the "
                        "average loudness stays exactly (maxi can pin a few of the hardest hits at 127; default: "
                        "normal, as the model sang)")
    a = ap.parse_args(argv)
    if a.web:
        from .web import serve                              # imported here: neither CLI nor window need Gradio

        serve(a.host, a.port, a.share, a.root)
        return 0
    if a.gui or not a.inputs:
        from .gui import main as window                    # imported here: the command line needs no PySide6

        return window()
    missing = [p for p in a.inputs if not os.path.exists(p)]
    if missing:                                         # before the models load, so a mistyped path costs nothing
        sys.exit("dettato: no such file or folder: " + ", ".join(missing))
    songs = gather(a.inputs)
    if not songs:
        sys.exit("no audio files found")
    sig = parse_time_sig(a.time_sig)                    # before the models load: a mistyped tempo or meter costs nothing
    if a.time_sig and sig is None:
        sys.exit(f"dettato: not a time signature: {a.time_sig} (write it like 4/4 or 6/8)")
    if a.bpm is not None and not BPM_FLOOR <= a.bpm <= BPM_CEIL:
        sys.exit(f"dettato: not a tempo: {a.bpm} (a number between {BPM_FLOOR:g} and {BPM_CEIL:g})")
    from .pipeline import Dettato, write

    tuning = resolve(profile=a.profile, notes=a.notes, min_confidence=a.min_confidence, separation=a.stem_separation,
                     drum_detail=a.drum_detail, drum_dynamics=a.drum_dynamics)
    model = Dettato.from_pretrained(a.device, tuning)
    print(f"dettato: {len(songs)} file(s) on {model.device}", flush=True)
    if tuning:                                          # the thresholds this run actually uses (the profile included)
        th = model.thresholds()
        keys = [k for k in th if k in tuning or ("separation" in tuning and k in ("tau", "tau2"))]
        print("  thresholds: " + " ".join(f"{k}={th[k]:g}" for k in keys), flush=True)
    failed = 0
    for name, path in songs:
        t0 = time.time()
        try:
            res = model.transcribe(path, bpm=a.bpm, time_sig=sig)
        except AudioError as e:                         # its message starts with the path and says why
            failed += 1
            print(f"FAILED {e}", flush=True)
            continue
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAILED {path}: {e!r}", flush=True)
            continue
        base = write(res, a.out, name)
        tracks = ", ".join(f"{t.name} ({len(t.notes)})" for t in res.tracks)
        print(f"{name}: {res.seconds:.0f} s at {res.info['bpm']:g} {res.info['time_signature']} "
              f"in {time.time() - t0:.0f} s -> {base[0]}: {tracks}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
