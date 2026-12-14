"""dettato on a local web server - a Gradio page in the browser instead of the window.

Start it with `dettato --web` (or `dettato-web`), then open http://127.0.0.1:7860 :
upload one or many songs (or use the microphone, or name a folder on the server), pick device and
fine-tuning knobs, press transcribe, download the .mid and the .json of every song. The models stay
loaded on the server between songs.

Gradio is an optional extra:  pip install "dettato[web]"
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from .tuning import PROFILES, resolve

MISSING = 'dettato: the web interface needs Gradio -  pip install "dettato[web]"'

DEFAULT = "profile default"          # what the dropdowns show for "leave it to the profile"

_models: dict = {}                   # (device, thresholds) -> loaded Dettato, like the window's model_key


def get_model(device: str | None, tuning: dict):
    """Load the models and keep them: same device and thresholds -> the same models, anything else reloads."""
    key = (device, tuple(sorted(tuning.items())))
    if key not in _models:
        from .pipeline import Dettato

        _models.clear()               # one warm set at a time - each set costs RAM next to torch
        _models[key] = Dettato.from_pretrained(device, tuning)
    return _models[key]


def _defaulted(value):
    """Placeholder for "leave it to the profile" -> None. A blank gradio Number arrives as 0,
    and the window's convention is 0.0 = profile default, so 0 means the same here."""
    return None if value in (None, "", DEFAULT) or value == 0 else value


def _model_for(device, profile, notes, min_confidence, separation):
    """The knobs of the page -> the warm model set."""
    return get_model(None if device in (None, "", "auto") else device,
                     resolve(profile=profile, notes=_defaulted(notes),
                             min_confidence=_defaulted(min_confidence),
                             separation=_defaulted(separation)))


def _attempt(model, path, out_dir, name=None):
    """One song through the models -> (None, midi, json), or (message, None, None) if it went wrong.
    Nothing is ever overwritten: pipeline.write() numbers a second song of the same name song (1).mid."""
    from . import audio
    from .pipeline import write

    try:
        midi, js = write(model.transcribe(path), out_dir or "dettato_out", name)
    except audio.AudioError as e:     # its message starts with the path and says why
        return f"FAILED {e}", None, None
    except Exception as e:  # noqa: BLE001
        return f"FAILED {path}: {e!r}", None, None
    return None, str(midi), str(js)


def _paths(value):
    """What a Gradio component hands over - None, a path, a {"path": ...} dict or a list of those - as a list of paths."""
    if value in (None, "", [], {}):
        return []
    out = []
    for v in (value if isinstance(value, (list, tuple)) else [value]):
        p = (v.get("path") or v.get("name")) if isinstance(v, dict) else \
            (v if isinstance(v, str) else getattr(v, "name", None) or getattr(v, "path", None))
        if p:
            out.append(str(p))
    return out


def gather_jobs(files=None, mic=None, folder=""):
    """The queue behind the page: the picked files first, then the audio files of a folder on this server
    (a browser cannot upload a folder, so that one is named as a path, like the output folder is).
    Returns ((name, path) pairs in the order of the command line, folders that were not found)."""
    from .cli import gather

    sources = _paths(files) + _paths(mic)
    missing = []
    folder = (folder or "").strip()
    if folder:
        (sources if os.path.isdir(folder) else missing).append(folder)
    return gather(sources), missing


def transcribe_file(path, out_dir="dettato_out", device="auto", profile="normal",
                    notes=None, min_confidence=None, separation=None):
    """The worker behind the page for ONE song - plain python (no Gradio), so tests and scripts can call it too.

    Returns (status, midi path, json path); on trouble (status, None, None) - the page shows the
    message instead of a stack trace, the server keeps running."""
    path = (_paths(path) or [""])[0]
    if not path:
        return "Upload an audio file first.", None, None
    try:
        model = _model_for(device, profile, notes, min_confidence, separation)
    except Exception as e:  # noqa: BLE001
        return f"FAILED {e!r}", None, None
    err, midi, js = _attempt(model, path, out_dir)
    if err:
        return err, None, None
    return f"done on {model.device} -> {midi} + {js}", midi, js


def transcribe_batch(files=None, mic=None, folder="", out_dir="dettato_out", device="auto",
                     profile="normal", notes=None, min_confidence=None, separation=None,
                     progress=None):
    """The queue on the page: several picked files and/or a folder, one song after the other,
    the models loaded once for the whole stack (a second song of the same settings costs no reload).

    progress(done, total, name) is optional - the page draws its bar with it, tests count the calls.
    A song that fails only counts, the stack keeps going (as in the window and on the command line).
    Returns (status, [midi paths], [json paths])."""
    jobs, missing = gather_jobs(files, mic, folder)
    if missing:
        return "FAILED no such folder on this server: " + ", ".join(missing), [], []
    if not jobs:
        return "Pick one or more audio files, or name a folder on this server.", [], []
    try:
        model = _model_for(device, profile, notes, min_confidence, separation)
    except Exception as e:  # noqa: BLE001
        return f"FAILED {e!r}", [], []

    total, midis, jss, failed, t0 = len(jobs), [], [], 0, time.time()
    lines = [f"{total} song(s) on {model.device}"]
    for i, (name, path) in enumerate(jobs, 1):
        if progress:
            progress(i - 1, total, name)
        err, midi, js = _attempt(model, path, out_dir, name)
        if err:
            failed += 1
            lines.append(f"{i}/{total} {err}")
        else:
            midis.append(midi)
            jss.append(js)
            lines.append(f"{i}/{total} {name} -> {midi} + {js}")
    if progress:
        progress(total, total, "done")
    if len(lines) > 60:                                 # a big folder must not flood the status box
        lines = lines[:60] + [f"... {len(lines) - 60} more lines: everything is in the output folder"]
    lines.append(f"{total - failed} written, {failed} failed in {time.time() - t0:.1f} s - models stay loaded")
    return "\n".join(lines), midis, jss


def build():
    """The Gradio page: the same knobs as the window and the command line, side by side."""
    import gradio as gr               # imported here: the CLI and the tests need no Gradio

    with gr.Blocks(title="dettato") as demo:
        gr.Markdown("## dettato\naudio in, MIDI + JSON out - pick several songs or name a folder, they run as a "
                    "queue and the models stay loaded between them (same device and knobs reuse them).")
        with gr.Row():
            with gr.Column(scale=1):
                songs = gr.File(file_count="multiple", type="filepath",
                                label="songs (pick as many as you like)")
                mic = gr.Audio(sources=["microphone"], type="filepath", label="or one song from the microphone")
                folder = gr.Textbox(label="or a folder on this server (every audio file inside, subfolders too)")
                device = gr.Dropdown(["auto", "cpu", "cuda", "mps"], value="auto", label="device")
                profile = gr.Dropdown(sorted(PROFILES), value="normal", label="profile")
                with gr.Row():
                    notes = gr.Dropdown([DEFAULT, "less", "normal", "more"], value=DEFAULT, label="notes")
                    separation = gr.Dropdown([DEFAULT, "low", "normal", "high"], value=DEFAULT,
                                             label="stem separation")
                min_conf = gr.Number(value=None, minimum=0.0, maximum=1.0, step=0.05,
                                     label="min confidence (blank = profile default)")
                out_dir = gr.Textbox(value="dettato_out", label="output folder (on this server)")
                go = gr.Button("transcribe", variant="primary")
            with gr.Column(scale=1):
                status = gr.Textbox(label="status", lines=8, interactive=False)
                midi = gr.File(label="MIDI files", file_count="multiple")
                js = gr.File(label="JSON summaries", file_count="multiple")

        def run(picked, recorded, folder, out_dir, device, profile, notes, min_conf, separation,
                progress=gr.Progress()):
            return transcribe_batch(picked, recorded, folder, out_dir, device, profile, notes,
                                    min_conf, separation,
                                    progress=lambda done, total, name: progress(
                                        done / max(total, 1), desc=f"{name} ({done}/{total})"))

        go.click(run,
                 inputs=[songs, mic, folder, out_dir, device, profile, notes, min_conf, separation],
                 outputs=[status, midi, js])
    return demo


def serve(host="127.0.0.1", port=7860, share=False):
    """Open the torch device before Gradio exists (same order the window uses), then run the page."""
    from .pipeline import warm

    device = warm()
    print(f"dettato web: http://{host}:{port}  (torch device: {device})", flush=True)
    demo = build()
    import gradio as gr

    try:
        demo.launch(server_name=host, server_port=port, share=share, theme=gr.themes.Soft())
    except TypeError:                     # gradio 5 wants the theme on Blocks, not on launch()
        demo.launch(server_name=host, server_port=port, share=share)
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dettato-web", description="serve the dettato browser interface")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1; 0.0.0.0 = LAN)")
    ap.add_argument("--port", type=int, default=7860, help="port (default 7860)")
    ap.add_argument("--share", action="store_true", help="public gradio.live link (off by default)")
    a = ap.parse_args(argv)
    serve(a.host, a.port, a.share)
    return 0


if __name__ == "__main__":                               # also callable as: python -m dettato.web
    sys.exit(main())
