"""dettato on a local web server - a Gradio page in the browser instead of the window.

Start it with `dettato --web` (or `dettato-web`), then open http://127.0.0.1:7860 :
upload a song (or use the microphone), pick device and fine-tuning knobs, press transcribe,
download the .mid and the .json. The models stay loaded on the server between songs.

Gradio is an optional extra:  pip install "dettato[web]"
"""
from __future__ import annotations

import argparse
import sys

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


def transcribe_file(path, out_dir="dettato_out", device="auto", profile="normal",
                    notes=None, min_confidence=None, separation=None):
    """The worker behind the page - plain python (no Gradio), so tests and scripts can call it too.

    Returns (status, midi path, json path); on trouble (status, None, None) - the page shows the
    message instead of a stack trace, the server keeps running. Nothing is ever overwritten:
    pipeline.write() numbers a second song of the same name song (1).mid, as everywhere else."""
    from . import audio
    from .pipeline import write

    if isinstance(path, dict):        # gradio's gr.Audio hands over {"path": ...}
        path = path.get("path")
    if not path:
        return "Upload an audio file first.", None, None
    try:
        model = get_model(None if device in (None, "", "auto") else device,
                          resolve(profile=profile, notes=_defaulted(notes),
                                  min_confidence=_defaulted(min_confidence),
                                  separation=_defaulted(separation)))
        result = model.transcribe(path)
    except audio.AudioError as e:     # its message starts with the path and says why
        return f"FAILED {e}", None, None
    except Exception as e:  # noqa: BLE001
        return f"FAILED {path}: {e!r}", None, None
    midi, js = write(result, out_dir or "dettato_out")
    return f"done on {model.device} -> {midi} + {js}", str(midi), str(js)


def build():
    """The Gradio page: the same knobs as the window and the command line, side by side."""
    import gradio as gr               # imported here: the CLI and the tests need no Gradio

    with gr.Blocks(title="dettato") as demo:
        gr.Markdown("## dettato\naudio in, MIDI + JSON out - the models stay loaded between songs "
                    "(same device and knobs reuse them).")
        with gr.Row():
            with gr.Column(scale=1):
                song = gr.Audio(sources=["upload", "microphone"], type="filepath", label="song")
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
                status = gr.Textbox(label="status", lines=3, interactive=False)
                midi = gr.File(label="MIDI")
                js = gr.File(label="JSON summary")
        go.click(transcribe_file,
                 inputs=[song, out_dir, device, profile, notes, min_conf, separation],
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
