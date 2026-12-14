"""dettato on a local web server - a Gradio page in the browser instead of the window.

Start it with `dettato --web` (or `dettato-web`), then open http://127.0.0.1:7860 :
pick one or many songs (or a .zip full of them, or pick a whole folder from your own computer), play any of them,
pick device and fine-tuning knobs, press transcribe, download the .mid and the .json of every song or
the whole stack as one zip. The models stay loaded on the server between songs.

Gradio is an optional extra:  pip install "dettato[web]"
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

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


def gather_jobs(files=None, folder=""):
    """The queue behind the page: the picked files first (a dropped .zip counts as the songs inside it) and the
    files of a folder picked in the browser - a browser cannot hand over the folder itself, its content arrives
    as files, so no server path is involved anywhere. `folder` (a path ON this server) stays for scripts and tests.
    Returns ((name, path) pairs in the order of the command line, what is wrong with the inputs)."""
    from .cli import gather

    sources, problems = [], []
    for p in _paths(files):
        try:
            sources += _unzip(p) if p.lower().endswith(".zip") else [p]
        except Exception as e:  # noqa: BLE001  a zip that will not open only counts, the rest of the queue goes on
            problems.append(f"{p}: {e!r}")
    folder = (folder or "").strip()
    if folder:
        if os.path.isdir(folder):
            sources.append(folder)
        else:
            problems.append(f"no such folder on this server: {folder}")
    return gather(sources), problems


def _uploads_dir():
    """Gradio's own temp folder when the page is up (only files inside it may be served to a browser, so a song
    unpacked from an uploaded zip still plays on the page), the plain temp folder for scripts and tests."""
    gradio = sys.modules.get("gradio")
    if gradio is None:
        return None
    try:
        return gradio.utils.get_upload_folder()
    except Exception:  # noqa: BLE001  a gradio without that helper: fall back to the plain temp folder
        return None


def _unzip(path):
    """A .zip opens up to the audio files inside it (a browser will not hand over a folder, but it will hand over
    a zip: under Windows you zip the folder and drop that file here). The songs keep their subfolders."""
    from .audio import EXTENSIONS

    work = tempfile.mkdtemp(prefix="dettato-zip-", dir=_uploads_dir())    # stays: the play-list can still reach it
    out = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            rel = info.filename.replace("\\", "/")
            if info.is_dir() or rel.startswith("/") or ".." in rel.split("/") or ":" in rel.split("/")[0]:
                continue                                      # nothing outside the unzipped folder gets written
            if os.path.splitext(rel)[1].lower() in EXTENSIONS:
                target = Path(work, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                archive.extract(rel, work)
                out.append(str(target))
    return out


def song_choices(files=None, folder="", limit=300):
    """(name, path) pairs for the play-list on the page: exactly the songs the queue would take, in its order."""
    jobs, _missing = gather_jobs(files, folder)
    return [(name, path) for name, path in jobs[:limit]]


def preview_audio(path):
    """The song picked in the play-list, as the player wants it (None if it is gone)."""
    path = (_paths(path) or [""])[0]
    return path if path and os.path.isfile(path) else None


def _root(root=""):
    """The folder whose files the page may serve (previews, downloads): --root, defaulting to the home of the
    machine serving the page - outside it the browser gets a 403."""
    return os.path.realpath(os.path.expanduser(root or "~"))


def zip_results(midis, jss, out_dir="dettato_out", name="results"):
    """All results of a stack in one archive, with the subfolders as they were written (None if there is nothing).
    Nothing is overwritten: a second stack of the same run gets results(1).zip."""
    if not midis:
        return None
    out_dir = Path(out_dir or "dettato_out")
    target, n = out_dir / f"{name}.zip", 1
    while target.exists():
        target, n = out_dir / f"{name}({n}).zip", n + 1
    base = out_dir.resolve()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in [Path(x) for x in list(midis) + list(jss)]:
            got = p.resolve()
            archive.write(p, got.relative_to(base) if got.is_relative_to(base) else p.name)
    return str(target)


def transcribe_batch(files=None, folder="", out_dir="dettato_out", device="auto",
                     profile="normal", notes=None, min_confidence=None, separation=None,
                     progress=None):
    """The queue on the page: several picked files and the files of a folder picked in the browser
    (zips included), one song after the
    other, the models loaded once for the whole stack (a second song of the same settings costs no reload).

    progress(done, total, name) is optional - the page draws its bar with it, tests count the calls.
    A song that fails only counts, the stack keeps going (as in the window and on the command line).
    Returns (status, [midi paths], [json paths], the zip holding everything)."""
    jobs, problems = gather_jobs(files, folder)
    if not jobs:
        return ("FAILED " + ", ".join(problems) if problems else
                "Pick one or more audio files (or a zip of them), or pick a whole folder on your own computer."), [], [], None
    try:
        model = _model_for(device, profile, notes, min_confidence, separation)
    except Exception as e:  # noqa: BLE001
        return f"FAILED {e!r}", [], [], None

    total, midis, jss, failed, t0 = len(jobs), [], [], len(problems), time.time()
    lines = [f"{total} song(s) on {model.device}"] + [f"FAILED {p}" for p in problems]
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
    archive = zip_results(midis, jss, out_dir)
    lines.append(f"{len(midis)} written, {failed} failed in {time.time() - t0:.1f} s"
                 + (f" - everything in {archive}" if archive else "") + " - models stay loaded")
    return "\n".join(lines), midis, jss, archive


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


def build(root=""):
    """The Gradio page: the same knobs as the window and the command line, side by side.
    `root` is the folder whose files the page may serve (default: the home of the machine serving the page)."""
    import gradio as gr               # imported here: the CLI and the tests need no Gradio
    from .audio import EXTENSIONS     # the folder card shows and uploads its audio files, nothing else

    with gr.Blocks(title="dettato") as demo:
        gr.Markdown("## dettato\naudio in, MIDI + JSON out. Pick several songs (or a zip full of them), or pick a "
                    "whole folder from your computer: they run as one queue and the models stay loaded between them. "
                    "Any song can be played below, and the whole stack is downloadable as one zip.")
        with gr.Row():
            with gr.Column(scale=1):
                songs = gr.File(file_count="multiple", type="filepath",
                                label="songs (pick as many as you like, or a zip full of them)")
                folder = gr.File(file_count="directory", type="filepath", file_types=list(EXTENSIONS),
                                 label="or a whole folder from your computer (it works like the song card: the "
                                        "browser hands its audio files to the page - the mp3, wav, ... inside "
                                        "show up on the card and join the queue)")
                preview = gr.Dropdown(choices=[], label="play a song of the queue", filterable=True)
                player = gr.Audio(label="preview", type="filepath", interactive=False)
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
                archive = gr.File(label="everything in one zip")

        def run(picked, picked_folder, out_dir, device, profile, notes, min_conf, separation,
                progress=gr.Progress()):
            # the browser hands the picked folder over as ITS files: the queue is the picked songs first,
            # the folder files next - one stack, one line per song in the status box
            queue = _paths(picked) + _paths(picked_folder)
            return transcribe_batch(queue, "", out_dir, device, profile, notes, min_conf, separation,
                                    progress=lambda done, total, name: progress(
                                        done / max(total, 1), desc=f"{name} ({done}/{total})"))

        def list_songs(picked, picked_folder):
            """the play-list of everything the queue would take"""
            return gr.Dropdown(choices=song_choices(_paths(picked) + _paths(picked_folder)), value=None)

        songs.change(list_songs, [songs, folder], preview)
        folder.change(list_songs, [songs, folder], preview)
        preview.change(preview_audio, preview, player)

        go.click(run, inputs=[songs, folder, out_dir, device, profile, notes, min_conf, separation],
                 outputs=[status, midi, js, archive])   # exactly the order transcribe_batch returns them in
    return demo


def serve(host="127.0.0.1", port=7860, share=False, root=""):
    """Open the torch device before Gradio exists (same order the window uses), then run the page."""
    from .pipeline import warm

    device = warm()
    base = _root(root)
    print(f"dettato web: http://{host}:{port}  (torch device: {device}, serving files under: {base})", flush=True)
    demo = build(root)
    import gradio as gr

    try:
        demo.launch(server_name=host, server_port=port, share=share, theme=gr.themes.Soft(),
                    allowed_paths=[base])        # without this gradio refuses files outside the working folder
    except TypeError:                             # older gradio wants the theme (or this keyword) elsewhere
        try:
            demo.launch(server_name=host, server_port=port, share=share, allowed_paths=[base])
        except TypeError:
            demo.launch(server_name=host, server_port=port, share=share)
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dettato-web", description="serve the dettato browser interface")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1; 0.0.0.0 = LAN)")
    ap.add_argument("--port", type=int, default=7860, help="port (default 7860)")
    ap.add_argument("--share", action="store_true", help="public gradio.live link (off by default)")
    ap.add_argument("--root", default="", help="the only folder the explorer may browse (default: this home)")
    a = ap.parse_args(argv)
    serve(a.host, a.port, a.share, a.root)
    return 0


if __name__ == "__main__":                               # also callable as: python -m dettato.web
    sys.exit(main())
