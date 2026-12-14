"""dettato on a local web server - a Gradio page in the browser instead of the window.

Start it with `dettato --web` (or `dettato-web`), then open http://127.0.0.1:7860 :
pick one or many songs - a folder opened in the song dialog counts as all its songs, a .zip as the songs inside
it -, the last picked one plays right away,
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
from urllib.parse import quote

from .tuning import PROFILES, resolve

MISSING = 'dettato: the web interface needs Gradio -  pip install "dettato[web]"'

DEFAULT = "profile default"          # what the dropdowns show for "leave it to the profile"

# the page's own little player row: play, arrow, SQUARE STOP between the arrows, arrow, seek bar, time.
# the inline onclick/on* handlers and the <style> survive every re-render of the html; <script> would not,
# so the window.dettato_* helpers get defined once per page through demo.load(js=...).
PLAYER_JS = """() => {
  const song = () => document.getElementById("dettato-song");
  const clock = (s) => { s = s || 0; return Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"); };
  window.dettato_tick = () => {
    const a = song(); if (!a) return;
    const bar = document.getElementById("dettato-bar");
    if (bar) { bar.max = a.duration || 0; if (document.activeElement !== bar) bar.value = a.currentTime; }
    const time = document.getElementById("dettato-time");
    if (time) time.textContent = clock(a.currentTime) + " / " + clock(a.duration);
  };
  window.dettato_play = (btn) => {
    const a = song(); if (!a) return;
    if (a.paused) a.play(); else a.pause();
    btn.textContent = a.paused ? "\u25B6" : "\u23F8";   // bars while it plays, triangle while it waits
  };
  window.dettato_stop = () => {
    const a = song(); if (!a) return;
    a.pause(); a.currentTime = 0;
    const btn = document.getElementById("dettato-play"); if (btn) btn.textContent = "\u25B6";
    window.dettato_tick();
  };
  window.dettato_skip = (seconds) => {
    const a = song(); if (!a) return;
    a.currentTime = Math.min(Math.max(0, a.currentTime + seconds), a.duration || 0);
    window.dettato_tick();
  };
  window.dettato_seek = (value) => { const a = song(); if (a) a.currentTime = Number(value) || 0; };
}"""

EMPTY_PLAYER = ('<div class="dettato-note">pick a song and it plays right here - the square stop sits '
                'between its arrows</div>')

PLAYER_HTML = """<style>
.dettato-player { display: flex; align-items: center; gap: 8px; }
.dettato-player audio { display: none; }
.dettato-player button { width: 34px; height: 34px; font-size: 15px; line-height: 1; border: none;
  border-radius: 6px; background: #555; color: #fff; cursor: pointer; }
.dettato-player button.dettato-stop { background: #b91c1c; }
.dettato-note { opacity: 0.6; }
</style>
<div class="dettato-player">
<audio id="dettato-song" src="@SONG@" preload="metadata" ontimeupdate="dettato_tick()" onloadedmetadata="dettato_tick()"></audio>
<button id="dettato-play" onclick="dettato_play(this)" aria-label="play">&#9654;</button>
<button onclick="dettato_skip(-5)" aria-label="five seconds back">&#9194;</button>
<button class="dettato-stop" onclick="dettato_stop()" aria-label="stop and back to the start">&#9632;</button>
<button onclick="dettato_skip(5)" aria-label="five seconds on">&#9195;</button>
<input id="dettato-bar" type="range" min="0" max="0" step="0.1" value="0" oninput="dettato_seek(this.value)" style="flex:1">
<span id="dettato-time">0:00 / 0:00</span>
</div>"""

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
    """The queue behind the page: the picked files (a dropped .zip counts as the songs inside it; a folder opened
    in the song dialog is nothing but the files that were selected there, so no server path is involved anywhere).
    `folder` (a path ON this server) stays for scripts and tests.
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
    """(name, path) pairs: exactly the songs the queue would take, in its order (the page previews its last
    picked song itself, scripts and tests use this)."""
    jobs, _missing = gather_jobs(files, folder)
    return [(name, path) for name, path in jobs[:limit]]


def preview_audio(path):
    """A song of the queue, as the player wants it (None if it is gone)."""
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
    """The queue on the page: several picked files (a folder opened in the song dialog counts as its selected
    files, zips included), one song after the
    other, the models loaded once for the whole stack (a second song of the same settings costs no reload).

    progress(done, total, name) is optional - the page draws its bar with it, tests count the calls.
    A song that fails only counts, the stack keeps going (as in the window and on the command line).
    Returns (status, [midi paths], [json paths], the zip holding everything)."""
    jobs, problems = gather_jobs(files, folder)
    if not jobs:
        return ("FAILED " + ", ".join(problems) if problems else
                "Pick one or more audio files (or a zip of them): open the folder they live in and select them all."), [], [], None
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
    from .audio import EXTENSIONS     # the song dialog of the page shows its audio files (and zips), nothing else

    with gr.Blocks(title="dettato") as demo:
        gr.Markdown("## dettato\naudio in, MIDI + JSON out. Pick several songs - open the folder they live in and\n"
                    "select them all, the dialog shows the audio files (and zips) of every folder: they run as one "
                    "queue and the models stay loaded between them. The last song you picked plays right below - the "
                    "square stop between its arrows jumps back to second zero; the clear button empties everything, "
                    "and the whole stack is downloadable as one zip.")
        with gr.Row():
            with gr.Column(scale=1):
                songs = gr.File(file_count="multiple", type="filepath", file_types=list(EXTENSIONS) + [".zip"],
                                label="songs (open the folder they live in and select them all - the dialog shows "
                                        "the audio files and zips of every folder, nothing else)")
                player = gr.HTML(EMPTY_PLAYER, label="preview (the last song you picked)")
                device = gr.Dropdown(["auto", "cpu", "cuda", "mps"], value="auto", label="device")
                profile = gr.Dropdown(sorted(PROFILES), value="normal", label="profile")
                with gr.Row():
                    notes = gr.Dropdown([DEFAULT, "less", "normal", "more"], value=DEFAULT, label="notes")
                    separation = gr.Dropdown([DEFAULT, "low", "normal", "high"], value=DEFAULT,
                                             label="stem separation")
                min_conf = gr.Number(value=None, minimum=0.0, maximum=1.0, step=0.05,
                                     label="min confidence (blank = profile default)")
                out_dir = gr.Textbox(value="dettato_out", label="output folder (on this server)")
                with gr.Row():
                    go = gr.Button("transcribe", variant="primary")
                    clear = gr.Button("clear")
            with gr.Column(scale=1):
                status = gr.Textbox(label="status", lines=8, interactive=False)
                midi = gr.File(label="MIDI files", file_count="multiple")
                js = gr.File(label="JSON summaries", file_count="multiple")
                archive = gr.File(label="everything in one zip")

        def run(picked, out_dir, device, profile, notes, min_conf, separation,
                progress=gr.Progress()):
            # one stack, one line per song in the status box
            return transcribe_batch(_paths(picked), "", out_dir, device, profile, notes, min_conf, separation,
                                    progress=lambda done, total, name: progress(
                                        done / max(total, 1), desc=f"{name} ({done}/{total})"))

        def show_player(picked):
            """the song just picked, as the page plays it (play, arrow, square stop, arrow); the empty card
            shows the note again"""
            paths = _paths(picked)
            path = preview_audio(paths[-1]) if paths else None
            if not path:
                return EMPTY_PLAYER
            return PLAYER_HTML.replace("@SONG@", "/gradio_api/file=" + quote(path))

        def wipe():
            """the songs, the player, the status and the results back to empty - the knobs keep their settings"""
            return None, "", "", None, None, None

        songs.change(show_player, songs, player)
        demo.load(None, js=PLAYER_JS)         # the player's buttons need their window.dettato_* helpers

        go.click(run, inputs=[songs, out_dir, device, profile, notes, min_conf, separation],
                 outputs=[status, midi, js, archive])   # exactly the order transcribe_batch returns them in
        clear.click(wipe, None, [songs, player, status, midi, js, archive])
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
