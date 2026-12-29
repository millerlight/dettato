"""dettato on a local web server - a Gradio page in the browser instead of the window.

Start it with `dettato --web` (or `dettato-web`), then open http://127.0.0.1:7860 :
pick one or many songs - a folder opened in the song dialog counts as all its songs, a .zip as the songs inside
it -, the last picked one plays right away,
pick device and fine-tuning knobs (the same as in the window, drum detail included), press transcribe, download the
.mid and the .json of every song or the whole stack as one zip. The models stay loaded on the server between songs.
A knob combination saves under a name (preset); the preset ticked "use at startup" fills the fields whenever the
page opens. Presets are the very file the window reads and writes, so both always show the same names.

Gradio is an optional extra:  pip install "dettato[web]"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from .tuning import APP_DEFAULTS, DRUM_DETAIL, DRUM_DYNAMICS, PROFILES, resolve

MISSING = 'dettato: the web interface needs Gradio -  pip install "dettato[web]"'

PREVIEW = "preview (no song picked yet)"

DEFAULT = "profile default"          # what the dropdowns show for "leave it to the profile"

STARTUP_KEY = "__startup__"          # reserved key in presets.json - the same one gui.STARTUP_KEY writes and reads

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


def _model_for(device, profile, notes, min_confidence, separation, drum_detail=None, drum_dynamics=None):
    """The knobs of the page -> the warm model set."""
    return get_model(None if device in (None, "", "auto") else device,
                     resolve(profile=profile, notes=_defaulted(notes),
                             min_confidence=_defaulted(min_confidence),
                             separation=_defaulted(separation),
                             drum_detail=None if drum_detail in (None, "", "normal") else drum_detail,
                             drum_dynamics=None if drum_dynamics in (None, "", "normal") else drum_dynamics))


# ------------------------------------------------------------------ presets (plain python, no Gradio - the window shares this file)
def presets_path() -> Path:
    """The presets.json the window reads and writes too: AppData on Windows, XDG config on Linux,
    Application Support on macOS (the exact folders Qt's AppConfigLocation resolves to, without the Qt import)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "dettato" / "presets.json"


def _read_presets(presets_file: str | Path = "") -> dict:
    try:
        return json.loads(Path(presets_file or presets_path()).read_text())
    except (OSError, ValueError):
        return {}                                         # no file yet (or a broken one): start without presets


def _write_presets(all_: dict, presets_file: str | Path = ""):
    target = Path(presets_file or presets_path())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(all_, indent=1))


def preset_names(presets_file: str | Path = "") -> list[str]:
    """The saved names, without the startup marker (which is not a preset to pick)."""
    return sorted(n for n in _read_presets(presets_file) if n != STARTUP_KEY)


def preset_values(name: str, presets_file: str | Path = "") -> tuple | None:
    """A saved preset as the page shows it: (device, profile, notes, min confidence, separation, drum detail,
    out, drum dynamics). None for a name that is not saved; keys a preset lacks (saved by an older version)
    keep the page's own defaults."""
    p = _read_presets(presets_file).get(name)
    if p is None:
        return None
    return (p.get("device") or "auto", p.get("profile") or "normal", p.get("notes") or DEFAULT,
            p.get("confidence") or None, p.get("separation") or DEFAULT, p.get("drums") or "normal",
            p.get("out") or "dettato_out", p.get("dynamics") or "normal")


def preset_save(name: str, state: dict, presets_file: str | Path = "") -> str:
    all_ = _read_presets(presets_file)
    all_[name.strip()] = state
    _write_presets(all_, presets_file)
    return f"preset '{name.strip()}' saved to {presets_file or presets_path()}"


def preset_delete(name: str, presets_file: str | Path = "") -> tuple[str, bool]:
    """(message, was it the startup preset) - a startup marker on a gone preset must not linger."""
    all_ = _read_presets(presets_file)
    if name not in all_:
        return f"preset '{name}' is not saved", False
    del all_[name]
    was = all_.get(STARTUP_KEY) == name
    all_.pop(STARTUP_KEY, None)
    _write_presets(all_, presets_file)
    return f"preset '{name}' deleted" + (", including its startup mark" if was else ""), was


def startup_mark(name: str, presets_file: str | Path = "") -> str:
    all_ = _read_presets(presets_file)
    if name not in all_:
        return f"preset '{name}' is not saved - nothing marked"
    all_[STARTUP_KEY] = name
    _write_presets(all_, presets_file)
    return f"preset '{name}' fills the fields on every page load"


def startup_clear(presets_file: str | Path = "") -> str:
    all_ = _read_presets(presets_file)
    all_.pop(STARTUP_KEY, None)
    _write_presets(all_, presets_file)
    return "the next page load starts with the shipped values again"


def startup_preset(presets_file: str | Path = "") -> str | None:
    """The name ticked "use at startup", None if there is none - a marker whose preset was deleted straight
    in the file is dropped here."""
    all_ = _read_presets(presets_file)
    name = all_.get(STARTUP_KEY)
    if name is None:
        return None
    if name not in all_:
        del all_[STARTUP_KEY]
        _write_presets(all_, presets_file)
        return None
    return name


def startup_values(presets_file: str | Path = "") -> tuple:
    """(name, values) of the startup preset - what the page fills itself with when it opens."""
    name = startup_preset(presets_file)
    return name, preset_values(name, presets_file) if name else None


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


def song_title(picked):
    """the name the player shows for the song it holds: the file without its ending, the standing label when empty"""
    paths = _paths(picked)
    song = preview_audio(paths[-1]) if paths else None
    return Path(song or "").stem or PREVIEW


def player_update(picked):
    """What the player holds after a new pick: the last song of the card, parked at second zero.

    The player keeps its own play head (gradio's playback_position property) and seeks a freshly loaded song to
    it, so this update hands that property back to 0 - every new song starts from its beginning. The label of the
    player names the song it holds, so the picked title stands right at it. A plain dict in the shape gr.update()
    builds, so this helper needs no Gradio (and the player's own bar stays untouched).
    """
    paths = _paths(picked)
    return {"__type__": "update", "value": preview_audio(paths[-1]) if paths else None,
            "playback_position": 0, "label": song_title(paths)}


def song_at(picked, index):
    """The song of the row clicked in the list of loaded songs, as a queue-shaped list.

    A row out of range (or no row at all) keeps the whole field, so the click simply plays the last song picked.
    """
    paths = _paths(picked)
    return [paths[index]] if paths and isinstance(index, int) and 0 <= index < len(paths) else paths


def play_picked(picked, sel):
    """the row clicked in the list of loaded songs goes into the player, again from its very start

    Gradio hands over a gr.SelectData whose .index is the row; a listener without one simply plays the last song.
    """
    return player_update(song_at(picked, getattr(sel, "index", None)))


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
                     profile="normal", notes=None, min_confidence=None, separation=None, drum_detail=None,
                     drum_dynamics=None, progress=None):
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
        model = _model_for(device, profile, notes, min_confidence, separation, drum_detail, drum_dynamics)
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
                    notes=None, min_confidence=None, separation=None, drum_detail=None, drum_dynamics=None):
    """The worker behind the page for ONE song - plain python (no Gradio), so tests and scripts can call it too.

    Returns (status, midi path, json path); on trouble (status, None, None) - the page shows the
    message instead of a stack trace, the server keeps running."""
    path = (_paths(path) or [""])[0]
    if not path:
        return "Upload an audio file first.", None, None
    try:
        model = _model_for(device, profile, notes, min_confidence, separation, drum_detail, drum_dynamics)
    except Exception as e:  # noqa: BLE001
        return f"FAILED {e!r}", None, None
    err, midi, js = _attempt(model, path, out_dir)
    if err:
        return err, None, None
    return f"done on {model.device} -> {midi} + {js}", midi, js


def build(root="", presets_file=""):
    """The Gradio page: the same knobs as the window and the command line, side by side.
    `root` is the folder whose files the page may serve (default: the home of the machine serving the page).
    `presets_file` points the preset row at another presets.json (a test's temp folder); empty = the shared one."""
    import gradio as gr               # imported here: the CLI and the tests need no Gradio
    from .audio import EXTENSIONS     # the song dialog of the page shows its audio files (and zips), nothing else

    with gr.Blocks(title="dettato") as demo:
        gr.Markdown("## dettato\naudio in, MIDI + JSON out. Pick several songs - open the folder they live in and\n"
                    "select them all, the dialog shows the audio files (and zips) of every folder: they run as one "
                    "queue and the models stay loaded between them. The last song you picked plays right below in its "
                    "own player bar, from its very start - clicking a song in the list plays that one; the clear "
                    "button empties everything, and the whole stack is downloadable as one zip.")
        with gr.Row():
            with gr.Column(scale=1):
                songs = gr.File(file_count="multiple", type="filepath", file_types=list(EXTENSIONS) + [".zip"],
                                label="songs (open the folder they live in and select them all - the dialog shows "
                                        "the audio files and zips of every folder, nothing else)")
                player = gr.Audio(label=PREVIEW, type="filepath", interactive=False)
                device = gr.Dropdown(["auto", "cpu", "cuda", "mps"], value="auto", label="device")
                profile = gr.Dropdown(sorted(PROFILES), value="normal", label="profile")
                with gr.Row():
                    notes = gr.Dropdown([DEFAULT, "less", "normal", "more"], value=APP_DEFAULTS["notes"], label="notes")
                    separation = gr.Dropdown([DEFAULT, "low", "normal", "high"], value=APP_DEFAULTS["separation"],
                                             label="stem separation")
                with gr.Row():
                    min_conf = gr.Number(value=APP_DEFAULTS["min_confidence"], minimum=0.0, maximum=1.0, step=0.05,
                                         label="min confidence (blank = profile default)")
                    drums = gr.Dropdown(list(DRUM_DETAIL), value=APP_DEFAULTS["drum_detail"], label="drum detail",
                                        info="60 ms apart / 40 ms / 20 ms - dense and max keep snare rolls, at more ghost hits")
                    dyn = gr.Dropdown(list(DRUM_DYNAMICS), value=APP_DEFAULTS["drum_dynamics"], label="drum dynamics",
                                      info="wide x1.5 / wide+ x1.9 / maxi x2.3 around the track's own mean - soft "
                                           "hits softer, hard hits harder, the average loudness stays exactly")
                out_dir = gr.Textbox(value="dettato_out", label="output folder (on this server)")
                with gr.Row():
                    preset = gr.Dropdown(preset_names(presets_file), value=None, label="preset (shared with the window)",
                                         info="picking one fills the knobs, the device and the output folder")
                    p_name = gr.Textbox(label="name", placeholder="name to save under", scale=2)
                    p_save = gr.Button("save")
                    p_del = gr.Button("delete")
                p_default = gr.Checkbox(False, label="use at startup",
                                        info="the picked preset fills every field whenever this page opens")
                with gr.Row():
                    go = gr.Button("transcribe", variant="primary")
                    clear = gr.Button("clear")
            with gr.Column(scale=1):
                status = gr.Textbox(label="status", lines=8, interactive=False)
                midi = gr.File(label="MIDI files", file_count="multiple")
                js = gr.File(label="JSON summaries", file_count="multiple")
                archive = gr.File(label="everything in one zip")

        knobs = [device, profile, notes, min_conf, separation, drums, dyn, out_dir]

        def run(picked, out_dir, device, profile, notes, min_conf, separation, drums, dyn,
                progress=gr.Progress()):
            # one stack, one line per song in the status box
            return transcribe_batch(_paths(picked), "", out_dir, device, profile, notes, min_conf, separation, drums,
                                    dyn,
                                    progress=lambda done, total, name: progress(
                                        done / max(total, 1), desc=f"{name} ({done}/{total})"))

        def wipe():
            """the songs, the player, the status and the results back to empty - the knobs keep their settings"""
            return None, player_update(None), "", None, None, None

        def fill(pick):
            """the picked preset over the seven fields (an empty pick leaves them as they stand)"""
            v = preset_values(pick, presets_file) if pick else None
            if v is None:
                return [gr.update()] * len(knobs)
            return [gr.update(value=x) for x in v]

        def save(p_name, device, profile, notes, min_conf, separation, drums, dyn, out_dir):
            name = (p_name or "").strip()
            if not name:
                gr.Warning("type a name to save under first")
                return gr.update()
            gr.Info(preset_save(name, {"device": device, "out": out_dir, "profile": profile,
                                       "notes": _defaulted(notes), "confidence": _defaulted(min_conf),
                                       "separation": _defaulted(separation),
                                       "drums": None if drums in (None, "", "normal") else drums,
                                       "dynamics": None if dyn in (None, "", "normal") else dyn}, presets_file))
            return gr.update(choices=preset_names(presets_file), value=name)

        def delete(pick):
            if not pick:
                gr.Warning("pick a preset to delete")
                return gr.update(), gr.update()
            msg, was = preset_delete(pick, presets_file)
            gr.Info(msg)
            return gr.update(choices=preset_names(presets_file), value=None), \
                (gr.update(value=False) if was else gr.update())

        def default_toggled(on, pick):
            if on and not pick:
                gr.Warning("pick a preset first, then tick 'use at startup'")
                return gr.update(value=False)
            gr.Info(startup_mark(pick, presets_file) if on else startup_clear(presets_file))
            return gr.update(value=bool(on))

        def page_open():
            """a fresh page starts as saved: the startup preset fills its fields, or the shipped defaults stay"""
            name, v = startup_values(presets_file)
            if not name:
                return [gr.update()] * (len(knobs) + 2)
            return [gr.update(value=name), gr.update(value=True)] + [gr.update(value=x) for x in v]

        songs.change(player_update, songs, player)   # the song just picked starts the player at second zero

        play_picked.__annotations__["sel"] = gr.SelectData   # the hint gradio reads: this file imports gradio only here
        songs.select(play_picked, songs, player)     # a click on a loaded song plays it (change alone never fires here)

        preset.change(fill, preset, knobs)
        p_save.click(save, [p_name] + knobs, preset)
        p_del.click(delete, preset, [preset, p_default])
        p_default.change(default_toggled, [p_default, preset], p_default)
        demo.load(page_open, None, [preset, p_default] + knobs)   # the browser asked for the page: replay the saved state

        go.click(run, inputs=[songs, out_dir, device, profile, notes, min_conf, separation, drums, dyn],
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
