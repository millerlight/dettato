"""The window: pick songs, set how sure the models must be, watch what they find.

Opened by ``dettato`` without file arguments, by ``dettato --gui`` or by ``dettato-gui``. PySide6 is an optional extra
(``pip install dettato[gui]``); the command line runs without it. The models are held by the window, transcribing runs in
a worker thread so the window keeps painting, and the device falls back to the CPU when there is no GPU - that costs time,
never correctness."""
from __future__ import annotations

import sys
import time
from pathlib import Path

try:
    from PySide6.QtCore import QPointF, QRectF, QStandardPaths, QThread, Qt, QUrl, Signal
    from PySide6.QtGui import QBrush, QColor, QDesktopServices, QIcon, QPainter, QPalette, QPen, QPixmap
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
                                   QInputDialog, QLabel, QLineEdit, QListWidget, QMainWindow, QProgressBar, QPushButton,
                                   QTextEdit, QVBoxLayout, QWidget)
except ImportError:                                     # the optional extra, so the message says how to get it
    sys.exit("dettato: the window needs PySide6 - install it with: pip install 'dettato[gui]' or pip install PySide6")

import json

from .audio import EXTENSIONS
from .hub import all_cached, bundled_dir
from .cli import gather
from .pipeline import Dettato, default_device, warm, write
from .tuning import APP_DEFAULTS, DRUM_DETAIL, DRUM_DYNAMICS, NOTES, PROFILES, SEPARATION, resolve

PROFILE_DEFAULT = "profile default"
STARTUP_KEY = "__startup__"          # reserved key in presets.json: the preset that fills the knobs at every window start


def _row(*widgets) -> QHBoxLayout:
    lay = QHBoxLayout()
    for w in widgets:
        lay.addWidget(w)
    return lay


def preset_path() -> Path:
    """Where the saved presets live: AppData on Windows, ~/.config/dettato on Linux (the Qt standard place)."""
    return Path(QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation)) / "dettato" / "presets.json"


def dark_palette() -> QPalette:
    """A dark palette of our own: it paints the same on Windows and Linux and needs no system theme or style file."""
    p = QPalette()
    win, base, text, dim = QColor(43, 43, 43), QColor(33, 33, 33), QColor(220, 220, 220), QColor(120, 120, 120)
    p.setColor(QPalette.Window, win)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, base)
    p.setColor(QPalette.AlternateBase, win)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, QColor(53, 53, 53))
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.ToolTipBase, win)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Highlight, QColor(0, 120, 215))
    p.setColor(QPalette.HighlightedText, Qt.white)
    p.setColor(QPalette.Disabled, QPalette.WindowText, dim)
    p.setColor(QPalette.Disabled, QPalette.Text, dim)
    p.setColor(QPalette.Disabled, QPalette.ButtonText, dim)
    return p


def make_icon(size: int = 64) -> QIcon:
    """A little keyboard painted with QPainter - no picture in the package; packaging turns the same look into a .ico."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(QColor(31, 78, 121)))                        # blue ground, rounded corners
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.18, size * 0.18)
    p.setBrush(QBrush(QColor(240, 240, 240)))                      # four white keys
    kw = size * 0.52 / 4
    for i in range(4):
        p.drawRect(QRectF(size * 0.2 + i * kw, size * 0.45, kw - size * 0.015, size * 0.42))
    p.setBrush(QBrush(QColor(28, 28, 28)))                         # three black keys
    for i in range(3):
        p.drawRect(QRectF(size * 0.2 + (i + 1) * kw - size * 0.035, size * 0.45, size * 0.07, size * 0.26))
    p.setPen(QPen(QColor(245, 166, 35), size * 0.06))              # an amber note above the keys
    p.drawLine(QPointF(size * 0.28, size * 0.34), QPointF(size * 0.28, size * 0.14))
    p.setBrush(QBrush(QColor(245, 166, 35)))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QRectF(size * 0.19, size * 0.29, size * 0.18, size * 0.13))
    p.end()
    return QIcon(pm)


class _SongsList(QListWidget):
    """The song list, and a landing place for drag & drop: audio files and whole folders can be dropped on it."""

    def __init__(self, host):                                   # host = the window, which owns paths and items
        super().__init__()
        self.host = host
        self.setAcceptDrops(True)

    @staticmethod
    def _urls(event) -> list:
        return [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if not event.mimeData().hasUrls():
            return super().dropEvent(event)
        for p in self._urls(event):
            self.host.handle_drop(p)
        event.acceptProposedAction()


class _Cancelled(Exception):
    """Raised inside a stage when the window asked to stop - the song is given up, what is written stays written."""


class _Run(QThread):
    """One batch of songs: loads the models into ``model`` (the window keeps it for the next batch) and writes each result.

    Runs in its own thread, so it only talks to the window through the signals below."""

    note = Signal(str)                                  # one line of what is happening, for the log
    progress = Signal(int, int)                         # songs finished, songs chosen - for the bar
    stage = Signal(str)                                 # where the current song got to - shown in the bar's text
    finished_run = Signal(int, int)                     # files written, files failed

    def __init__(self, songs, out_dir, device, tuning, model=None):
        super().__init__()
        self.songs, self.out_dir, self.tuning = songs, Path(out_dir), tuning
        self.device = None if device in (None, "", "auto") else device   # None lets pipeline.default_device() choose
        self.model = model                               # the window hands over what it already holds: load once
        self.key = (self.device, tuple(sorted(self.tuning.items())))   # the settings those weights were tuned to
        self.cancelled = False                           # set by the window; the stages and the loop look at it

    def cancel(self):
        """Stop as soon as the running stage finishes its current step; the models are kept either way."""
        self.cancelled = True

    def _stage(self, name: str):
        if self.cancelled:
            raise _Cancelled()
        self.stage.emit(name)

    def run(self):
        try:
            if self.model is None:
                self.note.emit("loading the models (kept for the next batch) ...")
                self.model = Dettato.from_pretrained(self.device, self.tuning)
            if self.cancelled:
                self.note.emit("cancelled - nothing transcribed")
                self.finished_run.emit(0, 0)
                return
            th = self.model.thresholds()
            self.note.emit(f"{self.model.device}: on_th={th['on_th']:g} keep_th={th['keep_th']:g} tau={th['tau']:g}")
            written = failed = 0
            for i, (name, path) in enumerate(self.songs):
                if self.cancelled:
                    self.note.emit(f"cancelled - {len(self.songs) - i} song(s) left alone")
                    break
                self.stage.emit(name)
                self.note.emit(f"{name} ...")
                try:
                    res = self.model.transcribe(path, stage=self._stage)
                    midi, js = write(res, self.out_dir, name)
                except _Cancelled:                        # asked to stop in the middle of this song
                    self.note.emit(f"cancelled during {name}")
                    break
                except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the batch
                    failed += 1
                    self.note.emit(f"FAILED {name}: {type(e).__name__}: {e}")
                    self.progress.emit(i + 1, len(self.songs))
                    continue
                written += 1
                self.note.emit(f"{name}: {res.seconds:.0f} s -> {len(res.tracks)} track(s), "
                               f"{res.info['notes']['grouped']} notes -> {midi} + {js.name}")
                self.progress.emit(i + 1, len(self.songs))
            self.finished_run.emit(written, failed)
        except Exception as e:  # noqa: BLE001 - a window has to survive a failed model load
            self.note.emit(f"FAILED: {type(e).__name__}: {e}")
            self.finished_run.emit(0, len(self.songs))


class Window(QMainWindow):
    def __init__(self, device_hint: str | None = None, presets_file: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("dettato")
        self.setWindowIcon(make_icon())
        self.model, self.model_key, self.run = None, None, None
        self.paths: list[str] = []
        self._t0 = 0.0                                             # when the last batch started, for the time in the status line
        self.presets_file = Path(presets_file) if presets_file else preset_path()   # a test may point it at a temp folder

        self.files = _SongsList(self)
        add, folder, remove = QPushButton("files"), QPushButton("folder"), QPushButton("remove")
        add.clicked.connect(self.add_files)
        folder.clicked.connect(self.add_folder)
        remove.clicked.connect(lambda: self.files.takeItem(self.files.currentRow()))

        self.out_edit = QLineEdit(str(Path.cwd() / "dettato_out"))
        browse, open_out = QPushButton("..."), QPushButton("open")
        browse.clicked.connect(self.choose_out)
        open_out.setToolTip("show the output folder in the file manager")
        open_out.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.chosen_out()))))

        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda", "mps"])
        self.device.setToolTip("auto takes cuda (also ROCm), else mps, else cpu - without a GPU the CPU is used")
        self.profile = QComboBox()
        self.profile.addItems(sorted(PROFILES))
        self.profile.setCurrentText("normal")               # the shipped behaviour, like the CLI - alphabetically "catch" would come first
        self.notes = QComboBox()
        self.notes.addItems([PROFILE_DEFAULT] + list(NOTES))
        self.notes.setCurrentText(APP_DEFAULTS["notes"])     # the window's standard setting, not the profile's
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.0, 0.99)              # the lowest value means "leave it to the profile"
        self.confidence.setSpecialValueText(PROFILE_DEFAULT)
        self.confidence.setSingleStep(0.05)
        self.confidence.setValue(APP_DEFAULTS["min_confidence"])   # the window's standard setting
        self.confidence.setToolTip("how sure the transcriber must be about an onset; the velocities follow this anchor")
        self.separation = QComboBox()
        self.separation.addItems([PROFILE_DEFAULT] + list(SEPARATION))
        self.separation.setCurrentText(APP_DEFAULTS["separation"])  # the window's standard setting
        self.drums = QComboBox()
        self.drums.addItems(list(DRUM_DETAIL))
        self.drums.setCurrentText(APP_DEFAULTS["drum_detail"])      # the window's standard setting (shipped would be normal)
        self.drums.setToolTip("how many single strokes a drum track may keep: normal ships hits at least 60 ms apart;\n"
                              "dense takes them from 40 ms, max from 20 ms (fast passages, snare rolls) - each step\n"
                              "lowers the hit threshold a bit too, so more ghost hits appear")
        self.dynamics = QComboBox()
        self.dynamics.addItems(list(DRUM_DYNAMICS))
        self.dynamics.setCurrentText(APP_DEFAULTS["drum_dynamics"])  # the window's standard setting (shipped would be normal)
        self.dynamics.setToolTip("how wide the drum track's dynamic range is written: the model crowds its\n"
                                 "velocities into the middle-high (most land in MIDI 90..118). wide spreads them\n"
                                 "around the track's own mean by x1.5, wide+ by x1.9, maxi by x2.3 - soft hits get\n"
                                 "softer, hard hits harder, the average loudness stays exactly the same\n"
                                 "(maxi can pin a few of the hardest hits at MIDI 127)")

        self.preset = QComboBox()                             # saved settings: one name for the knobs above
        self.preset.setToolTip("a saved preset fills the device, the tuning knobs and the output folder; it never changes the files list")
        self.preset.currentTextChanged.connect(self.apply_preset)
        save_preset, del_preset = QPushButton("save"), QPushButton("delete")
        save_preset.setToolTip("save device, tuning knobs and output folder under a name, so the same settings come back with one pick")
        del_preset.setToolTip("forget the preset that is picked")
        save_preset.clicked.connect(self._save_preset_dialog)
        del_preset.clicked.connect(self._delete_preset_clicked)
        self.startup = QCheckBox("use at startup")            # the picked preset also fills the knobs at the next window start
        self.startup.setToolTip("tick to let the picked preset start with this window, every time;\n"
                                "untick to start with the neutral shipped values again")
        self.startup.toggled.connect(self._startup_toggled)
        self._reload_presets()

        self.start = QPushButton("transcribe")
        self.start.clicked.connect(self.begin)
        self.cancel = QPushButton("cancel")
        self.cancel.clicked.connect(self.stop)
        self.cancel.setEnabled(False)                     # only while a batch is running
        self.bar = QProgressBar()
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.bar.setFormat("waiting")
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.device_hint = device_hint or default_device()
        cache = (" - the models ride inside this app, no download needed" if bundled_dir() else
                 " - weights all in the local cache, the Hub is not contacted" if all_cached() else "")
        self.status = QLabel((f"device: {self.device_hint}" if self.device_hint != "cpu" else
                              "device: cpu - no GPU found, so the CPU is used (slower, same result)") + cache)

        startup = self._read_presets().get(STARTUP_KEY)       # the marker from an earlier session: fill the knobs with it now
        if startup in {self.preset.itemText(i) for i in range(self.preset.count())}:
            self.startup.blockSignals(True)                   # replaying the saved state is not the user ticking the box
            self.preset.setCurrentText(startup)               # its signal runs apply_preset over device, knobs and out folder
            self.startup.setChecked(True)
            self.startup.blockSignals(False)
        elif startup:                                         # a preset deleted straight in the file: drop the marker too
            self._clear_startup()

        settings = QGridLayout()
        for row, (label, widget) in enumerate((("device", self.device), ("profile", self.profile), ("notes", self.notes),
                                               ("min confidence", self.confidence), ("stem separation", self.separation),
                                               ("drum detail", self.drums), ("drum dynamics", self.dynamics))):
            settings.addWidget(QLabel(label), row, 0)
            settings.addWidget(widget, row, 1)
        settings.addWidget(QLabel("preset"), 7, 0)           # row 7: the seven knobs above used rows 0..6
        settings.addLayout(_row(self.preset, save_preset, del_preset, self.startup), 7, 1)
        left = QVBoxLayout()
        left.addWidget(QLabel("songs"))
        left.addWidget(self.files, 1)
        left.addLayout(_row(add, folder, remove))
        left.addLayout(_row(QLabel("out"), self.out_edit, browse, open_out))
        left.addLayout(_row(self.start, self.cancel))
        left.addWidget(self.bar)
        left.addWidget(self.status)

        box = QHBoxLayout()
        body = QVBoxLayout()
        body.addLayout(left)
        body.addLayout(settings)
        body.addStretch(1)
        box.addLayout(body, 2)
        box.addWidget(self.log, 3)
        page = QWidget()
        page.setLayout(box)
        self.setCentralWidget(page)
        self.resize(980, 620)

    # ---------------------------------------------------------------- the settings
    def tuning(self) -> dict:
        """What the fine-tuning widgets are set to, as the threshold overrides ``Dettato.from_pretrained`` takes."""
        return resolve(profile=self.profile.currentText(),
                       notes=None if self.notes.currentText() == PROFILE_DEFAULT else self.notes.currentText(),
                       min_confidence=None if self.confidence.value() <= 0 else self.confidence.value(),
                       separation=None if self.separation.currentText() == PROFILE_DEFAULT else self.separation.currentText(),
                       drum_detail=None if self.drums.currentText() == "normal" else self.drums.currentText(),
                       drum_dynamics=None if self.dynamics.currentText() == "normal" else self.dynamics.currentText())

    def chosen_out(self) -> Path:
        return Path(self.out_edit.text().strip() or Path.cwd() / "dettato_out")

    # ---------------------------------------------------------------- the file list
    def add_files(self):
        for p in QFileDialog.getOpenFileNames(self, "songs", str(Path.home()), "audio (*.wav *.flac *.mp3 *.ogg *.m4a *.aiff)")[0]:
            self._add(p)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "folder", str(Path.home()))
        if d:
            self._add_dir(d)

    def choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "write to", self.chosen_out().parent.as_posix())
        if d:
            self.out_edit.setText(d)

    def _add_dir(self, d):
        if d not in self.paths:
            self.paths.append(d)
            self.files.addItem(d + "/")

    def _add(self, p):
        if p and p not in self.paths:
            self.paths.append(p)
            self.files.addItem(p)

    def handle_drop(self, p):
        """One dropped path: a folder joins like the "folder" button, a file only when its ending is real audio."""
        if not p:
            return
        if Path(p).is_dir():
            self._add_dir(p)
        elif p.lower().endswith(EXTENSIONS):
            self._add(p)
        else:
            self.status.setText(f"{p} is no audio file")

    # ---------------------------------------------------------------- presets
    def _reload_presets(self, keep: str | None = None):
        names = sorted(n for n in self._read_presets() if n != STARTUP_KEY)   # the startup marker is not a preset to pick
        self.preset.blockSignals(True)                        # refilling the box is not the user picking something
        self.preset.clear()
        self.preset.addItem("")                               # an empty pick leaves every knob as it is
        self.preset.addItems(names)
        if keep in names:
            self.preset.setCurrentText(keep)
        self.preset.blockSignals(False)

    def _read_presets(self) -> dict:
        try:
            return json.loads(self.presets_file.read_text())
        except (OSError, ValueError):
            return {}                                         # no file yet (or a broken one): start without presets

    def _write_presets(self, all_: dict):
        self.presets_file.parent.mkdir(parents=True, exist_ok=True)
        self.presets_file.write_text(json.dumps(all_, indent=1))

    def preset_state(self) -> dict:
        """Device, output folder and tuning knobs as they stand - None means "the profile decides", exactly like an untouched widget."""
        return {"device": self.device.currentText(),
                "out": str(self.chosen_out()),
                "profile": self.profile.currentText(),
                "notes": None if self.notes.currentText() == PROFILE_DEFAULT else self.notes.currentText(),
                "confidence": None if self.confidence.value() <= 0 else self.confidence.value(),
                "separation": None if self.separation.currentText() == PROFILE_DEFAULT else self.separation.currentText(),
                "drums": None if self.drums.currentText() == "normal" else self.drums.currentText(),
                "dynamics": None if self.dynamics.currentText() == "normal" else self.dynamics.currentText()}

    def save_preset(self, name: str):
        if not name.strip():
            return
        all_ = self._read_presets()
        all_[name.strip()] = self.preset_state()
        self._write_presets(all_)
        self._reload_presets(keep=name.strip())
        self.status.setText(f"preset '{name.strip()}' saved to {self.presets_file}")

    def apply_preset(self, name: str):
        p = self._read_presets().get(name)
        if p is None:
            return                                            # the empty placeholder (or a name that was just deleted)
        if p.get("device"):                                   # presets saved before device/out were carried: leave those two
            self.device.setCurrentText(p["device"])
        if p.get("out"):
            self.out_edit.setText(p["out"])
        self.profile.setCurrentText(p.get("profile", "normal"))
        self.notes.setCurrentText(p.get("notes") or PROFILE_DEFAULT)
        self.confidence.setValue(float(p.get("confidence") or 0.0))   # 0.0 shows "profile default"
        self.separation.setCurrentText(p.get("separation") or PROFILE_DEFAULT)
        self.drums.setCurrentText(p.get("drums") or "normal")      # presets saved before the drum knob: normal
        self.dynamics.setCurrentText(p.get("dynamics") or "normal")  # presets saved before the dynamics knob: normal

    def _save_preset_dialog(self):
        name, ok = QInputDialog.getText(self, "save preset", "name")
        if ok:
            self.save_preset(name)

    def _delete_preset_clicked(self):
        name = self.preset.currentText()
        all_ = self._read_presets()
        if name in all_:
            del all_[name]
            if all_.get(STARTUP_KEY) == name:
                del all_[STARTUP_KEY]                         # a startup marker on a gone preset must not linger
                self.startup.blockSignals(True)
                self.startup.setChecked(False)
                self.startup.blockSignals(False)
            self._write_presets(all_)
            self._reload_presets()
            self.status.setText(f"preset '{name}' deleted")

    def _startup_toggled(self, on: bool):
        """The "use at startup" box: remember the picked preset for the next window start, or forget it."""
        if not on:
            self._clear_startup()
            self.status.setText("next start uses the neutral shipped values again")
            return
        name = self.preset.currentText()
        if not name:
            self.startup.blockSignals(True)
            self.startup.setChecked(False)                    # nothing picked: the box cannot mark an empty pick
            self.startup.blockSignals(False)
            self.status.setText("pick a preset first, then tick 'use at startup'")
            return
        all_ = self._read_presets()
        all_[STARTUP_KEY] = name
        self._write_presets(all_)
        self.status.setText(f"preset '{name}' fills the knobs at every start from now on")

    def _clear_startup(self):
        all_ = self._read_presets()
        if STARTUP_KEY in all_:
            del all_[STARTUP_KEY]
            self._write_presets(all_)

    # ---------------------------------------------------------------- the run
    def begin(self):
        songs = gather(self.paths)
        if not songs:
            self.status.setText("no audio files chosen")
            return
        tuning = self.tuning()
        key = (None if self.device.currentText() == "auto" else self.device.currentText(), tuple(sorted(tuning.items())))
        model = self.model if key == self.model_key else None   # same device and thresholds -> stay warm, load otherwise
        if model is not None:
            self.log.append("the models are still loaded from the last batch")
        self.start.setEnabled(False)
        self.cancel.setEnabled(True)
        self._t0 = time.perf_counter()                     # the status line reports how long a batch took
        self.bar.setRange(0, max(1, len(songs)))
        self.bar.setValue(0)
        self.bar.setFormat("waiting")
        self.run = _Run(songs, self.chosen_out(), self.device.currentText(), tuning, model)
        self.run.note.connect(lambda line: (self.log.append(line), print(line, flush=True)))
        self.run.progress.connect(lambda done, total: (self.bar.setValue(done),
                                                       self.bar.setFormat(f"{done}/{total} songs")))
        self.run.stage.connect(lambda where: self.bar.setFormat(where))
        self.run.finished_run.connect(self.done)
        self.run.start()

    def stop(self):
        if self.run is not None and self.run.isRunning():
            self.run.cancel()
            self.cancel.setEnabled(False)
            self.bar.setFormat("cancelling ...")

    def done(self, written: int, failed: int):
        self.model, self.model_key = self.run.model, self.run.key   # stay loaded, so the next batch starts right away
        secs = time.perf_counter() - self._t0
        dev = getattr(self.model, 'device', None) or self.device_hint
        self.status.setText(f"device {dev} | {written} written, {failed} failed in {secs:.1f} s"
                            + (" - models stay loaded" if self.model else ""))
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        self.run.wait()

    def closeEvent(self, event):
        if self.run is not None and self.run.isRunning():  # a closing window must not leave the thread (or the GPU) behind
            self.run.cancel()                              # stop at the next stage instead of finishing the whole batch
            self.run.note.disconnect()
            self.run.wait()
        super().closeEvent(event)


def main(argv=None):
    """Opens the window and runs the Qt event loop. Returns the process exit code."""
    device = warm()                                     # before Qt exists, otherwise a ROCm torch cannot open the GPU (see pipeline.warm)
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv[:1])
    app.setStyle("Fusion")                              # the palette below needs a style it can reach on every platform
    app.setPalette(dark_palette())
    window = Window(device)
    window.show()
    return app.exec()


if __name__ == "__main__":
    main()
