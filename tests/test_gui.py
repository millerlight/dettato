"""The window without a screen: what the settings become, and what a batch does - no weights, no GPU."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")           # headless: the widgets are built, nothing is painted

from PySide6.QtGui import QPalette                                   # noqa: E402
from PySide6.QtWidgets import QApplication                       # noqa: E402

from dettato import gui                                          # noqa: E402
from dettato.pipeline import Track, Transcription                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(app):
    return gui.Window("cpu")


def neutral(w):
    """Back to the shipped knob values - the window itself now opens on its own standard setting."""
    w.notes.setCurrentText(gui.PROFILE_DEFAULT)
    w.confidence.setValue(0.0)
    w.separation.setCurrentText(gui.PROFILE_DEFAULT)
    w.drums.setCurrentText("normal")
    w.dynamics.setCurrentText("normal")


def test_the_window_opens_with_the_standard_settings(app):
    w = gui.Window("cpu")
    assert (w.device.currentText(), w.profile.currentText(), w.notes.currentText(), w.confidence.value(),
            w.separation.currentText(), w.drums.currentText(), w.dynamics.currentText()) \
        == ("auto", "normal", "more", 0.8, "high", "max", "maxi")
    assert Path(w.out_edit.text()).name == "dettato_out"
    assert w.tuning() == {"keep_th": 0.3, "on_th": 0.8, "separation": 0.6, "min_gap_frames": 1, "drum_kit": 0.4,
                          "orchestral_drum": 0.4, "timpani": 0.4, "drum_vel_gain": 2.3}


def test_the_knobs_become_the_threshold_overrides(window):
    neutral(window)
    window.profile.setCurrentText("clean")
    window.notes.setCurrentText("more")
    window.confidence.setValue(0.35)
    window.separation.setCurrentText("high")
    assert window.tuning() == {"keep_th": 0.3, "v2_th": 0.4, "on_th": 0.35, "separation": 0.6}


def test_a_untouched_knob_leaves_the_setting_to_the_profile(window):
    neutral(window)
    window.profile.setCurrentText("clean")
    assert window.tuning() == {"keep_th": 0.5, "v2_th": 0.4}   # notes/confidence/separation all read "profile default"


def test_the_device_choice_offers_the_cpu_fallback(window):
    assert window.device.itemText(0) == "auto"                  # auto first: that is what works everywhere
    assert {"cpu", "cuda", "mps"} <= set(window.device.itemText(i) for i in range(window.device.count()))


def test_the_drum_detail_knob_reaches_the_tuning_and_the_presets(tmp_path):
    w1 = gui.Window("cpu", tmp_path / "presets.json")
    neutral(w1)                                                   # the untouched state the test is about: the shipped values
    w1.profile.setCurrentText("normal")
    assert w1.drums.currentText() == "normal" and w1.tuning() == {}        # untouched: the shipped drum behaviour
    w1.drums.setCurrentText("max")
    assert w1.tuning() == {"min_gap_frames": 1, "drum_kit": 0.4, "orchestral_drum": 0.4, "timpani": 0.4}
    w1.save_preset("rolls")
    w2 = gui.Window("cpu", tmp_path / "presets.json")
    w2.preset.setCurrentText("rolls")
    assert w2.drums.currentText() == "max" and w2.tuning() == w1.tuning()


def test_the_drum_dynamics_knob_reaches_the_tuning_and_the_presets(tmp_path):
    w1 = gui.Window("cpu", tmp_path / "presets.json")
    neutral(w1)                                                   # the untouched state the test is about: as the model sang
    assert w1.dynamics.currentText() == "normal" and w1.tuning() == {}   # untouched: as the model sang
    w1.dynamics.setCurrentText("wide")
    assert w1.tuning() == {"drum_vel_gain": 1.5}
    w1.save_preset("punch")
    w2 = gui.Window("cpu", tmp_path / "presets.json")                 # a new window, as after a restart
    w2.preset.setCurrentText("punch")
    assert w2.dynamics.currentText() == "wide" and w2.tuning() == w1.tuning()


def test_auto_is_not_handed_to_torch_as_a_device_name():
    assert gui._Run([], ".", "auto", {}).device is None         # None lets pipeline.default_device() choose
    assert gui._Run([], ".", "cpu", {}).device == "cpu"


class FakeModel:
    """Stands in for the loaded models: transcribes into a two-track result, and refuses one path."""

    device = "cpu"

    def __init__(self):
        self.calls = []

    def thresholds(self):
        return {"on_th": 0.25, "keep_th": 0.4, "tau": 0.1}

    def transcribe(self, path, stage=None):
        self.calls.append(str(path))
        if str(path).endswith("bad.wav"):
            raise ValueError("unreadable")
        if stage is not None:                             # as the real pipeline: name each stage
            for s in ("transcriber", "repairer", "grouper", "drums"):
                stage(s)
        notes = np.array([[0.0, 0.5, 60, 90], [0.5, 1.0, 64, 80], [1.0, 1.5, 67, 70]], dtype=np.float64)
        drums = np.array([[0.0, 0.1, 36, 100]], dtype=np.float64)
        return Transcription(str(path), 2.0, [Track("electric piano", 4, notes), Track("Drums", 0, drums, True)],
                             {"notes": {"grouped": 4}})


def test_a_batch_writes_midi_and_json_and_keeps_going_after_a_failure(tmp_path, app):
    run = gui._Run([("song", "song.wav"), ("bad", "bad.wav")], tmp_path, "cpu", {}, FakeModel())
    seen = []
    run.finished_run.connect(lambda written, failed: seen.append((written, failed)))
    run.note.connect(lambda line: seen.append(line))
    run.run()                                                   # in this thread: the real loop, without the thread
    assert (1, 1) in seen                                       # one written, one failed - and the batch went on
    assert sorted(p.name for p in tmp_path.iterdir()) == ["song.json", "song.mid"]


def test_the_window_shows_a_bar_and_a_cancel_button(window):
    assert not window.cancel.isEnabled()                      # cancel only belongs to a running batch
    assert (window.bar.minimum(), window.bar.maximum(), window.bar.value()) == (0, 1, 0)


def test_cancelling_stops_the_batch_and_keeps_what_is_written(tmp_path, app):
    run = gui._Run([("a", "a.wav"), ("b", "b.wav")], tmp_path, "cpu", {}, FakeModel())
    seen = []
    run.finished_run.connect(lambda written, failed: seen.append((written, failed)))
    run.progress.connect(lambda done, total: seen.append((done, total)))
    run.stage.connect(lambda where: run.cancel())             # asked to stop inside the first song
    run.run()                                                 # in this thread: the real loop, without the thread
    assert (0, 0) in seen                                     # a cancelled song is not counted as a failure
    assert (1, 2) not in seen
    assert run.model.calls == ["a.wav"]                       # the second song never started
    assert not list(tmp_path.glob("*.mid"))                   # nothing half written is left in the out folder


def test_cancelling_before_the_models_are_loaded_writes_nothing(tmp_path, app):
    run = gui._Run([("song", "song.wav")], tmp_path, "cpu", {}, FakeModel())
    seen = []
    run.finished_run.connect(lambda written, failed: seen.append((written, failed)))
    run.cancel()
    run.run()
    assert seen == [(0, 0)]


def test_a_batch_reports_its_progress_per_song(tmp_path, app):
    run = gui._Run([("a", "a.wav"), ("bad", "bad.wav")], tmp_path, "cpu", {}, FakeModel())
    steps = []
    run.progress.connect(lambda done, total: steps.append((done, total)))
    run.run()
    assert steps == [(1, 2), (2, 2)]                          # the failed song still moves the bar on


def test_the_window_keeps_the_models_for_the_next_batch(tmp_path, app, window, monkeypatch):
    loads = []

    def fake(cls, *a, **kw):
        loads.append(1)
        return FakeModel()

    monkeypatch.setattr(gui.Dettato, "from_pretrained", classmethod(fake))
    window.paths = ["song.wav"]
    window.out_edit.setText(str(tmp_path))

    def batch():
        window.begin()                                          # the thread runs while the window waits for its signals
        for _ in range(5000):
            app.processEvents()
            if window.start.isEnabled():                        # done() re-enables the button when the batch reported in
                return
        pytest.fail("the batch never reported back")

    batch()
    batch()
    assert len(loads) == 1                                      # the second batch ran on the same models
    assert window.model.calls == ["song.wav", "song.wav"]
    assert "1 written, 0 failed" in window.status.text()      # each batch reported its own one song


def test_the_list_takes_dropped_songs_and_folders(tmp_path, window):
    from PySide6.QtCore import QMimeData, QPoint, QUrl, Qt
    from PySide6.QtGui import QDropEvent
    song, folder, junk = tmp_path / "a.flac", tmp_path / "songs", tmp_path / "notes.txt"
    song.write_bytes(b"x")
    folder.mkdir()
    junk.write_text("x")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(song)), QUrl.fromLocalFile(str(folder)), QUrl.fromLocalFile(str(junk))])
    ev = QDropEvent(QPoint(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    assert window.files.acceptDrops()
    window.files.dropEvent(ev)                            # the same route a real drag takes
    assert window.paths == [str(song), str(folder)]       # the .txt stayed out, the folder came in
    assert window.files.item(1).text() == str(folder) + "/"
    assert ev.isAccepted()


def test_a_preset_goes_round_through_its_file(tmp_path):
    w1 = gui.Window("cpu", tmp_path / "presets.json")
    w1.profile.setCurrentText("catch")
    w1.notes.setCurrentText("less")
    w1.confidence.setValue(0.45)
    w1.separation.setCurrentText("low")
    w1.save_preset("my settings")
    assert w1.status.text().startswith("preset 'my settings' saved")
    w2 = gui.Window("cpu", tmp_path / "presets.json")     # a new window, as after a restart
    assert "my settings" in [w2.preset.itemText(i) for i in range(w2.preset.count())]
    w2.preset.setCurrentText("my settings")
    assert (w2.profile.currentText(), w2.notes.currentText(), w2.confidence.value(), w2.separation.currentText()) \
        == ("catch", "less", 0.45, "low")
    assert w2.tuning() == w1.tuning()


def test_a_preset_can_be_deleted_again(tmp_path):
    w = gui.Window("cpu", tmp_path / "p.json")
    w.save_preset("x")
    w.preset.setCurrentText("x")
    w._delete_preset_clicked()
    assert json.loads((tmp_path / "p.json").read_text()) == {}
    assert w.preset.currentText() == ""


def test_a_preset_also_carries_the_device_and_the_out_folder(tmp_path):
    w1 = gui.Window("cpu", tmp_path / "p.json")
    w1.device.setCurrentText("cpu")
    w1.out_edit.setText(str(tmp_path / "ziel"))
    w1.save_preset("ort")
    w2 = gui.Window("cpu", tmp_path / "p.json")            # a new window, as after a restart
    assert w2.device.currentText() == "auto"               # untouched: nothing applies yet
    w2.preset.setCurrentText("ort")
    assert w2.device.currentText() == "cpu" and w2.out_edit.text() == str(tmp_path / "ziel")


def test_a_preset_marked_at_startup_fills_the_knobs_on_its_own(tmp_path):
    f = tmp_path / "p.json"
    w1 = gui.Window("cpu", f)
    w1.profile.setCurrentText("clean")
    w1.drums.setCurrentText("dense")
    w1.save_preset("always")
    w1.preset.setCurrentText("always")
    w1.startup.setChecked(True)
    assert json.loads(f.read_text())[gui.STARTUP_KEY] == "always"
    w2 = gui.Window("cpu", f)                             # a new window, as after a restart
    assert w2.preset.currentText() == "always" and w2.startup.isChecked()
    assert (w2.profile.currentText(), w2.drums.currentText()) == ("clean", "dense")
    assert w2.tuning() == w1.tuning()                     # the knobs came up exactly as saved
    w2.startup.setChecked(False)                          # untick: the next start is back on the window's standard values
    w3 = gui.Window("cpu", f)
    assert w3.preset.currentText() == "" and not w3.startup.isChecked()
    assert (w3.profile.currentText(), w3.drums.currentText()) == ("normal", "max")


def test_the_startup_marker_is_no_pickable_preset_and_dies_with_its_preset(tmp_path):
    f = tmp_path / "p.json"
    w = gui.Window("cpu", f)
    w.save_preset("x")
    w.preset.setCurrentText("x")
    w.startup.setChecked(True)
    assert gui.STARTUP_KEY not in [w.preset.itemText(i) for i in range(w.preset.count())]   # the box only shows real presets
    w._delete_preset_clicked()
    assert json.loads(f.read_text()) == {}                # deleting the preset also drops the marker
    assert not w.startup.isChecked()
    w2 = gui.Window("cpu", f)
    assert w2.preset.currentText() == "" and not w2.startup.isChecked()


def test_ticking_startup_without_a_pick_refuses_and_stays_off(tmp_path):
    w = gui.Window("cpu", tmp_path / "p.json")
    w.startup.setChecked(True)                            # nothing picked: the box refuses
    assert not w.startup.isChecked()
    assert w.status.text().startswith("pick a preset first")
    assert not (tmp_path / "p.json").exists()             # refusing writes nothing at all


def test_a_written_song_names_both_of_its_files(tmp_path):
    run = gui._Run([("song", "song.wav")], tmp_path, "cpu", {}, FakeModel())
    lines = []
    run.note.connect(lines.append)
    run.run()
    done = [l for l in lines if "song.mid" in l]
    assert done and "song.json" in done[0]                # the .mid + .json pair shows up together


def test_the_theme_is_dark_and_the_icon_is_not_empty():
    pal = gui.dark_palette()
    assert pal.color(QPalette.Window).lightness() < 128
    assert pal.color(QPalette.Base).lightness() < 128
    assert not gui.make_icon(64).pixmap(64, 64).isNull()


def test_the_status_line_names_the_device_and_the_time(tmp_path, app, window, monkeypatch):
    monkeypatch.setattr(gui.Dettato, "from_pretrained", classmethod(lambda cls, *a, **k: FakeModel()))
    window.paths = ["song.wav"]
    window.out_edit.setText(str(tmp_path))
    window.begin()
    for _ in range(5000):
        app.processEvents()
        if window.start.isEnabled():                            # the batch reported back
            break
    st = window.status.text()
    assert "device cpu" in st and "in " in st and "models stay loaded" in st


def test_the_status_says_when_all_weights_are_already_local(monkeypatch, tmp_path):
    monkeypatch.setattr(gui, "all_cached", lambda: True)
    assert "local cache" in gui.Window("cpu", tmp_path / "p.json").status.text()
    monkeypatch.setattr(gui, "all_cached", lambda: False)
    assert "local cache" not in gui.Window("cpu", tmp_path / "q.json").status.text()
