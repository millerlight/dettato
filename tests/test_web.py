"""The web worker and the --web route: plain python, no weights, no network.

The one test that looks at the page itself may use Gradio.
"""
import json
import os
import sys
import types
import zipfile

import pytest

from dettato import audio, cli, web


class FakeResult:
    def __init__(self, source):
        self.source, self.seconds, self.info = str(source), 1.0, {}

    def save_midi(self, path):
        open(path, "wb").write(b"MThd")

    def summary(self):
        return {"source": self.source, "seconds": 1.0, "tracks": []}


class FakeModel:
    device = "cpu"

    def transcribe(self, source, rate=None, stage=None):
        if not os.path.exists(source):                  # like the real pipeline: a bad path names the file
            raise audio.AudioError(f"{source}: no such file")
        if "bad" in str(source):                        # like a broken file inside a folder
            raise audio.AudioError(f"{source}: cannot decode")
        return FakeResult(source)


@pytest.fixture(autouse=True)
def cold_models(monkeypatch):
    web._models.clear()
    monkeypatch.setattr("dettato.pipeline.Dettato.from_pretrained",
                        classmethod(lambda cls, device=None, tuning=None: FakeModel()))
    yield
    web._models.clear()


def test_transcribe_file_writes_midi_and_json(tmp_path):
    song = tmp_path / "song.wav"
    song.write_bytes(b"RIFF")
    status, midi, js = web.transcribe_file(str(song), str(tmp_path / "out"))
    assert status.startswith("done on cpu")
    assert open(midi, "rb").read() == b"MThd" and open(js).read().startswith("{")


def test_a_second_song_of_the_same_name_is_numbered(tmp_path):
    song = tmp_path / "song.wav"
    song.write_bytes(b"RIFF")
    for expected in ("song.mid", "song(1).mid"):        # write() numbers without a space, as everywhere
        status, midi, _ = web.transcribe_file(str(song), str(tmp_path / "out"))
        assert status.startswith("done") and midi.endswith(expected)


def test_the_models_stay_warm_for_the_same_settings(monkeypatch):
    loads = []
    monkeypatch.setattr("dettato.pipeline.Dettato.from_pretrained",
                        classmethod(lambda cls, device=None, tuning=None: loads.append(1) or FakeModel()))
    web.transcribe_file("nope.wav")                     # a missing file still counts as a load attempt
    web.transcribe_file("nope.wav", device="auto")      # "auto" is the same device as None
    assert len(loads) == 1                              # second call reused the warm models
    web.transcribe_file("nope.wav", profile="clean")    # other knobs -> the one warm set is replaced
    assert len(loads) == 2


def test_the_page_worker_names_its_failure(tmp_path):
    status, midi, js = web.transcribe_file(str(tmp_path / "nope.wav"), str(tmp_path / "out"))
    assert status.startswith("FAILED") and midi is None and js is None
    assert web.transcribe_file(None)[0] == "Upload an audio file first."


def test_the_dropdown_placeholder_means_profile_default():
    assert web._defaulted(web.DEFAULT) is None and web._defaulted("less") == "less"
    assert web._defaulted(0) is None and web._defaulted(0.75) == 0.75    # gradio sends 0 for a blank number


def test_a_blank_min_confidence_from_the_page_still_transcribes(tmp_path):
    song = tmp_path / "song.wav"
    song.write_bytes(b"RIFF")
    status, midi, js = web.transcribe_file(str(song), str(tmp_path / "out"), min_confidence=0)
    assert status.startswith("done on cpu") and midi and js


def test_a_folder_of_songs_runs_as_one_queue(tmp_path):
    songs = tmp_path / "songs"
    (songs / "band" / "live").mkdir(parents=True)
    for name in ("one", "band/live/two", "badthree"):
        (songs / (name + ".wav")).write_bytes(b"RIFF")
    (songs / "notes.txt").write_text("not audio")       # a folder brings only the audio files in
    seen = []
    status, midis, jss, archive = web.transcribe_batch(folder=str(songs), out_dir=str(tmp_path / "out"),
                                                       progress=lambda done, total, name: seen.append(name))
    assert status.startswith("3 song(s) on cpu") and status.endswith("models stay loaded")
    assert "2 written, 1 failed" in status and "2/3" in status   # the bad file counts, the queue goes on
    out = str(tmp_path / "out")
    assert sorted(os.path.relpath(p, out) for p in midis) == [os.path.join("band", "live", "two.mid"), "one.mid"]
    assert len(jss) == 2 and seen[:3] == ["badthree", "one", "band/live/two"] and seen[-1] == "done"
    assert sorted(n.replace(os.sep, "/") for n in zipfile.ZipFile(archive).namelist()) == [
        "band/live/two.json", "band/live/two.mid", "one.json", "one.mid"]   # failures are only counted, never packed


def test_picked_files_and_a_folder_run_in_one_stack(tmp_path):
    picked = tmp_path / "picked.wav"
    picked.write_bytes(b"RIFF")
    songs = tmp_path / "songs"
    songs.mkdir()
    (songs / "second.wav").write_bytes(b"RIFF")
    status, midis, jss, _archive = web.transcribe_batch([str(picked), {"path": str(picked)}, str(picked)],
                                                        folder=str(songs), out_dir=str(tmp_path / "out"))
    assert status.startswith("4 song(s) on cpu") and len(midis) == len(jss) == 4   # duplicates included
    names = sorted(os.path.basename(p) for p in midis)
    assert names == ["picked(1).mid", "picked(2).mid", "picked.mid", "second.mid"]  # nothing overwritten


def test_an_empty_queue_names_what_is_missing(tmp_path):
    empty = web.transcribe_batch(out_dir=str(tmp_path / "out"))
    assert empty[0].startswith("Pick one or more") and empty[1:] == ([], [], None)
    status, midis, jss, archive = web.transcribe_batch(folder=str(tmp_path / "nowhere"))
    assert status.startswith("FAILED no such folder") and not midis and not jss and archive is None


def test_every_result_of_the_stack_comes_as_one_zip(tmp_path):
    out = tmp_path / "out"
    songs = tmp_path / "songs"
    (songs / "sub").mkdir(parents=True)
    (songs / "one.wav").write_bytes(b"RIFF")
    (songs / "sub" / "two.wav").write_bytes(b"RIFF")
    status, midis, jss, archive = web.transcribe_batch(folder=str(songs), out_dir=str(out))
    assert archive == str(out / "results.zip") and "results.zip" in status
    inside = sorted(n.replace(os.sep, "/") for n in zipfile.ZipFile(archive).namelist())
    assert inside == ["one.json", "one.mid", "sub/two.json", "sub/two.mid"]   # subfolders as written
    assert web.zip_results(midis, jss, str(out)) == str(out / "results(1).zip")  # nothing overwritten
    assert web.zip_results([], [], str(out)) is None       # nothing to pack


def test_a_dropped_zip_runs_as_the_songs_inside_it(tmp_path):
    archive = tmp_path / "songs.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("one.wav", "RIFF")
        z.writestr("band/live/two.wav", "RIFF")           # the subfolder of the zip is kept
        z.writestr("notes.txt", "not audio")              # only audio counts, as in a folder
        z.writestr("../escape.wav", "RIFF")               # nothing outside the unzipped folder is written
    status, midis, jss, _zip = web.transcribe_batch([{"name": str(archive)}], out_dir=str(tmp_path / "out"))
    assert status.startswith("2 song(s) on cpu") and "2 written, 0 failed" in status
    assert sorted(os.path.basename(p) for p in midis) == ["one.mid", "two.mid"]
    assert not (tmp_path / "escape.wav").exists()


def test_a_zip_that_will_not_open_only_counts(tmp_path):
    (tmp_path / "broken.zip").write_bytes(b"not a zip")
    song = tmp_path / "one.wav"
    song.write_bytes(b"RIFF")
    status, midis, jss, _zip = web.transcribe_batch([str(tmp_path / "broken.zip"), str(song)],
                                                    out_dir=str(tmp_path / "out"))
    assert "broken.zip" in status and "1 written, 1 failed" in status and len(midis) == 1


def test_the_play_list_offers_what_the_queue_would_take(tmp_path):
    picked = tmp_path / "picked.wav"
    picked.write_bytes(b"RIFF")
    songs = tmp_path / "songs"
    (songs / "sub").mkdir(parents=True)
    (songs / "one.wav").write_bytes(b"RIFF")
    (songs / "sub" / "two.wav").write_bytes(b"RIFF")
    choices = web.song_choices([{"name": str(picked)}], str(songs))
    assert [name for name, _path in choices] == ["picked", "one", "sub/two"]
    assert web.preview_audio(dict(choices)["one"]) == str(songs / "one.wav")   # picking it plays that file
    assert web.preview_audio(None) is None
    assert web.preview_audio(str(tmp_path / "gone.wav")) is None               # gone since the list was made


def test_a_row_of_the_loaded_list_is_the_song_that_plays(tmp_path):
    """ein Klick auf eine Zeile der geladenen Lieder spielt genau dieses Lied"""
    one, two, three = (tmp_path / f"{name}.mp3" for name in ("one", "two", "three"))
    for song in (one, two, three):
        song.write_bytes(b"x")
    every = [str(one), str(two), str(three)]
    assert web.song_at(every, 1) == [str(two)]
    assert web.song_at(every, 99) == every              # no such row: the field as it stands
    assert web.song_at(None, 0) == []
    picked = web.play_picked(every, types.SimpleNamespace(index=1))
    assert picked["value"] == str(two) and picked["playback_position"] == 0
    assert picked["label"] == "two"                      # the player names the song it holds
    assert web.play_picked(every, types.SimpleNamespace(index=99))["value"] == str(three)
    assert web.play_picked(every, None)["value"] == str(three)   # no row data: the last song of the field


def test_the_row_click_listener_carries_the_hint_gradio_reads(tmp_path):
    """ohne das aufloesbare Typ-Hint schenkt Gradio den SelectData nicht ein - der Zeilenklick bliebe stumm"""
    gr = pytest.importorskip("gradio")
    from gradio.utils import get_type_hints
    web.build(presets_file=str(tmp_path / "presets.json"))   # the file picks up gradio in there, and binds the hint
    assert get_type_hints(web.play_picked)["sel"] is gr.SelectData


def test_drum_detail_reaches_the_model_tuning(tmp_path, monkeypatch):
    seen = []

    def fake(cls, device=None, tuning=None):
        seen.append(tuning)
        return FakeModel()

    monkeypatch.setattr("dettato.pipeline.Dettato.from_pretrained", classmethod(fake))
    song = tmp_path / "song.wav"
    song.write_bytes(b"RIFF")
    web.transcribe_file(str(song), str(tmp_path / "out"), drum_detail="dense")
    assert seen[-1]["min_gap_frames"] == 2 and seen[-1]["drum_kit"] == 0.45
    web.transcribe_batch(folder=str(tmp_path), out_dir=str(tmp_path / "out2"), drum_detail="max")
    assert seen[-1]["min_gap_frames"] == 1
    web.transcribe_file(str(song), str(tmp_path / "out"), drum_detail="normal")
    assert "min_gap_frames" not in seen[-1]               # normal = the shipped spacing, nothing overridden
    web.transcribe_file(str(song), str(tmp_path / "out"), drum_dynamics="wide")
    assert seen[-1]["drum_vel_gain"] == 1.5               # the dynamics knob reaches the model too
    web.transcribe_file(str(song), str(tmp_path / "out"), drum_dynamics="normal")
    assert "drum_vel_gain" not in seen[-1]                # normal: as the model sang


def test_presets_round_trip_through_the_shared_file(tmp_path):
    f = tmp_path / "presets.json"
    state = {"device": "cuda", "out": "musik/out", "profile": "clean", "notes": "more",
             "confidence": 0.35, "separation": None, "drums": "dense", "dynamics": "wide"}
    assert web.preset_save("saal", state, f).startswith("preset 'saal' saved to")
    assert web.preset_names(f) == ["saal"]                # names only, the startup marker is never one to pick
    assert web.preset_values("saal", f) == ("cuda", "clean", "more", 0.35, "profile default", "dense",
                                            "musik/out", "wide")
    assert web.preset_values("nope", f) is None           # a name that is not saved fills nothing
    assert json.loads(f.read_text())["saal"] == state     # same shape the window reads: both share this file


def test_a_preset_from_an_older_version_keeps_the_page_defaults(tmp_path):
    f = tmp_path / "presets.json"                         # saved before device, out and drum detail existed
    f.write_text('{"alt": {"profile": "noisy"}}')
    assert web.preset_values("alt", f) == ("auto", "noisy", "profile default", None, "profile default",
                                           "normal", "dettato_out", "normal")


def test_the_startup_preset_fills_the_fields_on_every_page_load(tmp_path):
    f = tmp_path / "presets.json"
    web.preset_save("saal", {"profile": "clean", "drums": "dense", "out": "z", "dynamics": "wide+"}, f)
    assert web.startup_preset(f) is None and web.startup_values(f) == (None, None)   # nothing marked yet
    assert web.startup_mark("saal", f).startswith("preset 'saal' fills")
    name, values = web.startup_values(f)
    assert name == "saal" and values[1] == "clean" and values[5] == "dense" and values[6] == "z" \
        and values[7] == "wide+"
    assert web.startup_clear(f).startswith("the next page load")
    assert web.startup_preset(f) is None
    assert "saal" in json.loads(f.read_text())            # unticking forgets the mark, never the preset


def test_a_startup_marker_never_survives_its_preset(tmp_path):
    f = tmp_path / "p.json"
    web.preset_save("x", {"profile": "normal"}, f)
    web.startup_mark("x", f)
    msg, was = web.preset_delete("x", f)
    assert was and "startup mark" in msg
    assert json.loads(f.read_text()) == {}
    assert web.preset_delete("x", f) == ("preset 'x' is not saved", False)
    web.preset_save("y", {}, f)
    web.startup_mark("y", f)
    all_ = json.loads(f.read_text())                      # deleted straight in the file, as a person might do
    del all_["y"]
    web._write_presets(all_, f)
    assert web.startup_preset(f) is None                  # reading drops the stale marker from the file too
    assert json.loads(f.read_text()) == {}


def test_an_unsaved_name_is_never_marked(tmp_path):
    f = tmp_path / "p.json"
    assert web.startup_mark("ghost", f).endswith("nothing marked")
    assert not f.exists()                                 # refusing writes nothing at all


def test_the_shared_presets_file_sits_where_the_window_reads_it(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    expected = tmp_path if not sys.platform == "darwin" else tmp_path / "Library" / "Application Support"
    assert web.presets_path() == expected / "dettato" / "presets.json"


def test_a_new_song_lands_in_the_player_at_its_start(tmp_path):
    """ein neu gewaehlter Song beginnt bei Sekunde 0 - der gemerkte Abspielkopf des Players geht zurueck"""
    one, two = tmp_path / "one.mp3", tmp_path / "two.mp3"
    one.write_bytes(b"x")
    two.write_bytes(b"x")
    update = web.player_update([str(one), str(two)])
    assert update["__type__"] == "update" and update["value"] == str(two)
    assert update["playback_position"] == 0
    empty = web.player_update(None)
    assert empty["value"] is None and empty["playback_position"] == 0


def test_the_player_names_the_song_it_holds(tmp_path):
    """der Player zeigt den Titel des Liedes, das er gerade hat - der Dateiname ohne Endung"""
    song = tmp_path / "Eine Runde Ton.mp3"
    song.write_bytes(b"x")
    assert web.song_title([str(song)]) == "Eine Runde Ton"
    assert web.song_title([]) == web.PREVIEW              # nothing picked: the standing label
    assert web.song_title([str(tmp_path / "gone.mp3")]) == web.PREVIEW
    assert web.player_update([str(song)])["label"] == "Eine Runde Ton"


def test_dash_web_routes_to_the_server(monkeypatch):
    seen = {}

    def fake_serve(host, port, share, root):
        seen.update(host=host, port=port, share=share, root=root)

    monkeypatch.setattr(web, "serve", fake_serve)
    assert cli.main(["--web", "--host", "0.0.0.0", "--port", "7999", "--share", "--root", "/srv/Music"]) == 0
    assert seen == {"host": "0.0.0.0", "port": 7999, "share": True, "root": "/srv/Music"}
