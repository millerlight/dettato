"""The web worker and the --web route: plain python, no Gradio, no weights, no network."""
import os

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
    status, midis, jss = web.transcribe_batch(folder=str(songs), out_dir=str(tmp_path / "out"),
                                              progress=lambda done, total, name: seen.append(name))
    assert status.startswith("3 song(s) on cpu") and status.endswith("models stay loaded")
    assert "2 written, 1 failed" in status and "2/3" in status   # the bad file counts, the queue goes on
    out = str(tmp_path / "out")
    assert sorted(os.path.relpath(p, out) for p in midis) == [os.path.join("band", "live", "two.mid"), "one.mid"]
    assert len(jss) == 2 and seen[:3] == ["badthree", "one", "band/live/two"] and seen[-1] == "done"


def test_picked_files_and_a_folder_run_in_one_stack(tmp_path):
    picked = tmp_path / "picked.wav"
    picked.write_bytes(b"RIFF")
    songs = tmp_path / "songs"
    songs.mkdir()
    (songs / "second.wav").write_bytes(b"RIFF")
    status, midis, jss = web.transcribe_batch([str(picked), {"path": str(picked)}, str(picked)],
                                              mic={"path": str(picked)}, folder=str(songs),
                                              out_dir=str(tmp_path / "out"))
    assert status.startswith("5 song(s) on cpu") and len(midis) == len(jss) == 5   # duplicates included
    names = sorted(os.path.basename(p) for p in midis)
    assert names == ["picked(1).mid", "picked(2).mid", "picked(3).mid", "picked.mid", "second.mid"]  # nothing overwritten


def test_an_empty_queue_names_what_is_missing(tmp_path):
    assert web.transcribe_batch(out_dir=str(tmp_path / "out"))[0].startswith("Pick one or more")
    status, midis, jss = web.transcribe_batch(folder=str(tmp_path / "nowhere"))
    assert status.startswith("FAILED no such folder") and not midis and not jss


def test_dash_web_routes_to_the_server(monkeypatch):
    seen = {}

    def fake_serve(host, port, share):
        seen.update(host=host, port=port, share=share)

    monkeypatch.setattr(web, "serve", fake_serve)
    assert cli.main(["--web", "--host", "0.0.0.0", "--port", "7999", "--share"]) == 0
    assert seen == {"host": "0.0.0.0", "port": 7999, "share": True}
