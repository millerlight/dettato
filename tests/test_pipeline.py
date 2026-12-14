import torch

from dettato import pipeline


def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    for cuda, mps, want in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        assert pipeline.default_device() == want


class _FakeResult:
    """Only what pipeline.write() touches - no model, no weights."""

    def __init__(self, source):
        self.source, self.seconds, self.info = source, 1.0, {}

    def save_midi(self, path):
        open(path, "wb").write(b"MThd")

    def summary(self):
        return {"source": self.source}


def test_write_numbers_every_song_of_the_same_name(tmp_path):
    for want in ("song.mid", "song(1).mid", "song(2).mid", "song(3).mid"):
        midi, js = pipeline.write(_FakeResult("song.wav"), tmp_path)
        assert midi.name == want and js.name == want.replace(".mid", ".json")


def test_write_numbers_inside_a_kept_subfolder(tmp_path):
    for want in ("two.mid", "two(1).mid", "two(2).mid"):
        midi, _ = pipeline.write(_FakeResult("two.wav"), tmp_path, name="band/live/two")
        assert midi == tmp_path / "band" / "live" / want
