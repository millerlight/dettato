import sys
import types

import pytest

from dettato import audio, cli, pipeline


def test_dettato_without_files_opens_the_window(monkeypatch):
    opened = []
    monkeypatch.setitem(sys.modules, "dettato.gui", types.SimpleNamespace(main=lambda: opened.append(1)))
    cli.main([])
    assert opened == [1]


def test_the_window_can_also_be_asked_for_explicitly(monkeypatch):
    opened = []
    monkeypatch.setitem(sys.modules, "dettato.gui", types.SimpleNamespace(main=lambda: opened.append(1)))
    cli.main(["--gui"])
    assert opened == [1]


def test_a_missing_input_stops_the_run_before_the_models_load(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.Dettato, "from_pretrained", classmethod(lambda cls, device=None, tuning=None: pytest.fail("the models were loaded")))
    there = tmp_path / "there.wav"
    there.write_bytes(b"")
    with pytest.raises(SystemExit) as e:
        cli.main([str(there), str(tmp_path / "nope.mp3"), "-o", str(tmp_path / "out")])
    assert "no such file or folder" in str(e.value.code) and "nope.mp3" in str(e.value.code)
    assert "there.wav" not in str(e.value.code)


def test_a_file_that_cannot_be_read_is_reported_with_the_reason(tmp_path, monkeypatch, capsys):
    class Model:                                        # stands in for the four models: only reads the file
        device = "cpu"

        def transcribe(self, path):
            return audio.load(path)

    monkeypatch.setattr(pipeline.Dettato, "from_pretrained", classmethod(lambda cls, device=None, tuning=None: Model()))
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    bad = tmp_path / "a.m4a"
    bad.write_text("not audio")
    with pytest.raises(SystemExit) as e:
        cli.main([str(bad), "-o", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert e.value.code == 1
    assert f"FAILED {bad}: " in out and "ffmpeg is not installed" in out and "AudioError(" not in out


def test_the_fine_tuning_flags_are_passed_on_as_thresholds(tmp_path, monkeypatch, capsys):
    seen = {}

    class Model:                                        # stands in for the four models
        device = "cpu"

        def thresholds(self):
            return {"on_th": 0.35, "v2_th": 0.4, "keep_th": 0.5, "insert_th": 0.6, "tau": 0.06, "tau2": 0.24}

        def transcribe(self, path):
            raise RuntimeError("not reached")

    def load(cls, device=None, tuning=None):
        seen["tuning"] = tuning
        return Model()

    monkeypatch.setattr(pipeline.Dettato, "from_pretrained", classmethod(load))
    song = tmp_path / "a.wav"
    song.write_bytes(b"")
    with pytest.raises(SystemExit) as e:
        cli.main([str(song), "-o", str(tmp_path / "out"), "--profile", "clean", "--min-confidence", "0.35",
                  "--stem-separation", "high"])
    assert e.value.code == 1
    assert seen["tuning"] == {"keep_th": 0.5, "v2_th": 0.4, "on_th": 0.35, "separation": 0.6}
    assert "thresholds: on_th=0.35 v2_th=0.4 keep_th=0.5 tau=0.06 tau2=0.24" in capsys.readouterr().out
