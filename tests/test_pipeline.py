import mido
import pretty_midi
import numpy as np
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


_NOTES = np.array([[0.0, 0.2, 60, 90], [1.0, 1.2, 64, 80], [5.5, 5.7, 40, 100]])   # onset, offset, pitch, velocity


def _four_bars_at_168(tmp_path):
    """A chorus-like stretch: 5.714 s of notes, declared as 168 BPM 4/4 (measured once on a real recording)."""
    t = pipeline.Transcription("beneath-the-line_168_4-4_chorus.mp3", 5.714285714285714,
                               [pipeline.Track("Guitar", 25, _NOTES)], bpm=168.0, time_signature=(4, 4))
    t.save_midi(str(tmp_path / "a.mid"))
    return mido.MidiFile(str(tmp_path / "a.mid"))


def test_a_declared_tempo_shows_the_notes_in_the_right_number_of_bars(tmp_path):
    f = _four_bars_at_168(tmp_path)
    metas = [m for m in f.tracks[0] if m.type in ("set_tempo", "time_signature")]
    assert next(m.tempo for m in metas if m.type == "set_tempo") == 357142     # 1e6 * 60 / 168, as mido reads it
    sig = next(m for m in metas if m.type == "time_signature")                 # mido decodes the byte itself: 4/4, not 4/2
    assert (sig.numerator, sig.denominator) == (4, 4)
    assert abs(f.length - 5.7143) < 1e-3                                       # 4 bars of 168 BPM, not 3 of 120


def test_the_ghost_note_ends_the_track_at_the_source_without_adding_a_note(tmp_path):
    f = _four_bars_at_168(tmp_path)
    assert sum(m.time for m in f.tracks[1]) == 3520                            # 4 bars * 4 beats * 220 tpb
    pm = pretty_midi.PrettyMIDI(str(tmp_path / "a.mid"))
    assert len(pm.instruments[0].notes) == len(_NOTES)                         # the zero length note is not one


def test_a_declared_meter_arrives_as_written(tmp_path):
    t = pipeline.Transcription("x.wav", 3.0, [pipeline.Track("Drums", 0, _NOTES, True)], bpm=100.0, time_signature=(6, 8))
    t.save_midi(str(tmp_path / "b.mid"))
    sig = [m for m in mido.MidiFile(str(tmp_path / "b.mid")).tracks[0] if m.type == "time_signature"][0]
    assert (sig.numerator, sig.denominator) == (6, 8)


def test_extend_midi_length_a_second_time_changes_nothing(tmp_path):
    _four_bars_at_168(tmp_path)
    before = (tmp_path / "a.mid").read_bytes()
    pipeline.extend_midi_length(str(tmp_path / "a.mid"), 5.714285714285714)
    assert (tmp_path / "a.mid").read_bytes() == before


def test_notes_past_the_end_are_cut_with_their_off_on_the_bar(tmp_path):
    """The far-away bridge as written: 12.8 s = exactly 8 bars at 150 BPM 4/4 (bar end = tick 7040 at 220 tpb),
    bass and guitar ended 6 ticks past it, the drums ended exactly on it - now every track is cut to the bar."""
    low = np.array([[0.2, 0.4, 40, 90],          # inside the item, untouched
                    [12.5, 12.81, 48, 80],       # sounds past the boundary -> its off lands on it
                    [12.81, 12.9, 50, 70]])      # starts behind it -> falls away completely
    high = np.array([[12.4, 12.85, 9, 100]])     # a drum hit past the boundary -> cut the very same way
    t = pipeline.Transcription("far-away_150_4-4_bridge.mp3", 12.8,
                               [pipeline.Track("Electric Bass", 33, low),
                                pipeline.Track("Drums", 0, high, is_drum=True)], bpm=150.0, time_signature=(4, 4))
    t.save_midi(str(tmp_path / "bridge.mid"))
    f = mido.MidiFile(str(tmp_path / "bridge.mid"))
    for track in f.tracks:
        pos = sum(m.time for m in track)
        assert pos <= 7040                                        # nothing anywhere reaches past the bar
    assert sum(m.time for m in f.tracks[1]) == 7040               # both tracks end exactly on the bar
    assert sum(m.time for m in f.tracks[2]) == 7040
    offs = [sum(m.time for m in f.tracks[1][:i + 1]) for i, m in enumerate(f.tracks[1])
            if m.type == "note_off" or (m.type == "note_on" and not m.velocity)]
    assert offs[-1] == 7040                                       # the cut note got its off on the boundary tick
    pm = pretty_midi.PrettyMIDI(str(tmp_path / "bridge.mid"))
    assert [(n.pitch, round(n.end, 3)) for n in pm.instruments[0].notes] == [(40, 0.4), (48, 12.8)]
    assert round(pm.instruments[1].notes[0].end, 3) == 12.8        # the drum note was shortened to the bar as well
    assert pm.instruments[0].notes[0].start == 0.2                # and inside the item nothing moved
