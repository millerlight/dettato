import pytest

from dettato import tempo


@pytest.mark.parametrize("name, want", [
    ("beneath-the-line_168_4-4_chorus.mp3", (168.0, (4, 4))),   # a real recording: both said in the name
    ("130bpm_take2", (130.0, None)),
    ("bpm-90_take2", (90.0, None)),
    ("take_140_bpms", (140.0, None)),
    ("waltz_3-4", (None, (3, 4))),
    ("piece_in_12-8", (None, (12, 8))),
    ("demo_v2_120bpm_3-4", (120.0, (3, 4))),                    # "v2" must not pass for a tempo
    ("symphony_2-4_90bpm", (90.0, (2, 4))),
    ("song_2024-04-16_mix", (None, None)),                      # a date is not a tempo and not a meter
    ("take_808_beat", (None, None)),                            # a drum machine is not a tempo
    ("no_bpmm_here", (None, None)),
    ("song", (None, None)),
])
def test_guess_reads_only_what_a_name_really_says(name, want):
    assert tempo.guess(name) == want


@pytest.mark.parametrize("text, want", [
    ("4/4", (4, 4)), (" 6/8 ", (6, 8)), ("3-4", (3, 4)), ("12_8", (12, 8)), ("3:4", (3, 4)),
    ("4/3", None), ("0/4", None), ("4", None), ("", None), (None, None), ("17/4", None), ("4/5", None),
])
def test_parse_time_sig_accepts_only_meters_a_midi_can_hold(text, want):
    assert tempo.parse_time_sig(text) == want


def test_resolve_prefers_the_option_then_the_name_then_the_default():
    bpm, sig, info = tempo.resolve("waltz_3-4.mid")
    assert (bpm, sig) == (120.0, (3, 4))
    assert info == {"bpm": 120.0, "bpm_from": "default", "time_signature": "3/4", "time_signature_from": "file name"}

    bpm, sig, info = tempo.resolve("x.wav", bpm=90, time_sig=(6, 8))
    assert (bpm, sig) == (90.0, (6, 8))
    assert info["bpm_from"] == info["time_signature_from"] == "option"

    assert tempo.resolve("anything.wav")[0:2] == (120.0, (4, 4))          # the tempo dettato always wrote
    assert tempo.resolve("song_168_4-4.wav", bpm=90)[0] == 90.0           # the option wins over the name


def test_resolve_refuses_what_no_midi_can_show():
    with pytest.raises(ValueError):
        tempo.resolve("x.wav", time_sig=(4, 3))
    with pytest.raises(ValueError):
        tempo.resolve("x.wav", bpm=900)
