"""The tempo and the meter a dettato MIDI declares: out of the song's own name when it says them,
from ``--bpm`` / ``--time-sig`` when those are given, otherwise the 120 BPM 4/4 dettato has always written.

A MIDI file's tempo map cannot move a single note - it only says where its beats and bar lines fall. So a wrong tempo
shows the right notes in the wrong number of bars (4 bars of a 168 BPM chorus show as 3 bars at 120), and a wrong
meter puts every note on the wrong beat (pretty_midi's 4/4 reaches a DAW as 4/16, which draws the bar lines four
times too fast). Names people write for recordings usually carry both - ``beneath-the-line_168_4-4_chorus.mp3`` -
so they are read here; an explicit option wins over the name, and the name over the shipped default.

    >>> guess("beneath-the-line_168_4-4_chorus.mp3")        # (168.0, (4, 4))
    >>> parse_time_sig("6/8")                               # (6, 8)
    >>> resolve("waltz_3-4.mid")[0:2]                       # (120.0, (3, 4))
"""
from __future__ import annotations

import os
import re

BPM_FLOOR, BPM_CEIL = 20.0, 300.0             # a plausible song tempo: a number outside this is not a tempo
SIG_MAX, SIG_DEN = 16, (1, 2, 4, 8, 16)       # what a MIDI time signature can hold (the denominator is a power of 2)
DEFAULT_BPM, DEFAULT_SIG = 120.0, (4, 4)      # what dettato writes when nothing says otherwise

# a number next to the word "bpm" (130bpm, bpm-90); (?![a-z]) keeps "bpmm" from counting, while "130bpm_take2" still does
_BPM_WORD = re.compile(r"(?i)(?<!\d)(\d{2,3}(?:\.\d)?)\s*-?\s*bpms?(?![a-z])|\bbpm[\s_-]*(\d{2,3}(?:\.\d)?)(?!\d)")
_BPM_BARE = re.compile(r"(?:^|[_\-\s+])(\d{2,3}(?:\.\d)?)(?=[_\-\s+]|$)")
# a meter is a pair of plain numbers between / - _ : - never zero-padded, never part of a longer number,
# which is what keeps a date (2024-04-16) a date and a drum machine (take_808) a drum machine
_SIG = re.compile(r"(?<!\d)([1-9]\d?)\s*[/\-_:]\s*([1-9]\d?)(?!\d)")


def _clean(num, den):
    """-> (num, den) when a MIDI can hold it, else None."""
    num, den = int(num), int(den)
    return (num, den) if 1 <= num <= SIG_MAX and den in SIG_DEN else None


def parse_time_sig(text) -> tuple[int, int] | None:
    """A meter someone typed - ``4/4``, ``6-8``, ``12_8``, ``3:4`` - as (numerator, denominator); None when it is not one."""
    if not text:
        return None
    m = re.fullmatch(r"\s*([1-9]\d?)\s*[/\-_:]\s*([1-9]\d?)\s*", str(text))
    return _clean(m[1], m[2]) if m else None


def guess(name) -> tuple[float | None, tuple[int, int] | None]:
    """What a song's file/track name says about its tempo and meter -> (bpm or None, (num, den) or None).

    Only unambiguous patterns: a number with ``bpm`` next to it, else a whole 2-3 digit field between separators that
    is a plausible tempo; a meter pair as described on ``_SIG``. A name that says nothing gives (None, None).

    >>> guess("beneath-the-line_168_4-4_chorus.mp3")    # (168.0, (4, 4))
    >>> guess("song_2024-04-16_mix")                    # (None, None)
    """
    stem = os.path.splitext(os.path.basename(str(name)))[0]
    bpm = None
    m = _BPM_WORD.search(stem)
    if m:
        bpm = float(m[1] or m[2])
    else:
        for c in _BPM_BARE.finditer(stem):
            if BPM_FLOOR <= float(c[1]) <= BPM_CEIL:
                bpm = float(c[1])
                break
    sig = None
    for c in _SIG.finditer(stem):
        if (found := _clean(c[1], c[2])) is not None:
            sig = found
            break
    return bpm, sig


def resolve(name, bpm=None, time_sig=None) -> tuple[float, tuple[int, int], dict]:
    """The tempo and meter this song's MIDI should declare -> (bpm, (num, den), info).

    An option the caller gave wins over the name, the name over the shipped default. ``info`` is what the summary and
    the command line show, and says where each of the two values came from. A tempo or meter outside what a MIDI can
    hold stops the run instead of writing a grid no reader can show.

    >>> resolve("waltz_3-4.mid")                    # (120.0, (3, 4), {"bpm": 120.0, "bpm_from": "default", ...})
    >>> resolve("anything.wav", bpm=90)[0]          # 90.0
    """
    guess_bpm, guess_sig = guess(name)
    if bpm is not None:
        bpm, bpm_from = float(bpm), "option"
    elif guess_bpm is not None:
        bpm, bpm_from = guess_bpm, "file name"
    else:
        bpm, bpm_from = DEFAULT_BPM, "default"
    if not BPM_FLOOR <= bpm <= BPM_CEIL:
        raise ValueError(f"bpm must be between {BPM_FLOOR:g} and {BPM_CEIL:g}, got {bpm:g}")
    if time_sig is not None:
        if (sig := _clean(*time_sig)) is None:
            raise ValueError(f"not a time signature: {tuple(time_sig)} (meter must be 1-{SIG_MAX} over 1, 2, 4, 8 or 16)")
        sig, sig_from = sig, "option"
    elif guess_sig is not None:
        sig, sig_from = guess_sig, "file name"
    else:
        sig, sig_from = DEFAULT_SIG, "default"
    return bpm, sig, {"bpm": bpm, "bpm_from": bpm_from,
                      "time_signature": f"{sig[0]}/{sig[1]}", "time_signature_from": sig_from}
