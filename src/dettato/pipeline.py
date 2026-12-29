"""The whole system: audio file -> instrument-named MIDI tracks + a drum track.

    tuning (estimated first; the audio is resampled onto A440 when it sits clearly off it)
      -> transcriber (notes, two voices per key). ONE network pass over the audio feeds both stages below: every window's output
         is averaged for the repairer, and every other window's for the grouper's features
      -> evidence repairer (drops wrong notes, fixes onsets / ends, inserts missed notes, reading the transcriber's own evidence)
      -> grouper (assigns every note to an instrument track and names the track)
    drum model (drum-kit and orchestral percussion hits; only for sources recorded at >= 40 kHz)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import audio as A
from . import tempo as TEMPO
from . import tuning as TUNE
from .evidence.features import MAX_S_1PASS
from .grouper import retune

MIN_END_S = 0.03            # every pitched note lasts at least 30 ms before grouping
HOST_BUF_AFTER_S = MAX_S_1PASS   # above this length the transcriber's tap buffers (3 float16 arrays of T x 88 x 368, ~10 MB per
                                 # second of audio: 2.4 GB at 250 s, 3.5 GB at 6 min) live in host memory instead of on the GPU.
                                 # Windows are added on the device in a ~50 MB sliding region and every frame is copied out once
                                 # it is final, so GPU memory stays bounded (a 6-minute song fits the 8 GB card), the cost is
                                 # a few GB of host RAM and one device-to-host copy, and there is still only one network pass.


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Track:
    name: str               # instrument name ("Acoustic Grand Piano", ..., "Drums")
    program: int            # General MIDI program 0-127 (ignored for drums)
    notes: np.ndarray       # (N, 4): onset s, offset s, MIDI pitch, velocity 1-127
    is_drum: bool = False


@dataclass
class Transcription:
    source: str
    seconds: float
    tracks: list[Track]
    info: dict = field(default_factory=dict)
    bpm: float = TEMPO.DEFAULT_BPM                    # the tempo the MIDI declares (see tempo.py: the name, the flag, or this)
    time_signature: tuple[int, int] = TEMPO.DEFAULT_SIG

    def to_midi(self):
        """-> pretty_midi.PrettyMIDI (the declared tempo and meter, times in seconds).

        The note times are the seconds they were transcribed at: declaring a tempo only says where that tempo's beats
        fall, so the same notes fill the right number of bars in a DAW instead of the wrong one."""
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(initial_tempo=self.bpm)
        pm.time_signature_changes = [pretty_midi.TimeSignature(self.time_signature[0], self.time_signature[1], 0.0)]
        for t in self.tracks:
            ins = pretty_midi.Instrument(program=0 if t.is_drum else int(t.program), is_drum=t.is_drum, name=t.name)
            for on, off, pitch, vel in t.notes:
                ins.notes.append(pretty_midi.Note(velocity=int(vel), pitch=int(pitch), start=float(on), end=float(off)))
            pm.instruments.append(ins)
        return pm

    def save_midi(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.to_midi().write(path)
        extend_midi_length(path, self.seconds)

    def summary(self) -> dict:
        return {"source": self.source, "seconds": round(self.seconds, 2), **self.info,
                "tracks": [{"name": t.name, "program": None if t.is_drum else int(t.program), "is_drum": t.is_drum,
                            "notes": int(len(t.notes))} for t in self.tracks]}


def extend_midi_length(path: str, seconds: float) -> None:
    """Give every track the length of the source: cut it at the end, close what still sounds there, pad it to it.

    A standard MIDI file has no length field: a DAW ends an imported MIDI item at the last event on its track, and
    pretty_midi ends every track at its last note off, so the item is cut off there; and the models sometimes let the
    last few notes ring a moment past the audio. So this pass, run over every written file, works on the tick the
    source ends at (``seconds`` at the declared tempo - the spot the End marker shows):
    (1) every event that starts behind it falls away (a note starting after the source has no sound to keep),
    (2) every note still sounding there gets its note off exactly on the boundary tick,
    (3) every track with notes that now ends short of it is extended by one zero length note with velocity 1
    (nothing to hear, but every player and DAW counts it as the end of the track) and the conductor track gets a
    marker named End there instead. Analysis and the JSON summary keep the notes as they were found; only the
    written MIDI is cut. Running this over a file a second time changes nothing."""
    import mido

    f = mido.MidiFile(path)
    if not seconds or not f.tracks:                       # 0 is false: a zero length source stays as it is
        return
    tempo = next((m.tempo for m in f.tracks[0] if m.type == "set_tempo"), 500_000)   # the set_tempo this file declares
    end = int(round(seconds * f.ticks_per_beat * 1e6 / tempo))
    for ti, t in enumerate(f.tracks):
        t.pop()                                          # the end_of_track; out of the way so the last real event adds up
        kept, open_notes, pos = [], {}, 0
        for m in t:
            pos += m.time                                # its absolute tick
            if m.type == "note_on" and m.velocity:       # a note starts
                if pos <= end:                           # inside the item (or exactly on its last tick): keep
                    open_notes[(m.channel, m.note)] = None
                    kept.append((pos, m))
            elif m.type in ("note_on", "note_off"):      # a note ends (a velocity 0 note_on counts as an off too)
                key = (m.channel, m.note)
                if pos <= end or key in open_notes:      # past the boundary it moves onto it, only if a note is open
                    kept.append((min(pos, end), mido.Message(m.type, note=m.note, channel=m.channel, velocity=m.velocity)))
                    open_notes.pop(key, None)
            elif pos <= end:                             # tempo, meter, programs, pedal: only what lies inside the item
                kept.append((pos, m))
        tail = [(end, mido.Message("note_off", note=n, channel=c, velocity=0)) for c, n in open_notes]
        last = max([p for p, _ in kept] + [p for p, _ in tail], default=0)
        if end > last:                                   # the track is short of the boundary: put its end there
            on = next((m for _, m in reversed(kept + tail) if m.type == "note_on" and m.velocity), None)
            if on is not None:                           # a track with notes gets the final note
                tail.append((end, mido.Message("note_on", note=on.note, channel=on.channel, velocity=1)))
                tail.append((end, mido.Message("note_on", note=on.note, channel=on.channel, velocity=0)))
            elif ti == 0:                                # the conductor track gets the marker instead
                tail.append((end, mido.MetaMessage("marker", text="End")))
        t.clear()
        prev = 0
        for p, m in kept + tail:
            m.time = p - prev
            t.append(m)
            prev = p
        t.append(mido.MetaMessage("end_of_track", time=0))
    f.save(path)


class Dettato:
    """All four models, loaded once.

    >>> model = Dettato.from_pretrained()          # downloads the weights from the Hugging Face Hub on first use
    >>> result = model.transcribe("song.mp3")
    >>> result.save_midi("song.mid")

    Thresholds can be retuned without touching the weights (see ``tuning.py`` / ``dettato --help``):

    >>> model = Dettato.from_pretrained(tuning=TUNE.resolve(profile="clean", min_confidence=0.3))
    """

    def __init__(self, transcriber, repairer, grouper, drums, device):
        self.transcriber, self.repairer, self.grouper, self.drums = transcriber, repairer, grouper, drums
        self.device = device
        self.tuning = {}                            # the overrides this model was built with, if any

    @classmethod
    def from_pretrained(cls, device: str | None = None, tuning: dict | None = None):
        """``tuning``: internal thresholds to replace (names in ``tuning.TH``, built by ``tuning.resolve``).
        Every stage picks what it reads out of it; an unknown name stops the run instead of being ignored."""
        from .drums import DrumTranscriber
        from .evidence import EvidenceRepairer
        from .grouper import Grouper
        from .transcriber import Transcriber

        tuning = dict(tuning or {})
        unknown = sorted(set(tuning) - set(TUNE.TH))
        if unknown:
            raise ValueError("unknown tuning parameter(s): " + ", ".join(unknown) + " (known: " + ", ".join(TUNE.TH) + ")")
        device = device or default_device()
        model = cls(Transcriber.from_pretrained(device, tuning), EvidenceRepairer.from_pretrained(device, tuning),
                    Grouper.from_pretrained(device, tuning), DrumTranscriber.from_pretrained(device, tuning), device)
        model.tuning = tuning
        return model

    def thresholds(self) -> dict:
        """The thresholds this model actually runs with (the shipped ones unless ``tuning`` replaced them)."""
        t, r, g = self.transcriber, self.repairer, self.grouper
        return {"on_th": t.th["on_th"], "v2_th": t.th.get("v2_th"), "keep_th": r.keep_th, "insert_th": r.insert_th,
                "tau": g.params["tau"], "tau2": g.params["tau2"], "drum_kit": self.drums.th_kit,
                "min_gap_frames": self.drums.gap, "drum_vel_gain": self.drums.vel_gain}

    @torch.no_grad()
    def pitched(self, x, batch: int = 2, stage=None):
        """The pitched part of the pipeline on 16 kHz mono audio x: tuning -> one transcriber pass -> evidence repairer -> grouper.
        -> (repaired notes, transcriber notes, repairer info, tracks, grouper info), all times on x's axis.

        ``stage``: optional callback named per stage - the window paints its bar from it and raises there to stop a long
        song early; nothing about the result changes."""
        delta, strength, shift, r = retune.ratio(x)
        y = retune.resample(x, r) if shift else x
        host = len(y) > HOST_BUF_AFTER_S * 16000 and str(self.device).startswith("cuda")
        # every 2 s: all windows (the repairer: maps + hidden); every 4 s: the windows the grouper reads (maps + hidden + stem)
        if stage:
            stage("transcriber")
        maps, bufs, (smaps, sbufs) = self.transcriber.run(
            y, hop_frac=0.25, batch=batch, taps=("hidden",), sub_hop_frac=0.5, sub_taps=("hidden", "stem"),
            buf_device="cpu" if host else None)
        if stage:
            stage("repairer")
        rep, res, rinfo = self.repairer.from_run(self.transcriber, maps, bufs.pop("hidden"))   # notes on y's time axis
        del maps, bufs
        notes = np.stack([rep["onset"], np.maximum(rep["offset"], rep["onset"] + MIN_END_S), rep["pitch"].astype(np.float64)], 1)
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()
        if stage:
            stage("grouper")
        groups, ginfo = self.grouper.group(y, notes, self.transcriber, tuning=(delta, strength, shift, r), run=(smaps, sbufs))
        if r != 1.0:                                    # the groups come back on x's axis already; so do these two
            rep, res = ({**d, "onset": d["onset"] * r, "offset": d["offset"] * r} for d in (rep, res))
        return rep, res, rinfo, groups, ginfo

    @torch.no_grad()
    def transcribe(self, source, rate: int | None = None, stage=None, bpm: float | None = None,
                   time_sig=None) -> Transcription:
        """source: a path to an audio file, or a mono float32 array with its sample ``rate``.

        ``stage``: optional callback named per stage (see ``pitched``).
        ``bpm`` / ``time_sig`` (e.g. ``(6, 8)``): the tempo and meter to write into the MIDI. Left out, they are read
        out of the song's name when it says them (``song_168_4-4.wav``) and are the shipped 120 BPM 4/4 otherwise.
        The notes do not move: only the beat grid a DAW draws over them does (see ``tempo.py``)."""
        from .drums import MIN_SOURCE_RATE

        if isinstance(source, (str, os.PathLike)):
            name, a = str(source), A.load(str(source))
        else:
            if rate is None:
                raise ValueError("pass the sample rate with an array")
            name, a = "<array>", A.Audio(np.asarray(source, np.float32), int(rate))
        bpm, sig, tinfo = TEMPO.resolve(name, bpm, time_sig)   # before the models run: a wrong value costs nothing
        x = a.at(16000)
        _, _, rinfo, groups, ginfo = self.pitched(x, stage=stage)
        tracks = [Track(g["instrument"].replace("_", " "), int(g["program"]), np.asarray(g["notes"], np.float64)) for g in groups]
        info = {"notes": {"transcribed": rinfo["transcribed"], "dropped": rinfo["dropped"], "inserted": rinfo["inserted"],
                          "grouped": int(sum(len(t.notes) for t in tracks))},
                "tuning_cents": ginfo.get("tuning_cents"), **tinfo, "thresholds": self.thresholds()}
        if a.rate >= MIN_SOURCE_RATE:
            if stage:
                stage("drums")
            hits = self.drums.transcribe(a.at(44100))
            if hits:
                d = np.array([[h["onset"], h["offset"], h["pitch"], max(1, min(127, int(round(h["velocity"] * 127))))] for h in hits],
                             np.float64)
                tracks.append(Track("Drums", 0, d, is_drum=True))
            info["drums"] = {"hits": len(hits), **getattr(self.drums, "last_info", {})}
        else:
            info["drums"] = f"skipped: source recorded at {a.rate} Hz (the drum model needs >= {MIN_SOURCE_RATE} Hz)"
        return Transcription(name, a.seconds, tracks, info, bpm, sig)


_DEFAULT: dict = {}


def warm(device: str | None = None) -> str:
    """Opens the device before anything else has touched the process and returns the device that will be used.

    The window has to call this before Qt exists: with a ROCm torch and a ``PYTORCH_HIP_ALLOC_CONF`` /
    ``PYTORCH_CUDA_ALLOC_CONF`` in the environment, a Qt event loop built first makes torch's own allocator config parse
    fail ("garbage_collect_threshold is invalid") and no device can be opened any more. Warming torch first keeps the GPU
    reachable, and a machine without one just answers ``cpu``."""
    device = device or default_device()
    try:
        torch.zeros(1, device=device)
    except Exception:  # noqa: BLE001 - the caller shows the answer as the device, the load reports real failures
        return "cpu"
    return device


def write(result: Transcription, out_dir, name: str | None = None) -> tuple[Path, Path]:
    """MIDI + the JSON summary side by side in ``out_dir`` (``name`` may hold subfolders, as the command line keeps the
    folder structure), numbered when a file of that name is already there - nothing is ever overwritten. Used by the
    command line and by the window."""
    out_dir, name = Path(out_dir), name or Path(result.source).stem
    midi = out_dir / f"{name}.mid"
    if midi.exists():
        stem = midi.stem              # ``name`` may hold subfolders, the stem of the file does not
        tagged = [p.name[len(stem) + 1:].split(")")[0] for p in midi.parent.glob(f"{stem}([0-9]*).mid")]
        existing = [int(n) for n in tagged if n.isdigit()]
        midi = midi.parent / f"{stem}({max(existing, default=0) + 1}).mid"
    midi.parent.mkdir(parents=True, exist_ok=True)
    result.save_midi(str(midi))
    js = midi.with_suffix(".json")
    if not js.exists():                                 # an analysis of this song already there is left alone
        with open(js, "w") as fh:
            json.dump(result.summary(), fh, indent=1)
    return midi, js


def transcribe(source, rate: int | None = None, device: str | None = None, bpm: float | None = None,
               time_sig=None) -> Transcription:
    """One-call API: loads the models once per device and transcribes ``source`` (path or array + rate).

    ``bpm`` / ``time_sig``: see ``Dettato.transcribe``."""
    device = device or default_device()
    if device not in _DEFAULT:
        _DEFAULT[device] = Dettato.from_pretrained(device)
    return _DEFAULT[device].transcribe(source, rate, bpm=bpm, time_sig=time_sig)
