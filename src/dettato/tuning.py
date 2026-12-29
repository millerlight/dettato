"""The user-facing fine-tuning knobs -> the internal thresholds the four stages read from their config.json.

Nothing here touches a model or its weights: it only rewrites thresholds in memory, so the same weights
stay downloadable and swappable. The names and their effect are listed in docs/feintuning-parameter.txt.

    >>> from .tuning import resolve
    >>> resolve(profile="clean")                          # {"keep_th": 0.5, "v2_th": 0.4}
    >>> resolve(profile="clean", min_confidence=0.3)      # a fine knob wins over the profile
    >>> Dettato.from_pretrained(device, tuning=resolve(...))
"""
from __future__ import annotations

# master knob: one profile moves several thresholds at once. "normal" = the author's shipped values.
PROFILES = {
    "normal": {},
    "clean": {"keep_th": 0.5, "v2_th": 0.4},                      # fewer notes, only the sure ones
    "catch": {"keep_th": 0.3, "insert_th": 0.5},                  # keep as much as possible
    "noisy": {"on_th": 0.35, "keep_th": 0.5, "v2_th": 0.4},       # live / noisy recordings
}

# fine knob: "how many notes should I gather?" -> the repairer's keep threshold (its default is 0.4)
NOTES = {"less": 0.5, "normal": 0.4, "more": 0.3}

# fine knob: "separate the instruments more strongly or merge them?" -> the grouper's tau and tau2, multiplied
# (shipped values: tau 0.1, tau2 0.4; smaller = finer tracks, larger = more merging)
SEPARATION = {"low": 1.5, "normal": 1.0, "high": 0.6}

# fine knob: "how many single strokes may a drum track keep?" -> the drum stage, which runs outside the repairer.
# shipped: two hits on one drum must be >= 3 frames apart at 50 fps (= 60 ms), hit probability >= 0.5.
# each step down lets closer, softer strokes through - fast passages and snare rolls survive, at more ghost hits
DRUM_DETAIL = {"normal": {},
               "dense": {"min_gap_frames": 2, "drum_kit": 0.45, "orchestral_drum": 0.45, "timpani": 0.45},
               "max": {"min_gap_frames": 1, "drum_kit": 0.4, "orchestral_drum": 0.4, "timpani": 0.4}}

# fine knob: "how wide is the drum track's dynamic range?" -> the spread of the drum model's velocity probability.
# that head reports a probability crowded around the middle-high (measured: most MIDI velocities land in 90..118).
# Around the track's own mean a factor above 1 makes soft hits softer and hard hits harder, the average loudness
# exactly kept (infer.spread); normal changes nothing. maxi x2.3 is the practical end: measured, beyond it a
# growing share of the hardest hits pins at MIDI 127.
DRUM_DYNAMICS = {"normal": {}, "wide": {"drum_vel_gain": 1.5}, "wide+": {"drum_vel_gain": 1.9},
                 "maxi": {"drum_vel_gain": 2.3}}

# every internal name a user may override, by stage (see docs/feintuning-parameter.txt)
TRANSCRIBER = ("on_th", "off_th", "fr_th", "fr_low_frames", "on_nms", "v2_th")
EVIDENCE = ("keep_th", "insert_th")
GROUPER = ("tau", "tau2", "lam", "min_notes", "refine", "alpha", "merge", "absorb", "absorb_frac")
DRUMS = ("drum_kit", "orchestral_drum", "timpani", "router", "min_gap_frames", "drum_vel_gain")
SEPARATION_KEY = "separation"                                    # the multiplier for tau and tau2 together
TH = TRANSCRIBER + EVIDENCE + GROUPER + DRUMS + (SEPARATION_KEY,)

# the standard settings the window and the web page open with (the user's pick). The library, the CLI and the
# profiles themselves keep shipping the author's values - only the two applications start on these knobs.
APP_DEFAULTS = {"device": "auto", "profile": "normal", "notes": "more", "min_confidence": 0.8,
                "separation": "high", "drum_detail": "max", "drum_dynamics": "maxi", "out": "dettato_out"}


def resolve(profile: str | None = None, notes: str | None = None, min_confidence: float | None = None,
            separation: str | None = None, drum_detail: str | None = None, drum_dynamics: str | None = None, **extra) -> dict:
    """The named knobs -> an override dict of internal thresholds. A fine knob wins over the profile that comes before it.

    ``min_confidence`` sets the transcriber's ``on_th``; the repairer's velocity anchor follows it automatically
    (pipeline.py), so the MIDI velocities stay on the same scale.
    ``drum_detail`` loosens the drum stage for fast passages and rolls (DRUM_DETAIL); the pitched stages are untouched.
    ``drum_dynamics`` widens the drum track's dynamic range around its own mean (DRUM_DYNAMICS); the average
    loudness never moves.
    ``extra`` allows the remaining internal names (programmatic use; the CLI does not expose them)."""
    ov = dict(PROFILES[profile]) if profile and profile != "normal" else {}
    if notes is not None:
        ov["keep_th"] = NOTES[notes]
    if min_confidence is not None:
        if not 0.0 < float(min_confidence) < 1.0:
            raise ValueError(f"--min-confidence must be between 0 and 1, got {min_confidence}")
        ov["on_th"] = float(min_confidence)
    if separation is not None:
        ov[SEPARATION_KEY] = SEPARATION[separation]
    if drum_detail is not None:
        ov.update(DRUM_DETAIL[drum_detail])
    if drum_dynamics is not None:
        ov.update(DRUM_DYNAMICS[drum_dynamics])
    for k, v in extra.items():
        if v is None:
            continue
        if k not in TH:
            raise ValueError(f"unknown tuning parameter: {k} (known: {', '.join(TH)})")
        ov[k] = v
    return ov
