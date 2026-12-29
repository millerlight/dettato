"""The fine-tuning knobs, without loading any weights."""
import pytest

from dettato import pipeline, tuning as T
from dettato.evidence.repair import conf_vel
from dettato.grouper.core import decode_overrides

GROUPER_CFG = {"decode": {"tau": 0.1, "tau2": 0.4, "lam": 0.5}}


def test_normal_profile_changes_nothing():
    assert T.resolve("normal") == {}
    assert T.resolve() == {}


def test_a_profile_sets_several_thresholds_at_once():
    assert T.resolve("clean") == {"keep_th": 0.5, "v2_th": 0.4}
    assert T.resolve("catch") == {"keep_th": 0.3, "insert_th": 0.5}
    assert T.resolve("noisy") == {"on_th": 0.35, "keep_th": 0.5, "v2_th": 0.4}


def test_a_fine_knob_wins_over_the_profile():
    assert T.resolve(profile="clean", notes="more", min_confidence=0.3) == {"keep_th": 0.3, "v2_th": 0.4, "on_th": 0.3}


def test_an_impossible_confidence_is_refused():
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            T.resolve(min_confidence=bad)


def test_stem_separation_scales_tau_and_tau2_together():
    assert decode_overrides(GROUPER_CFG, T.resolve(separation="high"))["tau"] == pytest.approx(0.06)
    assert decode_overrides(GROUPER_CFG, T.resolve(separation="high"))["tau2"] == pytest.approx(0.24)
    assert decode_overrides(GROUPER_CFG, T.resolve(separation="low"))["tau"] == pytest.approx(0.15)
    assert decode_overrides(GROUPER_CFG, {}) == GROUPER_CFG["decode"]


def test_a_grouper_threshold_can_be_set_directly():
    assert decode_overrides(GROUPER_CFG, {"lam": 0.2})["lam"] == 0.2


def test_drum_detail_loosens_the_drums_spacing_and_thresholds():
    assert T.resolve(drum_detail="normal") == {}                       # the shipped values stay untouched
    assert T.resolve(drum_detail="dense") == {"min_gap_frames": 2, "drum_kit": 0.45,
                                              "orchestral_drum": 0.45, "timpani": 0.45}
    d = T.resolve(profile="catch", drum_detail="max")                  # profile and drum knob go together
    assert d["min_gap_frames"] == 1 and d["keep_th"] == 0.3
    assert set(T.DRUMS) <= set(T.TH)                                   # the pipeline lets these names through


def test_drum_dynamics_widens_the_track_velocity_range():
    assert T.resolve(drum_dynamics="normal") == {}                     # as the model sang
    assert T.resolve(drum_dynamics="wide") == {"drum_vel_gain": 1.5}
    assert T.resolve(drum_dynamics="maxi") == {"drum_vel_gain": 2.3}   # the widest step the ceiling allows
    both = T.resolve(drum_detail="dense", drum_dynamics="wide+")       # the two drum knobs go together
    assert both["drum_vel_gain"] == 1.9 and both["min_gap_frames"] == 2
    assert "drum_vel_gain" in T.DRUMS and "drum_vel_gain" in T.TH


def test_the_velocity_spread_makes_soft_softer_and_loud_harder():
    import numpy as np
    from dettato.drums.infer import spread
    v = np.array([0.3, 0.5, 0.7, 0.9])                          # mean 0.6 - deliberately not a centered crowd
    s = spread(v, 1.5)
    assert np.allclose(s, [0.15, 0.45, 0.75, 1.05])             # widened around the track's own mean
    assert s[0] < v[0] and s[-1] > v[-1] and abs(s.mean() - v.mean()) < 1e-12   # wider, never just louder
    assert np.array_equal(spread(v, 1.0), v)                    # normal: the exact values
    assert spread(np.array([]), 1.5).size == 0                  # a song without hits stays without hits


def test_the_gap_decides_how_close_two_hits_on_one_drum_may_be():
    import numpy as np
    from dettato.drums.infer import peaks
    prob = np.zeros((10, 1))
    prob[2, 0], prob[4, 0] = 0.9, 0.8
    assert list(peaks(prob, 0.5)[0]) == [2]                            # shipped 60 ms: the roll's second stroke dies
    assert list(peaks(prob, 0.5, gap=1)[0]) == [2, 4]                  # loosened: both strokes survive


def test_other_stages_names_are_left_out_of_the_grouper():
    assert "keep_th" not in decode_overrides(GROUPER_CFG, {"keep_th": 0.9})


def test_an_unknown_tuning_name_stops_the_run_before_any_weight_loads():
    with pytest.raises(ValueError, match="unknown tuning parameter"):
        pipeline.Dettato.from_pretrained("cpu", {"keep_that": 0.5})


def test_the_velocity_anchor_follows_on_th():
    assert conf_vel([0.25], 0.25)[0] == 1                       # at the anchor: the quietest velocity
    assert conf_vel([1.0], 0.25)[0] == 127
    raised = conf_vel([0.5], 0.35)[0]
    assert raised < conf_vel([0.5], 0.25)[0]                    # same note, stricter anchor -> not louder
