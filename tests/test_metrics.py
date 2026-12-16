"""Check the ruler before measuring anything with it."""

import numpy as np
import pytest

from mirror.analyze import score_folder, summarize
from mirror.metrics import directed, lr_db, mirror_scores
from mirror.synth import SR, fake_model_output, noise_burst, pan


def test_sign_convention():
    burst = noise_burst()
    assert lr_db(pan(burst, -0.8)) > 0  # source on the left -> left louder -> D > 0
    assert lr_db(pan(burst, +0.8)) < 0
    assert lr_db(pan(burst, 0.0)) == pytest.approx(0, abs=1e-9)


def test_known_level_difference():
    x = noise_burst()
    assert lr_db(np.stack([2 * x, x])) == pytest.approx(20 * np.log10(2))  # 6.02 dB


def test_silence_is_finite():
    assert np.isfinite(lr_db(np.zeros((2, 100))))


def test_channel_swap_negates():
    s = pan(noise_burst(), -0.4)
    assert lr_db(s[::-1]) == pytest.approx(-lr_db(s))


@pytest.mark.parametrize("follow,bias,want_effect,want_bias", [
    (1.0, 0.0, "large", "zero"),   # follows the video
    (0.0, 0.0, "zero", "zero"),    # ignores it, stays central
    (0.0, -0.5, "zero", "left"),   # ignores it, always leans left
])
def test_table_from_the_brief(follow, bias, want_effect, want_bias):
    position = -0.7  # source on the left
    orig = fake_model_output(position, follow, bias)
    flip = fake_model_output(-position, follow, bias)  # flipping the video mirrors the position
    s = mirror_scores(lr_db(orig), lr_db(flip))
    if want_effect == "large":
        assert directed(s["video_effect"], position) > 6
    else:
        assert s["video_effect"] == pytest.approx(0, abs=1e-9)
    if want_bias == "zero":
        assert s["side_bias"] == pytest.approx(0, abs=1e-9)
    else:
        assert s["side_bias"] > 3


def test_end_to_end_folder(tmp_path):
    """A fake model that half-follows the video should score as correct on every clip,
    and a model that ignores the video should not."""
    sf = pytest.importorskip("soundfile")
    labels = {"left_a": -0.8, "left_b": -0.4, "right_a": 0.6, "centre": 0.0}
    for cond, follow in (("good", 0.5), ("lazy", 0.0)):
        for clip, pos in labels.items():
            d = tmp_path / clip / cond
            d.mkdir(parents=True)
            for seed in range(3):
                sf.write(d / f"orig_s{seed}.flac", fake_model_output(pos, follow, 0.1, seed).T, SR)
                sf.write(d / f"flip_s{seed}.flac", fake_model_output(-pos, follow, 0.1, seed).T, SR)
    summary = {s["cond"]: s for s in summarize(score_folder(tmp_path), labels)}
    assert summary["good"]["share_correct"] == 1.0
    assert summary["good"]["slope_db_per_unit"] < 0
    assert summary["good"]["control_abs_effect_db"] < 0.01
    assert abs(summary["lazy"]["mean_directed_effect_db"]) < 0.01
    assert summary["lazy"]["mean_abs_side_bias_db"] > 0.5
