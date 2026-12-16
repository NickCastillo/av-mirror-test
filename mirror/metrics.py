"""Direction metrics for stereo audio.

Convention: D (lr_db) is the left/right level difference in dB, positive when
the LEFT channel is louder. Source position runs from -1 (far left) to +1 (far
right), so a correct model gives D > 0 for sources with position < 0.
"""

from __future__ import annotations

import numpy as np


def lr_db(stereo, eps: float = 1e-10) -> float:
    """Interaural level difference in dB. stereo: (2, samples), left first."""
    x = np.asarray(stereo, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError(f"expected (2, samples), got {x.shape}")
    left, right = (x**2).mean(axis=1)
    return float(10 * np.log10((left + eps) / (right + eps)))


def mirror_scores(d_original: float, d_flipped: float) -> dict[str, float]:
    """Split a same-seed pair into what the video did and what the model always does.

    video_effect: how far flipping the video moved the sound. Large = follows the video.
    side_bias:    the part that did not move. Nonzero = leans to one side regardless.
    """
    return {
        "video_effect": (d_original - d_flipped) / 2,
        "side_bias": (d_original + d_flipped) / 2,
    }


def directed(video_effect: float, position: float) -> float:
    """Video effect signed so that positive always means 'moved the correct way'.

    A source on the left (position < 0) should make the left louder (effect > 0).
    Returns 0 for centred sources, where there is no correct direction.
    """
    return float(video_effect * -np.sign(position))


def bootstrap_ci(values, stat=np.mean, n: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI. Pass one value per CLIP (already averaged over seeds)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)])
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))
