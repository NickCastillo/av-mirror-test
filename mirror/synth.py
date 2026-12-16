"""Synthetic panned audio: for testing the metrics and for training your ears.

    python -m mirror.synth outputs/listening

writes short noise bursts at several positions. Listen on headphones and
compare what you hear with the printed D values.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SR = 44_100


def pan(mono, position: float) -> np.ndarray:
    """Constant-power pan. position -1 = hard left, 0 = centre, +1 = hard right."""
    theta = (np.clip(position, -1, 1) + 1) * np.pi / 4  # 0 .. pi/2
    mono = np.asarray(mono, dtype=np.float64)
    return np.stack([np.cos(theta) * mono, np.sin(theta) * mono])


def noise_burst(seconds: float = 1.5, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Pink-ish noise with a fade in and out, so it sounds like an object, not hiss."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(int(seconds * sr))
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(len(white), 1 / sr)
    spectrum[1:] /= np.sqrt(freqs[1:])  # 1/f power
    x = np.fft.irfft(spectrum, len(white))
    fade = int(0.05 * sr)
    env = np.ones_like(x)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    x *= env
    return 0.3 * x / np.abs(x).max()


def fake_model_output(position: float, follow: float, bias: float, seed: int = 0) -> np.ndarray:
    """Stand-in for a generative model: follows the video by `follow` (0..1) and
    always leans by `bias` (in pan units, negative = left)."""
    return pan(noise_burst(seed=seed), follow * position + bias)


def main(out_dir: str) -> None:
    import soundfile as sf

    from mirror.metrics import lr_db

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    burst = noise_burst()
    for position in (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0):
        stereo = pan(burst, position)
        path = out / f"pan_{position:+.1f}.wav"
        sf.write(path, stereo.T, SR)
        print(f"{path.name:14s}  D = {lr_db(stereo):+6.1f} dB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/listening")
