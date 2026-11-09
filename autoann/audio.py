"""Audio loading helpers."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an audio file as mono float32 in [-1, 1] at its native sample rate."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return np.ascontiguousarray(x), int(sr)


def resample(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling (anti-aliased)."""
    if sr == target_sr:
        return x.astype(np.float32, copy=False)
    g = gcd(sr, target_sr)
    y = resample_poly(x, target_sr // g, sr // g)
    return np.ascontiguousarray(y.astype(np.float32))


def peak_normalize(x: np.ndarray, peak: float = 0.9, max_gain_db: float = 40.0) -> np.ndarray:
    """Scale so the loudest sample is `peak`. Recall recordings are often very quiet,
    and recognisers do better with a sensible input level."""
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m <= 0:
        return x
    gain = min(peak / m, 10 ** (max_gain_db / 20))
    return (x * gain).astype(np.float32)
