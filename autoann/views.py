"""Different "looks" at the same recording for the recogniser (test-time augmentation)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from .audio import peak_normalize


@dataclass
class ViewSpec:
    name: str
    peak: float = 0.9          # playback level
    shift_ms: float = 0.0      # leading silence (moves the recogniser's frame grid)
    speed: tuple[int, int] = (1, 1)   # (up, down) resampling ratio; (25, 26) = 4 % faster speech


DEFAULT_VIEWS = [
    ViewSpec("g90", 0.9, 0.0),
    ViewSpec("g30", 0.3, 27.0),
    ViewSpec("g10", 0.1, 53.0),
    ViewSpec("fast", 0.9, 0.0, (25, 26)),
    ViewSpec("slow", 0.6, 13.0, (26, 25)),
]


def render(x16: np.ndarray, spec: ViewSpec) -> tuple[np.ndarray, float, float]:
    """Return (audio, time_scale, time_offset_ms): original_time = view_time * time_scale - time_offset."""
    y = peak_normalize(x16, spec.peak)
    scale = 1.0
    if spec.speed != (1, 1):
        up, down = spec.speed
        y = resample_poly(y, up, down).astype(np.float32)
        scale = down / up
    shift = int(round(spec.shift_ms * 16.0))
    if shift:
        y = np.concatenate([np.zeros(shift, dtype=np.float32), y])
    return np.ascontiguousarray(y), scale, shift / 16.0 * scale
