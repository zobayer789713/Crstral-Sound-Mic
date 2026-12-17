"""
Stage 8: Brickwall Peak Limiter at -1.0 dBFS.

Prevents digital clipping and harsh distortion during sudden laughter,
shouting, or plosives, with a soft-clip safety ceiling.
"""

from __future__ import annotations

import math
import numpy as np

from config import LimiterConfig
from .utils import EPS, db_to_lin


class LimiterProcessor:
    """Zero-overshoot brickwall peak limiter with smooth gain recovery."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._gain = 1.0
        self.last_gain_reduction_db: float = 0.0

    def reset(self) -> None:
        self._gain = 1.0
        self.last_gain_reduction_db = 0.0

    def process(self, frame: np.ndarray, cfg: LimiterConfig) -> np.ndarray:
        if not cfg.enabled or len(frame) == 0:
            self.last_gain_reduction_db = 0.0
            return frame

        ceiling = db_to_lin(float(np.clip(cfg.ceiling_db, -12.0, -0.05)))
        release = math.exp(-1.0 / max(1.0, self.sample_rate * (cfg.release_ms / 1000.0)))
        attack = math.exp(-1.0 / max(1.0, self.sample_rate * 0.0004))  # 0.4 ms ultra-fast attack

        out = frame.copy()
        step = 8  # ~0.17 ms sub-blocks for tight transient control
        min_gain = 1.0

        for start in range(0, len(out), step):
            end = min(start + step, len(out))
            chunk = out[start:end]
            peak = float(np.max(np.abs(chunk)))
            target_gain = min(1.0, ceiling / max(peak, EPS))

            if target_gain < self._gain:
                c = attack ** (end - start)
                self._gain = min(target_gain, c * self._gain + (1.0 - c) * target_gain)
            else:
                c = release ** (end - start)
                self._gain = c * self._gain + (1.0 - c) * target_gain

            out[start:end] *= self._gain
            if self._gain < min_gain:
                min_gain = self._gain

        # Hard/soft safety clamp so sample values never exceed ceiling
        np.clip(out, -ceiling, ceiling, out=out)
        self.last_gain_reduction_db = -20.0 * math.log10(max(min_gain, EPS))
        return out
