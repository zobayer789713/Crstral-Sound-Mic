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

        out = np.array(frame, dtype=np.float32, copy=True)
        step = 8
        n = len(out)
        n_blocks = n // step
        rem = n % step
        att_s = math.exp(-step / max(1.0, self.sample_rate * 0.0004))
        rel_s = math.exp(-step / max(1.0, self.sample_rate * (cfg.release_ms / 1000.0)))
        min_gain = 1.0

        if n_blocks > 0:
            blocks = out[: n_blocks * step].reshape(n_blocks, step)
            peak_list = np.max(np.abs(blocks), axis=1).tolist()
            gains_lin = np.empty(n_blocks, dtype=np.float32)
            gain = self._gain

            for i, peak in enumerate(peak_list):
                target_gain = ceiling / peak if peak > ceiling else 1.0
                if target_gain < gain:
                    cand = att_s * gain + (1.0 - att_s) * target_gain
                    gain = target_gain if target_gain < cand else cand
                else:
                    gain = rel_s * gain + (1.0 - rel_s) * target_gain
                gains_lin[i] = gain
                if gain < min_gain:
                    min_gain = gain

            self._gain = gain
            blocks *= gains_lin[:, np.newaxis]

        if rem > 0:
            tail = out[n_blocks * step :]
            peak = float(np.max(np.abs(tail)))
            target_gain = min(1.0, ceiling / max(peak, EPS))
            if target_gain < self._gain:
                self._gain = min(target_gain, att_s * self._gain + (1.0 - att_s) * target_gain)
            else:
                self._gain = rel_s * self._gain + (1.0 - rel_s) * target_gain
            tail *= self._gain
            if self._gain < min_gain:
                min_gain = self._gain

        # Hard/soft safety clamp so sample values never exceed ceiling
        np.clip(out, -ceiling, ceiling, out=out)
        self.last_gain_reduction_db = -20.0 * math.log10(max(min_gain, EPS))
        return out
