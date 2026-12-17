"""
Stage 4: Gentle Noise Gate / Downward Expander.

Designed specifically for speech: uses a hold phase + smooth release envelope
so quiet room noise between phrases is attenuated without chopping off breathy
consonants or word endings.
"""

from __future__ import annotations

import math
import numpy as np

from config import NoiseGateConfig
from .utils import EPS, db_to_lin, lin_to_db


class NoiseGateProcessor:
    """
    Soft downward expander with adjustable threshold, ratio, attack, hold, and release.
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._env_rms = 0.0
        self._gain_db = 0.0
        self._hold_counter = 0
        self.last_gain_reduction_db: float = 0.0

    def reset(self) -> None:
        self._env_rms = 0.0
        self._gain_db = 0.0
        self._hold_counter = 0
        self.last_gain_reduction_db = 0.0

    def process(self, frame: np.ndarray, cfg: NoiseGateConfig) -> np.ndarray:
        if not cfg.enabled or len(frame) == 0:
            self.last_gain_reduction_db = 0.0
            return frame

        thresh_db = float(cfg.threshold_db)
        ratio = float(max(cfg.ratio, 1.0))
        max_range_db = float(max(cfg.range_db, 0.0))

        # Envelope follower coefficients
        env_attack = math.exp(-1.0 / max(1.0, self.sample_rate * 0.004))
        env_release = math.exp(-1.0 / max(1.0, self.sample_rate * 0.045))

        gain_attack = math.exp(-1.0 / max(1.0, self.sample_rate * (cfg.attack_ms / 1000.0)))
        gain_release = math.exp(-1.0 / max(1.0, self.sample_rate * (cfg.release_ms / 1000.0)))
        hold_samples = int(self.sample_rate * max(cfg.hold_ms, 0.0) / 1000.0)

        # Compute fast per-block RMS envelope with hysteresis/hold for speech safety
        # Sample-accurate envelope in vectorized chunks of 16 samples (0.33 ms) for speed & smoothness
        out = frame.copy()
        n = len(out)
        step = 16
        knee_db = 4.0  # soft transition around threshold

        min_gain_db = 0.0
        for start in range(0, n, step):
            end = min(start + step, n)
            chunk = out[start:end]
            chunk_sq = float(np.mean(chunk * chunk))
            # Update RMS squared detector
            coeff = env_attack if chunk_sq > self._env_rms else env_release
            # Scale coeff for `step` samples
            coeff_step = coeff ** (end - start)
            self._env_rms = coeff_step * self._env_rms + (1.0 - coeff_step) * chunk_sq
            level_db = 10.0 * math.log10(max(self._env_rms, EPS * EPS))

            if level_db >= thresh_db:
                target_gain_db = 0.0
                self._hold_counter = hold_samples
            else:
                if self._hold_counter > 0:
                    self._hold_counter = max(0, self._hold_counter - (end - start))
                    target_gain_db = 0.0
                else:
                    # Smooth downward expansion curve below threshold
                    diff = thresh_db - level_db
                    if diff < knee_db:
                        # Soft knee quadratic entry
                        raw_att = (diff * diff) / (2.0 * knee_db) * (1.0 - 1.0 / ratio)
                    else:
                        raw_att = (diff - knee_db * 0.5) * (1.0 - 1.0 / ratio)
                    target_gain_db = -min(max_range_db, raw_att)

            # Smooth gain transitions (attack opens gate fast, release closes smoothly)
            g_coeff = gain_attack if target_gain_db > self._gain_db else gain_release
            g_coeff_step = g_coeff ** (end - start)
            self._gain_db = g_coeff_step * self._gain_db + (1.0 - g_coeff_step) * target_gain_db

            if self._gain_db < -0.05:
                out[start:end] *= db_to_lin(self._gain_db)
            if self._gain_db < min_gain_db:
                min_gain_db = self._gain_db

        self.last_gain_reduction_db = -min_gain_db
        return out
