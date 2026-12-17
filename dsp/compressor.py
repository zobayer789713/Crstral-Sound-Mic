"""
Stage 7: Feed-forward Soft-Knee Vocal Compressor with Auto Make-Up Gain.

Evens out soft whispers and loud bursts while sounding transparent and natural.
"""

from __future__ import annotations

import math
import numpy as np

from config import CompressorConfig
from .utils import EPS, db_to_lin


class CompressorProcessor:
    """Smooth soft-knee RMS/peak-hybrid vocal compressor."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._env_db = -60.0
        self._gain_db = 0.0
        self.last_gain_reduction_db: float = 0.0

    def reset(self) -> None:
        self._env_db = -60.0
        self._gain_db = 0.0
        self.last_gain_reduction_db = 0.0

    def process(self, frame: np.ndarray, cfg: CompressorConfig) -> np.ndarray:
        if not cfg.enabled or len(frame) == 0:
            self.last_gain_reduction_db = 0.0
            return frame

        thresh = float(cfg.threshold_db)
        ratio = float(max(cfg.ratio, 1.0))
        knee = float(max(cfg.knee_db, 0.5))

        attack = math.exp(-1.0 / max(1.0, self.sample_rate * (cfg.attack_ms / 1000.0)))
        release = math.exp(-1.0 / max(1.0, self.sample_rate * (cfg.release_ms / 1000.0)))

        # Auto make-up gain: estimates average speech compression around -12 dBFS peak
        if cfg.auto_makeup:
            ref_in = -12.0
            if ref_in > thresh:
                comp_at_ref = thresh + (ref_in - thresh) / ratio
                makeup_db = float(np.clip((ref_in - comp_at_ref) * 0.72, 0.0, 12.0))
            else:
                makeup_db = 0.0
        else:
            makeup_db = float(cfg.manual_makeup_db)

        out = frame.copy()
        step = 16
        max_gr = 0.0

        for start in range(0, len(out), step):
            end = min(start + step, len(out))
            chunk = out[start:end]
            # Hybrid detector: 70% RMS + 30% peak catches sharp vocal transients gently
            rms = math.sqrt(float(np.mean(chunk * chunk)) + EPS * EPS)
            peak = float(np.max(np.abs(chunk)))
            det = 0.7 * rms + 0.3 * peak
            det_db = 20.0 * math.log10(max(det, EPS))

            c = attack if det_db > self._env_db else release
            c_step = c ** (end - start)
            self._env_db = c_step * self._env_db + (1.0 - c_step) * det_db

            # Soft-knee transfer curve
            over = self._env_db - thresh
            if over <= -knee * 0.5:
                gr_db = 0.0
            elif over < knee * 0.5:
                # Quadratic soft knee
                x = over + knee * 0.5
                gr_db = -((1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee))
            else:
                gr_db = -(over * (1.0 - 1.0 / ratio))

            self._gain_db = gr_db
            total_db = gr_db + makeup_db
            out[start:end] *= db_to_lin(total_db)
            if -gr_db > max_gr:
                max_gr = -gr_db

        self.last_gain_reduction_db = max_gr
        return out
