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

        out = np.array(frame, dtype=np.float32, copy=True)
        step = 16
        n = len(out)
        n_blocks = n // step
        rem = n % step
        att_s = math.exp(-step / max(1.0, self.sample_rate * (cfg.attack_ms / 1000.0)))
        rel_s = math.exp(-step / max(1.0, self.sample_rate * (cfg.release_ms / 1000.0)))
        slope = 1.0 - 1.0 / ratio
        half_knee = knee * 0.5
        max_gr = 0.0

        if n_blocks > 0:
            blocks = out[: n_blocks * step].reshape(n_blocks, step)
            rms_arr = np.sqrt(np.mean(blocks * blocks, axis=1) + EPS * EPS)
            peak_arr = np.max(np.abs(blocks), axis=1)
            det_list = (0.7 * rms_arr + 0.3 * peak_arr).tolist()
            gains_lin = np.empty(n_blocks, dtype=np.float32)
            env_db = self._env_db

            for i, det in enumerate(det_list):
                det_db = 20.0 * math.log10(det if det > EPS else EPS)
                c = att_s if det_db > env_db else rel_s
                env_db = c * env_db + (1.0 - c) * det_db

                over = env_db - thresh
                if over <= -half_knee:
                    gr_db = 0.0
                elif over < half_knee:
                    x = over + half_knee
                    gr_db = -(slope * (x * x) / (2.0 * knee))
                else:
                    gr_db = -(over * slope)

                gains_lin[i] = 10.0 ** ((gr_db + makeup_db) * 0.05)
                if -gr_db > max_gr:
                    max_gr = -gr_db

            self._env_db = env_db
            self._gain_db = gr_db
            blocks *= gains_lin[:, np.newaxis]

        if rem > 0:
            tail = out[n_blocks * step :]
            rms = math.sqrt(float(np.mean(tail * tail)) + EPS * EPS)
            peak = float(np.max(np.abs(tail)))
            det_db = 20.0 * math.log10(max(0.7 * rms + 0.3 * peak, EPS))
            c = att_s if det_db > self._env_db else rel_s
            self._env_db = c * self._env_db + (1.0 - c) * det_db
            over = self._env_db - thresh
            if over <= -half_knee:
                gr_db = 0.0
            elif over < half_knee:
                x = over + half_knee
                gr_db = -(slope * (x * x) / (2.0 * knee))
            else:
                gr_db = -(over * slope)
            self._gain_db = gr_db
            tail *= db_to_lin(gr_db + makeup_db)
            if -gr_db > max_gr:
                max_gr = -gr_db

        self.last_gain_reduction_db = max_gr
        return out
