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

        step = 16
        knee_db = 4.0
        n = len(frame)
        n_blocks = n // step
        rem = n % step

        env_attack_s = math.exp(-step / max(1.0, self.sample_rate * 0.004))
        env_release_s = math.exp(-step / max(1.0, self.sample_rate * 0.045))
        gain_attack_s = math.exp(-step / max(1.0, self.sample_rate * (cfg.attack_ms / 1000.0)))
        gain_release_s = math.exp(-step / max(1.0, self.sample_rate * (cfg.release_ms / 1000.0)))
        hold_samples = int(self.sample_rate * max(cfg.hold_ms, 0.0) / 1000.0)
        slope = 1.0 - 1.0 / ratio
        eps_sq = EPS * EPS

        out = np.array(frame, dtype=np.float32, copy=True)
        min_gain_db = 0.0

        if n_blocks > 0:
            blocks = out[: n_blocks * step].reshape(n_blocks, step)
            sq_list = np.mean(blocks * blocks, axis=1).tolist()
            gains_lin = np.ones(n_blocks, dtype=np.float32)
            env_rms = self._env_rms
            gain_db = self._gain_db
            hold_cnt = self._hold_counter

            for i, chunk_sq in enumerate(sq_list):
                c = env_attack_s if chunk_sq > env_rms else env_release_s
                env_rms = c * env_rms + (1.0 - c) * chunk_sq
                level_db = 10.0 * math.log10(env_rms if env_rms > eps_sq else eps_sq)

                if level_db >= thresh_db:
                    target_gain_db = 0.0
                    hold_cnt = hold_samples
                elif hold_cnt > 0:
                    hold_cnt = hold_cnt - step if hold_cnt > step else 0
                    target_gain_db = 0.0
                else:
                    diff = thresh_db - level_db
                    if diff < knee_db:
                        raw_att = (diff * diff) / (2.0 * knee_db) * slope
                    else:
                        raw_att = (diff - knee_db * 0.5) * slope
                    target_gain_db = -(max_range_db if raw_att > max_range_db else raw_att)

                g_c = gain_attack_s if target_gain_db > gain_db else gain_release_s
                gain_db = g_c * gain_db + (1.0 - g_c) * target_gain_db
                if gain_db < -0.05:
                    gains_lin[i] = 10.0 ** (gain_db * 0.05)
                if gain_db < min_gain_db:
                    min_gain_db = gain_db

            self._env_rms = env_rms
            self._gain_db = gain_db
            self._hold_counter = hold_cnt
            blocks *= gains_lin[:, np.newaxis]

        if rem > 0:
            tail = out[n_blocks * step :]
            chunk_sq = float(np.mean(tail * tail))
            c = env_attack_s if chunk_sq > self._env_rms else env_release_s
            self._env_rms = c * self._env_rms + (1.0 - c) * chunk_sq
            level_db = 10.0 * math.log10(max(self._env_rms, eps_sq))
            if level_db >= thresh_db:
                target_gain_db = 0.0
                self._hold_counter = hold_samples
            elif self._hold_counter > 0:
                self._hold_counter = max(0, self._hold_counter - rem)
                target_gain_db = 0.0
            else:
                diff = thresh_db - level_db
                raw_att = ((diff * diff) / (2.0 * knee_db) if diff < knee_db else (diff - knee_db * 0.5)) * slope
                target_gain_db = -min(max_range_db, raw_att)
            g_c = gain_attack_s if target_gain_db > self._gain_db else gain_release_s
            self._gain_db = g_c * self._gain_db + (1.0 - g_c) * target_gain_db
            if self._gain_db < -0.05:
                tail *= db_to_lin(self._gain_db)
            if self._gain_db < min_gain_db:
                min_gain_db = self._gain_db

        self.last_gain_reduction_db = -min_gain_db
        return out
