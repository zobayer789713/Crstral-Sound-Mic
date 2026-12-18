"""
Stage 5: Split-band De-Esser targeting harsh "s", "sh", and "t" sibilance (5-8 kHz).

Splits the sibilant band with a bandpass sidechain, detects excess energy relative to
the vocal body, and smoothly attenuates only the sibilant band so non-sibilant warmth
and air remain untouched.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from config import DeEsserConfig
from .utils import EPS, db_to_lin


class DeEsserProcessor:
    """Split-band dynamic de-esser at 48 kHz."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._center_hz = 6500.0
        self._bw_hz = 2800.0
        self._bp_sos = self._make_bp(self._center_hz, self._bw_hz)
        self._bp_zi = sosfilt_zi(self._bp_sos) * 0.0
        self._env_sib = 0.0
        self._gain_db = 0.0
        self.last_gain_reduction_db: float = 0.0

    def _make_bp(self, center_hz: float, bw_hz: float) -> np.ndarray:
        low = float(np.clip(center_hz - bw_hz * 0.5, 3000.0, 10000.0))
        high = float(np.clip(center_hz + bw_hz * 0.5, low + 800.0, self.sample_rate * 0.45))
        return butter(2, [low, high], btype="bandpass", fs=self.sample_rate, output="sos")

    def configure(self, cfg: DeEsserConfig) -> None:
        if (
            abs(cfg.center_freq_hz - self._center_hz) > 25.0
            or abs(cfg.bandwidth_hz - self._bw_hz) > 50.0
        ):
            self._center_hz = float(cfg.center_freq_hz)
            self._bw_hz = float(cfg.bandwidth_hz)
            self._bp_sos = self._make_bp(self._center_hz, self._bw_hz)
            self._bp_zi = sosfilt_zi(self._bp_sos) * 0.0

    def reset(self) -> None:
        self._bp_zi = sosfilt_zi(self._bp_sos) * 0.0
        self._env_sib = 0.0
        self._gain_db = 0.0
        self.last_gain_reduction_db = 0.0

    def process(self, frame: np.ndarray, cfg: DeEsserConfig) -> np.ndarray:
        if not cfg.enabled or len(frame) == 0:
            self.last_gain_reduction_db = 0.0
            return frame

        self.configure(cfg)

        # Extract sibilant band
        sib_band, self._bp_zi = sosfilt(self._bp_sos, frame, zi=self._bp_zi)
        sib_band = sib_band.astype(np.float32, copy=False)
        body_band = frame - sib_band

        thresh_db = float(cfg.threshold_db)
        max_red_db = float(max(cfg.max_reduction_db, 0.0))

        attack = math.exp(-1.0 / max(1.0, self.sample_rate * 0.0015))   # 1.5 ms fast attack
        release = math.exp(-1.0 / max(1.0, self.sample_rate * 0.040))   # 40 ms release

        step = 16
        n = len(sib_band)
        n_blocks = n // step
        rem = n % step
        att_s = math.exp(-step / max(1.0, self.sample_rate * 0.0015))
        rel_s = math.exp(-step / max(1.0, self.sample_rate * 0.040))
        eps_sq = EPS * EPS

        attenuated_sib = sib_band.copy()
        max_gr = 0.0

        if n_blocks > 0:
            blocks = attenuated_sib[: n_blocks * step].reshape(n_blocks, step)
            sq_list = np.mean(blocks * blocks, axis=1).tolist()
            gains_lin = np.ones(n_blocks, dtype=np.float32)
            env_sib = self._env_sib
            gain_db = self._gain_db

            for i, rms_sq in enumerate(sq_list):
                c = att_s if rms_sq > env_sib else rel_s
                env_sib = c * env_sib + (1.0 - c) * rms_sq
                sib_db = 10.0 * math.log10(env_sib if env_sib > eps_sq else eps_sq)

                if sib_db > thresh_db:
                    target_red = (sib_db - thresh_db) * 0.75
                    target_gain_db = -(max_red_db if target_red > max_red_db else target_red)
                else:
                    target_gain_db = 0.0

                g_c = att_s if target_gain_db < gain_db else rel_s
                gain_db = g_c * gain_db + (1.0 - g_c) * target_gain_db
                if gain_db < -0.05:
                    gains_lin[i] = 10.0 ** (gain_db * 0.05)
                if -gain_db > max_gr:
                    max_gr = -gain_db

            self._env_sib = env_sib
            self._gain_db = gain_db
            blocks *= gains_lin[:, np.newaxis]

        if rem > 0:
            tail = attenuated_sib[n_blocks * step :]
            rms_sq = float(np.mean(tail * tail))
            c = att_s if rms_sq > self._env_sib else rel_s
            self._env_sib = c * self._env_sib + (1.0 - c) * rms_sq
            sib_db = 10.0 * math.log10(max(self._env_sib, eps_sq))
            target_gain_db = -min(max_red_db, (sib_db - thresh_db) * 0.75) if sib_db > thresh_db else 0.0
            g_c = att_s if target_gain_db < self._gain_db else rel_s
            self._gain_db = g_c * self._gain_db + (1.0 - g_c) * target_gain_db
            if self._gain_db < -0.05:
                tail *= db_to_lin(self._gain_db)
            if -self._gain_db > max_gr:
                max_gr = -self._gain_db

        self.last_gain_reduction_db = max_gr
        return (body_band + attenuated_sib).astype(np.float32, copy=False)
