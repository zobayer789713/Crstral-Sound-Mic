"""
Stage 9: Auto-Gain Control (AGC) / Short-Term Loudness Normalization (-18 LUFS).

Uses an ITU-R BS.1770 K-weighting filter (pre-shelf + high-pass) to measure
perceptual speech loudness over a rolling ~1.5 s short-term speech window, and
slowly adjusts make-up gain toward -18 LUFS while freezing adaptation during silence
so background room noise is never pumped upward.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from config import AgcConfig
from .utils import EPS, db_to_lin, design_high_shelf_sos


class AgcProcessor:
    """Speech-gated BS.1770 K-weighted Auto-Gain Control targeting ~-18 LUFS."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        # BS.1770 K-weighting stage 1 (+4 dB high-shelf around 1681 Hz) + stage 2 (38 Hz HPF)
        shelf = design_high_shelf_sos(1681.97, 4.0, sample_rate, slope=0.707)
        hpf = butter(2, 38.13, btype="highpass", fs=sample_rate, output="sos")
        self._kw_sos = np.vstack([shelf, hpf])
        self._kw_zi = sosfilt_zi(self._kw_sos) * 0.0

        self._mean_sq_st = 10.0 ** ((-24.0 + 0.691) / 10.0)
        self._agc_gain_db = 0.0
        self.current_lufs: float = -60.0
        self.current_agc_gain_db: float = 0.0

    def reset(self) -> None:
        self._kw_zi = sosfilt_zi(self._kw_sos) * 0.0
        self._mean_sq_st = 10.0 ** ((-24.0 + 0.691) / 10.0)
        self._agc_gain_db = 0.0
        self.current_lufs = -60.0
        self.current_agc_gain_db = 0.0

    def measure_lufs(self, frame: np.ndarray) -> float:
        """Compute instantaneous K-weighted loudness for metering even when AGC is off."""
        if len(frame) == 0:
            return -60.0
        kw, self._kw_zi = sosfilt(self._kw_sos, frame, zi=self._kw_zi)
        frame_ms = float(np.mean(kw * kw))
        alpha = math.exp(-(len(frame) / self.sample_rate) / 1.2)  # ~1.2s short-term window
        self._mean_sq_st = alpha * self._mean_sq_st + (1.0 - alpha) * frame_ms
        lufs = -0.691 + 10.0 * math.log10(max(self._mean_sq_st, EPS * EPS))
        self.current_lufs = float(np.clip(lufs, -70.0, 0.0))
        return self.current_lufs

    def process(self, frame: np.ndarray, cfg: AgcConfig, ceiling_db: float = -1.0) -> np.ndarray:
        if len(frame) == 0:
            return frame

        # Always compute K-weighted frame energy for live LUFS readout
        kw, self._kw_zi = sosfilt(self._kw_sos, frame, zi=self._kw_zi)
        frame_ms = float(np.mean(kw * kw))
        inst_lufs = -0.691 + 10.0 * math.log10(max(frame_ms, EPS * EPS))

        # Only integrate into speech loudness tracker when above speech activity gate (-46 LUFS)
        speech_active = inst_lufs > -46.0
        if speech_active:
            alpha = math.exp(-(len(frame) / self.sample_rate) / 1.5)
            self._mean_sq_st = alpha * self._mean_sq_st + (1.0 - alpha) * frame_ms

        short_term_lufs = -0.691 + 10.0 * math.log10(max(self._mean_sq_st, EPS * EPS))
        self.current_lufs = float(np.clip(short_term_lufs, -70.0, 0.0))

        if not cfg.enabled:
            self.current_agc_gain_db = 0.0
            return frame

        if speech_active:
            error_db = float(cfg.target_lufs) - short_term_lufs
            target_gain_db = float(np.clip(error_db, -abs(cfg.max_cut_db), abs(cfg.max_boost_db)))
            # Smooth slow ride so dynamics remain musical
            tau = 2.5 - 1.8 * float(np.clip(cfg.speed, 0.05, 1.0))  # 0.7s to 2.4s
            g_alpha = math.exp(-(len(frame) / self.sample_rate) / max(tau, 0.25))
            self._agc_gain_db = g_alpha * self._agc_gain_db + (1.0 - g_alpha) * target_gain_db

        self.current_agc_gain_db = self._agc_gain_db
        gain_lin = db_to_lin(self._agc_gain_db)
        out = frame * gain_lin

        # Protect -1 dBFS safety ceiling after AGC boost
        ceil_lin = db_to_lin(ceiling_db)
        peak = float(np.max(np.abs(out)))
        if peak > ceil_lin:
            out = np.clip(out, -ceil_lin, ceil_lin)
        return out.astype(np.float32, copy=False)
