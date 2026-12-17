"""
Stage 2: High-pass filter (~80 Hz) to remove sub-bass rumble, desk thumps,
mic stand vibration, and plosive low-frequency energy.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from config import HighPassConfig


class HighPassFilter:
    """Stateful Butterworth high-pass filter using second-order sections."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._cutoff_hz = 80.0
        self._order = 4
        self._sos = butter(self._order, self._cutoff_hz, btype="highpass", fs=self.sample_rate, output="sos")
        self._zi = sosfilt_zi(self._sos) * 0.0

    def configure(self, cfg: HighPassConfig) -> None:
        cutoff = float(np.clip(cfg.cutoff_hz, 30.0, 220.0))
        order = int(np.clip(cfg.order, 2, 6))
        if abs(cutoff - self._cutoff_hz) > 0.25 or order != self._order:
            self._cutoff_hz = cutoff
            self._order = order
            self._sos = butter(order, cutoff, btype="highpass", fs=self.sample_rate, output="sos")
            # Preserve continuity as cleanly as possible when frequency changes
            self._zi = sosfilt_zi(self._sos) * 0.0

    def reset(self) -> None:
        self._zi = sosfilt_zi(self._sos) * 0.0

    def process(self, frame: np.ndarray, cfg: HighPassConfig) -> np.ndarray:
        if not cfg.enabled:
            return frame
        self.configure(cfg)
        out, self._zi = sosfilt(self._sos, frame, zi=self._zi)
        return out.astype(np.float32, copy=False)
