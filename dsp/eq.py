"""
Stage 6: Broadcast Parametric EQ for voice clarity and warmth.

4-band stateful SOS cascade:
  - Low Warmth Shelf (~130 Hz): optional gentle body for thin mics / radio tone
  - Mud Cut (~200-300 Hz): removes boxiness & desk/room resonance (-2 to -4 dB)
  - Presence Boost (~3-5 kHz): improves vocal intelligibility & consonant clarity (+2 to +3 dB)
  - Air High Shelf (>10 kHz): adds studio sheen (+1.5 dB)
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
from scipy.signal import sosfilt, sosfilt_zi

from config import EqConfig
from .utils import design_high_shelf_sos, design_low_shelf_sos, design_peaking_sos


class ParametricEqProcessor:
    """Stateful 4-band broadcast parametric EQ."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._last_sig: OptionalTuple = None
        self._sos = self._build_sos(EqConfig())
        self._zi = sosfilt_zi(self._sos) * 0.0

    def _signature(self, cfg: EqConfig) -> Tuple[float, ...]:
        return (
            round(cfg.low_warmth_freq_hz, 1),
            round(cfg.low_warmth_gain_db, 2),
            round(cfg.mud_freq_hz, 1),
            round(cfg.mud_gain_db, 2),
            round(cfg.mud_q, 2),
            round(cfg.presence_freq_hz, 1),
            round(cfg.presence_gain_db, 2),
            round(cfg.presence_q, 2),
            round(cfg.air_freq_hz, 1),
            round(cfg.air_gain_db, 2),
        )

    def _build_sos(self, cfg: EqConfig) -> np.ndarray:
        warmth = design_low_shelf_sos(cfg.low_warmth_freq_hz, cfg.low_warmth_gain_db, self.sample_rate)
        mud = design_peaking_sos(cfg.mud_freq_hz, cfg.mud_gain_db, cfg.mud_q, self.sample_rate)
        presence = design_peaking_sos(cfg.presence_freq_hz, cfg.presence_gain_db, cfg.presence_q, self.sample_rate)
        air = design_high_shelf_sos(cfg.air_freq_hz, cfg.air_gain_db, self.sample_rate)
        return np.vstack([warmth, mud, presence, air])

    def configure(self, cfg: EqConfig) -> None:
        sig = self._signature(cfg)
        if sig != self._last_sig:
            new_sos = self._build_sos(cfg)
            if self._last_sig is None or new_sos.shape != self._sos.shape:
                self._zi = sosfilt_zi(new_sos) * 0.0
            self._sos = new_sos
            self._last_sig = sig

    def reset(self) -> None:
        self._zi = sosfilt_zi(self._sos) * 0.0

    def process(self, frame: np.ndarray, cfg: EqConfig) -> np.ndarray:
        if not cfg.enabled or len(frame) == 0:
            return frame
        self.configure(cfg)
        out, self._zi = sosfilt(self._sos, frame, zi=self._zi)
        return out.astype(np.float32, copy=False)


OptionalTuple = Tuple[float, ...] | None
