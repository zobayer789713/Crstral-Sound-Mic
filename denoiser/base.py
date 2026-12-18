"""
Abstract denoiser interface, lightweight offline spectral fallback, and factory
with graceful engine fallback (DeepFilterNet -> RNNoise -> Spectral Fallback).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class DenoiserStatus:
    requested_engine: str
    active_engine: str
    available: bool
    fallback_reason: Optional[str] = None


class BaseDenoiser(ABC):
    """
    Swappable interface for real-time 48 kHz voice denoisers.

    All implementations operate on 1D float32 mono frames normalized to [-1.0, 1.0].
    Multi-channel inputs are processed per-channel or via dual-mono wrapping.
    """

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Load local offline model weights / native library."""

    @abstractmethod
    def process_frame(self, frame: np.ndarray, strength: float = 85.0) -> np.ndarray:
        """
        Denoise a 1D float32 mono audio block at 48 kHz.

        Parameters
        ----------
        frame : np.ndarray
            1D float32 array, nominally 480 samples (10 ms @ 48 kHz).
        strength : float
            Wet/dry suppression blend from 0.0 (dry) to 100.0 (full denoised).
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset internal streaming state (called on device switch or restart)."""

    def close(self) -> None:
        """Optional cleanup for native resources."""
        return None


class NoopDenoiser(BaseDenoiser):
    """Pass-through denoiser used when denoising is bypassed or unavailable."""

    name = "none"

    def load(self) -> None:
        return None

    def process_frame(self, frame: np.ndarray, strength: float = 85.0) -> np.ndarray:
        return frame

    def reset(self) -> None:
        return None


class SpectralFallbackDenoiser(BaseDenoiser):
    """
    Zero-dependency offline Wiener-style spectral noise suppressor (48 kHz).
    Used automatically if neither DeepFilterNet nor RNNoise is installed,
    or if model initialization fails.
    """

    name = "spectral"

    def __init__(self, sample_rate: int = 48000, fft_size: int = 960, hop_size: int = 480) -> None:
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.hop_size = hop_size
        self._window = np.sqrt(np.hanning(fft_size).astype(np.float32) + 1e-12)
        self._in_buf = np.zeros(fft_size, dtype=np.float32)
        self._out_buf = np.zeros(fft_size, dtype=np.float32)
        self._noise_psd = np.full(fft_size // 2 + 1, 1e-6, dtype=np.float32)
        self._prev_gain = np.ones(fft_size // 2 + 1, dtype=np.float32)
        self._frame_count = 0

    def load(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._in_buf.fill(0.0)
        self._out_buf.fill(0.0)
        self._noise_psd.fill(1e-6)
        self._prev_gain.fill(1.0)
        self._frame_count = 0

    def process_frame(self, frame: np.ndarray, strength: float = 85.0) -> np.ndarray:
        wet = float(np.clip(strength / 100.0, 0.0, 1.0))
        if wet <= 0.0:
            return frame

        n = len(frame)
        if n != self.hop_size:
            # Handle arbitrary frame lengths cleanly by chunking or direct fallback
            out = np.empty_like(frame)
            pos = 0
            while pos < n:
                chunk = frame[pos : pos + self.hop_size]
                if len(chunk) < self.hop_size:
                    padded = np.zeros(self.hop_size, dtype=np.float32)
                    padded[: len(chunk)] = chunk
                    res = self._process_hop(padded, wet)
                    out[pos:] = res[: len(chunk)]
                else:
                    out[pos : pos + self.hop_size] = self._process_hop(chunk, wet)
                pos += self.hop_size
            return out

        return self._process_hop(frame, wet)

    def _process_hop(self, hop: np.ndarray, wet: float) -> np.ndarray:
        # Shift input buffer and append hop
        self._in_buf[: self.fft_size - self.hop_size] = self._in_buf[self.hop_size :]
        self._in_buf[self.fft_size - self.hop_size :] = hop

        windowed = self._in_buf * self._window
        spec = np.fft.rfft(windowed)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag) + 1e-12

        # Minimum-statistics / voice-activity-aware noise floor tracking
        self._frame_count += 1
        if self._frame_count <= 15:
            # Fast initial noise floor warm-up
            self._noise_psd = 0.85 * self._noise_psd + 0.15 * mag2
        else:
            # Update noise PSD conservatively where current frame is near noise floor
            snr_est = mag2 / np.maximum(self._noise_psd, 1e-10)
            is_noise = snr_est < 2.2
            alpha = np.where(is_noise, 0.06, 0.002).astype(np.float32)
            # Also track downward quickly if ambient noise drops
            drop_mask = mag2 < self._noise_psd
            alpha = np.where(drop_mask, 0.12, alpha)
            self._noise_psd = (1.0 - alpha) * self._noise_psd + alpha * mag2

        # Decision-directed Wiener gain with musical-noise smoothing
        oversub = 1.0 + 1.8 * wet
        post_snr = np.maximum(mag2 / np.maximum(oversub * self._noise_psd, 1e-10) - 1.0, 0.0)
        gain = post_snr / (1.0 + post_snr)
        gain = np.maximum(gain, 0.06 * (1.0 - 0.75 * wet))
        gain = 0.65 * self._prev_gain + 0.35 * gain
        self._prev_gain = gain

        cleaned = np.fft.irfft(spec * gain, n=self.fft_size).astype(np.float32)
        cleaned *= self._window

        # Overlap-add
        self._out_buf += cleaned
        out_hop = self._out_buf[: self.hop_size].copy()
        self._out_buf[: self.fft_size - self.hop_size] = self._out_buf[self.hop_size :]
        self._out_buf[self.fft_size - self.hop_size :] = 0.0

        # Blend wet/dry
        if wet < 0.999:
            return (1.0 - wet) * hop + wet * out_hop
        return out_hop


def create_denoiser(
    engine_preference: str = "auto",
    sample_rate: int = 48000,
) -> Tuple[BaseDenoiser, DenoiserStatus]:
    """
    Instantiate and load the requested offline denoiser with automatic fallback:
      auto -> DeepFilterNet -> RNNoise -> SpectralFallbackDenoiser
    """
    from .deepfilternet import DeepFilterNetDenoiser
    from .rnnoise import RNNoiseDenoiser

    pref = (engine_preference or "auto").lower().strip()
    order = {
        "auto": ["deepfilternet", "rnnoise", "spectral"],
        "deepfilternet": ["deepfilternet", "rnnoise", "spectral"],
        "rnnoise": ["rnnoise", "spectral"],
        "spectral": ["spectral"],
    }.get(pref, ["deepfilternet", "rnnoise", "spectral"])

    errors = []
    for candidate in order:
        try:
            if candidate == "deepfilternet":
                inst: BaseDenoiser = DeepFilterNetDenoiser(
                    sample_rate=sample_rate,
                    allow_realtime_fallback=(pref == "auto"),
                )
            elif candidate == "rnnoise":
                inst = RNNoiseDenoiser(sample_rate=sample_rate)
            else:
                inst = SpectralFallbackDenoiser(sample_rate=sample_rate)

            inst.load()
            fallback_reason = None
            if errors:
                fallback_reason = " | ".join(errors)
            return inst, DenoiserStatus(
                requested_engine=pref,
                active_engine=inst.name,
                available=True,
                fallback_reason=fallback_reason,
            )
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    noop = NoopDenoiser()
    return noop, DenoiserStatus(
        requested_engine=pref,
        active_engine="none",
        available=False,
        fallback_reason=" | ".join(errors),
    )
