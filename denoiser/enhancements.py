"""
Mic-specific acoustic enhancements:
  1. SpectralDereverb: Causal room echo / late-reverb tail reducer for untreated rooms.
  2. ClickSuppressor: Causal transient impulse attenuator for mechanical keyboards & mouse clicks.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


class SpectralDereverb:
    """
    Low-latency causal late-reverb suppressor.

    Maintains a smoothed delayed reverberant energy estimate per frequency bin
    (modeling room RT60 tail) and applies a smooth Wiener-style spectral mask
    so direct speech transients remain crisp while room smear decays rapidly.
    """

    def __init__(self, sample_rate: int = 48000, fft_size: int = 960, hop_size: int = 480) -> None:
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.hop_size = hop_size
        self._window = np.sqrt(np.hanning(fft_size).astype(np.float32) + 1e-12)
        self._in_buf = np.zeros(fft_size, dtype=np.float32)
        self._out_buf = np.zeros(fft_size, dtype=np.float32)
        n_bins = fft_size // 2 + 1
        self._reverb_psd = np.full(n_bins, 1e-8, dtype=np.float32)
        self._delay_frames = 5  # 50 ms delay separates late room tail from direct vocal formants
        self._mag_delay_ring = np.full((self._delay_frames, n_bins), 1e-8, dtype=np.float32)
        self._delay_idx = 0
        self._prev_gain = np.ones(n_bins, dtype=np.float32)

    def reset(self) -> None:
        self._in_buf.fill(0.0)
        self._out_buf.fill(0.0)
        self._reverb_psd.fill(1e-8)
        self._mag_delay_ring.fill(1e-8)
        self._delay_idx = 0
        self._prev_gain.fill(1.0)

    def process(self, frame: np.ndarray, strength: float = 45.0) -> np.ndarray:
        wet = float(np.clip(strength / 100.0, 0.0, 1.0))
        if wet <= 0.0:
            return frame

        n = len(frame)
        if n == self.hop_size:
            return self._process_hop(frame, wet)

        out = np.empty_like(frame)
        pos = 0
        while pos < n:
            chunk = frame[pos : pos + self.hop_size]
            if len(chunk) < self.hop_size:
                padded = np.zeros(self.hop_size, dtype=np.float32)
                padded[: len(chunk)] = chunk
                out[pos:] = self._process_hop(padded, wet)[: len(chunk)]
            else:
                out[pos : pos + self.hop_size] = self._process_hop(chunk, wet)
            pos += self.hop_size
        return out

    def _process_hop(self, hop: np.ndarray, wet: float) -> np.ndarray:
        self._in_buf[: self.fft_size - self.hop_size] = self._in_buf[self.hop_size :]
        self._in_buf[self.fft_size - self.hop_size :] = hop

        windowed = self._in_buf * self._window
        spec = np.fft.rfft(windowed)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag) + 1e-12

        # Estimate late reverberant tail from >=50 ms delayed energy so direct speech stays rich
        delayed_mag2 = self._mag_delay_ring[self._delay_idx]
        decay = 0.84 + 0.08 * wet
        self._reverb_psd = decay * self._reverb_psd + (1.0 - decay) * delayed_mag2
        self._mag_delay_ring[self._delay_idx] = mag2
        self._delay_idx = (self._delay_idx + 1) % self._delay_frames

        # Gently attenuate only decaying late tails while preserving vocal body & air
        reverb_est = (0.25 + 0.55 * wet) * self._reverb_psd
        direct_ratio = np.maximum(mag2 - reverb_est, 0.0) / mag2
        floor = 0.38 - 0.20 * wet
        target_gain = np.clip(direct_ratio, floor, 1.0)
        gain = 0.6 * self._prev_gain + 0.4 * target_gain
        self._prev_gain = gain

        cleaned = np.fft.irfft(spec * gain, n=self.fft_size).astype(np.float32)
        cleaned *= self._window

        self._out_buf += cleaned
        out_hop = self._out_buf[: self.hop_size].copy()
        self._out_buf[: self.fft_size - self.hop_size] = self._out_buf[self.hop_size :]
        self._out_buf[self.fft_size - self.hop_size :] = 0.0
        return out_hop


class ClickSuppressor:
    """
    Real-time keyboard & mouse click suppressor.

    Detects ultra-short (<12 ms) high-crest broadband mechanical impulses using a
    2.2 kHz high-pass sidechain and short-window energy ratio, then applies fast
    micro-ducking on the click transient without smearing normal vocal consonants.
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._hp_sos = butter(2, 2200.0, btype="highpass", fs=sample_rate, output="sos")
        self._hp_zi = sosfilt_zi(self._hp_sos) * 0.0
        self._bg_rms = 1e-4
        self._gain = 1.0

    def reset(self) -> None:
        self._hp_zi = sosfilt_zi(self._hp_sos) * 0.0
        self._bg_rms = 1e-4
        self._gain = 1.0

    def process(self, frame: np.ndarray, sensitivity: float = 60.0) -> np.ndarray:
        sens = float(np.clip(sensitivity / 100.0, 0.0, 1.0))
        if sens <= 0.0 or len(frame) == 0:
            return frame

        hp, self._hp_zi = sosfilt(self._hp_sos, frame, zi=self._hp_zi)
        hp = hp.astype(np.float32, copy=False)

        # Evaluate in 2.5 ms sub-windows (120 samples at 48 kHz)
        sub_len = max(24, int(self.sample_rate * 0.0025))
        out = frame.copy()
        # Higher sensitivity -> lower spike ratio threshold
        spike_thresh = 6.5 - 3.2 * sens  # range ~ 6.5x down to 3.3x
        crest_thresh = 4.6 - 1.4 * sens

        pos = 0
        n = len(frame)
        while pos < n:
            end = min(pos + sub_len, n)
            sub_hp = hp[pos:end]
            sub_full = frame[pos:end]
            abs_hp = np.abs(sub_hp)
            sub_rms = float(np.sqrt(np.mean(sub_hp * sub_hp) + 1e-12))
            sub_peak = float(np.max(abs_hp))
            crest = sub_peak / max(sub_rms, 1e-6)

            full_rms = float(np.sqrt(np.mean(sub_full * sub_full) + 1e-12))
            hf_ratio = sub_rms / max(full_rms, 1e-6)

            # Mechanical click signature: sharp high-frequency spike with high crest
            # and dominant >2.2 kHz energy compared to sustained speech formants
            is_click = (
                sub_rms > self._bg_rms * spike_thresh
                and crest > crest_thresh
                and hf_ratio > 0.58
            )

            if is_click:
                target_gain = max(0.08, 1.0 - 0.88 * sens)
                # Fast micro-attack to suppress the transient
                self._gain = 0.25 * self._gain + 0.75 * target_gain
            else:
                # Slow background tracker only updates on non-click segments
                self._bg_rms = 0.96 * self._bg_rms + 0.04 * sub_rms
                # Fast recovery (~6 ms) so speech right after a click is untouched
                self._gain = 0.55 * self._gain + 0.45 * 1.0

            if self._gain < 0.995:
                out[pos:end] *= self._gain
            pos = end

        return out
