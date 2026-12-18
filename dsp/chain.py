"""
Master 9-Stage Voice Processing Chain orchestrator.

Exact stage order:
  1. Input Gain / Trim + Clipping Indicator
  2. High-Pass Filter (~80 Hz)
  3. AI Noise Suppression (DeepFilterNet / RNNoise / Spectral) + Optional Dereverb & Click Suppression
  4. Gentle Noise Gate / Downward Expander
  5. De-Esser (5-8 kHz)
  6. Parametric EQ (Warmth, Mud Cut, Presence Boost, Air Shelf)
  7. Compressor (3:1, soft knee, auto make-up)
  8. Limiter (-1 dBFS)
  9. Optional Auto-Gain (AGC, -18 LUFS target)

Handles mono and stereo channels cleanly at 48 kHz internal rate, with instant
A/B compare, full bypass, and real-time spectrum/meter snapshots for the UI.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import INTERNAL_SAMPLE_RATE, VoiceChainConfig
from denoiser import (
    BaseDenoiser,
    ClickSuppressor,
    DenoiserStatus,
    SpectralDereverb,
    create_denoiser,
)
from .agc import AgcProcessor
from .compressor import CompressorProcessor
from .deesser import DeEsserProcessor
from .eq import ParametricEqProcessor
from .gate import NoiseGateProcessor
from .highpass import HighPassFilter
from .limiter import LimiterProcessor
from .utils import EPS, db_to_lin, lin_to_db


@dataclass
class ChainMetrics:
    input_peak_db: float = -70.0
    input_rms_db: float = -70.0
    output_peak_db: float = -70.0
    output_rms_db: float = -70.0
    input_clipped: bool = False
    gate_gr_db: float = 0.0
    deesser_gr_db: float = 0.0
    comp_gr_db: float = 0.0
    limiter_gr_db: float = 0.0
    agc_gain_db: float = 0.0
    output_lufs: float = -70.0
    denoiser_engine: str = "none"
    denoiser_fallback_reason: Optional[str] = None
    process_time_ms: float = 0.0
    spectrum_before_db: np.ndarray = field(default_factory=lambda: np.full(128, -90.0, dtype=np.float32))
    spectrum_after_db: np.ndarray = field(default_factory=lambda: np.full(128, -90.0, dtype=np.float32))


class _ChannelDspState:
    """Per-channel stateful DSP instances (1 instance for mono, 2 for stereo)."""

    def __init__(self, sample_rate: int, denoiser: BaseDenoiser) -> None:
        self.highpass = HighPassFilter(sample_rate)
        self.denoiser = denoiser
        self.dereverb = SpectralDereverb(sample_rate)
        self.click_suppressor = ClickSuppressor(sample_rate)
        self.gate = NoiseGateProcessor(sample_rate)
        self.deesser = DeEsserProcessor(sample_rate)
        self.eq = ParametricEqProcessor(sample_rate)
        self.compressor = CompressorProcessor(sample_rate)
        self.limiter = LimiterProcessor(sample_rate)
        self.agc = AgcProcessor(sample_rate)

    def reset(self) -> None:
        self.highpass.reset()
        self.denoiser.reset()
        self.dereverb.reset()
        self.click_suppressor.reset()
        self.gate.reset()
        self.deesser.reset()
        self.eq.reset()
        self.compressor.reset()
        self.limiter.reset()
        self.agc.reset()


class VoiceProcessingChain:
    """
    Thread-safe real-time 9-stage broadcast voice processor at 48 kHz.
    """

    FFT_SIZE = 1024
    SPECTRUM_BINS = 128

    def __init__(
        self,
        config: Optional[VoiceChainConfig] = None,
        sample_rate: int = INTERNAL_SAMPLE_RATE,
        channels: int = 1,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = max(1, min(2, int(channels)))
        self._config_lock = threading.Lock()
        self._config = copy.deepcopy(config) if config else VoiceChainConfig()

        # Denoiser initialization (per channel so stereo keeps independent states)
        self._denoiser_engine_pref = self._config.denoiser.engine
        self._denoiser_status = DenoiserStatus(
            requested_engine=self._denoiser_engine_pref,
            active_engine="none",
            available=False,
        )
        self._channel_states: list[_ChannelDspState] = []
        self._init_channels(self.channels, self._denoiser_engine_pref)

        # Spectrum analyzer rolling rings (mono mixdown for UI display)
        self._spec_ring_in = np.zeros(self.FFT_SIZE, dtype=np.float32)
        self._spec_ring_out = np.zeros(self.FFT_SIZE, dtype=np.float32)
        self._hann = np.hanning(self.FFT_SIZE).astype(np.float32)
        self._log_bin_indices = self._build_log_bin_map()

        self._metrics_lock = threading.Lock()
        self._metrics = ChainMetrics(
            denoiser_engine=self._denoiser_status.active_engine,
            denoiser_fallback_reason=self._denoiser_status.fallback_reason,
        )
        self._clip_hold_until = 0.0
        self._last_fft_time = 0.0
        self._warmup_blocks = 5

    def _build_log_bin_map(self) -> np.ndarray:
        freqs = np.fft.rfftfreq(self.FFT_SIZE, d=1.0 / self.sample_rate)
        target_freqs = np.geomspace(40.0, 20000.0, self.SPECTRUM_BINS)
        idx = np.searchsorted(freqs, target_freqs)
        return np.clip(idx, 1, len(freqs) - 1)

    def _init_channels(self, channels: int, engine_pref: str) -> None:
        # Close previous denoisers cleanly
        for st in self._channel_states:
            st.denoiser.close()

        states = []
        status_final: Optional[DenoiserStatus] = None
        for _ in range(channels):
            denoiser, status = create_denoiser(engine_pref, sample_rate=self.sample_rate)
            status_final = status
            states.append(_ChannelDspState(self.sample_rate, denoiser))

        self._channel_states = states
        if status_final is not None:
            self._denoiser_status = status_final
        self._denoiser_engine_pref = engine_pref

    def set_channels(self, channels: int) -> None:
        channels = max(1, min(2, int(channels)))
        if channels != self.channels:
            self.channels = channels
            with self._config_lock:
                pref = self._config.denoiser.engine
            self._init_channels(channels, pref)

    def update_config(self, new_config: VoiceChainConfig) -> None:
        engine_changed = False
        new_engine = new_config.denoiser.engine
        with self._config_lock:
            if new_engine != self._denoiser_engine_pref:
                engine_changed = True
            self._config = copy.deepcopy(new_config)

        if engine_changed:
            self._init_channels(self.channels, new_engine)
            with self._metrics_lock:
                self._metrics.denoiser_engine = self._denoiser_status.active_engine
                self._metrics.denoiser_fallback_reason = self._denoiser_status.fallback_reason

    def get_config(self) -> VoiceChainConfig:
        with self._config_lock:
            return copy.deepcopy(self._config)

    def get_denoiser_status(self) -> DenoiserStatus:
        return self._denoiser_status

    def get_metrics(self) -> ChainMetrics:
        with self._metrics_lock:
            return copy.copy(self._metrics)

    def reset(self) -> None:
        for st in self._channel_states:
            st.reset()
        self._spec_ring_in.fill(0.0)
        self._spec_ring_out.fill(0.0)
        self._warmup_blocks = 5
        self._clip_hold_until = 0.0

    def process_block(self, audio: np.ndarray) -> np.ndarray:
        """
        Process a block of 48 kHz float32 audio.
        Accepts shape (N,) or (N, C) where C is 1 or 2.
        Returns shape matching input.
        """
        t0 = time.perf_counter()
        was_1d = audio.ndim == 1
        if was_1d:
            block = audio[:, np.newaxis]
        else:
            block = audio

        n_samples, n_ch = block.shape
        if n_samples == 0:
            return audio.astype(np.float32, copy=True)
        if n_ch != self.channels:
            self.set_channels(n_ch)

        with self._config_lock:
            cfg = copy.copy(self._config)

        # Raw input metering (mono mixdown for unified UI meters)
        raw_mono = np.mean(block, axis=1, dtype=np.float32) if n_ch > 1 else block[:, 0]
        in_peak = float(np.max(np.abs(raw_mono))) if n_samples else 0.0
        in_rms = float(np.sqrt(np.mean(raw_mono * raw_mono) + EPS * EPS)) if n_samples else 0.0

        # If full bypass or A/B Compare Raw is active, return unprocessed input (still update meters)
        if cfg.bypass or cfg.compare_raw:
            out_block = block.astype(np.float32, copy=True)
            out_mono = raw_mono
            self._update_meters(
                raw_mono, out_mono, in_peak, in_rms, in_peak, in_rms,
                clipped=(in_peak >= 0.99),
                gate_gr=0.0, deess_gr=0.0, comp_gr=0.0, lim_gr=0.0,
                agc_db=0.0, lufs=-60.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out_block[:, 0] if was_1d else out_block

        out_block = np.empty((n_samples, n_ch), dtype=np.float32)
        in_clipped = in_peak >= 0.99

        gate_gr = 0.0
        deess_gr = 0.0
        comp_gr = 0.0
        lim_gr = 0.0
        agc_db = 0.0
        lufs = -60.0

        for ch in range(n_ch):
            st = self._channel_states[ch]
            x = block[:, ch].astype(np.float32, copy=True)

            # 1. Input gain / trim + clipping indicator
            if cfg.input_gain.enabled and abs(cfg.input_gain.gain_db) > 0.01:
                x *= db_to_lin(cfg.input_gain.gain_db)
            if float(np.max(np.abs(x))) >= 0.99:
                in_clipped = True

            # 2. High-pass filter (~80 Hz)
            x = st.highpass.process(x, cfg.highpass)

            # 3. AI noise suppression + optional click suppression & dereverb
            if cfg.denoiser.enabled:
                if cfg.denoiser.click_suppression_enabled:
                    x = st.click_suppressor.process(x, cfg.denoiser.click_sensitivity)
                x = st.denoiser.process_frame(x, cfg.denoiser.strength)
                if cfg.denoiser.dereverb_enabled:
                    x = st.dereverb.process(x, cfg.denoiser.dereverb_strength)

            # 4. Gentle noise gate / downward expander
            x = st.gate.process(x, cfg.gate)
            gate_gr = max(gate_gr, st.gate.last_gain_reduction_db)

            # 5. De-esser (5-8 kHz)
            x = st.deesser.process(x, cfg.deesser)
            deess_gr = max(deess_gr, st.deesser.last_gain_reduction_db)

            # 6. Parametric EQ
            x = st.eq.process(x, cfg.eq)

            # 7. Compressor (3:1, soft knee, auto make-up)
            x = st.compressor.process(x, cfg.compressor)
            comp_gr = max(comp_gr, st.compressor.last_gain_reduction_db)

            # 8. Limiter (-1 dBFS)
            x = st.limiter.process(x, cfg.limiter)
            lim_gr = max(lim_gr, st.limiter.last_gain_reduction_db)

            # 9. Optional AGC (-18 LUFS target)
            ceil_db = cfg.limiter.ceiling_db if cfg.limiter.enabled else -1.0
            x = st.agc.process(x, cfg.agc, ceiling_db=ceil_db)
            agc_db = st.agc.current_agc_gain_db
            lufs = st.agc.current_lufs

            out_block[:, ch] = x

        out_mono = np.mean(out_block, axis=1, dtype=np.float32) if n_ch > 1 else out_block[:, 0]
        out_peak = float(np.max(np.abs(out_mono))) if n_samples else 0.0
        out_rms = float(np.sqrt(np.mean(out_mono * out_mono) + EPS * EPS)) if n_samples else 0.0

        self._update_meters(
            raw_mono, out_mono, in_peak, in_rms, out_peak, out_rms,
            clipped=in_clipped,
            gate_gr=gate_gr, deess_gr=deess_gr, comp_gr=comp_gr, lim_gr=lim_gr,
            agc_db=agc_db, lufs=lufs,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

        return out_block[:, 0] if was_1d else out_block

    def _push_ring(self, ring: np.ndarray, new_samples: np.ndarray) -> None:
        n = len(new_samples)
        if n >= self.FFT_SIZE:
            ring[:] = new_samples[-self.FFT_SIZE :]
        elif n > 0:
            ring[: self.FFT_SIZE - n] = ring[n:]
            ring[self.FFT_SIZE - n :] = new_samples

    def _compute_spectrum_db(self, ring: np.ndarray) -> np.ndarray:
        mag = np.abs(np.fft.rfft(ring * self._hann)) / (self.FFT_SIZE * 0.5)
        db = 20.0 * np.log10(np.maximum(mag[self._log_bin_indices], 1e-5))
        return np.clip(db, -90.0, 0.0).astype(np.float32)

    def _update_meters(
        self,
        raw_mono: np.ndarray,
        out_mono: np.ndarray,
        in_peak: float,
        in_rms: float,
        out_peak: float,
        out_rms: float,
        clipped: bool,
        gate_gr: float,
        deess_gr: float,
        comp_gr: float,
        lim_gr: float,
        agc_db: float,
        lufs: float,
        elapsed_ms: float,
    ) -> None:
        now = time.monotonic()
        if self._warmup_blocks > 0:
            self._warmup_blocks -= 1
            clipped = False
        if clipped:
            self._clip_hold_until = now + 1.2
        clip_indicator = now < self._clip_hold_until

        self._push_ring(self._spec_ring_in, raw_mono)
        self._push_ring(self._spec_ring_out, out_mono)

        compute_fft = (now - self._last_fft_time) >= 0.030
        spec_in = None
        spec_out = None
        if compute_fft:
            self._last_fft_time = now
            spec_in = self._compute_spectrum_db(self._spec_ring_in)
            spec_out = self._compute_spectrum_db(self._spec_ring_out)

        with self._metrics_lock:
            self._metrics.input_peak_db = max(-70.0, lin_to_db(in_peak))
            self._metrics.input_rms_db = max(-70.0, lin_to_db(in_rms))
            self._metrics.output_peak_db = max(-70.0, lin_to_db(out_peak))
            self._metrics.output_rms_db = max(-70.0, lin_to_db(out_rms))
            self._metrics.input_clipped = clip_indicator
            self._metrics.gate_gr_db = gate_gr
            self._metrics.deesser_gr_db = deess_gr
            self._metrics.comp_gr_db = comp_gr
            self._metrics.limiter_gr_db = lim_gr
            self._metrics.agc_gain_db = agc_db
            self._metrics.output_lufs = lufs
            self._metrics.denoiser_engine = self._denoiser_status.active_engine
            self._metrics.denoiser_fallback_reason = self._denoiser_status.fallback_reason
            self._metrics.process_time_ms = elapsed_ms
            if spec_in is not None and spec_out is not None:
                self._metrics.spectrum_before_db = spec_in
                self._metrics.spectrum_after_db = spec_out
