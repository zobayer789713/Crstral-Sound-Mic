"""
Real-time low-latency audio engine using sounddevice (WASAPI shared/exclusive),
lock-free SPSC ring buffers, automatic 44.1/48 kHz resampling, dedicated DSP worker thread,
sidetone monitoring with feedback detection, and VB-Cable auto-detection.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import soxr  # type: ignore
except ImportError:
    soxr = None

try:
    import sounddevice as sd
except ImportError:
    sd = None  # Handled gracefully for offline unit tests

from config import (
    FRAME_DURATION_MS,
    FRAME_SIZE,
    INTERNAL_SAMPLE_RATE,
    AudioDeviceConfig,
    VoiceChainConfig,
)
from dsp.chain import ChainMetrics, VoiceProcessingChain


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    hostapi_name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: int
    is_wasapi: bool
    is_vb_cable_input: bool
    is_vb_cable_output: bool


@dataclass
class EngineTelemetry:
    running: bool = False
    input_device: str = ""
    output_device: str = ""
    input_sr: int = INTERNAL_SAMPLE_RATE
    output_sr: int = INTERNAL_SAMPLE_RATE
    channels: int = 1
    cpu_usage_pct: float = 0.0
    latency_ms: float = 0.0
    underruns: int = 0
    overruns: int = 0
    wasapi_exclusive: bool = False
    sidetone_active: bool = False
    feedback_warning: Optional[str] = None
    last_error: Optional[str] = None
    metrics: Optional[ChainMetrics] = None


class LockFreeRingBuffer:
    """
    Single-Producer Single-Consumer (SPSC) lock-free ring buffer for 2D float32 audio (frames, channels).

    PortAudio callbacks only read/write pre-allocated NumPy buffers and update integer indices,
    avoiding mutex contention in the real-time OS audio thread.
    """

    def __init__(self, capacity_frames: int, channels: int = 1) -> None:
        self.capacity = int(capacity_frames)
        self.channels = int(channels)
        self._buf = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._write_idx = 0  # Monotonic frame counter
        self._read_idx = 0   # Monotonic frame counter

    def available_read(self) -> int:
        return max(0, self._write_idx - self._read_idx)

    def available_write(self) -> int:
        return max(0, self.capacity - (self._write_idx - self._read_idx))

    def clear(self) -> None:
        self._read_idx = self._write_idx

    def write(self, data: np.ndarray) -> int:
        """Write frames (N, C). Drops oldest/excess if full and returns frames written."""
        n = data.shape[0]
        if n <= 0:
            return 0
        avail = self.available_write()
        if n > avail:
            # Advance read pointer only on overflow? Better for SPSC safety: clip write to avail
            n = avail
        if n <= 0:
            return 0

        w_pos = self._write_idx % self.capacity
        first = min(n, self.capacity - w_pos)
        self._buf[w_pos : w_pos + first, :] = data[:first, :]
        rem = n - first
        if rem > 0:
            self._buf[0:rem, :] = data[first : first + rem, :]

        # Store release semantics in CPython (single int rebind)
        self._write_idx += n
        return n

    def read(self, frames: int, out: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
        """Read up to `frames` into `out` (or a new array). Returns (array, count_read)."""
        if out is None:
            out = np.zeros((frames, self.channels), dtype=np.float32)
        avail = self.available_read()
        to_read = min(frames, avail)
        if to_read <= 0:
            return out, 0

        r_pos = self._read_idx % self.capacity
        first = min(to_read, self.capacity - r_pos)
        out[:first, :] = self._buf[r_pos : r_pos + first, :]
        rem = to_read - first
        if rem > 0:
            out[first:to_read, :] = self._buf[0:rem, :]

        self._read_idx += to_read
        return out, to_read


class FastStreamResampler:
    """
    Ultra-low-CPU stateful streaming resampler for real-time 10 ms audio blocks.
    Uses libsoxr (C-accelerated) when available, falling back to phase-continuous
    vectorized NumPy linear interpolation (~0.02 ms per 10 ms frame).
    """

    def __init__(self, src_sr: int, dst_sr: int, channels: int = 1) -> None:
        self.src_sr = int(src_sr)
        self.dst_sr = int(dst_sr)
        self.channels = int(channels)
        self._soxr_stream = None
        self._prev_tail: Optional[np.ndarray] = None

        if self.src_sr != self.dst_sr and soxr is not None:
            try:
                self._soxr_stream = soxr.ResampleStream(
                    self.src_sr,
                    self.dst_sr,
                    self.channels,
                    dtype="float32",
                    quality="MQ",
                )
            except Exception:
                self._soxr_stream = None

    def process(self, block: np.ndarray) -> np.ndarray:
        if self.src_sr == self.dst_sr or len(block) == 0:
            return block

        if self._soxr_stream is not None:
            out = np.asarray(self._soxr_stream.resample_chunk(block, last=False), dtype=np.float32)
            if out.ndim == 1:
                out = out.reshape(-1, block.shape[1])
            return out

        # Zero-overhead vectorized phase-continuous interpolation fallback
        n_in = block.shape[0]
        n_out = max(1, int(round(n_in * (self.dst_sr / self.src_sr))))
        if self._prev_tail is None:
            src = block
            x_old = np.arange(n_in, dtype=np.float32)
            x_new = np.linspace(0.0, max(0.0, n_in - 1.0), n_out, endpoint=False, dtype=np.float32)
        else:
            src = np.vstack([self._prev_tail, block])
            x_old = np.arange(n_in + 1, dtype=np.float32)
            x_new = np.linspace(1.0, float(n_in), n_out, endpoint=False, dtype=np.float32)
        self._prev_tail = block[-1:, :].copy()

        out = np.empty((n_out, block.shape[1]), dtype=np.float32)
        for ch in range(block.shape[1]):
            out[:, ch] = np.interp(x_new, x_old, src[:, ch]).astype(np.float32, copy=False)
        return out


def _resample_block(block: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Fast one-shot resampling helper (used by test scripts and calibration)."""
    if src_sr == dst_sr or len(block) == 0:
        return block
    if soxr is not None:
        return np.asarray(soxr.resample(block, src_sr, dst_sr, quality="HQ"), dtype=np.float32)
    n_in = block.shape[0]
    n_out = max(1, int(round(n_in * (dst_sr / src_sr))))
    x_old = np.arange(n_in, dtype=np.float32)
    x_new = np.linspace(0.0, max(0.0, n_in - 1.0), n_out, endpoint=False, dtype=np.float32)
    out = np.empty((n_out, block.shape[1]), dtype=np.float32)
    for ch in range(block.shape[1]):
        out[:, ch] = np.interp(x_new, x_old, block[:, ch]).astype(np.float32, copy=False)
    return out


def _is_vb_cable_name(lower_name: str) -> bool:
    return (
        "vb-audio" in lower_name
        or "virtual cable" in lower_name
        or "cable input" in lower_name
        or "cable output" in lower_name
    )


def list_audio_devices(
    refresh_portaudio: bool = False,
) -> Tuple[List[AudioDeviceInfo], List[AudioDeviceInfo], bool]:
    """
    Query available input and output audio devices.
    Prefers Windows WASAPI host API when available, and falls back to MME/DirectSound
    for VB-Audio Virtual Cable if WASAPI does not expose it.
    Only pass refresh_portaudio=True when all audio streams are stopped.
    Returns (input_devices, output_devices, vb_cable_detected).
    """
    if sd is None:
        return [], [], False

    if refresh_portaudio:
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception:
        return [], [], False

    wasapi_indices = {
        idx
        for idx, api in enumerate(hostapis)
        if "wasapi" in str(api.get("name", "")).lower()
    }

    inputs: List[AudioDeviceInfo] = []
    outputs: List[AudioDeviceInfo] = []
    vb_cable_detected = False

    def _collect(only_wasapi: bool, only_vb_missing: bool) -> None:
        nonlocal vb_cable_detected
        for idx, dev in enumerate(devices):
            host_idx = int(dev.get("hostapi", -1))
            host_name = str(hostapis[host_idx].get("name", "")) if 0 <= host_idx < len(hostapis) else ""
            is_wasapi = host_idx in wasapi_indices
            if only_wasapi and wasapi_indices and not is_wasapi:
                continue

            name = str(dev.get("name", f"Device {idx}"))
            lower_name = name.lower()
            is_vb_device = _is_vb_cable_name(lower_name)
            if only_vb_missing:
                if not is_vb_device or "wdm-ks" in host_name.lower():
                    continue

            max_in = int(dev.get("max_input_channels", 0))
            max_out = int(dev.get("max_output_channels", 0))
            is_vb_in = max_out > 0 and (
                "cable input" in lower_name
                or (("vb-audio" in lower_name or "virtual cable" in lower_name) and "cable output" not in lower_name)
            )
            is_vb_out = max_in > 0 and (
                "cable output" in lower_name
                or (("vb-audio" in lower_name or "virtual cable" in lower_name) and "cable input" not in lower_name)
            )

            if is_vb_in:
                vb_cable_detected = True

            info = AudioDeviceInfo(
                index=idx,
                name=name,
                hostapi_name=host_name,
                max_input_channels=max_in,
                max_output_channels=max_out,
                default_samplerate=int(round(float(dev.get("default_samplerate", 48000)))),
                is_wasapi=is_wasapi,
                is_vb_cable_input=is_vb_in,
                is_vb_cable_output=is_vb_out,
            )

            if info.max_input_channels > 0 and not any(d.index == info.index for d in inputs):
                inputs.append(info)
            if info.max_output_channels > 0 and not any(d.index == info.index for d in outputs):
                outputs.append(info)

    _collect(only_wasapi=True, only_vb_missing=False)
    # If WASAPI missed VB-Cable (common if VB-Cable endpoint is only exposed on DirectSound/MME), add it cleanly
    if not vb_cable_detected:
        _collect(only_wasapi=False, only_vb_missing=True)

    return inputs, outputs, vb_cable_detected


def pick_default_devices(
    inputs: List[AudioDeviceInfo],
    outputs: List[AudioDeviceInfo],
    saved_in: Optional[str] = None,
    saved_out: Optional[str] = None,
) -> Tuple[Optional[AudioDeviceInfo], Optional[AudioDeviceInfo]]:
    """Select saved devices if present, else smart defaults (External Mic -> CABLE Input)."""
    chosen_in: Optional[AudioDeviceInfo] = None
    chosen_out: Optional[AudioDeviceInfo] = None

    if saved_in:
        for d in inputs:
            if d.name == saved_in:
                chosen_in = d
                break
    if chosen_in is None and inputs:
        # Prefer external USB/XLR/Audio Interface/Headset mics over internal array or VB-Cable
        non_virtual = [d for d in inputs if not d.is_vb_cable_output]
        external_kw = ("usb", "yeti", "rode", "shure", "focusrite", "scarlett", "behringer", "steinberg", "motu", "elgato", "wave", "quadcast", "fifine", "samson", "audio-technica", "headset", "xlr", "condenser")
        for d in non_virtual:
            if any(k in d.name.lower() for k in external_kw):
                chosen_in = d
                break
        if chosen_in is None:
            chosen_in = non_virtual[0] if non_virtual else inputs[0]

    if saved_out:
        for d in outputs:
            if d.name == saved_out:
                chosen_out = d
                break
    if chosen_out is None and outputs:
        vb_outputs = [d for d in outputs if d.is_vb_cable_input]
        if vb_outputs:
            # Prefer standard 2ch CABLE Input / Speakers (VB-Audio) over 16 Ch endpoint
            vb_outputs.sort(
                key=lambda d: (
                    "16 ch" in d.name.lower() or "16ch" in d.name.lower(),
                    "cable input" not in d.name.lower(),
                    d.max_output_channels > 2,
                )
            )
            chosen_out = vb_outputs[0]
        if chosen_out is None:
            chosen_out = outputs[0]

    return chosen_in, chosen_out


class AudioEngine:
    """
    Manages real-time WASAPI capture, lock-free buffering, 48 kHz DSP worker thread,
    virtual-mic playback, and optional low-latency sidetone monitoring.
    """

    def __init__(self, chain: VoiceProcessingChain) -> None:
        self.chain = chain
        self._device_cfg = AudioDeviceConfig()
        self._running = False
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._in_stream = None
        self._out_stream = None
        self._mon_stream = None

        self._in_ring: Optional[LockFreeRingBuffer] = None
        self._out_ring: Optional[LockFreeRingBuffer] = None
        self._mon_ring: Optional[LockFreeRingBuffer] = None

        self._in_sr = INTERNAL_SAMPLE_RATE
        self._out_sr = INTERNAL_SAMPLE_RATE
        self._mon_sr = INTERNAL_SAMPLE_RATE
        self._channels = 1

        # Telemetry
        self._telemetry_lock = threading.Lock()
        self._telemetry = EngineTelemetry()
        self._underruns = 0
        self._overruns = 0
        self._cpu_ema = 0.0
        self._input_latency_ms = 0.0
        self._output_latency_ms = 0.0

        # Calibration tap (raw 48 kHz mono samples)
        self._cal_lock = threading.Lock()
        self._cal_active = False
        self._cal_samples: List[np.ndarray] = []

        # Feedback warning detector when sidetone is enabled
        self._feedback_score = 0
        self._feedback_warning: Optional[str] = None
        self._status_callback: Optional[Callable[[EngineTelemetry], None]] = None

    def set_status_callback(self, cb: Optional[Callable[[EngineTelemetry], None]]) -> None:
        self._status_callback = cb

    def is_running(self) -> bool:
        return self._running

    def start_calibration_capture(self) -> None:
        with self._cal_lock:
            self._cal_samples = []
            self._cal_active = True

    def stop_calibration_capture(self) -> np.ndarray:
        with self._cal_lock:
            self._cal_active = False
            if not self._cal_samples:
                return np.zeros(0, dtype=np.float32)
            data = np.concatenate(self._cal_samples)
            self._cal_samples = []
            return data

    def update_device_settings(self, cfg: AudioDeviceConfig) -> None:
        """Live-update non-structural settings like sidetone volume / enablement."""
        self._device_cfg.sidetone_enabled = cfg.sidetone_enabled
        self._device_cfg.sidetone_volume = float(np.clip(cfg.sidetone_volume, 0.0, 1.0))
        if not cfg.sidetone_enabled:
            self._feedback_score = 0
            self._feedback_warning = None

    def _find_device_by_name(self, name: Optional[str], is_input: bool) -> Optional[AudioDeviceInfo]:
        inputs, outputs, _ = list_audio_devices()
        pool = inputs if is_input else outputs
        if name:
            for d in pool:
                if d.name == name:
                    return d
        in_def, out_def = pick_default_devices(inputs, outputs)
        return in_def if is_input else out_def

    def _choose_stream_sr(self, dev: AudioDeviceInfo, is_input: bool, exclusive: bool) -> int:
        assert sd is not None
        candidates = [INTERNAL_SAMPLE_RATE, dev.default_samplerate, 44100, 96000]
        seen = set()
        ordered = []
        for sr in candidates:
            if sr and sr not in seen:
                seen.add(sr)
                ordered.append(sr)

        ch = 1 if (is_input and not self._device_cfg.prefer_stereo_if_available) else min(2, dev.max_input_channels if is_input else dev.max_output_channels)
        ch = max(1, ch)
        extra = None
        if exclusive and dev.is_wasapi and hasattr(sd, "WasapiSettings"):
            extra = sd.WasapiSettings(exclusive=True)

        for sr in ordered:
            try:
                if is_input:
                    sd.check_input_settings(device=dev.index, channels=ch, samplerate=sr, dtype="float32", extra_settings=extra)
                else:
                    sd.check_output_settings(device=dev.index, channels=ch, samplerate=sr, dtype="float32", extra_settings=extra)
                return sr
            except Exception:
                continue
        return dev.default_samplerate or INTERNAL_SAMPLE_RATE

    def start(self, dev_cfg: AudioDeviceConfig) -> Tuple[bool, Optional[str]]:
        """Start capture, DSP worker thread, virtual mic output, and optional sidetone."""
        if sd is None:
            err = "sounddevice is not installed. Run: pip install -r requirements.txt"
            self._set_error(err)
            return False, err

        self.stop()
        self._device_cfg = dev_cfg

        inputs, outputs, _ = list_audio_devices(refresh_portaudio=False)
        in_dev = None
        if dev_cfg.input_device_name:
            in_dev = next((d for d in inputs if d.name == dev_cfg.input_device_name), None)
        out_dev = None
        if dev_cfg.output_device_name:
            out_dev = next((d for d in outputs if d.name == dev_cfg.output_device_name), None)
        if in_dev is None or out_dev is None:
            def_in, def_out = pick_default_devices(inputs, outputs)
            in_dev = in_dev or def_in
            out_dev = out_dev or def_out

        if in_dev is None or out_dev is None:
            err = "No input or output audio device available."
            self._set_error(err)
            return False, err

        if in_dev.is_vb_cable_output and out_dev.is_vb_cable_input:
            err = "Input and Output cannot both be VB-Cable (would create an audio feedback loop)."
            self._set_error(err)
            return False, err

        channels = 2 if (dev_cfg.prefer_stereo_if_available and in_dev.max_input_channels >= 2) else 1
        self._channels = channels
        self.chain.set_channels(channels)
        self.chain.reset()

        warning_msg: Optional[str] = None
        if in_dev.is_vb_cable_output:
            warning_msg = (
                "Input Microphone is set to 'CABLE Output (VB-Audio Virtual Cable)'. "
                "Please select your physical microphone in 'Input Microphone' and 'Speakers (VB-Audio Virtual Cable)' in 'Virtual Mic Output'."
            )
        exclusive = bool(dev_cfg.wasapi_exclusive)

        in_sr = self._choose_stream_sr(in_dev, is_input=True, exclusive=exclusive)
        out_sr = self._choose_stream_sr(out_dev, is_input=False, exclusive=exclusive)
        self._in_sr = in_sr
        self._out_sr = out_sr

        # Pre-allocate lock-free ring buffers and seed 25 ms jitter cushion BEFORE
        # starting output callbacks so 44.1->48 kHz resampler priming never triggers startup XRuns.
        in_cap = int(in_sr * 0.25)
        out_cap = int(out_sr * 0.16)
        self._in_ring = LockFreeRingBuffer(in_cap, channels)
        self._out_ring = LockFreeRingBuffer(out_cap, channels)
        pre_seed = np.zeros((max(64, int(round(out_sr * 0.025))), channels), dtype=np.float32)
        self._out_ring.write(pre_seed)

        in_block = max(64, int(round(in_sr * (dev_cfg.block_size_ms / 1000.0))))
        out_block = max(64, int(round(out_sr * (dev_cfg.block_size_ms / 1000.0))))

        def _make_extra(is_wasapi: bool, use_excl: bool):
            if use_excl and is_wasapi and hasattr(sd, "WasapiSettings"):
                return sd.WasapiSettings(exclusive=True)
            return None

        # Open & start input/output streams BEFORE starting worker thread.
        # In WASAPI shared mode, blocksize=0 avoids PortAudio rechunking overhead when
        # mic (44.1 kHz) and virtual cable (48 kHz) run on different hardware periods.
        attempts = (
            [
                (in_block, out_block, "low", True),
                (0, 0, "low", False),
                (0, 0, None, False),
            ]
            if exclusive
            else [
                (0, 0, "low", False),
                (in_block, out_block, "low", False),
                (0, 0, None, False),
            ]
        )
        last_exc: Optional[Exception] = None
        started_ok = False
        for blk_in, blk_out, lat_mode, use_excl in attempts:
            try:
                cur_in_sr = in_sr if use_excl == exclusive else self._choose_stream_sr(in_dev, is_input=True, exclusive=use_excl)
                cur_out_sr = out_sr if use_excl == exclusive else self._choose_stream_sr(out_dev, is_input=False, exclusive=use_excl)
                self._in_sr = cur_in_sr
                self._out_sr = cur_out_sr
                self._in_stream, self._out_stream = self._open_streams(
                    in_dev, out_dev, cur_in_sr, cur_out_sr, blk_in, blk_out, channels,
                    _make_extra(in_dev.is_wasapi, use_excl),
                    _make_extra(out_dev.is_wasapi, use_excl),
                    latency=lat_mode,
                )
                self._in_stream.start()
                self._out_stream.start()
                if exclusive and not use_excl:
                    exclusive = False
                    warning_msg = "WASAPI exclusive mode unavailable; switched to shared mode."
                started_ok = True
                break
            except Exception as exc:
                last_exc = exc
                for s in (self._in_stream, self._out_stream):
                    if s is not None:
                        try:
                            s.stop()
                            s.close()
                        except Exception:
                            pass
                self._in_stream = None
                self._out_stream = None

        if not started_ok:
            err = f"Audio stream failed to start (In: '{in_dev.name}', Out: '{out_dev.name}'): {last_exc}"
            self._set_error(err)
            return False, err

        # Optional sidetone monitoring stream (non-fatal if monitor device e.g. S/PDIF fails)
        if dev_cfg.sidetone_enabled:
            self._start_sidetone_stream(dev_cfg.monitor_device_name, out_dev, channels, outputs)
            if self._mon_stream is not None:
                try:
                    self._mon_stream.start()
                except Exception as mon_exc:
                    try:
                        self._mon_stream.close()
                    except Exception:
                        pass
                    self._mon_stream = None
                    self._mon_ring = None
                    mon_warn = f"Sidetone monitor failed to start ({mon_exc}). Choose your headphones/speakers in Monitor device."
                    warning_msg = f"{warning_msg} | {mon_warn}" if warning_msg else mon_warn

        self._underruns = 0
        self._overruns = 0
        self._cpu_ema = 0.0
        self._feedback_score = 0
        self._feedback_warning = self._check_sidetone_risk(dev_cfg, out_dev)

        self._input_latency_ms = float(getattr(self._in_stream, "latency", 0.01)) * 1000.0
        self._output_latency_ms = float(getattr(self._out_stream, "latency", 0.01)) * 1000.0

        self._stop_event.clear()
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._dsp_worker_loop,
            name="CrystalClearVoice-DSP",
            daemon=True,
        )
        self._worker_thread.start()

        with self._telemetry_lock:
            self._telemetry = EngineTelemetry(
                running=True,
                input_device=in_dev.name,
                output_device=out_dev.name,
                input_sr=self._in_sr,
                output_sr=self._out_sr,
                channels=channels,
                wasapi_exclusive=exclusive,
                sidetone_active=dev_cfg.sidetone_enabled and self._mon_stream is not None,
                feedback_warning=self._feedback_warning,
                last_error=warning_msg,
            )
        return True, warning_msg

    def _open_streams(
        self,
        in_dev: AudioDeviceInfo,
        out_dev: AudioDeviceInfo,
        in_sr: int,
        out_sr: int,
        in_block: int,
        out_block: int,
        channels: int,
        in_extra,
        out_extra,
        latency: Optional[str] = "low",
    ):
        assert sd is not None
        out_ch = min(channels, out_dev.max_output_channels)
        stream_out_ch = 2 if (out_dev.max_output_channels >= 2 and channels == 1) else out_ch

        def input_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                if getattr(status, "input_overflow", False):
                    self._overruns += 1
            if self._in_ring is not None:
                written = self._in_ring.write(indata[:, :channels])
                if written < frames:
                    self._overruns += 1

        def output_callback(outdata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                if getattr(status, "output_underflow", False):
                    self._underruns += 1
            if self._out_ring is None:
                outdata.fill(0.0)
                return
            buf, read_n = self._out_ring.read(frames)
            if read_n < frames:
                self._underruns += 1
                buf[read_n:, :] = 0.0
            if stream_out_ch == channels:
                outdata[:] = buf
            elif stream_out_ch == 2 and channels == 1:
                outdata[:, 0] = buf[:, 0]
                outdata[:, 1] = buf[:, 0]
            else:
                outdata[:, :channels] = buf

        in_stream = sd.InputStream(
            device=in_dev.index,
            channels=channels,
            samplerate=in_sr,
            blocksize=in_block,
            dtype="float32",
            latency=latency,
            callback=input_callback,
            extra_settings=in_extra,
        )
        out_stream = sd.OutputStream(
            device=out_dev.index,
            channels=stream_out_ch,
            samplerate=out_sr,
            blocksize=out_block,
            dtype="float32",
            latency=latency,
            callback=output_callback,
            extra_settings=out_extra,
        )
        return in_stream, out_stream

    def _start_sidetone_stream(
        self,
        monitor_name: Optional[str],
        primary_out: AudioDeviceInfo,
        channels: int,
        outputs: List[AudioDeviceInfo],
    ) -> None:
        assert sd is not None
        mon_dev: Optional[AudioDeviceInfo] = None
        if monitor_name:
            for d in outputs:
                if d.name == monitor_name:
                    mon_dev = d
                    break
        if mon_dev is None:
            # Pick a real non-VB-Cable playback device (prefer Headphones/Speakers over S/PDIF)
            candidates = [d for d in outputs if not d.is_vb_cable_input and d.index != primary_out.index]
            candidates.sort(key=lambda d: ("s/pdif" in d.name.lower() or "spdif" in d.name.lower()))
            if candidates:
                mon_dev = candidates[0]
        if mon_dev is None:
            return
        if mon_dev.index == primary_out.index:
            # Same physical output device for both primary output and monitor creates delayed double-voice echo
            return

        self._mon_sr = mon_dev.default_samplerate or INTERNAL_SAMPLE_RATE
        self._mon_ring = LockFreeRingBuffer(int(self._mon_sr * 0.25), channels)
        mon_ch = 2 if (mon_dev.max_output_channels >= 2 and channels == 1) else min(channels, mon_dev.max_output_channels)
        mon_block = max(64, int(round(self._mon_sr * 0.01)))

        def mon_callback(outdata: np.ndarray, frames: int, time_info, status) -> None:
            if not self._device_cfg.sidetone_enabled or self._mon_ring is None:
                outdata.fill(0.0)
                return
            buf, read_n = self._mon_ring.read(frames)
            if read_n < frames:
                buf[read_n:, :] = 0.0
            vol = self._device_cfg.sidetone_volume
            if vol != 1.0:
                buf *= vol
            if mon_ch == channels:
                outdata[:] = buf
            elif mon_ch == 2 and channels == 1:
                outdata[:, 0] = buf[:, 0]
                outdata[:, 1] = buf[:, 0]

        for blk in (mon_block, 0):
            try:
                self._mon_stream = sd.OutputStream(
                    device=mon_dev.index,
                    channels=mon_ch,
                    samplerate=self._mon_sr,
                    blocksize=blk,
                    dtype="float32",
                    latency="low" if blk else None,
                    callback=mon_callback,
                )
                return
            except Exception:
                self._mon_stream = None
        self._mon_ring = None

    def _check_sidetone_risk(self, dev_cfg: AudioDeviceConfig, primary_out: AudioDeviceInfo) -> Optional[str]:
        if not dev_cfg.sidetone_enabled:
            return None
        mon_name = (dev_cfg.monitor_device_name or "").lower()
        if any(k in mon_name for k in ("speaker", "realtek", "hdmi", "display", "monitor")):
            return "Acoustic feedback risk: Sidetone monitor looks like speakers. Use headphones to avoid echo/howling!"
        if dev_cfg.sidetone_volume > 0.75:
            return "High sidetone volume (>75%) may cause mic bleed or echo if using open-back headphones."
        return None

    def _dsp_worker_loop(self) -> None:
        """
        Dedicated processing thread: pulls 10 ms blocks from lock-free input ring,
        resamples to 48 kHz if needed, runs 9-stage DSP chain, resamples to output SR,
        and pushes into output & sidetone rings.
        """
        in_chunk_size = max(32, int(round(self._in_sr * (FRAME_DURATION_MS / 1000.0))))
        read_buf = np.zeros((in_chunk_size, self._channels), dtype=np.float32)

        in_resampler = FastStreamResampler(self._in_sr, INTERNAL_SAMPLE_RATE, self._channels)
        out_resampler = FastStreamResampler(INTERNAL_SAMPLE_RATE, self._out_sr, self._channels)
        mon_resampler = FastStreamResampler(INTERNAL_SAMPLE_RATE, self._mon_sr, self._channels)

        work_accum = np.zeros((0, self._channels), dtype=np.float32)
        max_out_fill = int(self._out_sr * 0.09)

        while not self._stop_event.is_set():
            try:
                if self._in_ring is None:
                    break

                if self._in_ring.available_read() < in_chunk_size:
                    time.sleep(0.001)
                    continue

                raw_in, count = self._in_ring.read(in_chunk_size, read_buf)
                if count < in_chunk_size:
                    continue

                t0 = time.perf_counter()

                # Resample input -> 48 kHz internal rate if device is 44.1 / 96 kHz
                work = in_resampler.process(raw_in)
                if work.shape[0] == 0:
                    continue

                if work_accum.shape[0] == 0 and work.shape[0] == FRAME_SIZE:
                    frame_48k = work
                else:
                    work_accum = np.vstack([work_accum, work]) if work_accum.shape[0] > 0 else work
                    if work_accum.shape[0] < FRAME_SIZE:
                        continue
                    frame_48k = work_accum[:FRAME_SIZE]
                    work_accum = work_accum[FRAME_SIZE:]

                # Feed calibration tap if wizard is recording
                if self._cal_active:
                    mono_cal = np.mean(frame_48k, axis=1, dtype=np.float32) if frame_48k.shape[1] > 1 else frame_48k[:, 0].copy()
                    with self._cal_lock:
                        if self._cal_active:
                            self._cal_samples.append(mono_cal)

                # Run 9-stage voice chain at exact 48 kHz / 480-sample frame
                if self._channels == 1:
                    proc_1d = self.chain.process_block(frame_48k[:, 0])
                    proc = proc_1d[:, np.newaxis]
                else:
                    proc = self.chain.process_block(frame_48k)

                # Resample 48 kHz -> output virtual mic rate
                out_block = out_resampler.process(proc)
                if out_block.shape[0] > 0 and self._out_ring is not None:
                    if self._out_ring.available_read() < max_out_fill:
                        self._out_ring.write(out_block)

                # Sidetone monitoring push + oscillation/feedback spike check
                if self._device_cfg.sidetone_enabled and self._mon_ring is not None:
                    mon_block = mon_resampler.process(proc)
                    if mon_block.shape[0] > 0:
                        self._mon_ring.write(mon_block)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                cpu_pct = (elapsed_ms / FRAME_DURATION_MS) * 100.0
                self._cpu_ema = 0.85 * self._cpu_ema + 0.15 * cpu_pct

                metrics = self.chain.get_metrics()

                # Dynamic feedback howl detector when sidetone is active
                fb_warn = self._feedback_warning
                if self._device_cfg.sidetone_enabled:
                    if metrics.input_peak_db > -2.0 and metrics.output_peak_db > -3.0:
                        self._feedback_score = min(30, self._feedback_score + 2)
                    else:
                        self._feedback_score = max(0, self._feedback_score - 1)
                    if self._feedback_score >= 12:
                        fb_warn = "Sustained loud loop detected! Lower sidetone volume or use closed-back headphones."

                # Compute total pipeline latency (hardware in + 10ms DSP frame + ring buffer + hardware out)
                ring_ms = (
                    ((self._in_ring.available_read() / self._in_sr) * 1000.0)
                    + ((self._out_ring.available_read() / self._out_sr) * 1000.0 if self._out_ring else 0.0)
                )
                total_lat = self._input_latency_ms + FRAME_DURATION_MS + min(ring_ms, 20.0) + self._output_latency_ms

                # Check stream health (unplugged device detection)
                stream_err = None
                if self._in_stream is not None and not self._in_stream.active:
                    stream_err = "Input microphone disconnected or stream stopped."
                elif self._out_stream is not None and not self._out_stream.active:
                    stream_err = "Output audio device disconnected or stream stopped."

                with self._telemetry_lock:
                    self._telemetry.cpu_usage_pct = self._cpu_ema
                    self._telemetry.latency_ms = total_lat
                    self._telemetry.underruns = self._underruns
                    self._telemetry.overruns = self._overruns
                    self._telemetry.feedback_warning = fb_warn
                    self._telemetry.metrics = metrics
                    if stream_err:
                        self._telemetry.last_error = stream_err

                if stream_err:
                    self._running = False
                    break

            except Exception as exc:
                self._set_error(f"Audio processing error: {exc}")
                self._running = False
                break

        if self._status_callback is not None:
            self._status_callback(self.get_telemetry())

    def _set_error(self, msg: str) -> None:
        with self._telemetry_lock:
            self._telemetry.last_error = msg
            self._telemetry.running = False

    def get_telemetry(self) -> EngineTelemetry:
        with self._telemetry_lock:
            t = EngineTelemetry(
                running=self._running,
                input_device=self._telemetry.input_device,
                output_device=self._telemetry.output_device,
                input_sr=self._telemetry.input_sr,
                output_sr=self._telemetry.output_sr,
                channels=self._telemetry.channels,
                cpu_usage_pct=self._telemetry.cpu_usage_pct,
                latency_ms=self._telemetry.latency_ms,
                underruns=self._telemetry.underruns,
                overruns=self._telemetry.overruns,
                wasapi_exclusive=self._telemetry.wasapi_exclusive,
                sidetone_active=self._telemetry.sidetone_active,
                feedback_warning=self._telemetry.feedback_warning,
                last_error=self._telemetry.last_error,
                metrics=self.chain.get_metrics(),
            )
            return t

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None

        for stream in (self._in_stream, self._out_stream, self._mon_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._in_stream = None
        self._out_stream = None
        self._mon_stream = None
        with self._telemetry_lock:
            self._telemetry.running = False
