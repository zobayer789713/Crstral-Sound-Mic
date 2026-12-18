"""
RNNoise lightweight offline denoiser wrapper (48 kHz, 480-sample / 10 ms frames).

Supports:
  1. pyrnnoise (pip install pyrnnoise)
  2. rnnoise_wrapper (pip install rnnoise-wrapper)
  3. Direct ctypes binding to a local rnnoise.dll / librnnoise.so
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .base import BaseDenoiser

RNNOISE_FRAME_SIZE = 480  # 10 ms at 48 kHz


class _CtypesRNNoise:
    """Minimal ctypes wrapper for native rnnoise shared library."""

    def __init__(self, lib_path: Path) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        self.lib.rnnoise_create.restype = ctypes.c_void_p
        self.lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        self.lib.rnnoise_destroy.restype = None
        self.lib.rnnoise_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.rnnoise_process_frame.restype = ctypes.c_float
        self.state = self.lib.rnnoise_create(None)
        if not self.state:
            raise RuntimeError("rnnoise_create returned NULL")

    def process_480(self, frame_480: np.ndarray) -> np.ndarray:
        # RNNoise native API expects float32 scaled to int16 range [-32768, 32767]
        scaled = np.ascontiguousarray(frame_480 * 32767.0, dtype=np.float32)
        out = np.empty(RNNOISE_FRAME_SIZE, dtype=np.float32)
        in_ptr = scaled.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.lib.rnnoise_process_frame(self.state, out_ptr, in_ptr)
        return (out / 32767.0).astype(np.float32, copy=False)

    def reset(self) -> None:
        if self.state:
            self.lib.rnnoise_destroy(self.state)
        self.state = self.lib.rnnoise_create(None)

    def close(self) -> None:
        if self.state:
            self.lib.rnnoise_destroy(self.state)
            self.state = None


class RNNoiseDenoiser(BaseDenoiser):
    """
    Lightweight RNNoise denoiser operating strictly at 48 kHz in 10 ms (480-sample) chunks.
    """

    name = "rnnoise"

    def __init__(self, sample_rate: int = 48000) -> None:
        if sample_rate != 48000:
            raise ValueError("RNNoise requires 48000 Hz sample rate.")
        self.sample_rate = sample_rate
        self._backend_kind: Optional[str] = None
        self._backend: Any = None
        self._pyrnnoise_needs_2d: bool = False
        self._vad_prob: float = 0.0

    def load(self) -> None:
        # 1. Try pyrnnoise
        try:
            import pyrnnoise  # type: ignore

            backend = pyrnnoise.RNNoise(sample_rate=48000)
            probe = np.zeros(RNNOISE_FRAME_SIZE, dtype=np.int16)
            needs_2d = False
            try:
                list(backend.denoise_chunk(probe))
            except Exception:
                list(backend.denoise_chunk(probe[np.newaxis, :]))
                needs_2d = True
            self._backend = pyrnnoise.RNNoise(sample_rate=48000)
            self._pyrnnoise_needs_2d = needs_2d
            self._backend_kind = "pyrnnoise"
            return
        except Exception:
            pass

        # 2. Try rnnoise_wrapper
        try:
            from rnnoise_wrapper import RNNoise as WrapperRNNoise  # type: ignore

            self._backend = WrapperRNNoise()
            self._backend_kind = "wrapper"
            return
        except Exception:
            pass

        # 3. Try local rnnoise.dll / librnnoise.so next to app or in models/
        search_dirs = [Path(__file__).resolve().parent.parent, Path.cwd()]
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            search_dirs.insert(0, Path(getattr(sys, "_MEIPASS")))

        lib_names = ["rnnoise.dll", "librnnoise.dll"] if sys.platform == "win32" else ["librnnoise.so"]
        for directory in search_dirs:
            for lib_name in lib_names:
                candidate = directory / lib_name
                if candidate.exists():
                    self._backend = _CtypesRNNoise(candidate)
                    self._backend_kind = "ctypes"
                    return

        raise RuntimeError("No RNNoise backend found (install pyrnnoise or provide rnnoise.dll).")

    def reset(self) -> None:
        if self._backend_kind == "pyrnnoise":
            try:
                import pyrnnoise  # type: ignore

                self._backend = pyrnnoise.RNNoise(sample_rate=48000)
            except Exception:
                pass
        elif self._backend_kind == "ctypes" and self._backend is not None:
            self._backend.reset()

    def close(self) -> None:
        if self._backend_kind == "ctypes" and self._backend is not None:
            self._backend.close()
            self._backend = None

    def process_frame(self, frame: np.ndarray, strength: float = 85.0) -> np.ndarray:
        if self._backend is None:
            return frame

        wet = float(np.clip(strength / 100.0, 0.0, 1.0))
        if wet <= 0.0:
            return frame

        in_f = np.asarray(frame, dtype=np.float32)
        n = len(in_f)
        out = np.empty(n, dtype=np.float32)

        pos = 0
        while pos < n:
            chunk = in_f[pos : pos + RNNOISE_FRAME_SIZE]
            if len(chunk) < RNNOISE_FRAME_SIZE:
                padded = np.zeros(RNNOISE_FRAME_SIZE, dtype=np.float32)
                padded[: len(chunk)] = chunk
                proc = self._process_480(padded)[: len(chunk)]
            else:
                proc = self._process_480(chunk)
            out[pos : pos + len(chunk)] = proc
            pos += RNNOISE_FRAME_SIZE

        if wet < 0.999:
            return (1.0 - wet) * in_f + wet * out
        return out

    def _process_480(self, chunk_480: np.ndarray) -> np.ndarray:
        if self._backend_kind == "pyrnnoise":
            peak = float(np.max(np.abs(chunk_480)))
            scale = (peak / 0.92) if peak > 0.92 else 1.0
            norm = (chunk_480 / scale) if scale > 1.0 else chunk_480
            int16_audio = np.clip(norm * 32767.0, -32768.0, 32767.0).astype(np.int16)
            inp = int16_audio[np.newaxis, :] if self._pyrnnoise_needs_2d else int16_audio
            results = list(self._backend.denoise_chunk(inp))
            if not results:
                return chunk_480
            if len(results) == 1:
                vad_prob, denoised = results[0]
                self._vad_prob = float(np.mean(vad_prob)) if np.ndim(vad_prob) else float(vad_prob)
                arr = np.asarray(denoised, dtype=np.float32).reshape(-1)
                return arr[: len(chunk_480)] * (scale / 32767.0)
            denoised_chunks = []
            for vad_prob, denoised in results:
                self._vad_prob = float(np.mean(vad_prob)) if np.ndim(vad_prob) else float(vad_prob)
                denoised_chunks.append(np.asarray(denoised).reshape(-1))
            merged = np.concatenate(denoised_chunks).astype(np.float32) * (scale / 32767.0)
            return merged[: len(chunk_480)]

        if self._backend_kind == "wrapper":
            peak = float(np.max(np.abs(chunk_480)))
            scale = (peak / 0.92) if peak > 0.92 else 1.0
            norm = (chunk_480 / scale) if scale > 1.0 else chunk_480
            int16_bytes = np.clip(norm * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            res_bytes = self._backend.filter(int16_bytes)
            return np.frombuffer(res_bytes, dtype=np.int16).astype(np.float32) * (scale / 32767.0)

        if self._backend_kind == "ctypes":
            return self._backend.process_480(chunk_480)

        return chunk_480
