"""
DeepFilterNet offline real-time AI denoiser wrapper (48 kHz).

Runs 100% locally with no internet calls. If DeepFilterNet models are bundled
in a PyInstaller executable or cached locally, it loads directly from disk.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .base import BaseDenoiser


def _resolve_local_model_dir() -> Optional[str]:
    """
    Locate bundled or locally cached DeepFilterNet model directories so the app
    works 100% offline (including inside PyInstaller single-file builds).
    """
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass = Path(getattr(sys, "_MEIPASS"))
        candidates.extend([
            meipass / "models" / "DeepFilterNet3",
            meipass / "models" / "DeepFilterNet2",
            meipass / "DeepFilterNet3",
        ])

    here = Path(__file__).resolve().parent.parent
    candidates.extend([
        here / "models" / "DeepFilterNet3",
        here / "models" / "DeepFilterNet2",
    ])

    # Standard DeepFilterNet local cache dirs on Windows / Linux
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.extend([
            Path(local_app_data) / "DeepFilterNet" / "DeepFilterNet" / "Cache" / "DeepFilterNet3",
            Path(local_app_data) / "DeepFilterNet" / "DeepFilterNet3",
        ])
    candidates.extend([
        Path.home() / ".cache" / "DeepFilterNet" / "DeepFilterNet3",
        Path.home() / ".cache" / "DeepFilterNet" / "DeepFilterNet2",
    ])

    for path in candidates:
        if path.exists() and any(path.iterdir()):
            return str(path)
    return None


class DeepFilterNetDenoiser(BaseDenoiser):
    """
    Real-time DeepFilterNet denoiser operating on 48 kHz mono audio.
    """

    name = "deepfilternet"

    def __init__(
        self,
        sample_rate: int = 48000,
        atten_lim_db: Optional[float] = None,
        allow_realtime_fallback: bool = True,
    ) -> None:
        if sample_rate != 48000:
            raise ValueError("DeepFilterNet requires 48000 Hz internal sample rate.")
        self.sample_rate = sample_rate
        self.atten_lim_db = atten_lim_db
        self.allow_realtime_fallback = allow_realtime_fallback
        self._model: Any = None
        self._df_state: Any = None
        self._torch: Any = None
        self._enhance_fn: Any = None
        self._df_features_fn: Any = None
        self._as_complex_fn: Any = None
        self._nb_df: int = 96
        self._hop_size: int = 480
        self._fft_size: int = 960
        self._use_streaming_hop: bool = False
        self._context_len: int = 1440
        self._ring = np.zeros(self._context_len, dtype=np.float32)

    def load(self) -> None:
        # Prevent HuggingFace / PyTorch / DeepFilterNet from attempting any network check
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            import time
            import torch
            from df.enhance import df_features, enhance, init_df
            from df.utils import as_complex
        except ImportError as exc:
            raise RuntimeError(
                "deepfilternet / torch packages are not installed."
            ) from exc

        # Single thread avoids OpenMP barrier overhead on tiny batch-1 real-time GRUs
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        model_dir = _resolve_local_model_dir()
        try:
            if model_dir is not None:
                model, df_state, _ = init_df(model_base_dir=model_dir, log_level="ERROR")
            else:
                # Will succeed if DeepFilterNet already has weights in its package/cache
                model, df_state, _ = init_df(log_level="ERROR")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load offline DeepFilterNet weights ({exc}). "
                "Ensure DeepFilterNet model weights are cached locally."
            ) from exc

        model.eval()
        self._torch = torch
        self._model = model
        self._df_state = df_state
        self._enhance_fn = enhance
        self._df_features_fn = df_features
        self._as_complex_fn = as_complex
        self._nb_df = int(getattr(model, "nb_df", 96))
        self._hop_size = int(getattr(df_state, "hop_size", lambda: 480)())
        self._fft_size = int(getattr(df_state, "fft_size", lambda: 960)())
        self._context_len = max(self._fft_size, self._hop_size * 3)
        self._ring = np.zeros(self._context_len, dtype=np.float32)

        # Prefer true 1-hop (10 ms) stateful streaming (avoids 5x-7x redundant compute).
        test_hop = np.zeros(self._hop_size, dtype=np.float32)
        self._use_streaming_hop = False
        try:
            self.reset()
            out_test = self._run_df_streaming_hop(test_hop)
            if len(out_test) == self._hop_size:
                self._use_streaming_hop = True
        except Exception:
            self._use_streaming_hop = False

        if not self._use_streaming_hop:
            self.reset()
            self._run_df_rolling(self._ring)

        # Benchmark real-time feasibility after JIT/kernel warmup (8 frames)
        bench_fn = (
            (lambda: self._run_df_streaming_hop(test_hop))
            if self._use_streaming_hop
            else (lambda: self._run_df_rolling(self._ring))
        )
        for _ in range(2):
            bench_fn()
        t0 = time.perf_counter()
        n_bench = 8
        for _ in range(n_bench):
            bench_fn()
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / n_bench
        self.reset()

        if self.allow_realtime_fallback and avg_ms > 6.5:
            raise RuntimeError(
                f"DeepFilterNet takes {avg_ms:.1f} ms/frame on this CPU (>6.5 ms real-time budget); "
                "using lightweight RNNoise instead to keep XRuns at 0."
            )

    def reset(self) -> None:
        if self._df_state is not None and hasattr(self._df_state, "reset"):
            try:
                self._df_state.reset()
            except Exception:
                pass
        if self._model is not None and hasattr(self._model, "reset_h0"):
            try:
                self._model.reset_h0(batch_size=1, device="cpu")
            except Exception:
                pass
        self._ring = np.zeros(self._context_len, dtype=np.float32)

    def process_frame(self, frame: np.ndarray, strength: float = 85.0) -> np.ndarray:
        if self._model is None or self._df_state is None:
            return frame

        wet = float(np.clip(strength / 100.0, 0.0, 1.0))
        if wet <= 0.0 or len(frame) == 0:
            return frame

        in_f = np.asarray(frame, dtype=np.float32)
        n = len(in_f)

        if self._use_streaming_hop and n == self._hop_size:
            denoised = self._run_df_streaming_hop(in_f)
        elif n >= self._context_len:
            denoised = self._run_df_rolling(in_f)
            self._ring[:] = in_f[-self._context_len :]
        else:
            self._ring[: -n] = self._ring[n:]
            self._ring[-n:] = in_f
            denoised = self._run_df_rolling(self._ring)[-n:]

        if wet < 0.999:
            return ((1.0 - wet) * in_f + wet * denoised).astype(np.float32, copy=False)
        return denoised

    def _run_df_streaming_hop(self, hop: np.ndarray) -> np.ndarray:
        torch = self._torch
        buf = np.ascontiguousarray(hop, dtype=np.float32)
        audio_t = torch.from_numpy(buf).unsqueeze(0)  # (1, hop_size)
        with torch.no_grad():
            spec, erb_feat, spec_feat = self._df_features_fn(
                audio_t, self._df_state, self._nb_df, device="cpu"
            )
            enhanced = self._model(spec.clone(), erb_feat, spec_feat)[0].cpu()
            enhanced_c = self._as_complex_fn(enhanced.squeeze(1))
            if self.atten_lim_db is not None and abs(self.atten_lim_db) > 0:
                lim = 10.0 ** (-abs(self.atten_lim_db) / 20.0)
                enhanced_c = self._as_complex_fn(spec.squeeze(1).cpu()) * lim + enhanced_c * (1.0 - lim)
            out = np.asarray(self._df_state.synthesis(enhanced_c.numpy()), dtype=np.float32).reshape(-1)
        if len(out) != len(hop):
            if len(out) > len(hop):
                out = out[-len(hop) :]
            else:
                out = np.pad(out, (0, len(hop) - len(out)))
        return out

    def _run_df_rolling(self, samples: np.ndarray) -> np.ndarray:
        torch = self._torch
        if hasattr(self._df_state, "reset"):
            try:
                self._df_state.reset()
            except Exception:
                pass

        buf = np.ascontiguousarray(samples, dtype=np.float32)
        tensor = torch.from_numpy(buf).unsqueeze(0)  # shape: (1, T)
        with torch.no_grad():
            enhanced = self._enhance_fn(
                self._model,
                self._df_state,
                tensor,
                pad=True,
                atten_lim_db=self.atten_lim_db,
            )
        out = enhanced.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        if len(out) != len(samples):
            if len(out) > len(samples):
                out = out[-len(samples) :]
            else:
                out = np.pad(out, (len(samples) - len(out), 0))
        return out
