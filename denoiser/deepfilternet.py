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

    def __init__(self, sample_rate: int = 48000, atten_lim_db: Optional[float] = None) -> None:
        if sample_rate != 48000:
            raise ValueError("DeepFilterNet requires 48000 Hz internal sample rate.")
        self.sample_rate = sample_rate
        self.atten_lim_db = atten_lim_db
        self._model: Any = None
        self._df_state: Any = None
        self._torch: Any = None
        self._enhance_fn: Any = None
        self._hop_size: int = 480
        self._ring = np.zeros(0, dtype=np.float32)

    def load(self) -> None:
        # Prevent HuggingFace / PyTorch / DeepFilterNet from attempting any network check
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            import torch
            from df.enhance import enhance, init_df
        except ImportError as exc:
            raise RuntimeError(
                "deepfilternet / torch packages are not installed."
            ) from exc

        # Keep CPU thread usage deterministic for low-latency real-time audio
        try:
            torch.set_num_threads(min(2, os.cpu_count() or 1))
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
        self._hop_size = int(getattr(df_state, "hop_size", lambda: 480)())
        self._ring = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        if self._df_state is not None and hasattr(self._df_state, "reset"):
            try:
                self._df_state.reset()
            except Exception:
                pass
        self._ring = np.zeros(0, dtype=np.float32)

    def process_frame(self, frame: np.ndarray, strength: float = 85.0) -> np.ndarray:
        if self._model is None or self._df_state is None:
            return frame

        wet = float(np.clip(strength / 100.0, 0.0, 1.0))
        if wet <= 0.0:
            return frame

        # DeepFilterNet processes multiples of hop_size (480 samples = 10 ms at 48 kHz)
        in_f = np.asarray(frame, dtype=np.float32)
        if len(in_f) == self._hop_size:
            denoised = self._run_df(in_f)
        else:
            # Pad or chunk gracefully if caller supplies non-480 block
            pad = (-len(in_f)) % self._hop_size
            work = np.pad(in_f, (0, pad)) if pad else in_f
            denoised = self._run_df(work)[: len(in_f)]

        if wet < 0.999:
            return (1.0 - wet) * in_f + wet * denoised
        return denoised

    def _run_df(self, samples: np.ndarray) -> np.ndarray:
        torch = self._torch
        tensor = torch.from_numpy(samples).unsqueeze(0)  # shape: (1, T)
        with torch.no_grad():
            enhanced = self._enhance_fn(
                self._model,
                self._df_state,
                tensor,
                pad=False,
                atten_lim_db=self.atten_lim_db,
            )
        out = enhanced.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        if len(out) != len(samples):
            # Align length safely if state adds/trims edge samples
            if len(out) > len(samples):
                out = out[: len(samples)]
            else:
                out = np.pad(out, (0, len(samples) - len(out)))
        return out
