"""
DSP math helpers: dB conversions and RBJ Audio EQ Cookbook biquad SOS filters.
"""

from __future__ import annotations

import math
import numpy as np

EPS = 1e-12


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(lin: float) -> float:
    return float(20.0 * math.log10(max(abs(lin), EPS)))


def lin_to_db_array(arr: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(arr), EPS))


def db_to_lin_array(arr: np.ndarray) -> np.ndarray:
    return np.power(10.0, arr / 20.0)


def design_peaking_sos(freq_hz: float, gain_db: float, q: float, fs: float) -> np.ndarray:
    """RBJ peaking EQ filter formatted as a (1, 6) SOS matrix for scipy.signal.sosfilt."""
    if abs(gain_db) < 1e-3:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    freq = float(np.clip(freq_hz, 20.0, fs * 0.45))
    q = float(max(q, 0.2))
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / fs
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def design_high_shelf_sos(freq_hz: float, gain_db: float, fs: float, slope: float = 0.707) -> np.ndarray:
    """RBJ high-shelf biquad formatted as a (1, 6) SOS matrix."""
    if abs(gain_db) < 1e-3:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    freq = float(np.clip(freq_hz, 50.0, fs * 0.45))
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / max(slope, 0.2) - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha

    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def design_low_shelf_sos(freq_hz: float, gain_db: float, fs: float, slope: float = 0.707) -> np.ndarray:
    """RBJ low-shelf biquad formatted as a (1, 6) SOS matrix."""
    if abs(gain_db) < 1e-3:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    freq = float(np.clip(freq_hz, 30.0, fs * 0.45))
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / max(slope, 0.2) - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha

    b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
    a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
