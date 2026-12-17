"""
Broadcast voice DSP modules in exact processing order:
  1. Input Gain / Trim (handled in VoiceProcessingChain)
  2. High-Pass Filter (~80 Hz)
  3. AI Denoiser + Dereverb + Click Suppression (denoiser/)
  4. Gentle Noise Gate / Downward Expander
  5. De-Esser (5-8 kHz)
  6. Parametric EQ (Warmth, Mud Cut, Presence Boost, Air Shelf)
  7. Compressor (3:1, soft knee, auto make-up)
  8. Brickwall Peak Limiter (-1 dBFS)
  9. Auto-Gain Control (-18 LUFS short-term)
"""

from .agc import AgcProcessor
from .chain import ChainMetrics, VoiceProcessingChain
from .compressor import CompressorProcessor
from .deesser import DeEsserProcessor
from .eq import ParametricEqProcessor
from .gate import NoiseGateProcessor
from .highpass import HighPassFilter
from .limiter import LimiterProcessor

__all__ = [
    "HighPassFilter",
    "NoiseGateProcessor",
    "DeEsserProcessor",
    "ParametricEqProcessor",
    "CompressorProcessor",
    "LimiterProcessor",
    "AgcProcessor",
    "ChainMetrics",
    "VoiceProcessingChain",
]
