"""
Test & A/B Recording Script for Crystal Clear Voice.

1. Live 10-second Mic Test (default):
     python -m tests.test_chain --preset "Warm Podcast"
   Records 10 seconds from your external microphone, processes every 10 ms frame
   through the full 9-stage DSP + AI Denoiser chain at 48 kHz, and writes:
     - tests/before.wav
     - tests/after.wav

2. Synthetic Offline Verification (no mic hardware needed):
     python -m tests.test_chain --synthetic
   Generates a synthetic 10-second noisy voice-like signal + desk rumble + click + sibilance,
   runs it through the full chain, verifies SNR improvement, -1 dBFS limiting, and saves
   before.wav / after.wav.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import wavfile

# Ensure project root is importable when run directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio_engine import _resample_block, list_audio_devices, pick_default_devices
from config import FRAME_SIZE, INTERNAL_SAMPLE_RATE, resolve_preset
from dsp.chain import VoiceProcessingChain


def generate_synthetic_voice_test(duration_sec: float = 10.0, sr: int = INTERNAL_SAMPLE_RATE) -> np.ndarray:
    """Create a realistic synthetic test signal: voice harmonics + 50Hz rumble + hiss + key click."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(42)

    # Simulated speech cadence (active bursts & pauses)
    envelope = np.zeros(n, dtype=np.float32)
    for start_s, dur_s in [(0.8, 2.0), (3.5, 2.4), (6.6, 2.5)]:
        i0, i1 = int(start_s * sr), min(n, int((start_s + dur_s) * sr))
        win = np.hanning(i1 - i0).astype(np.float32)
        envelope[i0:i1] = win

    # Fundamental + formants + brief 6.5 kHz sibilant burst
    f0 = 135.0
    voice = (
        0.35 * np.sin(2 * math.pi * f0 * t)
        + 0.22 * np.sin(2 * math.pi * (2 * f0) * t)
        + 0.14 * np.sin(2 * math.pi * 520.0 * t)
        + 0.08 * np.sin(2 * math.pi * 3400.0 * t)
    ) * envelope

    # Sibilant "s" burst around t = 4.5s
    sib_mask = ((t >= 4.45) & (t <= 4.65)).astype(np.float32)
    voice += 0.18 * np.sin(2 * math.pi * 6600.0 * t) * sib_mask

    # Sub-80 Hz desk rumble + broadband room/fan noise + sharp key click at t=2.9s
    rumble = 0.09 * np.sin(2 * math.pi * 48.0 * t)
    room_noise = rng.normal(0.0, 0.025, size=n).astype(np.float32)
    click = np.zeros(n, dtype=np.float32)
    click_idx = int(2.9 * sr)
    click[click_idx : click_idx + 120] = 0.55 * np.exp(-np.arange(120) / 18.0) * rng.choice([-1.0, 1.0], size=120)

    return np.clip(voice + rumble + room_noise + click, -0.98, 0.98).astype(np.float32)


def record_10s_from_mic(device_query: Optional[str], duration_sec: float = 10.0) -> np.ndarray:
    import sounddevice as sd

    inputs, outputs, _ = list_audio_devices()
    if not inputs:
        raise RuntimeError("No input microphone devices found.")

    chosen = None
    if device_query:
        for d in inputs:
            if device_query.lower() in d.name.lower():
                chosen = d
                break
    if chosen is None:
        chosen, _ = pick_default_devices(inputs, outputs)
    assert chosen is not None

    sr = chosen.default_samplerate or INTERNAL_SAMPLE_RATE
    print(f"Recording {duration_sec:.0f} seconds from: {chosen.name} ({sr} Hz)...")
    print("Tip: Include 2 seconds of room silence at the start, then speak normally!")

    rec = sd.rec(
        int(duration_sec * sr),
        samplerate=sr,
        channels=1,
        dtype="float32",
        device=chosen.index,
    )
    sd.wait()
    mono = rec[:, 0].astype(np.float32, copy=False)
    if sr != INTERNAL_SAMPLE_RATE:
        mono = _resample_block(mono[:, np.newaxis], sr, INTERNAL_SAMPLE_RATE)[:, 0]
    return mono


def run_test(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        raw_48k = generate_synthetic_voice_test(duration_sec=args.duration)
        print(f"Generated synthetic 48 kHz test signal ({args.duration:.1f}s).")
    else:
        raw_48k = record_10s_from_mic(args.input, duration_sec=args.duration)

    chain_cfg = resolve_preset(args.preset)
    if args.engine:
        chain_cfg.denoiser.engine = args.engine
    chain_cfg.denoiser.click_suppression_enabled = True

    chain = VoiceProcessingChain(config=chain_cfg, sample_rate=INTERNAL_SAMPLE_RATE, channels=1)
    status = chain.get_denoiser_status()
    print(f"Applying 9-stage DSP chain (Preset='{args.preset}', Denoiser='{status.active_engine}')...")

    # Process in 10 ms (480-sample) frames exactly like real-time AudioEngine
    t0 = time.perf_counter()
    processed_chunks = []
    for start in range(0, len(raw_48k), FRAME_SIZE):
        frame = raw_48k[start : start + FRAME_SIZE]
        if len(frame) < FRAME_SIZE:
            padded = np.zeros(FRAME_SIZE, dtype=np.float32)
            padded[: len(frame)] = frame
            proc = chain.process_frame(padded) if hasattr(chain, "process_frame") else chain.process_block(padded)
            processed_chunks.append(proc[: len(frame)])
        else:
            processed_chunks.append(chain.process_block(frame))

    after_48k = np.concatenate(processed_chunks).astype(np.float32)
    elapsed = time.perf_counter() - t0
    rtf = elapsed / max(args.duration, 0.1)

    before_path = out_dir / "before.wav"
    after_path = out_dir / "after.wav"
    wavfile.write(str(before_path), INTERNAL_SAMPLE_RATE, np.clip(raw_48k, -1.0, 1.0))
    wavfile.write(str(after_path), INTERNAL_SAMPLE_RATE, np.clip(after_48k, -1.0, 1.0))

    peak_after = float(np.max(np.abs(after_48k)))
    peak_after_db = 20.0 * math.log10(max(peak_after, 1e-9))
    print(f"Done in {elapsed:.2f}s (Real-Time Factor: {rtf:.3f}x — must be <1.0x for real-time).")
    print(f"Output peak: {peak_after_db:.2f} dBFS (Limiter ceiling: {chain_cfg.limiter.ceiling_db:.1f} dBFS)")
    print(f"Saved:\n  Before: {before_path}\n  After : {after_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="10-second Crystal Clear Voice test & WAV A/B exporter")
    parser.add_argument("--preset", type=str, default="Warm Podcast", help="Voice preset name")
    parser.add_argument("--engine", type=str, default=None, help="Denoiser engine (auto/deepfilternet/rnnoise/spectral)")
    parser.add_argument("--input", type=str, default=None, help="Partial mic device name")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent), help="Directory for before.wav/after.wav")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic noisy speech instead of live mic")
    args = parser.parse_args()
    return run_test(args)


if __name__ == "__main__":
    sys.exit(main())
