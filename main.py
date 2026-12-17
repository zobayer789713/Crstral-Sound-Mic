"""
Crystal Clear Voice — Application Entry Point (GUI + CLI modes).

Usage:
  GUI mode:
    python main.py
    python main.py --minimized

  Headless CLI mode (for testing or scripting without GUI):
    python main.py --cli --preset "Warm Podcast"
    python main.py --list-devices
    python main.py --cli --input "Focusrite" --output "CABLE Input" --duration 30
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from typing import Optional

# Force offline environment flags before importing any ML libraries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

# In PyInstaller console=False (windowed) mode on Windows, sys.stdout/sys.stderr
# can be None, which breaks libraries like DeepFilterNet/loguru/torch on import/log.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from audio_engine import AudioEngine, list_audio_devices, pick_default_devices
from config import (
    APP_TITLE,
    APP_VERSION,
    load_settings,
    resolve_preset,
    save_settings,
)
from dsp.chain import VoiceProcessingChain


def _print_devices() -> None:
    inputs, outputs, vb_ok = list_audio_devices()
    print(f"=== {APP_TITLE} v{APP_VERSION} — Audio Devices ===")
    print(f"VB-Audio Virtual Cable detected: {'YES' if vb_ok else 'NO'}")
    print("\nInput Devices (Microphones):")
    for d in inputs:
        tag = " [VB-Cable]" if d.is_vb_cable_output else ""
        print(f"  [{d.index}] {d.name} ({d.hostapi_name}, {d.default_samplerate} Hz, {d.max_input_channels}ch){tag}")
    print("\nOutput Devices (Virtual Mic / Playback):")
    for d in outputs:
        tag = " [VB-Cable Input - Recommended]" if d.is_vb_cable_input else ""
        print(f"  [{d.index}] {d.name} ({d.hostapi_name}, {d.default_samplerate} Hz, {d.max_output_channels}ch){tag}")


def _match_device_name(devices, query: Optional[str]) -> Optional[str]:
    if not query:
        return None
    q = query.lower()
    for d in devices:
        if d.name.lower() == q:
            return d.name
    for d in devices:
        if q in d.name.lower():
            return d.name
    return query


def run_cli(args: argparse.Namespace) -> int:
    settings = load_settings()

    if args.preset:
        settings.active_preset = args.preset
        settings.chain = resolve_preset(args.preset)

    if args.engine:
        settings.chain.denoiser.engine = args.engine

    inputs, outputs, vb_ok = list_audio_devices()
    in_name = _match_device_name(inputs, args.input) or settings.audio.input_device_name
    out_name = _match_device_name(outputs, args.output) or settings.audio.output_device_name
    in_dev, out_dev = pick_default_devices(inputs, outputs, in_name, out_name)

    if in_dev is None or out_dev is None:
        print("ERROR: Could not find valid input/output audio devices.", file=sys.stderr)
        return 1

    settings.audio.input_device_name = in_dev.name
    settings.audio.output_device_name = out_dev.name
    if args.exclusive:
        settings.audio.wasapi_exclusive = True

    chain = VoiceProcessingChain(config=settings.chain)
    engine = AudioEngine(chain)

    status = chain.get_denoiser_status()
    print(f"Starting {APP_TITLE} CLI mode (100% offline)")
    print(f"  Preset         : {settings.active_preset}")
    print(f"  Input Mic      : {in_dev.name}")
    print(f"  Output Virtual : {out_dev.name} {'[VB-Cable]' if out_dev.is_vb_cable_input else ''}")
    print(f"  Denoiser       : {status.active_engine}" + (f" (fallback: {status.fallback_reason})" if status.fallback_reason else ""))
    if not vb_ok:
        print("  WARNING: VB-Audio Virtual Cable ('CABLE Input') was not detected.")

    ok, msg = engine.start(settings.audio)
    if not ok:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    if msg:
        print(f"  Notice: {msg}")

    stop_requested = False

    def _sig_handler(_sig, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    start_time = time.monotonic()
    print("Processing live audio... Press Ctrl+C to stop.")
    try:
        while not stop_requested:
            time.sleep(0.5)
            tel = engine.get_telemetry()
            if tel.last_error and not tel.running:
                print(f"\nStream stopped: {tel.last_error}", file=sys.stderr)
                break
            m = tel.metrics
            if m is not None:
                print(
                    f"\rIn: {m.input_peak_db:5.1f} dBFS | Out: {m.output_peak_db:5.1f} dBFS | "
                    f"LUFS: {m.output_lufs:5.1f} | CPU: {tel.cpu_usage_pct:4.1f}% | "
                    f"Latency: {tel.latency_ms:4.1f} ms | XRuns: {tel.underruns + tel.overruns}",
                    end="",
                    flush=True,
                )
            if args.duration and (time.monotonic() - start_time) >= args.duration:
                break
    finally:
        print("\nStopping audio engine...")
        engine.stop()
        save_settings(settings)

    return 0


def run_gui(start_minimized: bool = False) -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        print(
            f"PySide6 is required for GUI mode ({exc}).\n"
            "Install dependencies with: pip install -r requirements.txt\n"
            "Or run headless CLI mode with: python main.py --cli",
            file=sys.stderr,
        )
        return 1

    from ui.main_window import MainWindow
    from ui.theme import DARK_STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setApplicationVersion(APP_VERSION)
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow(start_minimized=start_minimized)
    if not start_minimized:
        window.show()
    return app.exec()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_TITLE} — Offline Broadcast Voice Processor")
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode without GUI")
    parser.add_argument("--list-devices", action="store_true", help="List detected audio devices and exit")
    parser.add_argument("--preset", type=str, default=None, help='Preset name (e.g. "Warm Podcast", "Bright Clear")')
    parser.add_argument("--input", type=str, default=None, help="Partial or exact input microphone name")
    parser.add_argument("--output", type=str, default=None, help='Partial or exact output device (e.g. "CABLE Input")')
    parser.add_argument("--engine", type=str, choices=["auto", "deepfilternet", "rnnoise", "spectral"], default=None, help="Denoiser engine")
    parser.add_argument("--exclusive", action="store_true", help="Attempt WASAPI exclusive mode")
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-stop CLI mode after N seconds (0 = forever)")
    parser.add_argument("--minimized", action="store_true", help="Start minimized to system tray")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_devices:
        _print_devices()
        return 0
    if args.cli:
        return run_cli(args)
    return run_gui(start_minimized=args.minimized)


if __name__ == "__main__":
    sys.exit(main())
