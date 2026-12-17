"""
Mic Calibration Wizard:
  Step 1: Record 5 seconds of room silence to learn the ambient noise profile.
  Step 2: Record 10 seconds of normal speech to measure mic sensitivity,
          spectral mud/presence/sibilance balance, and recommend:
            - Optimal Input Gain (dB)
            - Optimal Noise Gate Threshold (dBFS)
            - Recommended EQ Preset ("Natural", "Warm Podcast", "Bright Clear",
              "Deep Radio Voice", or "Budget Mic Fix")
            - Dereverb recommendation if high room tail / boxy low-mids detected
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from audio_engine import AudioEngine
from config import INTERNAL_SAMPLE_RATE


@dataclass
class CalibrationResult:
    noise_floor_rms_db: float
    speech_rms_db: float
    speech_peak_db: float
    suggested_gain_db: float
    suggested_gate_db: float
    suggested_preset: str
    suggest_dereverb: bool
    summary: str


def analyze_calibration_audio(
    silence_audio: np.ndarray,
    speech_audio: np.ndarray,
    sample_rate: int = INTERNAL_SAMPLE_RATE,
) -> CalibrationResult:
    """Pure offline DSP analysis for the 5s silence + 10s speech calibration samples."""
    eps = 1e-9

    if len(silence_audio) > 0:
        noise_rms = float(np.sqrt(np.mean(silence_audio * silence_audio) + eps * eps))
    else:
        noise_rms = 1e-4
    noise_floor_db = float(np.clip(20.0 * np.log10(max(noise_rms, eps)), -80.0, -15.0))

    if len(speech_audio) > 0:
        # Compute 50ms frame RMS and take top 40% active speech frames so pauses don't skew speech level
        frame_len = max(1, int(sample_rate * 0.05))
        n_frames = max(1, len(speech_audio) // frame_len)
        trimmed = speech_audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + eps * eps)
        active_thresh = float(np.percentile(frame_rms, 60))
        active_frames = frame_rms[frame_rms >= active_thresh]
        speech_rms = float(np.mean(active_frames)) if len(active_frames) else float(np.mean(frame_rms))
        speech_peak = float(np.percentile(np.abs(speech_audio), 99.5))
    else:
        speech_rms = 0.05
        speech_peak = 0.25

    speech_rms_db = float(np.clip(20.0 * np.log10(max(speech_rms, eps)), -65.0, -1.0))
    speech_peak_db = float(np.clip(20.0 * np.log10(max(speech_peak, eps)), -60.0, 0.0))

    # Target healthy pre-DSP speech peaks around -12 dBFS (leaving headroom before compressor/limiter)
    suggested_gain_db = float(np.clip(-12.0 - speech_peak_db, -18.0, 18.0))
    suggested_gain_db = round(suggested_gain_db * 2.0) / 2.0  # 0.5 dB steps

    # Post-gain noise floor & speech RMS
    adj_noise_db = noise_floor_db + suggested_gain_db
    adj_speech_db = speech_rms_db + suggested_gain_db

    # Gate sits comfortably between room noise floor (+9 dB margin) and quiet speech (-12 dB margin)
    raw_gate = max(adj_noise_db + 9.0, -56.0)
    max_safe_gate = adj_speech_db - 10.0
    suggested_gate_db = float(np.clip(min(raw_gate, max_safe_gate), -62.0, -28.0))
    suggested_gate_db = round(suggested_gate_db, 1)

    # Spectral balance analysis on speech to pick best EQ preset
    suggested_preset = "Warm Podcast"
    suggest_dereverb = False
    if len(speech_audio) >= 4096:
        n_fft = 4096
        hop = 2048
        hann = np.hanning(n_fft).astype(np.float32)
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        count = 0
        for start in range(0, len(speech_audio) - n_fft, hop):
            seg = speech_audio[start : start + n_fft]
            if float(np.sqrt(np.mean(seg * seg))) > speech_rms * 0.5:
                spec = np.abs(np.fft.rfft(seg * hann))
                acc += spec * spec
                count += 1
        if count > 0:
            psd = acc / count
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

            def band_db(f_lo: float, f_hi: float) -> float:
                mask = (freqs >= f_lo) & (freqs <= f_hi)
                val = float(np.mean(psd[mask])) if np.any(mask) else eps
                return 10.0 * np.log10(max(val, eps * eps))

            low_db = band_db(85.0, 170.0)
            mud_db = band_db(200.0, 340.0)
            pres_db = band_db(2500.0, 5200.0)
            air_db = band_db(7500.0, 13000.0)

            snr_db = speech_rms_db - noise_floor_db
            mud_excess = mud_db - pres_db
            if snr_db < 18.0 or (air_db - pres_db) < -16.0:
                suggested_preset = "Budget Mic Fix"
                suggest_dereverb = True
            elif mud_excess > 18.0:
                suggested_preset = "Bright Clear"
            elif (low_db - mud_db) > 2.5 and (pres_db - air_db) < 12.0:
                suggested_preset = "Deep Radio Voice"
            elif abs(mud_excess - 12.0) < 3.5 and (pres_db - air_db) < 10.0:
                suggested_preset = "Natural"
            else:
                suggested_preset = "Warm Podcast"

            if mud_excess > 16.5 and snr_db < 26.0:
                suggest_dereverb = True

    summary = (
        f"Room noise floor: {noise_floor_db:.1f} dBFS | "
        f"Speech peak: {speech_peak_db:.1f} dBFS (RMS {speech_rms_db:.1f} dBFS)\n"
        f"Recommended Input Gain: {suggested_gain_db:+.1f} dB | "
        f"Noise Gate: {suggested_gate_db:.1f} dBFS | "
        f"EQ Preset: {suggested_preset}"
        + (" | Room Dereverb: ON" if suggest_dereverb else "")
    )

    return CalibrationResult(
        noise_floor_rms_db=noise_floor_db,
        speech_rms_db=speech_rms_db,
        speech_peak_db=speech_peak_db,
        suggested_gain_db=suggested_gain_db,
        suggested_gate_db=suggested_gate_db,
        suggested_preset=suggested_preset,
        suggest_dereverb=suggest_dereverb,
        summary=summary,
    )


class CalibrationWizardDialog(QDialog):
    """Interactive 5s Silence + 10s Speech Mic Calibration Wizard."""

    SILENCE_SECONDS = 5
    SPEECH_SECONDS = 10

    def __init__(self, engine: AudioEngine, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.result_data: Optional[CalibrationResult] = None
        self._silence_audio = np.zeros(0, dtype=np.float32)
        self._speech_audio = np.zeros(0, dtype=np.float32)
        self._phase = "idle"
        self._ticks = 0
        self._total_ticks = 0

        self.setWindowTitle("Mic Calibration Wizard")
        self.setMinimumWidth(480)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._on_tick)

        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        title = QLabel("External Microphone Calibration Wizard")
        title.setObjectName("Title")
        layout.addWidget(title)

        self._desc = QLabel(
            "This 15-second offline calibration measures your room's background noise "
            "and your normal speaking voice to set optimal Input Gain, Noise Gate Threshold, "
            "and EQ Preset automatically.\n\n"
            "Make sure your audio engine is running and your external mic is selected."
        )
        self._desc.setWordWrap(True)
        layout.addWidget(self._desc)

        self._status_lbl = QLabel("Ready to begin Step 1 (5s Room Silence).")
        self._status_lbl.setStyleSheet("font-weight: 600; color: #22D3EE;")
        layout.addWidget(self._status_lbl)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        layout.addWidget(self._progress)

        self._result_lbl = QLabel("")
        self._result_lbl.setWordWrap(True)
        self._result_lbl.setObjectName("Muted")
        layout.addWidget(self._result_lbl)

        btn_row = QHBoxLayout()
        self._start_btn = QPushButton("Start Calibration")
        self._start_btn.setObjectName("AccentBtn")
        self._start_btn.clicked.connect(self._start_silence_phase)

        self._apply_btn = QPushButton("Apply Recommended Settings")
        self._apply_btn.setObjectName("AccentBtn")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self.accept)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)

        btn_row.addWidget(self._start_btn)
        btn_row.addWidget(self._apply_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._cancel_btn)
        layout.addLayout(btn_row)

    def _start_silence_phase(self) -> None:
        if not self.engine.is_running():
            self._status_lbl.setText("Please turn ON the audio engine in the main window first.")
            self._status_lbl.setStyleSheet("font-weight: 600; color: #F43F5E;")
            return

        self._apply_btn.setEnabled(False)
        self._start_btn.setEnabled(False)
        self._result_lbl.setText("")
        self._phase = "silence"
        self._ticks = 0
        self._total_ticks = self.SILENCE_SECONDS * 10
        self._progress.setValue(0)
        self._status_lbl.setStyleSheet("font-weight: 600; color: #F59E0B;")
        self._status_lbl.setText("Step 1/2: Stay completely quiet for 5 seconds (learning room noise)...")
        self.engine.start_calibration_capture()
        self._timer.start()

    def _start_speech_phase(self) -> None:
        self._phase = "speech"
        self._ticks = 0
        self._total_ticks = self.SPEECH_SECONDS * 10
        self._progress.setValue(0)
        self._status_lbl.setStyleSheet("font-weight: 600; color: #22D3EE;")
        self._status_lbl.setText(
            "Step 2/2: Speak naturally at your normal mic distance for 10 seconds..."
        )
        self.engine.start_calibration_capture()

    def _on_tick(self) -> None:
        self._ticks += 1
        pct = int((self._ticks / max(1, self._total_ticks)) * 100)
        self._progress.setValue(min(100, pct))

        if self._ticks < self._total_ticks:
            return

        if self._phase == "silence":
            self._silence_audio = self.engine.stop_calibration_capture()
            self._start_speech_phase()
        elif self._phase == "speech":
            self._timer.stop()
            self._speech_audio = self.engine.stop_calibration_capture()
            self._phase = "done"
            self.result_data = analyze_calibration_audio(self._silence_audio, self._speech_audio)
            self._status_lbl.setStyleSheet("font-weight: 600; color: #10B981;")
            self._status_lbl.setText("Calibration complete!")
            self._result_lbl.setText(self.result_data.summary)
            self._result_lbl.setStyleSheet("color: #E6EDF7; font-size: 13px;")
            self._start_btn.setText("Re-run Calibration")
            self._start_btn.setEnabled(True)
            self._apply_btn.setEnabled(True)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.engine.stop_calibration_capture()
        super().closeEvent(event)
