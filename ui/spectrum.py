"""
Real-time custom QPainter widgets for:
  - Live Input / Output Peak + RMS Level Meters with Clip LED and LUFS readout
  - Real-Time Before vs After Log-Frequency Spectrum Analyzer
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .theme import ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, BG_INPUT, BORDER_SUBTLE, TEXT_MUTED


class LevelMeterWidget(QWidget):
    """Horizontal studio peak/RMS audio meter with dBFS scale and clip LED."""

    def __init__(self, label: str, show_clip: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.label = label
        self.show_clip = show_clip
        self._peak_db = -70.0
        self._rms_db = -70.0
        self._hold_db = -70.0
        self._clipped = False
        self._extra_text = ""
        self.setMinimumHeight(46)
        self.setMaximumHeight(52)

    def update_levels(
        self,
        peak_db: float,
        rms_db: float,
        clipped: bool = False,
        extra_text: str = "",
    ) -> None:
        self._peak_db = 0.55 * self._peak_db + 0.45 * float(np.clip(peak_db, -70.0, 0.0))
        self._rms_db = 0.65 * self._rms_db + 0.35 * float(np.clip(rms_db, -70.0, 0.0))
        if self._peak_db >= self._hold_db:
            self._hold_db = self._peak_db
        else:
            self._hold_db = max(self._peak_db, self._hold_db - 0.8)
        self._clipped = clipped
        self._extra_text = extra_text
        self.update()

    def _db_to_ratio(self, db: float) -> float:
        return float(np.clip((db + 60.0) / 60.0, 0.0, 1.0))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        # Header text row
        p.setPen(QColor("#CBD5E1"))
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        p.drawText(2, 13, self.label)

        readout = f"{self._peak_db:5.1f} dBFS"
        if self._extra_text:
            readout += f"   {self._extra_text}"
        p.setPen(QColor(TEXT_MUTED))
        p.setFont(QFont("Consolas", 9))
        right_margin = 44 if self.show_clip else 4
        p.drawText(0, 0, w - right_margin, 16, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, readout)

        # Clip LED indicator
        if self.show_clip:
            clip_rect_x = w - 38
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(ACCENT_RED) if self._clipped else QColor("#291A20"))
            p.drawRoundedRect(clip_rect_x, 2, 36, 13, 3, 3)
            p.setPen(QColor("#FFFFFF") if self._clipped else QColor("#6B7280"))
            p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
            p.drawText(clip_rect_x, 2, 36, 13, Qt.AlignmentFlag.AlignCenter, "CLIP")

        # Meter bar background
        bar_y = 20
        bar_h = max(14, h - 24)
        p.setPen(QPen(QColor(BORDER_SUBTLE), 1))
        p.setBrush(QColor(BG_INPUT))
        p.drawRoundedRect(1, bar_y, w - 2, bar_h, 4, 4)

        inner_w = max(1, w - 6)
        grad = QLinearGradient(3, 0, 3 + inner_w, 0)
        grad.setColorAt(0.0, QColor(ACCENT_GREEN))
        grad.setColorAt(0.72, QColor("#22C55E"))
        grad.setColorAt(0.86, QColor(ACCENT_AMBER))
        grad.setColorAt(1.0, QColor(ACCENT_RED))

        # RMS bar
        rms_w = int(inner_w * self._db_to_ratio(self._rms_db))
        if rms_w > 0:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(grad)
            p.drawRoundedRect(3, bar_y + 2, rms_w, bar_h - 4, 3, 3)

        # Peak subtle overlay
        peak_x = 3 + int(inner_w * self._db_to_ratio(self._peak_db))
        if peak_x > 3 + rms_w:
            p.setBrush(QColor(34, 211, 238, 110))
            p.drawRect(3 + rms_w, bar_y + 4, peak_x - (3 + rms_w), bar_h - 8)

        # Peak-hold tick
        hold_x = 3 + int(inner_w * self._db_to_ratio(self._hold_db))
        p.setPen(QPen(QColor("#F8FAFC"), 2))
        p.drawLine(hold_x, bar_y + 2, hold_x, bar_y + bar_h - 2)


class SpectrumAnalyzerWidget(QWidget):
    """
    Real-time dual-trace log-frequency spectrum analyzer comparing:
      - Before (Raw Mic Input) in muted amber/slate
      - After (Processed Studio Voice) in crisp cyan
    """

    FREQ_LABELS = [60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._before_db = np.full(128, -90.0, dtype=np.float32)
        self._after_db = np.full(128, -90.0, dtype=np.float32)
        self.setMinimumHeight(145)

    def update_spectrum(self, before_db: np.ndarray, after_db: np.ndarray) -> None:
        if len(before_db) == len(self._before_db):
            self._before_db = 0.65 * self._before_db + 0.35 * before_db
        if len(after_db) == len(self._after_db):
            self._after_db = 0.65 * self._after_db + 0.35 * after_db
        self.update()

    def _freq_to_x(self, freq: float, left: float, width: float) -> float:
        lo = math.log10(40.0)
        hi = math.log10(20000.0)
        ratio = (math.log10(max(freq, 40.0)) - lo) / (hi - lo)
        return left + ratio * width

    def _db_to_y(self, db: float, top: float, height: float) -> float:
        norm = float(np.clip((db + 90.0) / 90.0, 0.0, 1.0))
        return top + (1.0 - norm) * height

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        left = 34.0
        right = 10.0
        top = 20.0
        bottom = 22.0
        plot_w = max(20.0, w - left - right)
        plot_h = max(20.0, h - top - bottom)

        # Panel background
        p.setPen(QPen(QColor(BORDER_SUBTLE), 1))
        p.setBrush(QColor("#12161D"))
        p.drawRoundedRect(1, 1, w - 2, h - 2, 8, 8)

        # Legend
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        p.setPen(QColor("#94A3B8"))
        p.drawText(int(left), 14, "SPECTRUM ANALYZER (40 Hz – 20 kHz)")

        p.setPen(QColor("#94A3B8"))
        p.drawText(w - 190, 14, "— Before (Raw)")
        p.setPen(QColor(ACCENT_CYAN))
        p.drawText(w - 96, 14, "— After (Clean)")

        # Horizontal dB grid
        p.setFont(QFont("Consolas", 8))
        for db in (-15, -30, -45, -60, -75):
            y = self._db_to_y(db, top, plot_h)
            p.setPen(QPen(QColor("#1F2633"), 1, Qt.PenStyle.DotLine))
            p.drawLine(int(left), int(y), int(left + plot_w), int(y))
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(4, int(y + 4), f"{db}")

        # Vertical frequency grid
        for freq in self.FREQ_LABELS:
            x = self._freq_to_x(freq, left, plot_w)
            p.setPen(QPen(QColor("#1F2633"), 1, Qt.PenStyle.DotLine))
            p.drawLine(int(x), int(top), int(x), int(top + plot_h))
            lbl = f"{freq // 1000}k" if freq >= 1000 else str(freq)
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(int(x - 10), int(top + plot_h + 14), lbl)

        # Build Before & After curves
        n_bins = len(self._before_db)
        if n_bins < 2:
            return

        before_path = QPainterPath()
        after_path = QPainterPath()
        after_fill = QPainterPath()

        for i in range(n_bins):
            x = left + (i / (n_bins - 1)) * plot_w
            yb = self._db_to_y(float(self._before_db[i]), top, plot_h)
            ya = self._db_to_y(float(self._after_db[i]), top, plot_h)
            if i == 0:
                before_path.moveTo(x, yb)
                after_path.moveTo(x, ya)
                after_fill.moveTo(x, top + plot_h)
                after_fill.lineTo(x, ya)
            else:
                before_path.lineTo(x, yb)
                after_path.lineTo(x, ya)
                after_fill.lineTo(x, ya)

        after_fill.lineTo(left + plot_w, top + plot_h)
        after_fill.closeSubpath()

        # Subtle cyan area under processed trace
        fill_grad = QLinearGradient(0, top, 0, top + plot_h)
        fill_grad.setColorAt(0.0, QColor(34, 211, 238, 65))
        fill_grad.setColorAt(1.0, QColor(34, 211, 238, 5))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill_grad)
        p.drawPath(after_fill)

        # Before trace
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(148, 163, 184, 175), 1.4, Qt.PenStyle.DashLine))
        p.drawPath(before_path)

        # After trace
        p.setPen(QPen(QColor(ACCENT_CYAN), 2.0))
        p.drawPath(after_path)
