"""
System tray integration for Crystal Clear Voice.
Generates a crisp vector microphone/waveform QIcon at runtime so no external asset is required.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget

from config import APP_TITLE


def build_tray_icon(active: bool = True) -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Dark circular badge
    p.setPen(QPen(QColor("#22D3EE" if active else "#F43F5E"), 4))
    p.setBrush(QColor("#111620"))
    p.drawEllipse(4, 4, 56, 56)

    # Stylized mic capsule
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#22D3EE" if active else "#94A3B8"))
    p.drawRoundedRect(24, 14, 16, 24, 8, 8)

    # Stand arc
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor("#E2E8F0"), 3))
    p.drawArc(18, 22, 28, 22, 180 * 16, 180 * 16)
    p.drawLine(32, 44, 32, 51)
    p.drawLine(24, 51, 40, 51)
    p.end()
    return QIcon(pix)


class VoiceTrayController:
    """Manages QSystemTrayIcon menu, preset switching, bypass toggle, and show/quit."""

    def __init__(
        self,
        parent: QWidget,
        on_show: Callable[[], None],
        on_toggle_active: Callable[[], None],
        on_toggle_compare: Callable[[], None],
        on_select_preset: Callable[[str], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._tray = QSystemTrayIcon(build_tray_icon(True), parent)
        self._tray.setToolTip(APP_TITLE)

        self._menu = QMenu(parent)
        self._show_act = QAction("Open Crystal Clear Voice", self._menu)
        self._show_act.triggered.connect(on_show)

        self._toggle_act = QAction("Processing: ON (Click to Bypass)", self._menu)
        self._toggle_act.triggered.connect(on_toggle_active)

        self._compare_act = QAction("A/B Compare Raw Mic", self._menu)
        self._compare_act.setCheckable(True)
        self._compare_act.triggered.connect(on_toggle_compare)

        self._preset_menu = QMenu("Presets", self._menu)
        self._on_select_preset = on_select_preset

        self._quit_act = QAction("Quit", self._menu)
        self._quit_act.triggered.connect(on_quit)

        self._menu.addAction(self._show_act)
        self._menu.addSeparator()
        self._menu.addAction(self._toggle_act)
        self._menu.addAction(self._compare_act)
        self._menu.addMenu(self._preset_menu)
        self._menu.addSeparator()
        self._menu.addAction(self._quit_act)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(
            lambda reason: on_show()
            if reason == QSystemTrayIcon.ActivationReason.DoubleClick
            else None
        )

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    def update_presets(self, preset_names: List[str], active_preset: str) -> None:
        self._preset_menu.clear()
        for name in preset_names:
            act = QAction(name, self._preset_menu)
            act.setCheckable(True)
            act.setChecked(name == active_preset)
            act.triggered.connect(lambda _chk=False, n=name: self._on_select_preset(n))
            self._preset_menu.addAction(act)

    def update_state(self, running: bool, bypassed: bool, comparing: bool) -> None:
        active = running and not bypassed
        self._tray.setIcon(build_tray_icon(active))
        if bypassed:
            self._toggle_act.setText("Processing: BYPASSED (Click to Enable)")
        elif running:
            self._toggle_act.setText("Processing: ON (Click to Bypass)")
        else:
            self._toggle_act.setText("Engine Stopped")
        self._compare_act.setChecked(comparing)
        self._tray.setToolTip(
            f"{APP_TITLE} — {'BYPASSED' if bypassed else ('ACTIVE' if running else 'STOPPED')}"
        )

    def notify(self, title: str, message: str) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 3000)
