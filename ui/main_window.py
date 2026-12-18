"""
Main PySide6 dark studio window for Crystal Clear Voice.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from audio_engine import AudioEngine, list_audio_devices, pick_default_devices
from config import (
    APP_TITLE,
    APP_VERSION,
    EQ_PRESETS,
    build_full_preset,
    delete_custom_preset,
    get_all_preset_names,
    load_settings,
    resolve_preset,
    save_custom_preset,
    save_settings,
    set_windows_autostart,
)
from dsp.chain import VoiceProcessingChain
from .spectrum import LevelMeterWidget, SpectrumAnalyzerWidget
from .tray import VoiceTrayController


class _VbCableHelpDialog(QDialog):
    """Clear offline guide when VB-Audio Virtual Cable is not detected."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VB-Audio Virtual Cable Setup Guide")
        self.setMinimumWidth(500)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        hdr = QLabel("Virtual Microphone Driver Not Detected")
        hdr.setObjectName("Title")
        layout.addWidget(hdr)

        body = QLabel(
            "Crystal Clear Voice outputs your cleaned studio voice to a virtual microphone cable "
            "so Zoom, Google Meet, Discord, OBS, Teams, and WhatsApp can select it.\n\n"
            "How to install VB-Audio Virtual Cable (Free, 100% Offline once installed):\n"
            "1. Download VB-CABLE Driver Pack from vb-audio.com/Cable/\n"
            "2. Extract the ZIP folder and right-click VBCABLE_Setup_x64.exe -> 'Run as administrator'.\n"
            "3. Click 'Install Driver' and reboot Windows if prompted.\n"
            "4. Return here and click 'Refresh Devices'. Select 'CABLE Input (VB-Audio Virtual Cable)' "
            "as the Output device.\n"
            "5. In Zoom / Discord / Meet / OBS / Teams, choose 'CABLE Output (VB-Audio Virtual Cable)' "
            "as your Microphone."
        )
        body.setWordWrap(True)
        layout.addWidget(body)

        ok_btn = QPushButton("Got It")
        ok_btn.setObjectName("AccentBtn")
        ok_btn.clicked.connect(self.accept)
        layout.addWidget(ok_btn, alignment=Qt.AlignmentFlag.AlignRight)


class _SliderControl(QWidget):
    """Reusable labeled slider with live formatted value readout."""

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        step: float,
        unit: str,
        initial: float,
        on_change: Callable[[float], None],
        decimals: int = 1,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._min = min_val
        self._step = step
        self._unit = unit
        self._decimals = decimals
        self._on_change = on_change
        self._suppress = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        top = QHBoxLayout()
        self._lbl = QLabel(label)
        self._lbl.setStyleSheet("background: transparent;")
        self._val_lbl = QLabel()
        self._val_lbl.setStyleSheet("color: #22D3EE; font-family: Consolas; font-size: 12px; background: transparent;")
        top.addWidget(self._lbl)
        top.addStretch(1)
        top.addWidget(self._val_lbl)
        layout.addLayout(top)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        steps_count = max(1, int(round((max_val - min_val) / step)))
        self._slider.setRange(0, steps_count)
        self._slider.valueChanged.connect(self._handle_slider)
        layout.addWidget(self._slider)

        self.set_value(initial, emit=False)

    def _format_val(self, v: float) -> str:
        if self._decimals == 0:
            return f"{int(round(v))} {self._unit}".strip()
        return f"{v:.{self._decimals}f} {self._unit}".strip()

    def _handle_slider(self, idx: int) -> None:
        val = self._min + idx * self._step
        self._val_lbl.setText(self._format_val(val))
        if not self._suppress:
            self._on_change(val)

    def set_value(self, val: float, emit: bool = False) -> None:
        self._suppress = not emit
        idx = int(round((val - self._min) / self._step))
        idx = max(self._slider.minimum(), min(self._slider.maximum(), idx))
        self._slider.setValue(idx)
        actual = self._min + idx * self._step
        self._val_lbl.setText(self._format_val(actual))
        self._suppress = False


class MainWindow(QMainWindow):
    """Primary desktop interface for Crystal Clear Voice."""

    def __init__(self, start_minimized: bool = False) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE} v{APP_VERSION}")
        self.resize(1120, 860)
        self.setMinimumSize(920, 700)

        self.settings = load_settings()
        self.chain = VoiceProcessingChain(config=copy.deepcopy(self.settings.chain))
        self.engine = AudioEngine(self.chain)

        self._suppress_ui_events = False
        self._force_quit = False
        self._tray: Optional[VoiceTrayController] = None
        self._stage_controls: Dict[str, _SliderControl] = {}
        self._stage_toggles: Dict[str, QCheckBox] = {}

        self._build_ui()
        self._setup_tray()
        self._reload_preset_list()
        self._refresh_devices(preserve_selection=True)
        self._sync_ui_from_config()

        # Real-time meter & telemetry timer (~30 FPS; audio runs in its own thread)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)
        self._ui_timer.timeout.connect(self._update_live_telemetry)
        self._ui_timer.start()

        if self.settings.auto_start_processing:
            self._start_engine()

        if start_minimized:
            QTimer.singleShot(0, self.hide)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(10)

        # ── 1. Top Header Bar ─────────────────────────────────────────────
        header = QFrame()
        header.setObjectName("Card")
        hdr_layout = QHBoxLayout(header)
        hdr_layout.setContentsMargins(14, 10, 14, 10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel(f"{APP_TITLE}  •  Offline Broadcast Voice Studio")
        title_lbl.setObjectName("Title")
        self._engine_badge = QLabel("Denoiser: Initializing...")
        self._engine_badge.setObjectName("Muted")
        title_col.addWidget(title_lbl)
        title_col.addWidget(self._engine_badge)
        hdr_layout.addLayout(title_col)

        hdr_layout.addStretch(1)

        self._telemetry_lbl = QLabel("CPU: 0.0%  |  Latency: -- ms  |  XRuns: 0")
        self._telemetry_lbl.setStyleSheet("color: #94A3B8; font-family: Consolas; font-size: 12px; background: transparent;")
        hdr_layout.addWidget(self._telemetry_lbl)
        hdr_layout.addSpacing(14)

        self._compare_btn = QPushButton("Compare: PROCESSED")
        self._compare_btn.setObjectName("CompareBtn")
        self._compare_btn.setCheckable(True)
        self._compare_btn.setToolTip("Instant A/B compare between original raw mic and processed voice")
        self._compare_btn.toggled.connect(self._on_compare_toggled)
        hdr_layout.addWidget(self._compare_btn)

        self._power_btn = QPushButton("VOICE FX: ON")
        self._power_btn.setObjectName("PowerBtn")
        self._power_btn.setCheckable(True)
        self._power_btn.setChecked(not self.settings.chain.bypass)
        self._power_btn.clicked.connect(self._on_power_clicked)
        hdr_layout.addWidget(self._power_btn)

        main_layout.addWidget(header)

        # ── 2. Warning / Error Banners ────────────────────────────────────
        self._vb_banner = QFrame()
        vb_lay = QHBoxLayout(self._vb_banner)
        vb_lay.setContentsMargins(0, 0, 0, 0)
        self._vb_lbl = QLabel(
            "VB-Audio Virtual Cable ('CABLE Input' / 'Speakers (VB-Audio Virtual Cable)') was not detected. Install VB-Cable & click Refresh."
        )
        self._vb_lbl.setObjectName("WarningBanner")
        self._vb_help_btn = QPushButton("Install Guide")
        self._vb_help_btn.clicked.connect(lambda: _VbCableHelpDialog(self).exec())
        vb_lay.addWidget(self._vb_lbl, stretch=1)
        vb_lay.addWidget(self._vb_help_btn)
        self._vb_banner.setVisible(False)
        main_layout.addWidget(self._vb_banner)

        self._feedback_banner = QLabel("")
        self._feedback_banner.setObjectName("WarningBanner")
        self._feedback_banner.setVisible(False)
        main_layout.addWidget(self._feedback_banner)

        self._error_banner = QLabel("")
        self._error_banner.setObjectName("ErrorBanner")
        self._error_banner.setVisible(False)
        main_layout.addWidget(self._error_banner)

        # ── 3. Audio Routing & Sidetone Bar ───────────────────────────────
        dev_card = QFrame()
        dev_card.setObjectName("Card")
        dev_grid = QGridLayout(dev_card)
        dev_grid.setContentsMargins(12, 10, 12, 10)
        dev_grid.setHorizontalSpacing(10)
        dev_grid.setVerticalSpacing(8)

        in_lbl = QLabel("Input Microphone:")
        in_lbl.setStyleSheet("background: transparent; font-weight: 600;")
        self._in_combo = QComboBox()
        self._in_combo.currentIndexChanged.connect(self._on_device_changed)

        out_lbl = QLabel("Virtual Mic Output:")
        out_lbl.setStyleSheet("background: transparent; font-weight: 600;")
        self._out_combo = QComboBox()
        self._out_combo.currentIndexChanged.connect(self._on_device_changed)

        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.clicked.connect(self._on_refresh_clicked)

        self._exclusive_chk = QCheckBox("WASAPI Exclusive")
        self._exclusive_chk.setChecked(self.settings.audio.wasapi_exclusive)
        self._exclusive_chk.toggled.connect(self._on_device_changed)

        self._stereo_chk = QCheckBox("Stereo if mic is stereo")
        self._stereo_chk.setChecked(self.settings.audio.prefer_stereo_if_available)
        self._stereo_chk.toggled.connect(self._on_device_changed)

        dev_grid.addWidget(in_lbl, 0, 0)
        dev_grid.addWidget(self._in_combo, 0, 1)
        dev_grid.addWidget(out_lbl, 0, 2)
        dev_grid.addWidget(self._out_combo, 0, 3)
        dev_grid.addWidget(self._refresh_btn, 0, 4)

        # Sidetone row
        self._sidetone_chk = QCheckBox("Monitor My Voice (Sidetone)")
        self._sidetone_chk.setChecked(self.settings.audio.sidetone_enabled)
        self._sidetone_chk.toggled.connect(self._on_sidetone_changed)

        self._mon_combo = QComboBox()
        self._mon_combo.currentIndexChanged.connect(self._on_sidetone_changed)

        mon_vol_lbl = QLabel("Monitor Vol:")
        mon_vol_lbl.setStyleSheet("background: transparent;")
        self._mon_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._mon_vol_slider.setRange(0, 100)
        self._mon_vol_slider.setValue(int(self.settings.audio.sidetone_volume * 100))
        self._mon_vol_slider.valueChanged.connect(self._on_sidetone_vol_moved)

        dev_grid.addWidget(self._sidetone_chk, 1, 0)
        dev_grid.addWidget(self._mon_combo, 1, 1)
        mon_vol_wrap = QHBoxLayout()
        mon_vol_wrap.addWidget(mon_vol_lbl)
        mon_vol_wrap.addWidget(self._mon_vol_slider)
        dev_grid.addLayout(mon_vol_wrap, 1, 2)
        dev_grid.addWidget(self._exclusive_chk, 1, 3)
        dev_grid.addWidget(self._stereo_chk, 1, 4)

        dev_grid.setColumnStretch(1, 2)
        dev_grid.setColumnStretch(3, 2)
        main_layout.addWidget(dev_card)

        # ── 4. Live Meters & Spectrum Analyzer ────────────────────────────
        vis_card = QFrame()
        vis_card.setObjectName("Card")
        vis_lay = QHBoxLayout(vis_card)
        vis_lay.setContentsMargins(12, 10, 12, 10)
        vis_lay.setSpacing(14)

        meters_col = QVBoxLayout()
        meters_col.setSpacing(8)
        self._in_meter = LevelMeterWidget("INPUT MIC", show_clip=True)
        self._out_meter = LevelMeterWidget("OUTPUT (VIRTUAL MIC)", show_clip=False)
        self._gr_summary = QLabel("Gate GR: 0.0 dB  |  De-Ess: 0.0 dB  |  Comp GR: 0.0 dB  |  AGC: +0.0 dB")
        self._gr_summary.setStyleSheet("color: #8E9AAF; font-family: Consolas; font-size: 11px; background: transparent;")
        meters_col.addWidget(self._in_meter)
        meters_col.addWidget(self._out_meter)
        meters_col.addWidget(self._gr_summary)

        self._spectrum = SpectrumAnalyzerWidget()
        vis_lay.addLayout(meters_col, stretch=2)
        vis_lay.addWidget(self._spectrum, stretch=3)
        main_layout.addWidget(vis_card)

        # ── 5. Presets, Calibration & App Options Bar ─────────────────────
        preset_card = QFrame()
        preset_card.setObjectName("Card")
        p_lay = QHBoxLayout(preset_card)
        p_lay.setContentsMargins(12, 8, 12, 8)
        p_lay.setSpacing(8)

        p_lbl = QLabel("Voice Preset:")
        p_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        self._preset_combo = QComboBox()
        self._preset_combo.currentTextChanged.connect(self._on_preset_selected)

        save_preset_btn = QPushButton("Save Preset")
        save_preset_btn.clicked.connect(self._on_save_custom_preset)

        del_preset_btn = QPushButton("Delete")
        del_preset_btn.clicked.connect(self._on_delete_custom_preset)

        wizard_btn = QPushButton("Mic Calibration Wizard")
        wizard_btn.setObjectName("AccentBtn")
        wizard_btn.clicked.connect(self._open_calibration_wizard)

        reset_btn = QPushButton("Reset to Default")
        reset_btn.clicked.connect(self._on_reset_defaults)

        self._tray_chk = QCheckBox("Minimize to Tray")
        self._tray_chk.setChecked(self.settings.minimize_to_tray)
        self._tray_chk.toggled.connect(self._on_app_pref_changed)

        self._startup_chk = QCheckBox("Start with Windows")
        self._startup_chk.setChecked(self.settings.start_with_windows)
        self._startup_chk.toggled.connect(self._on_startup_toggled)

        p_lay.addWidget(p_lbl)
        p_lay.addWidget(self._preset_combo)
        p_lay.addWidget(save_preset_btn)
        p_lay.addWidget(del_preset_btn)
        p_lay.addSpacing(8)
        p_lay.addWidget(wizard_btn)
        p_lay.addWidget(reset_btn)
        p_lay.addStretch(1)
        p_lay.addWidget(self._tray_chk)
        p_lay.addWidget(self._startup_chk)
        main_layout.addWidget(preset_card)

        # ── 6. 9-Stage Processing Chain Controls (Scrollable 2-Col Grid) ──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        stages_container = QWidget()
        stages_grid = QGridLayout(stages_container)
        stages_grid.setContentsMargins(0, 0, 4, 4)
        stages_grid.setSpacing(10)

        self._build_stage_cards(stages_grid)
        scroll.setWidget(stages_container)
        main_layout.addWidget(scroll, stretch=1)

    def _make_stage_card(self, key: str, title: str, enabled: bool) -> tuple[QGroupBox, QVBoxLayout]:
        box = QGroupBox(title)
        box.setObjectName("StageCard")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 12, 12, 10)
        lay.setSpacing(6)

        chk = QCheckBox("Enable Stage")
        chk.setChecked(enabled)
        chk.toggled.connect(lambda _v: self._on_chain_edited())
        self._stage_toggles[key] = chk
        lay.addWidget(chk)
        return box, lay

    def _add_slider(
        self,
        parent_lay: QVBoxLayout,
        key: str,
        label: str,
        min_v: float,
        max_v: float,
        step: float,
        unit: str,
        initial: float,
        decimals: int = 1,
    ) -> _SliderControl:
        ctrl = _SliderControl(
            label=label,
            min_val=min_v,
            max_val=max_v,
            step=step,
            unit=unit,
            initial=initial,
            on_change=lambda _val: self._on_chain_edited(),
            decimals=decimals,
        )
        self._stage_controls[key] = ctrl
        parent_lay.addWidget(ctrl)
        return ctrl

    def _build_stage_cards(self, grid: QGridLayout) -> None:
        c = self.settings.chain

        # Stage 1: Input Gain
        b1, l1 = self._make_stage_card("input_gain", "1. Input Gain / Trim", c.input_gain.enabled)
        self._add_slider(l1, "input_gain_db", "Input Trim", -24.0, 24.0, 0.5, "dB", c.input_gain.gain_db)
        l1.addStretch(1)
        grid.addWidget(b1, 0, 0)

        # Stage 2: High-Pass Filter
        b2, l2 = self._make_stage_card("highpass", "2. High-Pass Filter (Rumble / Plosives)", c.highpass.enabled)
        self._add_slider(l2, "hp_cutoff", "Cutoff Frequency", 40.0, 180.0, 2.0, "Hz", c.highpass.cutoff_hz, decimals=0)
        l2.addStretch(1)
        grid.addWidget(b2, 0, 1)

        # Stage 3: AI Noise Suppression + Dereverb + Click Suppression
        b3, l3 = self._make_stage_card("denoiser", "3. AI Noise Suppression && Mic Cleanup", c.denoiser.enabled)
        eng_row = QHBoxLayout()
        eng_lbl = QLabel("Engine:")
        eng_lbl.setStyleSheet("background: transparent;")
        self._denoise_engine_combo = QComboBox()
        self._denoise_engine_combo.addItem("Auto (DeepFilterNet -> RNNoise)", "auto")
        self._denoise_engine_combo.addItem("DeepFilterNet (Preferred)", "deepfilternet")
        self._denoise_engine_combo.addItem("RNNoise (Lightweight)", "rnnoise")
        self._denoise_engine_combo.addItem("Built-in Spectral Suppressor", "spectral")
        self._denoise_engine_combo.currentIndexChanged.connect(lambda _i: self._on_chain_edited())
        eng_row.addWidget(eng_lbl)
        eng_row.addWidget(self._denoise_engine_combo, stretch=1)
        l3.addLayout(eng_row)
        self._add_slider(l3, "denoise_strength", "Noise Suppression Strength", 0.0, 100.0, 1.0, "%", c.denoiser.strength, decimals=0)
        self._dereverb_chk = QCheckBox("Echo / Room Reverb Reduction (Dereverb)")
        self._dereverb_chk.setChecked(c.denoiser.dereverb_enabled)
        self._dereverb_chk.toggled.connect(lambda _v: self._on_chain_edited())
        l3.addWidget(self._dereverb_chk)
        self._add_slider(l3, "dereverb_strength", "Dereverb Amount", 0.0, 100.0, 1.0, "%", c.denoiser.dereverb_strength, decimals=0)
        self._click_chk = QCheckBox("Keyboard && Mouse Click Suppression")
        self._click_chk.setChecked(c.denoiser.click_suppression_enabled)
        self._click_chk.toggled.connect(lambda _v: self._on_chain_edited())
        l3.addWidget(self._click_chk)
        self._add_slider(l3, "click_sens", "Click Sensitivity", 0.0, 100.0, 1.0, "%", c.denoiser.click_sensitivity, decimals=0)
        grid.addWidget(b3, 1, 0)

        # Stage 4: Gentle Noise Gate / Expander
        b4, l4 = self._make_stage_card("gate", "4. Gentle Noise Gate / Expander", c.gate.enabled)
        self._add_slider(l4, "gate_thresh", "Threshold", -70.0, -18.0, 0.5, "dBFS", c.gate.threshold_db)
        self._add_slider(l4, "gate_attack", "Attack", 1.0, 30.0, 0.5, "ms", c.gate.attack_ms)
        self._add_slider(l4, "gate_release", "Release (Protects Word Endings)", 40.0, 450.0, 5.0, "ms", c.gate.release_ms, decimals=0)
        self._add_slider(l4, "gate_range", "Max Attenuation", 6.0, 42.0, 1.0, "dB", c.gate.range_db, decimals=0)
        l4.addStretch(1)
        grid.addWidget(b4, 1, 1)

        # Stage 5: De-Esser
        b5, l5 = self._make_stage_card("deesser", "5. De-Esser (5–8 kHz Sibilance)", c.deesser.enabled)
        self._add_slider(l5, "deess_freq", "Center Frequency", 4500.0, 9000.0, 100.0, "Hz", c.deesser.center_freq_hz, decimals=0)
        self._add_slider(l5, "deess_thresh", "Threshold", -45.0, -8.0, 0.5, "dBFS", c.deesser.threshold_db)
        self._add_slider(l5, "deess_red", "Max Reduction", 0.0, 14.0, 0.5, "dB", c.deesser.max_reduction_db)
        l5.addStretch(1)
        grid.addWidget(b5, 2, 0)

        # Stage 6: Parametric EQ
        b6, l6 = self._make_stage_card("eq", "6. Parametric EQ (Warmth && Clarity)", c.eq.enabled)
        self._add_slider(l6, "eq_warmth", "Low Warmth (~130 Hz)", -4.0, 6.0, 0.5, "dB", c.eq.low_warmth_gain_db)
        self._add_slider(l6, "eq_mud", "Mud Cut (~250 Hz)", -8.0, 3.0, 0.5, "dB", c.eq.mud_gain_db)
        self._add_slider(l6, "eq_presence", "Presence Boost (~3.8 kHz)", -4.0, 7.0, 0.5, "dB", c.eq.presence_gain_db)
        self._add_slider(l6, "eq_air", "Air Shelf (>10.5 kHz)", -4.0, 7.0, 0.5, "dB", c.eq.air_gain_db)
        grid.addWidget(b6, 2, 1)

        # Stage 7: Compressor
        b7, l7 = self._make_stage_card("compressor", "7. Vocal Compressor (Soft Knee)", c.compressor.enabled)
        self._add_slider(l7, "comp_thresh", "Threshold", -38.0, -6.0, 0.5, "dBFS", c.compressor.threshold_db)
        self._add_slider(l7, "comp_ratio", "Ratio", 1.5, 6.0, 0.1, ":1", c.compressor.ratio)
        self._add_slider(l7, "comp_attack", "Attack", 1.0, 40.0, 0.5, "ms", c.compressor.attack_ms)
        self._add_slider(l7, "comp_release", "Release", 40.0, 350.0, 5.0, "ms", c.compressor.release_ms, decimals=0)
        self._comp_makeup_chk = QCheckBox("Auto Make-Up Gain")
        self._comp_makeup_chk.setChecked(c.compressor.auto_makeup)
        self._comp_makeup_chk.toggled.connect(lambda _v: self._on_chain_edited())
        l7.addWidget(self._comp_makeup_chk)
        grid.addWidget(b7, 3, 0)

        # Stage 8 & 9: Limiter + AGC
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        b8, l8 = self._make_stage_card("limiter", "8. Brickwall Peak Limiter (-1 dBFS)", c.limiter.enabled)
        self._add_slider(l8, "lim_ceil", "Output Ceiling", -6.0, -0.1, 0.1, "dBFS", c.limiter.ceiling_db)
        right_col.addWidget(b8)

        b9, l9 = self._make_stage_card("agc", "9. Auto-Gain Loudness Normalizer (AGC)", c.agc.enabled)
        self._add_slider(l9, "agc_lufs", "Target Loudness", -24.0, -12.0, 0.5, "LUFS", c.agc.target_lufs)
        self._add_slider(l9, "agc_boost", "Max Boost Cap", 0.0, 18.0, 0.5, "dB", c.agc.max_boost_db)
        right_col.addWidget(b9)

        grid.addLayout(right_col, 3, 1)

    def _setup_tray(self) -> None:
        self._tray = VoiceTrayController(
            parent=self,
            on_show=self._restore_from_tray,
            on_toggle_active=self._toggle_bypass_from_tray,
            on_toggle_compare=lambda: self._compare_btn.setChecked(not self._compare_btn.isChecked()),
            on_select_preset=self._apply_preset_by_name,
            on_quit=self._quit_app,
        )
        self._tray.show()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _toggle_bypass_from_tray(self) -> None:
        self._power_btn.setChecked(not self._power_btn.isChecked())
        self._on_power_clicked()

    def _quit_app(self) -> None:
        self._force_quit = True
        self.close()

    def _reload_preset_list(self) -> None:
        self._suppress_ui_events = True
        names = get_all_preset_names()
        self._preset_combo.clear()
        for n in names:
            self._preset_combo.addItem(n)
        idx = self._preset_combo.findText(self.settings.active_preset)
        if idx >= 0:
            self._preset_combo.setCurrentIndex(idx)
        if self._tray is not None:
            self._tray.update_presets(names, self.settings.active_preset)
        self._suppress_ui_events = False

    def _on_refresh_clicked(self) -> None:
        was_running = self.engine.is_running()
        self.engine.stop()
        self._refresh_devices(preserve_selection=True, refresh_portaudio=True)
        if was_running or self.settings.auto_start_processing:
            self._start_engine()

    def _refresh_devices(self, preserve_selection: bool = True, refresh_portaudio: bool = False) -> None:
        self._suppress_ui_events = True
        inputs, outputs, vb_ok = list_audio_devices(refresh_portaudio=refresh_portaudio)
        self._vb_banner.setVisible(not vb_ok)

        prev_in = self.settings.audio.input_device_name if preserve_selection else None
        prev_out = self.settings.audio.output_device_name if preserve_selection else None
        prev_mon = self.settings.audio.monitor_device_name if preserve_selection else None

        sel_in, sel_out = pick_default_devices(inputs, outputs, prev_in, prev_out)

        self._in_combo.clear()
        for d in inputs:
            label = f"{d.name} ({d.default_samplerate // 1000}kHz)"
            self._in_combo.addItem(label, d.name)
        if sel_in is not None:
            idx = self._in_combo.findData(sel_in.name)
            if idx >= 0:
                self._in_combo.setCurrentIndex(idx)
            self.settings.audio.input_device_name = sel_in.name

        self._out_combo.clear()
        for d in outputs:
            tag = " [VB-Cable]" if d.is_vb_cable_input else ""
            label = f"{d.name}{tag} ({d.default_samplerate // 1000}kHz)"
            self._out_combo.addItem(label, d.name)
        if sel_out is not None:
            idx = self._out_combo.findData(sel_out.name)
            if idx >= 0:
                self._out_combo.setCurrentIndex(idx)
            self.settings.audio.output_device_name = sel_out.name

        self._mon_combo.clear()
        mon_outputs = [d for d in outputs if not d.is_vb_cable_input]
        mon_outputs.sort(key=lambda d: ("s/pdif" in d.name.lower() or "spdif" in d.name.lower()))
        for d in mon_outputs:
            self._mon_combo.addItem(d.name, d.name)
        if prev_mon:
            idx = self._mon_combo.findData(prev_mon)
            if idx >= 0:
                self._mon_combo.setCurrentIndex(idx)
        if self._mon_combo.currentData():
            self.settings.audio.monitor_device_name = self._mon_combo.currentData()

        self._suppress_ui_events = False

    def _start_engine(self) -> None:
        ok, msg = self.engine.start(self.settings.audio)
        if not ok:
            self._error_banner.setText(msg or "Failed to start audio stream.")
            self._error_banner.setVisible(True)
        elif msg:
            self._error_banner.setText(msg)
            self._error_banner.setVisible(True)
        else:
            self._error_banner.setVisible(False)
        self._update_power_styles()

    def _on_device_changed(self) -> None:
        if self._suppress_ui_events:
            return
        self.settings.audio.input_device_name = self._in_combo.currentData()
        self.settings.audio.output_device_name = self._out_combo.currentData()
        self.settings.audio.wasapi_exclusive = self._exclusive_chk.isChecked()
        self.settings.audio.prefer_stereo_if_available = self._stereo_chk.isChecked()
        save_settings(self.settings)
        self._start_engine()

    def _on_sidetone_changed(self) -> None:
        if self._suppress_ui_events:
            return
        was_enabled = self.settings.audio.sidetone_enabled
        prev_mon = self.settings.audio.monitor_device_name
        self.settings.audio.sidetone_enabled = self._sidetone_chk.isChecked()
        self.settings.audio.monitor_device_name = self._mon_combo.currentData()
        save_settings(self.settings)
        if (was_enabled != self.settings.audio.sidetone_enabled) or (prev_mon != self.settings.audio.monitor_device_name):
            self._start_engine()
        else:
            self.engine.update_device_settings(self.settings.audio)

    def _on_sidetone_vol_moved(self, val: int) -> None:
        self.settings.audio.sidetone_volume = val / 100.0
        self.engine.update_device_settings(self.settings.audio)
        save_settings(self.settings)

    def _on_power_clicked(self) -> None:
        active = self._power_btn.isChecked()
        self.settings.chain.bypass = not active
        if active and not self.engine.is_running():
            self._start_engine()
        self.chain.update_config(self.settings.chain)
        save_settings(self.settings)
        self._update_power_styles()

    def _on_compare_toggled(self, checked: bool) -> None:
        self.settings.chain.compare_raw = checked
        self._compare_btn.setText("Compare: ORIGINAL RAW" if checked else "Compare: PROCESSED")
        self.chain.update_config(self.settings.chain)

    def _update_power_styles(self) -> None:
        bypassed = self.settings.chain.bypass
        running = self.engine.is_running()
        self._power_btn.setText("VOICE FX: BYPASSED" if bypassed else ("VOICE FX: ON" if running else "VOICE FX: STOPPED"))
        self._power_btn.setProperty("active", "true" if (running and not bypassed) else "false")
        self._power_btn.setProperty("bypassed", "true" if bypassed else "false")
        self._power_btn.style().unpolish(self._power_btn)
        self._power_btn.style().polish(self._power_btn)
        if self._tray is not None:
            self._tray.update_state(running, bypassed, self.settings.chain.compare_raw)

    def _sync_ui_from_config(self) -> None:
        self._suppress_ui_events = True
        c = self.settings.chain

        self._power_btn.setChecked(not c.bypass)
        self._compare_btn.setChecked(c.compare_raw)

        self._stage_toggles["input_gain"].setChecked(c.input_gain.enabled)
        self._stage_controls["input_gain_db"].set_value(c.input_gain.gain_db)

        self._stage_toggles["highpass"].setChecked(c.highpass.enabled)
        self._stage_controls["hp_cutoff"].set_value(c.highpass.cutoff_hz)

        self._stage_toggles["denoiser"].setChecked(c.denoiser.enabled)
        e_idx = self._denoise_engine_combo.findData(c.denoiser.engine)
        if e_idx >= 0:
            self._denoise_engine_combo.setCurrentIndex(e_idx)
        self._stage_controls["denoise_strength"].set_value(c.denoiser.strength)
        self._dereverb_chk.setChecked(c.denoiser.dereverb_enabled)
        self._stage_controls["dereverb_strength"].set_value(c.denoiser.dereverb_strength)
        self._click_chk.setChecked(c.denoiser.click_suppression_enabled)
        self._stage_controls["click_sens"].set_value(c.denoiser.click_sensitivity)

        self._stage_toggles["gate"].setChecked(c.gate.enabled)
        self._stage_controls["gate_thresh"].set_value(c.gate.threshold_db)
        self._stage_controls["gate_attack"].set_value(c.gate.attack_ms)
        self._stage_controls["gate_release"].set_value(c.gate.release_ms)
        self._stage_controls["gate_range"].set_value(c.gate.range_db)

        self._stage_toggles["deesser"].setChecked(c.deesser.enabled)
        self._stage_controls["deess_freq"].set_value(c.deesser.center_freq_hz)
        self._stage_controls["deess_thresh"].set_value(c.deesser.threshold_db)
        self._stage_controls["deess_red"].set_value(c.deesser.max_reduction_db)

        self._stage_toggles["eq"].setChecked(c.eq.enabled)
        self._stage_controls["eq_warmth"].set_value(c.eq.low_warmth_gain_db)
        self._stage_controls["eq_mud"].set_value(c.eq.mud_gain_db)
        self._stage_controls["eq_presence"].set_value(c.eq.presence_gain_db)
        self._stage_controls["eq_air"].set_value(c.eq.air_gain_db)

        self._stage_toggles["compressor"].setChecked(c.compressor.enabled)
        self._stage_controls["comp_thresh"].set_value(c.compressor.threshold_db)
        self._stage_controls["comp_ratio"].set_value(c.compressor.ratio)
        self._stage_controls["comp_attack"].set_value(c.compressor.attack_ms)
        self._stage_controls["comp_release"].set_value(c.compressor.release_ms)
        self._comp_makeup_chk.setChecked(c.compressor.auto_makeup)

        self._stage_toggles["limiter"].setChecked(c.limiter.enabled)
        self._stage_controls["lim_ceil"].set_value(c.limiter.ceiling_db)

        self._stage_toggles["agc"].setChecked(c.agc.enabled)
        self._stage_controls["agc_lufs"].set_value(c.agc.target_lufs)
        self._stage_controls["agc_boost"].set_value(c.agc.max_boost_db)

        self._suppress_ui_events = False
        self._update_power_styles()

    def _on_chain_edited(self) -> None:
        if self._suppress_ui_events:
            return
        c = self.settings.chain

        def _val(k: str) -> float:
            ctrl = self._stage_controls[k]
            return ctrl._min + ctrl._slider.value() * ctrl._step

        c.input_gain.enabled = self._stage_toggles["input_gain"].isChecked()
        c.input_gain.gain_db = _val("input_gain_db")

        c.highpass.enabled = self._stage_toggles["highpass"].isChecked()
        c.highpass.cutoff_hz = _val("hp_cutoff")

        c.denoiser.enabled = self._stage_toggles["denoiser"].isChecked()
        c.denoiser.engine = str(self._denoise_engine_combo.currentData())
        c.denoiser.strength = _val("denoise_strength")
        c.denoiser.dereverb_enabled = self._dereverb_chk.isChecked()
        c.denoiser.dereverb_strength = _val("dereverb_strength")
        c.denoiser.click_suppression_enabled = self._click_chk.isChecked()
        c.denoiser.click_sensitivity = _val("click_sens")

        c.gate.enabled = self._stage_toggles["gate"].isChecked()
        c.gate.threshold_db = _val("gate_thresh")
        c.gate.attack_ms = _val("gate_attack")
        c.gate.release_ms = _val("gate_release")
        c.gate.range_db = _val("gate_range")

        c.deesser.enabled = self._stage_toggles["deesser"].isChecked()
        c.deesser.center_freq_hz = _val("deess_freq")
        c.deesser.threshold_db = _val("deess_thresh")
        c.deesser.max_reduction_db = _val("deess_red")

        c.eq.enabled = self._stage_toggles["eq"].isChecked()
        c.eq.low_warmth_gain_db = _val("eq_warmth")
        c.eq.mud_gain_db = _val("eq_mud")
        c.eq.presence_gain_db = _val("eq_presence")
        c.eq.air_gain_db = _val("eq_air")

        c.compressor.enabled = self._stage_toggles["compressor"].isChecked()
        c.compressor.threshold_db = _val("comp_thresh")
        c.compressor.ratio = _val("comp_ratio")
        c.compressor.attack_ms = _val("comp_attack")
        c.compressor.release_ms = _val("comp_release")
        c.compressor.auto_makeup = self._comp_makeup_chk.isChecked()

        c.limiter.enabled = self._stage_toggles["limiter"].isChecked()
        c.limiter.ceiling_db = _val("lim_ceil")

        c.agc.enabled = self._stage_toggles["agc"].isChecked()
        c.agc.target_lufs = _val("agc_lufs")
        c.agc.max_boost_db = _val("agc_boost")

        self.chain.update_config(c)
        save_settings(self.settings)

    def _apply_preset_by_name(self, name: str) -> None:
        if not name:
            return
        bypass_state = self.settings.chain.bypass
        engine_pref = self.settings.chain.denoiser.engine
        new_chain = resolve_preset(name)
        new_chain.bypass = bypass_state
        new_chain.denoiser.engine = engine_pref
        self.settings.active_preset = name
        self.settings.chain = new_chain
        self.chain.update_config(new_chain)
        self._sync_ui_from_config()
        self._reload_preset_list()
        save_settings(self.settings)

    def _on_preset_selected(self, name: str) -> None:
        if self._suppress_ui_events or not name:
            return
        self._apply_preset_by_name(name)

    def _on_save_custom_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save Custom Preset", "Preset name:")
        name = name.strip()
        if not ok or not name:
            return
        if name in EQ_PRESETS:
            QMessageBox.warning(self, "Reserved Name", "Please choose a name different from built-in presets.")
            return
        save_custom_preset(name, self.settings.chain)
        self.settings.active_preset = name
        self._reload_preset_list()
        save_settings(self.settings)

    def _on_delete_custom_preset(self) -> None:
        name = self._preset_combo.currentText()
        if name in EQ_PRESETS:
            QMessageBox.information(self, "Built-in Preset", "Built-in presets cannot be deleted. Use 'Reset to Default'.")
            return
        delete_custom_preset(name)
        self._apply_preset_by_name("Warm Podcast")

    def _on_reset_defaults(self) -> None:
        self.settings.active_preset = "Warm Podcast"
        self.settings.chain = build_full_preset("Warm Podcast")
        self.chain.update_config(self.settings.chain)
        self._sync_ui_from_config()
        self._reload_preset_list()
        save_settings(self.settings)

    def _open_calibration_wizard(self) -> None:
        from .wizard import CalibrationWizardDialog

        dlg = CalibrationWizardDialog(self.engine, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_data is not None:
            res = dlg.result_data
            self._apply_preset_by_name(res.suggested_preset)
            self.settings.chain.input_gain.gain_db = res.suggested_gain_db
            self.settings.chain.gate.threshold_db = res.suggested_gate_db
            self.settings.chain.denoiser.dereverb_enabled = res.suggest_dereverb
            self.chain.update_config(self.settings.chain)
            self._sync_ui_from_config()
            save_settings(self.settings)

    def _on_app_pref_changed(self) -> None:
        self.settings.minimize_to_tray = self._tray_chk.isChecked()
        save_settings(self.settings)

    def _on_startup_toggled(self, checked: bool) -> None:
        self.settings.start_with_windows = checked
        ok = set_windows_autostart(checked, start_minimized=True)
        if checked and not ok:
            QMessageBox.information(
                self,
                "Windows Startup",
                "Automatic startup registration is available on Windows 10/11.",
            )
        save_settings(self.settings)

    def _update_live_telemetry(self) -> None:
        tel = self.engine.get_telemetry()
        m = tel.metrics
        if m is not None:
            self._in_meter.update_levels(m.input_peak_db, m.input_rms_db, clipped=m.input_clipped)
            self._out_meter.update_levels(
                m.output_peak_db,
                m.output_rms_db,
                clipped=False,
                extra_text=f"{m.output_lufs:5.1f} LUFS",
            )
            self._spectrum.update_spectrum(m.spectrum_before_db, m.spectrum_after_db)
            self._gr_summary.setText(
                f"Gate GR: -{m.gate_gr_db:.1f} dB  |  De-Ess: -{m.deesser_gr_db:.1f} dB  |  "
                f"Comp GR: -{m.comp_gr_db:.1f} dB  |  Lim: -{m.limiter_gr_db:.1f} dB  |  "
                f"AGC: {m.agc_gain_db:+.1f} dB"
            )
            eng_label = m.denoiser_engine.upper()
            if m.denoiser_fallback_reason:
                self._engine_badge.setText(f"Denoiser: {eng_label} (Fallback active)")
                self._engine_badge.setToolTip(m.denoiser_fallback_reason)
            else:
                self._engine_badge.setText(f"Denoiser: {eng_label} (100% Offline)")
                self._engine_badge.setToolTip("")

        self._telemetry_lbl.setText(
            f"CPU: {tel.cpu_usage_pct:4.1f}%  |  Latency: {tel.latency_ms:4.1f} ms  |  "
            f"SR: {tel.input_sr // 1000}->{tel.output_sr // 1000}kHz  |  "
            f"XRuns: {tel.underruns + tel.overruns}"
        )

        if tel.feedback_warning:
            self._feedback_banner.setText(tel.feedback_warning)
            self._feedback_banner.setVisible(True)
        else:
            self._feedback_banner.setVisible(False)

        if tel.last_error and not tel.running:
            self._error_banner.setText(tel.last_error)
            self._error_banner.setVisible(True)
            self._update_power_styles()

    def closeEvent(self, event) -> None:
        if not self._force_quit and self.settings.minimize_to_tray:
            event.ignore()
            self.hide()
            if self._tray is not None:
                self._tray.notify(APP_TITLE, "Running in system tray. Double-click icon to reopen.")
            return

        self._ui_timer.stop()
        self.engine.stop()
        save_settings(self.settings)
        if self._tray is not None:
            self._tray.hide()
        event.accept()
        QApplication.quit()
