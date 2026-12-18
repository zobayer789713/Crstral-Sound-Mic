"""
Configuration, preset definitions, JSON persistence, and Windows startup integration
for Crystal Clear Voice.

All settings are stored locally on disk (no cloud sync, no telemetry).
"""

from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


APP_NAME = "CrystalClearVoice"
APP_TITLE = "Crystal Clear Voice"
APP_VERSION = "1.0.0"

INTERNAL_SAMPLE_RATE = 48000
FRAME_DURATION_MS = 10
FRAME_SIZE = int(INTERNAL_SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # 480 samples


def get_app_data_dir() -> Path:
    """Return the local user configuration directory."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_settings_path() -> Path:
    return get_app_data_dir() / "settings.json"


def get_custom_presets_path() -> Path:
    return get_app_data_dir() / "custom_presets.json"


@dataclass
class InputGainConfig:
    enabled: bool = True
    gain_db: float = 0.0  # -24.0 to +24.0 dB


@dataclass
class HighPassConfig:
    enabled: bool = True
    cutoff_hz: float = 80.0  # 40 to 180 Hz
    order: int = 4  # 4th-order Butterworth (24 dB/oct)


@dataclass
class DenoiserConfig:
    enabled: bool = True
    engine: str = "auto"  # "auto" | "deepfilternet" | "rnnoise" | "spectral"
    strength: float = 85.0  # 0 to 100 %
    dereverb_enabled: bool = False
    dereverb_strength: float = 45.0  # 0 to 100 %
    click_suppression_enabled: bool = False
    click_sensitivity: float = 60.0  # 0 to 100 %


@dataclass
class NoiseGateConfig:
    enabled: bool = True
    threshold_db: float = -45.0  # -75 to -15 dBFS
    range_db: float = 24.0  # max downward attenuation (gentle expander)
    ratio: float = 3.0  # expansion ratio below threshold
    attack_ms: float = 5.0  # 1 to 30 ms
    release_ms: float = 160.0  # 40 to 500 ms (protects word endings)
    hold_ms: float = 60.0  # 0 to 200 ms


@dataclass
class DeEsserConfig:
    enabled: bool = True
    center_freq_hz: float = 6500.0  # 4500 to 9000 Hz
    bandwidth_hz: float = 2800.0
    threshold_db: float = -26.0  # -45 to -5 dBFS
    max_reduction_db: float = 6.0  # 0 to 15 dB


@dataclass
class EqConfig:
    enabled: bool = True
    preset_name: str = "Warm Podcast"
    mud_freq_hz: float = 250.0  # 150 to 400 Hz
    mud_gain_db: float = -3.0  # -8 to +4 dB
    mud_q: float = 1.2
    presence_freq_hz: float = 3800.0  # 2000 to 6000 Hz
    presence_gain_db: float = 2.5  # -6 to +8 dB
    presence_q: float = 1.0
    air_freq_hz: float = 10500.0  # 7500 to 14000 Hz
    air_gain_db: float = 1.5  # -6 to +8 dB
    low_warmth_freq_hz: float = 130.0  # optional gentle body shelf/bell
    low_warmth_gain_db: float = 0.0  # -4 to +6 dB


@dataclass
class CompressorConfig:
    enabled: bool = True
    threshold_db: float = -20.0  # -40 to -4 dBFS
    ratio: float = 3.0  # 1.5 to 8.0
    knee_db: float = 6.0  # soft knee width
    attack_ms: float = 10.0  # 1 to 50 ms
    release_ms: float = 120.0  # 30 to 400 ms
    auto_makeup: bool = True
    manual_makeup_db: float = 0.0


@dataclass
class LimiterConfig:
    enabled: bool = True
    ceiling_db: float = -1.0  # -6.0 to -0.1 dBFS
    release_ms: float = 60.0


@dataclass
class AgcConfig:
    enabled: bool = True
    target_lufs: float = -18.0  # -24 to -12 LUFS
    max_boost_db: float = 12.0
    max_cut_db: float = 12.0
    speed: float = 0.5  # 0.1 (slow) to 1.0 (faster)


@dataclass
class VoiceChainConfig:
    bypass: bool = False
    compare_raw: bool = False
    input_gain: InputGainConfig = field(default_factory=InputGainConfig)
    highpass: HighPassConfig = field(default_factory=HighPassConfig)
    denoiser: DenoiserConfig = field(default_factory=DenoiserConfig)
    gate: NoiseGateConfig = field(default_factory=NoiseGateConfig)
    deesser: DeEsserConfig = field(default_factory=DeEsserConfig)
    eq: EqConfig = field(default_factory=EqConfig)
    compressor: CompressorConfig = field(default_factory=CompressorConfig)
    limiter: LimiterConfig = field(default_factory=LimiterConfig)
    agc: AgcConfig = field(default_factory=AgcConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceChainConfig":
        cfg = cls()
        if not isinstance(data, dict):
            return cfg
        cfg.bypass = bool(data.get("bypass", cfg.bypass))
        cfg.compare_raw = bool(data.get("compare_raw", cfg.compare_raw))

        def _load_dc(dc_obj: Any, key: str) -> None:
            sub = data.get(key)
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if hasattr(dc_obj, k):
                        expected_type = type(getattr(dc_obj, k))
                        try:
                            setattr(dc_obj, k, expected_type(v))
                        except (TypeError, ValueError):
                            pass

        _load_dc(cfg.input_gain, "input_gain")
        _load_dc(cfg.highpass, "highpass")
        _load_dc(cfg.denoiser, "denoiser")
        _load_dc(cfg.gate, "gate")
        _load_dc(cfg.deesser, "deesser")
        _load_dc(cfg.eq, "eq")
        _load_dc(cfg.compressor, "compressor")
        _load_dc(cfg.limiter, "limiter")
        _load_dc(cfg.agc, "agc")
        return cfg


@dataclass
class AudioDeviceConfig:
    input_device_name: Optional[str] = None
    output_device_name: Optional[str] = None
    monitor_device_name: Optional[str] = None
    wasapi_exclusive: bool = False
    prefer_stereo_if_available: bool = False
    sidetone_enabled: bool = False
    sidetone_volume: float = 0.25  # 0.0 to 1.0
    block_size_ms: int = 10


@dataclass
class AppSettings:
    audio: AudioDeviceConfig = field(default_factory=AudioDeviceConfig)
    chain: VoiceChainConfig = field(default_factory=VoiceChainConfig)
    active_preset: str = "Warm Podcast"
    minimize_to_tray: bool = True
    start_minimized: bool = False
    start_with_windows: bool = False
    auto_start_processing: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "audio": asdict(self.audio),
            "chain": self.chain.to_dict(),
            "active_preset": self.active_preset,
            "minimize_to_tray": self.minimize_to_tray,
            "start_minimized": self.start_minimized,
            "start_with_windows": self.start_with_windows,
            "auto_start_processing": self.auto_start_processing,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppSettings":
        settings = cls()
        if not isinstance(data, dict):
            return settings
        audio_d = data.get("audio")
        if isinstance(audio_d, dict):
            for k, v in audio_d.items():
                if hasattr(settings.audio, k):
                    setattr(settings.audio, k, v)
        if "chain" in data:
            settings.chain = VoiceChainConfig.from_dict(data["chain"])
        settings.active_preset = str(data.get("active_preset", settings.active_preset))
        settings.minimize_to_tray = bool(data.get("minimize_to_tray", settings.minimize_to_tray))
        settings.start_minimized = bool(data.get("start_minimized", settings.start_minimized))
        settings.start_with_windows = bool(data.get("start_with_windows", settings.start_with_windows))
        settings.auto_start_processing = bool(data.get("auto_start_processing", settings.auto_start_processing))
        return settings


# Built-in EQ & Voice Presets
EQ_PRESETS: Dict[str, Dict[str, float]] = {
    "Natural": {
        "mud_freq_hz": 240.0,
        "mud_gain_db": -2.0,
        "mud_q": 1.1,
        "presence_freq_hz": 3600.0,
        "presence_gain_db": 1.5,
        "presence_q": 0.9,
        "air_freq_hz": 11000.0,
        "air_gain_db": 1.0,
        "low_warmth_freq_hz": 120.0,
        "low_warmth_gain_db": 0.0,
    },
    "Warm Podcast": {
        "mud_freq_hz": 250.0,
        "mud_gain_db": -3.0,
        "mud_q": 1.2,
        "presence_freq_hz": 3800.0,
        "presence_gain_db": 2.5,
        "presence_q": 1.0,
        "air_freq_hz": 10500.0,
        "air_gain_db": 1.5,
        "low_warmth_freq_hz": 130.0,
        "low_warmth_gain_db": 1.5,
    },
    "Bright Clear": {
        "mud_freq_hz": 260.0,
        "mud_gain_db": -3.5,
        "mud_q": 1.3,
        "presence_freq_hz": 4200.0,
        "presence_gain_db": 3.5,
        "presence_q": 1.1,
        "air_freq_hz": 10000.0,
        "air_gain_db": 2.5,
        "low_warmth_freq_hz": 120.0,
        "low_warmth_gain_db": -0.5,
    },
    "Deep Radio Voice": {
        "mud_freq_hz": 270.0,
        "mud_gain_db": -3.5,
        "mud_q": 1.2,
        "presence_freq_hz": 3200.0,
        "presence_gain_db": 2.5,
        "presence_q": 1.0,
        "air_freq_hz": 10500.0,
        "air_gain_db": 1.5,
        "low_warmth_freq_hz": 115.0,
        "low_warmth_gain_db": 3.0,
    },
    "Budget Mic Fix": {
        "mud_freq_hz": 230.0,
        "mud_gain_db": -4.0,
        "mud_q": 1.3,
        "presence_freq_hz": 3500.0,
        "presence_gain_db": 3.0,
        "presence_q": 1.0,
        "air_freq_hz": 9800.0,
        "air_gain_db": 2.0,
        "low_warmth_freq_hz": 135.0,
        "low_warmth_gain_db": 1.0,
    },
}


def build_full_preset(name: str) -> VoiceChainConfig:
    """Create a complete VoiceChainConfig for one of the built-in presets."""
    cfg = VoiceChainConfig()
    eq_vals = EQ_PRESETS.get(name, EQ_PRESETS["Warm Podcast"])
    cfg.eq.preset_name = name if name in EQ_PRESETS else "Warm Podcast"
    for k, v in eq_vals.items():
        setattr(cfg.eq, k, v)

    if name == "Natural":
        cfg.denoiser.strength = 68.0
        cfg.gate.threshold_db = -48.0
        cfg.compressor.ratio = 2.2
        cfg.compressor.threshold_db = -18.0
        cfg.deesser.max_reduction_db = 4.5
    elif name == "Warm Podcast":
        cfg.denoiser.strength = 75.0
        cfg.gate.threshold_db = -46.0
        cfg.compressor.ratio = 2.8
        cfg.compressor.threshold_db = -20.0
        cfg.deesser.max_reduction_db = 5.5
    elif name == "Bright Clear":
        cfg.denoiser.strength = 75.0
        cfg.gate.threshold_db = -46.0
        cfg.compressor.ratio = 2.8
        cfg.deesser.threshold_db = -28.0
        cfg.deesser.max_reduction_db = 7.0
    elif name == "Deep Radio Voice":
        cfg.highpass.cutoff_hz = 70.0
        cfg.denoiser.strength = 75.0
        cfg.gate.threshold_db = -46.0
        cfg.compressor.ratio = 3.2
        cfg.compressor.threshold_db = -22.0
        cfg.agc.target_lufs = -16.5
    elif name == "Budget Mic Fix":
        cfg.highpass.cutoff_hz = 85.0
        cfg.denoiser.strength = 82.0
        cfg.denoiser.dereverb_enabled = False
        cfg.denoiser.dereverb_strength = 25.0
        cfg.gate.threshold_db = -44.0
        cfg.deesser.threshold_db = -28.0
        cfg.deesser.max_reduction_db = 6.5
        cfg.compressor.ratio = 3.0
        cfg.compressor.threshold_db = -21.0
    return cfg


def load_settings() -> AppSettings:
    path = get_settings_path()
    if not path.exists():
        return AppSettings(chain=build_full_preset("Warm Podcast"))
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return AppSettings.from_dict(raw)
    except Exception:
        return AppSettings(chain=build_full_preset("Warm Podcast"))


def save_settings(settings: AppSettings) -> None:
    path = get_settings_path()
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(settings.to_dict(), f, indent=2)
    tmp_path.replace(path)


def load_custom_presets() -> Dict[str, Dict[str, Any]]:
    path = get_custom_presets_path()
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_custom_preset(name: str, chain: VoiceChainConfig) -> None:
    presets = load_custom_presets()
    presets[name] = copy.deepcopy(chain.to_dict())
    path = get_custom_presets_path()
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)
    tmp_path.replace(path)


def delete_custom_preset(name: str) -> None:
    presets = load_custom_presets()
    if name in presets:
        del presets[name]
        path = get_custom_presets_path()
        with path.open("w", encoding="utf-8") as f:
            json.dump(presets, f, indent=2)


def get_all_preset_names() -> List[str]:
    names = list(EQ_PRESETS.keys())
    for custom_name in load_custom_presets().keys():
        if custom_name not in names:
            names.append(custom_name)
    return names


def resolve_preset(name: str) -> VoiceChainConfig:
    if name in EQ_PRESETS:
        return build_full_preset(name)
    custom = load_custom_presets()
    if name in custom:
        return VoiceChainConfig.from_dict(custom[name])
    return build_full_preset("Warm Podcast")


def set_windows_autostart(enabled: bool, start_minimized: bool = True) -> bool:
    """
    Register or unregister Crystal Clear Voice in HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run.
    Returns True on success, False if unavailable (e.g., non-Windows OS).
    """
    if sys.platform != "win32":
        return False
    try:
        import winreg

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                if getattr(sys, "frozen", False):
                    cmd = f'"{sys.executable}"'
                else:
                    script = str(Path(__file__).resolve().parent / "main.py")
                    cmd = f'"{sys.executable}" "{script}"'
                if start_minimized:
                    cmd += " --minimized"
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except Exception:
        return False
