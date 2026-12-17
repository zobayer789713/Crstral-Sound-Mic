# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller single-file (.exe) build specification for Crystal Clear Voice (Windows 10/11).

Build command:
  pyinstaller --clean CrystalClearVoice.spec

Optional offline model bundling:
  If you copy cached DeepFilterNet3 weights into ./models/DeepFilterNet3 before building,
  PyInstaller embeds them directly inside the single .exe so the executable runs on
  air-gapped Windows PCs with zero internet access.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None

datas = []
binaries = []
hiddenimports = [
    "scipy.signal",
    "scipy.io.wavfile",
    "sounddevice",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
]

import os

# Collect DeepFilterNet, Torch, soxr, and RNNoise assets if installed in the build venv
for pkg in ("df", "libdf", "pyrnnoise", "soxr"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

# Bundle local offline DeepFilterNet weights from ./models or Windows cache if present
models_dir = Path("models")
if models_dir.exists():
    datas.append((str(models_dir), "models"))
else:
    local_app = os.environ.get("LOCALAPPDATA", "")
    for candidate in (
        Path(local_app) / "DeepFilterNet" / "DeepFilterNet" / "Cache" / "DeepFilterNet3",
        Path(local_app) / "DeepFilterNet" / "DeepFilterNet3",
        Path.home() / ".cache" / "DeepFilterNet" / "DeepFilterNet3",
    ):
        if candidate.exists() and any(candidate.iterdir()):
            datas.append((str(candidate), "models/DeepFilterNet3"))
            break

# Bundle local rnnoise.dll if placed in project root
rnnoise_dll = Path("rnnoise.dll")
if rnnoise_dll.exists():
    binaries.append((str(rnnoise_dll), "."))

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="CrystalClearVoice",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Windowed GUI app (use --cli from terminal if needed, or set True for CLI debug)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
