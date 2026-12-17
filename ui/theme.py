"""
Modern dark broadcast studio QSS theme and color tokens for PySide6.
"""

BG_PRIMARY = "#0F1218"
BG_CARD = "#171C24"
BG_INPUT = "#1E2430"
BORDER_SUBTLE = "#283040"
TEXT_PRIMARY = "#E6EDF7"
TEXT_MUTED = "#8E9AAF"
ACCENT_CYAN = "#22D3EE"
ACCENT_GREEN = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#F43F5E"

DARK_STYLESHEET = f"""
QWidget {{
    background-color: {BG_PRIMARY};
    color: {TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {BG_PRIMARY};
}}

QFrame#Card, QGroupBox#StageCard {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
}}

QGroupBox#StageCard {{
    margin-top: 10px;
    padding-top: 14px;
    font-weight: 600;
}}

QGroupBox#StageCard::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: {TEXT_PRIMARY};
    background-color: {BG_CARD};
}}

QLabel#Muted {{
    color: {TEXT_MUTED};
    font-size: 12px;
    background: transparent;
}}

QLabel#Title {{
    font-size: 18px;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    background: transparent;
}}

QLabel#WarningBanner {{
    background-color: #32230D;
    border: 1px solid #925E12;
    border-radius: 8px;
    color: #FCD34D;
    padding: 8px 12px;
    font-weight: 500;
}}

QLabel#ErrorBanner {{
    background-color: #35141C;
    border: 1px solid #9F1239;
    border-radius: 8px;
    color: #FDA4AF;
    padding: 8px 12px;
    font-weight: 500;
}}

QComboBox, QLineEdit {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 20px;
    color: {TEXT_PRIMARY};
}}

QComboBox:hover, QLineEdit:hover {{
    border-color: #3B475E;
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    selection-background-color: #253044;
    color: {TEXT_PRIMARY};
}}

QPushButton {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}

QPushButton:hover {{
    background-color: #262E3D;
    border-color: #41506B;
}}

QPushButton:pressed {{
    background-color: #1A202B;
}}

QPushButton#PowerBtn {{
    background-color: #1E2430;
    border: 2px solid #384459;
    border-radius: 10px;
    padding: 10px 22px;
    font-size: 14px;
    font-weight: 700;
}}

QPushButton#PowerBtn[active="true"] {{
    background-color: #0D3B2E;
    border-color: {ACCENT_GREEN};
    color: #6EE7B7;
}}

QPushButton#PowerBtn[bypassed="true"] {{
    background-color: #3B1B22;
    border-color: {ACCENT_RED};
    color: #FDA4AF;
}}

QPushButton#CompareBtn {{
    background-color: #1E2430;
    border: 1px solid #3B475E;
    border-radius: 8px;
    padding: 9px 16px;
    font-weight: 700;
}}

QPushButton#CompareBtn:checked {{
    background-color: #422A08;
    border: 1px solid {ACCENT_AMBER};
    color: #FDE68A;
}}

QPushButton#AccentBtn {{
    background-color: #0E3A4A;
    border: 1px solid {ACCENT_CYAN};
    color: #CFFAFE;
}}

QPushButton#AccentBtn:hover {{
    background-color: #124B60;
}}

QSlider::groove:horizontal {{
    border: none;
    height: 6px;
    background: #252D3B;
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background: {ACCENT_CYAN};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: #E2E8F0;
    border: 2px solid {ACCENT_CYAN};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}}

QCheckBox {{
    spacing: 8px;
    background: transparent;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #41506B;
    background: {BG_INPUT};
}}

QCheckBox::indicator:checked {{
    background: {ACCENT_CYAN};
    border-color: {ACCENT_CYAN};
}}

QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollBar:vertical {{
    background: {BG_PRIMARY};
    width: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: #2C3547;
    border-radius: 5px;
    min-height: 24px;
}}

QProgressBar {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    text-align: center;
    height: 18px;
}}

QProgressBar::chunk {{
    background-color: {ACCENT_CYAN};
    border-radius: 5px;
}}
"""
