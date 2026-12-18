"""Visual identity: black, white and neutral greys; one quiet accent for CleanFeed ON."""

from __future__ import annotations

BG = "#0a0a0a"
SURFACE = "#141414"
LINE = "#2a2a2a"
TEXT = "#ececec"
MUTED = "#8c8c8c"
FAINT = "#5a5a5a"
ON_DOT = "#a8d5b9"      # the only colour in the app: a pale, desaturated green dot when CleanFeed is on

FONT_STACK = '"Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif'

QSS = f"""
* {{ font-family: {FONT_STACK}; color: {TEXT}; }}
QMainWindow, #central {{ background: {BG}; }}
QToolTip {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px 6px; }}

#controlBar {{ background: transparent; }}
#controlBar QLabel {{ color: {MUTED}; font-size: 12px; }}
#controlBar #timeLabel {{ color: {TEXT}; font-size: 12px; }}
#controlBar #statsLabel {{ color: {FAINT}; font-size: 11px; font-family: "Cascadia Mono", Consolas, monospace; }}

QPushButton {{
    background: transparent; border: 1px solid transparent; border-radius: 6px;
    padding: 5px 10px; font-size: 12px; color: {TEXT};
}}
QPushButton:hover {{ background: rgba(255,255,255,0.07); }}
QPushButton:pressed {{ background: rgba(255,255,255,0.12); }}
QPushButton:disabled {{ color: {FAINT}; }}
QPushButton#segment {{ color: {MUTED}; border-radius: 5px; padding: 4px 10px; }}
QPushButton#segment:checked {{ color: {TEXT}; background: rgba(255,255,255,0.10); }}
QPushButton#primary {{
    border: 1px solid rgba(255,255,255,0.75); border-radius: 20px; padding: 9px 28px;
    font-size: 14px; letter-spacing: 0.5px;
}}
QPushButton#primary:hover {{ background: rgba(255,255,255,0.08); border-color: white; }}
QPushButton#quiet {{ color: {MUTED}; }}
QPushButton#quiet:hover {{ color: {TEXT}; }}

QComboBox {{
    background: transparent; border: 1px solid {LINE}; border-radius: 6px; padding: 4px 26px 4px 10px;
    font-size: 12px; color: {TEXT}; min-height: 18px;
}}
QComboBox:hover {{ border-color: #4a4a4a; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
QComboBox QAbstractItemView {{
    background: {SURFACE}; border: 1px solid {LINE}; selection-background-color: #262626;
    color: {TEXT}; outline: 0; padding: 4px;
}}

QSlider::groove:horizontal {{ height: 3px; background: rgba(255,255,255,0.18); border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: rgba(255,255,255,0.85); border-radius: 1px; }}
QSlider::handle:horizontal {{
    background: white; width: 11px; height: 11px; margin: -4px 0; border-radius: 5px;
}}

QMenu {{ background: {SURFACE}; border: 1px solid {LINE}; padding: 6px; }}
QMenu::item {{ padding: 6px 28px 6px 12px; border-radius: 4px; font-size: 12px; }}
QMenu::item:selected {{ background: #262626; }}
QMenu::item:disabled {{ color: {FAINT}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 5px 6px; }}

QDialog {{ background: {SURFACE}; }}
QDialog QLabel {{ font-size: 13px; }}
QLineEdit {{
    background: {BG}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 8px; font-size: 12px;
    selection-background-color: #3a3a3a;
}}
QCheckBox {{ font-size: 12px; spacing: 8px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid #5a5a5a; border-radius: 3px; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {TEXT}; border-color: {TEXT}; }}
QProgressBar {{ background: #222; border: none; border-radius: 2px; height: 4px; max-height: 4px; }}
QProgressBar::chunk {{ background: {TEXT}; border-radius: 2px; }}
QMessageBox {{ background: {SURFACE}; }}
QMessageBox QLabel {{ font-size: 13px; color: {TEXT}; }}
"""
