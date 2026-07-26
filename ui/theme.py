"""Shared visual tokens, fonts and small stylesheet helpers for the desktop UI."""

from __future__ import annotations

from typing import Dict, Optional


COLORS: Dict[str, str] = {
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "primary_soft": "#EAF2FF",
    "cyan": "#0891B2",
    "success": "#059669",
    "success_soft": "#E8F7F1",
    "warning": "#D97706",
    "warning_soft": "#FFF5E6",
    "danger": "#DC2626",
    "danger_soft": "#FEECEC",
    "ink": "#172033",
    "text": "#344054",
    "muted": "#667085",
    "border": "#E4EAF2",
    "surface": "#FFFFFF",
    "canvas": "#F4F7FB",
}

UI_FONT_FAMILIES = [
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Arial Unicode MS",
    "Segoe UI",
    "sans-serif",
]

MONO_FONT_FAMILIES = [
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "SimHei",
    "Consolas",
    "Noto Sans Mono CJK SC",
    "monospace",
]


def _installed_font_family(candidates):
    """Return the first candidate that exists on the current system."""
    try:
        from PyQt5.QtGui import QFontDatabase

        installed = {family.lower(): family for family in QFontDatabase().families()}
    except Exception:
        return None
    for family in candidates:
        if family.lower() in {"sans-serif", "monospace"}:
            continue
        actual = installed.get(family.lower())
        if actual:
            return actual
    return None


PAGE_STYLE = f"""
QWidget {{
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Segoe UI", sans-serif;
}}
QWidget#trainingPage, QWidget#reportsPage, QScrollArea#settingsPage {{
    background: {COLORS['canvas']};
}}
QLabel#pageEyebrow {{
    color: {COLORS['primary']};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}}
QLabel#pageTitle {{
    color: {COLORS['ink']};
    font-size: 24px;
    font-weight: 700;
}}
QLabel#pageSubtitle, QLabel#sectionHint {{
    color: {COLORS['muted']};
    font-size: 12px;
}}
QLabel#sectionTitle {{
    color: {COLORS['ink']};
    font-size: 15px;
    font-weight: 700;
}}
QLabel#metricLabel {{
    color: {COLORS['muted']};
    font-size: 11px;
}}
QLabel#metricValue {{
    color: {COLORS['ink']};
    font-size: 17px;
    font-weight: 700;
}}
QTextEdit#feedbackLog {{
    background: #F8FAFD;
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    color: {COLORS['text']};
    padding: 6px;
    selection-background-color: {COLORS['primary_soft']};
}}
QProgressBar {{
    min-height: 8px;
    max-height: 8px;
    border: none;
    border-radius: 4px;
    background: #E9EEF5;
    color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background: {COLORS['primary']};
}}
QCheckBox {{
    color: {COLORS['text']};
    spacing: 8px;
}}
"""


def make_ui_font(point_size: int = 10, weight: int = -1):
    """Create a UI font that prefers Chinese-capable families.

    Some Qt/PyQt5 deployments pick ``Segoe UI`` or a symbol font for painter
    overlays, which can make Chinese text or warning icons render as garbled
    boxes.  Keeping Chinese-capable families first gives labels and QPainter
    text a stable fallback chain across Windows and Linux boards.
    """
    from PyQt5.QtGui import QFont

    font = QFont()
    primary = _installed_font_family(UI_FONT_FAMILIES)
    if hasattr(font, "setFamilies"):
        families = ([primary] if primary else []) + [
            family for family in UI_FONT_FAMILIES if family != primary
        ]
        font.setFamilies(families)
    else:
        font.setFamily(primary or UI_FONT_FAMILIES[0])
    font.setPointSize(point_size)
    if weight >= 0:
        font.setWeight(weight)
    return font


def make_mono_font(point_size: int = 9):
    """Create a monospace-ish font with Chinese fallback for debug overlays."""
    from PyQt5.QtGui import QFont

    font = QFont()
    primary = _installed_font_family(MONO_FONT_FAMILIES)
    if hasattr(font, "setFamilies"):
        families = ([primary] if primary else []) + [
            family for family in MONO_FONT_FAMILIES if family != primary
        ]
        font.setFamilies(families)
    else:
        font.setFamily(primary or MONO_FONT_FAMILIES[0])
    font.setPointSize(point_size)
    return font


def apply_app_font(app: Optional[object] = None, point_size: int = 10) -> None:
    """Apply the project-wide Chinese-safe UI font to the QApplication."""
    from PyQt5.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None:
        return
    app.setFont(make_ui_font(point_size))


def state_badge_style(state_name: str) -> str:
    palettes = {
        "TRAINING": (COLORS["success"], COLORS["success_soft"]),
        "RESTING": (COLORS["warning"], COLORS["warning_soft"]),
        "PAUSED": (COLORS["warning"], COLORS["warning_soft"]),
        "STARTING": (COLORS["primary"], COLORS["primary_soft"]),
        "STOPPING": (COLORS["warning"], COLORS["warning_soft"]),
        "FINISHED": (COLORS["primary"], COLORS["primary_soft"]),
        "IDLE": (COLORS["muted"], "#EEF2F6"),
    }
    foreground, background = palettes.get(state_name, palettes["IDLE"])
    return (
        f"color:{foreground}; background:{background}; border-radius:10px; "
        "padding:4px 12px; font-size:12px; font-weight:700;"
    )


def pill_style(kind: str = "primary") -> str:
    palettes = {
        "primary": (COLORS["primary"], COLORS["primary_soft"]),
        "success": (COLORS["success"], COLORS["success_soft"]),
        "warning": (COLORS["warning"], COLORS["warning_soft"]),
        "neutral": (COLORS["muted"], "#EEF2F6"),
    }
    foreground, background = palettes[kind]
    return (
        f"color:{foreground}; background:{background}; border-radius:9px; "
        "padding:3px 10px; font-size:11px; font-weight:600;"
    )
