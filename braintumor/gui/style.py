"""Visual theme: design tokens for a light and a dark palette, the Qt style sheet built from them, and small HTML helpers.

Every colour in the application comes from a :class:`Palette`; widgets that paint themselves (slice views, charts) or that build rich text
read ``pal()`` and re-read it when ``THEME.changed`` fires.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from ..viz import REGION_COLORS
from . import icons

FONT_STACK = '"Segoe UI Variable Text", "Segoe UI", "Helvetica Neue", Arial, sans-serif'
MONO_STACK = '"Cascadia Mono", Consolas, "Courier New", monospace'


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb)


REGION_HEX = {k: _hex(v) for k, v in REGION_COLORS.items()}          # WT / TC / ET - identical to the 2D overlay and the 3D meshes
REGION_NAMES_SHORT = {"WT": "Whole tumour", "TC": "Tumour core", "ET": "Enhancing"}


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    surface: str
    surface_alt: str
    hover: str
    border: str
    border_strong: str
    text: str
    muted: str
    faint: str
    primary: str
    primary_hover: str
    primary_soft: str
    on_primary: str
    link: str
    sidebar: str
    sidebar_hover: str
    sidebar_active: str
    sidebar_text: str
    sidebar_muted: str
    danger: str
    danger_bg: str
    danger_border: str
    warning: str
    warning_bg: str
    warning_border: str
    success: str
    success_bg: str
    success_border: str
    info: str
    info_bg: str
    info_border: str
    tooltip_bg: str
    tooltip_text: str
    viewer: str
    viewer_edge: str
    scroll: str
    scroll_hover: str
    scene_top: str
    scene_bottom: str


LIGHT = Palette(
    name="light", bg="#f2f5f9", surface="#ffffff", surface_alt="#f0f4f8", hover="#e7edf3", border="#e1e7ee", border_strong="#cdd6e0",
    text="#17212b", muted="#5b6a79", faint="#93a0ad", primary="#0e8a90", primary_hover="#0b7479", primary_soft="#e0f2f3", on_primary="#ffffff",
    link="#0b6f74", sidebar="#0c2236", sidebar_hover="#143049", sidebar_active="#18405c", sidebar_text="#c3d2e0", sidebar_muted="#7f95a9",
    danger="#c62f2f", danger_bg="#fdeded", danger_border="#f3c3c3", warning="#9a5b00", warning_bg="#fff4d9", warning_border="#f1d78e",
    success="#18794e", success_bg="#e1f5ea", success_border="#a9dcc0", info="#1b69a3", info_bg="#e4f0fa", info_border="#b4d4ee",
    tooltip_bg="#12263a", tooltip_text="#ffffff", viewer="#06090d", viewer_edge="#1b2733", scroll="#c9d3dd", scroll_hover="#aab8c6",
    scene_top="#1c2b3d", scene_bottom="#070d14",
)

DARK = Palette(
    name="dark", bg="#0d151d", surface="#152230", surface_alt="#1a2a3a", hover="#213446", border="#263748", border_strong="#34495d",
    text="#e7eef5", muted="#9db0c1", faint="#6a7f92", primary="#2eb8bd", primary_hover="#52cdd1", primary_soft="#11363c", on_primary="#04181a",
    link="#52cdd1", sidebar="#09111a", sidebar_hover="#122030", sidebar_active="#17384a", sidebar_text="#b5c6d6", sidebar_muted="#6f8599",
    danger="#ff8078", danger_bg="#3a1f22", danger_border="#6b3337", warning="#e8b84a", warning_bg="#3a2f14", warning_border="#6b5a24",
    success="#5bd48a", success_bg="#123223", success_border="#2c6a47", info="#7cc0ff", info_bg="#10283f", info_border="#2a5b86",
    tooltip_bg="#e7eef5", tooltip_text="#0d151d", viewer="#05080c", viewer_edge="#1b2733", scroll="#2d4155", scroll_hover="#3d566e",
    scene_top="#1c2b3d", scene_bottom="#070d14",
)

PALETTES = {"light": LIGHT, "dark": DARK}


class ThemeManager(QObject):
    """Holds the active palette; widgets listen to ``changed``."""

    changed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._name = "light"

    @property
    def name(self) -> str:
        return self._name

    @property
    def palette(self) -> Palette:
        return PALETTES[self._name]

    def set(self, name: str) -> None:
        if name not in PALETTES:
            raise ValueError(f"unknown theme {name!r}")
        if name != self._name:
            self._name = name
            self.changed.emit(name)

    def toggle(self) -> str:
        self.set("dark" if self._name == "light" else "light")
        return self._name


THEME = ThemeManager()


def pal() -> Palette:
    return THEME.palette


# ----------------------------------------------------------------------------- evidence / tone helpers

TONES = ("neutral", "primary", "success", "warning", "danger", "info")


def tone_colors(tone: str, p: Palette | None = None) -> tuple[str, str, str]:
    """(foreground, background, border) of a semantic tone."""
    p = p or pal()
    return {
        "success": (p.success, p.success_bg, p.success_border), "warning": (p.warning, p.warning_bg, p.warning_border),
        "danger": (p.danger, p.danger_bg, p.danger_border), "info": (p.info, p.info_bg, p.info_border),
        "primary": (p.link, p.primary_soft, p.primary), "neutral": (p.muted, p.surface_alt, p.border),
    }[tone if tone in TONES else "neutral"]


EVIDENCE_TONES = {
    "Not validated": "danger",
    "Experimental / preliminary": "warning",
    "Validated on an internal held-out dataset": "success",
    "Independently evaluated on external data": "success",
}


def evidence_tone(level: str) -> str:
    return EVIDENCE_TONES.get(level, "neutral")


def evidence_style(level: str) -> str:
    """Inline CSS for a pill inside rich text (QLabel / QTextBrowser)."""
    fg, bg, bd = tone_colors(evidence_tone(level))
    return f"background:{bg};color:{fg};border:1px solid {bd};padding:2px 10px;font-weight:600;"


def rich(text: str, tone: str = "muted", bold: bool = False) -> str:
    """Colour a fragment of rich text from the active palette (rich text cannot use the style sheet)."""
    p = pal()
    col = {"muted": p.muted, "faint": p.faint, "text": p.text, "link": p.link, **{t: tone_colors(t, p)[0] for t in TONES}}.get(tone, p.muted)
    return f"<span style='color:{col};{'font-weight:600;' if bold else ''}'>{text}</span>"


def mono(text: str) -> str:
    p = pal()
    return f"<span style='font-family:{MONO_STACK};background:{p.surface_alt};color:{p.text};'>&nbsp;{text}&nbsp;</span>"


def doc_css() -> str:
    """Default style sheet for QTextBrowser documents (supports the small subset of CSS Qt rich text understands)."""
    p = pal()
    return (f"body {{ color:{p.text}; font-family:{FONT_STACK}; }} h1 {{ color:{p.text}; font-size:20pt; font-weight:700; }} "
            f"h2 {{ color:{p.link}; font-size:13pt; font-weight:700; margin-top:18px; }} h3 {{ color:{p.text}; font-size:11pt; }} "
            f"a {{ color:{p.link}; }} small {{ color:{p.muted}; }} th {{ background:{p.surface_alt}; color:{p.muted}; }} "
            f"td, th {{ padding:4px 8px; }} code {{ background:{p.surface_alt}; color:{p.text}; font-family:{MONO_STACK}; }} "
            f".warn {{ background:{p.warning_bg}; color:{p.warning}; }} .disc {{ background:{p.danger_bg}; color:{p.danger}; font-weight:600; }} "
            f".dim {{ color:{p.muted}; }}")


# ----------------------------------------------------------------------------- style sheet

_ASSET_DIR = Path(tempfile.gettempdir()) / "braintumor_ui_assets"


def _assets(p: Palette) -> dict[str, str]:
    """Raster glyphs the style sheet needs (combo/spin arrows, check marks). Written once per palette."""
    _ASSET_DIR.mkdir(parents=True, exist_ok=True)
    tag = p.name                                  # fixed names: a new launch overwrites the same few files instead of piling up new ones
    out = {}
    for key, glyph, color, size in (("chev_down", "chevron-down", p.muted, 12), ("chev_up", "chevron-up", p.muted, 12), ("check", "check", p.on_primary, 14),
                                    ("check_dark", "check", "#0b1620", 14)):
        out[key] = icons.png_asset(glyph, color, size, _ASSET_DIR / f"{key}_{tag}.png", stroke=2.6 if key.startswith("check") else 2.2)
    return out


def build_qss(theme: str | Palette = "light") -> str:
    p = PALETTES[theme] if isinstance(theme, str) else theme
    a = _assets(p)
    rg = REGION_HEX
    return f"""
* {{ font-family: {FONT_STACK}; font-size: 10pt; color: {p.text}; }}
QMainWindow, QDialog, QMessageBox, QWidget#page, QWidget#content, QWidget#scrollInner {{ background: {p.bg}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea#pageScroll > QWidget > QWidget {{ background: transparent; }}
QScrollArea#panelScroll, QScrollArea#panelScroll > QWidget > QWidget, QWidget#panelInner {{ background: transparent; border: none; }}
QToolTip {{ background: {p.tooltip_bg}; color: {p.tooltip_text}; border: 1px solid {p.border}; padding: 6px 9px; }}

/* ---- sidebar ---- */
QWidget#sidebar {{ background: {p.sidebar}; }}
QLabel#brand {{ color: #ffffff; font-size: 12.5pt; font-weight: 700; }}
QLabel#brandSub {{ color: {p.sidebar_muted}; font-size: 8pt; }}
QLabel#navGroup {{ color: {p.sidebar_muted}; font-size: 7.5pt; font-weight: 700; letter-spacing: 1px; padding: 14px 20px 4px 20px; }}
QListWidget#nav {{ background: transparent; border: none; outline: none; padding: 0 8px; }}
QListWidget#nav::item {{ color: {p.sidebar_text}; padding: 10px 12px; margin: 2px 0; border-radius: 9px; border: none; }}
QListWidget#nav::item:hover:!selected:!disabled {{ background: {p.sidebar_hover}; color: #ffffff; }}
QListWidget#nav::item:selected {{ background: {p.sidebar_active}; color: #ffffff; font-weight: 600; }}
QListWidget#nav::item:disabled {{ color: {p.sidebar_muted}; }}
QFrame#sideFoot {{ background: {p.sidebar_hover}; border-radius: 10px; }}
QFrame#sideFoot QLabel {{ color: {p.sidebar_text}; font-size: 8.5pt; background: transparent; }}
QLabel#sideFootTitle {{ color: {p.sidebar_muted}; font-size: 7.5pt; font-weight: 700; letter-spacing: 1px; }}

/* ---- top bar ---- */
QFrame#topbar {{ background: {p.surface}; border: none; border-bottom: 1px solid {p.border}; }}
QLabel#crumb {{ color: {p.muted}; font-size: 9pt; }}
QLabel#crumbNow {{ color: {p.text}; font-size: 9.5pt; font-weight: 600; }}

/* ---- typography ---- */
QLabel {{ background: transparent; }}
QLabel#h1 {{ font-size: 20pt; font-weight: 700; color: {p.text}; }}
QLabel#h2 {{ font-size: 13pt; font-weight: 650; color: {p.text}; }}
QLabel#subtitle {{ color: {p.muted}; font-size: 10pt; }}
QLabel#muted {{ color: {p.muted}; }}
QLabel#faint {{ color: {p.faint}; font-size: 9pt; }}
QLabel#cardTitle {{ color: {p.muted}; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }}
QLabel#kpiLabel {{ color: {p.muted}; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }}
QLabel#kpiValue {{ font-size: 22pt; font-weight: 700; color: {p.text}; }}
QLabel#kpiUnit {{ color: {p.muted}; font-size: 9.5pt; }}
QLabel#kpiSub {{ color: {p.faint}; font-size: 8.5pt; }}
QLabel#mono {{ font-family: {MONO_STACK}; font-size: 9pt; color: {p.muted}; }}

/* ---- cards, chips, banners ---- */
QFrame#card {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; }}
QFrame#card[flat="true"] {{ background: transparent; border: none; }}
QFrame#kpi {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; }}
QFrame#kpiBar {{ border: none; border-radius: 2px; background: {p.border_strong}; }}
QFrame#hline {{ background: {p.border}; border: none; max-height: 1px; min-height: 1px; }}
QFrame#panel {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; }}
QLabel#chip {{ border-radius: 10px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600; background: {p.surface_alt}; color: {p.muted}; border: 1px solid {p.border}; }}
QLabel#chip[tone="primary"] {{ background: {p.primary_soft}; color: {p.link}; border-color: {p.primary}; }}
QLabel#chip[tone="success"] {{ background: {p.success_bg}; color: {p.success}; border-color: {p.success_border}; }}
QLabel#chip[tone="warning"] {{ background: {p.warning_bg}; color: {p.warning}; border-color: {p.warning_border}; }}
QLabel#chip[tone="danger"] {{ background: {p.danger_bg}; color: {p.danger}; border-color: {p.danger_border}; }}
QLabel#chip[tone="info"] {{ background: {p.info_bg}; color: {p.info}; border-color: {p.info_border}; }}
QFrame#infobar {{ border-radius: 10px; background: {p.surface_alt}; border: 1px solid {p.border}; }}
QFrame#infobar QLabel {{ background: transparent; font-size: 9pt; color: {p.muted}; }}
QFrame#infobar[tone="danger"] {{ background: {p.danger_bg}; border-color: {p.danger_border}; }}
QFrame#infobar[tone="danger"] QLabel {{ color: {p.danger}; }}
QFrame#infobar[tone="warning"] {{ background: {p.warning_bg}; border-color: {p.warning_border}; }}
QFrame#infobar[tone="warning"] QLabel {{ color: {p.warning}; }}
QFrame#infobar[tone="success"] {{ background: {p.success_bg}; border-color: {p.success_border}; }}
QFrame#infobar[tone="success"] QLabel {{ color: {p.success}; }}
QFrame#infobar[tone="info"] {{ background: {p.info_bg}; border-color: {p.info_border}; }}
QFrame#infobar[tone="info"] QLabel {{ color: {p.info}; }}
QFrame#drop {{ background: {p.surface}; border: 1.5px dashed {p.border_strong}; border-radius: 12px; }}
QFrame#drop[state="ready"] {{ border: 1.5px solid {p.success_border}; background: {p.surface}; }}
QFrame#drop[state="hover"] {{ border: 1.5px dashed {p.primary}; background: {p.primary_soft}; }}
QFrame#drop[state="error"] {{ border: 1.5px solid {p.danger_border}; }}
QFrame#empty {{ background: transparent; border: none; }}

/* ---- buttons ---- */
QPushButton {{ background: {p.surface}; border: 1px solid {p.border_strong}; border-radius: 8px; padding: 7px 16px; font-weight: 500; }}
QPushButton:hover {{ border-color: {p.primary}; background: {p.hover}; }}
QPushButton:pressed {{ background: {p.surface_alt}; }}
QPushButton:focus {{ border-color: {p.primary}; }}
QPushButton:disabled {{ color: {p.faint}; background: {p.surface_alt}; border-color: {p.border}; }}
QPushButton#primary {{ background: {p.primary}; color: {p.on_primary}; border: 1px solid {p.primary}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {p.primary_hover}; border-color: {p.primary_hover}; }}
QPushButton#primary:disabled {{ background: {p.surface_alt}; color: {p.faint}; border-color: {p.border}; }}
QPushButton#ghost {{ background: transparent; border: 1px solid transparent; color: {p.link}; }}
QPushButton#ghost:hover {{ background: {p.primary_soft}; border-color: transparent; }}
QPushButton#danger {{ color: {p.danger}; border-color: {p.danger_border}; background: {p.surface}; }}
QPushButton#danger:hover {{ background: {p.danger_bg}; border-color: {p.danger}; }}
QPushButton#danger:disabled {{ color: {p.faint}; border-color: {p.border}; background: {p.surface_alt}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 6px; }}
QToolButton:hover {{ background: {p.hover}; }}
QToolButton:checked {{ background: {p.primary_soft}; border-color: {p.primary}; }}
QToolButton:disabled {{ background: transparent; }}
QToolButton#themeToggle {{ border: 1px solid {p.border}; background: {p.surface_alt}; border-radius: 10px; padding: 7px; }}
QToolButton#themeToggle:hover {{ border-color: {p.primary}; }}
QFrame#toolbar {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 10px; }}
QFrame#toolbar QLabel#muted {{ font-size: 9pt; }}
QFrame#vsep {{ background: {p.border}; border: none; max-width: 1px; min-width: 1px; }}

/* ---- inputs ---- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {p.surface}; border: 1px solid {p.border_strong}; border-radius: 8px; padding: 6px 10px;
    selection-background-color: {p.primary}; selection-color: {p.on_primary}; min-height: 20px; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {p.faint}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {p.primary}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ background: {p.surface_alt}; color: {p.faint}; }}
QLineEdit[flat="true"] {{ border: none; background: transparent; padding: 2px 0; color: {p.muted}; font-size: 9pt; }}
QComboBox::drop-down {{ border: none; width: 26px; subcontrol-origin: padding; subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url({a['chev_down']}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {p.surface}; border: 1px solid {p.border_strong}; border-radius: 8px; padding: 4px; outline: none;
    selection-background-color: {p.primary_soft}; selection-color: {p.text}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{ width: 20px; border: none; background: transparent; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({a['chev_up']}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({a['chev_down']}); width: 10px; height: 10px; }}

QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1.5px solid {p.border_strong}; border-radius: 5px; background: {p.surface}; }}
QCheckBox::indicator:hover {{ border-color: {p.primary}; }}
QCheckBox::indicator:checked {{ background: {p.primary}; border-color: {p.primary}; image: url({a['check']}); }}
QCheckBox::indicator:disabled {{ background: {p.surface_alt}; border-color: {p.border}; }}
QCheckBox:disabled {{ color: {p.faint}; }}
QCheckBox[region="WT"]::indicator:checked {{ background: {rg['WT']}; border-color: {rg['WT']}; image: url({a['check_dark']}); }}
QCheckBox[region="TC"]::indicator:checked {{ background: {rg['TC']}; border-color: {rg['TC']}; image: url({a['check_dark']}); }}
QCheckBox[region="ET"]::indicator:checked {{ background: {rg['ET']}; border-color: {rg['ET']}; image: url({a['check_dark']}); }}
QCheckBox[region="WT"]::indicator:unchecked {{ border-color: {rg['WT']}; }}
QCheckBox[region="TC"]::indicator:unchecked {{ border-color: {rg['TC']}; }}
QCheckBox[region="ET"]::indicator:unchecked {{ border-color: {rg['ET']}; }}

QGroupBox {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; margin-top: 12px; padding: 16px 12px 10px 12px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 14px; padding: 0 6px; color: {p.muted}; font-size: 8.5pt; letter-spacing: 1px; }}

QSlider::groove:horizontal {{ height: 4px; background: {p.border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p.primary}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p.surface}; border: 2px solid {p.primary}; width: 12px; height: 12px; margin: -7px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover {{ background: {p.primary}; }}
QSlider:disabled {{ opacity: 0.4; }}
QProgressBar {{ border: none; border-radius: 5px; background: {p.surface_alt}; text-align: center; min-height: 10px; max-height: 10px; color: {p.muted}; font-size: 7pt; }}
QProgressBar::chunk {{ border-radius: 5px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p.primary}, stop:1 {p.primary_hover}); }}

/* ---- tabs ---- */
QTabWidget::pane {{ border: none; border-top: 1px solid {p.border}; top: -1px; background: transparent; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {p.muted}; padding: 9px 16px; margin-right: 4px; border: none; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {p.text}; }}
QTabBar::tab:selected {{ color: {p.link}; border-bottom: 2px solid {p.primary}; }}

/* ---- data views ---- */
QTableWidget, QTableView, QListWidget#issues, QListWidget#plain {{ background: {p.surface}; alternate-background-color: {p.surface_alt}; border: 1px solid {p.border}; border-radius: 10px;
    gridline-color: {p.border}; selection-background-color: {p.primary_soft}; selection-color: {p.text}; outline: none; }}
QTableWidget::item {{ padding: 4px 8px; border: none; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {p.surface_alt}; color: {p.muted}; border: none; border-bottom: 1px solid {p.border}; padding: 8px 10px; font-weight: 700; font-size: 8.5pt; }}
QHeaderView::section:vertical {{ border-bottom: 1px solid {p.border}; border-right: 1px solid {p.border}; font-weight: 600; font-size: 9pt; color: {p.text}; background: {p.surface}; }}
QTableCornerButton::section {{ background: {p.surface_alt}; border: none; }}
QListWidget#issues::item {{ padding: 6px 8px; border-bottom: 1px solid {p.border}; }}
QTextBrowser {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; padding: 10px; selection-background-color: {p.primary}; selection-color: {p.on_primary}; }}

QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p.scroll}; border-radius: 4px; min-height: 36px; margin: 0 2px; }}
QScrollBar::handle:vertical:hover {{ background: {p.scroll_hover}; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p.scroll}; border-radius: 4px; min-width: 36px; margin: 2px 0; }}
QScrollBar::handle:horizontal:hover {{ background: {p.scroll_hover}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; background: none; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: transparent; }}
QMenu {{ background: {p.surface}; border: 1px solid {p.border_strong}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 7px 22px 7px 14px; border-radius: 6px; }}
QMenu::item:selected {{ background: {p.primary_soft}; color: {p.text}; }}
QStatusBar {{ background: {p.surface}; border-top: 1px solid {p.border}; color: {p.muted}; font-size: 9pt; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {p.muted}; font-size: 9pt; }}
QMessageBox QLabel {{ color: {p.text}; }}
QMessageBox QPushButton {{ min-width: 84px; }}
"""


def __getattr__(name: str):           # `from .style import QSS` -> light style sheet, built lazily (needs only QImage, but keeps import side-effect free)
    if name == "QSS":
        return build_qss("light")
    raise AttributeError(name)
