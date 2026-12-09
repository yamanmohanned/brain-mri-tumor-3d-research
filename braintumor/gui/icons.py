"""Vector icon set (24x24 stroke icons drawn from inline SVG; no image files, no extra dependency).

``icon(name, color)`` returns a crisp, DPI-aware QIcon; ``pixmap`` returns the QPixmap. Colours are applied at render time so the
same glyph serves light and dark themes.
"""
from __future__ import annotations

from functools import lru_cache

from PyQt6.QtCore import QByteArray, QRectF, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QIcon, QImage, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

# Each value is the inner SVG markup. "currentColor" is replaced by the requested colour.
_P = {
    "dashboard": '<rect x="3" y="3" width="7.5" height="9" rx="1.8"/><rect x="13.5" y="3" width="7.5" height="5" rx="1.8"/>'
                 '<rect x="13.5" y="12" width="7.5" height="9" rx="1.8"/><rect x="3" y="16" width="7.5" height="5" rx="1.8"/>',
    "upload": '<path d="M12 16V4"/><path d="M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
    "analysis": '<circle cx="12" cy="12" r="7.5"/><path d="M12 2.5v4M12 17.5v4M2.5 12h4M17.5 12h4"/><circle cx="12" cy="12" r="1.2" fill="currentColor"/>',
    "cube": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
    "results": '<path d="M5 20V11M12 20V4M19 20v-6"/><path d="M3 20.5h18"/>',
    "export": '<path d="M12 4v12"/><path d="M7 11.5l5 5 5-5"/><path d="M4 20h16"/>',
    "guide": '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H19v15H6.5A2.5 2.5 0 0 0 4 20.5V5.5z"/><path d="M4 20.5A2.5 2.5 0 0 0 6.5 23H19v-5"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
    "moon": '<path d="M20 14.6A8.2 8.2 0 0 1 9.4 4 8.2 8.2 0 1 0 20 14.6z"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "check-circle": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.8 2.8L16.2 9.5"/>',
    "alert": '<path d="M12 3.5L2.5 20h19L12 3.5z"/><path d="M12 10v4.5"/><path d="M12 17.4v.2"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "x-circle": '<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5z"/><path d="M14 3v5h5"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z"/>',
    "folder-open": '<path d="M3 8V6a2 2 0 0 1 2-2h4l2 2h7a2 2 0 0 1 2 2v1"/><path d="M3.5 19.5l2.2-8.2A1.5 1.5 0 0 1 7.2 10H21l-2.4 8.8a1.5 1.5 0 0 1-1.4 1.2H5a1.5 1.5 0 0 1-1.5-.5z"/>',
    "brain": '<path d="M9.5 4A3 3 0 0 0 6.6 6.4 3.2 3.2 0 0 0 4.5 12a3.2 3.2 0 0 0 2 5.6A3 3 0 0 0 9.5 20 2.5 2.5 0 0 0 12 17.5v-11A2.5 2.5 0 0 0 9.5 4z"/>'
             '<path d="M14.5 4a3 3 0 0 1 2.9 2.4A3.2 3.2 0 0 1 19.5 12a3.2 3.2 0 0 1-2 5.6 3 3 0 0 1-3 2.4 2.5 2.5 0 0 1-2.5-2.5v-11A2.5 2.5 0 0 1 14.5 4z"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx=".6"/><path d="M9 2.5v3M15 2.5v3M9 18.5v3M15 18.5v3M2.5 9h3M2.5 15h3M18.5 9h3M18.5 15h3"/>',
    "play": '<path d="M7 4.5l12 7.5-12 7.5V4.5z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "zoom-in": '<circle cx="11" cy="11" r="6.5"/><path d="M20.5 20.5l-4.9-4.9M11 8v6M8 11h6"/>',
    "zoom-out": '<circle cx="11" cy="11" r="6.5"/><path d="M20.5 20.5l-4.9-4.9M8 11h6"/>',
    "pan": '<path d="M12 3v18M3 12h18"/><path d="M9.5 5.5L12 3l2.5 2.5M9.5 18.5L12 21l2.5-2.5M5.5 9.5L3 12l2.5 2.5M18.5 9.5L21 12l-2.5 2.5"/>',
    "contrast": '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor"/>',
    "ruler": '<path d="M3 15.5L15.5 3 21 8.5 8.5 21 3 15.5z"/><path d="M7 11.5l2 2M10 8.5l2 2M13 5.5l2 2"/>',
    "reset": '<path d="M4 4.5v5h5"/><path d="M5.4 14a7.5 7.5 0 1 0 1.5-7.6L4 9.5"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 12.5l9 5 9-5M3 17l9 5 9-5"/>',
    "eye": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="3"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><path d="M12 7.6v.2"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.4 9.4a2.7 2.7 0 1 1 3.7 2.5c-.8.4-1.1.9-1.1 1.7"/><path d="M12 17v.2"/>',
    "maximize": '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
    "layout-grid": '<rect x="3" y="4.5" width="18" height="15" rx="2"/><path d="M9 4.5v15M15 4.5v15"/>',
    "layout-focus": '<rect x="3" y="4.5" width="18" height="15" rx="2"/><path d="M14.5 4.5v15M14.5 12h6.5"/>',
    "droplet": '<path d="M12 3.5C8.3 8 6.2 11 6.2 14.2a5.8 5.8 0 0 0 11.6 0C17.8 11 15.7 8 12 3.5z"/>',
    "crosshair": '<path d="M12 3v6M12 15v6M3 12h6M15 12h6"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/>',
    "lock": '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="1.8"/><path d="M21 16l-5-5-8 8"/>',
    "pulse": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "chevron-right": '<path d="M9 5l7 7-7 7"/>',
    "chevron-down": '<path d="M5 9l7 7 7-7"/>',
    "chevron-up": '<path d="M5 15l7-7 7 7"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "minus": '<path d="M5 12h14"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.2 8-8 9.5C7.2 20 4 16.5 4 12V6l8-3z"/><path d="M9 12l2.2 2.2L15.5 10"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5.2l3.2 2"/>',
    "hash": '<path d="M5 9h15M4 15h15M10 3.5L8 20.5M16 3.5L14 20.5"/>',
    "copy": '<rect x="8.5" y="8.5" width="12" height="12" rx="2"/><path d="M15.5 8.5V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v7.5a2 2 0 0 0 2 2h2.5"/>',
    "external": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4"/>',
    "box": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M4 7.5L12 12l8-4.5"/>',
    "sliders": '<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>',
}

NAMES = tuple(_P)


def svg_markup(name: str, color: str, stroke: float = 1.8) -> str:
    inner = _P[name].replace("currentColor", color)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>')


def _dpr() -> float:
    scr = QGuiApplication.primaryScreen()
    return float(scr.devicePixelRatio()) if scr is not None else 1.0


def _render_image(name: str, color: str, side: int, stroke: float) -> QImage:
    img = QImage(side, side, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(svg_markup(name, color, stroke).encode("utf-8"))).render(p, QRectF(0, 0, side, side))
    p.end()
    return img


@lru_cache(maxsize=1024)
def _render(name: str, color: str, size: int, stroke: float, dpr: float) -> QPixmap:
    pm = QPixmap.fromImage(_render_image(name, color, max(1, int(round(size * dpr))), stroke))
    pm.setDevicePixelRatio(dpr)
    return pm


def pixmap(name: str, color: str | QColor = "#000000", size: int = 18, stroke: float = 1.8) -> QPixmap:
    c = color.name() if isinstance(color, QColor) else str(color)
    return _render(name, c, int(size), float(stroke), _dpr())


def icon(name: str, color: str | QColor = "#000000", size: int = 18, stroke: float = 1.8, disabled_color: str | None = None) -> QIcon:
    ic = QIcon()
    ic.addPixmap(pixmap(name, color, size, stroke), QIcon.Mode.Normal)
    if disabled_color:
        ic.addPixmap(pixmap(name, disabled_color, size, stroke), QIcon.Mode.Disabled)
    return ic


def png_asset(name: str, color: str, size: int, path, stroke: float = 2.0) -> str:
    """Write an icon to a PNG file (QSS ``url()`` cannot take SVG markup) and return the path with forward slashes."""
    _render_image(name, color, int(size), stroke).save(str(path), "PNG")      # QImage only: works before a QGuiApplication exists
    return str(path).replace("\\", "/")


def app_icon() -> QIcon:
    """Application icon: teal rounded tile with a white brain glyph."""
    ic = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        img = QImage(s, s, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
              f'<stop offset="0" stop-color="#17a2a6"/><stop offset="1" stop-color="#0b5f7a"/></linearGradient></defs>'
              f'<rect x="1" y="1" width="22" height="22" rx="6" fill="url(#g)"/>'
              f'<g transform="translate(4.2 4.2) scale(0.65)" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_P["brain"]}</g></svg>')
        QSvgRenderer(QByteArray(bg.encode("utf-8"))).render(p, QRectF(0, 0, s, s))
        p.end()
        ic.addPixmap(QPixmap.fromImage(img))
    return ic
