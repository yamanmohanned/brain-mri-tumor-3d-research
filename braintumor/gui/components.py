"""Reusable, theme-aware UI building blocks shared by every page."""
from __future__ import annotations

import os

from PyQt6.QtCore import QObject, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPainterPath
from PyQt6.QtWidgets import (QAbstractButton, QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QStyledItemDelegate,
                             QToolButton, QVBoxLayout, QWidget)

from . import icons
from .style import REGION_HEX, THEME, pal


# ----------------------------------------------------------------------------- helpers

def role_color(role: str, p=None) -> str:
    p = p or pal()
    if role.startswith("#"):
        return role
    return {"text": p.text, "muted": p.muted, "faint": p.faint, "primary": p.primary, "link": p.link, "on_primary": p.on_primary, "danger": p.danger,
            "success": p.success, "warning": p.warning, "info": p.info, "sidebar": p.sidebar_text, "sidebar_muted": p.sidebar_muted,
            "white": "#ffffff"}.get(role, p.text)


def repolish(w: QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def set_prop(w: QWidget, name: str, value) -> None:
    """Set a dynamic property that the style sheet selects on, and re-apply the style only if it changed."""
    if w.property(name) != value:
        w.setProperty(name, value)
        repolish(w)


class IconBinder(QObject):
    """Keeps an icon coloured from the active palette (re-applied when the theme changes). Lives and dies with its target widget."""

    def __init__(self, target, name: str, role: str = "muted", size: int = 18, kind: str = "icon", stroke: float = 1.8, on_role: str | None = None):
        super().__init__(target)
        self.target, self.name, self.role, self.size, self.kind, self.stroke, self.on_role = target, name, role, size, kind, stroke, on_role
        THEME.changed.connect(self.apply)
        self.apply()

    def apply(self, *_):
        p = pal()
        col = role_color(self.role, p)
        if self.kind == "pixmap":
            self.target.setPixmap(icons.pixmap(self.name, col, self.size, self.stroke))
            return
        ic = QIcon()
        ic.addPixmap(icons.pixmap(self.name, col, self.size, self.stroke), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(icons.pixmap(self.name, p.faint, self.size, self.stroke), QIcon.Mode.Disabled, QIcon.State.Off)
        if self.on_role:
            on = icons.pixmap(self.name, role_color(self.on_role, p), self.size, self.stroke)
            ic.addPixmap(on, QIcon.Mode.Normal, QIcon.State.On)
            ic.addPixmap(on, QIcon.Mode.Active, QIcon.State.On)
        self.target.setIcon(ic)


def bind_icon(button: QAbstractButton, name: str, role: str = "muted", size: int = 18, on_role: str | None = None, stroke: float = 1.8) -> QAbstractButton:
    button.setIconSize(QSize(size, size))
    IconBinder(button, name, role, size, "icon", stroke, on_role)
    return button


def icon_label(name: str, role: str = "muted", size: int = 18, stroke: float = 1.8) -> QLabel:
    lab = QLabel()
    lab.setFixedSize(size + 2, size + 2)
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    IconBinder(lab, name, role, size, "pixmap", stroke)
    return lab


def tool_button(icon_name: str, tip: str, checkable: bool = False, size: int = 18, text: str = "") -> QToolButton:
    b = QToolButton()
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if text:
        b.setText(text)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    bind_icon(b, icon_name, "muted", size, on_role="link" if checkable else None)
    return b


def push_button(text: str, icon_name: str | None = None, variant: str = "", tip: str = "") -> QPushButton:
    b = QPushButton(text)
    if variant:
        b.setObjectName(variant)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon_name:
        bind_icon(b, icon_name, "on_primary" if variant == "primary" else "danger" if variant == "danger" else "link" if variant == "ghost" else "muted", 16)
    return b


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("hline")
    f.setFrameShape(QFrame.Shape.NoFrame)
    f.setFixedHeight(1)
    return f


def vsep() -> QFrame:
    f = QFrame()
    f.setObjectName("vsep")
    f.setFixedWidth(1)
    f.setMinimumHeight(20)
    return f


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def make_scroll(inner: QWidget) -> QScrollArea:
    """Wrap a page body so that it scrolls (instead of squashing) in a small window."""
    inner.setObjectName("scrollInner")
    sa = QScrollArea()
    sa.setObjectName("pageScroll")
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.Shape.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sa.setWidget(inner)
    return sa


def panel_scroll(inner: QWidget) -> QScrollArea:
    """Vertical-only scroll area for the contents of a side panel (transparent, so the panel's own surface shows through)."""
    inner.setObjectName("panelInner")
    sa = QScrollArea()
    sa.setObjectName("panelScroll")
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.Shape.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sa.setWidget(inner)
    return sa


# ----------------------------------------------------------------------------- basic widgets

class PageHeader(QWidget):
    """Title, one-line subtitle and an optional row of action widgets on the right."""

    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("h1")
        self.sub_label = QLabel(subtitle)
        self.sub_label.setObjectName("subtitle")
        self.sub_label.setWordWrap(True)
        self.sub_label.setVisible(bool(subtitle))
        col.addWidget(self.title_label)
        col.addWidget(self.sub_label)
        row.addLayout(col, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        row.addLayout(self.actions)

    def add_action(self, w: QWidget) -> None:
        self.actions.addWidget(w)


class Chip(QLabel):
    """Small status pill. ``tone``: neutral, primary, success, warning, danger, info."""

    def __init__(self, text: str = "", tone: str = "neutral"):
        super().__init__(text)
        self.setObjectName("chip")
        self.setProperty("tone", tone)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set(self, text: str, tone: str | None = None) -> None:
        self.setText(text)
        if tone is not None:
            set_prop(self, "tone", tone)


class Card(QFrame):
    """White panel with a small caps title. ``body`` is a rich-text label; ``extra`` is a layout below it for widgets."""

    def __init__(self, title: str = "", icon_name: str | None = None):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        if icon_name:
            self.header.addWidget(icon_label(icon_name, "muted", 16))
        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("cardTitle")
        self.header.addWidget(self.title_label)
        self.header.addStretch(1)
        lay.addLayout(self.header)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.body)
        self.extra = QVBoxLayout()
        self.extra.setSpacing(8)
        lay.addLayout(self.extra)
        lay.addStretch(1)

    def add_header_widget(self, w: QWidget) -> None:
        self.header.addWidget(w)


class InfoBar(QFrame):
    """Full-width message strip (``tone`` info / warning / danger / success). Exposes ``text()`` / ``setText()`` like a label."""

    def __init__(self, text: str = "", tone: str = "info", icon_name: str | None = None):
        super().__init__()
        self.setObjectName("infobar")
        self.setProperty("tone", tone)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 9, 14, 9)
        row.setSpacing(10)
        self._explicit_icon = icon_name
        self.icon = icon_label(icon_name or self._default_icon(tone), self._role(tone), 18)
        self._binder = self.icon.findChild(IconBinder)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.label, 1)

    def text(self) -> str:
        return self.label.text()

    def setText(self, t: str) -> None:
        self.label.setText(t)

    @staticmethod
    def _default_icon(tone: str) -> str:
        return {"danger": "alert", "warning": "alert", "success": "check-circle", "info": "info"}.get(tone, "info")

    @staticmethod
    def _role(tone: str) -> str:
        return tone if tone in ("danger", "warning", "success", "info") else "muted"

    def set_tone(self, tone: str) -> None:
        set_prop(self, "tone", tone)
        self._binder.name, self._binder.role = self._explicit_icon or self._default_icon(tone), self._role(tone)
        self._binder.apply()


class KpiTile(QFrame):
    """A number worth looking at: caps label, big value, unit and a one-line note. ``accent`` is a hex colour for the left bar."""

    def __init__(self, label: str, accent: str | None = None):
        super().__init__()
        self.setObjectName("kpi")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 12, 16, 12)
        row.setSpacing(12)
        self.bar = QFrame()
        self.bar.setObjectName("kpiBar")
        self.bar.setFixedWidth(4)
        if accent:
            self.bar.setStyleSheet(f"background:{accent};")
        row.addWidget(self.bar)
        col = QVBoxLayout()
        col.setSpacing(1)
        self.label = QLabel(label.upper())
        self.label.setObjectName("kpiLabel")
        vrow = QHBoxLayout()
        vrow.setSpacing(6)
        self.value = QLabel("-")
        self.value.setObjectName("kpiValue")
        self.unit = QLabel("")
        self.unit.setObjectName("kpiUnit")
        self.unit.setAlignment(Qt.AlignmentFlag.AlignBottom)
        vrow.addWidget(self.value, 0, Qt.AlignmentFlag.AlignBaseline)
        vrow.addWidget(self.unit, 0, Qt.AlignmentFlag.AlignBaseline)
        vrow.addStretch(1)
        self.sub = QLabel("")
        self.sub.setObjectName("kpiSub")
        col.addWidget(self.label)
        col.addLayout(vrow)
        col.addWidget(self.sub)
        row.addLayout(col, 1)

    def set(self, value: str, unit: str = "", sub: str = "", compact: bool = False) -> None:
        """``compact`` shrinks the value to a word-sized line (names, status text) instead of a big number."""
        self.value.setStyleSheet("font-size: 13pt;" if compact else "")
        self.value.setText(str(value))
        self.unit.setText(unit)
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))


class EmptyState(QFrame):
    """Friendly placeholder for pages/areas that have nothing to show yet."""

    def __init__(self, icon_name: str, title: str, text: str = ""):
        super().__init__()
        self.setObjectName("empty")
        col = QVBoxLayout(self)
        col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.setSpacing(8)
        ic = icon_label(icon_name, "faint", 40, 1.4)
        ic.setFixedSize(52, 52)
        col.addWidget(ic, 0, Qt.AlignmentFlag.AlignHCenter)
        t = QLabel(title)
        t.setObjectName("h2")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addWidget(t)
        self.text_label = QLabel(text)
        self.text_label.setObjectName("muted")
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text_label.setWordWrap(True)
        self.text_label.setMaximumWidth(460)
        col.addWidget(self.text_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.button_row = QHBoxLayout()
        self.button_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addLayout(self.button_row)

    def add_button(self, b: QPushButton) -> None:
        self.button_row.addWidget(b)


class RegionToggle(QCheckBox):
    """Check box whose tick is drawn in the region's overlay colour (WT green, TC red, ET yellow)."""

    def __init__(self, region: str, text: str | None = None):
        super().__init__(text or region)
        self.region = region
        self.setProperty("region", region)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


# ----------------------------------------------------------------------------- upload drop zone

class ModalityDrop(QFrame):
    """One MRI input slot: icon, name, what it shows, the chosen path and a status. Accepts a dropped file (``kind='file'``) or folder (``kind='dir'``)."""

    changed = pyqtSignal()
    browse = pyqtSignal()
    dropped = pyqtSignal(str)

    def __init__(self, title: str, desc: str, kind: str = "file", placeholder: str = "", required: bool = True, icon_name: str = "image"):
        super().__init__()
        self.setObjectName("drop")
        self.setProperty("state", "empty")
        self.kind = kind
        self.setAcceptDrops(True)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 12, 12, 12)
        row.setSpacing(12)
        self.icon = icon_label(icon_name, "muted", 22)
        self.icon.setFixedSize(40, 40)
        row.addWidget(self.icon)
        col = QVBoxLayout()
        col.setSpacing(1)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title = QLabel(title)
        self.title.setObjectName("h2")
        self.title.setStyleSheet("font-size: 11.5pt;")
        self.status = Chip("Required" if required else "Optional", "neutral")
        top.addWidget(self.title)
        top.addWidget(self.status)
        top.addStretch(1)
        self.desc = QLabel(desc)
        self.desc.setObjectName("faint")
        self.desc.setWordWrap(True)
        self.edit = QLineEdit()
        self.edit.setMinimumWidth(80)
        self.edit.setProperty("flat", True)
        self.edit.setPlaceholderText(placeholder or ("Drop a .nii / .nii.gz file here, or click Browse" if kind == "file" else "Drop a series folder here, or click Browse"))
        self.edit.setClearButtonEnabled(False)
        col.addLayout(top)
        col.addWidget(self.desc)
        col.addWidget(self.edit)
        row.addLayout(col, 1)
        self.btn = push_button("Browse...", "folder-open" if kind == "dir" else "folder", "")
        self.btn.clicked.connect(self.browse.emit)
        self.clear_btn = tool_button("x", "Clear this input", size=14)
        self.clear_btn.clicked.connect(lambda: self.edit.setText(""))
        row.addWidget(self.btn)
        row.addWidget(self.clear_btn)
        self.required = required
        self.edit.textChanged.connect(self._on_text)
        self._on_text(self.edit.text())

    # ---- state
    def _on_text(self, t: str) -> None:
        t = t.strip()
        self.clear_btn.setVisible(bool(t))
        self.refresh_status()
        self.changed.emit()

    def refresh_status(self, error: str | None = None) -> None:
        t = self.edit.text().strip()
        if error:
            self.status.set(error, "danger")
            set_prop(self, "state", "error")
        elif not t:
            self.status.set("Required" if self.required else "Optional", "neutral")
            set_prop(self, "state", "empty")
        elif self.kind == "file" and os.path.isfile(t):
            self.status.set(f"Ready · {human_size(os.path.getsize(t))}", "success")
            set_prop(self, "state", "ready")
        elif self.kind == "dir" and os.path.isdir(t):
            self.status.set("Folder selected", "success")
            set_prop(self, "state", "ready")
        else:
            self.status.set("Not found", "danger")
            set_prop(self, "state", "error")

    # ---- drag and drop
    def _urls(self, e) -> list[str]:
        return [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]

    def dragEnterEvent(self, e):
        urls = self._urls(e)
        ok = len(urls) == 1 and (os.path.isfile(urls[0]) if self.kind == "file" else os.path.isdir(urls[0]))
        if ok:
            e.acceptProposedAction()
            set_prop(self, "state", "hover")
        else:
            e.ignore()                                  # multi-file / folder drops fall through to the page, which sorts them by name

    def dragLeaveEvent(self, e):
        self.refresh_status()

    def dropEvent(self, e):
        urls = self._urls(e)
        if urls:
            self.edit.setText(urls[0])
            self.dropped.emit(urls[0])
            e.acceptProposedAction()
        self.refresh_status()


# ----------------------------------------------------------------------------- navigation

NAV_STATE_ROLE = int(Qt.ItemDataRole.UserRole) + 1


class NavDelegate(QStyledItemDelegate):
    """Sidebar rows: standard styled item plus a small status mark on the right (done tick / locked padlock)."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        state = index.data(NAV_STATE_ROLE)
        if state not in ("done", "locked"):
            return
        p = pal()
        r = option.rect
        size = 14
        pm = icons.pixmap("check-circle" if state == "done" else "lock", "#4cc38a" if state == "done" else p.sidebar_muted, size, 2.0)
        painter.drawPixmap(r.right() - size - 12, r.center().y() - size // 2 + 1, pm)

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        return QSize(s.width(), max(s.height(), 40))


# ----------------------------------------------------------------------------- charts (painted, no extra dependency)

class _Painted(QWidget):
    def __init__(self):
        super().__init__()
        THEME.changed.connect(self._on_theme)

    def _on_theme(self, *_):
        self.update()

    def _font(self, pt: float, bold: bool = False) -> QFont:
        f = QFont(self.font())
        f.setPointSizeF(pt)
        f.setBold(bold)
        return f


class VolumeBars(_Painted):
    """Horizontal bars for WT / TC / ET volume (cm3), scaled to the largest region."""

    ORDER = ("WT", "TC", "ET")
    NAMES = {"WT": "Whole tumour", "TC": "Tumour core", "ET": "Enhancing"}

    def __init__(self):
        super().__init__()
        self.values: dict[str, float | None] = {}
        self.setMinimumHeight(118)

    def set_values(self, values: dict) -> None:
        self.values = dict(values)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pl = pal()
        vals = {k: v for k, v in self.values.items() if v is not None}
        top = max(vals.values(), default=0.0)
        label_w, value_w, row_h = 104, 78, self.height() / 3
        bar_x, bar_w = label_w + 6, max(10, self.width() - label_w - value_w - 12)
        for i, k in enumerate(self.ORDER):
            cy = row_h * i + row_h / 2
            p.setFont(self._font(9.5))
            p.setPen(QColor(pl.muted))
            p.drawText(QRectF(0, cy - 12, label_w, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.NAMES[k])
            track = QRectF(bar_x, cy - 6, bar_w, 12)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(pl.surface_alt))
            p.drawRoundedRect(track, 6, 6)
            v = self.values.get(k)
            if v is not None and top > 0 and v > 0:
                w = max(12.0, bar_w * v / top)
                p.setBrush(QColor(REGION_HEX[k]))
                p.drawRoundedRect(QRectF(bar_x, cy - 6, w, 12), 6, 6)
            p.setFont(self._font(10, True))
            p.setPen(QColor(pl.text if v is not None else pl.faint))
            txt = "absent" if v is None else f"{v:.1f} cm³"
            p.drawText(QRectF(bar_x + bar_w + 8, cy - 12, value_w, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, txt)


class CompositionBar(_Painted):
    """Whole tumour split into oedema-only / non-enhancing core / enhancing tumour (stacked, with percentages)."""

    def __init__(self):
        super().__init__()
        self.parts: list[tuple[str, float, str]] = []
        self.setMinimumHeight(74)

    def set_parts(self, wt: float | None, tc: float | None, et: float | None) -> None:
        self.parts = []
        if wt and wt > 0:
            tc_v, et_v = min(tc or 0.0, wt), min(et or 0.0, tc or 0.0)
            self.parts = [("Oedema only", max(wt - tc_v, 0.0), REGION_HEX["WT"]), ("Non-enhancing core", max(tc_v - et_v, 0.0), REGION_HEX["TC"]),
                          ("Enhancing", et_v, REGION_HEX["ET"])]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pl = pal()
        total = sum(v for _, v, _ in self.parts)
        bar = QRectF(0, 4, self.width(), 18)
        path = QPainterPath()
        path.addRoundedRect(bar, 9, 9)
        p.setClipPath(path)
        p.fillRect(bar, QColor(pl.surface_alt))
        x = 0.0
        if total > 0:
            for _, v, col in self.parts:
                w = bar.width() * v / total
                p.fillRect(QRectF(x, bar.top(), w, bar.height()), QColor(col))
                x += w
        p.setClipping(False)
        p.setFont(self._font(9))
        lx = 0.0
        for name, v, col in self.parts:
            pct = 100 * v / total if total else 0
            p.setBrush(QColor(col))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(lx, 36, 10, 10), 3, 3)
            p.setPen(QColor(pl.muted))
            txt = f"{name}  {pct:.0f}%"
            p.drawText(QPointF(lx + 16, 46), txt)
            lx += 16 + QFontMetrics(p.font()).horizontalAdvance(txt) + 22
        if not self.parts:
            p.setPen(QColor(pl.faint))
            p.drawText(QRectF(0, 30, self.width(), 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "No tumour volume to show")
