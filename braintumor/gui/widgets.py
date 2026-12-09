"""Reusable widgets: pixel-accurate slice view (zoom / pan / window-level / scale bar), three-plane viewer and the 3D (VTK) viewport."""
from __future__ import annotations

import io
import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..viz import PLANE_AXIS, PLANES, REGION_COLORS, SIDE_LABELS, cursor_pixel, extract_plane, intensity_window, set_cursor, to_rgba_overlay, window
from .style import THEME, pal

TOOLS = ("crosshair", "pan", "window")
_TOOL_CURSOR = {"crosshair": Qt.CursorShape.CrossCursor, "pan": Qt.CursorShape.OpenHandCursor, "window": Qt.CursorShape.SizeAllCursor}
ZOOM_MIN, ZOOM_MAX = 1.0, 16.0


class SliceView(QWidget):
    """One 2D plane. Left-drag acts according to the active tool (move crosshair / pan / window-level); middle-drag always pans, right-drag always
    adjusts window-level, Ctrl+wheel zooms about the pointer, the plain wheel steps the slice, double-click maximises the view."""

    clicked = pyqtSignal(int, int)             # (row, col) in image pixels
    scrolled = pyqtSignal(int)
    window_drag = pyqtSignal(float, float)     # (dx, dy) in widget pixels
    double_clicked = pyqtSignal()
    view_changed = pyqtSignal()

    def __init__(self, plane: str):
        super().__init__()
        self.plane = plane
        self._img: QImage | None = None
        self._buf = None
        self._cross = None
        self.zoom = 1.0
        self.pan = QPointF(0.0, 0.0)
        self.smooth = False
        self.show_scale = True
        self.mm_per_px = 1.0
        self.tool = "crosshair"
        self.info = ""
        self.corner_text = ""
        self._drag = None                      # (mode, last QPointF)
        self.setMinimumSize(140, 140)
        self.setMouseTracking(False)
        self.setCursor(_TOOL_CURSOR["crosshair"])
        THEME.changed.connect(self._on_theme)

    def _on_theme(self, *_):
        self.update()

    # ---- state
    def set_image(self, rgb: np.ndarray | None, cross=None) -> None:
        if rgb is None:
            self._img, self._buf = None, None
        else:
            self._buf = np.ascontiguousarray(rgb, dtype=np.uint8)
            h, w = self._buf.shape[:2]
            self._img = QImage(self._buf.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self._cross = cross
        self.update()

    def set_tool(self, tool: str) -> None:
        self.tool = tool if tool in TOOLS else "crosshair"
        self.setCursor(_TOOL_CURSOR[self.tool])

    def reset_view(self) -> None:
        self.zoom, self.pan = 1.0, QPointF(0.0, 0.0)
        self.view_changed.emit()
        self.update()

    def set_zoom(self, z: float, anchor: QPointF | None = None) -> None:
        z = float(np.clip(z, ZOOM_MIN, ZOOM_MAX))
        g = self._geometry()
        if g is not None and anchor is not None and z != self.zoom:
            r = z / self.zoom
            c = QPointF(self.width() / 2 + self.pan.x(), self.height() / 2 + self.pan.y())
            d = anchor - c
            new_c = anchor - d * r
            self.pan = QPointF(new_c.x() - self.width() / 2, new_c.y() - self.height() / 2)
        self.zoom = z
        if z <= ZOOM_MIN + 1e-9:
            self.pan = QPointF(0.0, 0.0)
        self._clamp_pan()
        self.view_changed.emit()
        self.update()

    def _clamp_pan(self) -> None:
        g = self._geometry()
        if g is None:
            return
        _, _, s, _ = g
        mx, my = self._img.width() * s / 2, self._img.height() * s / 2
        self.pan = QPointF(float(np.clip(self.pan.x(), -mx, mx)), float(np.clip(self.pan.y(), -my, my)))

    # ---- geometry (shared by painting and mouse mapping)
    def _geometry(self):
        if self._img is None:
            return None
        iw, ih = self._img.width(), self._img.height()
        fit = max(1e-6, min((self.width() - 12) / iw, (self.height() - 12) / ih))
        s = fit * self.zoom
        cx, cy = self.width() / 2 + self.pan.x(), self.height() / 2 + self.pan.y()
        return cx - iw * s / 2, cy - ih * s / 2, s, fit

    def paintEvent(self, _):
        pl = pal()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor(pl.viewer))
        g = self._geometry()
        if g is None:
            p.setPen(QColor(pl.faint))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No image")
            return
        x0, y0, s, _fit = g
        iw, ih = self._img.width(), self._img.height()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.smooth)
        p.drawImage(QRectF(x0, y0, iw * s, ih * s), self._img)
        if self._cross is not None:
            r, c = self._cross
            cx, cy = x0 + (c + 0.5) * s, y0 + (r + 0.5) * s
            p.setPen(QPen(QColor(255, 213, 74, 150), 1))
            p.drawLine(int(max(0, x0)), int(cy), int(min(self.width(), x0 + iw * s)), int(cy))
            p.drawLine(int(cx), int(max(0, y0)), int(cx), int(min(self.height(), y0 + ih * s)))
        p.setClipping(False)
        self._paint_orientation(p)
        self._paint_hud(p)
        if self.show_scale:
            self._paint_scale(p, s)
        p.setPen(QPen(QColor(pl.viewer_edge), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)

    def _pill(self, p: QPainter, rect: QRectF, text: str, fg=QColor(255, 213, 74), bg=QColor(0, 0, 0, 120), bold: bool = True) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        p.setPen(fg)
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        f.setBold(bold)
        p.setFont(f)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_orientation(self, p: QPainter) -> None:
        left, right, top, bottom = SIDE_LABELS[self.plane]
        w, h, d = self.width(), self.height(), 20.0
        for text, x, y in ((left, 8, h / 2 - d / 2), (right, w - 8 - d, h / 2 - d / 2), (top, w / 2 - d / 2, 8), (bottom, w / 2 - d / 2, h - 8 - d)):
            self._pill(p, QRectF(x, y, d, d), text)

    def _paint_hud(self, p: QPainter) -> None:
        """Small read-outs: zoom (top-left, only when zoomed) and window/level (bottom-right). Dropped in tiny views so they never collide with the orientation letters."""
        if self.width() < 230:
            return
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        fm = QFontMetrics(f)
        if abs(self.zoom - 1.0) > 1e-3:
            txt = f"{self.zoom * 100:.0f}%"
            self._pill(p, QRectF(36, 10, fm.horizontalAdvance(txt) + 18, 20), txt, QColor(230, 238, 245), QColor(0, 0, 0, 120), False)
        if self.corner_text:
            w = fm.horizontalAdvance(self.corner_text) + 18
            self._pill(p, QRectF(self.width() - 12 - w, self.height() - 10 - 20, w, 20), self.corner_text, QColor(230, 238, 245), QColor(0, 0, 0, 120), False)

    def _paint_scale(self, p: QPainter, s: float) -> None:
        if self.width() < 230:
            return
        mm_px = max(self.mm_per_px, 1e-6)
        for L in (1, 2, 5, 10, 20, 25, 50, 100, 200):
            if L / mm_px * s >= 48:
                px = L / mm_px * s
                if px > 160:
                    continue
                break
        else:
            return
        y = self.height() - 22
        x = 16.0
        p.setPen(QPen(QColor(230, 238, 245, 230), 2))
        p.drawLine(QPointF(x, y), QPointF(x + px, y))
        p.drawLine(QPointF(x, y - 4), QPointF(x, y + 4))
        p.drawLine(QPointF(x + px, y - 4), QPointF(x + px, y + 4))
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        p.drawText(QPointF(x, y - 8), f"{L} mm")

    # ---- mouse
    def _emit(self, e) -> None:
        g = self._geometry()
        if g is None:
            return
        x0, y0, s, _ = g
        col = int(np.clip((e.position().x() - x0) / s, 0, self._img.width() - 1))
        row = int(np.clip((e.position().y() - y0) / s, 0, self._img.height() - 1))
        self.clicked.emit(row, col)

    def mousePressEvent(self, e):
        b = e.button()
        if b == Qt.MouseButton.MiddleButton or (b == Qt.MouseButton.LeftButton and self.tool == "pan"):
            self._drag = ("pan", e.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif b == Qt.MouseButton.RightButton or (b == Qt.MouseButton.LeftButton and self.tool == "window"):
            self._drag = ("window", e.position())
        elif b == Qt.MouseButton.LeftButton:
            self._drag = ("cross", e.position())
            self._emit(e)

    def mouseMoveEvent(self, e):
        if not self._drag:
            return
        mode, last = self._drag
        d = e.position() - last
        if mode == "cross":
            self._emit(e)
        elif mode == "pan":
            self.pan = QPointF(self.pan.x() + d.x(), self.pan.y() + d.y())
            self._clamp_pan()
            self.view_changed.emit()
            self.update()
        elif mode == "window":
            self.window_drag.emit(d.x(), d.y())
        self._drag = (mode, e.position())

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setCursor(_TOOL_CURSOR[self.tool])

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()

    def wheelEvent(self, e):
        d = 1 if e.angleDelta().y() > 0 else -1
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_zoom(self.zoom * (1.18 ** d), e.position())
        else:
            self.scrolled.emit(d)


class _Panel(QFrame):
    """Header (plane name + slice position) above a view with its slice slider underneath."""

    def __init__(self, plane: str, view: SliceView, slider: QSlider):
        super().__init__()
        self.plane = plane
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(6)
        head = QHBoxLayout()
        head.setContentsMargins(2, 0, 2, 0)
        self.name = QLabel(plane.capitalize())
        self.name.setStyleSheet("font-weight:700;")
        self.pos = QLabel("")
        self.pos.setObjectName("muted")
        head.addWidget(self.name)
        head.addWidget(self.pos)
        head.addStretch(1)
        col.addLayout(head)
        col.addWidget(view, 1)
        col.addWidget(slider)


class OrthoViewer(QWidget):
    """Axial / coronal / sagittal views with synchronised crosshair, per-plane sliders, segmentation overlay and PACS-style tools."""

    cursor_changed = pyqtSignal(list)
    window_changed = pyqtSignal(float, float)
    layout_changed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.vol: np.ndarray | None = None
        self.masks: dict | None = None
        self.cursor = [0, 0, 0]
        self.win = (0.0, 1.0)
        self.base_win = (0.0, 1.0)
        self.opacity = 0.45
        self.visible = ("WT", "TC", "ET")
        self.layout_mode = "grid"                  # "grid" (3 equal) or "focus" (one large + two small)
        self.focus_plane = "axial"
        self.views, self.sliders, self.titles, self.panels = {}, {}, {}, {}
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(12)
        for plane in PLANES:
            v = SliceView(plane)
            v.clicked.connect(lambda r, c, pl=plane: self._on_click(pl, r, c))
            v.scrolled.connect(lambda d, pl=plane: self._step(pl, d))
            v.window_drag.connect(self._on_window_drag)
            v.double_clicked.connect(lambda pl=plane: self._on_double(pl))
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.valueChanged.connect(lambda val, pl=plane: self._on_slider(pl, val))
            panel = _Panel(plane, v, sl)
            self.views[plane], self.sliders[plane], self.panels[plane] = v, sl, panel
            self.titles[plane] = panel.name
        self._relayout()

    # ---- layout
    def _relayout(self) -> None:
        g = self._grid
        for pl in PLANES:
            g.removeWidget(self.panels[pl])
        for i in range(4):
            g.setColumnStretch(i, 0)
            g.setRowStretch(i, 0)
        if self.layout_mode == "focus":
            others = [pl for pl in PLANES if pl != self.focus_plane]
            g.addWidget(self.panels[self.focus_plane], 0, 0, 2, 1)
            g.addWidget(self.panels[others[0]], 0, 1)
            g.addWidget(self.panels[others[1]], 1, 1)
            g.setColumnStretch(0, 3)
            g.setColumnStretch(1, 2)
            g.setRowStretch(0, 1)
            g.setRowStretch(1, 1)
        else:
            for i, pl in enumerate(PLANES):
                g.addWidget(self.panels[pl], 0, i)
                g.setColumnStretch(i, 1)
            g.setRowStretch(0, 1)

    def set_layout_mode(self, mode: str, plane: str | None = None) -> None:
        self.layout_mode = mode if mode in ("grid", "focus") else "grid"
        if plane in PLANES:
            self.focus_plane = plane
        self._relayout()
        self.layout_changed.emit(self.layout_mode)

    def _on_double(self, plane: str) -> None:
        if self.layout_mode == "focus" and self.focus_plane == plane:
            self.set_layout_mode("grid")
        else:
            self.set_layout_mode("focus", plane)

    # ---- tools
    def set_tool(self, tool: str) -> None:
        for v in self.views.values():
            v.set_tool(tool)

    def set_smooth(self, on: bool) -> None:
        for v in self.views.values():
            v.smooth = bool(on)
            v.update()

    def set_scale_bar(self, on: bool) -> None:
        for v in self.views.values():
            v.show_scale = bool(on)
            v.update()

    def set_mm_per_px(self, mm: float) -> None:
        for v in self.views.values():
            v.mm_per_px = float(mm)
            v.update()

    def reset_views(self) -> None:
        for v in self.views.values():
            v.reset_view()

    def zoom_all(self, factor: float) -> None:
        for v in self.views.values():
            v.set_zoom(v.zoom * factor, QPointF(v.width() / 2, v.height() / 2))

    def reset_window(self) -> None:
        if self.vol is not None:
            self.win = self.base_win
            self.refresh()
            self.window_changed.emit(*self.win)

    def _on_window_drag(self, dx: float, dy: float) -> None:
        if self.vol is None:
            return
        lo, hi = self.win
        width, level = max(hi - lo, 1e-3), (lo + hi) / 2
        width *= math.exp(dx * 0.008)
        level += dy * (self.base_win[1] - self.base_win[0]) * 0.004      # drag up (dy < 0) lowers the level = brighter picture
        span = max(self.base_win[1] - self.base_win[0], 1e-3)
        width = float(np.clip(width, span * 0.02, span * 6))
        self.win = (level - width / 2, level + width / 2)
        self.refresh()
        self.window_changed.emit(*self.win)

    # ---- data
    def set_data(self, vol: np.ndarray | None, masks: dict | None = None, keep_cursor: bool = False) -> None:
        new_volume = vol is not self.vol
        self.vol, self.masks = vol, masks
        if vol is None:
            for v in self.views.values():
                v.set_image(None)
            return
        if new_volume and not keep_cursor:
            self.base_win = self.win = intensity_window(vol)
            self.reset_views()
        elif new_volume:                                    # e.g. modality switched: re-window for the new contrast
            self.base_win = self.win = intensity_window(vol)
        for plane, sl in self.sliders.items():
            sl.blockSignals(True)
            sl.setRange(0, vol.shape[PLANE_AXIS[plane]] - 1)
            sl.blockSignals(False)
        if not keep_cursor or any(c >= s for c, s in zip(self.cursor, vol.shape)):
            from ..viz import default_cursor
            self.cursor = default_cursor(masks, vol.shape)
        self.refresh()
        self.window_changed.emit(*self.win)

    def set_overlay(self, visible=None, opacity=None) -> None:
        if visible is not None:
            self.visible = tuple(visible)
        if opacity is not None:
            self.opacity = opacity
        self.refresh()

    def set_cursor(self, cursor, emit: bool = True) -> None:
        self.cursor = [int(c) for c in cursor]
        self.refresh()
        if emit:
            self.cursor_changed.emit(self.cursor)

    # ---- interaction
    def _on_click(self, plane, row, col):
        if self.vol is not None:
            self.set_cursor(set_cursor(self.cursor, plane, row, col, self.vol.shape))

    def _on_slider(self, plane, val):
        c = list(self.cursor)
        c[PLANE_AXIS[plane]] = val
        self.set_cursor(c)

    def _step(self, plane, d):
        if self.vol is None:
            return
        ax = PLANE_AXIS[plane]
        c = list(self.cursor)
        c[ax] = int(np.clip(c[ax] + d, 0, self.vol.shape[ax] - 1))
        self.set_cursor(c)

    # ---- drawing
    def refresh(self) -> None:
        if self.vol is None:
            return
        lo, hi = self.win
        for plane, view in self.views.items():
            ax = PLANE_AXIS[plane]
            idx = self.cursor[ax]
            g = window(extract_plane(self.vol, plane, idx), lo, hi)
            rgb = np.repeat(g[..., None], 3, axis=2)
            if self.masks:
                ov = to_rgba_overlay({r: extract_plane(m, plane, idx).astype(bool) for r, m in self.masks.items()}, self.opacity, self.visible)
                a = ov[..., 3:4]
                rgb = rgb * (1 - a) + ov[..., :3] * a
            view.info = f"{idx + 1} / {self.vol.shape[ax]}"
            view.corner_text = f"W {hi - lo:.0f}  L {(hi + lo) / 2:.0f}"
            view.set_image((rgb * 255).astype(np.uint8), cursor_pixel(plane, self.vol.shape, self.cursor))
            self.panels[plane].pos.setText(f"slice {idx + 1}/{self.vol.shape[ax]}")
            self.sliders[plane].blockSignals(True)
            self.sliders[plane].setValue(idx)
            self.sliders[plane].blockSignals(False)


def plane_quad_texture(vol: np.ndarray, affine: np.ndarray, plane: str, idx: int, win=(0.0, 1.0)):
    """Textured quad for one MRI slice in WORLD (scanner RAS) coordinates.

    pyvista treats row 0 of a numpy texture as the TOP of the image (v = 1), so rows are flipped here so that
    array index b maps to texture v = b / nb. Verified by tests/test_gui.py::test_slice_plane_texture_aligns_with_world.
    """
    import pyvista as pv
    ax = PLANE_AXIS[plane]
    idx = int(np.clip(idx, 0, vol.shape[ax] - 1))
    a, b = [i for i in range(3) if i != ax]
    na, nb = vol.shape[a], vol.shape[b]
    corners = []
    for ia, ib in ((-.5, -.5), (na - .5, -.5), (na - .5, nb - .5), (-.5, nb - .5)):
        c = [0.0, 0.0, 0.0]
        c[a], c[b], c[ax] = ia, ib, float(idx)
        corners.append(c)
    world = np.asarray(corners) @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]
    quad = pv.PolyData(world, np.array([4, 0, 1, 2, 3]))
    quad.active_texture_coordinates = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    sl = np.take(vol, idx, axis=ax)                                  # dims (a, b)
    img = (window(sl.T, *win) * 255).astype(np.uint8)[::-1]          # rows run along b, flipped for pyvista's top-down convention
    return quad, np.repeat(img[..., None], 3, axis=2)


def _to_pv(mesh):
    import pyvista as pv
    f = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).astype(np.int64).ravel()
    return pv.PolyData(np.asarray(mesh.vertices, float), f)


# camera presets in scanner RAS: (direction FROM which the camera looks, view-up)
VIEW_PRESETS = {
    "anterior": ((0, 1, 0), (0, 0, 1)), "posterior": ((0, -1, 0), (0, 0, 1)), "left": ((-1, 0, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1)),
    "superior": ((0, 0, 1), (0, 1, 0)), "inferior": ((0, 0, -1), (0, -1, 0)),
}


class Viewer3D(QWidget):
    """Interactive 3D viewport (rotate: left-drag, pan: middle/shift-drag, zoom: wheel). Falls back to a message if OpenGL/VTK is unavailable."""

    DEFAULT_OPACITY = {"WT": 0.25, "TC": 0.60, "ET": 1.0}

    def __init__(self):
        super().__init__()
        self.plotter = None
        self.error = None
        self.res = None
        self.actors: dict = {}
        self._plane_state = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        try:
            from pyvistaqt import QtInteractor
            self.plotter = QtInteractor(self)
            self._apply_scene_theme()
            try:
                self.plotter.enable_anti_aliasing("fxaa")
            except Exception:
                pass
            lay.addWidget(self.plotter.interactor)
            THEME.changed.connect(self._on_theme)
        except Exception as exc:  # no OpenGL / VTK problem
            self.error = f"{type(exc).__name__}: {exc}"
            lbl = QLabel(f"3D viewport unavailable ({self.error}).\nMeasurements and exports still work.")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(lbl)

    def _on_theme(self, *_):
        self._apply_scene_theme()

    def _apply_scene_theme(self) -> None:
        if self.plotter:
            p = pal()
            self.plotter.set_background(p.scene_bottom, top=p.scene_top)
            try:
                self.plotter.render()
            except Exception:
                pass

    @property
    def available(self) -> bool:
        return self.plotter is not None

    def clear(self) -> None:
        self.res, self.actors = None, {}
        if self.plotter:
            self.plotter.clear()
            self.plotter.render()

    def show_result(self, res, smooth_iterations: int = 0) -> None:
        self.res = res
        if not self.plotter:
            return
        self.plotter.clear()
        self.actors = {}
        from ..mesh import smooth_mesh
        for r in ("WT", "TC", "ET"):
            m = res.meshes.get(r)
            if m is None:
                continue
            if smooth_iterations:
                m, _ = smooth_mesh(m, smooth_iterations)
            self.actors[r] = self.plotter.add_mesh(_to_pv(m), color=REGION_COLORS[r], opacity=self.DEFAULT_OPACITY[r], smooth_shading=True,
                                                   name=r, specular=0.35, specular_power=20, ambient=0.18, diffuse=0.85)
        if res.brain_mesh is not None:
            self.actors["brain"] = self.plotter.add_mesh(_to_pv(res.brain_mesh), color="#c9d3dc", opacity=0.10, smooth_shading=True, name="brain")
        self.plotter.add_axes(xlabel="R", ylabel="A", zlabel="S", line_width=2, color="#c9d3dc")
        self._add_feret()
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    def _add_feret(self) -> None:
        import pyvista as pv
        wt = self.res.measurements.get("WT", {}) if self.res else {}
        if not self.plotter or not wt.get("present") or "max_diameter_endpoints_mm" not in wt:
            return
        p1, p2 = (np.array(p) for p in wt["max_diameter_endpoints_mm"])
        self.actors["feret"] = self.plotter.add_mesh(pv.Line(p1, p2), color="white", line_width=3, name="feret")
        self.actors["feret_label"] = self.plotter.add_point_labels([(p1 + p2) / 2], [f"{wt['max_diameter_mm']:.0f} mm"], font_size=14, text_color="white",
                                                                   shape_opacity=0.3, name="feret_label", always_visible=True)

    # ---- controls
    def set_visible(self, key: str, on: bool) -> None:
        a = self.actors.get(key)
        if a is not None:
            a.SetVisibility(on)
            if key == "feret" and "feret_label" in self.actors:
                self.actors["feret_label"].SetVisibility(on)
            self.plotter.render()

    def set_opacity(self, key: str, value: float) -> None:
        a = self.actors.get(key)
        if a is not None:
            a.GetProperty().SetOpacity(value)
            self.plotter.render()

    def set_planes(self, on: bool, vol: np.ndarray | None = None, cursor=None, win=(0, 1)) -> None:
        """Textured MRI slice planes at the crosshair position (reference for tumour location)."""
        if not self.plotter or self.res is None:
            return
        for pl in PLANES:
            self.plotter.remove_actor(f"plane_{pl}", render=False)
            self.actors.pop(f"plane_{pl}", None)
        if on and vol is not None:
            import pyvista as pv
            for pl in PLANES:
                quad, rgb = plane_quad_texture(vol, self.res.work_affine, pl, cursor[PLANE_AXIS[pl]], win)
                self.actors[f"plane_{pl}"] = self.plotter.add_mesh(quad, texture=pv.Texture(rgb), name=f"plane_{pl}", lighting=False, opacity=0.85)
        self.plotter.render()

    def reset_camera(self) -> None:
        if self.plotter:
            self.plotter.view_isometric()
            self.plotter.reset_camera()
            self.plotter.render()

    def set_view(self, preset: str) -> None:
        """Look at the scene from a standard anatomical direction (scanner RAS)."""
        if not self.plotter or preset not in VIEW_PRESETS:
            return
        direction, up = VIEW_PRESETS[preset]
        self.plotter.reset_camera()
        cam = self.plotter.camera
        fp = np.array(cam.focal_point, float)
        dist = float(np.linalg.norm(np.array(cam.position, float) - fp)) or 300.0
        cam.position = tuple(fp + np.array(direction, float) * dist)
        cam.up = up
        self.plotter.reset_camera()
        self.plotter.render()

    def screenshot_png(self) -> bytes | None:
        if not self.plotter:
            return None
        from PIL import Image
        img = self.plotter.screenshot(return_img=True)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "PNG")
        return buf.getvalue()

    def shutdown(self) -> None:
        if self.plotter:
            try:
                self.plotter.close()
            except Exception:
                pass
