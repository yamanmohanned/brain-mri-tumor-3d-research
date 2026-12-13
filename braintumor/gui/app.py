"""Main application window and pages."""
from __future__ import annotations

import ctypes
import datetime as _dt
import html
import json
import os
import platform
import re
import sys
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QObject, QSettings, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (QApplication, QBoxLayout, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                             QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QSlider, QSpinBox,
                             QStackedWidget, QStatusBar, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from .. import MODALITIES, RESEARCH_DISCLAIMER, __version__
from ..export import ALL_ITEMS, export_all
from ..geometry import apply_affine, make_working_grid
from ..inference import InferenceConfig
from ..io import AmbiguousSeriesError, InputError, load_dicom_series, load_label_map, load_modalities, load_modalities_dicom, assess_input, guess_modality, scan_dicom_folder
from ..model import CheckpointError, find_checkpoints, load_checkpoint
from ..pipeline import AnalysisConfig
from ..report import build_report, render_html, type_warning
from . import icons
from .components import (NAV_STATE_ROLE, Card, Chip, CompositionBar, EmptyState, InfoBar, KpiTile, ModalityDrop, NavDelegate, PageHeader, RegionToggle, VolumeBars,
                         hline, icon_label, make_scroll, panel_scroll, push_button, tool_button, vsep)
from .help_content import GUIDE_HTML, METRIC_NOTE, TOOLTIPS, WELCOME_STEPS
from .style import REGION_HEX, REGION_NAMES_SHORT, THEME, build_qss, doc_css, evidence_style, evidence_tone, mono, pal, rich
from .widgets import OrthoViewer, Viewer3D
from .workers import AnalysisWorker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOD_LABEL = {"t1": "T1", "t1ce": "T1ce (contrast)", "t2": "T2", "flair": "FLAIR"}
MOD_DESC = {"t1": "Native anatomy - fluid is dark, fat is bright", "t1ce": "T1 after contrast - the enhancing tumour lights up",
            "t2": "Water is bright - tumour and oedema stand out", "flair": "T2 with fluid suppressed - oedema is easiest to see"}
PAGE_MARGINS = (28, 22, 28, 20)


# ----------------------------------------------------------------------------- theme

def initial_theme() -> str:
    """Saved choice, else the operating system's light/dark preference, else light."""
    try:
        saved = QSettings("braintumor", "gui").value("theme", "", type=str)
        if saved in ("light", "dark"):
            return saved
        if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark:
            return "dark"
    except Exception:
        pass
    return "light"


def apply_theme(name: str) -> None:
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet(build_qss(name))
    THEME.set(name)


# ----------------------------------------------------------------------------- state

def hardware_summary() -> dict:
    import torch
    cpu = platform.processor()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    ram_tot = ram_free = None
    try:
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                        ("av", ctypes.c_ulonglong), ("tx", ctypes.c_ulonglong), ("ax", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        ms = MS()
        ms.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        ram_tot, ram_free = ms.tp / 2 ** 30, ms.ap / 2 ** 30
    except Exception:
        pass
    cuda = torch.cuda.is_available()
    return {"cpu": cpu, "cores": os.cpu_count(), "ram_total_gb": ram_tot, "ram_free_gb": ram_free, "torch": torch.__version__, "cuda": cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None, "threads": torch.get_num_threads()}


class AppState(QObject):
    volume_changed = pyqtSignal()
    model_changed = pyqtSignal()
    result_changed = pyqtSignal()
    cursor_changed = pyqtSignal(list)
    progress_changed = pyqtSignal()          # first-use checklist needs a refresh (viewed / exported)

    def __init__(self, weights_dir: Path | None = None, history_path: Path | None = None):
        super().__init__()
        self.weights_dir = weights_dir or PROJECT_ROOT / "weights"
        self.history_path = history_path or PROJECT_ROOT / "runs" / "history.json"
        self.volume = None
        self.qc: list = []
        self.labels = None
        self.label_source = ""
        self.grid = None
        self.display = None
        self.model = None
        self.model_info = None
        self.result = None
        self.cfg = AnalysisConfig(infer=InferenceConfig(device="auto"))
        self.case_id = "case"
        self.cursor = [0, 0, 0]
        self.viewed = False
        self.exported = False

    def load_volume(self, vol, labels=None, label_source="", case_id="case") -> None:
        self.volume, self.labels, self.label_source, self.case_id = vol, labels, label_source, case_id
        self.qc = assess_input(vol)
        self.grid = make_working_grid(vol.affine, vol.shape)
        self.display = self.grid.to_work(vol.data, order=1).astype(np.float32)
        self.result = None
        self.viewed = self.exported = False
        self.volume_changed.emit()
        self.result_changed.emit()

    def load_model(self, path: str) -> None:
        self.model, self.model_info = load_checkpoint(path, device="cpu")
        self.model_changed.emit()

    def set_result(self, res) -> None:
        self.result = res
        self._append_history(res)
        self.result_changed.emit()

    def evidence_level(self) -> str:
        if self.model_info is None:
            return "No model loaded"
        ev = (self.model_info.get("card") or {}).get("evaluation") or {}
        return ev.get("evidence_level", "Not validated")

    def history(self) -> list:
        try:
            return json.loads(self.history_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _append_history(self, res) -> None:
        h = self.history()
        wt = res.measurements["WT"]
        h.append({"utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "case": res.case_id, "source": res.source,
                  "wt_cm3": round(wt.get("volume_cm3", 0.0), 1), "max_diameter_mm": round(wt.get("max_diameter_mm", 0.0)),
                  "checkpoint": (res.model_info or {}).get("sha256", "")[:10], "evidence": self.evidence_level() if res.source == "model" else "n/a"})
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text(json.dumps(h[-200:], indent=1), encoding="utf-8")
        except OSError:
            pass


# ----------------------------------------------------------------------------- helpers

def err_box(parent, title: str, msg: str, details: str | None = None) -> None:
    m = QMessageBox(parent)
    m.setIcon(QMessageBox.Icon.Warning)
    m.setWindowTitle(title)
    m.setText(msg)
    if details:
        m.setDetailedText(details)
    m.exec()


def case_id_from(t1_path: str) -> str:
    """Case id from the T1 file name: drops the extension and a trailing modality token (``_t1``, ``-t1n``, ``_t1w``): BraTS 2020 and 2023 naming both work."""
    stem = re.sub(r"\.nii(\.gz)?$", "", Path(t1_path).name, flags=re.I)
    return re.sub(r"[-_.](t1n|t1w|t1)$", "", stem, flags=re.I) or stem


def style_table(t: QTableWidget, row_h: int = 34) -> QTableWidget:
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(row_h)
    t.horizontalHeader().setHighlightSections(False)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def kv_html(rows: list[tuple[str, str]]) -> str:
    p = pal()
    cells = "".join(f"<tr><td style='color:{p.muted};padding:3px 18px 3px 0;white-space:nowrap'>{k}</td><td style='padding:3px 0'>{v}</td></tr>" for k, v in rows)
    return f"<table cellspacing='0' cellpadding='0'>{cells}</table>"


def page_layout(page: QWidget, scroll: bool = False):
    """Standard page frame. Returns the layout to fill; with ``scroll`` the content scrolls instead of squashing in a small window."""
    page.setObjectName("page")
    if not scroll:
        lay = QVBoxLayout(page)
        lay.setContentsMargins(*PAGE_MARGINS)
        lay.setSpacing(14)
        return lay
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    inner = QWidget()
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(*PAGE_MARGINS)
    lay.setSpacing(16)
    outer.addWidget(make_scroll(inner))
    return lay


# ----------------------------------------------------------------------------- pages

class StepRow(QWidget):
    """One line of the first-use checklist."""

    def __init__(self, index: int, text: str, done: bool, is_next: bool, on_go=None):
        super().__init__()
        p = pal()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 3, 0, 3)
        row.setSpacing(12)
        if done:
            mark = icon_label("check-circle", "success", 22, 1.8)
            mark.setFixedSize(24, 24)
        else:
            mark = QLabel(str(index))
            mark.setFixedSize(24, 24)
            mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fg, bg = (p.link, p.primary_soft) if is_next else (p.faint, p.surface_alt)
            mark.setStyleSheet(f"background:{bg};color:{fg};border-radius:12px;font-weight:700;font-size:9pt;")
        row.addWidget(mark)
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet(f"color:{p.text if is_next else p.muted};{'font-weight:600;' if is_next else ''}")
        row.addWidget(lab, 1)
        if is_next:
            row.addWidget(Chip("Next", "primary"))
            if on_go:
                b = push_button("Go", "chevron-right", "ghost")
                b.clicked.connect(on_go)
                row.addWidget(b)


class DashboardPage(QWidget):
    GUIDE_PAGES = ("dashboard", "upload", "analysis", "3d", "export")

    def __init__(self, state: AppState, main):
        super().__init__()
        self.state, self.main = state, main
        lay = page_layout(self, scroll=True)
        head = PageHeader("Brain MRI Tumour Analysis", "Research workflow: MRI - tumour segmentation - physical measurement - interactive 3D reconstruction")
        b_new = push_button("New analysis", "upload", "primary", "Go to the upload page and load a scan.")
        b_new.clicked.connect(lambda: main.show_page("upload"))
        head.add_action(b_new)
        lay.addWidget(head)
        lay.addWidget(InfoBar(RESEARCH_DISCLAIMER, "danger"))
        kr = QHBoxLayout()
        kr.setSpacing(14)
        self.k_scan, self.k_model = KpiTile("Scan"), KpiTile("Model")
        self.k_evid, self.k_last = KpiTile("Validation evidence"), KpiTile("Last analysis", REGION_HEX["WT"])
        for k in (self.k_scan, self.k_model, self.k_evid, self.k_last):
            k.setFixedHeight(96)
            kr.addWidget(k, 1)
        lay.addLayout(kr)
        grid = QGridLayout()
        grid.setSpacing(16)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        self.c_model = Card("Model & validation status", "brain")
        self.c_guide = Card("First-use guide", "check-circle")
        self.c_fmt = Card("Supported MRI input", "image")
        self.c_hw = Card("Hardware", "cpu")
        grid.addWidget(self.c_model, 0, 0)
        grid.addWidget(self.c_fmt, 0, 1)
        grid.addWidget(self.c_guide, 1, 0)
        grid.addWidget(self.c_hw, 1, 1)
        lay.addLayout(grid)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(260)
        b_load = push_button("Load selected", None, "primary", TOOLTIPS["load_model"])
        b_browse = push_button("Browse for checkpoint...", "folder", "", TOOLTIPS["load_model"])
        b_load.clicked.connect(lambda: self._load(self.combo.currentData()))
        b_browse.clicked.connect(self._browse)
        row.addWidget(self.combo, 1)
        row.addWidget(b_load)
        row.addWidget(b_browse)
        self.c_model.extra.addWidget(hline())
        self.c_model.extra.addLayout(row)
        self.c_guide.body.hide()
        self.c_guide.extra.setSpacing(2)
        hc = Card("Recent analyses", "clock")
        self.hist = QTableWidget()
        style_table(self.hist)
        self.hist_empty = EmptyState("pulse", "No analyses yet", "Results you produce on this computer are listed here.")
        hc.extra.addWidget(self.hist)
        hc.extra.addWidget(self.hist_empty)
        lay.addWidget(hc)
        lay.addStretch(1)
        state.model_changed.connect(self.refresh)
        state.result_changed.connect(self.refresh)
        for sig in (state.volume_changed, state.model_changed, state.result_changed, state.progress_changed):
            sig.connect(self.refresh_guide)
        THEME.changed.connect(self._on_theme)
        self.refresh()
        self.refresh_guide()

    def _on_theme(self, *_):
        self.refresh()
        self.refresh_guide()

    # ---- first-use checklist
    def guide_steps(self) -> list[tuple[str, bool]]:
        s = self.state
        return [("Load a model (or skip this step and measure a supplied annotation)", s.model is not None or s.labels is not None),
                ("Upload the four MRI modalities and press 'Validate & load scan'", s.volume is not None),
                ("Run the segmentation on the Analysis page and check the overlay against the images", s.result is not None),
                ("Inspect the 3D View and read the Results page", s.result is not None and s.viewed),
                ("Export the mask, meshes and report", s.exported)]

    def next_step(self) -> str | None:
        return next((t for t, done in self.guide_steps() if not done), None)

    def refresh_guide(self):
        steps = self.guide_steps()
        nxt = next((i for i, (_, done) in enumerate(steps) if not done), None)
        lay = self.c_guide.extra
        while lay.count():
            it = lay.takeAt(0)
            w = it.widget()
            if w is not None:                       # detach first: a merely deleteLater()'d row would still paint over the new rows
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for i, (text, done) in enumerate(steps):
            go = (lambda _=False, k=self.GUIDE_PAGES[i]: self.main.show_page(k)) if i == nxt else None
            lay.addWidget(StepRow(i + 1, text, done, i == nxt, go))
        if nxt is None:
            lay.addWidget(InfoBar("All steps done. Remember: this is a research output, not a diagnosis.", "success"))
        lay.addWidget(QLabel(rich("The <b>Guide</b> page explains modalities, measurements and metrics.", "faint")))

    # ---- model
    def _load(self, path):
        if not path:
            return
        try:
            self.state.load_model(path)
        except CheckpointError as e:
            err_box(self, "Cannot load checkpoint", str(e))

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select model checkpoint", str(self.state.weights_dir), "PyTorch checkpoint (*.pth *.pt)")
        if p:
            self._load(p)

    def refresh(self):
        s = self.state
        p = pal()
        found = find_checkpoints(s.weights_dir)
        cur = self.combo.currentData()
        self.combo.clear()
        for ck in found:
            self.combo.addItem(ck.name, str(ck))
        if cur:
            i = self.combo.findData(cur)
            self.combo.setCurrentIndex(max(i, 0))
        # ---- KPI strip
        if s.volume is not None:
            d = s.volume.describe()
            self.k_scan.set(s.case_id, "", f"{' x '.join(map(str, d['shape']))} - {d['spacing_mm'][0]:.1f} mm", compact=True)
        else:
            self.k_scan.set("No scan", "", "Upload four modalities to begin", compact=True)
        if s.model_info is None:
            self.k_model.set("None", "", f"{len(found)} checkpoint(s) in weights" if found else "No checkpoint found", compact=True)
        else:
            self.k_model.set("Loaded", "", f"{Path(s.model_info['path']).name} - {s.model_info['arch']}", compact=True)
        lvl = s.evidence_level()
        self.k_evid.set(lvl if s.model_info is not None else "-", "", "Research evidence, not clinical approval" if s.model_info is not None else "Load a model to see it", compact=True)
        h_all = s.history()
        if h_all:
            last = h_all[-1]
            self.k_last.set(f"{last.get('wt_cm3', 0)}", "cm³ WT", f"{last.get('case', '')} - {last.get('source', '')}")
        else:
            self.k_last.set("-", "", "No analysis yet")
        # ---- model card
        if s.model_info is None:
            self.c_model.body.setText("<span style='font-size:12pt;font-weight:600'>No model loaded.</span><br>"
                                      + rich(f"{len(found)} checkpoint(s) found in {mono(html.escape(str(s.weights_dir)))}." if found else
                                             f"No checkpoint found in {mono(html.escape(str(s.weights_dir)))}. Train one (see README) or copy a trained {mono('.pth')} there. "
                                             "Without a model you can still measure and reconstruct an existing segmentation (annotation).", "muted"))
        else:
            mi, card = s.model_info, s.model_info.get("card") or {}
            ev = card.get("evaluation") or {}
            why = "".join(f"<li>{w}</li>" for w in ev.get("why", [])) or ("<li>no evaluation record (*.card.json) is attached to this checkpoint</li>" if not ev else "")
            summ = ""
            for r, v in (ev.get("summary") or {}).items():
                ci, hd = v.get("dice_ci95"), v.get("hd95_median_mm")          # the unified card has neither
                summ += (f"{r}: Dice {v['dice']}" + (f" (95% CI {ci[0]}-{ci[1]})" if ci else "")
                         + (f", median HD95 {hd} mm" if hd is not None else "") + "<br>")
            rows = [("Architecture", mono(mi["arch"])), ("Parameters", f"{mi['n_params'] / 1e6:.2f} M"), ("SHA-256", mono(mi["sha256"][:12])),
                    ("Trained on", ", ".join(card.get("datasets", [])) or "not recorded"), ("Training split", card.get("manifest_method", "not recorded"))]
            self.c_model.body.setText(
                f"<span style='font-size:13pt;font-weight:700'>{Path(mi['path']).name}</span>&nbsp;&nbsp;<span style='{evidence_style(s.evidence_level())}'>&nbsp;{s.evidence_level()}&nbsp;</span><br>"
                + kv_html(rows)
                + (f"<p style='margin-top:8px'>{rich('Held-out evaluation on ' + str(ev.get('n_test')) + (' patients (' + ev['split'] + ' split):' if ev.get('split') else ' test exams:'), 'muted')}<br>{summ}</p>" if ev else "")
                + (f"<ul style='margin-top:2px'>{why}</ul>" if why else "")
                + rich("Evidence levels describe research validation, not clinical approval.", "faint"))
        self.c_fmt.body.setText("<b>NIfTI</b> (.nii, .nii.gz): four co-registered 3D volumes - T1, T1ce, T2, FLAIR<br><br>"
                                "<b>DICOM series</b> (MR only): one series folder per modality; geometry is rebuilt from the headers; missing slices or mixed series are rejected.<br><br>"
                                + rich("Expected preprocessing: skull-stripped, co-registered, ~1 mm isotropic (BraTS style). Other inputs are flagged as out-of-distribution.", "muted"))
        hw = hardware_summary()
        gpu = (f"CUDA GPU: <b>{hw['gpu']}</b>" if hw["cuda"] else "No CUDA GPU in use - inference runs on CPU (a few minutes per scan)")
        ram = f"{hw['ram_free_gb']:.1f} GB free of {hw['ram_total_gb']:.1f} GB" if hw["ram_total_gb"] else "n/a"
        self.c_hw.body.setText(kv_html([("CPU", f"<b>{hw['cpu']}</b> ({hw['cores']} logical cores, torch threads {hw['threads']})"), ("RAM", ram), ("Accelerator", gpu),
                                        ("Software", f"PyTorch {hw['torch']} &middot; app {__version__}")]))
        # ---- history
        h = list(reversed(h_all))[:12]
        self.hist.setVisible(bool(h))
        self.hist_empty.setVisible(not h)
        self.hist.clear()
        self.hist.setColumnCount(6)
        self.hist.setRowCount(len(h))
        self.hist.setHorizontalHeaderLabels(["Time (UTC)", "Case", "Result type", "WT volume cm3", "Max diameter mm", "Model evidence"])
        for i, r in enumerate(h):
            for j, k in enumerate(["utc", "case", "source", "wt_cm3", "max_diameter_mm", "evidence"]):
                self.hist.setItem(i, j, QTableWidgetItem(str(r.get(k, ""))))
        self.hist.resizeColumnsToContents()
        self.hist.horizontalHeader().setStretchLastSection(True)
        self.hist.setMinimumHeight(min(60 + 34 * max(len(h), 1), 300))


class UploadPage(QWidget):
    def __init__(self, state: AppState, main):
        super().__init__()
        self.state, self.main = state, main
        self.edits: dict[str, QLineEdit] = {}
        self.cards: dict[str, ModalityDrop] = {}
        self.dicom: dict[str, tuple] = {}
        self.dicom_lbl: dict[str, QLineEdit] = {}
        self.dicom_cards: dict[str, ModalityDrop] = {}
        self.setAcceptDrops(True)
        lay = page_layout(self, scroll=True)
        lay.addWidget(PageHeader("MRI Upload", "Select the four co-registered modalities (or drop them anywhere on this page), validate them, then continue to analysis."))
        self.cols = cols = QBoxLayout(QBoxLayout.Direction.LeftToRight)      # switches to top-to-bottom in a narrow window (see resizeEvent)
        cols.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.tabs = QTabWidget()
        nif, dic = QWidget(), QWidget()
        nl, dl = QVBoxLayout(nif), QVBoxLayout(dic)
        for box in (nl, dl):
            box.setContentsMargins(0, 14, 0, 4)
            box.setSpacing(10)
        top = QHBoxLayout()
        hint = QLabel(rich("Drop four files, or a whole BraTS-style folder, anywhere on this page - they are sorted by name.", "muted"))
        hint.setWordWrap(True)
        self.btn_auto = push_button("Auto-fill from folder...", "folder-open", "", TOOLTIPS["autofill"])
        self.btn_auto.clicked.connect(self._autofill)
        top.addWidget(hint, 1)
        top.addWidget(self.btn_auto)
        nl.addLayout(top)
        for m in MODALITIES:
            c = ModalityDrop(MOD_LABEL[m], MOD_DESC[m], "file")
            c.btn.setToolTip(TOOLTIPS["nifti_pick"])
            c.btn.clicked.connect(lambda _=False, mm=m: self._pick_nifti(mm))
            c.edit.textChanged.connect(self._reset_notice)
            self.cards[m], self.edits[m] = c, c.edit
            nl.addWidget(c)
            d = ModalityDrop(MOD_LABEL[m], MOD_DESC[m], "dir", icon_name="folder")
            d.btn.setText("Series folder...")
            d.btn.setToolTip(TOOLTIPS["dicom_pick"])
            d.btn.clicked.connect(lambda _=False, mm=m: self._pick_dicom(mm))
            d.dropped.connect(lambda path, mm=m: self._pick_dicom(mm, path))
            d.edit.setReadOnly(True)
            d.edit.textChanged.connect(lambda t, mm=m: (not t.strip()) and self.dicom.pop(mm, None))
            self.dicom_cards[m], self.dicom_lbl[m] = d, d.edit
            dl.addWidget(d)
        nl.addStretch(1)
        dl.addStretch(1)
        self.tabs.addTab(nif, "NIfTI volumes")
        self.tabs.addTab(dic, "DICOM series (MR)")
        left.addWidget(self.tabs)
        seg = ModalityDrop("Existing segmentation", "Optional BraTS label map (labels 1, 2 and 4 or 3). Measured and shown as an ANNOTATION, never as a prediction.", "file",
                           "Drop a label map here, or click Browse", required=False, icon_name="layers")
        seg.btn.setToolTip(TOOLTIPS["seg_pick"])
        seg.btn.clicked.connect(self._pick_seg)
        seg.edit.textChanged.connect(self._reset_notice)
        self.seg_card, self.seg_edit = seg, seg.edit
        left.addWidget(seg)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_load = push_button("Validate && load scan", "shield", "primary", TOOLTIPS["validate"])
        self.btn_load.clicked.connect(self.validate)
        self.btn_next = push_button("Continue to analysis", "chevron-right", "", TOOLTIPS["next"])
        self.btn_next.setEnabled(False)
        self.btn_next.clicked.connect(lambda: main.show_page("analysis"))
        row.addWidget(self.btn_load)
        row.addWidget(self.btn_next)
        row.addStretch(1)
        left.addLayout(row)
        self.notice = InfoBar("", "info")
        self.notice.hide()
        left.addWidget(self.notice)
        left.addStretch(1)
        cols.addLayout(left, 1)
        self.summary_card = right = Card("Scan summary", "file")
        right.body.hide()
        self.empty = EmptyState("image", "Nothing loaded yet", "Choose the four modalities and press Validate & load scan. The matrix size, voxel size, orientation and quality checks appear here.")
        right.setFixedWidth(360)
        self.info = QTableWidget(0, 2)
        style_table(self.info, 32)
        self.info.setHorizontalHeaderLabels(["Scan information", "Value"])
        self.info.setWordWrap(True)
        self.info.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.info.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.info.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.info.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.info.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        qc_title = QLabel("QUALITY CHECKS")
        qc_title.setObjectName("cardTitle")
        self.issues = QListWidget()
        self.issues.setObjectName("issues")
        self.issues.setWordWrap(True)
        self.issues.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.issues.setMinimumHeight(120)
        self.qc_title = qc_title
        for w in (self.empty, self.info, qc_title, self.issues):
            right.extra.addWidget(w)
        self._show_summary(False)
        cols.addWidget(right, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(cols, 1)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        narrow = self.width() < 1100
        want = QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight
        if self.cols.direction() != want:
            self.cols.setDirection(want)
            if narrow:
                self.summary_card.setMinimumWidth(0)
                self.summary_card.setMaximumWidth(16777215)
            else:
                self.summary_card.setFixedWidth(360)

    # ---- notice + summary visibility
    def _show_summary(self, has: bool) -> None:
        self.empty.setVisible(not has)
        for w in (self.info, self.qc_title, self.issues):
            w.setVisible(has)

    def _reset_notice(self, *_):
        if self.notice.isVisible() and self.notice.property("tone") != "danger":
            self.notice.hide()

    def _say(self, text: str, tone: str) -> None:
        self.notice.set_tone(tone)
        self.notice.setText(text)
        self.notice.show()

    # ---- file selection
    def _pick_nifti(self, m):
        p, _ = QFileDialog.getOpenFileName(self, f"Select {MOD_LABEL[m]}", "", "NIfTI (*.nii *.nii.gz)")
        if p:
            self.edits[m].setText(p)

    def _pick_seg(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select segmentation", "", "NIfTI (*.nii *.nii.gz)")
        if p:
            self.seg_edit.setText(p)

    def autofill_from(self, folder: str) -> tuple[list[str], list[str]]:
        """Fill the four modality fields (and the segmentation) from a BraTS-style folder.

        Every field is cleared first: a folder describes ONE case, so nothing may survive from a previously selected case
        (a stale label map of another scan would otherwise fail validation with a grid mismatch).
        """
        for e in self.edits.values():
            e.setText("")
        self.seg_edit.setText("")
        found: dict[str, str] = {}
        seg = None
        for f in sorted(Path(folder).glob("*.nii*")):
            m = guess_modality(f)
            if m and m not in found:
                found[m] = str(f)
            elif not m and f.name.lower().endswith(("_seg.nii", "_seg.nii.gz")):
                seg = str(f)
        for m, p in found.items():
            self.edits[m].setText(p)
        if seg:
            self.seg_edit.setText(seg)
        self.tabs.setCurrentIndex(0)
        missing = [MOD_LABEL[m] for m in MODALITIES if m not in found]
        if missing:
            self._say("Could not identify: " + ", ".join(missing) + ". Select those files manually.", "warning")
        else:
            self._say(f"Filled all four modalities from {Path(folder).name}" + (" and found a segmentation file." if seg else ". No segmentation file was found."), "success")
        return list(found), missing

    def _autofill(self):
        d = QFileDialog.getExistingDirectory(self, "Folder containing the four modality files")
        if d:
            self.autofill_from(d)

    def assign_paths(self, paths: list[str]) -> None:
        """Handle files/folders dropped on the page: a single folder is a whole case; loose files are sorted by their modality token."""
        paths = [p for p in paths if p]
        if len(paths) == 1 and os.path.isdir(paths[0]):
            if any(Path(paths[0]).glob("*.nii*")):
                self.autofill_from(paths[0])
            else:
                self._say("That folder has no .nii / .nii.gz files. For DICOM, use the DICOM tab and drop each series folder on its modality.", "warning")
            return
        files = [Path(p) for p in paths if os.path.isfile(p)]
        done, unknown = [], []
        for f in files:
            m = guess_modality(f)
            if m:
                self.edits[m].setText(str(f))
                done.append(MOD_LABEL[m])
            elif f.name.lower().endswith(("_seg.nii", "_seg.nii.gz")):
                self.seg_edit.setText(str(f))
                done.append("segmentation")
            else:
                unknown.append(f.name)
        if done:
            self.tabs.setCurrentIndex(0)
        msg = ("Assigned: " + ", ".join(done) + ". ") if done else ""
        if unknown:
            msg += "Could not tell which modality these are (rename them with _t1, _t1ce, _t2 or _flair, or drop each on its own card): " + ", ".join(unknown)
        if msg:
            self._say(msg.strip(), "warning" if unknown else "success")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.assign_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
        e.acceptProposedAction()

    def _pick_dicom(self, m, d: str | None = None):
        if d is None:
            d = QFileDialog.getExistingDirectory(self, f"DICOM folder for {MOD_LABEL[m]}")
        if not d:
            return
        try:
            series = scan_dicom_folder(d)
            if not series:
                raise InputError("No DICOM images found in that folder.")
            uid = series[0]["uid"]
            if len(series) > 1:
                names = [f"{s['description'] or '(no description)'} - {s['modality']} - {s['n_files']} files [{s['uid'][-8:]}]" for s in series]
                choice, ok = QInputDialog.getItem(self, "Select series", "Folder contains several series:", names, 0, False)
                if not ok:
                    return
                uid = series[names.index(choice)]["uid"]
            chosen = next(s for s in series if s["uid"] == uid)
            if chosen["modality"] != "MR":
                raise InputError(f"Series has Modality={chosen['modality']!r}, not MR - not accepted as an MRI volume.")
            self.dicom_lbl[m].setText(f"{chosen['description'] or 'series'} ({chosen['n_files']} slices) - {d}")
            self.dicom[m] = (d, uid)                       # set after the label: clearing the label drops the entry
        except InputError as e:
            self.dicom_cards[m].edit.setText("")
            self.dicom_cards[m].refresh_status("Rejected")
            err_box(self, "DICOM series rejected", str(e))

    # ---- validation
    def validate(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if self.tabs.currentIndex() == 0:
                files = {m: e.text().strip() for m, e in self.edits.items()}
                vol = load_modalities(files)
                cid = case_id_from(files["t1"])
            else:
                vol = load_modalities_dicom(self.dicom)
                cid = "dicom_case"
            labels, src = None, ""
            if self.seg_edit.text().strip():
                labels, _ = load_label_map(self.seg_edit.text().strip(), like=vol)
                src = self.seg_edit.text().strip()
            self.state.load_volume(vol, labels, src, cid)
        except (InputError, AmbiguousSeriesError) as e:
            QApplication.restoreOverrideCursor()
            self.btn_next.setEnabled(False)
            self._show_summary(True)
            self.issues.clear()
            it = QListWidgetItem("ERROR: " + str(e))
            it.setForeground(QColor(pal().danger))
            it.setIcon(icons.icon("x-circle", pal().danger, 18))
            self.issues.addItem(it)
            self._say(str(e), "danger")
            if "segmentation" in str(e).lower():
                self.seg_card.refresh_status("Does not match the scan")
            err_box(self, "Input rejected", str(e))
            return
        QApplication.restoreOverrideCursor()
        self.seg_card.refresh_status()
        d = self.state.volume.describe()
        rows = [("Case id", self.state.case_id), ("Matrix", " x ".join(map(str, d["shape"]))), ("Voxel size (mm)", " x ".join(f"{s:.2f}" for s in d["spacing_mm"])),
                ("Orientation", d["orientation"] + (f"  (oblique {d['obliquity_deg']} deg)" if d["obliquity_deg"] > 1 else "")), ("Modalities", ", ".join(d["modalities"])),
                ("Intensity range (T1ce)", f"{self.state.volume.channel('t1ce').min():.0f} - {self.state.volume.channel('t1ce').max():.0f}"),
                ("Annotation supplied", "yes" if self.state.labels is not None else "no")]
        self._show_summary(True)
        self.info.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.info.setItem(i, 0, QTableWidgetItem(k))
            self.info.setItem(i, 1, QTableWidgetItem(str(v)))
        self.info.resizeRowsToContents()
        self.info.setFixedHeight(self.info.horizontalHeader().sizeHint().height() + sum(self.info.rowHeight(i) for i in range(len(rows))) + 6)
        self.issues.clear()
        ok, p = True, pal()
        for it in self.state.qc:
            li = QListWidgetItem(("ERROR: " if it.severity == "error" else "Warning: " if it.severity == "warning" else "") + it.message)
            col, ico = {"error": (p.danger, "x-circle"), "warning": (p.warning, "alert")}.get(it.severity, (p.muted, "info"))
            li.setForeground(QColor(col))
            li.setIcon(icons.icon(ico, col, 18))
            self.issues.addItem(li)
            ok &= it.severity != "error"
        self.btn_next.setEnabled(ok)
        n_warn = sum(1 for it in self.state.qc if it.severity == "warning")
        self._say(f"Scan validated: {self.state.case_id}" + (f" - {n_warn} warning(s), read them before analysing." if n_warn else " - no warnings."), "warning" if n_warn else "success")


class AnalysisPage(QWidget):
    def __init__(self, state: AppState, main):
        super().__init__()
        self.state, self.main = state, main
        self.worker = None
        self._auto_layout = True            # follow the window width until the user picks a layout themselves
        self._auto_applying = False
        lay = page_layout(self)
        lay.addWidget(PageHeader("Analysis workspace", "Scroll to change slice, drag to place the crosshair (shared by all three planes). Ctrl+wheel zooms, double-click maximises a view."))
        body = QHBoxLayout()
        body.setSpacing(16)
        lay.addLayout(body, 1)

        # ---- viewer column
        vcol = QVBoxLayout()
        vcol.setSpacing(10)
        body.addLayout(vcol, 1)
        tb = QFrame()
        tb.setObjectName("toolbar")
        tl = QHBoxLayout(tb)
        tl.setContentsMargins(8, 5, 8, 5)
        tl.setSpacing(2)
        self.ortho = OrthoViewer()
        self.ortho.setToolTip("Click or drag to place the crosshair; scroll to change slice. " + TOOLTIPS["plane_axial"])
        self.ortho.cursor_changed.connect(self._cursor)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        self.tools = {}
        for key, ico, tip in (("crosshair", "crosshair", "Crosshair: click or drag to place the shared crosshair"), ("pan", "pan", "Pan: drag to move a zoomed image (middle-drag works in every mode)"),
                              ("window", "contrast", "Window / level: drag left-right for contrast width, up-down for brightness (right-drag works in every mode)")):
            b = tool_button(ico, tip, checkable=True)
            grp.addButton(b)
            b.toggled.connect(lambda on, k=key: on and self.ortho.set_tool(k))
            self.tools[key] = b
            tl.addWidget(b)
        self.tools["crosshair"].setChecked(True)
        tl.addWidget(vsep())
        b_zi, b_zo = tool_button("zoom-in", "Zoom in (Ctrl+wheel zooms about the pointer)"), tool_button("zoom-out", "Zoom out")
        b_zi.clicked.connect(lambda: self.ortho.zoom_all(1.25))
        b_zo.clicked.connect(lambda: self.ortho.zoom_all(0.8))
        b_rv = tool_button("reset", "Reset zoom and pan in all views")
        b_rv.clicked.connect(self.ortho.reset_views)
        b_rw = tool_button("sliders", "Reset window / level to automatic")
        b_rw.clicked.connect(self.ortho.reset_window)
        for b in (b_zi, b_zo, b_rv, b_rw):
            tl.addWidget(b)
        tl.addWidget(vsep())
        self.t_layout = tool_button("layout-focus", "One large view + two small (double-click any view does the same)", checkable=True)
        self.t_layout.toggled.connect(lambda on: self.ortho.set_layout_mode("focus" if on else "grid"))
        self.ortho.layout_changed.connect(self._sync_layout_button)
        self.t_smooth = tool_button("droplet", "Smooth the image when zoomed (off = exact voxels)", checkable=True)
        self.t_smooth.toggled.connect(self.ortho.set_smooth)
        self.t_scale = tool_button("ruler", "Show the scale bar", checkable=True)
        self.t_scale.setChecked(True)
        self.t_scale.toggled.connect(self.ortho.set_scale_bar)
        for b in (self.t_layout, self.t_smooth, self.t_scale):
            tl.addWidget(b)
        tl.addStretch(1)
        self.win_chip = Chip("W/L auto", "neutral")
        tl.addWidget(self.win_chip)
        self.ortho.window_changed.connect(lambda lo, hi: self.win_chip.setText(f"W {hi - lo:.0f}  L {(hi + lo) / 2:.0f}"))
        vcol.addWidget(tb)
        vcol.addWidget(self.ortho, 1)
        self.banner = InfoBar("", "warning")
        self.banner.hide()
        vcol.addWidget(self.banner)
        ro = QFrame()
        ro.setObjectName("panel")
        rl = QHBoxLayout(ro)
        rl.setContentsMargins(12, 7, 12, 7)
        self.readout = QLabel(" ")
        self.readout.setObjectName("mono")
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.readout)
        vcol.addWidget(ro)

        # ---- inspector column
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(300)
        outer_l = QVBoxLayout(panel)
        outer_l.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        pl = QVBoxLayout(inner)
        pl.setContentsMargins(16, 14, 10, 16)
        pl.setSpacing(10)
        outer_l.addWidget(panel_scroll(inner))

        def section(t):
            s = QLabel(t.upper())
            s.setObjectName("cardTitle")
            return s

        pl.addWidget(section("Segmentation"))
        self.btn_model = push_button("Run model segmentation", "play", "primary")
        self.btn_model.clicked.connect(self.run_model)
        self.btn_annot = push_button("Measure supplied annotation", "ruler", "")
        self.btn_annot.clicked.connect(self.run_annotation)
        self.btn_cancel = push_button("Cancel", "stop", "danger", TOOLTIPS["cancel"])
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(lambda: self.worker and self.worker.cancel())
        for b in (self.btn_model, self.btn_annot, self.btn_cancel):
            pl.addWidget(b)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.status = QLabel("Load a scan on the Upload page.")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        pl.addWidget(self.bar)
        pl.addWidget(self.status)
        pl.addWidget(hline())
        pl.addWidget(section("Display"))
        self.mod = QComboBox()
        self.mod.setToolTip(TOOLTIPS["modality"])
        for m in MODALITIES:
            self.mod.addItem(MOD_LABEL[m], m)
        self.mod.setCurrentIndex(3)
        self.mod.currentIndexChanged.connect(self._bg)
        fm = QFormLayout()
        fm.setContentsMargins(0, 0, 0, 0)
        fm.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        fm.addRow("Modality", self.mod)
        pl.addLayout(fm)
        self.chk = {r: RegionToggle(r, f"{r}  -  {REGION_NAMES_SHORT[r]}") for r in ("WT", "TC", "ET")}
        for r, c in self.chk.items():
            c.setChecked(True)
            c.setToolTip(TOOLTIPS["overlay_" + r.lower()])
            c.toggled.connect(self._overlay)
            pl.addWidget(c)
        orow = QHBoxLayout()
        orow.addWidget(QLabel("Overlay opacity"))
        self.op = QSlider(Qt.Orientation.Horizontal)
        self.op.setToolTip(TOOLTIPS["opacity"])
        self.op.setRange(0, 100)
        self.op.setValue(45)
        self.op.valueChanged.connect(self._overlay)
        self.op_lbl = QLabel("45%")
        self.op_lbl.setObjectName("muted")
        self.op.valueChanged.connect(lambda v: self.op_lbl.setText(f"{v}%"))
        orow.addWidget(self.op, 1)
        orow.addWidget(self.op_lbl)
        pl.addLayout(orow)
        pl.addWidget(hline())
        pl.addWidget(section("Options"))
        self.minc = QDoubleSpinBox()
        self.minc.setRange(0, 5000)
        self.minc.setDecimals(0)
        self.minc.setSuffix(" mm3")
        self.minc.setToolTip(TOOLTIPS["min_component"])
        fo = QFormLayout()
        fo.setContentsMargins(0, 0, 0, 0)
        fo.addRow("Ignore components <", self.minc)
        pl.addLayout(fo)
        self.tta = QCheckBox("Flip-TTA uncertainty (4x slower)")
        self.tta.setToolTip(TOOLTIPS["tta"])
        pl.addWidget(self.tta)
        pl.addStretch(1)
        self.go_row = QHBoxLayout()
        self.b_3d = push_button("3D view", "cube", "ghost")
        self.b_res = push_button("Results", "results", "ghost")
        self.b_3d.clicked.connect(lambda: main.show_page("3d"))
        self.b_res.clicked.connect(lambda: main.show_page("results"))
        self.go_row.addWidget(self.b_3d)
        self.go_row.addWidget(self.b_res)
        self.go_wrap = QWidget()
        self.go_wrap.setLayout(self.go_row)
        self.go_row.setContentsMargins(0, 0, 0, 0)
        self.go_wrap.hide()
        pl.addWidget(self.go_wrap)
        body.addWidget(panel)

        state.volume_changed.connect(self.on_volume)
        state.result_changed.connect(self.on_result)
        state.model_changed.connect(self._buttons)
        self._buttons()

    def _sync_layout_button(self, mode: str) -> None:
        """Keep the toolbar toggle in step with the viewer; a layout change the user made (button or double-click) switches the automatic choice off."""
        self.t_layout.blockSignals(True)
        self.t_layout.setChecked(mode == "focus")
        self.t_layout.blockSignals(False)
        if not self._auto_applying:
            self._auto_layout = False

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._auto_layout:                              # three narrow views are unreadable: use one large + two small until the window is wide enough
            want = "focus" if self.ortho.width() < 720 else "grid"
            if want != self.ortho.layout_mode:
                self._auto_applying = True
                self.ortho.set_layout_mode(want)
                self._auto_applying = False

    def _buttons(self):
        s, busy = self.state, self.worker is not None and self.worker.isRunning()
        have = s.volume is not None and not busy
        self.btn_model.setEnabled(have and s.model is not None)
        self.btn_model.setToolTip(TOOLTIPS["run_model"] if s.model is not None else "Load a model checkpoint on the Dashboard first (Load selected).")
        self.btn_annot.setEnabled(have and s.labels is not None)
        self.btn_annot.setToolTip(TOOLTIPS["run_annotation"] if s.labels is not None else "Supply a segmentation file on the MRI Upload page first.")
        self.btn_cancel.setEnabled(busy)

    def _bg(self):
        s = self.state
        if s.display is None:
            return
        vol = s.display[MODALITIES.index(self.mod.currentData())]
        self.ortho.set_data(vol, s.result.masks if s.result else None, keep_cursor=True)

    def _overlay(self):
        self.ortho.set_overlay([r for r, c in self.chk.items() if c.isChecked()], self.op.value() / 100)

    def on_volume(self):
        s = self.state
        self.ortho.set_data(s.display[MODALITIES.index(self.mod.currentData())], None)
        self.status.setText(f"Scan loaded: {s.case_id}. Run the model, or measure the supplied annotation.")
        self.bar.setValue(0)
        self.banner.hide()
        self.go_wrap.hide()
        self._buttons()
        self._cursor(self.ortho.cursor)

    def on_result(self):
        s = self.state
        if s.result is None:
            return
        self._bg()
        what = "MODEL PREDICTION" if s.result.source == "model" else "SUPPLIED ANNOTATION (not a model output)"
        self.banner.set_tone("warning" if s.result.source == "model" else "info")
        self.banner.setText(f"Overlay shows a {what}. It is not confirmed anatomy. {RESEARCH_DISCLAIMER}")
        self.banner.show()
        self.go_wrap.show()
        self._buttons()

    def _cursor(self, c):
        s = self.state
        if s.display is None:
            return
        s.cursor = list(c)
        s.cursor_changed.emit(list(c))
        w = apply_affine(s.grid.work_affine, np.array([c]))[0]
        vals = "  ".join(f"{m.upper()}={s.display[i][tuple(c)]:.0f}" for i, m in enumerate(MODALITIES))
        lab = ""
        if s.result:
            lab = "  |  in: " + (",".join(r for r in ("WT", "TC", "ET") if s.result.masks[r][tuple(c)]) or "background")
        self.readout.setText(f"voxel (x,y,z) = {tuple(c)}    scanner RAS = ({w[0]:.1f}, {w[1]:.1f}, {w[2]:.1f}) mm    {vals}{lab}")

    def _start(self, **kw):
        s = self.state
        s.cfg.infer.tta = "flips4" if self.tta.isChecked() else "none"
        s.cfg.min_component_mm3 = float(self.minc.value())
        w = AnalysisWorker(s.volume, s.cfg, case_id=s.case_id, **kw)
        w.progress.connect(lambda f, m: (self.bar.setValue(int(f * 1000)), self.status.setText(f"Running: {m} ({f:.0%})")))
        w.done.connect(self._done)
        w.failed.connect(self._failed)
        w.finished.connect(lambda w=w: self._worker_finished(w))     # drop the reference only once the thread has really ended
        self.worker = w
        self.bar.setValue(0)
        w.start()
        self._buttons()

    def _worker_finished(self, w):
        if self.worker is w:
            self.worker = None
        w.deleteLater()
        self._buttons()

    def run_model(self):
        self._start(model=self.state.model, model_info=self.state.model_info)

    def run_annotation(self):
        self._start(labels=self.state.labels, label_source=self.state.label_source)

    def _done(self, res):
        self.bar.setValue(1000)
        t = res.timings
        self.status.setText(f"Done in {t.get('total_s', 0):.0f} s (inference {t.get('inference_s', 0):.0f} s). Open the 3D view or Results.")
        self.state.set_result(res)

    def _failed(self, msg, user_err):
        self.bar.setValue(0)
        self.status.setText("Stopped: " + msg.splitlines()[0][:160])
        self._buttons()
        err_box(self, "Analysis stopped" if user_err else "Unexpected error", msg if user_err else "An unexpected error occurred.", None if user_err else msg)


MEAS_ROWS = [("Volume (cm3)", "volume_cm3"), ("Volume +/-1 voxel (cm3)", "volume_cm3_boundary_range"), ("Max 3D diameter (mm)", "max_diameter_mm"),
             ("Length L (mm)", "length_mm"), ("Width W (mm)", "width_mm"), ("Height H (mm)", "height_mm"), ("Max axial diameter (mm)", "axial_max_diameter_mm"),
             ("Bounding box R-L, A-P, S-I (mm)", "aabb_extent_mm"), ("Surface area (cm2)", "surface_area_cm2"), ("Centroid RAS (mm)", "centroid_world_mm"),
             ("Connected components", "n_components")]


class Viewer3DPage(QWidget):
    PRESETS = (("Iso", None, "Reset to the default oblique view"), ("A", "anterior", "Look from the front (anterior)"), ("P", "posterior", "Look from behind (posterior)"),
               ("L", "left", "Look from the patient's left"), ("R", "right", "Look from the patient's right"), ("S", "superior", "Look from above (superior)"),
               ("I", "inferior", "Look from below (inferior)"))

    def __init__(self, state: AppState, main):
        super().__init__()
        self.state, self.main = state, main
        lay = page_layout(self)
        lay.addWidget(PageHeader("3D reconstruction", "Rotate: left-drag - Pan: middle-drag or Shift+drag - Zoom: wheel. Surfaces are marching-cubes meshes in scanner mm."))
        body = QHBoxLayout()
        body.setSpacing(16)
        lay.addLayout(body, 1)
        left = QVBoxLayout()
        left.setSpacing(10)
        body.addLayout(left, 1)
        tb = QFrame()
        tb.setObjectName("toolbar")
        tl = QHBoxLayout(tb)
        tl.setContentsMargins(8, 5, 8, 5)
        tl.setSpacing(2)
        self.view = Viewer3D()
        tl.addWidget(QLabel(rich("View", "muted")))
        for text, key, tip in self.PRESETS:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setMinimumWidth(34)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.view.reset_camera() if k is None else self.view.set_view(k))
            tl.addWidget(b)
        tl.addStretch(1)
        b_shot = tool_button("image", "Save a PNG screenshot of the 3D view")
        b_shot.clicked.connect(self._save_image)
        tl.addWidget(b_shot)
        left.addWidget(tb)
        left.addWidget(self.view, 1)
        self.note = QLabel("")
        self.note.setObjectName("faint")
        self.note.setWordWrap(True)
        left.addWidget(self.note)

        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(400)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(14, 14, 14, 14)
        pl.setSpacing(12)
        kr = QHBoxLayout()
        kr.setSpacing(10)
        self.k_vol, self.k_diam = KpiTile("WT volume", REGION_HEX["WT"]), KpiTile("Max diameter", "#ffffff")
        self.k_diam.bar.setStyleSheet(f"background:{pal().text};")
        kr.addWidget(self.k_vol)
        kr.addWidget(self.k_diam)
        pl.addLayout(kr)
        tabs = QTabWidget()
        disp_inner = QWidget()
        disp = panel_scroll(disp_inner)
        dl = QVBoxLayout(disp_inner)
        dl.setContentsMargins(0, 12, 8, 0)
        dl.setSpacing(10)
        self.chk, self.sl, self.pct = {}, {}, {}
        for key, label in [("WT", "Whole tumour"), ("TC", "Tumour core"), ("ET", "Enhancing"), ("brain", "Brain (reference)")]:
            c = RegionToggle(key, label) if key != "brain" else QCheckBox(label)
            c.setChecked(True)
            c.toggled.connect(lambda on, k=key: self.view.set_visible(k, on))
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, 100)
            s.setValue(int(100 * Viewer3D.DEFAULT_OPACITY.get(key, 0.10)))
            s.valueChanged.connect(lambda v, k=key: self.view.set_opacity(k, v / 100))
            pc = QLabel(f"{s.value()}%")
            pc.setObjectName("muted")
            s.valueChanged.connect(lambda v, lab=pc: lab.setText(f"{v}%"))
            r = QHBoxLayout()
            r.addWidget(c, 3)
            r.addWidget(s, 3)
            r.addWidget(pc)
            dl.addLayout(r)
            self.chk[key], self.sl[key], self.pct[key] = c, s, pc
        dl.addWidget(hline())
        self.c_feret = QCheckBox("Max-diameter line")
        self.c_feret.setChecked(True)
        self.c_feret.toggled.connect(lambda on: self.view.set_visible("feret", on))
        self.c_planes = QCheckBox("MRI slice planes at crosshair")
        self.c_planes.toggled.connect(self._planes)
        for k, c in self.chk.items():
            c.setToolTip(TOOLTIPS["view3d_brain"] if k == "brain" else TOOLTIPS["view3d_wt"])
        self.c_feret.setToolTip(TOOLTIPS["view3d_feret"])
        self.c_planes.setToolTip(TOOLTIPS["view3d_planes"])
        dl.addWidget(self.c_feret)
        dl.addWidget(self.c_planes)
        self.smooth = QSpinBox()
        self.smooth.setRange(0, 50)
        self.smooth.setToolTip(TOOLTIPS["view3d_smooth"])
        b_s = push_button("Apply", None, "")
        b_s.clicked.connect(lambda: self._rebuild())
        sr = QHBoxLayout()
        sr.addWidget(QLabel("Display smoothing iterations"), 1)
        sr.addWidget(self.smooth)
        sr.addWidget(b_s)
        dl.addLayout(sr)
        b_r = push_button("Reset camera", "reset", "")
        b_r.clicked.connect(self.view.reset_camera)
        dl.addWidget(b_r)
        dl.addStretch(1)
        meas = QWidget()
        ml = QVBoxLayout(meas)
        ml.setContentsMargins(0, 12, 0, 0)
        self.table = QTableWidget(len(MEAS_ROWS), 3)
        style_table(self.table, 36)
        self.table.setHorizontalHeaderLabels(["WT", "TC", "ET"])
        self.table.setVerticalHeaderLabels([r[0] for r in MEAS_ROWS])
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(True)
        self.table.verticalHeader().setMinimumWidth(190)
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        ml.addWidget(self.table)
        tabs.addTab(disp, "Display")
        tabs.addTab(meas, "Measurements")
        pl.addWidget(tabs, 1)
        body.addWidget(panel)
        state.result_changed.connect(self.on_result)
        state.cursor_changed.connect(lambda c: self.c_planes.isChecked() and self._planes())
        THEME.changed.connect(self._on_theme)

    def _on_theme(self, *_):
        self.k_diam.bar.setStyleSheet(f"background:{pal().text};")

    def _save_image(self):
        png = self.view.screenshot_png()
        if not png:
            err_box(self, "No image", "The 3D view is not available, so no screenshot can be saved.")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Save 3D view", str(PROJECT_ROOT / f"{self.state.case_id}_3d_view.png"), "PNG image (*.png)")
        if p:
            Path(p).write_bytes(png)

    def _rebuild(self):
        if self.state.result is not None:
            self.view.show_result(self.state.result, self.smooth.value())
            for k, c in self.chk.items():
                self.view.set_visible(k, c.isChecked())
                self.view.set_opacity(k, self.sl[k].value() / 100)
            self._planes()
            self.note.setText("Display meshes are smoothed (volume-preserving rescale) - measurements use the unsmoothed surface." if self.smooth.value()
                              else "Faithful marching-cubes surfaces (no smoothing).")

    def _planes(self):
        s = self.state
        if s.result is None:
            return
        vol = s.display[MODALITIES.index("flair")] if s.display is not None else None
        from ..viz import intensity_window
        self.view.set_planes(self.c_planes.isChecked(), vol, s.cursor, intensity_window(vol) if vol is not None else (0, 1))

    def on_result(self):
        s = self.state
        if s.result is None:
            self.view.clear()
            self.k_vol.set("-")
            self.k_diam.set("-")
            return
        self._rebuild()
        from ..measure import round_for_display
        for j, r in enumerate(("WT", "TC", "ET")):
            m = round_for_display(s.result.measurements[r])
            for i, (_, k) in enumerate(MEAS_ROWS):
                v = m.get(k, "-") if m.get("present") else ("absent" if i == 0 else "")
                if isinstance(v, (list, tuple)):
                    v = " - ".join(str(x) for x in v) if k == "volume_cm3_boundary_range" else ", ".join(str(x) for x in v)
                self.table.setItem(i, j, QTableWidgetItem(str(v)))
        self.table.resizeRowsToContents()
        wt = round_for_display(s.result.measurements["WT"])
        self.k_vol.set(wt.get("volume_cm3", "-") if wt.get("present") else "absent", "cm³")
        self.k_diam.set(wt.get("max_diameter_mm", "-") if wt.get("present") else "-", "mm")


class ResultsPage(QWidget):
    def __init__(self, state: AppState, main):
        super().__init__()
        self.state = state
        lay = page_layout(self, scroll=True)
        lay.addWidget(PageHeader("Results and evaluation", "Predictions, measurements, validation evidence, warnings and limitations - kept separate on purpose."))
        self.empty = EmptyState("results", "No analysis yet", "Run a segmentation on the Analysis page and the measurements, validation evidence and limitations appear here.")
        lay.addWidget(self.empty)
        self.content = QWidget()
        cl = QVBoxLayout(self.content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(16)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        self.chip_type, self.chip_evid, self.chip_warn, self.chip_class = Chip(), Chip(), Chip(), Chip()
        for c in (self.chip_type, self.chip_class, self.chip_evid, self.chip_warn):
            chips.addWidget(c)
        chips.addStretch(1)
        cl.addLayout(chips)
        cl.addWidget(InfoBar(METRIC_NOTE, "info"))
        kr = QHBoxLayout()
        kr.setSpacing(14)
        self.k = {"WT": KpiTile("Whole tumour volume", REGION_HEX["WT"]), "TC": KpiTile("Tumour core volume", REGION_HEX["TC"]), "ET": KpiTile("Enhancing volume", REGION_HEX["ET"])}
        self.k_diam = KpiTile("Max 3D diameter (WT)")
        for t in (*self.k.values(), self.k_diam):
            kr.addWidget(t, 1)
        cl.addLayout(kr)
        row = QHBoxLayout()
        row.setSpacing(16)
        c1, c2 = Card("Region volumes", "layers"), Card("Whole-tumour composition", "pulse")
        c1.body.hide()
        c2.body.hide()
        self.bars, self.comp = VolumeBars(), CompositionBar()
        c1.extra.addWidget(self.bars)
        c2.extra.addWidget(self.comp)
        self.comp_note = QLabel("")
        self.comp_note.setObjectName("faint")
        self.comp_note.setWordWrap(True)
        c2.extra.addWidget(self.comp_note)
        row.addWidget(c1, 1)
        row.addWidget(c2, 1)
        cl.addLayout(row)
        rc = Card("Full report", "file")
        rc.body.hide()
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(False)
        self.text.setMinimumHeight(460)
        rc.extra.addWidget(self.text)
        cl.addWidget(rc)
        lay.addWidget(self.content)
        lay.addStretch(1)
        state.result_changed.connect(self.refresh)
        THEME.changed.connect(self._on_theme)
        self.refresh()

    def _on_theme(self, *_):
        self.refresh()

    def refresh(self):
        from ..measure import round_for_display
        r = self.state.result
        self.empty.setVisible(r is None)
        self.content.setVisible(r is not None)
        self.text.document().setDefaultStyleSheet(doc_css())
        if r is None:
            self.text.setHtml("<p>No analysis yet.</p>")
            return
        rep = build_report(r)
        lvl = rep["7_validation"]["evidence_level"]
        nwarn = len(rep["8_quality_and_uncertainty"]["warnings"])
        self.chip_type.set("Model prediction" if r.source == "model" else "Supplied annotation", "primary" if r.source == "model" else "info")
        cl = r.classification
        self.chip_class.setVisible(cl is not None)
        if cl:                                               # unified model only
            p = max(cl["probabilities"].values())
            unsure = cl["label"] == "unsure"
            self.chip_class.set("Tumour type: unsure" if unsure else f"Tumour type (unreliable on new sources): {cl['label']} {p:.0%}", "warning")
            self.chip_class.setToolTip(type_warning(r.model_info))
        self.chip_evid.set(f"Model evidence: {lvl}", evidence_tone(lvl))
        self.chip_warn.set(f"{nwarn} warning(s)" if nwarn else "No warnings", "warning" if nwarn else "success")
        vols = {}
        for k in ("WT", "TC", "ET"):
            m = round_for_display(r.measurements[k])
            present = bool(m.get("present"))
            vols[k] = float(m["volume_cm3"]) if present else None
            self.k[k].set(m["volume_cm3"] if present else "absent", "cm³" if present else "", f"{m.get('n_components', '-')} component(s)" if present else "not present in this segmentation")
        wt = round_for_display(r.measurements["WT"])
        self.k_diam.set(wt.get("max_diameter_mm", "-") if wt.get("present") else "-", "mm", "longest distance between two surface points" if wt.get("present") else "")
        self.bars.set_values(vols)
        self.comp.set_parts(vols["WT"], vols["TC"], vols["ET"])
        self.comp_note.setText("Oedema only = WT - TC, non-enhancing core = TC - ET. Derived from the region volumes shown on the left." if vols["WT"] else "")
        self.text.setHtml(render_html(rep, compact=True))


class ExportPage(QWidget):
    def __init__(self, state: AppState, main):
        super().__init__()
        self.state, self.main = state, main
        lay = page_layout(self, scroll=True)
        lay.addWidget(PageHeader("Export", "Masks are written on the ORIGINAL scan grid with the original affine; meshes are in scanner RAS+ millimetres. Existing files are never overwritten silently."))
        cols = QHBoxLayout()
        cols.setSpacing(16)
        c1 = Card("Contents", "layers")
        c1.body.hide()
        self.items = {"mask": QCheckBox("Segmentation mask (NIfTI, BraTS labels)"), "meshes": QCheckBox("3D meshes (WT, TC, ET)"),
                      "report": QCheckBox("Report (JSON + HTML)"), "csv": QCheckBox("Measurements (CSV)"), "images": QCheckBox("Images (3 planes + 3D view)")}
        for k, c in self.items.items():
            c.setChecked(True)
            c.setToolTip(TOOLTIPS["export_" + k])
            sub = QLabel(TOOLTIPS["export_" + k])
            sub.setObjectName("faint")
            sub.setWordWrap(True)
            sub.setContentsMargins(26, 0, 0, 6)
            c1.extra.addWidget(c)
            c1.extra.addWidget(sub)
        c2 = Card("Destination and format", "folder")
        c2.body.hide()
        self.fmt = QComboBox()
        self.fmt.addItems(["stl", "obj", "ply"])
        self.sm = QSpinBox()
        self.sm.setRange(0, 50)
        fl = QFormLayout()
        fl.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        fl.setVerticalSpacing(12)
        fl.addRow("Mesh format", self.fmt)
        fl.addRow("Mesh smoothing iterations (0 = faithful)", self.sm)
        c2.extra.addLayout(fl)
        row = QHBoxLayout()
        self.out = QLineEdit(str(PROJECT_ROOT / "exports"))
        b = push_button("Choose folder...", "folder", "")
        b.clicked.connect(self._choose)
        row.addWidget(self.out, 1)
        row.addWidget(b)
        c2.extra.addWidget(QLabel("Output folder"))
        c2.extra.addLayout(row)
        self.go = push_button("Export", "export", "primary")
        self.go.setMinimumHeight(40)
        self.go.clicked.connect(self.export)
        self.go.setEnabled(False)
        c2.extra.addSpacing(6)
        c2.extra.addWidget(self.go)
        cols.addWidget(c1, 1)
        cols.addWidget(c2, 1)
        lay.addLayout(cols)
        self.notice = InfoBar("", "success")
        self.notice.hide()
        lay.addWidget(self.notice)
        lc = Card("Export log", "file")
        lc.body.hide()
        self.log = QTextBrowser()
        self.log.setMinimumHeight(160)
        lc.extra.addWidget(self.log)
        lay.addWidget(lc)
        lay.addStretch(1)
        state.result_changed.connect(lambda: self.go.setEnabled(self.state.result is not None))

    def _choose(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out.text())
        if d:
            self.out.setText(d)

    def export(self):
        s = self.state
        sel = tuple(k for k, c in self.items.items() if c.isChecked())
        extra = {}
        if "images" in sel:
            self.main.show_page("3d")
            QApplication.processEvents()
            png = self.main.page3d.view.screenshot_png()
            if png:
                extra["3d_view"] = png
        out = Path(self.out.text()) / s.result.case_id
        for overwrite in (False, True):
            try:
                w = export_all(s.result, out, sel, self.fmt.currentText(), self.sm.value(), overwrite=overwrite, extra_images=extra)
                break
            except FileExistsError as e:
                if QMessageBox.question(self, "Files exist", f"{e}\n\nOverwrite existing files?") != QMessageBox.StandardButton.Yes:
                    self.log.append("Export cancelled (nothing overwritten).")
                    self.notice.set_tone("warning")
                    self.notice.setText("Export cancelled - nothing was overwritten.")
                    self.notice.show()
                    return
        n = sum(len(v) for v in w.values())
        self.log.append(f"<b>Exported to {out}</b>")
        s.exported = True
        s.progress_changed.emit()
        for k, v in w.items():
            for p in v:
                self.log.append(f"<span>&nbsp;&nbsp;{k}: {Path(p).name}</span>")
        self.notice.set_tone("success")
        self.notice.setText(f"Exported {n} file(s) to {out}")
        self.notice.show()
        try:
            os.startfile(out)  # type: ignore[attr-defined]
        except Exception:
            pass


class HelpPage(QWidget):
    def __init__(self, state: AppState, main):
        super().__init__()
        lay = page_layout(self)
        head = PageHeader("Guide", "How to use this application, what the numbers mean - and what they do not mean.")
        b = push_button("Show the first-use walkthrough", "help", "", "Re-opens the short step-by-step introduction shown on first launch.")
        b.clicked.connect(lambda: main.show_welcome(force=True))
        head.add_action(b)
        lay.addWidget(head)
        self.text = QTextBrowser()
        lay.addWidget(self.text, 1)
        self._fill()
        THEME.changed.connect(self._fill)

    def _fill(self, *_):
        self.text.document().setDefaultStyleSheet(doc_css())
        self.text.setHtml(GUIDE_HTML.replace(' border="1" cellpadding="4" cellspacing="0"', ' border="0" cellpadding="7" cellspacing="0" width="100%"'))


# ----------------------------------------------------------------------------- main window

class MainWindow(QMainWindow):
    PAGES = [("dashboard", "Dashboard"), ("upload", "MRI Upload"), ("analysis", "Analysis"), ("3d", "3D View"), ("results", "Results"), ("export", "Export"), ("guide", "Guide")]
    NAV_ICONS = {"dashboard": "dashboard", "upload": "upload", "analysis": "analysis", "3d": "cube", "results": "results", "export": "export", "guide": "guide"}
    LOCKED_TIP = {"analysis": "Load and validate a scan first.", "3d": "Run an analysis first.", "results": "Run an analysis first.", "export": "Run an analysis first."}

    def __init__(self, state: AppState | None = None):
        super().__init__()
        self.state = state or AppState()
        self.setWindowTitle("Brain MRI Tumour Analysis - research prototype")
        self.setWindowIcon(icons.app_icon())
        self.resize(1420, 880)
        self.setMinimumSize(1100, 700)
        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # ---- sidebar
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(228)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 14)
        sl.setSpacing(0)
        brand = QHBoxLayout()
        brand.setContentsMargins(18, 20, 14, 4)
        brand.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(icons.app_icon().pixmap(QSize(36, 36)))
        logo.setFixedSize(36, 36)
        bt = QVBoxLayout()
        bt.setSpacing(0)
        b = QLabel("Brain MRI\nTumour Analysis")
        b.setObjectName("brand")
        bt.addWidget(b)
        brand.addWidget(logo)
        brand.addLayout(bt, 1)
        sl.addLayout(brand)
        sb = QLabel("Research prototype - not a medical device")
        sb.setObjectName("brandSub")
        sb.setWordWrap(True)
        sb.setContentsMargins(18, 6, 14, 12)
        sl.addWidget(sb)
        grp = QLabel("WORKFLOW")
        grp.setObjectName("navGroup")
        sl.addWidget(grp)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setIconSize(QSize(18, 18))
        self.nav.setItemDelegate(NavDelegate(self.nav))
        self.nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.nav.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.setCursor(Qt.CursorShape.PointingHandCursor)
        for key, label in self.PAGES:
            self.nav.addItem(QListWidgetItem(label))
        self.nav.currentRowChanged.connect(self._nav)
        sl.addWidget(self.nav, 1)
        foot = QFrame()
        foot.setObjectName("sideFoot")
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(3)
        ft = QLabel("MODEL")
        ft.setObjectName("sideFootTitle")
        self.evid = QLabel()
        self.evid.setWordWrap(True)
        fl.addWidget(ft)
        fl.addWidget(self.evid)
        fw = QHBoxLayout()
        fw.setContentsMargins(12, 0, 12, 0)
        fw.addWidget(foot)
        sl.addLayout(fw)
        h.addWidget(side)

        # ---- content: top bar + pages
        content = QWidget()
        content.setObjectName("content")
        cv = QVBoxLayout(content)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        top = QFrame()
        top.setObjectName("topbar")
        top.setFixedHeight(54)
        tl = QHBoxLayout(top)
        tl.setContentsMargins(28, 0, 20, 0)
        tl.setSpacing(10)
        self.crumb = QLabel("Workflow")
        self.crumb.setObjectName("crumb")
        self.crumb_now = QLabel("Dashboard")
        self.crumb_now.setObjectName("crumbNow")
        sep = QLabel("/")
        sep.setObjectName("crumb")
        tl.addWidget(self.crumb)
        tl.addWidget(sep)
        tl.addWidget(self.crumb_now)
        tl.addStretch(1)
        self.chip_case = Chip("No scan", "neutral")
        self.chip_model = Chip("No model", "neutral")
        self.chip_hw = Chip("", "neutral")
        for c in (self.chip_case, self.chip_model, self.chip_hw):
            tl.addWidget(c)
        tl.addSpacing(6)
        self.btn_theme = QToolButton()
        self.btn_theme.setObjectName("themeToggle")
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.clicked.connect(self.toggle_theme)
        tl.addWidget(self.btn_theme)
        self.btn_help = tool_button("help", "Open the Guide")
        self.btn_help.clicked.connect(lambda: self.show_page("guide"))
        tl.addWidget(self.btn_help)
        cv.addWidget(top)
        self.stack = QStackedWidget()
        self.pg = {}
        self.page3d = Viewer3DPage(self.state, self)
        for key, cls in (("dashboard", DashboardPage), ("upload", UploadPage), ("analysis", AnalysisPage), ("3d", None), ("results", ResultsPage), ("export", ExportPage), ("guide", HelpPage)):
            w = self.page3d if key == "3d" else cls(self.state, self)
            self.pg[key] = w
            self.stack.addWidget(w)
        cv.addWidget(self.stack, 1)
        h.addWidget(content, 1)
        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.version_label = QLabel(f"v{__version__}")
        self.statusBar().addPermanentWidget(self.version_label)
        self.state.volume_changed.connect(self._enable)
        self.state.result_changed.connect(self._enable)
        self.state.model_changed.connect(self._enable)
        self.state.progress_changed.connect(self._enable)
        for i, (key, _) in enumerate(self.PAGES):                       # Ctrl+1 ... Ctrl+7 jump to a page (locked pages stay locked), Ctrl+T switches the theme
            sc = QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self)
            sc.activated.connect(lambda k=key: self._shortcut_page(k))
        QShortcut(QKeySequence("Ctrl+T"), self).activated.connect(self.toggle_theme)
        THEME.changed.connect(self._retheme)
        self._retheme()
        self._enable()
        self.nav.setCurrentRow(0)
        QTimer.singleShot(0, self._auto_model)
        QTimer.singleShot(400, self.show_welcome)

    # ---- theme
    def toggle_theme(self) -> None:
        name = "dark" if THEME.name == "light" else "light"
        apply_theme(name)
        try:
            QSettings("braintumor", "gui").setValue("theme", name)
        except Exception:
            pass

    def _retheme(self, *_) -> None:
        p = pal()
        for i, (key, _) in enumerate(self.PAGES):
            ic = QIcon()
            name = self.NAV_ICONS[key]
            ic.addPixmap(icons.pixmap(name, p.sidebar_text, 18), QIcon.Mode.Normal)
            ic.addPixmap(icons.pixmap(name, "#ffffff", 18), QIcon.Mode.Selected)
            ic.addPixmap(icons.pixmap(name, "#ffffff", 18), QIcon.Mode.Active)
            ic.addPixmap(icons.pixmap(name, p.sidebar_muted, 18), QIcon.Mode.Disabled)
            self.nav.item(i).setIcon(ic)
        self.btn_theme.setIcon(icons.icon("sun" if THEME.name == "dark" else "moon", p.muted, 18))
        self.btn_theme.setToolTip("Switch to the light theme (Ctrl+T)" if THEME.name == "dark" else "Switch to the dark theme (Ctrl+T)")
        self.btn_theme.setIconSize(QSize(18, 18))
        self._enable()

    def _auto_model(self):
        """Load a checkpoint automatically only if exactly one candidate exists (never guess between several)."""
        cks = find_checkpoints(self.state.weights_dir)
        if len(cks) == 1:
            try:
                self.state.load_model(str(cks[0]))
            except CheckpointError as e:
                self.statusBar().showMessage(f"Checkpoint not loaded: {e}", 8000)

    def _enable(self):
        s = self.state
        p = pal()
        enabled = {"dashboard": True, "upload": True, "analysis": s.volume is not None, "3d": s.result is not None, "results": s.result is not None, "guide": True,
                   "export": s.result is not None}
        done = {"upload": s.volume is not None, "analysis": s.result is not None, "3d": s.viewed, "results": s.viewed, "export": s.exported}
        for i, (k, label) in enumerate(self.PAGES):
            it = self.nav.item(i)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsEnabled if enabled[k] else it.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            it.setData(NAV_STATE_ROLE, "locked" if not enabled[k] else "done" if done.get(k) else "")
            it.setToolTip("" if enabled[k] else self.LOCKED_TIP.get(k, ""))
        self.nav.viewport().update()
        lvl = s.evidence_level()
        name = Path(s.model_info["path"]).name if s.model_info else "none"
        self.evid.setText(f"<span style='color:#ffffff;font-weight:600'>{name}</span><br><span style='color:{p.sidebar_muted}'>Evidence:</span> <b style='color:#ffffff'>{lvl}</b>")
        self.chip_case.set(f"Case: {s.case_id}" if s.volume is not None else "No scan", "primary" if s.volume is not None else "neutral")
        self.chip_model.set(lvl if s.model_info else "No model", evidence_tone(lvl))
        try:
            hw = getattr(self, "_hw", None) or hardware_summary()
            self._hw = hw
            self.chip_hw.set("GPU: " + (hw["gpu"] or "") if hw["cuda"] else "CPU inference", "success" if hw["cuda"] else "neutral")
        except Exception:
            self.chip_hw.hide()
        self.statusBar().showMessage(f"Case: {s.case_id if s.volume is not None else '-'}   |   {RESEARCH_DISCLAIMER.split('.')[0]}.")

    def _nav(self, row):
        if row >= 0:
            self.stack.setCurrentIndex(row)
            self.crumb_now.setText(self.PAGES[row][1])
            if self.PAGES[row][0] in ("3d", "results") and self.state.result is not None and not self.state.viewed:
                self.state.viewed = True
                self.state.progress_changed.emit()

    def show_welcome(self, force: bool = False) -> None:
        """First-use walkthrough (once; suppressed by $BRAINTUMOR_NO_WELCOME, e.g. in automated tests)."""
        st = QSettings("braintumor", "gui")
        if not force and (os.environ.get("BRAINTUMOR_NO_WELCOME") or st.value("welcome_shown", False, type=bool)):
            return
        steps = "".join(f"<li style='margin-bottom:4px'><b>{t}</b> - {d}</li>" for t, d in WELCOME_STEPS)
        box = QMessageBox(self)
        box.setWindowTitle("Welcome - first-use walkthrough")
        box.setIconPixmap(icons.app_icon().pixmap(QSize(56, 56)))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(f"<h3>Welcome</h3><ol>{steps}</ol><p><b>{RESEARCH_DISCLAIMER}</b></p><p>The <i>Guide</i> page explains modalities, measurements and metrics.</p>")
        cb = QCheckBox("Do not show this again")
        box.setCheckBox(cb)
        box.exec()
        if cb.isChecked():
            st.setValue("welcome_shown", True)

    def _shortcut_page(self, key: str) -> None:
        if self.nav.item([k for k, _ in self.PAGES].index(key)).flags() & Qt.ItemFlag.ItemIsEnabled:
            self.show_page(key)

    def show_page(self, key: str) -> None:
        self.nav.setCurrentRow([k for k, _ in self.PAGES].index(key))

    def closeEvent(self, e):
        w = self.pg.get("analysis")
        if w is not None and w.worker is not None and w.worker.isRunning():
            w.worker.cancel()
            w.worker.wait(5000)
        self.page3d.view.shutdown()
        super().closeEvent(e)


def main(argv=None) -> int:
    try:                                                          # own taskbar identity (icon + grouping) instead of the Python interpreter's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("braintumor.gui")
    except Exception:
        pass
    app = QApplication(sys.argv[:1])
    app.setFont(QFont("Segoe UI", 10))
    app.setWindowIcon(icons.app_icon())
    apply_theme(initial_theme())
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
