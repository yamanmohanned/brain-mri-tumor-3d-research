"""GUI: display geometry, critical workflows and error paths (needs a desktop session; uses synthetic phantoms + a stand-in network).

The stand-in network validates the *application plumbing*; it says nothing about segmentation accuracy.
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from braintumor import MODALITIES
from braintumor.model import build_model, save_checkpoint, update_card
from braintumor.viz import PLANE_AXIS, PLANES, cursor_pixel, extract_plane, pixel_to_index, set_cursor
from tests.phantom import ThresholdNet, make_affine, make_phantom, save_phantom

pytestmark = pytest.mark.gui


# ----------------------------------------------------------------------------- display geometry (no widgets)

@pytest.mark.parametrize("plane", PLANES)
def test_click_pixel_roundtrip_hits_the_clicked_voxel(plane):
    shape = (31, 37, 23)
    vol = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    rng = np.random.default_rng(0)
    for _ in range(40):
        cur = [int(rng.integers(0, s)) for s in shape]
        r, c = cursor_pixel(plane, shape, cur)
        img = extract_plane(vol, plane, cur[PLANE_AXIS[plane]])
        assert img[r, c] == vol[tuple(cur)]                      # the crosshair sits on exactly the voxel it represents
        assert set_cursor([0, 0, 0], plane, r, c, shape)[PLANE_AXIS[plane]] == 0
        back = set_cursor(cur, plane, r, c, shape)
        assert back == cur                                       # clicking the crosshair pixel is the identity


def test_display_is_radiological_right_on_screen_left():
    vol = np.zeros((20, 20, 20), np.float32)
    vol[18:, :, :] = 1                                           # strong +x side == patient RIGHT in the RAS working grid
    img = extract_plane(vol, "axial", 10)
    assert img[:, :2].mean() == 1 and img[:, 2:].mean() == 0      # right side of the patient is on the LEFT of the screen
    vol = np.zeros((20, 20, 20), np.float32)
    vol[:, 18:, :] = 1                                           # +y == anterior -> top of the screen
    a = extract_plane(vol, "axial", 10)
    assert a[:2].mean() == 1 and a[2:].mean() == 0
    vol = np.zeros((20, 20, 20), np.float32)
    vol[:, :, 18:] = 1                                           # +z == superior -> top for every plane
    for pl in ("coronal", "sagittal"):                           # the axial plane has no superior-inferior extent
        a = extract_plane(vol, pl, 10)
        assert a[:2].mean() == 1 and a[2:].mean() == 0


@pytest.mark.parametrize("kind", ["ras", "oblique"])
def test_slice_plane_texture_aligns_with_world(kind):
    """A marker voxel must appear on screen where its WORLD position projects (guards the pyvista top-down texture convention)."""
    pv = pytest.importorskip("pyvista")
    import vtk
    from braintumor.gui.widgets import plane_quad_texture
    shape = (30, 40, 20)
    vol = np.zeros(shape, np.float32)
    mk = (22, 9, 7)
    vol[mk[0] - 1:mk[0] + 2, mk[1] - 1:mk[1] + 2, mk[2] - 1:mk[2] + 2] = 1.0
    aff = make_affine(kind, shape, (1, 1, 1))
    world_marker = aff[:3, :3] @ np.array(mk, float) + aff[:3, 3]
    for plane in PLANES:
        quad, rgb = plane_quad_texture(vol, aff, plane, mk[PLANE_AXIS[plane]], (0.0, 1.0))
        pl = pv.Plotter(off_screen=True, window_size=(420, 420))
        pl.set_background("black")                                 # pyvista defaults to white
        pl.add_mesh(quad, texture=pv.Texture(rgb), lighting=False)
        pts = np.asarray(quad.points)
        center = pts.mean(0)
        n = np.cross(pts[1] - pts[0], pts[3] - pts[0])
        n /= np.linalg.norm(n)
        pl.camera.parallel_projection = True
        pl.camera.focal_point = center
        pl.camera.position = center + n * 200
        pl.camera.up = (pts[3] - pts[0]) / np.linalg.norm(pts[3] - pts[0])
        pl.camera.parallel_scale = 28
        shot = pl.screenshot(return_img=True)
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToWorld()
        coord.SetValue(*world_marker)
        x, y = coord.GetComputedDoubleDisplayValue(pl.renderer)
        pl.close()
        rows, cols = np.nonzero(shot.sum(2) > 500)
        assert len(rows) > 20, plane
        got = np.array([cols.mean(), shot.shape[0] - rows.mean()])   # (x, y) with y measured from the bottom, like VTK display coords
        assert np.linalg.norm(got - np.array([x, y])) < 4.0, (plane, got, (x, y))


# ----------------------------------------------------------------------------- application workflows

@pytest.fixture
def app_env(qtbot, tmp_path, monkeypatch):
    from braintumor.gui import app as A
    qtbot.addWidget  # (pytest-qt fixture presence check)
    A.apply_theme("light")                                          # deterministic palette regardless of earlier tests / the saved user preference
    msgs = []
    monkeypatch.setattr(A, "err_box", lambda parent, title, msg, details=None: msgs.append((title, msg)))
    monkeypatch.setattr(A.os, "startfile", lambda p: msgs.append(("startfile", str(p))), raising=False)
    state = A.AppState(weights_dir=tmp_path / "weights", history_path=tmp_path / "history.json")
    ph = make_phantom(shape=(72, 80, 64), wt_radii=(14, 11, 9))
    files = save_phantom(ph, tmp_path / "case", "PH_001")
    win = A.MainWindow(state)
    qtbot.addWidget(win)
    win.show()
    qtbot.wait(300)
    yield {"A": A, "win": win, "state": state, "ph": ph, "files": files, "msgs": msgs, "tmp": tmp_path}
    win.close()


def _load_via_upload(env, with_seg=False):
    up = env["win"].pg["upload"]
    for m in MODALITIES:
        up.edits[m].setText(str(env["files"][m]))
    up.seg_edit.setText(str(env["files"]["seg"]) if with_seg else "")
    up.validate()
    return up


def _inject_model(env):
    s = env["state"]
    s.model = ThresholdNet(env["ph"]["data"])
    s.model_info = {"path": "standin.pth", "sha256": "0" * 64, "arch": "stand-in", "n_params": 0, "format": "test", "meta": {}, "card": {}}
    s.cfg.infer.roi, s.cfg.infer.device = (64, 64, 64), "cpu"
    s.model_changed.emit()


def test_starts_without_model_and_gates_pages_until_data_exists(app_env):
    win = app_env["win"]
    assert "No model loaded" in win.pg["dashboard"].c_model.body.text()
    en = [bool(win.nav.item(i).flags() & Qt_enabled()) for i in range(7)]
    assert en == [True, True, False, False, False, False, True]          # Dashboard, Upload, ..., Guide (always available)
    assert not win.pg["analysis"].btn_model.isEnabled()
    up = _load_via_upload(app_env)
    assert up.btn_next.isEnabled() and app_env["state"].volume is not None
    assert bool(win.nav.item(2).flags() & Qt_enabled()) and not bool(win.nav.item(3).flags() & Qt_enabled())
    assert win.pg["analysis"].btn_model.isEnabled() is False      # still no model
    assert win.pg["analysis"].btn_annot.isEnabled() is False      # and no annotation supplied


def Qt_enabled():
    from PyQt6.QtCore import Qt
    return Qt.ItemFlag.ItemIsEnabled


def test_upload_reports_clear_errors_and_keeps_state_clean(app_env):
    up = app_env["win"].pg["upload"]
    for m in ("t1", "t1ce", "t2"):
        up.edits[m].setText(str(app_env["files"][m]))
    up.validate()                                                 # FLAIR missing
    assert not up.btn_next.isEnabled() and app_env["state"].volume is None
    assert "FLAIR" in app_env["msgs"][-1][1] and "ERROR" in up.issues.item(0).text()
    up.edits["flair"].setText(str(app_env["tmp"] / "nope.nii.gz"))
    up.validate()
    assert "not found" in app_env["msgs"][-1][1].lower()


def test_full_workflow_model_run_3d_results_export(app_env, qtbot):
    win, s = app_env["win"], app_env["state"]
    _load_via_upload(app_env)
    _inject_model(env := app_env)
    an = win.pg["analysis"]
    assert an.btn_model.isEnabled()
    win.show_page("analysis")
    with qtbot.waitSignal(s.result_changed, timeout=180_000, raising=False) as blocker:
        an.run_model()
    assert blocker.signal_triggered, f"analysis did not finish: status={an.status.text()!r} messages={app_env['msgs']}"
    res = s.result
    assert res.source == "model" and res.measurements["WT"]["present"]
    truth = app_env["ph"]["truth"]["WT_voxels_volume_mm3"]
    assert abs(res.measurements["WT"]["volume_mm3"] - truth) / truth < 0.05
    assert all(bool(win.nav.item(i).flags() & Qt_enabled()) for i in range(7))
    assert "MODEL PREDICTION" in an.banner.text() and an.ortho.masks is not None
    # slice interaction: clicking the crosshair pixel keeps the voxel; sliders and views stay in sync
    cur = list(an.ortho.cursor)
    r, c = cursor_pixel("axial", an.ortho.vol.shape, cur)
    an.ortho.views["axial"].clicked.emit(r, c)
    assert an.ortho.cursor == cur and an.ortho.sliders["axial"].value() == cur[2]
    an.ortho.views["coronal"].scrolled.emit(1)
    assert an.ortho.cursor[1] == cur[1] + 1 and s.cursor == an.ortho.cursor
    # 3D page
    win.show_page("3d")
    qtbot.wait(600)
    v3 = win.pg["3d"]
    if v3.view.available:
        assert {"WT", "TC", "ET", "feret"} <= set(v3.view.actors)
        v3.c_planes.setChecked(True)
        assert {"plane_axial", "plane_coronal", "plane_sagittal"} <= set(v3.view.actors)
        v3.chk["WT"].setChecked(False)
        assert not v3.view.actors["WT"].GetVisibility()
        assert len(v3.view.screenshot_png()) > 3000
    wt_cell = v3.table.item(0, 0).text()
    assert float(wt_cell) == pytest.approx(res.measurements["WT"]["volume_cm3"], abs=0.06)
    # Results page content
    win.show_page("results")
    html = win.pg["results"].text.toPlainText()
    for needle in ("NOT A MEDICAL DEVICE", "Model validation evidence", "Not validated", "do not establish tumour type"):
        assert needle.lower() in html.lower(), needle
    # Export
    ex = win.pg["export"]
    ex.out.setText(str(app_env["tmp"] / "exports"))
    ex.export()
    out = app_env["tmp"] / "exports" / "PH_001"
    names = sorted(p.name for p in out.iterdir())
    assert any(n.endswith("_seg_pred.nii.gz") for n in names) and any(n.endswith("_WT.stl") for n in names)
    assert "PH_001_report.json" in names and "PH_001_report.html" in names and "PH_001_measurements.csv" in names and "PH_001_slices.png" in names
    if v3.view.available:
        assert "PH_001_3d_view.png" in names
    assert json.loads((out / "PH_001_report.json").read_text())["provenance"]["result_type"] == "model prediction"
    hist = json.loads((app_env["tmp"] / "history.json").read_text())
    assert hist[-1]["case"] == "PH_001" and hist[-1]["evidence"] == "Not validated"
    # the first-use checklist followed the whole workflow
    dash = win.pg["dashboard"]
    assert dash.next_step() is None and all(done for _, done in dash.guide_steps())
    # the visual results dashboard shows the same numbers as the measurement table
    rp = win.pg["results"]
    assert float(rp.k["WT"].value.text()) == pytest.approx(res.measurements["WT"]["volume_cm3"], abs=0.06)
    assert rp.bars.values["WT"] == pytest.approx(res.measurements["WT"]["volume_cm3"], abs=0.06) and rp.comp.parts
    assert "model prediction" in rp.chip_type.text().lower() and "Not validated" in rp.chip_evid.text()
    assert ex.notice.isVisibleTo(ex) and "Exported" in ex.notice.text()


def test_annotation_mode_labels_result_as_annotation(app_env, qtbot):
    win, s = app_env["win"], app_env["state"]
    _load_via_upload(app_env, with_seg=True)
    an = win.pg["analysis"]
    assert an.btn_annot.isEnabled() and not an.btn_model.isEnabled()
    with qtbot.waitSignal(s.result_changed, timeout=60_000, raising=False) as blocker:
        an.run_annotation()
    assert blocker.signal_triggered, f"annotation analysis did not finish: status={an.status.text()!r} messages={app_env['msgs']}"
    assert s.result.source == "external_mask" and "SUPPLIED ANNOTATION" in an.banner.text()
    assert "annotation" in json.dumps(__import__("braintumor.report", fromlist=["x"]).build_report(s.result)["provenance"])


def test_cancel_stops_the_analysis_cleanly(app_env, qtbot):
    import time
    import torch
    win, s = app_env["win"], app_env["state"]
    _load_via_upload(app_env)

    class Slow(torch.nn.Module):
        def forward(self, x):
            time.sleep(0.4)
            return torch.zeros(x.shape[0], 3, *x.shape[2:])
    s.model, s.model_info = Slow(), {"path": "slow", "sha256": "0" * 64, "arch": "slow", "n_params": 0, "format": "t", "meta": {}, "card": {}}
    s.cfg.infer.roi, s.cfg.infer.device, s.cfg.infer.overlap = (32, 32, 32), "cpu", 0.0
    s.model_changed.emit()
    an = win.pg["analysis"]
    an.run_model()
    qtbot.waitUntil(lambda: an.worker is not None and an.worker.isRunning() and an.btn_cancel.isEnabled(), timeout=10_000)
    qtbot.wait(900)
    with qtbot.waitSignal(an.worker.failed, timeout=30_000):
        an.btn_cancel.click()
    qtbot.wait(300)
    assert s.result is None and any("cancel" in m[1].lower() for m in app_env["msgs"] if m[0] == "Analysis stopped")


def test_dashboard_shows_checkpoint_and_its_evidence_level(qtbot, tmp_path, monkeypatch):
    from braintumor.gui import app as A
    monkeypatch.setattr(A, "err_box", lambda *a, **k: None)
    wdir = tmp_path / "weights"
    ck = save_checkpoint(wdir / "m.pth", build_model("segresnet"), "segresnet", {"note": "random weights for a UI test"})
    state = A.AppState(weights_dir=wdir, history_path=tmp_path / "h.json")
    win = A.MainWindow(state)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitUntil(lambda: state.model is not None, timeout=20_000)             # exactly one checkpoint -> auto-loaded
    t = win.pg["dashboard"].c_model.body.text()
    assert "m.pth" in t and "Not validated" in t and "segresnet" in t
    update_card(ck, evaluation={"evidence_level": "Experimental / preliminary", "why": ["pre-specified acceptance criteria not met"], "n_test": 56, "split": "test",
                                "summary": {"WT": {"dice": 0.89, "dice_ci95": [0.86, 0.91], "hd95_median_mm": 4.1, "missed_rate": 0.0}}})
    state.load_model(str(ck))
    t = win.pg["dashboard"].c_model.body.text()
    assert "Experimental / preliminary" in t and "acceptance criteria not met" in t and "0.89" in t
    assert "Experimental / preliminary" in win.evid.text()
    win.close()


def test_in_app_guidance_tooltips_guide_page_and_checklist(app_env):
    win, s = app_env["win"], app_env["state"]
    dash = win.pg["dashboard"]
    assert not any(done for _, done in dash.guide_steps()) and "Load a model" in dash.next_step()      # nothing done yet; first step suggested
    up = _load_via_upload(app_env)
    steps = dash.guide_steps()
    assert steps[1][1] and "Load a model" in dash.next_step()                       # scan validated, but no model -> the next useful step is loading one
    # every important control explains itself
    an, ex = win.pg["analysis"], win.pg["export"]
    for w in (up.btn_load, up.btn_next, up.seg_edit.parent().findChildren(type(up.btn_load))[0], an.mod, an.op, an.tta, an.minc, an.btn_model, an.btn_annot,
              an.btn_cancel, *an.chk.values(), *ex.items.values(), win.pg["3d"].c_feret, win.pg["3d"].c_planes, win.pg["3d"].smooth):
        assert w.toolTip().strip(), w
    assert "Load a model" in an.btn_model.toolTip()                                  # disabled button says WHY
    # Guide page explains modalities, metrics and the three kinds of certainty
    g = win.pg["guide"].text.toPlainText()
    for needle in ("T1ce", "FLAIR", "skull-stripped", "Dice (DSC)", "HD95", "Surface Dice", "Model confidence", "Segmentation accuracy", "Clinical certainty",
                   "No number here is a diagnosis", "Not validated", "co-registered"):
        assert needle in g, needle
    from PyQt6.QtWidgets import QLabel
    assert any("NOT accuracy" in l.text() for l in win.pg["results"].findChildren(QLabel))


def test_welcome_walkthrough_is_available_and_suppressible(app_env, monkeypatch):
    from braintumor.gui.help_content import WELCOME_STEPS
    win = app_env["win"]
    shown = []
    monkeypatch.setattr(app_env["A"].QMessageBox, "exec", lambda self: shown.append(self.text()) or 0)
    win.show_welcome()                                                               # suppressed by BRAINTUMOR_NO_WELCOME (set in conftest)
    assert shown == []
    win.show_welcome(force=True)
    assert len(shown) == 1 and all(t in shown[0] for t, _ in WELCOME_STEPS) and "NOT A MEDICAL DEVICE" in shown[0]


def test_dashboard_reports_training_datasets_and_split_of_the_loaded_model(qtbot, tmp_path, monkeypatch):
    from braintumor.gui import app as A
    monkeypatch.setattr(A, "err_box", lambda *a, **k: None)
    ck = save_checkpoint(tmp_path / "w" / "m.pth", build_model("segresnet"), "segresnet")
    update_card(ck, datasets=["brats2020"], manifest_method="legacy_notebook_random.Random(42)_shuffle_70/15/15")
    state = A.AppState(weights_dir=tmp_path / "w", history_path=tmp_path / "h.json")
    win = A.MainWindow(state)
    qtbot.addWidget(win)
    qtbot.waitUntil(lambda: state.model is not None, timeout=20_000)
    t = win.pg["dashboard"].c_model.body.text()
    assert "Trained on" in t and "brats2020" in t and "legacy_notebook" in t and "segresnet" in t
    win.close()


# ----------------------------------------------------------------------------- upload page: auto-fill, drag and drop, case ids

def test_case_id_handles_brats_2020_and_2023_names():
    from braintumor.gui.app import case_id_from
    assert case_id_from("D:/x/BraTS20_Training_001_t1.nii.gz") == "BraTS20_Training_001"
    assert case_id_from("D:/x/BraTS-GLI-00000-000-t1n.nii.gz") == "BraTS-GLI-00000-000"
    assert case_id_from("PH_001_t1.nii.gz") == "PH_001" and case_id_from("scan.nii") == "scan" and case_id_from("t1.nii.gz") == "t1"


def test_autofill_clears_the_previous_cases_label_map(app_env):
    """Regression: a label map left over from case A (different grid) made case B fail with 'Segmentation grid ... does not match'."""
    up = app_env["win"].pg["upload"]
    tmp = app_env["tmp"]
    a = save_phantom(make_phantom(shape=(72, 80, 64)), tmp / "A", "CASE_A")                      # has a label map
    b = save_phantom(make_phantom(shape=(60, 66, 50), wt_radii=(9, 8, 7)), tmp / "B", "CASE_B", with_seg=False)
    up.autofill_from(str(tmp / "A"))
    assert up.seg_edit.text().endswith("CASE_A_seg.nii.gz") and up.edits["t1"].text().endswith("CASE_A_t1.nii.gz")
    found, missing = up.autofill_from(str(tmp / "B"))
    assert set(found) == set(MODALITIES) and missing == []
    assert up.seg_edit.text() == ""                                                              # the stale label map is gone
    assert all("CASE_B" in e.text() for e in up.edits.values())
    up.validate()
    assert app_env["state"].volume is not None and app_env["state"].volume.shape == (60, 66, 50) and app_env["state"].labels is None
    assert not [m for m in app_env["msgs"] if m[0] == "Input rejected"] and up.btn_next.isEnabled()


def test_autofill_reports_missing_modalities(app_env):
    up = app_env["win"].pg["upload"]
    f = save_phantom(make_phantom(), app_env["tmp"] / "partial", "P_1", with_seg=False)
    f["flair"].unlink()
    found, missing = up.autofill_from(str(app_env["tmp"] / "partial"))
    assert missing == ["FLAIR"] and "FLAIR" in up.notice.text() and up.notice.property("tone") == "warning"


def test_dropping_files_and_folders_on_the_upload_page(app_env):
    up = app_env["win"].pg["upload"]
    files = app_env["files"]
    up.assign_paths([str(files[k]) for k in ("flair", "t2", "t1ce", "t1", "seg")])             # loose files in any order are sorted by their name token
    assert [up.edits[m].text() for m in MODALITIES] == [str(files[m]) for m in MODALITIES] and up.seg_edit.text() == str(files["seg"])
    assert all(up.cards[m].property("state") == "ready" for m in MODALITIES)
    for m in MODALITIES:
        up.edits[m].setText("")
    up.seg_edit.setText("")
    up.assign_paths([str(files["t1"].parent)])                                                   # a whole case folder
    assert all(up.edits[m].text() for m in MODALITIES) and up.seg_edit.text() == str(files["seg"])
    odd = app_env["tmp"] / "mystery" / "scan_x.nii.gz"                                           # nothing recognisable -> explained, not silent
    odd.parent.mkdir()
    odd.write_bytes(files["t1"].read_bytes())
    up.assign_paths([str(odd)])
    assert up.notice.isVisibleTo(up) and "scan_x.nii.gz" in up.notice.text() and up.notice.property("tone") == "warning"


# ----------------------------------------------------------------------------- theme, viewer tools, chrome

def test_theme_toggle_switches_palette_and_survives_every_page(app_env, qtbot, monkeypatch):
    from braintumor.gui.style import THEME, pal
    saved = {}

    class FakeSettings:                                                                           # never touch the user's real saved preference from a test
        def __init__(self, *a):
            pass

        def value(self, key, default=None, type=None):
            return saved.get(key, default)

        def setValue(self, key, v):
            saved[key] = v
    monkeypatch.setattr(app_env["A"], "QSettings", FakeSettings)
    win = app_env["win"]
    assert THEME.name == "light" and pal().name == "light"
    win.toggle_theme()
    assert saved["theme"] == "dark"
    assert THEME.name == "dark" and pal().name == "dark" and pal().viewer == "#05080c" and "#0d151d" in app_env["A"].QApplication.instance().styleSheet()
    for key in ("dashboard", "upload", "analysis", "3d", "results", "export", "guide"):         # every page renders in the dark theme without error
        win.pg[key].grab()
    win.toggle_theme()
    assert THEME.name == "light" and saved["theme"] == "light" and "#f2f5f9" in app_env["A"].QApplication.instance().styleSheet()


def test_slice_view_zoom_pan_window_level_and_layouts(app_env, qtbot):
    from braintumor.gui.widgets import OrthoViewer
    ov = OrthoViewer()
    qtbot.addWidget(ov)
    ov.resize(900, 360)
    ov.show()
    rng = np.random.default_rng(1)
    vol = rng.uniform(1, 100, (30, 34, 26)).astype(np.float32)
    ov.set_data(vol, None)
    qtbot.wait(50)
    base = ov.win
    v = ov.views["axial"]
    assert v.zoom == 1.0 and v._geometry() is not None
    from PyQt6.QtCore import QPointF
    v.set_zoom(4.0, QPointF(v.width() / 2, v.height() / 2))                                       # zoom about the pointer, capped and reversible
    assert v.zoom == 4.0
    v.set_zoom(100.0)
    assert v.zoom <= 16.0
    ov.reset_views()
    assert v.zoom == 1.0 and (v.pan.x(), v.pan.y()) == (0.0, 0.0)
    v.window_drag.emit(40.0, 0.0)                                                                 # wider window
    assert ov.win[1] - ov.win[0] > base[1] - base[0]
    level_before = (ov.win[0] + ov.win[1]) / 2
    v.window_drag.emit(0.0, -30.0)                                                                # drag up = brighter picture = lower level
    assert (ov.win[0] + ov.win[1]) / 2 < level_before
    ov.reset_window()
    assert ov.win == base
    seen = []
    ov.layout_changed.connect(seen.append)
    v.double_clicked.emit()                                                                       # double-click maximises that view, again restores
    assert ov.layout_mode == "focus" and ov.focus_plane == "axial"
    v.double_clicked.emit()
    assert ov.layout_mode == "grid" and seen == ["focus", "grid"]
    ov.set_tool("pan")
    assert all(x.tool == "pan" for x in ov.views.values())
    ov.set_smooth(True)
    ov.set_scale_bar(False)
    assert v.smooth and not v.show_scale
    for x in ov.views.values():
        x.grab()


def test_chrome_shows_case_model_evidence_and_locks_unavailable_pages(app_env):
    win = app_env["win"]
    assert win.chip_case.text() == "No scan" and win.chip_model.text() == "No model"
    assert "Load" in win.nav.item(2).toolTip() or "scan" in win.nav.item(2).toolTip().lower()      # a locked page says why
    _load_via_upload(app_env)
    assert win.chip_case.text() == "Case: PH_001"
    assert win.nav.item(1).data(app_env["A"].NAV_STATE_ROLE) == "done" and win.nav.item(3).data(app_env["A"].NAV_STATE_ROLE) == "locked"
    assert win.windowTitle().startswith("Brain MRI Tumour Analysis")
    win.show_page("dashboard")
    win._shortcut_page("results")                                                                 # Ctrl+4-style jump: a locked page stays locked ...
    assert win.stack.currentIndex() == 0
    win._shortcut_page("analysis")                                                                # ... an available one opens
    assert win.stack.currentIndex() == 2 and win.crumb_now.text() == "Analysis"


def test_unified_model_loads_and_its_tumour_type_is_shown(app_env, tmp_path, qtbot):
    from braintumor.unified.net import UnifiedNet, member_payload, save_bundle
    net = UnifiedNet()
    path = save_bundle(tmp_path / "unified_bundle.pth", [member_payload(net, seg_kwargs=net.seg_kwargs)])
    win, s = app_env["win"], app_env["state"]
    s.load_model(str(path))
    assert s.model_info["arch"] == "segresnet_unified" and s.evidence_level() == "Not validated"
    qtbot.wait(100)
    _load_via_upload(app_env, with_seg=True)
    with qtbot.waitSignal(s.result_changed, timeout=60_000, raising=False):
        win.pg["analysis"].run_annotation()
    rp = win.pg["results"]
    assert rp.chip_class.isHidden()                                       # an annotation has no predicted type
    res = s.result
    res.classification = {"label": "meningioma", "argmax": "meningioma", "probabilities": {"glioma": 0.04, "meningioma": 0.92, "metastasis": 0.04},
                          "unsure_reasons": [], "channels_used": ["t1", "t1ce", "flair"], "n_members": 1, "tta": "flips", "temperature": 1.0}
    s.set_result(res)
    assert not rp.chip_class.isHidden() and "meningioma 92%" in rp.chip_class.text()
    assert "Tumour type (research prediction)" in rp.text.toHtml() or "Tumour type (research prediction)" in rp.text.toPlainText()

def test_dashboard_accepts_a_card_without_confidence_intervals(app_env):
    """The unified model's card reports Dice only: the Dashboard must show it, not crash."""
    s, win = app_env["state"], app_env["win"]
    _inject_model(app_env)
    s.model_info["card"] = {"evaluation": {"evidence_level": "Experimental (held-out test, same collections)", "why": ["note"], "n_test": 373,
                                           "summary": {"WT": {"dice": 0.8135, "hd95_median_mm": None}}}, "datasets": ["a"], "manifest_method": "cv"}
    page = win.pg["dashboard"]
    page.refresh()
    body = page.c_model.body.text()
    assert "WT: Dice 0.8135" in body and "373 test exams" in body and "None" not in body
