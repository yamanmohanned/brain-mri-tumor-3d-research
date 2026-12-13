"""Static, publication-style 3D overview (tumour inside the brain) with its dimensions. Needs no OpenGL, so it works in Colab and in reports.

All geometry is in the scan's physical space (millimetres, RAS+): the surfaces are the same marching-cubes meshes the measurements are taken from,
the dimension line joins the two points whose distance IS the reported longest diameter, and the three axes are equally scaled.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from .mesh import brain_shell_mask, mask_to_mesh
from .pipeline import AnalysisResult

COLOURS = {"WT": (0.20, 0.80, 0.30, 0.22), "TC": (0.95, 0.25, 0.25, 0.55), "ET": (0.90, 0.75, 0.00, 0.95)}
BRAIN = (0.62, 0.66, 0.72, 0.07)
VIEWS = (("From above  (front is up, patient's right on the right)", 90, -90), ("From behind  (patient's right on the right)", 0, -90),
         ("From the patient's right  (front is on the right)", 0, 0), ("Oblique", 22, -52))


def _brain_mesh(res: AnalysisResult):
    names = res.volume.get("modalities", [])
    if "t1" in names:
        mesh = mask_to_mesh(brain_shell_mask(res.prep.raw_work[list(names).index("t1")]), res.work_affine, step_size=4)
        if mesh is not None:
            return mesh
    return res.brain_mesh


def _shade(triangles: np.ndarray, colours: np.ndarray, elev: float, azim: float) -> np.ndarray:
    """Headlight (Lambert) shading for one view, so surfaces read as solid shapes. Alpha is left unchanged."""
    e, a = np.radians(elev), np.radians(azim)
    light = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]) + np.array([0.25, -0.25, 0.35])
    light /= np.linalg.norm(light)
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    out = colours.copy()
    out[:, :3] *= (0.45 + 0.55 * np.abs(n @ light))[:, None]
    return out


def render_overview(res: AnalysisResult, path: str | Path | None = None, *, dpi: int = 140) -> bytes:
    """PNG bytes of a 2 x 2 view of the brain surface, the tumour regions and the longest diameter; also written to ``path`` when given."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    brain = _brain_mesh(res)
    surfaces = []                                                      # one collection, so depth sorting is correct across structures
    if brain is not None:
        surfaces.append((brain.vertices[brain.faces], BRAIN))
    for region in ("WT", "TC", "ET"):
        mesh = res.meshes.get(region)
        if mesh is not None and len(mesh.faces):
            faces = mesh.faces if len(mesh.faces) <= 20000 else mesh.faces[:: len(mesh.faces) // 20000 + 1]
            surfaces.append((mesh.vertices[faces], COLOURS[region]))
    if not surfaces:
        raise ValueError("nothing to draw: no brain surface and no tumour mesh")
    triangles = np.concatenate([s for s, _ in surfaces])
    colours = np.concatenate([np.tile(c, (len(s), 1)) for s, c in surfaces])
    points = triangles.reshape(-1, 3)
    lo, hi = points.min(0), points.max(0)
    mid, half = (lo + hi) / 2, float((hi - lo).max()) / 2 * 1.02

    key = "TC" if res.measurements.get("TC", {}).get("present") else "WT"
    meas = res.measurements.get(key, {})
    ends = meas.get("max_diameter_endpoints_mm")

    fig = Figure(figsize=(11, 11.6), dpi=dpi)
    for n, (title, elev, azim) in enumerate(VIEWS, 1):
        ax = fig.add_subplot(2, 2, n, projection="3d")
        ax.add_collection3d(Poly3DCollection(triangles, facecolors=_shade(triangles, colours, elev, azim), edgecolors="none"))
        if ends:
            p = np.asarray(ends)
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color="black", linewidth=1.6, marker="o", markersize=3, zorder=10)
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_box_aspect((1, 1, 1), zoom=1.2 if n < 4 else 1.05)
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")
        ax.set_xlabel("R (mm)", fontsize=7)
        ax.set_ylabel("A (mm)", fontsize=7)
        ax.set_zlabel("S (mm)", fontsize=7)
        ax.tick_params(labelsize=6)
        if n < 4:                                                     # straight-on view: the axis pointing at the viewer carries no information
            hidden = ("z", "y", "x")[n - 1]
            getattr(ax, f"set_{hidden}ticks")([])
            getattr(ax, f"set_{hidden}label")("")
        ax.set_title(title, fontsize=9)

    lines = [f"Case {res.case_id}" + ("" if res.source == "model" else "  (supplied annotation)")]
    for region, name in (("WT", "Whole tumour"), ("TC", "Tumour core"), ("ET", "Enhancing")):
        m = res.measurements.get(region, {})
        if m.get("present") and "max_diameter_mm" in m:
            lines.append(f"{name}: {m['volume_cm3']:.1f} cm3, longest {m['max_diameter_mm']:.0f} mm, "
                         f"L x W x H {m['length_mm']:.0f} x {m['width_mm']:.0f} x {m['height_mm']:.0f} mm")
        else:
            lines.append(f"{name}: absent")
    if res.classification:
        c = res.classification
        lines.append(f"Predicted type (research, unreliable on new sources): {c['label']}")
    if ends:
        lines.append(f"Black line: longest diameter of the {'tumour core' if key == 'TC' else 'whole tumour'}")
    fig.text(0.02, 0.992, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace")
    fig.legend(handles=[Patch(color=COLOURS[r][:3], label=t) for r, t in (("WT", "Whole tumour (incl. oedema)"), ("TC", "Tumour core"), ("ET", "Enhancing"))]
               + [Patch(color=BRAIN[:3], label="Brain surface")], loc="upper right", fontsize=8)
    fig.text(0.5, 0.005, "Research prototype - model output, not confirmed anatomy.", ha="center", fontsize=8, color="#a00")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.87, wspace=0.02, hspace=0.04)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    data = buf.getvalue()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
    return data
