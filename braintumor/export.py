"""Export masks (NIfTI on the ORIGINAL scan grid), meshes, reports and images."""
from __future__ import annotations

import base64
import csv
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from . import REGIONS
from .mesh import export_mesh, smooth_mesh
from .pipeline import AnalysisResult
from .render3d import render_overview
from .report import build_report, measurements_rows, render_html
from .viz import save_slices_png

log = logging.getLogger("braintumor.export")
ALL_ITEMS = ("mask", "meshes", "report", "csv", "images")


def et_value(res: AnalysisResult) -> int:
    """The enhancing-tumour integer of the convention the result belongs to: 3 (BraTS 2023: unified and 2023-trained models, or a supplied
    2023 label map), otherwise 4 (BraTS 2020/2021)."""
    if res.config.get("label_et"):
        return int(res.config["label_et"])
    info = res.model_info or {}
    datasets = (info.get("card") or {}).get("datasets", [])
    return 3 if info.get("unified") or any("2023" in str(d) for d in datasets) else 4


def labels_from_masks(masks: dict, et: int = 4) -> np.ndarray:
    """BraTS-convention label volume: 2 = oedema (WT only), 1 = core without ET, ``et`` = enhancing tumour."""
    lab = np.zeros(masks["WT"].shape, np.uint8)
    lab[masks["WT"]] = 2
    lab[masks["TC"]] = 1
    lab[masks["ET"]] = et
    return lab


def mask_on_original_grid(res: AnalysisResult) -> np.ndarray:
    """Label volume resampled (nearest neighbour; exact reorientation when no resampling was needed) to the scan's own grid."""
    return res.prep.grid.to_orig(labels_from_masks(res.masks, et_value(res)), order=0).astype(np.uint8)


def save_nifti_mask(res: AnalysisResult, path: Path) -> Path:
    lab = mask_on_original_grid(res)
    img = nib.Nifti1Image(lab, res.prep.grid.orig_affine)
    img.set_qform(res.prep.grid.orig_affine, code=2)
    img.set_sform(res.prep.grid.orig_affine, code=2)
    img.header.set_data_dtype(np.uint8)
    nib.save(img, str(path))
    return path


def export_all(res: AnalysisResult, out_dir: str | Path, items=ALL_ITEMS, mesh_format: str = "stl", smooth_iterations: int = 0,
               overwrite: bool = False, extra_images: dict | None = None) -> dict:
    """Write the selected outputs. Never overwrites existing files unless ``overwrite``; returns {item: [paths]}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cid = res.case_id
    written: dict[str, list[str]] = {}

    def target(name: str) -> Path:
        p = out / name
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (choose another folder or enable overwrite)")
        return p

    if "mask" in items:
        written["mask"] = [str(save_nifti_mask(res, target(f"{cid}_seg_{'pred' if res.source == 'model' else 'annot'}.nii.gz")))]
    if "meshes" in items:
        written["meshes"] = []
        notes = {}
        for r in REGIONS:
            m = res.meshes.get(r)
            if m is None:
                continue
            if smooth_iterations:
                m, rep = smooth_mesh(m, smooth_iterations)
                notes[r] = rep
            written["meshes"].append(str(export_mesh(m, target(f"{cid}_{r}.{mesh_format}"))))
        if notes:
            (out / f"{cid}_mesh_smoothing.json").write_text(json.dumps(notes, indent=2))
        (out / f"{cid}_mesh_readme.txt").write_text(
            "Mesh vertices are in scanner RAS+ millimetres (x=right, y=anterior, z=superior) taken from the scan affine. "
            "STL/OBJ/PLY carry no coordinate-system tag; import into viewers accordingly (e.g. 3D Slicer expects LPS for some formats).\n"
            + ("Meshes were smoothed (Taubin, volume rescaled); see the smoothing json for displacement.\n" if smooth_iterations
               else "Meshes are unsmoothed marching-cubes surfaces of the binary mask.\n"))
    rep, overview = None, None
    if "report" in items or "csv" in items:
        rep = build_report(res)
    if "images" in items or "report" in items:
        try:                                    # an illustration must never stop the export of the results themselves
            overview = render_overview(res)
        except Exception as exc:
            log.warning("3D overview not rendered: %s", exc)
    if "report" in items:
        jp, hp = target(f"{cid}_report.json"), target(f"{cid}_report.html")
        jp.write_text(json.dumps(rep, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
        picture = {"overview_png_base64": base64.b64encode(overview).decode("ascii")} if overview else {}
        hp.write_text(render_html({**rep, **picture}), encoding="utf-8")
        written["report"] = [str(jp), str(hp)]
    if "csv" in items:
        rows = measurements_rows(res)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case_id", "region", "result_type"), k))
        p = target(f"{cid}_measurements.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        written["csv"] = [str(p)]
    if "images" in items:
        p = target(f"{cid}_slices.png")
        bg = res.prep.raw_work[res.volume["modalities"].index("flair")]
        save_slices_png(p, bg, res.masks, title=f"{cid} - FLAIR", opacity=0.45)
        written["images"] = [str(p)]
        if overview:
            q = target(f"{cid}_3d_overview.png")
            q.write_bytes(overview)
            written["images"].append(str(q))
        for name, png in (extra_images or {}).items():
            q = target(f"{cid}_{name}.png")
            q.write_bytes(png)
            written["images"].append(str(q))
    return written
