"""SYNTHETIC miniature of the unified experiment's inputs (glioma folder + split, cleaned meningioma/metastasis folders + manifest). Not MRI data."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from braintumor.splits import save_manifest
from tests.phantom import make_phantom

SUFFIX = ("t1n", "t1c", "t2w", "t2f")
SHAPE = (40, 40, 36)


def _write(folder: Path, cid: str, ph: dict, seg_name: str, binary: bool = False) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(SUFFIX):
        nib.save(nib.Nifti1Image(ph["data"][i], ph["affine"]), str(folder / f"{cid}-{s}.nii.gz"))
    seg = np.where(ph["seg"] == 4, 3, ph["seg"]).astype(np.uint8)                          # BraTS 2023: ET = 3
    if binary:
        seg = (seg > 0).astype(np.uint8)
    nib.save(nib.Nifti1Image(seg, ph["affine"]), str(folder / f"{cid}-{seg_name}.nii.gz"))


def _phantom(seed: int):
    rng = np.random.default_rng(seed)
    return make_phantom(SHAPE, (1, 1, 1), "ras", tuple(rng.uniform(6, 9, 3)), center_frac=tuple(rng.uniform(0.4, 0.6, 3)), seed=seed)


def make_inputs(root: Path) -> dict:
    root = Path(root)
    glioma_cases, glioma_records, splits = {}, [], {"train": [], "val": [], "test": []}
    roles = ["train"] * 4 + ["val"] * 5 + ["test"] * 2
    for n, role in enumerate(roles):
        cid = f"BraTS-GLI-{n:05d}-000"
        folder = root / "glioma" / cid
        _write(folder, cid, _phantom(100 + n), "seg")
        glioma_cases[cid] = {"id": cid, "image": [str(folder / f"{cid}-{s}.nii.gz") for s in SUFFIX], "label": str(folder / f"{cid}-seg.nii.gz"),
                             "ncr": 1, "ed": 2, "et": 3}
        glioma_records.append({"id": cid, "patient": cid.rsplit("-", 1)[0], "gt_WT_cm3": 1.0 + n / 10, "problems": []})
        splits[role].append(cid)
    split_path = root / "patient_split.json"
    save_manifest(split_path, splits, method="synthetic", seed=42, dataset="synthetic")

    records, assignment = [], {}
    for cls, source, prefix in (("meningioma", "BraTS-MEN", "BraTS-MEN-"), ("metastasis", "UCSF", "UCSF-")):
        for n in range(7 if cls == "metastasis" else 6):
            cid = f"{prefix}{n:05d}-000"
            enhancing_only = cls == "metastasis" and n == 6
            _write(root / "clean" / cls / cid, cid, _phantom(200 + n + (50 if cls == "metastasis" else 0)), "enhancing" if enhancing_only else "seg", enhancing_only)
            records.append({"id": cid, "patient": cid.rsplit("-", 1)[0], "class": cls, "source": source, "status": "ok", "t2_synthetic": cls == "metastasis",
                            "labels": "enhancing_only" if enhancing_only else "regions", "tumour_cm3": 1.0})
            assignment[cid] = "test" if n == 5 else f"fold{n % 6}"
    clean_path = root / "clean_manifest.json"
    clean_path.write_text(json.dumps({"records": records, "assignment": assignment}), encoding="utf-8")
    return {"glioma_cases": glioma_cases, "glioma_records": glioma_records, "split": split_path, "clean_manifest": clean_path, "clean_root": root / "clean"}
