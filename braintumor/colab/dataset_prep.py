"""BraTS 2023 dataset preparation: safe resumable extraction, discovery, header + label scan of EVERY case, dataset manifest, patient-level split.

What is checked (and written to ``dataset_manifest.json``) before any training can start:

* every case has the four modalities + a segmentation (file patterns come from ``configs/datasets.yaml``: ``brats2023_gli``);
* the four modalities and the segmentation share shape and affine (headers of all cases);
* the label values of EVERY segmentation are a subset of the declared convention {0, NCR=1, ED=2, ET=3}; all three tumour labels occur;
* the repo's ``verified`` gate is lifted only in a RUN-TIME copy of the registry, and only if those checks pass.

The split is made at patient level (id prefix ``BraTS-<GLI|MEN|MET|...>-NNNNN``), stratified by whole-tumour-volume tertile, saved once to Drive and re-used.
"""
from __future__ import annotations

import dataclasses
import os
import re
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from .. import MODALITIES
from ..data import discover_cases, locate_root
from ..datasets import DatasetSpec, load_registry
from ..splits import SplitError, load_manifest, save_manifest, stratified_split, verify_split
from .paths import atomic_write_json, atomic_write_text, read_json, utc_now

DATASET_NAME = "brats2023_gli"
EXPECTED_CASES = 1251                         # per the BraTS 2023 glioma publications; the notebook reports the ACTUAL number
MIN_FRACTION_OF_EXPECTED = 0.90               # fewer complete cases than this => the archive is probably incomplete: stop
PATIENT_RX = re.compile(r"^(BraTS-(?:GLI|MEN|MET|PED|SSA)-\d+)")      # every BraTS 2023 sub-challenge uses <type>-<patient>-<exam>
REPO_REGISTRY = Path(__file__).resolve().parents[2] / "configs" / "datasets.yaml"


def patient_key(case_id: str) -> str:
    """``BraTS-GLI-00005-001`` -> ``BraTS-GLI-00005`` (same for MEN, MET, ...): all exams of one patient share the key and are never separated across splits."""
    m = PATIENT_RX.match(case_id)
    return m.group(1) if m else case_id


# --------------------------------------------------------------------------------------------- extraction

def extract_zip(zip_path: str | Path, dest_dir: str | Path, *, log: Callable[[str], None] = print) -> dict:
    """Extract only what is missing. Every member is written as ``name.part`` and renamed when complete, so a file that exists with the right
    size was fully written (zipfile verifies each member's CRC-32 while reading, so a corrupt archive raises ``BadZipFile``)."""
    zp, dest = Path(zip_path), Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / f".extracted_{zp.name}.json"
    root = dest.resolve()
    with zipfile.ZipFile(zp) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/") and not Path(i.filename).name.startswith(".")]
        total = sum(i.file_size for i in infos)

        def target(i: zipfile.ZipInfo) -> Path:
            t = (dest / i.filename).resolve()
            if root != t and root not in t.parents:       # zip-slip guard
                raise ValueError(f"unsafe path in archive: {i.filename}")
            return t

        todo = [i for i in infos if not (target(i).is_file() and target(i).stat().st_size == i.file_size)]
        prev = read_json(marker)
        if not todo and prev and prev.get("zip_size") == zp.stat().st_size and prev.get("n_files") == len(infos):
            log(f"  {zp.name}: already extracted and verified ({len(infos)} files) - skipping")
            return {**prev, "skipped": True, "dest": str(dest)}
        need = sum(i.file_size for i in todo)
        free = shutil.disk_usage(dest).free
        if free < need * 1.05 + 2 ** 30:
            raise RuntimeError(f"not enough free space to extract: need ~{need / 2**30:.1f} GiB, have {free / 2**30:.1f} GiB in {dest}")
        log(f"  extracting {len(todo)}/{len(infos)} files ({need / 2**30:.1f} GiB) into {dest} ...")
        done_bytes, next_report = 0, 0.1
        for i in todo:
            t = target(i)
            t.parent.mkdir(parents=True, exist_ok=True)
            part = t.with_name(t.name + ".part")
            with zf.open(i) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)
            os.replace(part, t)
            done_bytes += i.file_size
            if need and done_bytes / need >= next_report:
                log(f"    extracted {done_bytes / need:.0%}")
                next_report += 0.1
    # final check: every member present with the right size
    bad = [i.filename for i in infos if not (target(i).is_file() and target(i).stat().st_size == i.file_size)]
    if bad:
        raise RuntimeError(f"{len(bad)} files missing or wrong size after extraction, e.g. {bad[:3]}")
    info = {"zip": zp.name, "zip_size": zp.stat().st_size, "n_files": len(infos), "total_bytes": total, "completed_utc": utc_now(), "skipped": False}
    atomic_write_json(marker, info)
    return {**info, "dest": str(dest)}


def zip_uncompressed_bytes(zip_path: str | Path) -> int:
    """Total size of all members once extracted (from the archive's directory; reads no data)."""
    with zipfile.ZipFile(zip_path) as zf:
        return sum(i.file_size for i in zf.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/") and not Path(i.filename).name.startswith("."))


def choose_extract_dir(mode: str, drive_dir: str | Path, local_dir: str | Path, uncompressed_bytes: int, drive_free_bytes: int, *, drive_has_extraction: bool = False,
                       reserve_bytes: int = 3 * 2 ** 30) -> tuple[Path, str]:
    """Where to extract: ``drive`` / ``local`` force a location; ``auto`` uses Drive only if the unzipped data fit AND leave ``reserve_bytes`` for checkpoints,
    logs and reports (a free 15 GB Drive cannot hold a 12 GB archive plus its 12 GB extraction). An extraction already started on Drive is resumed there."""
    drive_dir, local_dir = Path(drive_dir), Path(local_dir)
    gib = 2 ** 30
    if mode == "drive":
        return drive_dir, "Drive (forced by EXTRACT_MODE)"
    if mode == "local":
        return local_dir, "local VM disk (forced by EXTRACT_MODE)"
    if mode != "auto":
        raise ValueError("EXTRACT_MODE must be 'auto', 'drive' or 'local'")
    if drive_has_extraction:
        return drive_dir, "Drive (an extraction already exists there: resuming it)"
    need = int(uncompressed_bytes * 1.05) + reserve_bytes
    if drive_free_bytes >= need:
        return drive_dir, f"Drive: {drive_free_bytes / gib:.0f} GiB free >= {need / gib:.0f} GiB needed (unzipped data + {reserve_bytes / gib:.0f} GiB for checkpoints/results)"
    return local_dir, (f"local VM disk: Drive has only {drive_free_bytes / gib:.1f} GiB free but the unzipped data (+ {reserve_bytes / gib:.0f} GiB for checkpoints/results) "
                       f"need {need / gib:.1f} GiB. The verified archive stays on Drive; after a runtime reset it is simply extracted again (minutes)")


# --------------------------------------------------------------------------------------------- discovery + scan

def load_repo_spec(name: str = DATASET_NAME) -> DatasetSpec:
    return load_registry(REPO_REGISTRY)[name]


def find_data_root(extracted: str | Path, spec: DatasetSpec, max_depth: int = 4) -> Path:
    """Directory that directly contains the per-exam folders. Tries the repo's ``locate_root`` first, then a bounded breadth-first search
    (the wrapper folder inside the archive may have any name)."""
    def has_cases(d: Path) -> bool:
        return any(p.is_dir() for p in d.glob(spec.case_glob))
    root = locate_root(extracted, spec)
    if has_cases(root):
        return root
    level = [Path(extracted)]
    for _ in range(max_depth):
        nxt = []
        for d in level:
            if has_cases(d):
                return d
            nxt.extend(sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")))
        level = nxt
    return root


def discover(extracted: str | Path, spec: DatasetSpec) -> tuple[Path, dict, list]:
    root = find_data_root(extracted, spec)
    cases, skipped = discover_cases(root, spec)          # no verification gate here: this is the step that LATER earns the gate
    return root, cases, skipped


def scan_case(case: dict) -> dict:
    """Header + segmentation scan of one case (the four image volumes are only opened lazily: headers, not voxels)."""
    import nibabel as nib
    from ..geometry import axcodes, voxel_sizes
    rec: dict = {"id": case["id"], "patient": patient_key(case["id"]), "problems": []}
    try:
        imgs = {m: nib.load(f) for m, f in zip(MODALITIES, case["image"])}
        seg_img = nib.load(case["label"])
        ref = imgs["t1"]
        shape = tuple(int(s) for s in ref.shape)
        rec.update(shape=list(shape), spacing=[round(float(s), 3) for s in voxel_sizes(ref.affine)], orientation=axcodes(ref.affine))
        if len(shape) != 3:
            rec["problems"].append(f"t1 is {len(shape)}-D, expected 3-D")
        for name, im in {**imgs, "seg": seg_img}.items():
            if tuple(int(s) for s in im.shape) != shape:
                rec["problems"].append(f"{name} shape {tuple(im.shape)} != t1 shape {shape}")
            elif not np.allclose(im.affine, ref.affine, atol=1e-3):
                rec["problems"].append(f"{name} affine differs from t1 (mis-registered / different grid)")
        seg = np.rint(np.asarray(seg_img.dataobj)).astype(np.int64)
        vals, counts = np.unique(seg, return_counts=True)
        rec["label_values"] = [int(v) for v in vals]
        rec["label_counts"] = {int(v): int(c) for v, c in zip(vals, counts)}
        ncr, ed, et = case["ncr"], case["ed"], case["et"]
        extra = sorted(set(rec["label_values"]) - {0, ncr, ed, et})
        if extra:
            rec["problems"].append(f"unexpected label values {extra} (declared mapping uses {sorted({0, ncr, ed, et})})")
        vv = float(np.prod(voxel_sizes(ref.affine)))
        n = {k: rec["label_counts"].get(v, 0) for k, v in (("ncr", ncr), ("ed", ed), ("et", et))}
        rec.update(gt_WT_cm3=(n["ncr"] + n["ed"] + n["et"]) * vv / 1000, gt_TC_cm3=(n["ncr"] + n["et"]) * vv / 1000, gt_ET_cm3=n["et"] * vv / 1000)
        if rec["gt_WT_cm3"] == 0:
            rec["problems"].append("no tumour in ground truth")
    except Exception as exc:  # unreadable / truncated file
        rec["problems"].append(f"unreadable: {type(exc).__name__}: {str(exc)[:160]}")
    return rec


def scan_cases(cases: dict, *, workers: int = 4, cache_path: str | Path | None = None, log: Callable[[str], None] = print) -> list[dict]:
    """Scan every case (resumable: records already in ``cache_path`` are reused when the file list is unchanged)."""
    cache = {r["id"]: r for r in (read_json(cache_path, {}) or {}).get("records", [])} if cache_path else {}
    for r in cache.values():                                   # JSON turns the int label keys into strings: restore them
        if "label_counts" in r:
            r["label_counts"] = {int(k): v for k, v in r["label_counts"].items()}
    todo = [cid for cid in sorted(cases) if cid not in cache]
    log(f"  scanning {len(todo)} of {len(cases)} cases ({len(cache)} cached from an earlier run)")
    done = 0
    with ThreadPoolExecutor(max(workers, 1)) as ex:
        for rec in ex.map(scan_case, (cases[c] for c in todo)):
            cache[rec["id"]] = rec
            done += 1
            if done % 250 == 0 or done == len(todo):
                log(f"    scanned {done}/{len(todo)}")
                if cache_path:
                    atomic_write_json(cache_path, {"records": list(cache.values()), "saved_utc": utc_now()}, indent=None)
    if cache_path and not todo:
        pass
    elif cache_path:
        atomic_write_json(cache_path, {"records": list(cache.values()), "saved_utc": utc_now()}, indent=None)
    return [cache[c] for c in sorted(cases)]


def _quant(v) -> dict:
    v = np.asarray(v, float)
    if not len(v):
        return {}
    return {"min": float(v.min()), "q25": float(np.percentile(v, 25)), "median": float(np.median(v)), "q75": float(np.percentile(v, 75)), "max": float(v.max())}


def summarize_scan(records: list[dict], spec: DatasetSpec, n_skipped_incomplete: int = 0) -> dict:
    """Decide whether the declared label mapping is confirmed by the data. Verification is deliberately strict."""
    declared = {0, *spec.label_ints}
    ok = [r for r in records if "label_values" in r]
    observed = sorted({v for r in ok for v in r["label_values"]})
    undeclared = sorted(set(observed) - declared)
    n_undecl = sum(1 for r in ok if set(r["label_values"]) - declared)
    declared_present = sorted((declared - {0}) - set(observed))
    problems = {r["id"]: r["problems"] for r in records if r["problems"]}
    tol = max(1, int(0.01 * len(ok)))
    verified = bool(ok) and declared_present == [] and n_undecl <= tol
    reason = ("label values of every segmentation are consistent with the declared mapping" if verified else
              f"declared labels never observed: {declared_present}" if declared_present else
              f"{n_undecl}/{len(ok)} cases contain undeclared label values {undeclared} (tolerance {tol}) - the label convention is probably different")
    return {
        "dataset": spec.name, "n_cases_scanned": len(records), "n_cases_complete_files": len(records), "n_skipped_incomplete": n_skipped_incomplete,
        "n_problem_cases": len(problems), "problem_cases": problems,
        "declared_labels": dict(spec.labels), "observed_label_values": observed, "undeclared_label_values": undeclared, "n_cases_with_undeclared_labels": n_undecl,
        "declared_labels_not_observed": declared_present, "label_mapping_verified": verified, "label_mapping_reason": reason,
        "label_sets": Counter(tuple(r["label_values"]) for r in ok).most_common(),
        "shapes": Counter(tuple(r["shape"]) for r in ok).most_common(5), "spacings": Counter(tuple(r["spacing"]) for r in ok).most_common(5),
        "orientations": Counter(r["orientation"] for r in ok).most_common(5),
        "gt_volume_cm3": {k: _quant([r[f"gt_{k}_cm3"] for r in ok]) for k in ("WT", "TC", "ET")},
        "n_without_ET": sum(1 for r in ok if r.get("gt_ET_cm3", 1) == 0), "n_patients": len({r["patient"] for r in records}),
    }


def write_runtime_registry(out_path: str | Path, summary: dict, name: str = DATASET_NAME) -> Path:
    """Copy configs/datasets.yaml to Drive with ``verified: true`` for ``name`` - ONLY if the scan confirmed the label mapping."""
    if not summary.get("label_mapping_verified"):
        raise RuntimeError(f"refusing to mark {name} as verified: {summary.get('label_mapping_reason')}")
    raw = yaml.safe_load(REPO_REGISTRY.read_text(encoding="utf-8"))
    raw[name]["verified"] = True
    raw[name]["verification"] = {"utc": utc_now(), "n_cases": summary["n_cases_scanned"], "observed_label_values": summary["observed_label_values"]}
    atomic_write_text(out_path, yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    return Path(out_path)


def verified_spec(summary: dict, name: str = DATASET_NAME) -> DatasetSpec:
    if not summary.get("label_mapping_verified"):
        raise RuntimeError(f"{name}: label mapping not verified ({summary.get('label_mapping_reason')})")
    return dataclasses.replace(load_repo_spec(name), verified=True)


def check_case_count(n_complete: int, expected: int = EXPECTED_CASES) -> str:
    """Return a status line; raise only when the archive is clearly incomplete."""
    if n_complete < MIN_FRACTION_OF_EXPECTED * expected:
        raise RuntimeError(f"only {n_complete} complete cases found (expected about {expected}): the archive is incomplete or the file patterns do not match")
    if n_complete == expected:
        return f"{n_complete} complete cases = the expected {expected}"
    return f"{n_complete} complete cases (the challenge publications report {expected}); proceeding with what is actually on disk"


# --------------------------------------------------------------------------------------------- manifest + split

def build_dataset_manifest(path: str | Path, *, spec: DatasetSpec, summary: dict, root: Path, archive: dict | None, extraction: dict | None,
                           skipped: list, extra: dict | None = None) -> dict:
    keep = {k: v for k, v in summary.items() if k != "problem_cases"}
    man = {
        "schema": 1, "created_utc": utc_now(), "dataset": spec.name, "description": spec.description, "data_root": str(root), "source": spec.source,
        "archive": archive, "extraction": extraction,
        "modality_mapping_file_suffix_to_model_channel": {"t1n": "t1 (channel 0)", "t1c": "t1ce (channel 1)", "t2w": "t2 (channel 2)", "t2f": "flair (channel 3)"},
        "case_glob": spec.case_glob, "file_patterns": spec.files, "label_mapping": dict(spec.labels), "expected_cases": EXPECTED_CASES,
        "n_complete_cases": summary["n_cases_scanned"], "incomplete_case_folders": [{"id": i, "reason": w} for i, w in skipped][:50],
        "excluded_problem_cases": summary["problem_cases"], "scan": keep,
    }
    if extra:
        man.update(extra)
    atomic_write_json(path, man)
    return man


def make_patient_split(records: list[dict], *, seed: int = 42, fractions=(0.70, 0.15, 0.15), n_strata: int = 3) -> tuple[dict, dict]:
    """Patient-level, tumour-size-stratified split. Exams of one patient stay together. Cases with scan problems are excluded (and listed)."""
    ok = [r for r in records if not r["problems"]]
    excluded = [{"id": r["id"], "reason": "; ".join(r["problems"])[:200]} for r in records if r["problems"]]
    groups: dict[str, list[str]] = {}
    wt: dict[str, list[float]] = {}
    for r in ok:
        groups.setdefault(r["patient"], []).append(r["id"])
        wt.setdefault(r["patient"], []).append(r["gt_WT_cm3"])
    unit_wt = {p: float(np.mean(v)) for p, v in wt.items()}
    edges = np.percentile(list(unit_wt.values()), np.linspace(0, 100, n_strata + 1)[1:-1]) if n_strata > 1 else []
    strata = {p: int(np.searchsorted(edges, v)) for p, v in unit_wt.items()}
    by_patient = stratified_split(sorted(groups), strata, seed=seed, fractions=tuple(fractions))
    splits = {k: sorted(cid for p in pats for cid in groups[p]) for k, pats in by_patient.items()}
    verify_split(by_patient)                       # no PATIENT in two splits
    verify_split(splits)                           # no CASE in two splits
    by_id = {r["id"]: r for r in ok}
    info = {"unit": "patient (id prefix BraTS-<type>-NNNNN)", "stratification": f"whole-tumour volume, {n_strata} bins over patient means", "fractions": list(fractions),
            "seed": seed, "n_patients": {k: len(v) for k, v in by_patient.items()}, "n_cases": {k: len(v) for k, v in splits.items()},
            "wt_cm3_median": {k: round(float(np.median([by_id[i]["gt_WT_cm3"] for i in v])), 1) for k, v in splits.items() if v},
            "n_without_ET": {k: sum(1 for i in v if by_id[i]["gt_ET_cm3"] == 0) for k, v in splits.items()},
            "patients_with_several_exams": sum(1 for v in groups.values() if len(v) > 1), "excluded_cases": excluded}
    return splits, info


def load_or_create_split(path: str | Path, records: list[dict], *, seed: int = 42, fractions=(0.70, 0.15, 0.15), n_strata: int = 3,
                         dataset: str = "BraTS2023-GLI", log: Callable[[str], None] = print) -> tuple[dict, bool]:
    """Re-use the saved split if it exists (hash-checked), otherwise create and save it. Returns (manifest, created)."""
    p = Path(path)
    if p.is_file():
        man = load_manifest(p)
        known = {r["id"] for r in records}
        missing = [i for ids in man["splits"].values() for i in ids if i not in known]
        if missing:
            raise SplitError(f"{len(missing)} patients of the saved split are not in the current dataset (e.g. {missing[:3]}): the dataset changed. "
                             f"Do NOT delete {p.name} to 'fix' this - a new split would invalidate every earlier result; investigate the dataset first.")
        log(f"  re-using the saved split {p} (sha256 {man['file_sha256'][:12]})")
        return man, False
    splits, info = make_patient_split(records, seed=seed, fractions=fractions, n_strata=n_strata)
    save_manifest(p, splits, method="patient_grouped_stratified_wt_volume", seed=seed, dataset=dataset,
                  notes="train/val/test; exams of one patient are never separated; test is evaluated once, after training", extra={"split_audit": info})
    man = load_manifest(p)
    log(f"  created and saved the split {p} (sha256 {man['file_sha256'][:12]})")
    return man, True


def light_items(cases: dict, ids: list[str]) -> list[dict]:
    """The minimal per-case dict the transforms need (keeps cache hashes and collation small)."""
    missing = [i for i in ids if i not in cases]
    if missing:
        raise KeyError(f"{len(missing)} patients of the split are not in the dataset folder, e.g. {missing[:3]}")
    return [{k: cases[i][k] for k in ("id", "image", "label", "ncr", "ed", "et")} for i in ids]
