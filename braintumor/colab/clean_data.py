"""Clean and process the cases we will use from ``MRI_Cases_1914.zip``.

Self-contained on purpose (standard library, numpy, nibabel, scipy): ``notebooks/colab_clean_data.ipynb`` embeds this file, so it runs
in Colab without cloning anything. The original archive is only read.

Kept: BraTS meningioma and UCSF metastasis. Left out: Stanford, MOLAB, IXI and every other file.
Each kept case is checked, brought to RAS 1 mm, and written with BraTS file names. Images are stored as 16-bit after one scale factor per
image (zero stays zero; only extreme spikes are clipped). They are NOT normalised: training does that, so the scale factor has no effect there.

UCSF specifics: its T2 is SYNTHETIC (flagged ``t2_synthetic``; a classifier must use only t1n, t1c, t2f). Cases that have only the
binary mask are written with ``-enhancing`` instead of ``-seg``, so segmentation loaders skip them; they remain usable for classification.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_to_output
from scipy import ndimage

SEQUENCES = ("t1n", "t1c", "t2w", "t2f")
CLASSIFIER_SEQUENCES = ("t1n", "t1c", "t2f")
SOURCES = {
    "BraTS-MEN": {"prefix": "meningioma/BraTS-MEN/", "class": "meningioma", "t2_synthetic": False,
                  "images": {s: "{f}-" + s + ".nii.gz" for s in SEQUENCES}, "regions": "{f}-seg.nii.gz", "binary": None},
    "UCSF": {"prefix": "metastasis/UCSF/", "class": "metastasis", "t2_synthetic": True,
             "images": {"t1n": "{f}_T1pre.nii.gz", "t1c": "{f}_T1post.nii.gz", "t2w": "{f}_T2Synth.nii.gz", "t2f": "{f}_FLAIR.nii.gz"},
             "regions": "{f}_BraTS-seg.nii.gz", "binary": "{f}_seg.nii.gz"},
}


class Rejected(ValueError):
    """The case fails a quality check; the message is the recorded reason."""


def list_cases(zf: zipfile.ZipFile) -> list[dict]:
    names = set(zf.namelist())
    cases = []
    for source, spec in SOURCES.items():
        folders = sorted({n[len(spec["prefix"]):].split("/")[0] for n in names if n.startswith(spec["prefix"]) and n.endswith(".nii.gz")})
        for f in folders:
            base = spec["prefix"] + f + "/"
            find = lambda pattern: base + pattern.format(f=f) if pattern and base + pattern.format(f=f) in names else None
            cid = f if source == "BraTS-MEN" else f"{source}-{f}"
            patient = f.rsplit("-", 1)[0] if source == "BraTS-MEN" else f"{source}-{f.rstrip('ABCDEFGHIJ')}"
            cases.append({"id": cid, "patient": patient, "source": source, "class": spec["class"], "t2_synthetic": spec["t2_synthetic"],
                          "images": {s: find(p) for s, p in spec["images"].items()}, "regions": find(spec["regions"]), "binary": find(spec["binary"])})
    return cases


def _load(zf: zipfile.ZipFile, name: str) -> nib.spatialimages.SpatialImage:
    raw = zf.read(name)                                      # zipfile checks the CRC of every member it reads
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    cls = nib.Nifti2Image if int.from_bytes(raw[:4], "little") == 540 else nib.Nifti1Image
    return cls.from_bytes(raw)


def _to_1mm(data: np.ndarray, affine: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    img = nib.as_closest_canonical(nib.Nifti1Image(data, affine))       # reorientation only: no interpolation
    if not np.allclose(img.header.get_zooms()[:3], 1.0, atol=1e-3):
        img = resample_to_output(img, voxel_sizes=1.0, order=order)
    return np.asarray(img.dataobj), img.affine


def _to_int16(a: np.ndarray) -> np.ndarray:
    """One positive scale factor per image: the 99.5th percentile of non-zero voxels maps to 10000 (clipping above about 3.3x that)."""
    top = float(np.percentile(np.abs(a[a != 0]), 99.5)) if np.any(a) else 1.0
    return np.clip(np.rint(a * (10000.0 / max(top, 1e-12))), -32767, 32767).astype(np.int16)


def _fingerprint(vol: np.ndarray, n: int = 16) -> np.ndarray:
    box = ndimage.find_objects((vol != 0).astype(np.uint8))[0]
    v = ndimage.zoom(vol[box].astype(np.float32), [n / s for s in vol[box].shape], order=1)
    out = np.zeros((n, n, n), np.float32)
    out[tuple(slice(0, min(n, s)) for s in v.shape)] = v[:n, :n, :n]
    out = out.ravel() - out.mean()
    return out / (np.linalg.norm(out) + 1e-9)


def process_case(zf: zipfile.ZipFile, case: dict, out_root: str | Path) -> dict:
    """Check, convert and write one case. Returns its record; ``status`` is "ok" or "rejected" (with ``reason``)."""
    rec = {k: case[k] for k in ("id", "patient", "source", "class", "t2_synthetic")}
    out = Path(out_root) / case["class"] / case["id"]
    try:
        missing = [s for s, n in case["images"].items() if n is None]
        mask_name = case["regions"] or case["binary"]
        if missing or mask_name is None:
            raise Rejected(f"missing files: {missing or 'mask'}")
        images = {s: _load(zf, n) for s, n in case["images"].items()}
        mask_img = _load(zf, mask_name)
        ref = images["t1c"]
        for name, im in {**images, "mask": mask_img}.items():
            if im.ndim != 3 or im.shape != ref.shape or not np.allclose(im.affine, ref.affine, atol=1e-3):
                raise Rejected(f"{name} is not on the same 3-D grid as t1c")
        arrays = {s: im.get_fdata(dtype=np.float32) for s, im in images.items()}
        for s, a in arrays.items():
            if not np.isfinite(a).all():
                raise Rejected(f"{s} contains NaN or infinite values")
            if np.count_nonzero(a) < 0.01 * a.size or float(a.max()) == float(a.min()):
                raise Rejected(f"{s} is empty or constant")
        raw = np.asarray(mask_img.dataobj, dtype=np.float32)
        if not np.array_equal(raw, np.rint(raw)):
            raise Rejected("mask has non-integer values")
        allowed = {0, 1, 2, 3} if case["regions"] else {0, 1}
        values = {int(v) for v in np.unique(raw)}
        if values - allowed:
            raise Rejected(f"unexpected mask values {sorted(values - allowed)}")
        if values <= {0}:
            raise Rejected("mask is empty")

        mask, affine = _to_1mm(raw.astype(np.uint8), mask_img.affine, order=0)
        out.mkdir(parents=True, exist_ok=True)
        converted = {}
        for s, a in arrays.items():
            converted[s], aff = _to_1mm(a, images[s].affine, order=1)
            if converted[s].shape != mask.shape or not np.allclose(aff, affine, atol=1e-3):
                raise Rejected(f"{s} and mask differ after resampling")
            nib.save(nib.Nifti1Image(_to_int16(converted[s]), affine), str(out / f"{case['id']}-{s}.nii.gz"))
        suffix = "seg" if case["regions"] else "enhancing"
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), str(out / f"{case['id']}-{suffix}.nii.gz"))

        core = np.isin(mask, (1, 3)) if case["regions"] else mask > 0
        np.save(out / "fingerprint.npy", _fingerprint(converted["t1c"]))
        rec.update(status="ok", labels="regions" if case["regions"] else "enhancing_only", shape=[int(v) for v in mask.shape],
                   original_spacing=[round(float(v), 3) for v in ref.header.get_zooms()[:3]],
                   tumour_cm3=round(float((mask > 0).sum()) / 1000, 3), core_cm3=round(float(core.sum()) / 1000, 3),
                   n_lesions=int(ndimage.label(core if core.any() else mask > 0)[1]), voxel_sha1=hashlib.sha1(arrays["t1c"].tobytes()).hexdigest())
    except (Rejected, OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, nib.filebasedimages.ImageFileError) as exc:
        shutil.rmtree(out, ignore_errors=True)
        rec.update(status="rejected", reason=f"{type(exc).__name__}: {exc}"[:300])
    return rec


def process_archive(archive: str | Path, out_dir: str | Path, work_dir: str | Path, *, shard_size: int = 50, workers: int = 4,
                    limit: int = 0, log=print) -> list[dict]:
    """Process every kept case into ``out_dir/shards/*.zip``; safe to re-run after a disconnect (finished shards are skipped)."""
    shards, work = Path(out_dir) / "shards", Path(work_dir)
    shards.mkdir(parents=True, exist_ok=True)
    records, fingerprints = [], {}
    for rec_file in sorted(shards.glob("*.json")):
        if rec_file.with_suffix(".zip").is_file():
            saved = json.loads(rec_file.read_text(encoding="utf-8"))
            records += saved["records"]
            fingerprints.update(saved["fingerprints"])
    done = {r["id"] for r in records}
    number = len(list(shards.glob("*.zip")))
    with zipfile.ZipFile(archive) as zf:
        todo = [c for c in list_cases(zf) if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        log(f"{len(done)} cases already processed, {len(todo)} to do")
        for start in range(0, len(todo), shard_size):
            batch = todo[start:start + shard_size]
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            with ThreadPoolExecutor(max(workers, 1)) as pool:
                new = list(pool.map(lambda c: process_case(zf, c, work), batch))
            prints = {}
            for fp in work.rglob("fingerprint.npy"):
                prints[fp.parent.name] = [round(float(v), 5) for v in np.load(fp)]
                fp.unlink()
            target = shards / f"shard_{number:04d}.zip"
            tmp = target.with_suffix(".part")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as out:           # members are already gzip-compressed
                for f in sorted(work.rglob("*.nii.gz")):
                    out.write(f, f.relative_to(work).as_posix())
            os.replace(tmp, target)
            target.with_suffix(".json").write_text(json.dumps({"records": new, "fingerprints": prints}), encoding="utf-8")
            records += new
            fingerprints.update(prints)
            number += 1
            log(f"  {min(start + shard_size, len(todo))}/{len(todo)}  rejected so far: {sum(r['status'] != 'ok' for r in records)}")
            remaining = len(todo) - start - len(batch)
            need = target.stat().st_size / max(len(batch), 1) * remaining
            if need > shutil.disk_usage(shards).free:
                raise RuntimeError(f"not enough free space: about {need / 2**30:.1f} GiB more is needed. Free space and run this cell again.")
    shutil.rmtree(work, ignore_errors=True)
    Path(out_dir, "fingerprints.json").write_text(json.dumps(fingerprints), encoding="utf-8")
    return records


def find_duplicates(records: list[dict], fingerprints: dict, threshold: float = 0.995) -> tuple[list[dict], dict[str, str], list]:
    """Reject exact copies; return ``(records, group_of_id, near_pairs)``. Near-identical patients share a group (never separated)."""
    seen: dict[str, str] = {}
    for r in sorted(records, key=lambda r: r["id"]):
        if r["status"] == "ok":
            first = seen.setdefault(r["voxel_sha1"], r["id"])
            if first != r["id"]:
                r.update(status="rejected", reason=f"exact copy of {first}")
    ok = [r for r in records if r["status"] == "ok"]
    ids = [r["id"] for r in ok]
    sim = np.array([fingerprints[i] for i in ids], np.float32)
    sim = sim @ sim.T if len(ids) else np.zeros((0, 0))
    pairs = [(ids[a], ids[b], round(float(sim[a, b]), 4)) for a, b in zip(*np.nonzero(np.triu(sim >= threshold, 1)))]
    parent = {r["patient"]: r["patient"] for r in ok}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    patient = {r["id"]: r["patient"] for r in ok}
    for a, b, _ in pairs:
        parent[find(patient[a])] = find(patient[b])
    return records, {i: find(patient[i]) for i in ids}, pairs


def make_folds(records: list[dict], group_of: dict[str, str], *, k: int = 5, test_fraction: float = 0.15, seed: int = 42) -> dict[str, str]:
    """-> ``{case id: "test" | "fold0".."fold4"}``: whole groups only, balanced by source, label kind and tumour size."""
    rng = random.Random(seed)
    members: dict[str, list[dict]] = {}
    for r in records:
        if r["status"] == "ok":
            members.setdefault(group_of[r["id"]], []).append(r)
    strata: dict[tuple, list[str]] = {}
    for g, rs in sorted(members.items()):
        strata.setdefault((rs[0]["source"], rs[0]["labels"]), []).append(g)
    out: dict[str, str] = {}
    next_fold = 0
    for key in sorted(strata):
        by_size = sorted(strata[key], key=lambda g: (np.mean([r["core_cm3"] for r in members[g]]), g))
        third = max(len(by_size) // 3, 1)
        for tertile in (by_size[:third], by_size[third:2 * third], by_size[2 * third:]):
            groups = tertile[:]
            rng.shuffle(groups)
            n_test = int(round(test_fraction * len(groups)))
            for n, g in enumerate(groups):
                where = "test" if n < n_test else f"fold{next_fold % k}"
                next_fold += n >= n_test
                for r in members[g]:
                    out[r["id"]] = where
    return out


def glioma_folds(split_manifest: str | Path, *, k: int = 5, seed: int = 42) -> dict[str, str]:
    """Assign the existing glioma split to folds. Patients the starting checkpoint trained on are ``train_only`` (never validate or test)."""
    splits = json.loads(Path(split_manifest).read_text(encoding="utf-8"))["splits"]
    out = {i: "train_only" for i in splits["train"]}
    out.update({i: "test" for i in splits["test"]})
    patients = sorted({i.rsplit("-", 1)[0] for i in splits["val"]})
    random.Random(seed).shuffle(patients)
    fold = {p: f"fold{n % k}" for n, p in enumerate(patients)}
    out.update({i: fold[i.rsplit("-", 1)[0]] for i in splits["val"]})
    return out


def write_manifest(out_dir: str | Path, records: list[dict], *, glioma_split: str | Path | None = None) -> dict:
    """Write ``clean_manifest.json``. An existing fold assignment is kept: folds are made once and never reshuffled."""
    out_dir = Path(out_dir)
    path = out_dir / "clean_manifest.json"
    fingerprints = json.loads((out_dir / "fingerprints.json").read_text(encoding="utf-8"))
    records, group_of, near = find_duplicates(records, fingerprints)
    assignment = make_folds(records, group_of)
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))["assignment"]
        old = {i: w for i, w in old.items() if not i.startswith("BraTS-GLI")}
        if old != assignment:
            raise RuntimeError(f"{path} already holds different folds. Keep it: new folds would break every earlier result. Investigate what changed.")
    if glioma_split and Path(glioma_split).is_file():
        assignment = {**assignment, **glioma_folds(glioma_split)}
    summary: dict[str, dict] = {}
    for r in records:
        s = summary.setdefault(r["source"], {"kept": 0, "rejected": 0, "enhancing_only": 0})
        s["kept" if r["status"] == "ok" else "rejected"] += 1
        s["enhancing_only"] += r.get("labels") == "enhancing_only"
    man = {"classifier_sequences": list(CLASSIFIER_SEQUENCES), "summary": summary, "near_duplicate_pairs": near,
           "glioma_included": any(i.startswith("BraTS-GLI") for i in assignment), "assignment": assignment,
           "rejected": [{"id": r["id"], "reason": r["reason"]} for r in records if r["status"] != "ok"], "records": records}
    path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def verify_clean(out_dir: str | Path, expected_cases: int) -> dict:
    """Independent re-read of the output: every case accounted for, every shard passes its CRC check, every kept case has its files."""
    out_dir = Path(out_dir)
    man = json.loads((out_dir / "clean_manifest.json").read_text(encoding="utf-8"))
    files: set[str] = set()
    for shard in sorted((out_dir / "shards").glob("*.zip")):
        with zipfile.ZipFile(shard) as zf:
            bad = zf.testzip()
            if bad:
                raise RuntimeError(f"{shard.name}: corrupt member {bad}")
            files.update(zf.namelist())
    if len(man["records"]) != expected_cases:
        raise RuntimeError(f"{len(man['records'])} cases processed but the archive holds {expected_cases}: run the processing cell again")
    for r in man["records"]:
        if r["status"] != "ok":
            continue
        kinds = (*SEQUENCES, "seg" if r["labels"] == "regions" else "enhancing")
        lost = [k for k in kinds if f"{r['class']}/{r['id']}/{r['id']}-{k}.nii.gz" not in files]
        if lost:
            raise RuntimeError(f"{r['id']}: missing output files {lost}")
    return {"cases": len(man["records"]), "kept": sum(r["status"] == "ok" for r in man["records"]), "files": len(files)}
