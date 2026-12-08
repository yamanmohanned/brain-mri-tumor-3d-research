"""braintumor.colab.clean_data on a tiny SYNTHETIC archive laid out like MRI_Cases_1914.zip."""
import json
import zipfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from braintumor.colab import clean_data as C

ROOT = Path(__file__).resolve().parents[1]


def _nii(path, data, spacing=(1.0, 1.0, 1.0), flip=False):
    affine = np.diag([*spacing, 1.0])
    if flip:                                   # LPS like the BraTS files
        affine[0, 0], affine[1, 1] = -spacing[0], -spacing[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _case(rng, folder: Path, names: dict, spacing, flip=False, mask_values=(1, 2, 3)):
    shape = (24, 26, 16)
    mask = np.zeros(shape, np.uint8)
    for n, v in enumerate(mask_values):
        mask[8 + n * 2:10 + n * 2, 8:14, 5:10] = v
    for key, name in names.items():
        if key.startswith("mask"):
            _nii(folder / name, mask if key == "mask" else (mask > 0).astype(np.uint8), spacing, flip)
        else:
            image = np.zeros(shape, np.float32)
            image[3:21, 3:23, 2:14] = rng.uniform(10, 500, (18, 20, 12))
            _nii(folder / name, image, spacing, flip)


def make_archive(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    root = tmp_path / "src"
    for p in range(14):
        cid = f"BraTS-MEN-{p:05d}-000"
        _case(rng, root / "meningioma/BraTS-MEN" / cid, {**{s: f"{cid}-{s}.nii.gz" for s in C.SEQUENCES}, "mask": f"{cid}-seg.nii.gz"}, (1, 1, 1), flip=True)
    for p in range(12):
        f = f"{100100 + p}A"
        names = {"t1n": f"{f}_T1pre.nii.gz", "t1c": f"{f}_T1post.nii.gz", "t2w": f"{f}_T2Synth.nii.gz", "t2f": f"{f}_FLAIR.nii.gz", "mask_bin": f"{f}_seg.nii.gz"}
        if p % 2:
            names["mask"] = f"{f}_BraTS-seg.nii.gz"
        _case(rng, root / "metastasis/UCSF" / f, names, (0.8, 0.8, 1.5))
    bad = root / "meningioma/BraTS-MEN/BraTS-MEN-00002-000"
    _nii(bad / "BraTS-MEN-00002-000-seg.nii.gz", np.zeros((24, 26, 16), np.uint8), flip=True)          # empty mask
    (root / "meningioma/BraTS-MEN/BraTS-MEN-00003-000/BraTS-MEN-00003-000-t2w.nii.gz").unlink()         # missing sequence
    src = root / "meningioma/BraTS-MEN/BraTS-MEN-00004-000"
    for f in src.iterdir():                                                                              # exact copy of case 4 as case 5
        (root / "meningioma/BraTS-MEN/BraTS-MEN-00005-000" / f.name.replace("00004", "00005")).write_bytes(f.read_bytes())
    _case(rng, root / "healthy/IXI/IXI002", {"t1n": "T1.nii.gz"}, (1, 1, 1))                             # never used
    _case(rng, root / "metastasis/Stanford/Mets_009", {"t1n": "t1_pre.nii.gz"}, (1, 1, 1))               # never used
    zp = tmp_path / "MRI_Cases.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(root).as_posix())
    return zp


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("clean")
    zp = make_archive(tmp)
    before = zp.read_bytes()
    C.process_archive(zp, tmp / "out", tmp / "work", shard_size=10, workers=2, limit=10, log=lambda s: None)     # "disconnect" after one shard
    records = C.process_archive(zp, tmp / "out", tmp / "work", shard_size=10, workers=2, log=lambda s: None)
    man = C.write_manifest(tmp / "out", records)
    assert zp.read_bytes() == before            # the original archive is only read
    return {"tmp": tmp, "zip": zp, "man": man}


def test_only_the_used_sources_are_processed_once_each(run):
    ids = [r["id"] for r in run["man"]["records"]]
    assert len(ids) == len(set(ids)) == 26 and not [i for i in ids if "IXI" in i or "Mets" in i]


def test_bad_and_duplicate_cases_are_rejected_with_reasons(run):
    why = {r["id"]: r["reason"] for r in run["man"]["rejected"]}
    assert set(why) == {"BraTS-MEN-00002-000", "BraTS-MEN-00003-000", "BraTS-MEN-00005-000"}
    assert "empty" in why["BraTS-MEN-00002-000"] and "missing" in why["BraTS-MEN-00003-000"] and "exact copy" in why["BraTS-MEN-00005-000"]


def test_output_is_ras_1mm_with_brats_names_and_binary_masks_stay_apart(run):
    files = {}
    for shard in (run["tmp"] / "out" / "shards").glob("*.zip"):
        with zipfile.ZipFile(shard) as z:
            z.extractall(run["tmp"] / "x")
    for f in (run["tmp"] / "x").rglob("*.nii.gz"):
        files[f.name] = f
    for name in ("UCSF-100101A-t1c.nii.gz", "UCSF-100101A-seg.nii.gz", "BraTS-MEN-00000-000-t1c.nii.gz"):
        img = nib.load(str(files[name]))
        assert np.allclose(img.header.get_zooms()[:3], 1, atol=1e-3) and nib.aff2axcodes(img.affine) == ("R", "A", "S")
    assert "UCSF-100100A-enhancing.nii.gz" in files and "UCSF-100100A-seg.nii.gz" not in files
    assert set(np.unique(nib.load(str(files["UCSF-100101A-seg.nii.gz"])).dataobj)) == {0, 1, 2, 3}
    assert C.verify_clean(run["tmp"] / "out", expected_cases=26)["kept"] == 23


def test_folds_are_complete_stable_and_never_reshuffled(run):
    a = run["man"]["assignment"]
    assert len(a) == 23 and set(a.values()) <= {"test", "fold0", "fold1", "fold2", "fold3", "fold4"} and "test" in a.values()
    again = C.write_manifest(run["tmp"] / "out", json.loads((run["tmp"] / "out" / "clean_manifest.json").read_text())["records"])
    assert again["assignment"] == a


def test_linked_patients_are_never_separated():
    recs = [{"id": f"x{n}", "patient": f"p{n // 2}", "source": "UCSF", "labels": "regions", "core_cm3": float(n), "status": "ok"} for n in range(60)]
    out = C.make_folds(recs, {r["id"]: r["patient"] for r in recs})
    assert all(out[f"x{n}"] == out[f"x{n + 1}"] for n in range(0, 60, 2))
    counts = Counter(w for w in out.values() if w != "test")
    assert max(counts.values()) - min(counts.values()) <= 2


def test_glioma_patients_the_checkpoint_trained_on_never_validate_or_test(tmp_path):
    ids = lambda a, b: [f"BraTS-GLI-{p:05d}-{e:03d}" for p in range(a, b) for e in (0, 1)]
    (tmp_path / "s.json").write_text(json.dumps({"splits": {"train": ids(0, 20), "val": ids(20, 31), "test": ids(31, 36)}}))
    out = C.glioma_folds(tmp_path / "s.json")
    assert {out[i] for i in ids(0, 20)} == {"train_only"} and {out[i] for i in ids(31, 36)} == {"test"}
    assert all(out[f"BraTS-GLI-{p:05d}-000"] == out[f"BraTS-GLI-{p:05d}-001"] and out[f"BraTS-GLI-{p:05d}-000"].startswith("fold") for p in range(20, 31))


def test_notebook_carries_the_current_module_and_deletes_nothing_by_default():
    nb = json.loads((ROOT / "notebooks" / "colab_clean_data.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    embedded = next(c for c in cells if c.startswith("%%writefile clean_data.py\n"))
    assert embedded.split("\n", 1)[1].rstrip("\n") == (ROOT / "braintumor" / "colab" / "clean_data.py").read_text(encoding="utf-8").rstrip("\n")
    assert any("DELETE_ORIGINALS = False" in c for c in cells)
    for c in cells:
        if not c.startswith("%%"):
            compile(c, "cell", "exec")
