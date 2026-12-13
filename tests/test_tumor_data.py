"""braintumor.colab.tumor_data on tiny SYNTHETIC data: patient grouping, archive selection, resumable download, label gate.

Synapse is replaced by a fake backend; the real archive names on Synapse cannot be checked offline.
"""
import hashlib
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from braintumor.colab import dataset_prep as D
from braintumor.colab import synapse_data as S
from braintumor.colab import tumor_data as T
from braintumor.datasets import load_registry
from braintumor.splits import load_manifest
from tests.test_colab_support import MODS, FakeBackend, _zip_dir, make_brats2023_like


@pytest.mark.parametrize("code", ["GLI", "MEN", "MET", "PED", "SSA"])
def test_exams_of_one_patient_share_a_key_for_every_tumour_type(code):
    assert D.patient_key(f"BraTS-{code}-00007-000") == D.patient_key(f"BraTS-{code}-00007-001") == f"BraTS-{code}-00007"
    assert D.patient_key(f"BraTS-{code}-00007-000") != D.patient_key(f"BraTS-{code}-00008-000")


def test_new_registry_entries_are_gated_and_use_et_3():
    reg = load_registry()
    for name in ("brats2023_men", "brats2023_met"):
        assert reg[name].label_ints == (1, 2, 3) and reg[name].verified is False and reg[name].role == "pool"


def test_archive_patterns_select_only_the_matching_training_archive():
    names = ["ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip", "ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData.zip",
             "ASNR-MICCAI-BraTS2023-MET-Challenge-TrainingData.zip", "ASNR-MICCAI-BraTS2023-MEN-Challenge-ValidationData.zip",
             "BraTS2024-MEN-RT-TrainingData.zip", "BraTS2023-Segmentation-TrainingData.zip"]
    pick = {k: [n for n in names if re.search(rx, n)] for k, rx in T.SYNAPSE_SOURCES.items()}
    assert pick == {"brats2023_men": [names[1]], "brats2023_met": [names[2]]}


def test_http_download_resumes_verifies_and_rejects_changed_content(tmp_path):
    payload = bytes(range(256)) * 4000
    src = tmp_path / "remote.zip"
    src.write_bytes(payload)
    dest = tmp_path / "drive" / "remote.zip"
    dest.parent.mkdir()
    (dest.parent / "remote.zip.part").write_bytes(payload[:1000])       # left over from an interrupted session
    kw = dict(size=len(payload), sha256=hashlib.sha256(payload).hexdigest(), log=lambda s: None, sleep=lambda s: None)
    assert T.download_http(src.as_uri(), dest, **kw).read_bytes() == payload
    src.unlink()
    assert T.download_http(src.as_uri(), dest, **kw) == dest           # verified copy is reused without the source
    dest.unlink()
    src.write_bytes(payload[::-1])                                       # same size, different content
    with pytest.raises(S.DownloadError, match="SHA-256"):
        T.download_http(src.as_uri(), dest, **kw)
    assert not dest.exists()


def _meningioma_zip(tmp_path, et_label=3):
    root = tmp_path / "make" / "ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData"
    ids = [f"BraTS-MEN-{p:05d}-000" for p in range(12)] + ["BraTS-MEN-00000-001"]
    make_brats2023_like(root, ids, seed=3, et_label=et_label)
    zp = tmp_path / "ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData.zip"
    _zip_dir(root, zp)
    shutil.rmtree(tmp_path / "make")
    return zp


def test_meningioma_download_scan_and_patient_level_split(tmp_path):
    zp = _meningioma_zip(tmp_path)
    backend = FakeBackend({zp.name: zp.read_bytes()})
    drive = tmp_path / "drive"
    got = T.fetch_synapse("brats2023_men", drive, backend, log=lambda s: None)
    rep = T.prepare_pool("brats2023_men", drive, got, local_dir=tmp_path / "vm", extract_mode="local", workers=2, log=lambda s: None)
    assert rep["labels_verified"] and rep["n_cases"] == 13 and rep["n_patients"] == 12
    man = D.load_manifest(T.dataset_dir(drive, "brats2023_men") / "patient_split.json")
    assert man["dataset"] == "brats2023_men"
    where = {i: k for k, ids in man["splits"].items() for i in ids}
    assert where["BraTS-MEN-00000-000"] == where["BraTS-MEN-00000-001"]   # both exams of the patient in one split
    again = T.prepare_pool("brats2023_men", drive, got, local_dir=tmp_path / "vm", extract_mode="local", workers=2, log=lambda s: None)
    assert again["split_cases"] == rep["split_cases"]


def test_wrong_label_convention_creates_no_split(tmp_path):
    zp = _meningioma_zip(tmp_path, et_label=4)
    drive = tmp_path / "drive"
    rep = T.prepare_pool("brats2023_men", drive, [zp], local_dir=tmp_path / "vm", extract_mode="local", workers=2, log=lambda s: None)
    assert not rep["labels_verified"] and rep["split_cases"] is None
    assert not (T.dataset_dir(drive, "brats2023_men") / "patient_split.json").exists()


def _write_xlsx(path, rows):
    """Minimal one-sheet workbook with inline strings."""
    xml = "".join(f'<row r="{n}">' + "".join(f'<c r="{chr(65 + k)}{n}" t="inlineStr"><is><t>{v}</t></is></c>' for k, v in enumerate(r)) + "</row>"
                  for n, r in enumerate(rows, 1))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{xml}</sheetData></worksheet>')


def test_motum_index_reads_types_and_skips_subjects_without_images(tmp_path):
    _write_xlsx(tmp_path / "Participants.xlsx", [["ID", "Origin"], ["sub-0001", "/"], ["sub-0002", "Lung"], ["sub-0003", "Breast"]])
    for sid, has_images in (("sub-0001", True), ("sub-0002", True), ("sub-0003", False)):
        (tmp_path / "derivatives" / sid).mkdir(parents=True)
        for name in ("flair_seg_label1", "t1ce_seg_label2"):
            (tmp_path / "derivatives" / sid / f"{name}.nii.gz").write_bytes(b"x")
        if has_images:
            (tmp_path / sid / "anat").mkdir(parents=True)
            for m in MODS:
                (tmp_path / sid / "anat" / f"{sid}_{m}.nii.gz").write_bytes(b"x")
    cases, skipped = T.motum_index(tmp_path)
    assert {i: c["type"] for i, c in cases.items()} == {"sub-0001": "glioma", "sub-0002": "metastasis"}
    assert list(skipped) == ["sub-0003"] and list(cases["sub-0001"]["images"]) == list(MODS)


def test_locked_external_list_is_intact():
    man = load_manifest(Path(__file__).resolve().parents[1] / "splits" / "external_motum.json")
    assert list(man["splits"]) == ["external"] and man["counts"]["external"] == 64
    assert Counter(man["tumour_type"].values()) == {"glioma": 29, "metastasis": 35}
    assert load_registry()["motum"].role == "external"
