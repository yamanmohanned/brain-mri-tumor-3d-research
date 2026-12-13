"""notebooks/colab_unified_cv_training.ipynb: static checks and an END-TO-END execution of every code cell on tiny synthetic data.

Run in a subprocess (the notebook re-imports the packaged code). Synthetic data on the CPU: this verifies the notebook's logic, not any model.
"""
import ast
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch

from braintumor.model import build_model, save_checkpoint, sha256_file
from scripts.make_code_zip import make
from tests.unified_data import make_inputs

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab_unified_cv_training.ipynb"


def code_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_cells_are_plain_valid_python_without_secrets():
    cells = code_cells()
    assert len(cells) == 21
    for n, src in enumerate(cells, 1):
        ast.parse(src, filename=f"cell {n}")
        assert not re.search(r"^\s*[%!]", src, re.M), n
    assert not re.search(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}", NB.read_text(encoding="utf-8"))
    assert "RUN_LOCKED_TEST = False" in cells[0]                                      # the test set is never evaluated by accident


def test_code_zip_holds_code_only(tmp_path):
    with zipfile.ZipFile(make(tmp_path / "c.zip")) as zf:
        names = zf.namelist()
    assert "braintumor/unified/trainer.py" in names and "configs/datasets.yaml" in names and "CODE_VERSION.txt" in names
    assert not [n for n in names if n.endswith((".pth", ".nii", ".nii.gz", ".env"))]


RUNNER = r"""
import json, sys, types
cells, overrides, motum_zip, motum_case = json.load(open(sys.argv[1], encoding="utf-8"))
import torch
try:
    import IPython.display
except ImportError:
    mod = types.ModuleType("IPython.display")
    mod.Image, mod.display = (lambda **k: k), (lambda *a: None)
    top = types.ModuleType("IPython")
    top.get_ipython, top.version_info = (lambda: None), (8, 0, 0)
    sys.modules["IPython"], sys.modules["IPython.display"] = top, mod
ns = {"__name__": "__main__"}
for n, src in enumerate(cells, 1):
    print(f"===== cell {n}", flush=True)
    exec(compile(src, f"cell {n}", "exec"), ns)
    if n == 1:
        ns.update(overrides)
        ns["ROI"] = tuple(ns["ROI"])
    if n == 4:                                   # no downloads in a test: a local stand-in for the MOTUM archive
        ns["TD"].fetch_open = lambda name, root, **k: __import__("pathlib").Path(motum_zip)
        ns["TD"].motum_index = lambda folder: ({"sub-0001": motum_case}, {})
"""


def test_notebook_runs_end_to_end_and_resumes(tmp_path):
    d = make_inputs(tmp_path / "src")
    drive = tmp_path / "drive" / "MyDrive" / "Brain_Tumor_Research"
    torch.manual_seed(0)
    legacy = save_checkpoint(drive / "experiments/SegResNet_BraTS2023/best_model/best_seg_resnet.pth", build_model("segresnet"), "segresnet")
    legacy_sha = sha256_file(legacy)
    shutil.copytree(tmp_path / "src" / "glioma", drive / "dataset" / "extracted")
    (drive / "dataset" / "processed").mkdir(parents=True)
    shutil.copy2(d["split"], drive / "dataset" / "processed" / "patient_split.json")
    (drive / "clean" / "shards").mkdir(parents=True)
    shutil.copy2(d["clean_manifest"], drive / "clean" / "clean_manifest.json")
    with zipfile.ZipFile(drive / "clean" / "shards" / "shard_0000.zip", "w") as zf:
        for f in sorted(Path(d["clean_root"]).rglob("*.nii.gz")):
            zf.write(f, f.relative_to(d["clean_root"]).as_posix())
    code_zip = make(drive / "code" / "braintumor_code.zip")

    case = next(iter(d["glioma_cases"].values()))
    motum_case = {"type": "glioma", "images": dict(zip(("t1", "t1ce", "t2", "flair"), case["image"])),
                  "masks": {"flair_abnormality": case["label"], "enhancing": case["label"]}}
    motum_zip = tmp_path / "motum.zip"
    with zipfile.ZipFile(motum_zip, "w") as zf:
        zf.writestr("MOTUM/Participants.xlsx", "stand-in")
    overrides = {"DRIVE_MOUNT": str(tmp_path / "drive"), "DRIVE_ROOT": str(drive), "CODE_ZIP": str(code_zip), "LEGACY_CHECKPOINT": str(legacy),
                 "LEGACY_SHA256": legacy_sha, "LOCAL_DIR": str(tmp_path / "local"), "EPOCHS": 2, "SAMPLES_PER_EPOCH": 3, "ROI": [32, 32, 32],
                 "VAL_INTERVAL": 1, "SELECT_VAL_PER_TYPE": 1, "HEAD_ONLY_EPOCHS": 1, "WARMUP_EPOCHS": 1, "NUM_WORKERS": 0, "CACHE_MODE": "none",
                 "OOF_OVERLAP": 0.25, "MIN_VAL_PER_CLASS": 1, "NEAR_DUP_THRESHOLD": 0.999999, "RUN_LOCKED_TEST": True, "ALLOW_CPU_FOR_TESTING": True,
                 "INSTALL_PACKAGES": False}
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps([code_cells(), overrides, str(motum_zip), motum_case]), encoding="utf-8")
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER, encoding="utf-8")
    env = {**__import__("os").environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}

    def run():
        r = subprocess.run([sys.executable, str(runner), str(spec)], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=1500)
        assert r.returncode == 0, r.stdout[-4000:] + "\n---\n" + r.stderr[-6000:]
        return r.stdout

    out = run()
    exp = drive / "experiments" / "Unified_CV_v2"
    for rel in ("unified_manifest.json", "leakage_audit.json", "cleaning/shortcut_audit.json", "final/unified_bundle.pth", "final/unified_bundle.card.json",
                "final/oof_summary.json", "final/evaluation/test_summary.json", "final/evaluation/knowledge_retention.json", "final/motum.json"):
        assert (exp / rel).exists(), (rel, out[-3000:])
    assert len(list((exp / "final" / "examples").rglob("*_3d_overview.png"))) == 3
    assert sha256_file(legacy) == legacy_sha and (drive / "model_archive/SegResNet_BraTS2023/best_seg_resnet.pth").exists()
    bundle_sha = sha256_file(exp / "final" / "unified_bundle.pth")

    again = run()                                                                     # a new Colab session: nothing is redone or overwritten
    assert again.count("already complete") == 5
    assert sha256_file(exp / "final" / "unified_bundle.pth") == bundle_sha
    assert len(json.loads((exp / "final/evaluation/test_set_usage.json").read_text())["entries"]) == 1 if (exp / "final/evaluation/test_set_usage.json").exists() else True
