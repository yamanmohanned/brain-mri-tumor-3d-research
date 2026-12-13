"""notebooks/colab_seg_resnet_brats2023.ipynb: structure checks and an END-TO-END execution of all 30 cells on tiny synthetic BraTS-2023-style data.

The execution test stubs only what cannot exist outside Colab (``google.colab.drive`` / ``userdata``) and replaces the Synapse network client by a fake that
serves a local zip through the same backend protocol. It runs the notebook twice - the second time in a fresh namespace after a simulated disconnect - and checks
that the second session skips finished work and RESUMES training instead of restarting. Synthetic data: this verifies the notebook's logic, not any model.
"""
import ast
import json
import re
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab_seg_resnet_brats2023.ipynb"

EXPECTED_TITLES = [
    "Project introduction and experiment configuration", "Google Colab environment verification", "GPU detection", "Secure secrets configuration", "Google Drive mounting",
    "GitHub repository cloning and authentication", "Dependency installation", "Environment compatibility verification", "Dataset authentication", "Dataset download",
    "Download integrity verification", "Dataset extraction", "Dataset organization and manifest generation", "Dataset inspection", "Patient-level train/validation/test split",
    "Preprocessing and transformations", "DataLoader configuration", "Model initialization", "Loss and optimizer configuration", "Training and validation functions",
    "Checkpointing system", "Automatic resume system", "Main training loop", "Training monitoring and TensorBoard", "Training visualization", "Best model loading",
    "Final test evaluation", "Prediction visualization", "Exporting experiment results", "Final experiment summary and verification"]


def load_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    out, current = [], None
    for c in cells:
        text = "".join(c["source"])
        if c["cell_type"] == "markdown":
            m = re.match(r"## Cell (\d+) - (.+)", text)
            current = (int(m.group(1)), m.group(2).split("\n")[0].strip(), text) if m else None
        elif current:
            out.append({"n": current[0], "title": current[1], "markdown": current[2], "code": text})
            current = None
    return nb, out


# ------------------------------------------------------------------------------------------------ static checks

def test_notebook_has_the_30_cells_in_the_required_order():
    nb, cells = load_cells()
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    assert [c["n"] for c in cells] == list(range(1, 31))
    for c, title in zip(cells, EXPECTED_TITLES):
        assert title.lower() in c["title"].lower(), (c["n"], c["title"], title)


def test_every_cell_documents_purpose_expected_output_and_user_action_and_has_code():
    _, cells = load_cells()
    for c in cells:
        for key in ("**Purpose.**", "**Expected output.**", "**Your action.**"):
            assert key in c["markdown"], (c["n"], key)
        assert len(c["code"].strip().splitlines()) >= 4, c["n"]


def test_every_code_cell_is_valid_python_without_placeholders():
    _, cells = load_cells()
    for c in cells:
        ast.parse(c["code"], filename=f"cell {c['n']}")
        assert not re.search(r"(?i)add your code here|\bTODO\b|\bFIXME\b|<your[- ]token>|pass\s*#\s*placeholder", c["code"]), c["n"]
        assert not re.search(r"^\s*[%!]", c["code"], re.M), f"cell {c['n']} uses IPython magics (keep cells plain Python)"


def test_no_secret_is_hardcoded_or_printed():
    _, cells = load_cells()
    raw = NB.read_text(encoding="utf-8")
    assert not re.search(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|syn[0-9]{6,}\s*[:=]\s*['\"][A-Za-z0-9]{30,}", raw)
    for c in cells:
        code = c["code"]
        assert not re.search(r"(?i)print\(.*(token|\b_tok\b|b64)", code), f"cell {c['n']} may print a secret"
        assert not re.search(r"x-access-token:[^@\s]*@", code), "a token must not be placed in a URL"
    secret_names = set(re.findall(r"userdata\.get\(\s*[\"'](\w+)[\"']", raw)) | set(re.findall(r"get_secret\(\s*[\"'](\w+)[\"']", raw))
    assert secret_names <= {"GITHUB_TOKEN", "SYNAPSE_AUTH_TOKEN"}


def test_deprecated_synapse_calls_are_not_used_anywhere():
    files = [NB, *sorted((ROOT / "braintumor" / "colab").glob("*.py"))]
    for f in files:
        txt = f.read_text(encoding="utf-8")
        code = "\n".join(l for l in txt.splitlines() if not l.strip().startswith(("#", '"""', "*", "(``")))
        assert not re.search(r"\bsyn\.get\(|\.getChildren\(|syncFromSynapse\(|import synapseutils|Synapse\.get\b", re.sub(r"(?s)\"\"\".*?\"\"\"", "", code)), f"deprecated call in {f.name}"


def _run_cell3_with_fake_gpu(monkeypatch, kernels_work: bool, arch_list):
    """Execute the REAL cell-3 code with a simulated Ada GPU (sm_89, 22 GB) whose torch build has no 'sm_89' entry."""
    import torch
    _, cells = load_cells()
    props = types.SimpleNamespace(name="NVIDIA L4", major=8, minor=9, total_memory=23034 * 2 ** 20)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (21.8 * 2 ** 30, 22.0 * 2 ** 30))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(arch_list))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    real_ones = torch.ones

    def fake_ones(*a, device=None, **k):
        if not kernels_work:
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
        return real_ones(*a, **k)
    monkeypatch.setattr(torch, "ones", fake_ones)
    ns = {"__name__": "__main__", "ALLOW_CPU_FOR_TESTING": False, "BATCH_SIZE": 2, "GB": 2 ** 30}
    exec(compile(cells[2]["code"], "<notebook cell 3>", "exec"), ns)
    return ns


def test_cell3_accepts_an_ada_gpu_that_has_no_exact_sm89_entry(monkeypatch, capsys):
    """Regression for the real Colab L4: 'sm_89 NOT in this torch build!' was printed although sm_86 binaries run on it (and cell 8 then aborted)."""
    ns = _run_cell3_with_fake_gpu(monkeypatch, kernels_work=True, arch_list=["sm_80", "sm_86", "sm_90", "sm_100"])
    out = capsys.readouterr().out
    assert ns["GPU_AVAILABLE"] and "NOT in this torch build" not in out
    assert "CUDA kernel test : OK" in out and "sm_80 sm_86 sm_90 sm_100" in out and "8.9" in out
    assert "micro-batch 2 x gradient accumulation 1 = effective batch 2" in out        # no longer claims micro-batch 4 for an effective batch of 2


def test_cell3_stops_with_advice_when_kernels_really_cannot_run(monkeypatch, capsys):
    with pytest.raises(RuntimeError, match="cannot run kernels.*Disconnect and delete runtime"):
        _run_cell3_with_fake_gpu(monkeypatch, kernels_work=False, arch_list=["sm_90"])
    assert "FAILED" in capsys.readouterr().out


def test_cell6_stops_when_the_repo_is_updated_under_already_loaded_code(tmp_path, monkeypatch):
    """Real Colab failure: the repo was updated by re-running cell 6, but Python still held the OLD braintumor modules, so cell 12 died with
    "module 'braintumor.colab.dataset_prep' has no attribute 'zip_uncompressed_bytes'". The cell must refuse to continue and say how to fix it."""
    import os
    import subprocess
    _, cells = load_cells()
    cell6 = next(c for c in cells if c["n"] == 6)["code"]
    gh = tmp_path / "gh" / "someone" / "repo.git"
    work = tmp_path / "work"
    def git(*a, cwd):                                                                     # cwd is mandatory: a forgotten one would touch the real checkout
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *a], cwd=cwd, check=True, capture_output=True, text=True)
    gh.parent.mkdir(parents=True)
    git("init", "--bare", str(gh), cwd=tmp_path)
    git("clone", str(gh), str(work), cwd=tmp_path)
    (work / "marker.txt").write_text("one")
    git("add", "marker.txt", cwd=work)
    git("commit", "-m", "one", cwd=work)
    git("push", "origin", "HEAD:main", cwd=work)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")                                           # the notebook's https://github.com/... URL -> the local bare repo
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.file://{tmp_path / 'gh'}/.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    ns = lambda: {"__name__": "__main__", "os": os, "sys": sys, "GITHUB_REPO": "someone/repo", "REPO_REF": "main", "REPO_DIR": str(tmp_path / "vm_repo"), "UPDATE_REPO_ON_RERUN": True}

    exec(compile(cell6, "<cell 6 first run>", "exec"), ns())                              # fresh clone: nothing to be stale about
    exec(compile(cell6, "<cell 6 rerun, no change>", "exec"), ns())                       # same commit: fine
    (work / "marker.txt").write_text("two")
    git("commit", "-am", "two", cwd=work)
    git("push", "origin", "HEAD:main", cwd=work)
    assert any(m.startswith("braintumor") for m in sys.modules)                           # old code is loaded in this process, as in the Colab kernel
    with pytest.raises(RuntimeError, match=r"updated \(\w+ -> \w+\) while the OLD code is still loaded.*Restart session.*from cell 1"):
        exec(compile(cell6, "<cell 6 after update>", "exec"), ns())
    exec(compile(cell6, "<cell 6 again>", "exec"), ns())                                  # repo now already at the new commit: no further complaint


# ------------------------------------------------------------------------------------------------ execution harness

@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    """A tiny BraTS-2023-style archive + a fake Synapse backend serving it."""
    from tests.test_colab_support import _zip_dir, case_ids, make_brats2023_like
    base = tmp_path_factory.mktemp("nbrun")
    src = base / "src" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    make_brats2023_like(src, case_ids(24), seed=11)
    archive = base / "serve" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip"
    archive.parent.mkdir()
    _zip_dir(src, archive)
    decoy = base / "serve" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip"
    decoy.write_bytes(b"not the training data")
    return {"base": base, "archive": archive, "decoy": decoy}


def make_fake_backend(staged, log):
    import hashlib

    class FakeSynapse:
        def __init__(self, cache_dir=None, secrets=()):
            self.secrets = list(secrets)

        def login(self, token):
            log.append("login")
            if token != "good-token":
                from braintumor.colab.synapse_data import SynapseAuthError
                raise SynapseAuthError("bad token")
            return "test-user"

        def _files(self):
            return [staged["archive"], staged["decoy"]]

        def walk(self, root_id):
            for i, f in enumerate(self._files()):
                yield {"id": f"syn{900 + i}", "name": f.name, "type": "file", "folder": "BraTS 2023 / Data"}

        def file_info(self, eid):
            from braintumor.colab.synapse_data import RemoteFile
            f = self._files()[int(eid[3:]) - 900]
            return RemoteFile(eid, f.name, f.stat().st_size, hashlib.md5(f.read_bytes()).hexdigest())

        def download(self, eid, dest_dir):
            log.append("download")
            f = self._files()[int(eid[3:]) - 900]
            out = Path(dest_dir) / f.name
            out.write_bytes(f.read_bytes())
            return out
    return FakeSynapse


def make_colab_stub(mount_root: Path):
    """``google.colab`` with Drive/Secrets behaviour. The real ``google`` namespace package (protobuf, used by TensorBoard) is kept; only ``colab`` is added."""
    class SecretNotFoundError(Exception):
        pass
    colab = types.ModuleType("google.colab")
    drive, userdata = types.SimpleNamespace(), types.SimpleNamespace()

    def mount(path, **kw):
        (Path(path) / "MyDrive").mkdir(parents=True, exist_ok=True)

    def get(name):
        import os
        if name not in os.environ:
            raise SecretNotFoundError(name)
        return os.environ[name]
    drive.mount, userdata.get = mount, get
    colab.drive, colab.userdata = drive, userdata
    return colab


OVERRIDES = {"EPOCHS": "3", "PATCH_SIZE": "(32, 32, 32)", "VAL_INTERVAL": "1", "CHECKPOINT_EVERY": "2", "WARMUP_EPOCHS": "1", "ALLOW_CPU_FOR_TESTING": "True", "USE_AMP": "False",
             "NUM_WORKERS": "0", "CACHE_MODE": '"persistent"', "UPDATE_REPO_ON_RERUN": "False", "SCAN_WORKERS": "2", "LEARNING_RATE": "1e-3", "SPLIT_FRACTIONS": "(0.70, 0.15, 0.15)"}


def apply_overrides(src: str, extra: dict) -> str:
    for k, v in {**OVERRIDES, **extra}.items():
        src, n = re.subn(rf"^{k}(\s*)=\s*[^#\n]+", f"{k}\\1= {v}   ", src, count=1, flags=re.M)
        assert n == 1, f"override target {k} not found in cell 1"
    return src


def run_notebook(cells, ns, upto: int, extra: dict, before: dict | None = None, start: int = 1):
    for c in cells:
        if not (start <= c["n"] <= upto):
            continue
        code = c["code"]
        if c["n"] == 1:
            code = apply_overrides(code, extra)
        if c["n"] == 7:
            code = re.sub(r"^REQUIRED = \[.*\]$", "REQUIRED = []", code, flags=re.M)             # no network installs in the test environment
        if before and c["n"] in before:
            before[c["n"]]()
        exec(compile(code, f"<notebook cell {c['n']}>", "exec"), ns)


@pytest.mark.slow
@pytest.mark.parametrize("scenario", ["roomy_drive", "small_drive_auto_local"])
def test_notebook_runs_end_to_end_survives_a_disconnect_and_resumes(staged, tmp_path, monkeypatch, capsys, scenario):
    """roomy_drive: everything on Drive. small_drive_auto_local: the free-15-GB-Drive case - only 2.5 GiB free on Drive, so cell 12 must unzip onto the VM's
    local disk, and after a simulated runtime recycle the second session must re-extract from the verified zip WITHOUT logging in or downloading again."""
    pytest.importorskip("IPython")
    import os
    import shutil
    from braintumor.colab import dataset_prep as DP
    from braintumor.colab import synapse_data as SD
    _, cells = load_cells()
    import google                                                                   # real namespace package (protobuf); we only add google.colab
    colab_stub = make_colab_stub(tmp_path)
    monkeypatch.setitem(sys.modules, "google.colab", colab_stub)
    monkeypatch.setattr(google, "colab", colab_stub, raising=False)
    monkeypatch.setenv("SYNAPSE_AUTH_TOKEN", "good-token")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("BRAINTUMOR_REGISTRY", raising=False)
    calls: list = []
    monkeypatch.setattr(SD, "RealSynapseBackend", make_fake_backend(staged, calls))
    monkeypatch.setattr(DP, "check_case_count", lambda n, expected=24: f"{n} complete cases (test archive)")
    local_data = tmp_path / "vm_local" / "brats2023_extracted"
    paths = {"DRIVE_MOUNT": f'"{tmp_path / "drive"}"', "LOCAL_CACHE_DIR": f'"{tmp_path / "cache"}"', "REPO_DIR": f'"{ROOT}"', "LOCAL_DATA_DIR": f'"{local_data}"'}
    small_drive = scenario == "small_drive_auto_local"
    if small_drive:
        real_usage = shutil.disk_usage

        def tight_drive(p):
            u = real_usage(p)
            return u._replace(free=int(2.5 * 2 ** 30)) if str(p).startswith(str(tmp_path / "drive")) else u
        monkeypatch.setattr(shutil, "disk_usage", tight_drive)

    # ---------------- session 1: setup, download, preflight, training that gets cut off after epoch 1 (time budget stands in for the disconnect)
    ns1 = {"__name__": "__main__"}
    run_notebook(cells, ns1, 23, {**paths, "MAX_HOURS_PER_SESSION": "1e-9"})
    assert calls == ["login", "download"], calls                                              # logged in once, downloaded once
    assert ns1["SYNAPSE_USER"] == "test-user" and ns1["REMOTE"].name.endswith("TrainingData.zip")   # the validation archive was not chosen
    assert ns1["SUMMARY"]["label_mapping_verified"] and ns1["SUMMARY"]["observed_label_values"] == [0, 1, 2, 3]
    assert os.environ["BRAINTUMOR_REGISTRY"].endswith("datasets_runtime.yaml")
    assert {k: len(v) for k, v in ns1["S"].items()} == {"train": 18, "val": 3, "test": 3}, {k: len(v) for k, v in ns1["S"].items()}
    assert ns1["PREFLIGHT"]["passed"] and ns1["RESULT"]["state"] == "paused_time_budget" and ns1["RESULT"]["last_completed_epoch"] == 1
    paths_obj = ns1["PATHS"]
    if small_drive:
        assert str(ns1["EXTRACT_DIR"]).startswith(str(local_data)) and not any(paths_obj.extracted.glob("*")), "nothing may be unzipped onto the small Drive"
    else:
        assert str(ns1["EXTRACT_DIR"]).startswith(str(paths_obj.extracted))
    assert paths_obj.latest_checkpoint.exists() and not (paths_obj.checkpoints / "checkpoint_epoch_002.pth").exists()
    split_sha = ns1["SPLIT"]["file_sha256"]
    out1 = capsys.readouterr().out
    leaks = [l for l in out1.splitlines() if "good-token" in l]
    assert not leaks, f"the token value appeared in notebook output: {leaks[:3]}"
    assert "saved & verified:" in out1 and "latest_checkpoint.pth (epoch 1," in out1

    # ---------------- session 2: brand-new namespace (= reconnected runtime), whole notebook again, now without the time budget
    calls.clear()
    monkeypatch.setattr(SD, "RealSynapseBackend", make_fake_backend(staged, calls))
    if small_drive:                                                                           # the VM is recycled: local disk (data + cache) is gone, Drive stays
        shutil.rmtree(local_data.parent, ignore_errors=True)
        shutil.rmtree(tmp_path / "cache", ignore_errors=True)
        assert not local_data.exists()
    ns2 = {"__name__": "__main__"}
    run_notebook(cells, ns2, 30, {**paths, "MAX_HOURS_PER_SESSION": "0.0"})
    out2 = capsys.readouterr().out
    assert calls == [] and ns2["BACKEND"] is None, "the second session must not log in or download again"
    assert "Synapse login skipped" in out2 and "re-using the saved split" in out2 and "preflight:" in out2 and "not repeated" in out2
    if small_drive:
        assert not ns2["DATASET_READY"] and ns2["EXTRACTION"]["skipped"] is False and str(ns2["EXTRACT_DIR"]).startswith(str(local_data))
        assert "Drive has only 2.5 GiB free" in out2 and "verified archive stays on Drive" in out2 and "NOTE: less than 30 GB free" in out2
        assert ns2["MANIFEST"]["data_root"].startswith(str(local_data))
    else:
        assert ns2["DATASET_READY"]
    assert ns2["SPLIT"]["file_sha256"] == split_sha and not ns2["SPLIT_CREATED"]
    assert ns2["TRAINER"].resumed_from == 1 and ns2["RESULT"]["state"] == "completed" and ns2["RESULT"]["last_completed_epoch"] == 3
    assert "RESUMED from latest_checkpoint.pth: last completed epoch 1" in out2
    import pandas as pd
    h = pd.read_csv(paths_obj.history_csv)
    assert h.epoch.tolist() == [1, 2, 3]                                                      # continuous history, epoch 1 not repeated
    assert list((paths_obj.logs / "history_backups").glob("*.csv"))
    # final checks of cell 30 + results
    assert all(ns2["fin"]), "cell 30 reported a failed check"
    assert "ALL CHECKS PASSED" in out2 and "good-token" not in out2
    assert ns2["TEST_RES"]["n_patients"] == 3 and ns2["VAL_RES"]["n_patients"] == 3 and ns2["TEST_RES"]["n_exams"] == 3
    assert "3 exams from 3 patients" in out2
    sess = [json.loads(l) for l in (paths_obj.logs / "sessions.jsonl").read_text().splitlines()]      # preflight scratch runs are not in the real experiment's log
    assert [(x["start_epoch"], x["resumed_from"]) for x in sess] == [(1, None), (2, 1)] and sess[0]["code_commit"] == sess[1]["code_commit"] and sess[0]["code_commit"]
    assert list(paths_obj.reports.glob("*_report_*.md")) and list(paths_obj.reports.glob("*_summary_*.json"))
    assert len(list((paths_obj.predictions / "test").glob("*_pred.nii.gz"))) == 3
    assert len(json.loads((paths_obj.evaluation / "test_usage_log.json").read_text())["entries"]) == 1
    # the best model on disk is in the repo's inference format and records the split it was selected on
    from braintumor.model import read_card
    assert read_card(paths_obj.best_checkpoint)["manifest_sha256"] == split_sha

    # ---------------- a third run of the evaluation cell with the SAME checkpoint is allowed; guard against a different one is covered in test_colab_support
    ns2["ALLOW_REPEAT_TEST_EVAL"] = False
    run_notebook(cells, ns2, 27, {**paths}, start=27)
    assert len(json.loads((paths_obj.evaluation / "test_usage_log.json").read_text())["entries"]) == 2
