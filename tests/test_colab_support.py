"""Tests of the Colab support layer (braintumor.colab.*) on tiny SYNTHETIC BraTS-2023-structured data.

They verify code paths - atomic checkpoints, resume, skip-if-present downloads, label gating, patient-level splits, secret redaction - not model quality.
The live Synapse API calls cannot be tested offline; the downloader is exercised through a fake backend that follows the same protocol as ``RealSynapseBackend``.
"""
import copy
import dataclasses
import importlib.util
import hashlib
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from braintumor.colab import checkpointing as C
from braintumor.colab import dataset_prep as D
from braintumor.colab import synapse_data as S
from braintumor.colab.paths import ExperimentPaths, atomic_write_bytes, atomic_write_json, read_json
from braintumor.colab.trainer import ColabTrainConfig, Trainer, core_config_hash, preflight_status, run_preflight
from tests.phantom import make_phantom

MODS = ("t1", "t1ce", "t2", "flair")
SUFFIX = {"t1": "t1n", "t1ce": "t1c", "t2": "t2w", "flair": "t2f"}


# ------------------------------------------------------------------------------------------------ fixtures

def make_brats2023_like(root: Path, ids: list[str], shape=(48, 52, 40), seed=0, et_label=3) -> None:
    """BraTS-2023-style folders: BraTS-GLI-NNNNN-EEE/<id>-{t1n,t1c,t2w,t2f,seg}.nii.gz with ET = 3 (or another value, to test the label gate)."""
    rng = np.random.default_rng(seed)
    for k, cid in enumerate(ids):
        r = rng.uniform(5, 9, 3)
        ph = make_phantom(shape, (1, 1, 1), "ras", tuple(r), center_frac=tuple(rng.uniform(0.4, 0.6, 3)), n_et=bool(k % 4), seed=int(rng.integers(1e6)))
        seg = ph["seg"].copy()
        seg[seg == 4] = et_label
        d = Path(root) / cid
        d.mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(MODS):
            nib.save(nib.Nifti1Image(ph["data"][i], ph["affine"]), str(d / f"{cid}-{SUFFIX[m]}.nii.gz"))
        nib.save(nib.Nifti1Image(seg.astype(np.int16), ph["affine"]), str(d / f"{cid}-seg.nii.gz"))


def case_ids(n: int, start: int = 0) -> list[str]:
    return [f"BraTS-GLI-{i:05d}-000" for i in range(start, start + n)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("colab")
    root = base / "extracted" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    ids = case_ids(14)
    make_brats2023_like(root, ids, seed=5)
    spec = D.load_repo_spec()
    droot, cases, skipped = D.discover(base / "extracted", spec)
    recs = D.scan_cases(cases, workers=2)
    summary = D.summarize_scan(recs, spec)
    return {"base": base, "root": root, "ids": ids, "spec": spec, "droot": droot, "cases": cases, "recs": recs, "summary": summary, "skipped": skipped}


# ------------------------------------------------------------------------------------------------ paths / secrets / redaction

def test_layout_matches_the_requested_structure_and_is_writable(tmp_path):
    p = ExperimentPaths(tmp_path / "Brain_Tumor_Research", "SegResNet_BraTS2023").create()
    for d in ("dataset/raw", "dataset/extracted", "dataset/processed", "reports", *(f"experiments/SegResNet_BraTS2023/{s}" for s in
              ("checkpoints", "best_model", "logs", "tensorboard", "predictions", "evaluation", "visualizations", "configurations"))):
        assert (p.root / d).is_dir(), d
    assert p.check_writable() == []
    assert p.dataset_manifest == p.root / "dataset" / "dataset_manifest.json"
    assert "SegResNet_BraTS2023/" in p.tree(max_depth=3) and "checkpoints/" in p.tree(max_depth=3)


def test_atomic_write_leaves_no_temp_files_and_replaces_whole_content(tmp_path):
    f = tmp_path / "a.json"
    atomic_write_json(f, {"x": 1})
    atomic_write_json(f, {"x": 2})
    assert read_json(f) == {"x": 2}
    assert [q.name for q in tmp_path.iterdir()] == ["a.json"]


def test_secret_lookup_uses_environment_and_never_echoes_value(monkeypatch):
    monkeypatch.setenv("SYNAPSE_AUTH_TOKEN", "tok-1234567890abcdef")
    assert S.get_secret("SYNAPSE_AUTH_TOKEN") == "tok-1234567890abcdef"
    monkeypatch.delenv("SYNAPSE_AUTH_TOKEN")
    with pytest.raises(S.SecretError) as e:
        S.get_secret("SYNAPSE_AUTH_TOKEN")
    assert "Notebook access" in str(e.value) and "key icon" in str(e.value)
    assert S.get_secret("SYNAPSE_AUTH_TOKEN", required=False) is None


def test_redact_removes_tokens_in_messages():
    tok = "eyJhbGciOiJSUzI1NiJ9.abcdefghijklmnop"
    msg = f"401 for header Authorization: Bearer {tok} and authToken={tok} also ghp_" + "a" * 30
    out = S.redact(msg, [tok])
    assert tok not in out and "ghp_" + "a" * 30 not in out and "***" in out


# ------------------------------------------------------------------------------------------------ downloader (fake backend)

class FakeBackend:
    def __init__(self, files: dict, folder="Training Data"):
        self.files, self.folder = files, folder
        self.calls, self.fail_first, self.exc, self.corrupt = [], 0, None, False

    def login(self, token):
        if token != "good-token":
            raise S.SynapseAuthError("bad token")
        return "tester"

    def walk(self, root_id):
        for i, name in enumerate(self.files):
            yield {"id": f"syn{100 + i}", "name": name, "type": "file", "folder": self.folder}

    def _name(self, eid):
        return list(self.files)[int(eid[3:]) - 100]

    def file_info(self, eid):
        n = self._name(eid)
        return S.RemoteFile(eid, n, len(self.files[n]), hashlib.md5(self.files[n]).hexdigest())

    def download(self, eid, dest_dir):
        self.calls.append(eid)
        if self.exc:
            raise self.exc
        if self.fail_first:
            self.fail_first -= 1
            raise ConnectionError("connection reset by peer")
        n = self._name(eid)
        data = self.files[n][:-5] + b"XXXXX" if self.corrupt else self.files[n]
        p = Path(dest_dir) / n
        p.write_bytes(data)
        return p


PAYLOAD = {"ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip": b"A" * 5000, "ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip": b"B" * 100,
           "BraTS2023-MEN-Training.zip": b"C" * 100, "readme.txt": b"hello"}


def make_downloader(tmp_path, backend, **kw):
    logs = []
    return S.SynapseDownloader(backend, tmp_path / "raw", tmp_path / "raw" / "rec.json", log=logs.append, sleep=lambda s: None, **kw), logs


def test_discovery_selects_only_the_glioma_training_archive(tmp_path):
    dl, _ = make_downloader(tmp_path, FakeBackend(PAYLOAD))
    cands = dl.discover("syn51156910")
    assert [c.name for c in cands] == ["ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip"]
    assert dl.choose(cands).size == 5000


def test_ambiguous_candidates_are_refused_not_guessed(tmp_path):
    files = {"GLI-TrainingData-A.zip": b"1", "GLI-TrainingData-B.zip": b"2"}
    dl, _ = make_downloader(tmp_path, FakeBackend(files))
    cands = dl.discover("syn1")
    with pytest.raises(S.DownloadError, match="refusing to guess"):
        dl.choose(cands)
    assert dl.choose(cands, entity_id="syn101").name == "GLI-TrainingData-B.zip"


def test_download_then_rerun_does_not_download_again(tmp_path):
    be = FakeBackend(PAYLOAD)
    dl, logs = make_downloader(tmp_path, be)
    remote = dl.choose(dl.discover("syn1"))
    p = dl.ensure(remote)
    assert p.read_bytes() == PAYLOAD[remote.name] and len(be.calls) == 1
    p2 = dl.ensure(remote)                                   # second session: record matches -> no network
    assert p2 == p and len(be.calls) == 1
    assert any("nothing to download" in line for line in logs)
    rec = read_json(tmp_path / "raw" / "rec.json")
    assert rec["files"][remote.name]["md5"] == hashlib.md5(PAYLOAD[remote.name]).hexdigest()


def test_existing_complete_file_without_record_is_hashed_not_redownloaded(tmp_path):
    be = FakeBackend(PAYLOAD)
    dl, _ = make_downloader(tmp_path, be)
    remote = dl.choose(dl.discover("syn1"))
    (tmp_path / "raw").mkdir(exist_ok=True)
    (tmp_path / "raw" / remote.name).write_bytes(PAYLOAD[remote.name])
    dl.ensure(remote)
    assert be.calls == []


def test_partial_or_corrupt_local_file_is_replaced(tmp_path):
    be = FakeBackend(PAYLOAD)
    dl, logs = make_downloader(tmp_path, be)
    remote = dl.choose(dl.discover("syn1"))
    (tmp_path / "raw").mkdir(exist_ok=True)
    (tmp_path / "raw" / remote.name).write_bytes(PAYLOAD[remote.name][:1000])      # interrupted earlier download
    p = dl.ensure(remote)
    assert p.read_bytes() == PAYLOAD[remote.name] and len(be.calls) == 1
    assert any("existing copy rejected" in line for line in logs)


def test_transient_errors_are_retried_with_backoff(tmp_path):
    be = FakeBackend(PAYLOAD)
    be.fail_first = 2
    waits = []
    dl = S.SynapseDownloader(be, tmp_path / "raw", tmp_path / "raw" / "rec.json", log=lambda s: None, sleep=waits.append, backoff_s=1)
    remote = dl.choose(dl.discover("syn1"))
    dl.ensure(remote)
    assert len(be.calls) == 3 and waits == [1.0, 2.0]


def test_auth_and_access_errors_are_not_retried_and_explain_the_requirement(tmp_path):
    be = FakeBackend(PAYLOAD)
    dl, _ = make_downloader(tmp_path, be)
    remote = dl.choose(dl.discover("syn1"))
    be.exc = S.SynapseAccessError(S.SYNAPSE_DOWNLOAD_HELP)
    with pytest.raises(S.SynapseAccessError, match="data-access"):
        dl.ensure(remote)
    assert len(be.calls) == 1


def test_md5_mismatch_after_download_quarantines_the_file(tmp_path):
    be = FakeBackend(PAYLOAD)
    be.corrupt = True
    dl, _ = make_downloader(tmp_path, be)
    remote = dl.choose(dl.discover("syn1"))
    with pytest.raises(S.DownloadError, match="failed verification"):
        dl.ensure(remote)
    assert not (tmp_path / "raw" / remote.name).exists() and (tmp_path / "raw" / (remote.name + ".corrupt")).exists()


def test_token_never_appears_in_logs_or_error_messages(tmp_path):
    tok = "SECRET-TOKEN-VALUE-0123456789"
    be = FakeBackend(PAYLOAD)
    be.exc = RuntimeError(f"HTTP 500 while sending Authorization: Bearer {tok} to server")
    logs = []
    dl = S.SynapseDownloader(be, tmp_path / "raw", tmp_path / "raw" / "rec.json", log=logs.append, sleep=lambda s: None, max_retries=2, secrets=[tok])
    remote = dl.choose(dl.discover("syn1"))
    with pytest.raises(S.DownloadError) as e:
        dl.ensure(remote)
    assert tok not in "\n".join(logs) and tok not in str(e.value)


def test_insufficient_disk_space_is_reported_before_downloading(tmp_path, monkeypatch):
    be = FakeBackend(PAYLOAD)
    dl, _ = make_downloader(tmp_path, be)
    remote = dl.choose(dl.discover("syn1"))
    big = dataclasses.replace(remote, size=10 ** 15)
    with pytest.raises(S.DownloadError, match="not enough free space"):
        dl.ensure(big)
    assert be.calls == []


# ------------------------------------------------------------------------------------------------ extraction

def _zip_dir(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(src.parent))


def test_extraction_is_resumable_verified_and_skips_when_complete(world, tmp_path):
    zp = tmp_path / "train.zip"
    _zip_dir(world["root"], zp)
    out = tmp_path / "extracted"
    a = D.extract_zip(zp, out, log=lambda s: None)
    assert a["skipped"] is False and a["n_files"] == 14 * 5
    b = D.extract_zip(zp, out, log=lambda s: None)
    assert b["skipped"] is True
    victim = next(out.rglob("*-seg.nii.gz"))
    victim.unlink()
    (next(out.rglob("*-t1n.nii.gz"))).write_bytes(b"truncated")                       # wrong size -> must be re-extracted too
    c = D.extract_zip(zp, out, log=lambda s: None)
    assert c["skipped"] is False and victim.exists() and nib.load(str(victim)).shape == (48, 52, 40)
    assert not list(out.rglob("*.part"))


def test_extraction_rejects_path_traversal(tmp_path):
    zp = tmp_path / "evil.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        D.extract_zip(zp, tmp_path / "out", log=lambda s: None)
    assert not (tmp_path / "escape.txt").exists()


# ------------------------------------------------------------------------------------------------ registry, scan, label gate

def test_brats2023_registry_entry_finds_the_new_file_names_and_et_is_3(world):
    assert world["spec"].label_ints == (1, 2, 3) and world["spec"].verified is False
    assert len(world["cases"]) == 14 and not world["skipped"]
    c = world["cases"]["BraTS-GLI-00000-000"]
    assert [Path(f).name.split("-")[-1].split(".")[0] for f in c["image"]] == ["t1n", "t1c", "t2w", "t2f"]      # model channel order T1, T1ce, T2, FLAIR
    assert Path(c["label"]).name.endswith("-seg.nii.gz") and (c["ncr"], c["ed"], c["et"]) == (1, 2, 3)


def test_scan_confirms_label_mapping_and_unlocks_only_a_runtime_registry(world, tmp_path):
    s = world["summary"]
    assert s["label_mapping_verified"] and s["observed_label_values"] == [0, 1, 2, 3] and s["n_problem_cases"] == 0 and s["n_patients"] == 14
    assert world["spec"].verified is False                                              # the repo spec itself is untouched
    out = D.write_runtime_registry(tmp_path / "reg.yaml", s)
    from braintumor.datasets import load_registry
    assert load_registry(out)["brats2023_gli"].verified is True
    assert D.verified_spec(s).verified is True
    D.verified_spec(s).require_usable()


def test_et4_convention_is_detected_and_blocks_training(tmp_path):
    root = tmp_path / "x" / "BraTS2023-like"
    make_brats2023_like(root, case_ids(10), seed=2, et_label=4)                         # BraTS 2020/2021 convention in 2023 file names
    spec = D.load_repo_spec()
    _, cases, _ = D.discover(tmp_path / "x", spec)
    s = D.summarize_scan(D.scan_cases(cases, workers=1), spec)
    assert not s["label_mapping_verified"] and 4 in s["undeclared_label_values"]
    with pytest.raises(RuntimeError, match="refusing to mark"):
        D.write_runtime_registry(tmp_path / "reg.yaml", s)
    with pytest.raises(RuntimeError, match="not verified"):
        D.verified_spec(s)


def test_scan_flags_grid_mismatch_and_missing_tumour(tmp_path):
    root = tmp_path / "x" / "ds"
    ids = case_ids(4)
    make_brats2023_like(root, ids, seed=1)
    seg_p = root / ids[0] / f"{ids[0]}-seg.nii.gz"
    s = nib.load(str(seg_p))
    nib.save(nib.Nifti1Image(np.zeros(s.shape, np.int16), s.affine), str(seg_p))                     # tumour-free mask
    t2 = root / ids[1] / f"{ids[1]}-t2w.nii.gz"
    img = nib.load(str(t2))
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj)[:-2], img.affine), str(t2))                    # different shape
    spec = D.load_repo_spec()
    _, cases, _ = D.discover(tmp_path / "x", spec)
    recs = {r["id"]: r for r in D.scan_cases(cases, workers=1)}
    assert "no tumour in ground truth" in recs[ids[0]]["problems"]
    assert any("t2 shape" in p for p in recs[ids[1]]["problems"])
    assert not recs[ids[2]]["problems"]


def test_scan_cache_is_reused(world, tmp_path, monkeypatch):
    cache = tmp_path / "scan.json"
    D.scan_cases(world["cases"], workers=1, cache_path=cache)
    monkeypatch.setattr(D, "scan_case", lambda c: (_ for _ in ()).throw(AssertionError("rescanned")))
    again = D.scan_cases(world["cases"], workers=1, cache_path=cache)
    assert len(again) == 14


def test_case_count_check():
    assert "expected 1251" in D.check_case_count(1251)
    assert "actually on disk" in D.check_case_count(1200)
    with pytest.raises(RuntimeError, match="incomplete"):
        D.check_case_count(300)


def test_label_conversion_uses_et3_and_monai_default_would_be_wrong():
    from braintumor.data import _regions_transform
    lab = torch.zeros(1, 4, 4, 4)
    lab[0, 0, 0, 0], lab[0, 1, 0, 0], lab[0, 2, 0, 0], lab[0, 3, 0, 0] = 1, 2, 3, 4          # NCR, ED, ET(2023), stray 4
    out = _regions_transform()(keys="label")({"label": lab, "ncr": 1, "ed": 2, "et": 3})["label"]
    tc, wt, et = out[0, :, 0, 0], out[1, :, 0, 0], out[2, :, 0, 0]
    assert tc[:4].tolist() == [1, 0, 1, 0] and wt[:4].tolist() == [1, 1, 1, 0] and et[:4].tolist() == [0, 0, 1, 0]
    from monai.transforms import ConvertToMultiChannelBasedOnBratsClasses
    legacy = ConvertToMultiChannelBasedOnBratsClasses()(lab[0:1])
    assert legacy[2, 2, 0, 0] == 0          # MONAI's built-in transform expects ET = 4 and would silently drop every 2023 enhancing-tumour voxel


# ------------------------------------------------------------------------------------------------ split

def _records(ids, wt=None):
    wt = wt or {i: 10.0 + 3 * k for k, i in enumerate(ids)}
    return [{"id": i, "patient": D.patient_key(i), "problems": [], "gt_WT_cm3": wt[i], "gt_ET_cm3": 1.0 if k % 5 else 0.0} for k, i in enumerate(ids)]


def test_patient_key_groups_exams_of_one_patient():
    assert D.patient_key("BraTS-GLI-00005-001") == "BraTS-GLI-00005" == D.patient_key("BraTS-GLI-00005-000")


def test_split_is_patient_level_stratified_deterministic_and_complete():
    ids = [f"BraTS-GLI-{p:05d}-{e:03d}" for p in range(300) for e in ((0,) if p % 10 else (0, 1))]
    recs = _records(ids)
    sp, info = D.make_patient_split(recs, seed=42)
    allc = sum(sp.values(), [])
    assert sorted(allc) == sorted(ids) and len(set(allc)) == len(allc)
    key = lambda s: {D.patient_key(i) for i in sp[s]}
    assert not key("train") & key("val") and not key("train") & key("test") and not key("val") & key("test")     # exams of a patient never straddle splits
    n_pat = info["n_patients"]
    assert sum(n_pat.values()) == 300 and abs(n_pat["train"] / 300 - 0.70) < 0.02 and abs(n_pat["val"] / 300 - 0.15) < 0.02
    sp2, _ = D.make_patient_split(recs, seed=42)
    assert sp == sp2
    assert D.make_patient_split(recs, seed=7)[0] != sp
    assert info["patients_with_several_exams"] == 30


def test_problem_cases_are_excluded_and_listed():
    ids = case_ids(30)
    recs = _records(ids)
    recs[3]["problems"] = ["no tumour in ground truth"]
    sp, info = D.make_patient_split(recs)
    assert ids[3] not in sum(sp.values(), []) and info["excluded_cases"][0]["id"] == ids[3]


def test_saved_split_is_reused_and_dataset_change_is_refused(tmp_path):
    ids = case_ids(40)
    recs = _records(ids)
    p = tmp_path / "split.json"
    man, created = D.load_or_create_split(p, recs, log=lambda s: None)
    assert created and man["counts"]["train"] + man["counts"]["val"] + man["counts"]["test"] == 40
    man2, created2 = D.load_or_create_split(p, recs, seed=999, log=lambda s: None)        # different seed is ignored: the saved split wins
    assert not created2 and man2["splits"] == man["splits"] and man2["file_sha256"] == man["file_sha256"]
    with pytest.raises(D.SplitError, match="dataset changed"):
        D.load_or_create_split(p, recs[:-3], log=lambda s: None)
    obj = json.loads(p.read_text())
    obj["splits"]["test"].append(obj["splits"]["train"][0])
    p.write_text(json.dumps(obj))
    with pytest.raises(D.SplitError):                                                    # tampering (leakage) is detected on load
        D.load_or_create_split(p, recs, log=lambda s: None)


# ------------------------------------------------------------------------------------------------ RNG / checkpoints

def test_rng_state_roundtrip_reproduces_all_generators(tmp_path):
    import random
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    st = C.capture_rng()
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    C.restore_rng(st)
    assert a == (random.random(), np.random.rand(), torch.rand(1).item())
    torch.save({"rng": st}, tmp_path / "rng.pth")
    assert torch.load(tmp_path / "rng.pth", weights_only=True)["rng"]["python"][0] == st["python"][0]      # loads without pickle code execution


def tiny_state(epoch, model=None, nan=False):
    m = model or torch.nn.Linear(3, 2)
    if nan:
        with torch.no_grad():
            m.weight[0, 0] = float("nan")
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
    return {"epoch": epoch, "model": m.state_dict(), "optimizer": opt.state_dict(), "scheduler": sch.state_dict(), "scaler": {}, "best_val_dice": 0.5, "best_epoch": 1,
            "bad_checks": 0, "history": [{"epoch": e, "train_loss": 1.0 / e} for e in range(1, epoch + 1)], "rng": C.capture_rng(), "config": {"lr": 1e-3}}


def test_latest_is_atomic_verified_rotated_and_indexed(tmp_path):
    p = ExperimentPaths(tmp_path, "e").create()
    mgr = C.CheckpointManager(p, log=lambda s: None)
    for e in (1, 2, 3):
        r = mgr.save_latest(tiny_state(e))
    assert C.verify_checkpoint(p.latest_checkpoint)["epoch"] == 3 and C.verify_checkpoint(mgr.prev_path)["epoch"] == 2
    assert r["sha256"] == hashlib.sha256(p.latest_checkpoint.read_bytes()).hexdigest()
    idx = read_json(mgr.index_path)
    assert idx["entries"]["latest_checkpoint.pth"]["epoch"] == 3
    assert not [f for f in p.checkpoints.iterdir() if ".tmp-" in f.name]
    mgr.save_periodic(3)
    assert C.verify_checkpoint(p.checkpoints / "checkpoint_epoch_003.pth")["epoch"] == 3


def test_failed_or_nonfinite_save_never_damages_the_existing_checkpoint(tmp_path, monkeypatch):
    p = ExperimentPaths(tmp_path, "e").create()
    mgr = C.CheckpointManager(p, log=lambda s: None)
    mgr.save_latest(tiny_state(1))
    before = p.latest_checkpoint.read_bytes()
    with pytest.raises(C.NonFiniteStateError):
        mgr.save_latest(tiny_state(2, nan=True))
    assert p.latest_checkpoint.read_bytes() == before
    real = torch.save

    def dying_save(obj, f, *a, **k):                       # simulates the VM dying mid-write: half a file, then an exception
        real(obj, f)
        with open(f, "r+b") as fh:
            fh.truncate(fh.seek(0, 2) // 2)
        raise OSError("disk went away")
    monkeypatch.setattr(torch, "save", dying_save)
    with pytest.raises(OSError):
        mgr.save_latest(tiny_state(2))
    monkeypatch.setattr(torch, "save", real)
    assert p.latest_checkpoint.read_bytes() == before and not [f for f in p.checkpoints.iterdir() if ".tmp-" in f.name]


def test_truncated_latest_is_detected_and_resume_falls_back(tmp_path):
    p = ExperimentPaths(tmp_path, "e").create()
    msgs = []
    mgr = C.CheckpointManager(p, log=msgs.append)
    for e in (1, 2, 3):
        mgr.save_latest(tiny_state(e))
    p.latest_checkpoint.write_bytes(p.latest_checkpoint.read_bytes()[:200])           # corrupt the newest file (e.g. interrupted Drive sync)
    with pytest.raises(C.CheckpointError):
        C.verify_checkpoint(p.latest_checkpoint)
    path, ck = mgr.find_resume()
    assert path == mgr.prev_path and ck["epoch"] == 2 and any("skipping unusable" in m for m in msgs)
    mgr.prev_path.unlink()
    assert mgr.find_resume() is None


def test_no_checkpoint_means_fresh_start(tmp_path):
    assert C.CheckpointManager(ExperimentPaths(tmp_path, "e").create(), log=lambda s: None).find_resume() is None


# ------------------------------------------------------------------------------------------------ trainer end-to-end (CPU, phantoms)

@pytest.fixture(scope="module")
def items(world):
    spec = D.verified_spec(world["summary"])
    _, cases, _ = D.discover(world["base"] / "extracted", spec)
    ids = sorted(cases)
    return {"train": D.light_items(cases, ids[:8]), "val": D.light_items(cases, ids[8:11]), "test": D.light_items(cases, ids[11:]), "cases": cases}


def cpu_cfg(**kw):
    base = dict(experiment="e", epochs=3, warmup_epochs=1, roi=(32, 32, 32), batch_size=2, val_interval=1, checkpoint_every=2, num_workers=0, cache_mode="persistent",
                amp=False, device="cpu", allow_cpu=True, tensorboard=True, lr=1e-3, patience=0)
    base.update(kw)
    return ColabTrainConfig(**base)


@pytest.fixture(scope="module")
def runs(items, tmp_path_factory):
    """One uninterrupted 3-epoch run and one run interrupted after epoch 1 and resumed by a brand-new Trainer (= a reconnected Colab session)."""
    base = tmp_path_factory.mktemp("runs")
    out = {}
    pa = ExperimentPaths(base / "A", "e").create()
    ta = Trainer(cpu_cfg(), pa, items["train"], items["val"], "sha-x", cache_root=base / "cacheA")
    out["status_a"], out["hist_a"], out["pa"] = ta.fit(), ta.history, pa
    pb = ExperimentPaths(base / "B", "e").create()
    t1 = Trainer(cpu_cfg(), pb, items["train"], items["val"], "sha-x", cache_root=base / "cacheB")
    out["status_b1"] = t1.fit(stop_after_epoch=1)
    t2 = Trainer(cpu_cfg(), pb, items["train"], items["val"], "sha-x", cache_root=base / "cacheB")
    out["status_b2"], out["hist_b"], out["pb"], out["t2"] = t2.fit(), t2.history, pb, t2
    return out


@pytest.mark.slow
def test_training_writes_every_requested_artefact(runs):
    p = runs["pa"]
    assert runs["status_a"]["state"] == "completed" and runs["status_a"]["last_completed_epoch"] == 3
    for f in (p.latest_checkpoint, p.best_checkpoint, p.checkpoints / "checkpoint_epoch_002.pth", p.checkpoints / "checkpoint_epoch_003.pth", p.checkpoints / "checkpoint_index.json",
              p.history_csv, p.training_log, p.status_json, p.configurations / "config_resolved.json", p.best_model / "best_seg_resnet.card.json"):
        assert f.exists(), f.name
    if importlib.util.find_spec("tensorboard"):                    # optional: training carries on without it
        assert list(p.tensorboard.glob("events.out.tfevents.*"))
    import pandas as pd
    df = pd.read_csv(p.history_csv)
    assert df.epoch.tolist() == [1, 2, 3] and df.val_dice_mean.between(0, 1).all() and df.val_loss.notna().all()
    assert {"train_loss", "val_loss", "val_dice_TC", "val_precision_WT", "val_recall_ET", "lr", "epoch_seconds"} <= set(df.columns)
    assert df.lr.iloc[0] < df.lr.iloc[1]                                       # warm-up: LR rises after epoch 1 (1 warm-up epoch)
    ck = C.verify_checkpoint(p.latest_checkpoint)
    assert ck["epoch"] == 3 and len(ck["history"]) == 3 and ck["config"]["manifest_sha256"] == "sha-x" and "numpy" in ck["rng"]
    from braintumor.model import load_checkpoint
    _, info = load_checkpoint(p.best_checkpoint, "segresnet")
    assert info["card"]["manifest_sha256"] == "sha-x" and "NOT a test result" in info["card"]["note"]


@pytest.mark.slow
def test_interrupted_and_resumed_run_equals_the_uninterrupted_run(runs):
    assert runs["status_b1"]["state"] == "paused_by_caller" and runs["status_b1"]["last_completed_epoch"] == 1
    assert runs["t2"].resumed_from == 1 and runs["status_b2"]["state"] == "completed"
    a, b = runs["hist_a"], runs["hist_b"]
    assert [h["epoch"] for h in b] == [1, 2, 3]
    for key in ("train_loss", "val_loss", "val_dice_mean", "lr"):
        np.testing.assert_allclose([h[key] for h in a], [h[key] for h in b], rtol=1e-4, atol=1e-6, err_msg=key)
    assert list((runs["pb"].logs / "history_backups").glob("training_history_before_resume_at_epoch001_*.csv"))           # earlier history preserved
    wa = torch.load(runs["pa"].latest_checkpoint, weights_only=True)["model"]
    wb = torch.load(runs["pb"].latest_checkpoint, weights_only=True)["model"]
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=1e-3, atol=1e-5)


@pytest.mark.slow
def test_resuming_a_finished_run_does_nothing_and_config_changes_are_refused(runs, items, tmp_path):
    p = runs["pa"]
    t = Trainer(cpu_cfg(), p, items["train"], items["val"], "sha-x", cache_root=tmp_path / "c")
    assert t.fit()["state"] == "completed" and len(t.history) == 3
    with pytest.raises(C.CheckpointError, match="configuration differs"):
        Trainer(cpu_cfg(lr=5e-3), p, items["train"], items["val"], "sha-x", cache_root=tmp_path / "c").fit()
    with pytest.raises(C.CheckpointError, match="manifest_sha256"):
        Trainer(cpu_cfg(), p, items["train"], items["val"], "OTHER-SPLIT", cache_root=tmp_path / "c").fit()
    assert C.verify_checkpoint(p.latest_checkpoint)["epoch"] == 3                           # the refusals left the checkpoint alone


@pytest.mark.slow
def test_dry_run_exercises_real_steps_but_leaves_the_experiment_untouched(items, tmp_path):
    p = ExperimentPaths(tmp_path, "e").create()
    t = Trainer(cpu_cfg(), p, items["train"], items["val"], "s", cache_root=tmp_path / "c")
    t.build()
    w0 = {k: v.clone() for k, v in t.model.state_dict().items()}
    rng0, lr0, ep0 = torch.get_rng_state().clone(), t.opt.param_groups[0]["lr"], t.sched.last_epoch
    r = t.dry_run(n_batches=2, n_val=1)
    assert np.isfinite(r["train_loss"]) and 0 <= r["val"]["val_dice_mean"] <= 1 and r["seconds_per_train_batch"] > 0
    assert all(torch.equal(w0[k], v) for k, v in t.model.state_dict().items())                   # weights restored bit for bit
    assert t.opt.param_groups[0]["lr"] == lr0 and t.sched.last_epoch == ep0 and torch.equal(rng0, torch.get_rng_state())
    assert not any(q.grad is not None for q in t.model.parameters())
    assert not p.latest_checkpoint.exists()                                                       # a dry run writes no checkpoint


@pytest.mark.slow
def test_partially_built_cache_does_not_break_batches_after_a_resume(items, tmp_path):
    """Regression: MONAI's PersistentDataset returns freshly computed items and cache hits with different types for CropForegroundd's bookkeeping keys, so a
    batch mixing both crashed the collate. This is exactly the situation after a disconnect while the cache was only partly built."""
    from monai.data import list_data_collate
    p = ExperimentPaths(tmp_path, "e").create()
    t = Trainer(cpu_cfg(batch_size=2), p, items["train"], items["val"], "s", cache_root=tmp_path / "c")
    t.build()
    cached = t.train_ds[0]                                        # computes + writes the cache entry
    cached_again, fresh = t.train_ds[0], t.train_ds[1]            # cache hit next to a freshly computed item
    for order in ([cached_again, fresh], [fresh, cached_again]):
        batch = list_data_collate(order)
        assert batch["image"].shape[0] == 2 and "foreground_start_coord" not in batch
    # and a whole epoch over a half-built cache runs through
    t2 = Trainer(cpu_cfg(batch_size=2), ExperimentPaths(tmp_path / "x", "e").create(), items["train"], items["val"], "s", cache_root=tmp_path / "c")
    t2.build()
    assert np.isfinite(t2.train_one_epoch(1)["train_loss"])


@pytest.mark.slow
def test_training_refuses_cpu_unless_explicitly_allowed(items, tmp_path):
    p = ExperimentPaths(tmp_path, "e").create()
    t = Trainer(cpu_cfg(allow_cpu=False, device="cpu"), p, items["train"], items["val"], "s", cache_root=tmp_path / "c")
    with pytest.raises(RuntimeError, match="No CUDA GPU"):
        t.fit()


@pytest.mark.slow
def test_time_budget_pauses_cleanly_and_next_call_resumes(items, tmp_path):
    p = ExperimentPaths(tmp_path, "e").create()
    cfg = cpu_cfg(epochs=3, max_hours=1e-9)                                                 # budget already exhausted after the first epoch
    s1 = Trainer(cfg, p, items["train"], items["val"], "s", cache_root=tmp_path / "c").fit()
    assert s1["state"] == "paused_time_budget" and s1["last_completed_epoch"] == 1
    s2 = Trainer(cpu_cfg(epochs=3), p, items["train"], items["val"], "s", cache_root=tmp_path / "c").fit()
    assert s2["state"] == "completed" and s2["last_completed_epoch"] == 3


@pytest.mark.slow
def test_preflight_runs_real_interrupt_resume_and_unlocks_training(items, tmp_path):
    p = ExperimentPaths(tmp_path, "SegResNet_BraTS2023").create()
    cfg = cpu_cfg(experiment="SegResNet_BraTS2023")
    ok, why = preflight_status(p, cfg)
    assert not ok and "run the smoke-test" in why
    rec = run_preflight(cfg, p, items["train"], items["val"], "sha-x", n_train=3, n_val=2, n_train_full=876, n_val_full=188, cache_root=tmp_path / "c", log=lambda s: None)
    assert rec["passed"] and all(c["ok"] for c in rec["checks"]) and rec["estimate"]["total_hours_estimate"] > 0
    assert not (p.exp.parent / "SegResNet_BraTS2023__smoke_test").exists()                  # scratch experiment cleaned up
    ok, why = preflight_status(p, cfg)
    assert ok, why
    ok, why = preflight_status(p, dataclasses.replace(cfg, roi=(64, 64, 64)))
    assert not ok and "different memory/speed settings" in why
    assert core_config_hash(cfg) == core_config_hash(dataclasses.replace(cfg, epochs=10))   # the epoch count does not invalidate a preflight


# ------------------------------------------------------------------------------------------------ evaluation + figures

@pytest.mark.slow
def test_test_evaluation_outputs_guard_and_resume(runs, items, tmp_path):
    from braintumor.colab import evaluation as E
    from braintumor.model import load_checkpoint
    model, info = load_checkpoint(runs["pa"].best_checkpoint, "segresnet")
    out, pred = tmp_path / "evaluation", tmp_path / "predictions"
    res = E.evaluate_split(model, items["test"], out, "test", roi=(32, 32, 32), overlap=0.25, device=torch.device("cpu"), amp=False, predictions_dir=pred, workers=0, n_boot=50,
                           log=lambda s: None)
    import pandas as pd
    df = pd.read_csv(out / "test_per_patient_metrics.csv")
    assert len(df) == 3 * len(items["test"]) and set(df.region) == {"TC", "WT", "ET"} and {"dice", "precision", "recall", "hd95"} <= set(df.columns)
    assert df.dice.between(0, 1).all()
    s = json.loads((out / "test_summary.json").read_text())
    assert s["split"] == "test" and set(s["per_region"]) == {"TC", "WT", "ET"} and 0 <= s["overall_dice_mean_of_regions"] <= 1
    assert (out / "test_summary.md").read_text().startswith("# TEST results")
    saved = sorted(pred.glob("*_pred.nii.gz"))
    assert len(saved) == len(items["test"]) and set(np.unique(np.asarray(nib.load(str(saved[0])).dataobj))) <= {0, 1, 2, 3}      # ET stored as 3, never 4
    assert E.summary_table(res).shape[0] == 3
    again = E.evaluate_split(model, items["test"], out, "test", roi=(32, 32, 32), overlap=0.25, device=torch.device("cpu"), amp=False, workers=0, n_boot=50, log=lambda s: None)
    assert len(again["per_patient"]) == len(df)                                              # resumed: nothing re-evaluated, nothing duplicated
    E.record_test_use(out, info["sha256"], len(items["test"]), False)
    E.assert_test_allowed(out, info["sha256"])                                                # same checkpoint: fine
    with pytest.raises(E.TestSetReuseError, match="test set is influencing model choice"):
        E.assert_test_allowed(out, "a-different-checkpoint")
    E.assert_test_allowed(out, "a-different-checkpoint", allow_repeat=True)


@pytest.mark.slow
def test_figures_are_written(runs, items, tmp_path):
    from braintumor.colab import evaluation as E
    from braintumor.colab import viz
    from braintumor.model import load_checkpoint
    f1 = viz.plot_training_curves(runs["pa"].history_csv, tmp_path / "curves.png", "test")
    f2 = viz.plot_dataset_samples([it | {} for it in items["train"]], tmp_path / "ds.png", n=2)
    model, _ = load_checkpoint(runs["pa"].best_checkpoint, "segresnet")
    s = E.predict_case(model, items["test"][0], roi=(32, 32, 32), overlap=0.25, device=torch.device("cpu"), amp=False)
    assert s["image"].shape[0] == 4 and s["gt"].shape[0] == 3 and s["pred"].shape == s["gt"].shape
    f3 = viz.plot_prediction_grid([s], tmp_path / "pred.png")
    for f in (f1, f2, f3):
        assert f.exists() and f.stat().st_size > 5000


# ------------------------------------------------------------------------------------------------ GPU architecture rule (found on a real Colab L4)

def test_gpu_architecture_rule_accepts_binary_compatible_builds_and_rejects_real_mismatches():
    """A real Colab L4 (capability 8.9) was reported as unsupported because the torch wheel lists sm_86 but no 'sm_89'. CUDA binaries are compatible
    within a major architecture (minor >= build minor), so the build runs fine; only genuine mismatches may be rejected."""
    from braintumor.colab.hardware import arch_supported as ok
    wheel = ["sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]
    assert ok((8, 9), wheel) and ok((8, 0), wheel) and ok((9, 0), wheel) and ok((10, 0), wheel)
    assert not ok((8, 9), ["sm_90", "sm_100"])                 # nothing built for an 8.x device
    assert not ok((7, 5), ["sm_80", "sm_86"])                  # older than every binary
    assert not ok((8, 9), ["sm_90a"])                          # arch-specific binaries are valid for their exact capability only
    assert ok((10, 0), ["sm_90", "compute_90"])                # PTX is JIT-compiled for newer devices
    assert not ok((8, 9), ["compute_90"])                      # ... but never for older ones


def test_compatibility_check_errors_only_when_a_real_cuda_kernel_fails(monkeypatch):
    import torch
    from braintumor.colab import hardware as H
    l4 = {"torch": "2.14.1+cu130", "cuda_build": "13.0", "name": "NVIDIA L4", "capability": "8.9", "vram_total_gb": 22.0, "torch_arch_list": ["sm_80", "sm_86", "sm_90"]}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(H, "gpu_report", lambda: {**l4, "arch_supported_by_torch": True, "cuda_kernel_ok": True})
    assert not [i for i in H.check_compatibility(require_gpu=True) if i.level == "error"]
    monkeypatch.setattr(H, "gpu_report", lambda: {**l4, "arch_supported_by_torch": False, "cuda_kernel_ok": True})   # unusual list, but kernels run
    issues = H.check_compatibility(require_gpu=True)
    assert not [i for i in issues if i.level == "error"] and any("kernel ran fine" in i.message for i in issues)
    monkeypatch.setattr(H, "gpu_report", lambda: {**l4, "arch_supported_by_torch": False, "cuda_kernel_ok": False, "cuda_kernel_error": "RuntimeError: no kernel image"})
    errs = [i for i in H.check_compatibility(require_gpu=True) if i.level == "error"]
    assert errs and "no kernel image" in errs[0].message and "sm_86" in errs[0].message


def test_recommend_compares_capability_numerically():
    from braintumor.colab.hardware import recommend
    blackwell = {"vram_free_gb": 30.0, "capability": "10.0", "bf16_supported": True}
    r = recommend(blackwell, {"cpu_count": 12, "local_disk_free_gb": 200.0}, effective_batch=2)
    assert r.micro_batch == 2 and any("bfloat16" in n for n in r.notes)          # "10.0" >= "8.0" is False as a string comparison


# ------------------------------------------------------------------------------------------------ extraction target (free 15 GB Drive vs. a 12 GB archive)

def test_extraction_target_depends_on_drive_capacity():
    gib = 2 ** 30
    drive, local = Path("/d/extracted"), Path("/content/x")
    pick = lambda mode, unz, free, **kw: D.choose_extract_dir(mode, drive, local, unz, free, **kw)
    assert pick("drive", 12 * gib, 1 * gib)[0] == drive and pick("local", 12 * gib, 500 * gib)[0] == local          # forced modes are obeyed
    d, why = pick("auto", 12 * gib, 100 * gib)
    assert d == drive and "100 GiB free" in why                                                                      # roomy Drive: original layout
    d, why = pick("auto", int(12.3 * gib), int(2.7 * gib))                                                           # the real case: 15 GB Drive after the 12.3 GiB download
    assert d == local and "only 2.7 GiB free" in why and "verified archive stays on Drive" in why
    assert pick("auto", 12 * gib, int(14 * gib))[0] == local                                                         # fits, but leaves < 3 GiB for checkpoints/results
    assert pick("auto", 12 * gib, 2 * gib, drive_has_extraction=True)[0] == drive                                    # never abandon an extraction already started on Drive
    with pytest.raises(ValueError):
        pick("sometimes", 1, 1)


def test_zip_uncompressed_size_comes_from_the_directory(world, tmp_path):
    zp = tmp_path / "t.zip"
    _zip_dir(world["root"], zp)
    expected = sum(f.stat().st_size for f in world["root"].rglob("*") if f.is_file())
    assert D.zip_uncompressed_bytes(zp) == expected


# ------------------------------------------------------------------------------------------------ patient-level bootstrap + code-version traceability

def test_patient_level_bootstrap_is_wider_when_follow_up_exams_are_correlated():
    from braintumor.colab.evaluation import cluster_bootstrap_ci
    from braintumor.metrics import bootstrap_ci
    rng = np.random.default_rng(0)
    patient_score = rng.uniform(0.3, 0.95, 60)                                          # 60 patients ...
    values = np.repeat(patient_score, 2)                                               # ... each with two IDENTICAL follow-up exams (maximal correlation)
    groups = np.repeat([f"BraTS-GLI-{i:05d}" for i in range(60)], 2)
    naive, clustered = bootstrap_ci(values, n_boot=4000, seed=1), cluster_bootstrap_ci(values, groups, n_boot=4000, seed=1)
    assert clustered["n_exams"] == 120 and clustered["n_patients"] == 60 and abs(clustered["mean"] - naive["mean"]) < 1e-12
    assert (clustered["ci_high"] - clustered["ci_low"]) > 1.25 * (naive["ci_high"] - naive["ci_low"])          # exam-level resampling would be over-confident
    # independent exams (one per patient): both methods agree
    one = cluster_bootstrap_ci(patient_score, np.arange(60), n_boot=4000, seed=1)
    assert abs((one["ci_high"] - one["ci_low"]) - (bootstrap_ci(patient_score, n_boot=4000, seed=1)["ci_high"] - bootstrap_ci(patient_score, n_boot=4000, seed=1)["ci_low"])) < 0.02
    assert cluster_bootstrap_ci([np.nan, np.nan], ["a", "b"])["n_patients"] == 0                                 # undefined metrics are dropped, not crashed on


@pytest.mark.slow
def test_each_session_records_its_code_version_and_a_change_on_resume_is_flagged(items, tmp_path, capsys):
    p = ExperimentPaths(tmp_path, "e").create()
    Trainer(cpu_cfg(), p, items["train"], items["val"], "s", cache_root=tmp_path / "c", code_commit="a" * 40).fit(stop_after_epoch=1)
    assert C.verify_checkpoint(p.latest_checkpoint)["code_commit"] == "a" * 40
    capsys.readouterr()
    Trainer(cpu_cfg(), p, items["train"], items["val"], "s", cache_root=tmp_path / "c", code_commit="b" * 40).fit(stop_after_epoch=2)
    out = capsys.readouterr().out
    assert "CODE VERSION CHANGED" in out and "aaaaaaaaaa -> bbbbbbbbbb" in out
    sessions = [json.loads(l) for l in (p.logs / "sessions.jsonl").read_text().splitlines()]
    assert [(x["code_commit"][0], x["start_epoch"], x["resumed_from"]) for x in sessions] == [("a", 1, None), ("b", 2, 1)]
    assert json.loads((p.configurations / "config_resolved.json").read_text())["code_commit"] == "b" * 40
    Trainer(cpu_cfg(), p, items["train"], items["val"], "s", cache_root=tmp_path / "c", code_commit="b" * 40).fit()        # same version: no warning
    assert "CODE VERSION CHANGED" not in capsys.readouterr().out

