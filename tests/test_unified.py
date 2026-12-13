"""Unified model: network, bundle, leakage rules, cleaning checks, losses, a real (tiny, CPU) fold training with interruption, and the analysis chain.

Synthetic data only: these tests prove the logic, never any accuracy.
"""
import dataclasses
import json

import numpy as np
import pytest
import torch

from braintumor.colab.trainer import run_preflight
from braintumor.export import export_all
from braintumor.io import MRVolume, assess_input, load_label_map, load_modalities
from braintumor.model import CheckpointError, build_model, load_checkpoint, save_checkpoint, sha256_file
from braintumor.pipeline import AnalysisConfig, analyze
from braintumor.inference import InferenceConfig
from braintumor.report import EXTERNAL_TYPE_CHECK, TYPE_WARNING, build_report, render_html, type_warning
from braintumor.train import CombinedLoss
from braintumor.unified import net as N
from braintumor.unified import oof, plan, qc
from braintumor.unified.losses import MultiTaskLoss, RobustWeights, WeightEMA, l2sp, seg_loss_per_sample
from braintumor.unified.trainer import FoldConfig, FoldTrainer, UnifiedPaths, archive_previous_models, fold_is_complete
from braintumor.unified.transforms import build_unified_transforms
from tests.unified_data import make_inputs

torch.set_num_threads(4)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    d = make_inputs(tmp_path_factory.mktemp("unified"))
    d["manifest"] = plan.build_unified_manifest(d["glioma_records"], d["split"], d["clean_manifest"], d["clean_root"].parent / "unified_manifest.json")
    return d


def _items(inputs, ids):
    return plan.build_items(inputs["manifest"], ids, glioma_cases=inputs["glioma_cases"], clean_root=inputs["clean_root"])


def _bundle(path, n=2, calibration=None):
    members = []
    for k in range(n):
        torch.manual_seed(k)
        m = N.UnifiedNet()
        members.append(N.member_payload(m, fold=k, seg_kwargs=m.seg_kwargs))
    return N.save_bundle(path, members, calibration=calibration)


# ------------------------------------------------------------------------------------------------ network and bundle

def test_legacy_weights_load_strictly_and_segmentation_is_unchanged():
    torch.manual_seed(0)
    legacy = build_model("segresnet").eval()
    unified = N.UnifiedNet().eval()
    unified.load_legacy_segmentation(legacy.state_dict())
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.inference_mode():
        seg, cls = unified(x)
        assert torch.allclose(seg, legacy(x))
    assert seg.shape == (1, 3, 32, 32, 32) and cls.shape == (1, 3)


def test_classifier_never_sees_t2(tmp_path):
    ens, info = load_checkpoint(_bundle(tmp_path / "b.pth"))
    assert info["unified"] and info["classes"] == list(N.CLASSES)
    crop = torch.randn(4, 32, 32, 32)
    other = crop.clone()
    other[N.T2_INDEX] = torch.randn(32, 32, 32) * 10
    a, b = ens.class_probabilities(crop), ens.class_probabilities(other)
    assert np.allclose(a["probs"], b["probs"]) and a["member_probs"].shape == (4, 3)      # 2 members x 2 flip views
    assert np.isclose(a["probs"].sum(), 1)


def test_bundle_forward_is_mean_probability_and_is_never_overwritten(tmp_path):
    p = _bundle(tmp_path / "b.pth")
    ens, _ = N.load_bundle(p)
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.inference_mode():
        mean = torch.stack([torch.sigmoid(m.segment(x)) for m in ens.members]).mean(0)
        assert torch.allclose(torch.sigmoid(ens(x)), mean, atol=1e-5)
    with pytest.raises(FileExistsError):
        _bundle(p)


def test_crop_and_abstention():
    from braintumor.unified.infer import crop_around, decide
    t = np.zeros((4, 20, 50, 30), np.float32)
    t[:, 19, 49, 0] = 1
    crop, origin = crop_around(t, (19, 49, 0), 32)
    assert crop.shape == (4, 32, 32, 32) and crop.sum() == 4 and origin == (0, 18, 0)
    label, why = decide(np.array([0.5, 0.3, 0.2]), 0.0, True, {"min_prob": 0.8})
    assert label == "unsure" and why
    assert decide(np.array([0.1, 0.85, 0.05]), 0.0, True, {"min_prob": 0.8})[0] == "meningioma"
    assert decide(np.array([0.1, 0.85, 0.05]), 0.0, False, {})[0] == "unsure"


# ------------------------------------------------------------------------------------------------ leakage rules

def test_manifest_roles_and_audit(inputs):
    man = inputs["manifest"]
    report = plan.audit_plan(man, min_val_per_class=1)
    assert report["ok"]
    cases = man["cases"]
    assert sum(c["role"] == plan.TRAIN_ONLY for c in cases.values()) == 4
    test = set(plan.test_ids(man))
    for k in range(plan.N_FOLDS):
        f = plan.fold_ids(man, k)
        assert not (set(f["train"]) & set(f["val"])) and not (test & set(f["train"] + f["val"]))
    assert any("synthetic" in n for n in report["notes"])


def test_manifest_is_immutable_and_tamper_evident(inputs, tmp_path):
    out = tmp_path / "m.json"
    args = (inputs["glioma_records"], inputs["split"], inputs["clean_manifest"], out)
    first = plan.build_unified_manifest(*args)
    assert plan.build_unified_manifest(*args)["assignment_sha256"] == first["assignment_sha256"]
    with pytest.raises(plan.ManifestChangedError):
        plan.build_unified_manifest(inputs["glioma_records"][:-1], *args[1:])
    man = json.loads(out.read_text())
    next(c for c in man["cases"].values() if c["role"] == "test")["role"] = "fold0"
    out.write_text(json.dumps(man))
    with pytest.raises(plan.ManifestChangedError):
        plan.load_manifest(out)


def test_audit_catches_leaks(inputs):
    man = json.loads(json.dumps(inputs["manifest"]))
    a, b = plan.fold_ids(man, 0)["val"][0], plan.test_ids(man)[0]
    man["cases"][a]["patient"] = man["cases"][b]["patient"]
    with pytest.raises(plan.LeakageError, match="patient"):
        plan.audit_plan(man, min_val_per_class=1)
    bad = plan.audit_plan(inputs["manifest"], near_pairs=[(a, b, 0.999)], external_ids=[a], min_val_per_class=1, raise_on_fail=False)
    assert not bad["ok"] and sum(not c["ok"] for c in bad["checks"]) == 2


def test_cross_role_duplicates_keep_the_strictest_role():
    roles = {"a": "test", "b": "fold1", "c": "train_only", "d": "fold3", "e": "train_only"}
    groups = {"a": "g", "b": "g", "c": "h", "d": "h", "e": "i"}
    out, dropped = plan.resolve_cross_role_duplicates(roles, groups)
    assert out == {"a": "test", "d": "fold3", "e": "train_only"} and set(dropped) == {"b", "c"}


def test_sampling_is_balanced_and_reproducible():
    items = [{"cls": 0}] * 80 + [{"cls": 1}] * 15 + [{"cls": 2}] * 5
    a = plan.sample_epoch(items, 300, seed=1, epoch=3)
    assert a == plan.sample_epoch(items, 300, seed=1, epoch=3) and a != plan.sample_epoch(items, 300, seed=1, epoch=4)
    counts = np.bincount([items[i]["cls"] for i in a], minlength=3)
    assert (counts > 60).all()


# ------------------------------------------------------------------------------------------------ second-stage cleaning

def test_descriptors_outliers_and_duplicates(inputs):
    items = _items(inputs, sorted(inputs["manifest"]["cases"])[:10])
    rows = qc.describe_cases(items, workers=2, log=lambda *_: None)
    assert all(not r["problems"] and r["brain_cm3"] > 0 and r["n_lesions"] >= 1 for r in rows)
    copy = {**rows[0], "id": "copy"}
    assert (rows[0]["id"], "copy", pytest.approx(1.0, abs=1e-3)) in qc.near_duplicate_pairs([*rows, copy])
    big = [{"id": str(i), "class": 0, "tumour_cm3": 10 + i % 3} for i in range(20)] + [{"id": "odd", "class": 0, "tumour_cm3": 4000}]
    assert list(qc.flag_outliers(big, ("tumour_cm3",))) == ["odd"]


def test_shortcut_audit_detects_a_confound_and_clears_noise():
    rng = np.random.default_rng(0)
    base = [{"id": str(i), "patient": str(i), "class": i % 3, **{f: float(rng.normal()) for f in qc.SHORTCUT_FEATURES}} for i in range(150)]
    assert qc.shortcut_audit(base, N.CLASSES)["verdict"] == "low"
    for r in base:
        r["spacing2"] = r["class"] + float(rng.normal(0, 0.05))
    out = qc.shortcut_audit(base, N.CLASSES)
    assert out["verdict"] == "severe" and out["main_drivers"][0] == "spacing2"


# ------------------------------------------------------------------------------------------------ losses

def test_per_sample_loss_matches_the_earlier_loss():
    torch.manual_seed(0)
    logits, target = torch.randn(2, 3, 8, 8, 8), (torch.rand(2, 3, 8, 8, 8) > 0.8).float()
    assert torch.isclose(seg_loss_per_sample(logits, target).mean(), CombinedLoss("dicece")(logits, target), atol=1e-5)


def test_cases_without_region_labels_do_not_train_segmentation():
    seg = torch.randn(2, 3, 8, 8, 8, requires_grad=True)
    cls = torch.randn(2, 3, requires_grad=True)
    out = MultiTaskLoss()(seg, cls, torch.zeros_like(seg), torch.tensor([0, 1]), torch.tensor([True, False]), torch.tensor([False, True]))
    out["total"].backward()
    assert seg.grad[1].abs().sum() == 0 and seg.grad[0].abs().sum() > 0
    assert cls.grad[0].abs().sum() == 0 and cls.grad[1].abs().sum() > 0


def test_robust_weights_ema_and_l2sp():
    r = RobustWeights(k=3, min_history=10)
    for _ in range(40):
        assert torch.all(r(torch.tensor([1.0, 1.1])) == 1)
    w = r(torch.tensor([1.05, 9.0]))
    assert w[0] == 1 and w[1] < 0.3
    m = torch.nn.Linear(2, 2)
    ema = WeightEMA(m, 0.5)
    original = m.weight.detach().clone()
    with torch.no_grad():
        m.weight += 1
    ema.update(m)
    backup = ema.swap_in(m)
    assert not torch.allclose(m.weight, original + 1)
    ema.swap_out(m, backup)
    assert torch.allclose(m.weight, original + 1)
    assert float(l2sp(m.parameters(), [p.detach().clone() for p in m.parameters()])) == 0


def test_training_crops_contain_tumour(inputs):
    cases = inputs["manifest"]["cases"]
    only = next(i for i, c in cases.items() if c["seg_kind"] == "enhancing_only")
    t = build_unified_transforms(True, (24, 24, 24), p_tumour=1.0, affine_prob=0.0)
    t.set_random_state(0)
    for item in _items(inputs, [only, plan.test_ids(inputs["manifest"])[0]]):
        out = t(dict(item))
        assert out["image"].shape == (4, 24, 24, 24) and out["label"].sum() > 0
    flat = build_unified_transforms(False)(dict(_items(inputs, [only])[0]))
    assert torch.equal(flat["label"][0], flat["label"][2])


# ------------------------------------------------------------------------------------------------ OOF / calibration

def test_metrics_temperature_and_abstention():
    rng = np.random.default_rng(0)
    records = []
    for i in range(200):
        y = i % 3
        guess = y if rng.random() < 0.8 else (y + 1) % 3
        z = np.zeros(3)
        z[guess] = 12.0                                              # badly over-confident
        records.append({"id": str(i), "patient": str(i), "source": "s", "cls": y, "seg_ok": False, "logits": [z.tolist(), z.tolist()]})
    t = oof.fit_temperature(records)
    assert t > 3
    before = oof.classification_metrics(np.array([r["cls"] for r in records]), oof.probabilities(records))
    after = oof.classification_metrics(np.array([r["cls"] for r in records]), oof.probabilities(records, t))
    assert after["nll"] < before["nll"] and after["ece"] < before["ece"] and after["accuracy"] == before["accuracy"]
    calibration = oof.calibrate(records)
    assert calibration["coverage"] >= 0.7 and 0 <= calibration["min_prob"] <= 1


def test_forgetting_checkpoint_ranks_last():
    rec = {"id": "a", "patient": "a", "source": "s", "cls": 0, "seg_ok": True, "dice_TC": 0.5, "dice_WT": 0.5, "dice_ET": 0.5, "logits": [[5, 0, 0]] * 2}
    ok = oof.selection_score([rec], baseline_glioma=0.505)
    bad = oof.selection_score([rec], baseline_glioma=0.9)
    assert not ok["forgetting"] and bad["forgetting"] and bad["rank_score"] < ok["rank_score"] - 0.5


# ------------------------------------------------------------------------------------------------ training (tiny, CPU, real code path)

@pytest.fixture(scope="module")
def trained(inputs, tmp_path_factory):
    root = tmp_path_factory.mktemp("drive")
    torch.manual_seed(0)
    legacy = save_checkpoint(root / "experiments/SegResNet_BraTS2023/best_model/best_seg_resnet.pth", build_model("segresnet"), "segresnet")
    cfg = FoldConfig(epochs=2, warmup_epochs=1, head_only_epochs=1, val_interval=1, samples_per_epoch=4, batch_size=2, roi=(32, 32, 32), num_workers=0,
                     cache_mode="none", allow_cpu=True, tensorboard=False, device="cpu", amp=False, init_checkpoint=str(legacy), init_sha256=sha256_file(legacy),
                     checkpoint_every=1, sw_batch_size=1, baseline_glioma_dice=0.0)
    ids = plan.fold_ids(inputs["manifest"], 0)
    train, val = _items(inputs, ids["train"]), _items(inputs, ids["val"])
    paths = UnifiedPaths(root, cfg.experiment)
    sha_before = sha256_file(legacy)
    make = lambda: FoldTrainer(cfg, paths, train, val, inputs["manifest"]["assignment_sha256"], cache_root=root / "cache")
    first = make()
    s1 = first.fit(stop_after_epoch=1)
    second = make()
    s2 = second.fit()
    return {"root": root, "cfg": cfg, "paths": paths, "legacy": legacy, "sha_before": sha_before, "s1": s1, "s2": s2, "second": second,
            "train": train, "val": val}


def test_fold_training_resumes_and_leaves_earlier_models_alone(trained):
    assert trained["s1"]["last_completed_epoch"] == 1
    assert trained["second"].resumed_from == 1 and trained["s2"]["state"] == "completed"
    assert [h["epoch"] for h in trained["second"].history] == [1, 2]
    assert fold_is_complete(trained["paths"])
    assert sha256_file(trained["legacy"]) == trained["sha_before"]
    header = trained["paths"].history_csv.read_text().splitlines()
    assert header[0].startswith("epoch,train_loss,train_seg_loss") and len(header) == 3
    model, info = load_checkpoint(trained["paths"].best_checkpoint)
    assert info["unified"] and len(model.members) == 1 and info["card"]["evaluation"] is None


def test_encoder_is_frozen_while_the_new_head_warms_up(trained, inputs):
    t = FoldTrainer(dataclasses.replace(trained["cfg"], experiment="Unified_CV_v2/frozen"), UnifiedPaths(trained["root"], "Unified_CV_v2/frozen"),
                    trained["train"], trained["val"], "x", cache_root=trained["root"] / "cache")
    t.build()
    seg = [p.detach().clone() for p in t.model.seg.parameters()]
    head = t.model.head[1].weight.detach().clone()
    t.train_one_epoch(1)
    assert all(torch.equal(a, b) for a, b in zip(seg, t.model.seg.parameters())) and not torch.equal(head, t.model.head[1].weight)


def test_earlier_experiment_folders_are_refused_and_archived(trained):
    t = FoldTrainer(trained["cfg"], UnifiedPaths(trained["root"], "SegResNet_BraTS2023"), trained["train"], trained["val"], "x")
    with pytest.raises(ValueError, match="read-only"):
        t.build()
    entries = archive_previous_models(trained["root"], log=lambda *_: None)
    assert entries and sha256_file(entries[0]["archive"]) == trained["sha_before"]
    wrong = FoldTrainer(dataclasses.replace(trained["cfg"], init_sha256="0" * 64), UnifiedPaths(trained["root"], "Unified_CV_v2/other"),
                        trained["train"], trained["val"], "x")
    with pytest.raises(Exception, match="SHA-256"):
        wrong.build()


def test_preflight_runs_the_unified_trainer(trained, inputs):
    cfg = dataclasses.replace(trained["cfg"], experiment="Unified_CV_v2/pf", head_only_epochs=1)
    paths = UnifiedPaths(trained["root"], cfg.experiment)
    rec = run_preflight(cfg, paths, trained["train"], trained["val"], "x", n_train=4, n_val=1, trainer_cls=FoldTrainer,
                        best_loader=load_checkpoint, cache_root=trained["root"] / "cache", log=lambda *_: None)
    assert rec["passed"], rec["checks"]


# ------------------------------------------------------------------------------------------------ the whole analysis chain

def test_analysis_report_render_and_export(inputs, tmp_path):
    ens, info = load_checkpoint(_bundle(tmp_path / "b.pth", n=1))
    cid = plan.test_ids(inputs["manifest"])[0]
    files = _items(inputs, [cid])[0]["image"]
    vol = load_modalities(dict(zip(("t1", "t1ce", "t2", "flair"), files)))
    cfg = AnalysisConfig(infer=InferenceConfig(roi=(32, 32, 32), overlap=0.25, device="cpu"))
    res = analyze(vol, ens, info, cfg, case_id=cid)
    assert res.classification["label"] in (*N.CLASSES, "unsure")
    # an annotation written in the BraTS 2023 convention (ET = 3) must be read and exported as such
    lab, _ = load_label_map(_items(inputs, [cid])[0]["label"], like=vol)
    ann = analyze(vol, labels=lab, cfg=cfg, case_id=cid)
    assert ann.masks["ET"].sum() > 0 and ann.config["label_et"] == 3
    rep = build_report(ann)
    assert rep["lesions"][0]["max_diameter_mm"] > 5 and "position" in rep["lesions"][0]
    assert 0 <= rep["characteristics"]["enhancing_fraction_of_whole"] <= 1
    html = render_html(build_report(res))
    assert "Tumour type (research prediction)" in html
    assert "unreliable on scans from a new source" in html
    written = export_all(ann, tmp_path / "out")
    assert any(p.endswith("_3d_overview.png") for p in written["images"])
    import nibabel as nib
    assert 3 in np.unique(np.asarray(nib.load(written["mask"][0]).dataobj))


# ------------------------------------------------------------------------------------------------ after the folds

def test_finalize_oof_bundle_test_once_and_card(trained, inputs, tmp_path):
    from braintumor.colab.evaluation import TestSetReuseError
    from braintumor.unified import finalize as F
    quiet = lambda *_: None
    kw = dict(roi=(32, 32, 32), overlap=0.25, device="cpu", workers=0, log=quiet)
    items, best = trained["val"], trained["paths"].best_checkpoint
    base = F.baseline_dice(trained["legacy"], [i for i in items if i["cls"] == 0], cache=tmp_path / "base.json", **kw)
    assert 0 <= base["mean"] <= 1 and base["n"] >= 1
    records = F.fold_oof(best, items, tmp_path / "oof", **kw)
    assert len(records) == len(items) and all("logits_tumour_hidden" in r for r in records)
    assert F.fold_oof(best, items, tmp_path / "oof", **kw) == records                      # re-used, not recomputed
    summary = F.oof_summary(records, N.CLASSES)
    bundle = F.assemble_bundle([best, best], tmp_path / "final.pth", calibration=summary["calibration"], meta={"note": "synthetic"})
    test_items = _items(inputs, plan.test_ids(inputs["manifest"]))
    result = F.evaluate_locked_test(bundle, test_items, tmp_path / "eval", manifest_sha256="x", **kw)
    assert result["n"] == len(test_items) and "tumour_hidden_control_balanced_accuracy" in result
    other = _bundle(tmp_path / "other.pth", n=1)
    with pytest.raises(TestSetReuseError):
        F.evaluate_locked_test(other, test_items, tmp_path / "eval", manifest_sha256="x", **kw)
    F.write_evidence_card(bundle, result, "x")
    _, info = load_checkpoint(bundle)
    assert info["card"]["evaluation"]["n_test"] == len(test_items) and len(info["members"]) == 2


def test_external_motum_runs_through_the_deployment_pipeline(inputs, tmp_path):
    from braintumor.unified import finalize as F
    item = _items(inputs, [plan.test_ids(inputs["manifest"])[0]])[0]
    case = {"type": "glioma", "images": dict(zip(("t1", "t1ce", "t2", "flair"), item["image"])),
            "masks": {"flair_abnormality": item["label"], "enhancing": item["label"]}}
    out = F.evaluate_motum(_bundle(tmp_path / "b.pth", n=1), {"sub-0001": case}, out_path=tmp_path / "motum.json", log=lambda *_: None)
    assert out["n"] == 1 and "glioma" in out["by_type"] and (tmp_path / "motum.json").exists()

def test_thick_slice_scans_are_judged_by_millimetres():
    rng = np.random.default_rng(0)

    def errors(shape, spacing):
        vol = MRVolume(rng.random((4, *shape)).astype(np.float32), np.diag([*spacing, 1.0]), ("t1", "t1ce", "t2", "flair"), {}, [])
        return [i for i in assess_input(vol) if i.severity == "error"]

    assert not errors((96, 112, 21), (2.0, 2.0, 6.0))      # 126 mm of head in 21 slices
    assert errors((96, 112, 4), (2.0, 2.0, 6.0))           # too few slices
    assert errors((96, 112, 21), (2.0, 2.0, 1.0))          # only 21 mm of tissue


def test_resumed_weight_average_stays_on_the_model_device():
    saved = WeightEMA(torch.nn.Linear(3, 2)).state_dict()              # CPU tensors, as read from a checkpoint
    ema = WeightEMA(torch.nn.Linear(3, 2).to("meta"))                  # "meta" stands in for the GPU
    ema.load_state_dict(saved)
    assert {v.device.type for v in ema.shadow.values()} == {"meta"}


def test_type_warning_carries_the_measured_numbers_only_for_that_model():
    measured = next(iter(EXTERNAL_TYPE_CHECK))
    assert "47 of 64" in type_warning({"sha256": measured})
    for other in (None, {}, {"sha256": "0" * 64}):
        assert type_warning(other) == TYPE_WARNING
