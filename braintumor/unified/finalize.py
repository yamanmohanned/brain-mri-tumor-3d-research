"""After the folds: out-of-fold predictions, the deployable bundle, the ONE locked-test evaluation and the external (MOTUM) check.

Order matters and is enforced by the notebook: folds -> OOF -> calibration -> bundle (frozen) -> test, once. Nothing here changes the model after the
test set has been looked at.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .. import REGIONS
from ..colab.evaluation import assert_test_allowed, cluster_bootstrap_ci, record_test_use
from ..colab.paths import atomic_write_json, read_json, sha256_file, utc_now
from ..train import batch_dice
from . import oof
from .net import UnifiedEnsemble, UnifiedNet, load_bundle, member_payload, save_bundle
from .transforms import build_unified_transforms


def case_loader(items: list[dict], workers: int = 2):
    """Validation-style loader (deterministic preprocessing, one case per batch)."""
    from monai.data import DataLoader, Dataset
    return DataLoader(Dataset(items, build_unified_transforms(False)), batch_size=1, shuffle=False, num_workers=workers)


# ------------------------------------------------------------------------------------------------------------ before training

@torch.inference_mode()
def baseline_dice(checkpoint: str | Path, items: list[dict], *, roi=(128, 128, 128), overlap: float = 0.25, device="cpu", amp: bool = False,
                  cache: str | Path | None = None, workers: int = 2, log=print) -> dict:
    """The STARTING (glioma) model's Dice on these glioma cases, with the same code the new model is validated with. Cached per case."""
    from monai.inferers import sliding_window_inference
    from ..model import load_checkpoint
    sha = sha256_file(checkpoint)
    saved = (read_json(cache, {}) or {}) if cache else {}
    per_case = saved.get("per_case", {}) if saved.get("checkpoint_sha256") == sha and saved.get("overlap") == overlap else {}
    todo = [it for it in items if it["id"] not in per_case]
    if todo:
        model, _ = load_checkpoint(checkpoint, device=device)
        dev = torch.device(device)
        for n, b in enumerate(case_loader(todo, workers), 1):
            with torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
                logit = sliding_window_inference(b["image"].to(dev, torch.float32), roi_size=tuple(roi), sw_batch_size=1, predictor=model, overlap=overlap)
            d = batch_dice(torch.sigmoid(logit.float())[0] >= 0.5, b["label"][0].to(dev) > 0.5).cpu().numpy()
            per_case[b["id"][0]] = [float(x) for x in d]
            if n % 25 == 0 or n == len(todo):
                log(f"  baseline {n}/{len(todo)}")
                if cache:
                    atomic_write_json(cache, {"checkpoint_sha256": sha, "overlap": overlap, "per_case": per_case, "utc": utc_now()})
    values = np.array([per_case[it["id"]] for it in items])
    return {"mean": float(values.mean()), **{r: float(values[:, i].mean()) for i, r in enumerate(REGIONS)}, "n": len(items), "per_case": per_case}


# ------------------------------------------------------------------------------------------------------------ after each fold

def fold_oof(fold_best: str | Path, items: list[dict], out_dir: str | Path, *, roi=(128, 128, 128), overlap: float = 0.5, device="cpu", amp: bool = False,
             workers: int = 2, log=print) -> list[dict]:
    """Predict a fold's validation cases with that fold's best model, normally and with the tumour hidden (control). Saved; re-used if present."""
    out = Path(out_dir) / "oof_records.json"
    sha = sha256_file(fold_best)
    saved = read_json(out)
    if saved and saved.get("checkpoint_sha256") == sha and {r["id"] for r in saved["records"]} == {i["id"] for i in items}:
        log(f"  re-using {out}")
        return saved["records"]
    ensemble, _ = load_bundle(fold_best, device)
    model = ensemble.members[0]
    kw = dict(roi=roi, overlap=overlap, device=device, amp=amp)
    records = oof.evaluate_loader(model, case_loader(items, workers), **kw)
    hidden = oof.evaluate_loader(model, case_loader(items, workers), hide_tumour=True, **kw)
    for r, h in zip(records, hidden):
        r["logits_tumour_hidden"] = h["logits"]
    atomic_write_json(out, {"checkpoint_sha256": sha, "records": records, "utc": utc_now()})
    return records


def oof_summary(records: list[dict], classes, *, target_accuracy: float = 0.95) -> dict:
    """Everything decided from OOF predictions: calibration and the honest cross-validation numbers."""
    calibration = oof.calibrate(records, target_accuracy=target_accuracy)
    y = np.array([r["cls"] for r in records])
    probs = oof.probabilities(records, calibration["temperature"])
    summary = {"n": len(records), "calibration": calibration, "segmentation_by_type": oof.segmentation_by_type(records, classes),
               "classification": oof.classification_metrics(y, probs, classes),
               "balanced_accuracy_ci95": oof.bootstrap_by_patient(records, probs, "balanced_accuracy", classes=classes),
               "per_source_accuracy": {s: float(np.mean([probs[i].argmax() == y[i] for i, r in enumerate(records) if r["source"] == s]))
                                       for s in sorted({r["source"] for r in records})}}
    if all("logits_tumour_hidden" in r for r in records):
        hidden = oof.probabilities([{"logits": r["logits_tumour_hidden"]} for r in records])
        m = oof.classification_metrics(y, hidden, classes)
        chance = 1 / len(set(y))
        summary["tumour_hidden_control"] = {"balanced_accuracy": m["balanced_accuracy"], "chance": chance,
                                            "reading": "close to chance: the classifier relies on the tumour" if m["balanced_accuracy"] < chance + 0.1 else
                                            "well above chance WITHOUT the tumour: part of the accuracy comes from the collection, not the tumour"}
    return summary


# ------------------------------------------------------------------------------------------------------------ bundle

def assemble_bundle(fold_best_paths: list[str | Path], out_path: str | Path, *, calibration: dict, meta: dict) -> Path:
    """Join the folds' best models into the deployable ensemble (never overwrites an existing bundle)."""
    members = []
    for p in fold_best_paths:
        ensemble, info = load_bundle(p)
        member: UnifiedNet = ensemble.members[0]
        extra = {k: v for k, v in info["members"][0].items() if k in ("fold", "epoch", "score")}
        members.append(member_payload(member, seg_kwargs=member.seg_kwargs, source_sha256=info["sha256"], **extra))
    return save_bundle(out_path, members, calibration=calibration, meta=meta)


# ------------------------------------------------------------------------------------------------------------ locked test, once

@torch.inference_mode()
def evaluate_ensemble(ensemble: UnifiedEnsemble, items: list[dict], *, roi=(128, 128, 128), overlap: float = 0.5, device="cpu", amp: bool = False,
                      workers: int = 2, control: bool = True, log=print) -> list[dict]:
    """Per case: Dice of the ensemble segmentation, calibrated class probabilities and the decision (type or "unsure"), plus the hidden-tumour control."""
    from monai.inferers import sliding_window_inference
    dev = torch.device(device)
    ensemble = ensemble.to(dev).eval()
    records = []
    for n, b in enumerate(case_loader(items, workers), 1):
        x, y = b["image"].to(dev, torch.float32), b["label"][0].to(dev) > 0.5
        with torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
            logit = sliding_window_inference(x, roi_size=tuple(roi), sw_batch_size=1, predictor=ensemble, overlap=overlap)
        pred = torch.sigmoid(logit.float())[0] >= 0.5
        rec = {"id": b["id"][0], "patient": b["patient"][0], "source": b["source"][0], "cls": int(b["cls"][0]), "seg_ok": bool(int(b["seg_ok"][0]))}
        if rec["seg_ok"]:
            d = batch_dice(pred, y).cpu().numpy()
            rec.update({f"dice_{r}": float(d[i]) for i, r in enumerate(REGIONS)})
        image = x[0].cpu().numpy()
        out = ensemble.classify(image, pred[1].cpu().numpy(), size=int(roi[0]))
        rec.update(probs=[out["probabilities"][c] for c in ensemble.classes], decision=out["label"])
        if control:
            blank = torch.nn.functional.max_pool3d(y.any(0)[None, None].float(), 7, 1, 3)[0, 0] > 0.5
            hidden = x[0].masked_fill(blank[None], 0.0).cpu().numpy()
            c = ensemble.classify(hidden, y.any(0).cpu().numpy(), size=int(roi[0]))
            rec["probs_tumour_hidden"] = [c["probabilities"][k] for k in ensemble.classes]
        records.append(rec)
        if n % 25 == 0 or n == len(items):
            log(f"  evaluated {n}/{len(items)}")
    return records


def test_summary(records: list[dict], classes) -> dict:
    y = np.array([r["cls"] for r in records])
    probs = np.array([r["probs"] for r in records])
    probs = probs / probs.sum(1, keepdims=True)
    seg: dict = {}
    for c, name in enumerate(classes):
        rows = [r for r in records if r["cls"] == c and f"dice_{REGIONS[0]}" in r]
        if rows:
            seg[name] = {}
            for reg in REGIONS:
                ci = cluster_bootstrap_ci([r[f"dice_{reg}"] for r in rows], [r["patient"] for r in rows])
                seg[name][reg] = {"dice": ci["mean"], "ci95": [ci["ci_low"], ci["ci_high"]], "n_exams": ci["n_exams"], "n_patients": ci["n_patients"]}
    answered = [i for i, r in enumerate(records) if r["decision"] != "unsure"]
    out = {"n": len(records), "segmentation_by_type": seg, "classification": oof.classification_metrics(y, probs, classes),
           "balanced_accuracy_ci95": oof.bootstrap_by_patient(records, probs, "balanced_accuracy", classes=classes),
           "answered_fraction": len(answered) / len(records),
           "accuracy_when_answered": float(np.mean([records[i]["decision"] == classes[y[i]] for i in answered])) if answered else float("nan")}
    if all("probs_tumour_hidden" in r for r in records):
        hidden = np.array([r["probs_tumour_hidden"] for r in records])
        out["tumour_hidden_control_balanced_accuracy"] = oof.classification_metrics(y, hidden, classes)["balanced_accuracy"]
    return out


def evaluate_locked_test(bundle: str | Path, items: list[dict], eval_dir: str | Path, *, manifest_sha256: str, allow_repeat: bool = False, **kw) -> dict:
    """The final evaluation. Refused if another bundle was already scored on this test set (that would turn it into a validation set)."""
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    sha = sha256_file(bundle)
    assert_test_allowed(eval_dir, sha, allow_repeat)
    ensemble, _ = load_bundle(bundle, kw.get("device", "cpu"))
    records = evaluate_ensemble(ensemble, items, **kw)
    summary = test_summary(records, ensemble.classes)
    record_test_use(eval_dir, sha, len({r["patient"] for r in records}), allow_repeat)
    atomic_write_json(eval_dir / "test_records.json", {"checkpoint_sha256": sha, "records": records})
    atomic_write_json(eval_dir / "test_summary.json", {**summary, "checkpoint_sha256": sha, "manifest_sha256": manifest_sha256, "utc": utc_now()})
    return summary


def write_evidence_card(bundle: str | Path, summary: dict, manifest_sha256: str) -> dict:
    """Attach the test result to the bundle (side file ``*.card.json``), so the app and the report show what the model was measured to do."""
    from ..model import update_card
    regions = {}
    for reg in REGIONS:
        vals = [t[reg]["dice"] for t in summary["segmentation_by_type"].values()]
        regions[reg] = {"dice": round(float(np.mean(vals)), 4), "hd95_median_mm": None}
    why = ["Test cases come from the same three research collections as the training cases: this is not external validation.",
           "Dice values are averages over the three tumour types.",
           f"Type classification: balanced accuracy {summary['classification']['balanced_accuracy']:.3f}"
           + (f"; with the tumour hidden {summary['tumour_hidden_control_balanced_accuracy']:.3f} (chance 0.333)." if "tumour_hidden_control_balanced_accuracy" in summary else ".")]
    evaluation = {"evidence_level": "Experimental (held-out test, same collections)", "why": why, "criteria_passed": None, "n_test": summary["n"],
                  "split_manifest_sha256": manifest_sha256, "summary": regions, "criteria_note": "No clinical acceptance criteria were applied."}
    return update_card(bundle, evaluation=evaluation, datasets=["brats2023_gli", "brats2023_men", "ucsf_bmsr"], manifest_method="unified 5-fold CV + locked test",
                       checkpoint_sha256=sha256_file(bundle))


# ------------------------------------------------------------------------------------------------------------ external

def evaluate_motum(bundle: str | Path, cases: dict, *, device: str = "cpu", out_path: str | Path | None = None, log=print) -> dict:
    """MOTUM (different hospital, 5-6.5 mm slices) through the DEPLOYMENT pipeline. External: report it, never tune on it. Glioma and metastasis only."""
    from ..inference import InferenceConfig
    from ..io import InputError, load_modalities
    from ..pipeline import AnalysisConfig, analyze
    ensemble, info = load_bundle(bundle, device)
    cfg = AnalysisConfig(infer=InferenceConfig(device=device), brain_shell=False, with_axial=False)
    rows, refused = [], {}
    for sid, case in sorted(cases.items()):
        try:                                        # the app refuses unusable input; that is a result to report, not a crash
            vol = load_modalities(case["images"])
            res = analyze(vol, ensemble, info, cfg, case_id=sid)
        except InputError as exc:
            refused[sid] = str(exc)[:200]
            log(f"  {sid}: refused - {refused[sid]}")
            continue
        row = {"id": sid, "type": case["type"], "decision": res.classification["label"], "argmax": res.classification["argmax"],
               "probabilities": res.classification["probabilities"]}
        for region, key in (("WT", "flair_abnormality"), ("ET", "enhancing")):
            import nibabel as nib
            truth = np.asarray(nib.load(str(case["masks"][key])).dataobj) > 0
            truth = res.prep.grid.to_work(truth.astype(np.uint8), order=0).astype(bool)
            p, t = res.masks[region], truth
            row[f"dice_{region}"] = float(2 * (p & t).sum() / (p.sum() + t.sum())) if (p.sum() + t.sum()) else 1.0
        rows.append(row)
        log(f"  {sid}: {row['type']} -> {row['decision']}  WT Dice {row['dice_WT']:.3f}")
    types = sorted({r["type"] for r in rows})
    summary = {"n": len(rows), "n_refused": len(refused), "note": "External data, unseen collection. Meningioma does not occur in MOTUM.",
               "by_type": {t: {"n": sum(r["type"] == t for r in rows), "recall": float(np.mean([r["argmax"] == t for r in rows if r["type"] == t])),
                               "dice_WT": float(np.mean([r["dice_WT"] for r in rows if r["type"] == t])),
                               "dice_ET": float(np.mean([r["dice_ET"] for r in rows if r["type"] == t]))} for t in types},
               "answered_fraction": float(np.mean([r["decision"] != "unsure" for r in rows])) if rows else float("nan")}
    if out_path:
        atomic_write_json(out_path, {"summary": summary, "cases": rows, "refused": refused, "utc": utc_now()})
    return summary
