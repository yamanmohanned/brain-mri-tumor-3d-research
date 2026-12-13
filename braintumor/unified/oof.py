"""Case-by-case evaluation, out-of-fold (OOF) aggregation, classification metrics and calibration.

OOF = every non-test case is predicted exactly once, by the fold model that never trained on it. Those predictions are the only data used to choose
the temperature and the abstention threshold; the locked test set is not looked at until everything is fixed.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from .. import REGIONS
from ..train import batch_dice
from .infer import crop_around, tumour_center
from .net import CLASSES, UnifiedNet, zero_t2
from .qc import roc_auc

_EPS = 1e-12


# ------------------------------------------------------------------------------------------------------------ per-case

@torch.inference_mode()
def evaluate_loader(model: UnifiedNet, loader, *, roi=(128, 128, 128), overlap: float = 0.25, device="cpu", amp: bool = False, amp_dtype=torch.float16,
                    sw_batch_size: int = 1, crop_size: int | None = None, hide_tumour: bool = False, max_cases: int | None = None, progress=None) -> list[dict]:
    """One record per case: region Dice (when the case has region labels), classification logits of both flip views, predicted tumour volume.

    ``hide_tumour`` is a CONTROL experiment: the (ground-truth) tumour is blanked before classification. A classifier that really looks at the tumour
    should then fall to chance; one that still recognises the type is reading the collection."""
    from monai.inferers import sliding_window_inference
    dev = torch.device(device)
    use_amp = bool(amp and dev.type == "cuda")
    crop_size = crop_size or int(roi[0])
    model.eval()
    out = []
    for n, b in enumerate(loader):
        if max_cases and n >= max_cases:
            break
        x, y = b["image"].to(dev, torch.float32), b["label"].to(dev) > 0.5
        cls = int(b["cls"][0])
        seg_ok = bool(int(b["seg_ok"][0]))
        rec = {"id": b["id"][0], "patient": b["patient"][0], "source": b["source"][0], "cls": cls, "seg_ok": seg_ok}
        if hide_tumour:
            mask = y.any(1, keepdim=True).float()
            mask = torch.nn.functional.max_pool3d(mask, 7, 1, 3)[0, 0] > 0.5
            image = x[0].masked_fill(mask[None], 0.0)
            center_mask = y[0].any(0).cpu().numpy()
        else:
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                logit = sliding_window_inference(x, roi_size=tuple(roi), sw_batch_size=sw_batch_size, predictor=model.segment, overlap=overlap)
            pred = torch.sigmoid(logit.float())[0] >= 0.5
            if seg_ok:
                d = batch_dice(pred, y[0]).cpu().numpy()
                rec.update({f"dice_{r}": float(d[i]) for i, r in enumerate(REGIONS)})
            center_mask = pred[1].cpu().numpy()                               # the whole-tumour PREDICTION, as at deployment
            rec["pred_wt_voxels"] = int(center_mask.sum())
            image = x[0]
        center, found = tumour_center(center_mask, image.shape[1:])
        crop, _ = crop_around(image.cpu().numpy(), center, crop_size)
        xc = zero_t2(torch.from_numpy(crop)[None].to(dev))
        views = [xc, torch.flip(xc, dims=[2])]
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            logits = [model.head(model.pool(model.seg.encode(v)[0])).float()[0].cpu().numpy() for v in views]
        rec.update(logits=[[round(float(q), 5) for q in v] for v in logits], tumour_found=found)
        out.append(rec)
        if progress:
            progress(n + 1)
    return out


def probabilities(records: list[dict], temperature: float = 1.0) -> np.ndarray:
    """(n, n_classes): mean over the flip views of softmax(logits / T) - the same rule the deployed ensemble uses."""
    z = np.asarray([r["logits"] for r in records], float) / temperature          # (n, views, classes)
    z -= z.max(-1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(-1, keepdims=True)).mean(1)


# ------------------------------------------------------------------------------------------------------------ metrics

def classification_metrics(y: np.ndarray, probs: np.ndarray, classes=CLASSES, n_bins: int = 10) -> dict:
    y = np.asarray(y, int)
    pred = probs.argmax(1)
    conf = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y, pred):
        conf[t, p] += 1
    present = [c for c in range(len(classes)) if (y == c).any()]
    recall = {c: conf[c, c] / max(conf[c].sum(), 1) for c in present}
    precision = {c: conf[c, c] / max(conf[:, c].sum(), 1) for c in present}
    f1 = {c: 2 * precision[c] * recall[c] / max(precision[c] + recall[c], _EPS) for c in present}
    top = probs.max(1)
    correct = pred == y
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
        m = (top > lo) & (top <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - top[m].mean())
    onehot = np.eye(len(classes))[y]
    aucs = [a for a in (roc_auc(y == c, probs[:, c]) for c in present) if np.isfinite(a)]
    return {"n": int(len(y)), "accuracy": float(correct.mean()), "balanced_accuracy": float(np.mean(list(recall.values()))), "macro_f1": float(np.mean(list(f1.values()))),
            "macro_auc": float(np.mean(aucs)) if aucs else float("nan"), "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], _EPS, 1)).mean()),
            "brier": float(((probs - onehot) ** 2).sum(1).mean()), "ece": float(ece), "confusion_rows_true_cols_predicted": conf.tolist(), "classes": list(classes),
            "per_class": {classes[c]: {"recall": float(recall[c]), "precision": float(precision[c]), "f1": float(f1[c]), "n": int((y == c).sum())} for c in present}}


def bootstrap_by_patient(records: list[dict], probs: np.ndarray, metric: str, *, classes=CLASSES, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95 % interval of a classification metric, resampling whole patients (their exams are correlated)."""
    y = np.array([r["cls"] for r in records])
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(r["patient"], []).append(i)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        if len(set(y[idx])) < 2:
            continue
        vals.append(classification_metrics(y[idx], probs[idx], classes)[metric])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan"), float("nan")]


def segmentation_by_type(records: list[dict], classes=CLASSES) -> dict:
    """Mean Dice per region, separately for every tumour type (a single pooled number would hide a type that is doing badly)."""
    out = {}
    for c, name in enumerate(classes):
        rows = [r for r in records if r["cls"] == c and r["seg_ok"] and f"dice_{REGIONS[0]}" in r]
        if rows:
            out[name] = {"n": len(rows), **{reg: float(np.mean([r[f"dice_{reg}"] for r in rows])) for reg in REGIONS}}
            out[name]["mean"] = float(np.mean([out[name][reg] for reg in REGIONS]))
    return out


def selection_score(records: list[dict], *, cls_weight: float = 0.4, baseline_glioma: float | None = None, tolerance: float = 0.01, temperature: float = 1.0) -> dict:
    """The number a checkpoint is chosen by: (1 - w) * Dice averaged over tumour TYPES + w * balanced accuracy. A checkpoint whose glioma Dice fell
    more than ``tolerance`` below the starting model's (``baseline_glioma``) is marked as FORGETTING and ranks below every checkpoint that did not."""
    seg = segmentation_by_type(records)
    macro = float(np.mean([v["mean"] for v in seg.values()])) if seg else 0.0
    y = np.array([r["cls"] for r in records])
    cm = classification_metrics(y, probabilities(records, temperature))
    score = (1 - cls_weight) * macro + cls_weight * cm["balanced_accuracy"]
    glioma = seg.get("glioma", {}).get("mean")
    forgetting = bool(baseline_glioma is not None and glioma is not None and glioma < baseline_glioma - tolerance)
    return {"score": score, "rank_score": score - 1.0 if forgetting else score, "forgetting": forgetting, "macro_dice": macro, "glioma_dice": glioma,
            "balanced_accuracy": cm["balanced_accuracy"], "macro_f1": cm["macro_f1"], "seg_by_type": seg, "classification": cm}


# ------------------------------------------------------------------------------------------------------------ calibration

def fit_temperature(records: list[dict]) -> float:
    """One temperature, fitted by negative log-likelihood on OOF predictions. It changes confidences, never the predicted class."""
    y = np.array([r["cls"] for r in records])

    def nll(log_t):
        p = probabilities(records, float(np.exp(log_t)))
        return -np.log(np.clip(p[np.arange(len(y)), y], _EPS, 1)).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded").x))


def fit_abstention(records: list[dict], temperature: float, *, target_accuracy: float = 0.95, min_coverage: float = 0.7) -> dict:
    """Smallest "minimum top probability" whose accepted OOF predictions reach ``target_accuracy``. If that would reject more than
    ``1 - min_coverage`` of the cases, stop at ``min_coverage`` and report the accuracy actually reached."""
    y = np.array([r["cls"] for r in records])
    p = probabilities(records, temperature)
    top, correct = p.max(1), p.argmax(1) == y
    order = np.argsort(-top)
    acc = np.cumsum(correct[order]) / np.arange(1, len(y) + 1)
    n_min = max(int(np.ceil(min_coverage * len(y))), 1)
    good = [n for n in range(n_min, len(y) + 1) if acc[n - 1] >= target_accuracy]
    n = max(good) if good else n_min
    thr = float(top[order][n - 1]) if n < len(y) else 0.0
    kept = top >= thr
    return {"min_prob": round(thr, 4), "coverage": float(kept.mean()), "accuracy_when_answered": float(correct[kept].mean()), "target_accuracy": target_accuracy,
            "target_met": bool(correct[kept].mean() >= target_accuracy)}


def calibrate(records: list[dict], *, target_accuracy: float = 0.95) -> dict:
    t = fit_temperature(records)
    return {"temperature": round(t, 4), **fit_abstention(records, t, target_accuracy=target_accuracy), "fitted_on": f"out-of-fold predictions of {len(records)} cases"}


def review_list(records: list[dict], temperature: float = 1.0, *, max_dice: float = 0.5, min_wrong_prob: float = 0.9) -> list[dict]:
    """Cases worth a human look: very poor Dice, or a confident wrong type. A model error or a LABEL error - only a look at the images can tell, so
    nothing is removed automatically (removing hard cases would inflate every later number)."""
    p = probabilities(records, temperature)
    out = []
    for r, q in zip(records, p):
        why = []
        if r["seg_ok"] and "dice_WT" in r and r["dice_WT"] < max_dice:
            why.append(f"whole-tumour Dice {r['dice_WT']:.2f}")
        if q.argmax() != r["cls"] and q.max() >= min_wrong_prob:
            why.append(f"predicted {CLASSES[int(q.argmax())]} with {q.max():.2f}, labelled {CLASSES[r['cls']]}")
        if why:
            out.append({"id": r["id"], "source": r["source"], "reason": "; ".join(why)})
    return out
