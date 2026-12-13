"""Per-patient evaluation with the SAME pipeline the model was validated with (deterministic transforms -> sliding window -> sigmoid >= 0.5), using the
repo's metric implementations (``braintumor.metrics``: Dice, IoU, precision, recall, HD95, ASSD, surface Dice, lesion-wise detection, bootstrap CIs).

Validation and test results are kept apart by construction: they go to different files (``val_*`` / ``test_*``), and the test split is protected by
a usage log - evaluating it again with a DIFFERENT checkpoint is refused unless explicitly allowed, because choosing among models on the test set
turns it into a second validation set.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .. import REGIONS
from ..metrics import evaluate_case, summarize_metrics
from .dataset_prep import patient_key
from .paths import atomic_write_json, atomic_write_text, read_json, utc_now

METRICS = ("dice", "iou", "precision", "recall", "specificity", "f1", "hd95", "assd", "sdice_1mm", "sdice_2mm", "vol_error_pct")
TEST_LOG = "test_usage_log.json"


class TestSetReuseError(RuntimeError):
    __test__ = False          # not a pytest class


def assert_test_allowed(eval_dir: str | Path, checkpoint_sha: str, allow_repeat: bool = False) -> list[dict]:
    """Raise if the test split was already evaluated with another checkpoint. Re-running the SAME checkpoint (e.g. after an interruption) is fine."""
    log = read_json(Path(eval_dir) / TEST_LOG, {"entries": []}) or {"entries": []}
    other = [e for e in log["entries"] if e["checkpoint_sha256"] != checkpoint_sha]
    if other and not allow_repeat:
        raise TestSetReuseError(
            f"the test split was already evaluated with {len(other)} other checkpoint(s) (first: {other[0]['checkpoint_sha256'][:12]} on {other[0]['utc']}). "
            "Evaluating a different model on it means the test set is influencing model choice. If you are sure (e.g. a final re-run after a bug fix), "
            "set ALLOW_REPEAT_TEST_EVAL = True - the log will record that you did.")
    return log["entries"]


def record_test_use(eval_dir: str | Path, checkpoint_sha: str, n_patients: int, allowed_repeat: bool) -> None:
    p = Path(eval_dir) / TEST_LOG
    log = read_json(p, {"entries": []}) or {"entries": []}
    log["entries"].append({"checkpoint_sha256": checkpoint_sha, "n_patients": n_patients, "utc": utc_now(), "repeat_override": bool(allowed_repeat)})
    atomic_write_json(p, log)


def cluster_bootstrap_ci(values, groups, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean and percentile CI where whole PATIENTS are resampled (all exams of a patient move together). Exams of one patient are correlated, so
    resampling exams one by one would give intervals that are too narrow. NaNs (undefined metric) are dropped before grouping."""
    v, g = np.asarray(values, float), np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return {"n_exams": 0, "n_patients": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    uniq, inv = np.unique(g, return_inverse=True)
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"n_exams": int(len(v)), "n_patients": int(len(uniq)), "mean": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def _affine_and_spacing(img) -> tuple[np.ndarray, tuple]:
    aff = getattr(img, "affine", None)
    if aff is None:
        return np.eye(4), (1.0, 1.0, 1.0)
    a = np.asarray(aff.detach().cpu() if torch.is_tensor(aff) else aff, dtype=float).reshape(-1, 4, 4)[0]
    return a, tuple(float(x) for x in np.linalg.norm(a[:3, :3], axis=0))


def labels_from_regions(masks: np.ndarray, ncr: int, ed: int, et: int) -> np.ndarray:
    """(3,X,Y,Z) bool [TC, WT, ET] -> label map in the dataset's own convention (ET > NCR > ED precedence)."""
    tc, wt, et_m = masks[0], masks[1], masks[2]
    lab = np.zeros(wt.shape, np.uint8)
    lab[wt] = ed
    lab[tc] = ncr
    lab[et_m] = et
    return lab


def _loader(items: list[dict], workers: int):
    from monai.data import DataLoader, Dataset
    from ..data import build_transforms
    return DataLoader(Dataset(items, build_transforms(False)), batch_size=1, shuffle=False, num_workers=workers)


def predict_batch(model, vb, roi, overlap: float, device, amp: bool, sw_batch_size: int = 2) -> torch.Tensor:
    from monai.inferers import sliding_window_inference
    vx = vb["image"].to(device)
    with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
        logit = sliding_window_inference(vx, roi_size=tuple(roi), sw_batch_size=sw_batch_size, predictor=model, overlap=overlap)
    return torch.sigmoid(logit.float())


@torch.inference_mode()
def evaluate_split(model: torch.nn.Module, items: list[dict], out_dir: str | Path, split: str, *, roi=(128, 128, 128), overlap: float = 0.5, device=None, amp: bool = True,
                   predictions_dir: str | Path | None = None, workers: int = 2, resume: bool = True, n_boot: int = 2000, log: Callable[[str], None] = print) -> dict:
    """Evaluate ``items`` patient by patient (resumable). Writes ``<split>_per_patient_metrics.csv`` and ``<split>_summary.json``."""
    import nibabel as nib
    from tqdm.auto import tqdm
    device = device or next(model.parameters()).device
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_p = out / f"{split}_per_patient_metrics.csv"
    rows = pd.read_csv(csv_p).to_dict("records") if (resume and csv_p.exists()) else []
    done = {r["patient_id"] for r in rows}
    todo = [it for it in items if it["id"] not in done]
    log(f"  evaluating {len(todo)} of {len(items)} {split} patients ({len(done)} already done) with overlap {overlap}")
    model.eval()
    pred_dir = Path(predictions_dir) if predictions_dir else None
    if pred_dir:
        pred_dir.mkdir(parents=True, exist_ok=True)
    for vb in tqdm(_loader(todo, workers), total=len(todo), desc=f"{split} evaluation", dynamic_ncols=True, mininterval=3.0):
        t0 = time.time()
        pid = vb["id"][0] if isinstance(vb["id"], (list, tuple)) else str(vb["id"])
        prob = predict_batch(model, vb, roi, overlap, device, amp)
        pred = (prob[0] >= 0.5).cpu().numpy()
        gt = (vb["label"][0] > 0.5).cpu().numpy()
        aff, spacing = _affine_and_spacing(vb["image"])
        res = evaluate_case({r: pred[i] for i, r in enumerate(REGIONS)}, {r: gt[i] for i, r in enumerate(REGIONS)}, spacing)
        for r in REGIONS:
            rows.append({"patient_id": pid, "region": r, **res[r], "seconds": round(time.time() - t0, 1)})
        if pred_dir:
            it = next(i for i in todo if i["id"] == pid)
            lab = labels_from_regions(pred, it["ncr"], it["ed"], it["et"])
            nib.save(nib.Nifti1Image(lab, aff), str(pred_dir / f"{pid}_pred.nii.gz"))
        pd.DataFrame(rows).to_csv(csv_p, index=False)
    df = pd.DataFrame(rows)
    summary = summarize_metrics(df.to_dict("records"), metrics=METRICS, n_boot=n_boot)
    per_region = {}
    groups = df.patient_id.map(patient_key)
    for r in REGIONS:
        m = summary[r]["metrics"]
        cb = cluster_bootstrap_ci(df[df.region == r].dice.to_numpy(), groups[df.region == r].to_numpy(), n_boot=n_boot)
        per_region[r] = {"n_exams": summary[r]["n_patients"], "n_patients": cb["n_patients"], "n_gt_empty": summary[r]["n_gt_empty"], "n_missed": summary[r]["n_missed"],
                         "dice_mean": m["dice"]["mean"], "dice_ci95": [cb["ci_low"], cb["ci_high"]], "dice_median": m["dice"]["median"],
                         "precision_mean": m["precision"]["mean"], "recall_mean": m["recall"]["mean"],
                         "hd95_mm_mean_penalised": m["hd95"]["mean"], "hd95_mm_median_both_nonempty": m["hd95_raw"]["median"], "hd95_n_both_nonempty": m["hd95_raw"]["n"],
                         "iou_mean": m["iou"]["mean"], "assd_mm_mean_penalised": m["assd"]["mean"]}
    result = {"split": split, "n_exams": int(df.patient_id.nunique()), "n_patients": int(groups.nunique()), "utc": utc_now(), "overlap": overlap, "roi": list(roi),
              "overall_dice_mean_of_regions": float(np.mean([per_region[r]["dice_mean"] for r in REGIONS])), "per_region": per_region,
              "conventions": "Dice/IoU: both-empty = 1, one-empty = 0 (BraTS). HD95/ASSD penalised mean uses the volume diagonal for one-empty cases; "
                             "hd95_mm_median_both_nonempty excludes them. Precision/recall are NaN (excluded from the mean) when undefined. "
                             "Dice CI95: bootstrap over PATIENTS (all exams of a patient resampled together); other intervals in full_summary resample exams.",
          }
    atomic_write_json(out / f"{split}_summary.json", {**result, "full_summary": summary}, indent=1)
    atomic_write_text(out / f"{split}_summary.md", summary_markdown(result))
    result["per_patient"] = df
    return result


def summary_table(result: dict) -> pd.DataFrame:
    rows = []
    for r, v in result["per_region"].items():
        rows.append({"region": r, "exams/patients": f"{v['n_exams']}/{v['n_patients']}", "Dice": f"{v['dice_mean']:.4f} [{v['dice_ci95'][0]:.3f}, {v['dice_ci95'][1]:.3f}]", "Dice median": round(v["dice_median"], 4),
                     "Precision": round(v["precision_mean"], 4), "Recall": round(v["recall_mean"], 4), "HD95 median (mm)": round(v["hd95_mm_median_both_nonempty"], 2),
                     "HD95 mean, penalised (mm)": round(v["hd95_mm_mean_penalised"], 2), "IoU": round(v["iou_mean"], 4)})
    return pd.DataFrame(rows).set_index("region")


def summary_markdown(result: dict) -> str:
    t = summary_table(result)
    head = "| region | " + " | ".join(t.columns) + " |\n|---|" + "---|" * len(t.columns) + "\n"
    body = "".join(f"| {idx} | " + " | ".join(str(x) for x in row) + " |\n" for idx, row in t.iterrows())
    return (f"# {result['split'].upper()} results ({result['n_exams']} exams from {result['n_patients']} patients)\n\nOverall Dice (mean of TC/WT/ET): **{result['overall_dice_mean_of_regions']:.4f}**\n\n"
            f"{head}{body}\n{result['conventions']}\n")


@torch.inference_mode()
def predict_case(model, item: dict, roi=(128, 128, 128), overlap: float = 0.5, device=None, amp: bool = True) -> dict:
    """Image, ground truth and prediction of ONE patient on the model's working grid (for figures)."""
    device = device or next(model.parameters()).device
    vb = next(iter(_loader([item], 0)))
    prob = predict_batch(model, vb, roi, overlap, device, amp)
    return {"id": item["id"], "image": vb["image"][0].cpu().numpy(), "gt": (vb["label"][0] > 0.5).cpu().numpy(), "pred": (prob[0] >= 0.5).cpu().numpy(),
            "ncr": item["ncr"], "ed": item["ed"], "et": item["et"]}
