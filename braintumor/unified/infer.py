"""Classification at inference: crop around the (predicted) tumour, T2 hidden, ensemble + flip averaging, calibrated abstention."""
from __future__ import annotations

import numpy as np
import torch

from .net import CLASSIFIER_CHANNELS, CLASSES

UNSURE = "unsure"


def crop_around(tensor: np.ndarray, center, size: int = 128) -> tuple[np.ndarray, tuple]:
    """Cube of ``size`` voxels around ``center`` (moved inwards at the borders, zero-padded when the volume is smaller). -> (crop, origin)."""
    c, dims = tensor.shape[0], tensor.shape[1:]
    out = np.zeros((c, size, size, size), tensor.dtype)
    src, dst, origin = [], [], []
    for d, n in enumerate(dims):
        start = int(round(center[d])) - size // 2
        start = min(max(start, 0), max(n - size, 0))
        length = min(size, n - start)
        src.append(slice(start, start + length))
        dst.append(slice(0, length))
        origin.append(start)
    out[(slice(None), *dst)] = tensor[(slice(None), *src)]
    return out, tuple(origin)


def tumour_center(mask: np.ndarray | None, shape) -> tuple[tuple, bool]:
    if mask is not None and np.any(mask):
        return tuple(float(v) for v in np.argwhere(mask).mean(0)), True
    return tuple((s - 1) / 2 for s in shape), False


def decide(probs: np.ndarray, disagreement: float, lesion_found: bool, calibration: dict, classes=CLASSES) -> tuple[str, list[str]]:
    """Label or "unsure". The thresholds are fitted on OUT-OF-FOLD predictions (see ``braintumor.unified.oof``); without them nothing abstains
    except when no lesion was found."""
    reasons = []
    if not lesion_found:
        reasons.append("no tumour was segmented, so the classifier saw an arbitrary region")
    p_max = float(np.max(probs))
    if p_max < float(calibration.get("min_prob", 0.0)):
        reasons.append(f"top probability {p_max:.2f} is below the calibrated minimum {calibration['min_prob']:.2f}")
    if disagreement > float(calibration.get("max_disagreement", np.inf)):
        reasons.append(f"ensemble members disagree (spread {disagreement:.2f} > {calibration['max_disagreement']:.2f})")
    return (UNSURE if reasons else classes[int(np.argmax(probs))]), reasons


def classify_prepared(ensemble, tensor: np.ndarray, wt_mask: np.ndarray | None, *, size: int = 128, tta: bool = True) -> dict:
    center, found = tumour_center(wt_mask, tensor.shape[1:])
    crop, origin = crop_around(np.ascontiguousarray(tensor, dtype=np.float32), center, size)
    out = ensemble.class_probabilities(torch.from_numpy(crop), tta=tta)
    label, reasons = decide(out["probs"], out["disagreement"], found, ensemble.calibration, ensemble.classes)
    return {"label": label, "argmax": ensemble.classes[int(np.argmax(out["probs"]))], "probabilities": {c: round(float(p), 4) for c, p in zip(ensemble.classes, out["probs"])},
            "unsure_reasons": reasons, "entropy": round(out["entropy"], 4), "member_disagreement": round(out["disagreement"], 4),
            "n_members": len(ensemble.members), "tta": "left-right flip" if tta else "none", "temperature": ensemble.temperature,
            "crop_origin": list(origin), "crop_size": size, "tumour_found": found, "channels_used": list(CLASSIFIER_CHANNELS),
            "calibration": {k: ensemble.calibration[k] for k in ("min_prob", "max_disagreement", "temperature", "fitted_on") if k in ensemble.calibration}}
