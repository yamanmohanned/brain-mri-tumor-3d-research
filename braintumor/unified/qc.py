"""Second-stage data cleaning: scale-free per-case descriptors, robust outlier flags, cross-source duplicate detection and a SHORTCUT audit.

Stage 1 (``braintumor.colab.clean_data``) already rejects broken files and exact copies. This stage looks at what is left:

* descriptors that do not depend on the image's intensity scale (the stage-1 output is rescaled to 16 bit per image),
* robust z-scores (median / MAD) inside each tumour type -> cases to REVIEW. Nothing is silently removed: a rare but real tumour is not an error,
* near-identical images ACROSS collections (merged into one group so they can never sit on both sides of a split),
* the shortcut audit: can the tumour type be predicted from image properties that have nothing to do with the tumour (grid, spacing, brain size,
  background intensity statistics)? If yes, a classifier could learn the collection instead of the tumour, and its accuracy must be read with that in mind.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.stats import rankdata

from .. import MODALITIES

DESCRIPTOR_CHANNELS = ("t1", "t1ce", "flair")                           # T2 is synthetic in one collection: left out of every shortcut-prone feature
SHORTCUT_FEATURES = ("dim0", "dim1", "dim2", "spacing0", "spacing1", "spacing2", "brain_cm3", "bbox_fill",
                     *[f"{c}_{s}" for c in DESCRIPTOR_CHANNELS for s in ("r95_50", "cv", "zero_frac")])


def _nib():
    import nibabel as nib
    return nib


def fingerprint(vol: np.ndarray, n: int = 16) -> np.ndarray:
    """Coarse, normalised n^3 thumbnail of the brain box: equal for copies and (almost) equal for re-exports of one scan."""
    box = ndimage.find_objects((vol != 0).astype(np.uint8))
    if not box:
        return np.zeros(n ** 3, np.float32)
    v = vol[box[0]].astype(np.float32)
    v = ndimage.zoom(v, [n / s for s in v.shape], order=1)
    out = np.zeros((n, n, n), np.float32)
    out[tuple(slice(0, min(n, s)) for s in v.shape)] = v[:n, :n, :n]
    out = out.ravel() - out.mean()
    return out / (np.linalg.norm(out) + 1e-9)


def describe_case(item: dict, *, with_fingerprint: bool = True) -> dict:
    """Descriptors of one item (``image`` = 4 paths in MODALITIES order, ``label``). Reads the voxels once; never modifies a file."""
    nib = _nib()
    rec: dict = {"id": item["id"], "patient": item.get("patient"), "class": item.get("cls"), "source": item.get("source"), "problems": []}
    try:
        imgs = [nib.load(p) for p in item["image"]]
        seg_img = nib.load(item["label"])
        ref = imgs[MODALITIES.index("t1ce")]
        zooms = [float(z) for z in ref.header.get_zooms()[:3]]
        arrays = [np.asarray(i.dataobj, dtype=np.float32) for i in imgs]
        seg = np.asarray(seg_img.dataobj)
        rec.update(dim0=int(ref.shape[0]), dim1=int(ref.shape[1]), dim2=int(ref.shape[2]), spacing0=zooms[0], spacing1=zooms[1], spacing2=zooms[2])
        if any(a.shape != arrays[0].shape for a in arrays) or seg.shape != arrays[0].shape:
            rec["problems"].append("sequence and mask shapes differ")
            return rec
        for m, a in zip(MODALITIES, arrays):
            if not np.isfinite(a).all():
                rec["problems"].append(f"{m} has NaN or infinite values")
        if rec["problems"]:
            return rec
        vv = float(np.prod(zooms))
        brain = np.any([a != 0 for a in arrays], axis=0)
        tumour = seg > 0
        near = ndimage.binary_dilation(tumour, iterations=3) if tumour.any() else tumour
        outside = brain & ~near
        box = ndimage.find_objects(brain.astype(np.uint8))
        rec.update(brain_cm3=float(brain.sum()) * vv / 1000, tumour_cm3=float(tumour.sum()) * vv / 1000, tumour_frac=float(tumour.sum()) / max(int(brain.sum()), 1))
        rec["bbox_fill"] = float(brain.sum() / max(np.prod([s.stop - s.start for s in box[0]]), 1)) if box else 0.0
        labelled, n = ndimage.label(tumour) if tumour.any() else (None, 0)
        sizes = np.bincount(labelled.ravel())[1:] if n else np.array([0])
        rec.update(n_lesions=int(n), largest_lesion_frac=float(sizes.max() / max(sizes.sum(), 1)))
        if tumour.any() and box:
            c = np.argwhere(tumour).mean(0)
            mid = np.array([(s.start + s.stop - 1) / 2 for s in box[0]])
            half = np.array([max(s.stop - s.start, 1) / 2 for s in box[0]])
            rec["centroid_offset"] = float(np.linalg.norm((c - mid) / half))
        for m, a in zip(MODALITIES, arrays):
            v = a[outside] if outside.sum() > 100 else a[brain]
            v = v[v != 0] if v.size else v
            if v.size < 100:
                rec["problems"].append(f"{m}: almost no non-zero voxels")
                continue
            p5, p50, p95, p995 = np.percentile(v, [5, 50, 95, 99.5])
            rec[f"{m}_r95_50"] = float(p95 / max(abs(p50), 1e-6))
            rec[f"{m}_cv"] = float(v.std() / max(abs(v.mean()), 1e-6))
            rec[f"{m}_zero_frac"] = float(1.0 - np.count_nonzero(a[brain]) / max(brain.sum(), 1))
            rec[f"{m}_spike"] = float(a.max() / max(abs(p995), 1e-6))
        if with_fingerprint:
            rec["fingerprint"] = [round(float(x), 5) for x in fingerprint(arrays[MODALITIES.index("t1ce")])]
    except Exception as exc:                                                 # unreadable / truncated file
        rec["problems"].append(f"unreadable: {type(exc).__name__}: {str(exc)[:160]}")
    return rec


def describe_cases(items: list[dict], *, workers: int = 4, with_fingerprint: bool = True, log=print) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    out = []
    with ThreadPoolExecutor(max(workers, 1)) as ex:
        for n, rec in enumerate(ex.map(lambda it: describe_case(it, with_fingerprint=with_fingerprint), items), 1):
            out.append(rec)
            if n % 200 == 0 or n == len(items):
                log(f"    described {n}/{len(items)}")
    return out


# ------------------------------------------------------------------------------------------------------------ outliers

def robust_z(x) -> np.ndarray:
    """0.6745 * (x - median) / MAD; falls back to the standard deviation when the MAD is zero. NaN stays NaN."""
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = mad / 0.6745 if mad > 0 else (np.nanstd(x) or 1.0)
    return (x - med) / scale


def flag_outliers(rows: list[dict], columns: tuple[str, ...], *, by: str = "class", z: float = 4.5) -> dict[str, list[str]]:
    """``{case id: ["tumour_cm3:+6.1", ...]}`` for values more than ``z`` robust SDs from the median of their own tumour type.
    Tumour volume is judged on its log, because sizes are roughly log-normal."""
    flags: dict[str, list[str]] = {}
    for key in sorted({r[by] for r in rows}):
        grp = [r for r in rows if r[by] == key and not r.get("problems")]
        if len(grp) < 8:
            continue
        for col in columns:
            vals = np.array([r.get(col, np.nan) for r in grp], float)
            if col in ("tumour_cm3", "brain_cm3"):
                vals = np.log(np.clip(vals, 1e-3, None))
            zs = robust_z(vals)
            for r, s in zip(grp, zs):
                if np.isfinite(s) and abs(s) > z:
                    flags.setdefault(r["id"], []).append(f"{col}:{s:+.1f}")
    for r in rows:
        if r.get("problems"):
            flags.setdefault(r["id"], []).append("problem:" + "; ".join(r["problems"])[:80])
    return flags


OUTLIER_COLUMNS = ("tumour_cm3", "brain_cm3", "tumour_frac", "n_lesions", "t1ce_spike", "flair_spike", "t1ce_cv", "flair_cv")


def near_duplicate_pairs(rows: list[dict], threshold: float = 0.995, max_pairs: int = 5000) -> list[tuple[str, str, float]]:
    """Pairs of cases (any collection) whose t1ce thumbnails correlate above ``threshold``. Same-patient pairs are expected and returned too."""
    ok = [r for r in rows if r.get("fingerprint") is not None and not r.get("problems")]
    if len(ok) < 2:
        return []
    mat = np.asarray([r["fingerprint"] for r in ok], np.float32)
    ids = [r["id"] for r in ok]
    out: list[tuple[str, str, float]] = []
    for start in range(0, len(ids), 512):                                    # blocks: 1900 x 1900 floats would be fine, but stay safe on small VMs
        sim = mat[start:start + 512] @ mat.T
        for a, b in zip(*np.nonzero(sim >= threshold)):
            i = start + int(a)
            if i < int(b):
                out.append((ids[i], ids[int(b)], round(float(sim[a, b]), 4)))
        if len(out) > max_pairs:
            raise RuntimeError(f"more than {max_pairs} near-duplicate pairs: the threshold {threshold} is too low for this data (or the fingerprints are degenerate)")
    return out


# ------------------------------------------------------------------------------------------------------------ shortcut audit

def roc_auc(positive: np.ndarray, score: np.ndarray) -> float:
    positive = np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _fit_softmax(x: np.ndarray, y: np.ndarray, n_classes: int, l2: float = 1.0) -> np.ndarray:
    n, f = x.shape
    onehot = np.eye(n_classes)[y]

    def fun(w):
        w = w.reshape(f + 1, n_classes)
        z = x @ w[:-1] + w[-1]
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        loss = -np.log(np.clip(p[np.arange(n), y], 1e-12, None)).mean() + 0.5 * l2 * (w[:-1] ** 2).sum() / n
        g = np.vstack([x.T @ (p - onehot) / n + l2 * w[:-1] / n, (p - onehot).mean(0, keepdims=True)])
        return loss, g.ravel()
    return minimize(fun, np.zeros((f + 1) * n_classes), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x.reshape(f + 1, n_classes)


def shortcut_audit(rows: list[dict], classes: tuple[str, ...], *, features: tuple[str, ...] = SHORTCUT_FEATURES, label_key: str = "class",
                   group_key: str = "patient", k: int = 5, seed: int = 0) -> dict:
    """Predict the tumour type from NON-TUMOUR image properties with patient-grouped cross-validation (multinomial logistic regression).

    AUC ~0.5 = these properties say nothing about the type (good). AUC near 1 = the collection can be recognised without looking at the tumour."""
    usable = [r for r in rows if not r.get("problems") and r.get(label_key) is not None]
    if len(usable) < 2 * k:
        return {"verdict": "not enough cases", "n": len(usable)}
    y = np.array([r[label_key] if isinstance(r[label_key], int) else classes.index(r[label_key]) for r in usable])
    x = np.array([[r.get(f, np.nan) for f in features] for r in usable], float)
    med = np.nanmedian(x, axis=0)
    x = np.where(np.isnan(x), med, x)
    groups = sorted({r[group_key] for r in usable})
    rng = np.random.default_rng(seed)
    fold_of = {g: int(i % k) for i, g in enumerate(rng.permutation(groups))}
    fold = np.array([fold_of[r[group_key]] for r in usable])
    proba = np.zeros((len(usable), len(classes)))
    for f in range(k):
        tr, te = fold != f, fold == f
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        present = sorted(set(y[tr]))
        remap = {c: i for i, c in enumerate(present)}
        w = _fit_softmax((x[tr] - mu) / sd, np.array([remap[c] for c in y[tr]]), len(present))
        z = ((x[te] - mu) / sd) @ w[:-1] + w[-1]
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        for c, i in remap.items():
            proba[np.ix_(te, [c])] = p[:, [i]]
    per_class = {classes[c]: roc_auc(y == c, proba[:, c]) for c in sorted(set(y))}
    recall = [float((proba[y == c].argmax(1) == c).mean()) for c in sorted(set(y))]
    auc = float(np.nanmean(list(per_class.values())))
    verdict = "severe" if auc >= 0.9 else "moderate" if auc >= 0.75 else "low"
    # which features carry it: refit on everything, report standardised weight magnitude
    mu, sd = x.mean(0), x.std(0) + 1e-9
    w = _fit_softmax((x - mu) / sd, y, len(classes))
    top = np.abs(w[:-1]).sum(1)
    drivers = [features[i] for i in np.argsort(-top)[:5]]
    return {"n": len(usable), "macro_auc": round(auc, 3), "per_class_auc": {k_: round(v, 3) for k_, v in per_class.items()},
            "balanced_accuracy": round(float(np.mean(recall)), 3), "chance_balanced_accuracy": round(1 / len(per_class), 3), "verdict": verdict, "main_drivers": drivers,
            "meaning": {"low": "Image properties outside the tumour barely identify the type.",
                        "moderate": "Image properties outside the tumour partly identify the type: a classifier could use them. Rely on the tumour-hidden control and external data.",
                        "severe": "The type can be read off properties that are not the tumour. A classifier trained here may be learning the collection; do not trust its accuracy "
                                  "without the tumour-hidden control and an external test."}[verdict]}
