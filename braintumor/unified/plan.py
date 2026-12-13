"""Unified case manifest, cross-validation plan and leakage audit.

One immutable manifest (``unified_manifest.json``) decides, once, which role every case plays:

* ``test``       - locked; never trains, selects, calibrates or tunes anything; evaluated ONCE at the very end.
* ``fold0..4``   - cross-validation folds. A case validates in its own fold and trains in the other four.
* ``train_only`` - glioma patients the starting checkpoint was already trained on: they may train, but never validate or test.

All exams of a patient, and every group of near-identical images, share one role. ``audit_plan`` proves this before any training starts and the
notebook stops if it fails. The manifest is never re-made: re-running with a different assignment raises instead of overwriting.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .net import CLASSES

TEST, TRAIN_ONLY = "test", "train_only"
N_FOLDS = 5
FOLD_NAMES = tuple(f"fold{i}" for i in range(N_FOLDS))
SEQUENCES = ("t1n", "t1c", "t2w", "t2f")                              # file suffixes, in the order of braintumor.MODALITIES (t1, t1ce, t2, flair)
SOURCE_GLIOMA = "BraTS-GLI"


class LeakageError(RuntimeError):
    """The plan would let information flow between training and validation/test: nothing may be trained until this is fixed."""


class ManifestChangedError(RuntimeError):
    """An existing manifest differs from the one that would be written now. Never overwrite it: earlier results depend on it."""


# ------------------------------------------------------------------------------------------------------------ duplicates

def resolve_cross_role_duplicates(assignment: dict[str, str], group_of: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Near-identical images must share a role. Where a group straddles roles, keep the members in the STRICTEST role (test > lowest fold >
    train_only) and exclude the rest from the experiment. Excluding a training case can only remove information; it never contaminates."""
    def rank(role: str) -> tuple:
        return (0, 0) if role == TEST else (1, int(role[4:])) if role.startswith("fold") else (2, 0)

    members: dict[str, list[str]] = {}
    for cid, g in group_of.items():
        if cid in assignment:
            members.setdefault(g, []).append(cid)
    out, excluded = dict(assignment), {}
    for g, ids in sorted(members.items()):
        roles = {assignment[i] for i in ids}
        if len(roles) > 1:
            keep = min(roles, key=rank)
            for i in sorted(ids):
                if assignment[i] != keep:
                    excluded[i] = f"near-duplicate group {g} also has members in role {keep}; this one ({assignment[i]}) was removed to prevent leakage"
                    out.pop(i, None)
    return out, excluded


def merge_groups(patient_of: dict[str, str], extra_pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find over patients: ``{case id: group id}``; patients linked by a near-duplicate pair share a group."""
    parent = {p: p for p in set(patient_of.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in extra_pairs:
        if a in patient_of and b in patient_of:
            parent[find(patient_of[a])] = find(patient_of[b])
    return {cid: find(p) for cid, p in patient_of.items()}


# ------------------------------------------------------------------------------------------------------------ manifest

def _canonical_hash(cases: dict) -> str:
    return hashlib.sha256(json.dumps({i: [c["role"], c["class"]] for i, c in sorted(cases.items())}, sort_keys=True).encode()).hexdigest()


def build_unified_manifest(glioma_records: list[dict], glioma_split: str | Path, clean_manifest: str | Path, out_path: str | Path, *,
                           extra_pairs: list[tuple[str, str]] | None = None, flags: dict[str, list[str]] | None = None, exclude: dict[str, str] | None = None,
                           seed: int = 42) -> dict:
    """Combine the glioma split and the cleaned meningioma/metastasis folds into one manifest and save it (only if it does not exist yet).

    ``glioma_records``: scan records of the glioma cases (``id``, ``patient``, ``gt_WT_cm3``, ``problems``). Cases with scan problems are excluded."""
    from ..colab.clean_data import glioma_folds
    clean = json.loads(Path(clean_manifest).read_text(encoding="utf-8"))
    cases: dict[str, dict] = {}
    excluded: dict[str, str] = {}
    flags = flags or {}
    glioma_role = glioma_folds(glioma_split, k=N_FOLDS, seed=seed)
    for r in glioma_records:
        if r.get("problems"):
            excluded[r["id"]] = "scan problems: " + "; ".join(r["problems"])[:160]
        elif r["id"] in glioma_role:
            cases[r["id"]] = {"patient": r["patient"], "class": "glioma", "source": SOURCE_GLIOMA, "seg_kind": "regions", "t2_synthetic": False,
                              "role": glioma_role[r["id"]], "tumour_cm3": round(float(r.get("gt_WT_cm3", 0.0)), 3)}
    for r in clean["records"]:
        if r["status"] != "ok":
            excluded[r["id"]] = r.get("reason", "rejected by cleaning")
            continue
        role = clean["assignment"].get(r["id"])
        if role is None:
            excluded[r["id"]] = "not in the cleaning manifest's assignment"
            continue
        cases[r["id"]] = {"patient": r["patient"], "class": r["class"], "source": r["source"],
                          "seg_kind": "regions" if r["labels"] == "regions" else "enhancing_only", "t2_synthetic": bool(r["t2_synthetic"]),
                          "role": role, "tumour_cm3": r.get("tumour_cm3")}
    for i, why in (exclude or {}).items():                       # human decisions on clear data errors, taken BEFORE any training
        if cases.pop(i, None) is not None:
            excluded[i] = "excluded by review: " + why
    group_of = merge_groups({i: c["patient"] for i, c in cases.items()}, extra_pairs or [])
    resolved, dropped = resolve_cross_role_duplicates({i: c["role"] for i, c in cases.items()}, group_of)
    for i in dropped:
        cases.pop(i)
    excluded.update(dropped)
    for i, c in cases.items():
        c["group"] = group_of[i]
        c["flags"] = sorted(flags.get(i, []))
    man = {"version": 1, "seed": seed, "k": N_FOLDS, "classes": list(CLASSES), "assignment_sha256": _canonical_hash(cases), "cases": cases, "excluded": excluded,
           "note": "Roles are final. test = locked; train_only = glioma the starting checkpoint trained on; foldK = validates in K, trains elsewhere."}
    out = Path(out_path)
    if out.is_file():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old.get("assignment_sha256") != man["assignment_sha256"]:
            raise ManifestChangedError(f"{out} already exists with a different assignment (sha256 {old.get('assignment_sha256', '?')[:12]} vs {man['assignment_sha256'][:12]}). "
                                       "Keep the existing file: new folds would invalidate every earlier result. Find out what changed in the inputs.")
        return old
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    tmp.replace(out)
    return man


def load_manifest(path: str | Path) -> dict:
    man = json.loads(Path(path).read_text(encoding="utf-8"))
    if man.get("assignment_sha256") != _canonical_hash(man["cases"]):
        raise ManifestChangedError(f"{path} was edited after it was written (its assignment hash no longer matches). Restore the original.")
    return man


def fold_ids(man: dict, fold: int) -> dict[str, list[str]]:
    """Training and validation ids of one CV fold. The locked test cases appear in neither."""
    name = f"fold{fold}"
    val = sorted(i for i, c in man["cases"].items() if c["role"] == name)
    train = sorted(i for i, c in man["cases"].items() if c["role"] != name and c["role"] != TEST)
    return {"train": train, "val": val}


def test_ids(man: dict) -> list[str]:
    return sorted(i for i, c in man["cases"].items() if c["role"] == TEST)


def class_table(man: dict) -> list[dict]:
    rows: dict[tuple, int] = {}
    for c in man["cases"].values():
        key = (c["role"], c["class"], c["seg_kind"])
        rows[key] = rows.get(key, 0) + 1
    return [{"role": r, "class": k, "labels": s, "cases": n} for (r, k, s), n in sorted(rows.items())]


# ------------------------------------------------------------------------------------------------------------ audit

def audit_plan(man: dict, *, external_ids=(), near_pairs=(), min_val_per_class: int = 5, raise_on_fail: bool = True) -> dict:
    """Every leakage check, each recorded as pass/fail. Raises ``LeakageError`` listing the failures unless ``raise_on_fail`` is False."""
    cases = man["cases"]
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    roles = {c["role"] for c in cases.values()}
    valid = {TEST, TRAIN_ONLY, *FOLD_NAMES}
    check("every case has exactly one valid role", roles <= valid, f"unexpected roles: {sorted(roles - valid)}" if roles - valid else f"{len(cases)} cases")

    def split_by(key: str) -> list[str]:
        seen: dict[str, set] = {}
        for c in cases.values():
            seen.setdefault(c[key], set()).add(c["role"])
        return [k for k, v in seen.items() if len(v) > 1]
    bad_patients, bad_groups = split_by("patient"), split_by("group")
    check("no patient is in two roles", not bad_patients, f"{len(bad_patients)} patients, e.g. {bad_patients[:3]}" if bad_patients else "all exams of a patient stay together")
    check("no near-duplicate group is in two roles", not bad_groups, f"{len(bad_groups)} groups, e.g. {bad_groups[:3]}" if bad_groups else "")

    clash = []
    for k in range(N_FOLDS):
        f = fold_ids(man, k)
        tr, va, te = set(f["train"]), set(f["val"]), set(test_ids(man))
        if tr & va or te & (tr | va):
            clash.append(k)
    check("in every fold: train, validation and test are disjoint", not clash, f"folds {clash}" if clash else "")
    coverage = {i for k in range(N_FOLDS) for i in fold_ids(man, k)["val"]} | {i for i, c in cases.items() if c["role"] in (TRAIN_ONLY, TEST)}
    check("every case is validated exactly once, is train-only, or is test", coverage == set(cases), f"{len(set(cases) - coverage)} unaccounted")
    bad_train_only = [i for i, c in cases.items() if c["role"] == TRAIN_ONLY and c["class"] != "glioma"]
    check("train_only holds only glioma (the starting checkpoint's training patients)", not bad_train_only, str(bad_train_only[:3]))
    overlap = sorted(set(external_ids) & set(cases))
    check("no external-test case (e.g. MOTUM) is in the manifest", not overlap, str(overlap[:3]))
    straddle = [(a, b, s) for a, b, s in near_pairs if a in cases and b in cases and cases[a]["role"] != cases[b]["role"]]
    check("no near-identical image pair crosses roles", not straddle, f"{len(straddle)} pairs, e.g. {straddle[:2]}" if straddle else f"{len(list(near_pairs))} pairs checked")

    thin = []
    for k in range(N_FOLDS):
        val = [cases[i] for i in fold_ids(man, k)["val"]]
        for cls in CLASSES:
            n, n_seg = sum(c["class"] == cls for c in val), sum(c["class"] == cls and c["seg_kind"] == "regions" for c in val)
            if n < min_val_per_class or n_seg < min_val_per_class:
                thin.append(f"fold{k}/{cls}: {n} cases ({n_seg} with region labels)")
    check(f"each fold validates at least {min_val_per_class} cases of every type", not thin, "; ".join(thin[:4]))

    notes = []
    for cls in CLASSES:
        sel = [c for c in cases.values() if c["class"] == cls]
        if sel and all(c["t2_synthetic"] for c in sel):
            notes.append(f"{cls}: T2 is synthetic for every case - the classifier is never shown T2")
    report = {"ok": all(c["ok"] for c in checks), "checks": checks, "notes": notes, "assignment_sha256": man.get("assignment_sha256"),
              "counts": class_table(man)}
    if raise_on_fail and not report["ok"]:
        raise LeakageError("leakage audit failed:\n" + "\n".join(f"  - {c['check']}: {c['detail']}" for c in checks if not c["ok"]))
    return report


# ------------------------------------------------------------------------------------------------------------ items / sampling

def case_item(cid: str, case: dict, folder: str | Path) -> dict:
    """Training item of a cleaned (1 mm, BraTS-named) case folder ``<folder>/<id>/<id>-{t1n,t1c,t2w,t2f,seg|enhancing}.nii.gz``."""
    base = Path(folder) / cid / cid
    regions = case["seg_kind"] == "regions"
    return {"id": cid, "image": [f"{base}-{s}.nii.gz" for s in SEQUENCES], "label": f"{base}-{'seg' if regions else 'enhancing'}.nii.gz", "ncr": 1, "ed": 2, "et": 3,
            "cls": CLASSES.index(case["class"]), "seg_ok": int(regions), "patient": case["patient"], "source": case["source"], "t2_synth": int(case["t2_synthetic"])}


def build_items(man: dict, ids: list[str], *, glioma_cases: dict, clean_root: str | Path) -> list[dict]:
    """Items for ``ids``. Glioma comes from the discovered BraTS 2023 folder (its own file names and label integers), the rest from the cleaned folders."""
    items = []
    for cid in ids:
        c = man["cases"][cid]
        if c["class"] == "glioma":
            g = glioma_cases[cid]
            items.append({"id": cid, "image": list(g["image"]), "label": g["label"], "ncr": g["ncr"], "ed": g["ed"], "et": g["et"], "cls": 0, "seg_ok": 1,
                          "patient": c["patient"], "source": c["source"], "t2_synth": 0})
        else:
            items.append(case_item(cid, c, Path(clean_root) / c["class"]))
    return items


def sample_epoch(items: list[dict], n_samples: int, *, seed: int, epoch: int, class_probs=(1 / 3, 1 / 3, 1 / 3)) -> list[int]:
    """Indices for one epoch: pick the tumour type with ``class_probs`` (balanced by default: glioma is replayed as often as each new type), then a
    case of that type; without replacement while the type has enough cases. Deterministic in (seed, epoch), so a resumed run reproduces it."""
    rng = np.random.default_rng([seed, epoch])
    by_class = {k: [i for i, it in enumerate(items) if it["cls"] == k] for k in range(len(CLASSES))}
    present = [k for k, v in by_class.items() if v]
    p = np.array([class_probs[k] for k in present], float)
    counts = rng.multinomial(n_samples, p / p.sum())
    chosen: list[int] = []
    for k, n in zip(present, counts):
        pool = by_class[k]
        chosen += [int(i) for i in rng.choice(pool, size=int(n), replace=int(n) > len(pool))]
    rng.shuffle(chosen)
    return chosen
