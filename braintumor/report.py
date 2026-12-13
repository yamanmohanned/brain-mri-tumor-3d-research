"""Structured, honest per-analysis report (JSON + HTML). Nothing here asserts diagnosis, grade or malignancy."""
from __future__ import annotations

import datetime as _dt
import html
import platform

import numpy as np

from . import MODALITIES, REGION_NAMES, RESEARCH_DISCLAIMER, __version__
from .measure import METHODS, characteristics, lesion_table, round_for_display
from .pipeline import AnalysisResult, mesh_summary

STATIC_LIMITATIONS = [
    "Research prototype: not a medical device, not clinically validated, not for diagnosis, grading or treatment decisions.",
    "The model was trained on BraTS-style adult glioma MRI (skull-stripped, co-registered, 1 mm isotropic; T1, T1ce, T2, FLAIR). "
    "Behaviour on other tumour types, paediatric, post-operative or differently processed scans is unknown.",
    "A segmentation is a model prediction (or a supplied annotation), not confirmed anatomy; boundaries carry uncertainty of at least about one voxel.",
    "Measurements are made on a 1 mm working grid; lengths are meaningful to roughly +/-1 mm at best and volumes to the boundary-sensitivity range shown, "
    "before any segmentation error is considered.",
    "The 'oedema' label includes non-enhancing signal change that is not necessarily tumour infiltration; the label does not identify tumour type or grade.",
    "Reported validation metrics (if any) describe the model's average behaviour on a research dataset, not the correctness of this particular case.",
]


def _fmt_meas(m: dict) -> dict:
    return round_for_display(m)


UNIFIED_LIMITATION = (
    "The model was trained on pre-treatment, skull-stripped, 1 mm brain MRI of three tumour types only: adult glioma (BraTS 2023), meningioma "
    "(BraTS-MEN) and brain metastases (UCSF-BMSR). It has never seen healthy brains, other tumour types, children or post-operative scans, and the "
    "tumour type may partly reflect which collection a scan resembles. The type prediction is not a diagnosis.")

TYPE_WARNING = ("The tumour type is unreliable on scans from a new source (another hospital, scanner or protocol). "
                "Do not rely on it.")
# results of the external check, shown only for the exact model file they were measured on
EXTERNAL_TYPE_CHECK = {
    "52d6b912380ed584d7f53d70d2ff323262f149ab1f9b39c4be3ed10e5d8091e2":
        "Measured on another hospital's thick-slice scans (MOTUM, glioma and metastasis): the model answered 'unsure' for 47 of 64, "
        "and only 9 of the 17 types it did give were correct.",
}


def type_warning(model_info: dict | None) -> str:
    measured = EXTERNAL_TYPE_CHECK.get((model_info or {}).get("sha256", ""))
    return f"{TYPE_WARNING} {measured}" if measured else TYPE_WARNING


def _brain_centre_mm(res: AnalysisResult):
    mesh = res.brain_mesh
    return None if mesh is None or not len(mesh.vertices) else (mesh.vertices.min(0) + mesh.vertices.max(0)) / 2


def build_report(res: AnalysisResult) -> dict:
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    is_pred = res.source == "model"
    meas = {r: _fmt_meas(m) for r, m in res.measurements.items()}
    wt = meas["WT"]
    card = (res.model_info or {}).get("card", {}) or {}
    ev = card.get("evaluation")

    # --- 3: model / provenance
    if is_pred:
        mi = res.model_info or {}
        model_sec = {"kind": "Model prediction", "checkpoint": mi.get("path"), "sha256": mi.get("sha256"), "architecture": mi.get("arch"),
                     "parameters": mi.get("n_params"), "checkpoint_format": mi.get("format"), "checkpoint_meta": mi.get("meta"),
                     "inference_config": res.config.get("infer")}
    else:
        model_sec = {"kind": "Externally supplied segmentation (not a model prediction)", "source": res.source_detail,
                     "note": "Measurements and the 3D model describe the supplied annotation. No model was run."}

    # --- 7: validation evidence
    if is_pred and ev:
        validation = {"evidence_level": ev.get("evidence_level"), "caveats": ev.get("why", []), "acceptance_criteria_passed": ev.get("criteria_passed"),
                      "n_test_exams" if res.classification else "n_test_patients": ev.get("n_test"), "split_manifest_sha256": ev.get("split_manifest_sha256"), "summary": ev.get("summary"),
                      "scope": "Population-level performance on a held-out research dataset; says nothing about this scan.",
                      "criteria_note": ev.get("criteria_note")}
    elif is_pred:
        validation = {"evidence_level": "Not validated", "caveats": ["No evaluation record is attached to this checkpoint (no *.card.json)."],
                      "scope": "No held-out performance figures are available for this checkpoint."}
    else:
        validation = {"evidence_level": "Not applicable (no model used)", "caveats": []}

    # --- 8: quality & uncertainty
    warnings = [i.message for i in res.qc if i.severity == "warning"]
    unc = res.uncertainty
    if unc:
        for r in ("WT", "ET"):
            lo, hi = unc[r]["volume_range_cm3"]
            v = res.measurements[r].get("volume_cm3", 0.0)
            if v > 0 and (hi - lo) / max(v, 1e-9) > 0.5:
                warnings.append(f"{r}: predicted volume is highly threshold-sensitive ({lo:.1f}-{hi:.1f} cm3 between probability cut-offs 0.8 and 0.2).")
    if res.measurements["WT"].get("n_components", 0) > 1:
        warnings.append(f"Whole tumour consists of {res.measurements['WT']['n_components']} separate components (multifocal, or fragmented prediction).")
    if not res.measurements["WT"].get("present"):
        warnings.append("No whole-tumour region was found.")
    mw = [r for r, m in res.measurements.items() if m.get("present") and m.get("mesh_watertight") is False]
    if mw:
        warnings.append(f"Surface mesh not watertight for {mw}: surface area / mesh volume are approximate.")

    # --- 10: interpretation (templated, descriptive only)
    who = "The model predicts" if is_pred else "The supplied annotation contains"
    if wt.get("present"):
        lo, hi = wt["volume_cm3_boundary_range"]
        et = res.measurements["ET"]
        interp = (f"{who} a whole-tumour region of about {wt['volume_cm3']} cm3 (a +/-1-voxel boundary shift would give {lo}-{hi} cm3), "
                  f"with a longest 3D dimension of about {wt['max_diameter_mm']} mm (orthogonal L x W x H about "
                  f"{wt['length_mm']} x {wt['width_mm']} x {wt['height_mm']} mm), in {wt['n_components']} connected component(s). "
                  + "An enhancing-tumour region is "
                  + (f"present ({round(et['volume_cm3'], 1)} cm3)." if et.get("present") else "not predicted/present.")
                  + " These are geometric descriptions of the segmentation only; they do not establish tumour type, grade or malignancy.")
    else:
        interp = f"{who} no whole-tumour region. This does not exclude disease: the model may have missed a lesion or the input may be unsuitable."
    if is_pred:
        interp += (" Treat the result as a research output to be reviewed against the images by a qualified specialist; "
                   f"the model's evidence level is: {validation['evidence_level']}.")

    cl = res.classification
    limitations = list(STATIC_LIMITATIONS)
    if cl:
        cl = {**cl, "reliability_warning": type_warning(res.model_info)}
        limitations[1] = UNIFIED_LIMITATION
        p = ", ".join(f"{k} {v:.0%}" for k, v in sorted(cl["probabilities"].items(), key=lambda kv: -kv[1]))
        interp += (f" Research tumour-type classifier: {cl['label']} ({p}). It uses T1, T1ce and FLAIR only and is not a diagnosis. "
                   f"{cl['reliability_warning']}")
        if cl["label"] == "meningioma":
            interp += " For a meningioma, size is described by the tumour core: the surrounding oedema is not tumour tissue."
    lesions = lesion_table(res.masks["TC" if res.measurements["TC"].get("present") else "WT"], res.work_affine, _brain_centre_mm(res))

    return {
        "title": "Brain MRI tumour segmentation - research analysis report",
        "classification": cl,
        "characteristics": characteristics(res.measurements),
        "lesions": lesions, "generated_utc": now, "case_id": res.case_id,
        "disclaimer": RESEARCH_DISCLAIMER,
        "provenance": {"software_version": __version__, "python": platform.python_version(), "result_type": "model prediction" if is_pred else "external annotation",
                       "timings_s": res.timings},
        "1_input": {**res.volume, "working_grid": {"shape": list(res.prep.work_shape), "spacing_mm": 1.0, "orientation": "RAS",
                                                   "resampled": res.prep.grid.resampled},
                    "foreground_crop_voxels": [s.stop - s.start for s in res.prep.crop]},
        "2_modalities": {"detected": list(res.volume["modalities"]), "required_by_model": list(MODALITIES),
                         "all_present": set(MODALITIES) <= set(res.volume["modalities"])},
        "3_model": model_sec,
        "4_segmentation": {"label": "Model prediction" if is_pred else "Annotation (not a model output)",
                           "regions": {r: {"name": REGION_NAMES[r], "present": res.measurements[r]["present"],
                                           "n_voxels": res.measurements[r]["n_voxels"]} for r in res.measurements},
                           "postprocessing": res.postprocess_log},
        "5_measurements": {"values": meas, "methods": METHODS, "units": "mm / mm2 / cm3 in scanner RAS+ physical space",
                           "precision_note": "Rounded to 1 mm and 0.1 cm3; finer values would overstate the data's resolution."},
        "6_reconstruction": {"method": "marching cubes at iso-level 0.5 on the binary mask, vertices mapped to scanner RAS+ mm via the affine; "
                                       "no smoothing in the measurement mesh", "meshes": mesh_summary(res),
                             "anatomical_reference": "brain shell from T1 foreground (display only)" if res.brain_mesh is not None else None},
        "7_validation": validation,
        "8_quality_and_uncertainty": {"warnings": warnings, "qc": [{"severity": i.severity, "message": i.message} for i in res.qc],
                                      "prediction_uncertainty": unc,
                                      "uncertainty_note": "Voxel probabilities are not calibrated confidence values; ranges show sensitivity to the decision threshold."
                                      if unc else None},
        "9_limitations": limitations,
        "10_interpretation": interp,
    }


# ----------------------------------------------------------------------------- HTML

_CSS = """
:root{--bg:#f2f5f9;--surface:#fff;--alt:#f0f4f8;--line:#e1e7ee;--text:#17212b;--muted:#5b6a79;--primary:#0e8a90;--link:#0b6f74;
--danger:#c62f2f;--danger-bg:#fdeded;--warn:#9a5b00;--warn-bg:#fff4d9;--good:#18794e;--good-bg:#e1f5ea;--wt:#33cc4d;--tc:#f24040;--et:#e6c000}
@media (prefers-color-scheme:dark){:root{--bg:#0d151d;--surface:#152230;--alt:#1a2a3a;--line:#263748;--text:#e7eef5;--muted:#9db0c1;--primary:#2eb8bd;--link:#52cdd1;
--danger:#ff8078;--danger-bg:#3a1f22;--warn:#e8b84a;--warn-bg:#3a2f14;--good:#5bd48a;--good-bg:#123223;--et:#ffd91a}}
*{box-sizing:border-box}
body{font-family:'Segoe UI Variable Text','Segoe UI',system-ui,Arial,sans-serif;background:var(--bg);color:var(--text);margin:0;padding:32px 16px;line-height:1.5}
.page{max-width:1000px;margin:0 auto}
header.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:14px}
h1{font-size:26px;margin:0 0 2px;letter-spacing:-.2px}
.meta{color:var(--muted);font-size:13px}
.badge{display:inline-block;border-radius:999px;padding:3px 12px;font-size:12px;font-weight:700;border:1px solid var(--line);background:var(--alt);color:var(--muted)}
.badge.bad{background:var(--danger-bg);color:var(--danger);border-color:var(--danger)}.badge.mid{background:var(--warn-bg);color:var(--warn);border-color:var(--warn)}
.badge.good{background:var(--good-bg);color:var(--good);border-color:var(--good)}
.disc{background:var(--danger-bg);color:var(--danger);border:1px solid var(--danger);border-radius:10px;padding:10px 14px;font-weight:600;margin:12px 0 18px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0 0 18px}
.kpi{background:var(--surface);border:1px solid var(--line);border-left:5px solid var(--line);border-radius:12px;padding:12px 14px}
.kpi.wt{border-left-color:var(--wt)}.kpi.tc{border-left-color:var(--tc)}.kpi.et{border-left-color:var(--et)}.kpi.d{border-left-color:var(--text)}
.kpi span{display:block;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.kpi b{font-size:26px}.kpi small{color:var(--muted);margin-left:4px}
section.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:6px 18px 16px;margin:0 0 14px}
h2{font-size:15px;color:var(--link);border-bottom:1px solid var(--line);padding-bottom:6px;margin:14px 0 10px}
h3{font-size:14px;margin:14px 0 6px}
.warn{background:var(--warn-bg);color:var(--warn);border-left:4px solid var(--warn);border-radius:6px;padding:8px 12px;margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:4px 0}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--alt);color:var(--muted);font-size:11px;letter-spacing:.06em;text-transform:uppercase}
code{background:var(--alt);padding:1px 5px;border-radius:4px}small{color:var(--muted)}
details summary{cursor:pointer;color:var(--link);font-weight:600;margin:6px 0}
footer{color:var(--muted);font-size:12px;text-align:center;margin-top:22px}
@media (max-width:720px){.kpis{grid-template-columns:repeat(2,1fr)}}
@media print{body{background:#fff;color:#000;padding:0}:root{--surface:#fff;--alt:#f3f3f3;--line:#ccc;--text:#000;--muted:#444}
section.card,.kpi{break-inside:avoid;box-shadow:none}.badge,.disc,.warn,.kpi{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def _tbl(rows, head=None):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head) if head else ""
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table>{('<tr>' + h + '</tr>') if head else ''}{body}</table>"


def _evidence_class(level) -> str:
    s = str(level or "")
    if s.startswith("Not validated"):
        return "bad"
    if s.startswith("Experimental"):
        return "mid"
    if s.startswith(("Validated", "Independently")):
        return "good"
    return ""


def render_html(rep: dict, compact: bool = False) -> str:
    """Standalone HTML report. ``compact=True`` returns an unstyled body for the in-app viewer (which applies the active theme itself)."""
    esc = html.escape
    m = rep["5_measurements"]["values"]
    rows = []
    for label, key, unit in (("Volume", "volume_cm3", "cm3"), ("Volume, +/-1 voxel boundary range", "volume_cm3_boundary_range", "cm3"),
                             ("Max 3D diameter (Feret)", "max_diameter_mm", "mm"), ("Length L", "length_mm", "mm"), ("Width W", "width_mm", "mm"),
                             ("Height H", "height_mm", "mm"), ("Max axial in-plane diameter", "axial_max_diameter_mm", "mm"),
                             ("Axis-aligned bounding box (R-L, A-P, S-I)", "aabb_extent_mm", "mm"), ("Surface area", "surface_area_cm2", "cm2"),
                             ("Centroid (scanner RAS)", "centroid_world_mm", "mm"), ("Connected components", "n_components", "")):
        rows.append([label + (f" [{unit}]" if unit else "")] + [(m[r].get(key, "-") if m[r].get("present") else "absent") for r in ("WT", "TC", "ET")])
    v = rep["7_validation"]
    val_rows = []
    for r, s in (v.get("summary") or {}).items():
        val_rows.append([r, s.get("dice"), s.get("hd95_median_mm")])
    sections: list[tuple[str, str]] = []     # (heading, html body)
    if rep.get("classification"):
        c = rep["classification"]
        head = f"<p><b>Predicted type: {esc(c['label'])}</b>" + ("" if c["label"] != "unsure" else f" (closest: {esc(c['argmax'])})") + "</p>"
        table = _tbl([[k, f"{v:.1%}"] for k, v in sorted(c["probabilities"].items(), key=lambda kv: -kv[1])], ["Type", "Probability"])
        why = "".join(f"<div class='warn'>{esc(w)}</div>" for w in c.get("unsure_reasons", []))
        head += f"<div class='warn'>{esc(c.get('reliability_warning', TYPE_WARNING))}</div>"
        note = (f"<p><small>Research classifier, not a diagnosis. Sequences used: {esc(', '.join(c['channels_used']))}. {c['n_members']} model(s), "
                f"{esc(c['tta'])}, temperature {c['temperature']:.2f}.</small></p>")
        sections.append(("Tumour type (research prediction)", head + table + why + note))
    if rep.get("lesions") or rep.get("characteristics"):
        body = ""
        if rep.get("lesions"):
            body += _tbl([[r["lesion"], r["volume_cm3"], r.get("max_diameter_mm", "-"), r.get("position", "-")] for r in rep["lesions"]],
                         ["Lesion", "Volume cm3", "Longest diameter mm", "Position (relative to brain centre)"])
        if rep.get("characteristics"):
            body += _tbl([[k.replace("_", " "), v] for k, v in rep["characteristics"].items()], ["Characteristic", "Value"])
        sections.append(("Lesions and characteristics", body + "<p><small>Geometric descriptions of the segmentation only.</small></p>"))
    inp = rep["1_input"]
    sections.append(("1-2. Input and modalities", _tbl([["Grid", inp["shape"]], ["Voxel size (mm)", inp["spacing_mm"]], ["Orientation", inp["orientation"]],
                                                       ["Working grid", f"{inp['working_grid']['shape']} RAS 1 mm (resampled: {inp['working_grid']['resampled']})"],
                                                       ["Modalities", ", ".join(rep["2_modalities"]["detected"])]])))
    mod = rep["3_model"]
    sections.append(("3. Model / source", _tbl([[k, v_] for k, v_ in mod.items() if v_ not in (None, {})])))
    seg = rep["4_segmentation"]
    sections.append((f"4. Segmentation ({esc(seg['label'])})",
                     _tbl([[r, d["name"], "yes" if d["present"] else "no", d["n_voxels"]] for r, d in seg["regions"].items()], ["Region", "Definition", "Present", "Voxels"])))
    methods = _tbl([[k, v_] for k, v_ in rep["5_measurements"]["methods"].items()])
    sections.append(("5. Physical measurements", _tbl(rows, ["Measure", "Whole tumour", "Tumour core", "Enhancing"]) + f"<p><small>{esc(rep['5_measurements']['precision_note'])}</small></p>"
                     + (("<h3>How each value is computed</h3>" + methods) if compact else f"<details><summary>How each value is computed</summary>{methods}</details>")))
    rec = rep["6_reconstruction"]
    sections.append(("6. 3D reconstruction", f"<p>{esc(rec['method'])}</p>"
                     + _tbl([[r, d.get("n_vertices"), d.get("n_faces"), d.get("watertight", "-")] for r, d in rec["meshes"].items()], ["Region", "Vertices", "Faces", "Watertight"])))
    vb = f"<p><b>Evidence level:</b> {esc(str(v.get('evidence_level')))}</p>" + "".join(f"<div class='warn'>{esc(c)}</div>" for c in v.get("caveats", []))
    if val_rows:
        vb += _tbl(val_rows, ["Region", "Mean Dice (held-out)", "Median HD95 mm"])
    if v.get("scope"):
        vb += f"<p><small>{esc(v['scope'])}</small></p>"
    sections.append(("7. Model validation evidence", vb))
    q = rep["8_quality_and_uncertainty"]
    qb = "".join(f"<div class='warn'>{esc(w)}</div>" for w in q["warnings"]) or "<p>No warnings.</p>"
    if q.get("prediction_uncertainty"):
        qb += _tbl([[r, d["volume_range_cm3"], d["uncertain_band_pct"], d["mean_prob_in_mask"]] for r, d in q["prediction_uncertainty"].items()],
                   ["Region", "Volume range (cm3) at p>=0.8 / p>=0.2", "% uncertain band", "Mean probability in mask"])
        qb += f"<p><small>{esc(q['uncertainty_note'])}</small></p>"
    sections.append(("8. Quality warnings and uncertainty", qb))
    sections.append(("9. Technical limitations", "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in rep["9_limitations"]) + "</ul>"))
    sections.append(("10. Research interpretation", f"<p>{esc(rep['10_interpretation'])}</p>"))

    title = f"<h1>{esc(rep['title'])}</h1><small>Case {esc(str(rep['case_id']))} - generated {rep['generated_utc']} - {esc(rep['provenance']['result_type'])}</small>"
    disclaimer = f"<p class='disc'>{esc(rep['disclaimer'])}</p>"
    if compact:                                  # in-app viewer: plain headings, theme applied by the viewer's default style sheet
        body = title + disclaimer + "".join(f"<h2>{h}</h2>{b}" for h, b in sections)
        return f"<!doctype html><html><head><meta charset='utf-8'></head><body>{body}</body></html>"

    def kpi(cls, label, region):
        d = m[region]
        val = d.get("volume_cm3", "-") if d.get("present") else "absent"
        return f"<div class='kpi {cls}'><span>{label}</span><b>{esc(str(val))}</b>{'<small>cm&sup3;</small>' if d.get('present') else ''}</div>"

    wt = m["WT"]
    dia = (f"<div class='kpi d'><span>Max 3D diameter (WT)</span><b>{esc(str(wt.get('max_diameter_mm', '-')))}</b><small>mm</small></div>" if wt.get("present")
           else "<div class='kpi d'><span>Max 3D diameter (WT)</span><b>-</b></div>")
    lvl = v.get("evidence_level")
    head = (f"<header class='top'><div>{title}</div><span class='badge {_evidence_class(lvl)}'>Model evidence: {esc(str(lvl))}</span></header>"
            + disclaimer + f"<div class='kpis'>{kpi('wt', 'Whole tumour', 'WT')}{kpi('tc', 'Tumour core', 'TC')}{kpi('et', 'Enhancing', 'ET')}{dia}</div>")
    if rep.get("overview_png_base64"):
        sections.insert(0, ("3D overview", f"<img alt='3D reconstruction of the tumour inside the brain' style='width:100%' src='data:image/png;base64,{rep['overview_png_base64']}'>"))
    cards = "".join(f"<section class='card'><h2>{h}</h2>{b}</section>" for h, b in sections)
    foot = f"<footer>braintumor {__version__} - research software, not a medical device. Print this page to save it as a PDF.</footer>"
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{esc(rep['title'])}</title><style>{_CSS}</style></head><body><div class='page'>{head}{cards}{foot}</div></body></html>")


def measurements_rows(res: AnalysisResult) -> list[dict]:
    """Flat rows (one per region) for CSV export."""
    rows = []
    for r, m in res.measurements.items():
        row = {"case_id": res.case_id, "region": r, "result_type": res.source}
        for k, v in m.items():
            if isinstance(v, (list, tuple)) and v and not isinstance(v[0], (list, tuple)) and len(v) <= 3:
                for i, x in enumerate(v):
                    row[f"{k}_{i}"] = x
            elif not isinstance(v, (list, dict, tuple)):
                row[k] = v
        rows.append(row)
    return rows
