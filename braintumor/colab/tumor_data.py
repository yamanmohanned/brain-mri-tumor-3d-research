"""Acquire the extra tumour-type datasets (meningioma, metastasis, external test set) onto Google Drive.

The image data are NEVER committed to Git: this module records where they come from and re-creates them on demand.

* ``brats2023_men`` / ``brats2023_met`` come from Synapse. The account owner must first request data access and accept the terms on the
  Synapse web page; code cannot and does not do that.
* ``motum`` is an open download (G-Node, CC BY 4.0) and is only ever an EXTERNAL test set: never train, tune or select on it.

Layout: ``<drive_root>/extra_data/<name>/{raw/, extracted/, dataset_manifest.json, patient_split.json}``.
"""
from __future__ import annotations

import os
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional
from xml.etree import ElementTree

from .. import MODALITIES
from . import dataset_prep as D
from . import synapse_data as S
from .paths import atomic_write_json, sha256_file, utc_now

# Archive-name patterns, modelled on the glioma archive name. They have NOT been checked against the live Synapse listing: if none or
# several files match, the downloader stops, lists what it found and asks for an explicit entity id.
SYNAPSE_SOURCES = {
    "brats2023_men": r"(?i)^(?=.*[-_]MEN[-_])(?=.*train)(?!.*([-_]RT[-_]|valid|test|post|mask)).*\.zip$",
    "brats2023_met": r"(?i)^(?=.*[-_]METS?[-_])(?=.*train)(?!.*(valid|test|post|mask)).*\.zip$",
}
HTTP_SOURCES = {
    "motum": {
        "url": "https://doi.gin.g-node.org/10.12751/g-node.tvzqc5/10.12751_g-node.tvzqc5.zip",
        "filename": "10.12751_g-node.tvzqc5.zip",
        "size": 984434960,
        "sha256": "2626862599a3fcfe4ac0cefcea3af5b190625275036cc8eb4c9039cbd54e2d7c",     # of the archive downloaded 2026-12-05
        "license": "CC BY 4.0 (cite DOI 10.12751/g-node.tvzqc5)",
    },
}


def dataset_dir(drive_root: str | Path, name: str) -> Path:
    return Path(drive_root) / "extra_data" / name


def download_http(url: str, dest: str | Path, *, size: int, sha256: Optional[str] = None, retries: int = 5, backoff_s: float = 5.0,
                  log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep) -> Path:
    """Resumable download of one openly accessible file, accepted only if its size (and SHA-256, when pinned) match."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def good(p: Path) -> bool:
        return p.is_file() and p.stat().st_size == size and (sha256 is None or sha256_file(p) == sha256)

    if good(dest):
        log(f"  {dest.name}: already downloaded and verified")
        return dest
    part = dest.with_name(dest.name + ".part")
    last = "incomplete download"
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            log(f"  downloading {dest.name} ({size / 2**20:.0f} MiB, {have / 2**20:.0f} MiB present), attempt {attempt}/{retries}")
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    append = bool(have) and getattr(resp, "status", None) == 206        # a server that ignores Range restarts from zero
                    with open(part, "ab" if append else "wb") as out:
                        shutil.copyfileobj(resp, out, 1 << 22)
            except OSError as exc:
                last = str(exc)[:200]
                log(f"    attempt failed: {last}")
        if part.exists() and part.stat().st_size == size:
            break
        if attempt < retries:
            sleep(min(backoff_s * 2 ** (attempt - 1), 60.0))
    if not good(part):
        got = part.stat().st_size if part.exists() else 0
        if got == size:
            os.replace(part, dest.with_name(dest.name + ".corrupt"))
            raise S.DownloadError(f"{dest.name}: SHA-256 differs from the pinned value - the published file changed; do not use it unchecked")
        raise S.DownloadError(f"{dest.name}: {got} of {size} bytes after {retries} attempts ({last}). Re-run to resume.")
    os.replace(part, dest)
    log(f"  {dest.name}: downloaded and verified")
    return dest


def fetch_open(name: str, drive_root: str | Path, *, log: Callable[[str], None] = print) -> Path:
    """Download an open (no-login) archive. Extraction/label checks of external sets happen at evaluation time."""
    src = HTTP_SOURCES[name]
    path = download_http(src["url"], dataset_dir(drive_root, name) / "raw" / src["filename"], size=src["size"], sha256=src["sha256"], log=log)
    atomic_write_json(path.parent / "download_record.json", {"url": src["url"], "size": src["size"], "sha256": sha256_file(path),
                                                           "license": src["license"], "verified_utc": utc_now()})
    return path


def _xlsx_rows(path: Path) -> list[dict]:
    """First worksheet of a simple .xlsx as ``[{column header: text}]`` (standard library only: openpyxl is not a project dependency)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(ns + "si")]
        sheet = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))[0]
        rows = []
        for row in ElementTree.fromstring(z.read(sheet)).iter(ns + "row"):
            cells = {}
            for c in row.iter(ns + "c"):
                column = re.match(r"[A-Z]+", c.get("r")).group()
                value = c.findtext(ns + "v")
                if c.get("t") == "s" and value is not None:
                    value = shared[int(value)]
                elif c.get("t") == "inlineStr":
                    value = "".join(t.text or "" for t in c.iter(ns + "t"))
                cells[column] = value
            rows.append(cells)
    return [{name: r.get(column) for column, name in rows[0].items()} for r in rows[1:] if r]


def motum_index(extracted: str | Path) -> tuple[dict[str, dict], dict[str, str]]:
    """Index an extracted MOTUM folder -> ``(cases, skipped)``.

    The tumour type comes from ``Participants.xlsx``: ``Origin`` is "/" for the (high-grade) gliomas and the primary organ for metastases.
    MOTUM has TWO separate masks and no necrotic-core label, so it cannot go through the BraTS registry loader: ``enhancing`` and
    ``flair_abnormality`` are each "voxel > 0" (the enhancing mask uses value 2 in most files and 1 in a few). Tumour core is undefined.
    """
    root = Path(extracted)
    cases, skipped = {}, {}
    for row in _xlsx_rows(root / "Participants.xlsx"):
        sid, origin = (row.get("ID") or "").strip(), (row.get("Origin") or "").strip()
        if not sid or not origin:
            raise ValueError(f"Participants.xlsx: row without ID or Origin: {sid!r}")
        images = {m: root / sid / "anat" / f"{sid}_{m}.nii.gz" for m in MODALITIES}
        masks = {"flair_abnormality": root / "derivatives" / sid / "flair_seg_label1.nii.gz",
                 "enhancing": root / "derivatives" / sid / "t1ce_seg_label2.nii.gz"}
        missing = [p.name for p in (*images.values(), *masks.values()) if not p.is_file()]
        if missing:
            skipped[sid] = "missing files: " + ", ".join(missing)
            continue
        cases[sid] = {"id": sid, "type": "glioma" if origin == "/" else "metastasis", "images": images, "masks": masks}
    return cases, skipped


def fetch_synapse(name: str, drive_root: str | Path, backend, *, entity_ids: Optional[list[str]] = None, secrets=(),
                  log: Callable[[str], None] = print) -> list[Path]:
    """Find, download and md5-verify the training archive(s) of ``name``. ``entity_ids`` selects several archives explicitly."""
    raw = dataset_dir(drive_root, name) / "raw"
    dl = S.SynapseDownloader(backend, raw, raw / "download_record.json", log=log, secrets=secrets)
    candidates = dl.discover(S.BRATS2023_PROJECT_ID, SYNAPSE_SOURCES[name])
    for c in candidates:
        log(f"  found {c.id}  {c.name}  ({(c.size or 0) / 2**30:.2f} GiB)")
    if not entity_ids:
        return [dl.ensure(dl.choose(candidates))]
    out = []
    for eid in entity_ids:
        info = backend.file_info(eid)
        out.append(dl.ensure(S.RemoteFile(info.id, info.name, info.size, info.md5)))
    return out


def prepare_pool(name: str, drive_root: str | Path, archives: list[Path], *, local_dir: str | Path, extract_mode: str = "auto",
                 workers: int = 4, log: Callable[[str], None] = print) -> dict:
    """Extract, check every case, and - only if the labels match the declared mapping - save the patient-level split ONCE."""
    base = dataset_dir(drive_root, name)
    spec = D.load_repo_spec(name)
    drive_ex = base / "extracted"
    need = sum(D.zip_uncompressed_bytes(a) for a in archives)
    base.mkdir(parents=True, exist_ok=True)
    target, why = D.choose_extract_dir(extract_mode, drive_ex, Path(local_dir) / name, need, shutil.disk_usage(base).free,
                                       drive_has_extraction=drive_ex.is_dir() and any(drive_ex.iterdir()))
    log(f"  extracting to {target} ({why})")
    for a in archives:
        D.extract_zip(a, target, log=log)
    root, cases, skipped = D.discover(target, spec)
    if not cases:
        raise RuntimeError(f"{name}: no complete cases found under {target} - check the file patterns in configs/datasets.yaml")
    records = D.scan_cases(cases, workers=workers, cache_path=base / "scan_cache.json", log=log)
    summary = D.summarize_scan(records, spec, len(skipped))
    report = {"dataset": name, "data_root": str(root), "n_cases": len(cases), "n_patients": summary["n_patients"], "n_skipped": len(skipped),
              "n_problem_cases": summary["n_problem_cases"], "observed_label_values": summary["observed_label_values"],
              "labels_verified": summary["label_mapping_verified"], "reason": summary["label_mapping_reason"], "split_cases": None}
    atomic_write_json(base / "dataset_manifest.json", {**report, "created_utc": utc_now(), "source": spec.source, "scan": summary,
                                                       "skipped_cases": skipped[:50]})
    if summary["label_mapping_verified"]:
        man, _created = D.load_or_create_split(base / "patient_split.json", records, dataset=name, log=log)
        report["split_cases"] = man["counts"]
    else:
        log(f"  STOP for {name}: labels do not match the declared mapping - no split was created. {summary['label_mapping_reason']}")
    return report
