"""Persistent experiment layout on Google Drive and small atomic-IO helpers.

Everything that matters (dataset, checkpoints, logs, plots, reports) lives under ONE Drive folder so nothing important is ever
stored only in ``/content`` (which Colab wipes when the runtime is recycled). Only re-buildable caches stay on local disk.

    Brain_Tumor_Research/
        dataset/{raw, extracted, processed}, dataset_manifest.json
        experiments/<experiment>/{checkpoints, best_model, logs, tensorboard, predictions, evaluation, visualizations, configurations}
        reports/
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/Brain_Tumor_Research"
EXPERIMENT_SUBDIRS = ("checkpoints", "best_model", "logs", "tensorboard", "predictions", "evaluation", "visualizations", "configurations")
DATASET_SUBDIRS = ("raw", "extracted", "processed")


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _tmp_name(path: Path) -> Path:
    # unique per call so two writers (or a crashed earlier writer) can never share a temp file
    return path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to a temp file in the same directory, fsync it, then rename it over ``path`` (atomic on POSIX filesystems)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj, indent: int = 1) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=indent, default=str))


def read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


@dataclass(frozen=True)
class ExperimentPaths:
    """All persistent locations for one experiment. ``root`` is the Drive folder ``.../Brain_Tumor_Research``."""

    root: Path
    experiment: str = "SegResNet_BraTS2023"

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))

    # ---- dataset
    @property
    def dataset(self) -> Path: return self.root / "dataset"
    @property
    def raw(self) -> Path: return self.dataset / "raw"
    @property
    def extracted(self) -> Path: return self.dataset / "extracted"
    @property
    def processed(self) -> Path: return self.dataset / "processed"
    @property
    def dataset_manifest(self) -> Path: return self.dataset / "dataset_manifest.json"
    @property
    def download_record(self) -> Path: return self.raw / "download_record.json"

    # ---- experiment
    @property
    def exp(self) -> Path: return self.root / "experiments" / self.experiment
    @property
    def checkpoints(self) -> Path: return self.exp / "checkpoints"
    @property
    def best_model(self) -> Path: return self.exp / "best_model"
    @property
    def logs(self) -> Path: return self.exp / "logs"
    @property
    def tensorboard(self) -> Path: return self.exp / "tensorboard"
    @property
    def predictions(self) -> Path: return self.exp / "predictions"
    @property
    def evaluation(self) -> Path: return self.exp / "evaluation"
    @property
    def visualizations(self) -> Path: return self.exp / "visualizations"
    @property
    def configurations(self) -> Path: return self.exp / "configurations"
    @property
    def reports(self) -> Path: return self.root / "reports"

    # ---- well-known files
    @property
    def latest_checkpoint(self) -> Path: return self.checkpoints / "latest_checkpoint.pth"
    @property
    def best_checkpoint(self) -> Path: return self.best_model / "best_seg_resnet.pth"
    @property
    def history_csv(self) -> Path: return self.logs / "training_history.csv"
    @property
    def training_log(self) -> Path: return self.logs / "training.log"
    @property
    def status_json(self) -> Path: return self.logs / "status.json"
    @property
    def preflight_record(self) -> Path: return self.configurations / "preflight_passed.json"
    @property
    def split_manifest(self) -> Path: return self.processed / "patient_split.json"

    def with_experiment(self, name: str) -> "ExperimentPaths":
        return ExperimentPaths(self.root, name)

    def create(self) -> "ExperimentPaths":
        for d in (*(self.dataset / s for s in DATASET_SUBDIRS), *(self.exp / s for s in EXPERIMENT_SUBDIRS), self.reports):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def check_writable(self) -> list[str]:
        """Write, read back and delete a probe file in every directory. Returns a list of problems (empty = all good)."""
        problems = []
        for d in (*(self.dataset / s for s in DATASET_SUBDIRS), *(self.exp / s for s in EXPERIMENT_SUBDIRS), self.reports):
            probe = d / f".write_probe_{uuid.uuid4().hex[:6]}"
            try:
                probe.write_text("ok")
                if probe.read_text() != "ok":
                    problems.append(f"{d}: read-back mismatch")
            except OSError as exc:
                problems.append(f"{d}: {exc}")
            finally:
                probe.unlink(missing_ok=True)
        return problems

    def tree(self, max_depth: int = 4, show_files: bool = True, max_entries: int = 60) -> str:
        """Human-readable listing (sizes in MB) of the experiment area, for the final verification cell."""
        lines = []

        def walk(p: Path, depth: int, prefix: str):
            if depth > max_depth:
                return
            try:
                kids = sorted(p.iterdir(), key=lambda q: (q.is_file(), q.name))
            except OSError:
                return
            kids = [k for k in kids if not k.name.startswith(".")]
            for i, k in enumerate(kids[:max_entries]):
                last = i == len(kids[:max_entries]) - 1 and len(kids) <= max_entries
                if k.is_dir():
                    n = sum(1 for _ in k.rglob("*") if _.is_file()) if depth >= max_depth else None
                    lines.append(f"{prefix}{'└── ' if last else '├── '}{k.name}/" + (f"  ({n} files)" if n is not None else ""))
                    walk(k, depth + 1, prefix + ("    " if last else "│   "))
                elif show_files:
                    lines.append(f"{prefix}{'└── ' if last else '├── '}{k.name}  [{k.stat().st_size / 2**20:.2f} MB]")
            if len(kids) > max_entries:
                lines.append(f"{prefix}└── ... {len(kids) - max_entries} more")

        lines.append(f"{self.root}/")
        walk(self.root, 1, "")
        return "\n".join(lines)
