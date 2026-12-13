"""Atomic, verified checkpoints for interruptible Colab runs.

Guarantees (each tested in tests/test_colab_support.py):

* A checkpoint is first written to a temp file in the SAME directory, fsync'ed, read back and validated (format, required keys, epoch, finite
  weights). Only then is it renamed over the target. A crash at any moment leaves either the old file or the new file, never a half-written one.
* Before the rename the previous ``latest_checkpoint.pth`` is kept as ``latest_checkpoint.prev.pth`` (one generation of fall-back).
* Nothing is reported as saved before the verification passed; NaN/Inf weights are refused so a diverged model can never overwrite a good checkpoint.
* ``checkpoint_epoch_NNN.pth`` periodic copies are hash-verified against the file they were copied from.
* Training state is stored with plain Python types and tensors only, so it loads with ``torch.load(weights_only=True)`` (no pickle code execution).
* ``find_resume`` returns the newest checkpoint that actually loads and validates.
"""
from __future__ import annotations

import datetime as _dt
import os
import random
import re
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .paths import ExperimentPaths, _tmp_name, atomic_write_json, read_json, sha256_file, utc_now

FORMAT = "braintumor_colab_v1"
REQUIRED_KEYS = ("format", "epoch", "model", "optimizer", "scheduler", "scaler", "best_val_dice", "best_epoch", "bad_checks", "history", "rng", "config")
PERIODIC_RX = re.compile(r"^checkpoint_epoch_(\d+)\.pth$")


class CheckpointError(RuntimeError):
    pass


class NonFiniteStateError(CheckpointError):
    pass


# ----------------------------------------------------------------------------------------------- RNG

def capture_rng() -> dict:
    """Random-number-generator states as plain lists/tensors (python, numpy, torch CPU, torch CUDA)."""
    py = random.getstate()
    npst = np.random.get_state()
    out = {"python": [py[0], list(py[1]), py[2]],
           "numpy": [npst[0], npst[1].tolist(), int(npst[2]), int(npst[3]), float(npst[4])],
           "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = list(torch.cuda.get_rng_state_all())
    return out


def restore_rng(state: dict) -> None:
    p, n = state["python"], state["numpy"]
    random.setstate((p[0], tuple(p[1]), p[2]))
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        except Exception:        # a different number of GPUs after a runtime change: harmless
            pass


# ----------------------------------------------------------------------------------------------- verification

def assert_finite(state_dict: dict, what: str = "model") -> None:
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all()):
            raise NonFiniteStateError(f"{what}: '{k}' contains NaN/Inf - refusing to write this state")


def verify_checkpoint(path: str | Path, expect_epoch: int | None = None) -> dict:
    """Load with ``weights_only=True`` and validate. Returns the loaded dict; raises ``CheckpointError`` otherwise."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise CheckpointError(f"{p.name}: missing or empty")
    try:
        ck = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"{p.name}: cannot be loaded ({type(exc).__name__}: {str(exc)[:120]})") from None
    if not isinstance(ck, dict) or ck.get("format") != FORMAT:
        raise CheckpointError(f"{p.name}: not a {FORMAT} checkpoint")
    missing = [k for k in REQUIRED_KEYS if k not in ck]
    if missing:
        raise CheckpointError(f"{p.name}: missing keys {missing}")
    if not isinstance(ck["epoch"], int) or ck["epoch"] < 0:
        raise CheckpointError(f"{p.name}: invalid epoch {ck['epoch']!r}")
    if expect_epoch is not None and ck["epoch"] != expect_epoch:
        raise CheckpointError(f"{p.name}: epoch {ck['epoch']} != expected {expect_epoch}")
    try:
        assert_finite(ck["model"], p.name)
    except NonFiniteStateError as exc:
        raise CheckpointError(str(exc)) from None
    return ck


def _fsync(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


# ----------------------------------------------------------------------------------------------- manager

class CheckpointManager:
    def __init__(self, paths: ExperimentPaths, log: Callable[[str], None] = print):
        self.paths, self.log = paths, log
        self.dir = paths.checkpoints
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "checkpoint_index.json"

    # ---- index (what exists, with hashes: "where are my checkpoints?" has a one-file answer)
    def _index(self) -> dict:
        return read_json(self.index_path, {"entries": {}}) or {"entries": {}}

    def _record(self, name: str, kind: str, epoch: int, sha: str, size: int) -> None:
        idx = self._index()
        idx.setdefault("entries", {})[name] = {"kind": kind, "epoch": epoch, "sha256": sha, "size_bytes": size, "saved_utc": utc_now()}
        idx["directory"] = str(self.dir)
        atomic_write_json(self.index_path, idx)

    @property
    def prev_path(self) -> Path:
        return self.dir / "latest_checkpoint.prev.pth"

    def periodic_paths(self) -> list[tuple[int, Path]]:
        out = []
        for p in self.dir.glob("checkpoint_epoch_*.pth"):
            m = PERIODIC_RX.match(p.name)
            if m:
                out.append((int(m.group(1)), p))
        return sorted(out, reverse=True)

    # ---- latest
    def save_latest(self, state: dict) -> dict:
        """Write + verify + rotate. ``state`` must be a complete training state (see ``REQUIRED_KEYS``)."""
        state = {**state, "format": FORMAT, "saved_utc": utc_now()}
        assert_finite(state["model"], "model")
        final = self.paths.latest_checkpoint
        tmp = _tmp_name(final)
        try:
            torch.save(state, tmp)
            _fsync(tmp)
            verify_checkpoint(tmp, expect_epoch=state["epoch"])          # read back BEFORE touching the good file
            size = tmp.stat().st_size
            prev_entry = self._index().get("entries", {}).get(final.name)
            if final.exists():
                if prev_entry is None or prev_entry.get("size_bytes") == final.stat().st_size:
                    os.replace(final, self.prev_path)                      # keep one generation (only if the old file looks intact)
                else:
                    self.log(f"  warning: existing {final.name} does not match its recorded size; not using it as the fall-back copy")
            os.replace(tmp, final)
        finally:
            tmp.unlink(missing_ok=True)
        if final.stat().st_size != size:
            raise CheckpointError(f"{final.name}: size changed after rename ({final.stat().st_size} != {size})")
        sha = sha256_file(final)
        self._record(final.name, "latest", state["epoch"], sha, size)
        return {"path": str(final), "epoch": state["epoch"], "sha256": sha, "size_bytes": size}

    # ---- periodic copy
    def save_periodic(self, epoch: int) -> dict:
        src = self.paths.latest_checkpoint
        dst = self.dir / f"checkpoint_epoch_{epoch:03d}.pth"
        verify_checkpoint(src, expect_epoch=epoch)
        tmp = _tmp_name(dst)
        try:
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                while block := fi.read(1 << 22):
                    fo.write(block)
                fo.flush()
                os.fsync(fo.fileno())
            if sha256_file(tmp) != sha256_file(src):
                raise CheckpointError(f"{dst.name}: copy does not match its source")
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        sha = sha256_file(dst)
        self._record(dst.name, "periodic", epoch, sha, dst.stat().st_size)
        return {"path": str(dst), "epoch": epoch, "sha256": sha, "size_bytes": dst.stat().st_size}

    # ---- best (inference format; also what the GUI / braintumor.evaluate load)
    def save_best(self, model: torch.nn.Module, arch: str, meta: dict, card: dict | None = None, keep_versions: bool = True) -> dict:
        from ..model import load_checkpoint, save_checkpoint, update_card
        assert_finite(model.state_dict(), "best model")
        path = self.paths.best_checkpoint
        save_checkpoint(path, model, arch, meta)
        if keep_versions:
            save_checkpoint(self.paths.best_model / "versions" / f"best_epoch_{int(meta['epoch']):03d}.pth", model, arch, meta)
        _, info = load_checkpoint(path, arch)                                # strict load into a fresh network proves it is usable
        fields = {"epoch": meta.get("epoch"), **(card or {}), "checkpoint_sha256": info["sha256"], "verified_utc": utc_now()}
        update_card(path, **fields)
        return {"path": str(path), "sha256": info["sha256"], "epoch": meta.get("epoch")}

    # ---- resume
    def find_resume(self) -> tuple[Path, dict] | None:
        """Newest checkpoint that loads and validates (latest -> previous -> periodic, newest first). ``None`` if there is nothing to resume."""
        cands = [self.paths.latest_checkpoint, self.prev_path, *[p for _, p in self.periodic_paths()]]
        seen = 0
        for c in cands:
            if not c.is_file():
                continue
            seen += 1
            try:
                ck = verify_checkpoint(c)
            except CheckpointError as exc:
                self.log(f"  skipping unusable checkpoint: {exc}")
                continue
            if seen > 1 or c != self.paths.latest_checkpoint:
                self.log(f"  note: resuming from {c.name} (epoch {ck['epoch']}) because newer checkpoints were missing or unreadable")
            return c, ck
        return None

    def listing(self) -> list[dict]:
        rows = []
        for p in sorted(self.dir.glob("*.pth")):
            mtime = _dt.datetime.fromtimestamp(p.stat().st_mtime, _dt.timezone.utc).isoformat(timespec="seconds")
            rows.append({"file": p.name, "size_mb": round(p.stat().st_size / 2**20, 1), "modified_utc": mtime})
        return rows
