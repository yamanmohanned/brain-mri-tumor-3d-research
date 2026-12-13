"""Training / validation engine for the Colab run.

It re-uses the research code unchanged (``build_model``, ``CombinedLoss`` [Dice + BCE], ``build_transforms``, ``batch_dice``, ``adapt_batch``)
and keeps the recipe of ``braintumor.train.run`` line for line where it matters:

* AdamW(lr, weight_decay), linear warm-up -> cosine scheduler stepped once per epoch, AMP (float16 + GradScaler), gradient accumulation that
  preserves the effective batch, per-epoch seeded shuffling / augmentation, sliding-window validation with the BraTS empty-region Dice convention.

What it adds for a long, interruptible, Drive-backed run: validation loss + precision/recall, per-epoch CSV / TensorBoard / log file, GPU-memory
and timing tracking, atomic verified checkpoints every epoch (``checkpointing.py``) with automatic resume (model, optimiser, scheduler, scaler,
history, best score, early-stopping counter and RNG states), a wall-clock budget, and a preflight smoke test (``run_preflight``).
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import logging
import math
import shutil
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import REGIONS, __version__
from ..inference import pick_device
from ..model import build_model
from ..train import CombinedLoss, TrainConfig, adapt_batch, batch_dice
from .checkpointing import CheckpointError, CheckpointManager, capture_rng, restore_rng
from .hardware import gpu_memory_snapshot, set_runtime_flags
from .paths import ExperimentPaths, atomic_write_json, atomic_write_text, read_json, utc_now

HISTORY_COLUMNS = (
    "epoch", "train_loss", "val_loss", "val_dice_mean", *[f"val_dice_{r}" for r in REGIONS], *[f"val_precision_{r}" for r in REGIONS],
    *[f"val_recall_{r}" for r in REGIONS], "lr", "epoch_seconds", "train_seconds", "val_seconds", "gpu_peak_alloc_gb", "gpu_peak_reserved_gb", "gpu_free_gb_end",
    "best_val_dice_so_far", "is_best", "cumulative_train_seconds", "skipped_batches", "micro_batch", "accum_steps", "utc")
BOOKKEEPING_KEYS = ("foreground_start_coord", "foreground_end_coord")
# settings that must not change between sessions of ONE run (otherwise the resumed run is a different experiment)
RESUME_LOCKED = ("arch", "epochs", "warmup_epochs", "lr", "weight_decay", "roi", "loss", "flip_axes", "seed", "amp", "amp_dtype", "sw_overlap", "effective_batch", "manifest_sha256")


@dataclass
class ColabTrainConfig(TrainConfig):
    """``TrainConfig`` (repo defaults: SegResNet, AdamW 1e-4, wd 1e-5, warm-up 3 + cosine, 128^3, batch 2, Dice+BCE, AMP) plus Colab options."""
    experiment: str = "SegResNet_BraTS2023"
    epochs: int = 150
    patience: int = 0                    # 0 = early stopping OFF so the planned epochs run (repo default was 12 validation checks)
    checkpoint_every: int = 10           # periodic full checkpoints; latest_checkpoint.pth is written EVERY epoch regardless
    tensorboard: bool = True
    amp_dtype: str = "float16"           # float16 (+GradScaler, as in the repo) | bfloat16 (Ampere+, no scaler)
    grad_clip: float = 0.0               # 0 = off (the repo recipe has no clipping)
    cache_mode: str = "persistent"       # persistent (MONAI disk cache, local) | ram (CacheDataset, uses cache_rate) | none
    cache_rate: float = 1.0
    cache_val: bool = True
    pin_memory: bool = True
    persistent_workers: bool = False     # True saves worker start-up per epoch but loses per-epoch augmentation reseeding after a resume
    prefetch_factor: int = 2
    sw_batch_size: int = 2
    cudnn_benchmark: bool = True
    allow_tf32: bool = True
    allow_config_change_on_resume: bool = False
    save_best_versions: bool = True

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.accum_steps


def cfg_to_dict(cfg: TrainConfig) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()}


def core_config_hash(cfg: TrainConfig) -> str:
    """Hash of the settings that decide whether a preflight result still applies (memory / speed relevant ones; NOT the epoch count)."""
    keys = ("arch", "roi", "batch_size", "accum_steps", "loss", "amp", "amp_dtype", "num_workers", "cache_mode", "cache_val", "sw_batch_size", "sw_overlap")
    d = {k: (list(getattr(cfg, k)) if isinstance(getattr(cfg, k), tuple) else getattr(cfg, k)) for k in keys}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _fmt_hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def _prec_rec(pred: torch.Tensor, gt: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-region precision and recall of bool (3,X,Y,Z) masks; NaN where the quantity is undefined (nothing predicted / nothing in the ground truth)."""
    p, g = pred.flatten(1).float(), gt.flatten(1).float()
    tp, fp, fn = (p * g).sum(1), (p * (1 - g)).sum(1), ((1 - p) * g).sum(1)
    nan = torch.full_like(tp, float("nan"))
    return torch.where(tp + fp > 0, tp / (tp + fp).clamp_min(1), nan).cpu().numpy(), torch.where(tp + fn > 0, tp / (tp + fn).clamp_min(1), nan).cpu().numpy()


def make_logger(paths: ExperimentPaths, name: str = "braintumor.colab.train") -> logging.Logger:
    paths.logs.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name + "." + paths.experiment)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    for h in list(lg.handlers):
        lg.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(paths.training_log, mode="a", encoding="utf-8")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


class Trainer:
    def __init__(self, cfg: ColabTrainConfig, paths: ExperimentPaths, train_items: list[dict], val_items: list[dict], manifest_sha256: str,
                 dataset_name: str = "brats2023_gli", cache_root: str | Path = "/content/monai_cache", code_commit: str | None = None):
        self.cfg = dataclasses.replace(cfg)                      # never mutate the caller's config (adapt_batch edits batch/accum)
        self.effective_batch_requested = cfg.batch_size * cfg.accum_steps
        self.paths, self.train_items, self.val_items = paths.create(), train_items, val_items
        self.manifest_sha256, self.dataset_name, self.cache_root = manifest_sha256, dataset_name, Path(cache_root)
        self.code_commit = code_commit                           # git commit of the repository this session runs (recorded in every checkpoint and session record)
        self.log = make_logger(paths)
        self.resumed_from: int | None = None
        self.history: list[dict] = []
        self.best, self.best_epoch, self.bad_checks, self.cum_seconds = -1.0, 0, 0, 0.0
        self.built = False
        self._loader = None
        self._gen = None
        self.writer = None

    # ------------------------------------------------------------------------------------------ build
    def _seed_all(self) -> None:
        import random
        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.cfg.seed)
        if self.cfg.deterministic:
            from monai.utils import set_determinism
            set_determinism(self.cfg.seed)

    def build(self) -> None:
        if self.built:
            return
        cfg = self.cfg
        self.device = pick_device(cfg.device)
        if self.device.type != "cuda" and not cfg.allow_cpu:
            raise RuntimeError("No CUDA GPU: refusing to train on CPU (Runtime > Change runtime type > GPU). allow_cpu=True is for smoke tests only.")
        set_runtime_flags(cfg.cudnn_benchmark, cfg.allow_tf32)
        self.hw = adapt_batch(cfg, self.device)
        self._seed_all()
        from monai.data import CacheDataset, DataLoader, Dataset, PersistentDataset
        from monai.transforms import Compose, DeleteItemsd
        from ..data import build_transforms
        # CropForegroundd adds two bookkeeping keys that nothing uses. MONAI's disk cache returns them as Tensors but a freshly computed item
        # carries ndarrays, and PyTorch cannot collate the two types in one batch (a run resumed while the cache is half built would crash).
        drop = DeleteItemsd(keys=list(BOOKKEEPING_KEYS))
        tr_t = Compose([*build_transforms(True, cfg.roi, cfg.flip_axes).transforms, drop])
        va_t = Compose([*build_transforms(False).transforms, drop])
        cache = Path(cfg.cache_dir) if cfg.cache_dir else self.cache_root / cfg.experiment
        if cfg.cache_mode == "persistent":
            self.train_ds = PersistentDataset(self.train_items, tr_t, cache_dir=cache / "train")
            self.val_ds = PersistentDataset(self.val_items, va_t, cache_dir=cache / "val") if cfg.cache_val else Dataset(self.val_items, va_t)
        elif cfg.cache_mode == "ram":
            self.train_ds = CacheDataset(self.train_items, tr_t, cache_rate=cfg.cache_rate, num_workers=max(cfg.num_workers, 1))
            self.val_ds = Dataset(self.val_items, va_t)
        elif cfg.cache_mode == "none":
            self.train_ds, self.val_ds = Dataset(self.train_items, tr_t), Dataset(self.val_items, va_t)
        else:
            raise ValueError("cache_mode must be 'persistent', 'ram' or 'none'")
        self._DataLoader = DataLoader
        pin = cfg.pin_memory and self.device.type == "cuda"
        self.val_loader = DataLoader(self.val_ds, batch_size=1, shuffle=False, num_workers=min(cfg.num_workers, 2), pin_memory=pin)
        self.model = build_model(cfg.arch).to(self.device)
        self.loss_fn = CombinedLoss(cfg.loss).to(self.device)
        # identical to braintumor.train.run (AdamW + linear warm-up -> cosine, stepped per epoch)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        warm = max(cfg.warmup_epochs, 0)
        self.sched = torch.optim.lr_scheduler.SequentialLR(
            self.opt, [torch.optim.lr_scheduler.LinearLR(self.opt, 0.1, 1.0, total_iters=max(warm, 1)),
                       torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, max(cfg.epochs - warm, 1), 1e-6)], [warm])
        self.use_amp = bool(cfg.amp and self.device.type == "cuda")
        self.amp_dtype = torch.float16 if cfg.amp_dtype == "float16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.ckpt = CheckpointManager(self.paths, log=self.log.info)
        self.built = True

    # ------------------------------------------------------------------------------------------ data
    def _train_loader(self, epoch: int):
        cfg = self.cfg
        if hasattr(self.train_ds, "set_random_state"):
            self.train_ds.set_random_state(cfg.seed + epoch)
        if self._loader is not None and cfg.persistent_workers:
            self._gen.manual_seed(cfg.seed + epoch)
            return self._loader
        self._gen = torch.Generator().manual_seed(cfg.seed + epoch)
        kw = dict(batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, generator=self._gen, drop_last=False,
                  pin_memory=cfg.pin_memory and self.device.type == "cuda")
        if cfg.num_workers > 0:
            kw.update(persistent_workers=cfg.persistent_workers, prefetch_factor=cfg.prefetch_factor)
        loader = self._DataLoader(self.train_ds, **kw)
        if cfg.persistent_workers:
            self._loader = loader
        return loader

    # ------------------------------------------------------------------------------------------ state / resume
    def _state(self, epoch: int) -> dict:
        return {"epoch": epoch, "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()}, "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(), "scaler": self.scaler.state_dict(), "best_val_dice": self.best, "best_epoch": self.best_epoch,
                "bad_checks": self.bad_checks, "history": self.history, "rng": capture_rng(), "config": {**cfg_to_dict(self.cfg), "effective_batch": self.effective_batch_requested,
                "manifest_sha256": self.manifest_sha256}, "train_seconds_total": self.cum_seconds, "braintumor": str(__version__), "torch": str(torch.__version__),
                "code_commit": str(self.code_commit or "")}

    def _check_compat(self, ck: dict) -> None:
        saved = ck["config"]
        now = {**cfg_to_dict(self.cfg), "effective_batch": self.effective_batch_requested, "manifest_sha256": self.manifest_sha256}
        diffs = {k: (saved.get(k), now.get(k)) for k in RESUME_LOCKED if saved.get(k) != now.get(k)}
        if not diffs:
            return
        msg = "; ".join(f"{k}: saved={a!r} now={b!r}" for k, (a, b) in diffs.items())
        if not self.cfg.allow_config_change_on_resume:
            raise CheckpointError(f"the configuration differs from the checkpoint's ({msg}). Resuming would silently turn this into a different experiment. "
                                  "Restore the original settings, or set ALLOW_CONFIG_CHANGE_ON_RESUME = True if you really mean it (it will be logged).")
        self.log.warning("RESUMING WITH CHANGED SETTINGS (explicitly allowed): %s", msg)

    def restore(self) -> int:
        """Load the newest valid checkpoint (if any) and return the NEXT epoch to run (1 for a fresh run)."""
        found = self.ckpt.find_resume()
        if not found:
            self._seed_all()                     # earlier cells (shape checks, dry runs) may have consumed random numbers: a fresh run starts from the seed
            return 1
        path, ck = found
        self._check_compat(ck)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        if self.scaler.is_enabled():
            self.scaler.load_state_dict(ck["scaler"])
        self.history, self.best, self.best_epoch, self.bad_checks = ck["history"], ck["best_val_dice"], ck["best_epoch"], ck["bad_checks"]
        self.cum_seconds = float(ck.get("train_seconds_total", 0.0))
        restore_rng(ck["rng"])
        self.resumed_from = int(ck["epoch"])
        prev_commit = str(ck.get("code_commit") or "")
        if prev_commit and self.code_commit and prev_commit != self.code_commit:
            self.log.warning("CODE VERSION CHANGED since this checkpoint was written: %s -> %s. A scientifically continuous run needs identical training code "
                             "(trainer.py, checkpointing.py, data.py, train.py, model.py). Check the commit diff on GitHub before trusting results; the change is recorded in logs/sessions.jsonl.",
                             prev_commit[:10], self.code_commit[:10])
        if self.paths.history_csv.exists():                              # never lose the existing history file
            bk = self.paths.logs / "history_backups"
            bk.mkdir(exist_ok=True)
            shutil.copy2(self.paths.history_csv, bk / f"training_history_before_resume_at_epoch{ck['epoch']:03d}_{utc_now().replace(':', '')}.csv")
        self.log.info("RESUMED from %s: last completed epoch %d, best val Dice %.4f (epoch %d), %s of training so far", path.name, ck["epoch"], self.best,
                      self.best_epoch, _fmt_hms(self.cum_seconds))
        return int(ck["epoch"]) + 1

    # ------------------------------------------------------------------------------------------ epochs
    def train_one_epoch(self, epoch: int, max_batches: int | None = None) -> dict:
        from tqdm.auto import tqdm
        cfg, dev = self.cfg, self.device
        self.model.train()
        loader = self._train_loader(epoch)
        n_batches = min(len(loader), max_batches) if max_batches else len(loader)
        run_loss, n, skipped, bad_in_row = 0.0, 0, 0, 0
        self.opt.zero_grad(set_to_none=True)
        bar = tqdm(loader, total=n_batches, desc=f"epoch {epoch}/{cfg.epochs} train", leave=False, dynamic_ncols=True, mininterval=3.0)
        for i, b in enumerate(bar, 1):
            if i > n_batches:
                break
            x, y = b["image"].to(dev, non_blocking=True), b["label"].to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                loss = self.loss_fn(self.model(x), y)
            if not bool(torch.isfinite(loss)):
                skipped += 1
                bad_in_row += 1
                self.opt.zero_grad(set_to_none=True)
                self.log.warning("epoch %d step %d: non-finite loss - batch skipped", epoch, i)
                if bad_in_row >= 5:
                    raise FloatingPointError("5 consecutive non-finite losses: training has diverged (lower the learning rate or check the data)")
                continue
            bad_in_row = 0
            self.scaler.scale(loss / cfg.accum_steps).backward()
            if i % cfg.accum_steps == 0 or i == n_batches:
                if cfg.grad_clip > 0:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
            run_loss += float(loss.item())
            n += 1
            if i % 10 == 0:
                bar.set_postfix(loss=f"{run_loss / max(n, 1):.4f}")
        bar.close()
        if n == 0:
            raise RuntimeError("every batch of the epoch had a non-finite loss")
        return {"train_loss": run_loss / n, "skipped_batches": skipped}

    @torch.inference_mode()
    def validate(self, max_patients: int | None = None) -> dict:
        from monai.inferers import sliding_window_inference
        from tqdm.auto import tqdm
        cfg, dev = self.cfg, self.device
        self.model.eval()
        dice, prec, rec, losses = [], [], [], []
        for k, vb in enumerate(tqdm(self.val_loader, desc="validation", leave=False, dynamic_ncols=True, mininterval=3.0)):
            if max_patients and k >= max_patients:
                break
            vx, vy = vb["image"].to(dev), vb["label"].to(dev)
            with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logit = sliding_window_inference(vx, roi_size=cfg.roi, sw_batch_size=cfg.sw_batch_size, predictor=self.model, overlap=cfg.sw_overlap)
            logit = logit.float()
            losses.append(float(self.loss_fn(logit, vy)))
            pred, gt = torch.sigmoid(logit)[0] >= 0.5, vy[0] > 0.5
            dice.append(batch_dice(pred, gt).cpu().numpy())
            p, r = _prec_rec(pred, gt)
            prec.append(p)
            rec.append(r)
        d = np.mean(dice, 0)
        with warnings.catch_warnings():                                   # a metric undefined for EVERY patient (e.g. nothing predicted yet) stays NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            pm, rm = np.nanmean(np.stack(prec), 0), np.nanmean(np.stack(rec), 0)
        return {"val_loss": float(np.mean(losses)), "val_dice_mean": float(d.mean()), "n": len(dice),
                **{f"val_dice_{r}": float(d[i]) for i, r in enumerate(REGIONS)}, **{f"val_precision_{r}": float(pm[i]) for i, r in enumerate(REGIONS)},
                **{f"val_recall_{r}": float(rm[i]) for i, r in enumerate(REGIONS)}}

    # ------------------------------------------------------------------------------------------ outputs
    def _write_csv(self) -> None:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in self.history:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in HISTORY_COLUMNS})
        atomic_write_text(self.paths.history_csv, buf.getvalue())

    def _tb(self, row: dict) -> None:
        if self.writer is None:
            return
        ep = row["epoch"]
        self.writer.add_scalar("loss/train", row["train_loss"], ep)
        self.writer.add_scalar("lr", row["lr"], ep)
        self.writer.add_scalar("time/epoch_seconds", row["epoch_seconds"], ep)
        if row.get("gpu_peak_alloc_gb") is not None:
            self.writer.add_scalar("gpu/peak_allocated_gb", row["gpu_peak_alloc_gb"], ep)
        if row.get("val_loss") is not None:
            self.writer.add_scalar("loss/val", row["val_loss"], ep)
            self.writer.add_scalar("dice/val_mean", row["val_dice_mean"], ep)
            for r in REGIONS:
                self.writer.add_scalar(f"dice/val_{r}", row[f"val_dice_{r}"], ep)
        self.writer.flush()

    def dry_run(self, n_batches: int = 2, n_val: int = 1) -> dict:
        """Run REAL training steps and a REAL validation on the actual data, then restore model / optimiser / scheduler / scaler / RNG exactly,
        so a check before training cannot change the experiment."""
        import copy
        self.build()
        snap = (copy.deepcopy(self.model.state_dict()), copy.deepcopy(self.opt.state_dict()), copy.deepcopy(self.sched.state_dict()),
                copy.deepcopy(self.scaler.state_dict()), capture_rng())
        t0 = time.time()
        try:
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            tr = self.train_one_epoch(1, max_batches=n_batches)
            t_train = time.time() - t0
            tv = time.time()
            vs = self.validate(max_patients=n_val)
            mem = gpu_memory_snapshot(self.device) if self.device.type == "cuda" else {}
            return {"train_loss": tr["train_loss"], "skipped_batches": tr["skipped_batches"], "seconds_per_train_batch": round(t_train / max(n_batches, 1), 2),
                    "val_seconds_per_patient": round((time.time() - tv) / max(n_val, 1), 2), "val": {k: v for k, v in vs.items() if k in ("val_loss", "val_dice_mean", "val_dice_TC", "val_dice_WT", "val_dice_ET")},
                    "peak_gpu_gb": mem.get("peak_allocated_gb"), "gpu_free_gb": mem.get("free_gb"), "gpu_total_gb": mem.get("total_gb")}
        finally:
            self.model.load_state_dict(snap[0])
            self.opt.load_state_dict(snap[1])
            self.sched.load_state_dict(snap[2])
            if self.scaler.is_enabled():
                self.scaler.load_state_dict(snap[3])
            self.opt.zero_grad(set_to_none=True)
            restore_rng(snap[4])

    def _status(self, state: str, **extra) -> dict:
        last = self.history[-1]["epoch"] if self.history else 0
        st = {"state": state, "experiment": self.cfg.experiment, "last_completed_epoch": last, "planned_epochs": self.cfg.epochs, "best_val_dice": None if self.best < 0 else self.best,
              "best_epoch": self.best_epoch or None, "cumulative_train_seconds": round(self.cum_seconds, 1), "updated_utc": utc_now(), "resumed_from": self.resumed_from,
              "latest_checkpoint": str(self.paths.latest_checkpoint), "best_checkpoint": str(self.paths.best_checkpoint) if self.paths.best_checkpoint.exists() else None, **extra}
        atomic_write_json(self.paths.status_json, st)
        return st

    # ------------------------------------------------------------------------------------------ main loop
    def fit(self, stop_after_epoch: int | None = None) -> dict:
        """Run (or resume) training. ``stop_after_epoch`` ends the call cleanly after that epoch (used by the preflight to simulate an interruption)."""
        cfg = self.cfg
        self.build()
        start = self.restore()
        atomic_write_json(self.paths.configurations / "config_resolved.json", {**cfg_to_dict(cfg), "effective_batch": self.effective_batch_requested,
                          "manifest_sha256": self.manifest_sha256, "hardware": self.hw, "utc": utc_now(), "braintumor": __version__, "dataset": self.dataset_name, "code_commit": self.code_commit,
                          "n_train": len(self.train_items), "n_val": len(self.val_items)})
        self._record_session(start)
        self.log.info("=" * 100)
        self.log.info("session start | experiment %s | device %s | %s | train %d / val %d patients | epochs %d (start at %d) | micro-batch %d x accum %d = effective %d",
                      cfg.experiment, self.device, self.hw.get("gpu", "cpu"), len(self.train_items), len(self.val_items), cfg.epochs, start, cfg.batch_size,
                      cfg.accum_steps, self.effective_batch_requested)
        if start > cfg.epochs:
            self.log.info("this run is already complete (%d/%d epochs). Nothing to do.", start - 1, cfg.epochs)
            return self._status("completed")
        if cfg.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.paths.tensorboard), purge_step=start if start > 1 else None)
            except Exception as exc:                                     # tensorboard missing: not fatal
                self.log.warning("TensorBoard disabled (%s)", type(exc).__name__)
        t_session = time.time()
        budget = cfg.max_hours * 3600 if cfg.max_hours else None
        state, epoch = "running", start - 1
        self._status("running")
        try:
            for epoch in range(start, cfg.epochs + 1):
                row = self._run_epoch(epoch, t_session)
                if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < cfg.epochs:
                    state = "paused_by_caller"
                    break
                if cfg.patience > 0 and self.bad_checks >= cfg.patience:
                    state = "early_stopped"
                    self.log.info("early stopping: no validation improvement > %.4f for %d checks", cfg.min_delta, self.bad_checks)
                    break
                if budget and time.time() - t_session >= budget and epoch < cfg.epochs:
                    state = "paused_time_budget"
                    self.log.info("time budget of %.1f h reached after epoch %d: stopping cleanly. Re-run the training cell to continue.", cfg.max_hours, epoch)
                    break
            else:
                state = "completed"
        except KeyboardInterrupt:
            state = "interrupted"
            self.log.info("interrupted by the user during epoch %d; the last completed epoch is safe in %s", epoch, self.paths.latest_checkpoint.name)
        except torch.cuda.OutOfMemoryError:
            self._status("failed_oom")
            self.log.error("CUDA out of memory in epoch %d (config: roi %s, micro-batch %d). Lower BATCH_SIZE / patch size or use a larger GPU; re-running "
                           "the cell resumes from the last completed epoch.", epoch, cfg.roi, cfg.batch_size)
            raise
        except Exception as exc:
            self._status("failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
            self.log.error("training stopped by %s: %s (the last completed epoch is safe; re-run to resume)", type(exc).__name__, str(exc)[:300])
            raise
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        return self._status(state, session_seconds=round(time.time() - t_session, 1))

    def _record_session(self, start_epoch: int) -> None:
        """Append-only record of every training session: when, which code version, where it resumed. Answers 'which code produced epochs N..M?'."""
        rec = {"utc": utc_now(), "code_commit": self.code_commit, "start_epoch": start_epoch, "resumed_from": self.resumed_from, "device": str(self.device),
               "gpu": self.hw.get("gpu"), "torch": str(torch.__version__), "braintumor": str(__version__), "manifest_sha256": self.manifest_sha256}
        try:
            import monai
            rec["monai"] = str(monai.__version__)
        except Exception:
            pass
        with open(self.paths.logs / "sessions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()

    def _run_epoch(self, epoch: int, t_session: float) -> dict:
        cfg, dev = self.cfg, self.device
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        lr_used = self.opt.param_groups[0]["lr"]
        tr = self.train_one_epoch(epoch)
        self.sched.step()
        t_train = time.time() - t0
        row = {"epoch": epoch, "train_loss": tr["train_loss"], "lr": lr_used, "train_seconds": round(t_train, 1), "skipped_batches": tr["skipped_batches"],
               "micro_batch": cfg.batch_size, "accum_steps": cfg.accum_steps}
        improved = False
        if epoch % cfg.val_interval == 0 or epoch == cfg.epochs:
            tv = time.time()
            vs = self.validate()
            row.update({k: v for k, v in vs.items() if k != "n"}, val_seconds=round(time.time() - tv, 1))
            improved = vs["val_dice_mean"] > self.best
            if vs["val_dice_mean"] > self.best + cfg.min_delta:
                self.bad_checks = 0
            else:
                self.bad_checks += 1
            if improved:
                self.best, self.best_epoch = vs["val_dice_mean"], epoch
        mem = gpu_memory_snapshot(dev) if dev.type == "cuda" else {}
        epoch_s = time.time() - t0
        self.cum_seconds += epoch_s
        row.update(epoch_seconds=round(epoch_s, 1), gpu_peak_alloc_gb=mem.get("peak_allocated_gb"), gpu_peak_reserved_gb=round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 3)
                   if dev.type == "cuda" else None, gpu_free_gb_end=mem.get("free_gb"), best_val_dice_so_far=None if self.best < 0 else self.best, is_best=int(improved),
                   cumulative_train_seconds=round(self.cum_seconds, 1), utc=utc_now())
        self.history.append(row)
        saved = []
        if improved:                                                     # best first, then latest: a crash in between can only cost a re-validation
            b = self.ckpt.save_best(self.model, cfg.arch, {"epoch": epoch, "val_mean_dice": self.best, "val_dice": {r: row[f"val_dice_{r}"] for r in REGIONS}, "run": str(self.paths.exp)},
                                    card=self._card(epoch, row), keep_versions=cfg.save_best_versions)
            saved.append(f"best_seg_resnet.pth (epoch {epoch}, sha256 {b['sha256'][:10]})")
        lat = self.ckpt.save_latest(self._state(epoch))
        saved.append(f"latest_checkpoint.pth (epoch {epoch}, {lat['size_bytes'] / 2**20:.0f} MB, sha256 {lat['sha256'][:10]})")
        if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs:
            self.ckpt.save_periodic(epoch)
            saved.append(f"checkpoint_epoch_{epoch:03d}.pth")
        self._write_csv()
        self._tb(row)
        self._status("running")
        self._log_epoch(row, saved, t_session)
        return row

    def _card(self, epoch: int, row: dict) -> dict:
        return {"trained_by": f"braintumor {__version__} (colab)", "run_dir": str(self.paths.exp), "epoch": epoch, "val_mean_dice": row["val_dice_mean"],
                "manifest_sha256": self.manifest_sha256, "manifest_method": "patient_grouped_stratified_wt_volume", "config": cfg_to_dict(self.cfg),
                "datasets": [self.dataset_name], "evaluation": None,
                "note": "Validation Dice was used for checkpoint selection; it is NOT a test result. The held-out test split is evaluated once, after training."}

    def _log_epoch(self, row: dict, saved: list[str], t_session: float) -> None:
        v = ""
        if row.get("val_loss") is not None:
            v = (f" | val_loss {row['val_loss']:.4f} | val_dice {row['val_dice_mean']:.4f} (TC {row['val_dice_TC']:.3f} WT {row['val_dice_WT']:.3f} ET {row['val_dice_ET']:.3f})"
                 + (" * NEW BEST" if row["is_best"] else f" (best {self.best:.4f} @ {self.best_epoch})"))
        gpu = f" | GPU peak {row['gpu_peak_alloc_gb']:.1f} GB" if row.get("gpu_peak_alloc_gb") is not None else ""
        eta = ""
        done = len(self.history)
        if done and self.cfg.epochs > row["epoch"]:
            per = np.mean([h["epoch_seconds"] for h in self.history[-5:]])
            eta = f" | ~{_fmt_hms(per * (self.cfg.epochs - row['epoch']))} left at this pace"
        self.log.info("Epoch %03d/%d | train_loss %.4f | lr %.2e%s | %s (train %s)%s | total %s%s", row["epoch"], self.cfg.epochs, row["train_loss"], row["lr"], v,
                      _fmt_hms(row["epoch_seconds"]), _fmt_hms(row["train_seconds"]), gpu, _fmt_hms(self.cum_seconds), eta)
        self.log.info("    saved & verified: %s", "; ".join(saved))


# ------------------------------------------------------------------------------------------------- preflight

def estimate_total_hours(history: list[dict], n_train_full: int, n_val_full: int, n_train_smoke: int, n_val_smoke: int, epochs: int, val_interval: int) -> dict:
    """Extrapolate measured speed (last smoke epoch, caches warm) to the full run. An ESTIMATE from a few patients: report it as such."""
    last = history[-1]
    train_s = last["train_seconds"] / max(n_train_smoke, 1) * n_train_full
    val_s = (last.get("val_seconds") or 0.0) / max(n_val_smoke, 1) * n_val_full
    total = (train_s * epochs + val_s * math.ceil(epochs / val_interval)) / 3600
    return {"train_seconds_per_epoch_estimate": round(train_s, 1), "validation_seconds_per_check_estimate": round(val_s, 1), "total_hours_estimate": round(total, 1),
            "basis": f"measured on {n_train_smoke} train / {n_val_smoke} val patients with warm caches; real runs differ (cache building, Drive I/O, thermal throttling, runtime type)"}


def run_preflight(cfg: ColabTrainConfig, paths: ExperimentPaths, train_items: list[dict], val_items: list[dict], manifest_sha256: str, *, n_train: int = 4, n_val: int = 2,
                  n_train_full: int | None = None, n_val_full: int | None = None, git_commit: str | None = None, cache_root: str | Path = "/content/monai_cache",
                  cleanup: bool = True, log=print, trainer_cls=None, best_loader=None) -> dict:
    """Real 2-epoch run on a few real patients, an interruption after epoch 1, a resume, and checks of every artefact. Writes ``preflight_passed.json``
    into the REAL experiment folder only if everything passed. The scratch experiment lives in ``experiments/<name>__smoke_test`` and is deleted afterwards."""
    from ..model import load_checkpoint
    smoke = paths.with_experiment(cfg.experiment + "__smoke_test").create()
    if smoke.exp.exists():
        shutil.rmtree(smoke.exp)
        smoke.create()
    scfg = dataclasses.replace(cfg, experiment=cfg.experiment + "__smoke_test", epochs=2, warmup_epochs=1, val_interval=1, checkpoint_every=1, patience=0, tensorboard=False,
                               max_hours=0.0, batch_size=cfg.batch_size, accum_steps=cfg.accum_steps)
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
        return ok

    t0 = time.time()
    tr_items, va_items = train_items[:n_train], val_items[:n_val]
    trainer_cls = trainer_cls or Trainer
    first = trainer_cls(scfg, smoke, tr_items, va_items, manifest_sha256, cache_root=cache_root)
    s1 = first.fit(stop_after_epoch=1)
    check("epoch 1 ran and was checkpointed", s1["last_completed_epoch"] == 1 and smoke.latest_checkpoint.exists(), f"state={s1['state']}")
    second = trainer_cls(scfg, smoke, tr_items, va_items, manifest_sha256, cache_root=cache_root)      # a NEW object = what a reconnected Colab session does
    s2 = second.fit()
    check("automatic resume continued at epoch 2 (not epoch 1)", second.resumed_from == 1 and s2["state"] == "completed" and s2["last_completed_epoch"] == 2,
          f"resumed_from={second.resumed_from}, state={s2['state']}")
    hist = [h["epoch"] for h in second.history]
    check("history is continuous across the resume", hist == [1, 2], str(hist))
    rows = smoke.history_csv.read_text().strip().splitlines()
    check("training_history.csv has a header + 2 epochs", len(rows) == 3, f"{len(rows) - 1} data rows")
    check("per-epoch + periodic + best checkpoints exist", all(p.exists() for p in (smoke.latest_checkpoint, smoke.best_checkpoint, smoke.checkpoints / "checkpoint_epoch_001.pth",
                                                                                      smoke.checkpoints / "checkpoint_epoch_002.pth")))
    try:
        _, info = best_loader(smoke.best_checkpoint) if best_loader else load_checkpoint(smoke.best_checkpoint, cfg.arch)
        check("best model loads strictly into the architecture", True, f"{info['n_params']:,} parameters")
    except Exception as exc:
        check("best model loads strictly into the architecture", False, str(exc)[:150])
    ck_ok = True
    try:
        from .checkpointing import verify_checkpoint
        verify_checkpoint(smoke.latest_checkpoint, expect_epoch=2)
    except CheckpointError as exc:
        ck_ok = False
    check("latest checkpoint passes read-back verification (epoch 2)", ck_ok)
    check("training.log written", smoke.training_log.exists() and smoke.training_log.stat().st_size > 0)
    passed = all(c["ok"] for c in checks)
    est = estimate_total_hours(second.history, n_train_full or len(train_items), n_val_full or len(val_items), len(tr_items), len(va_items), cfg.epochs, cfg.val_interval) if passed else None
    rec = {"passed": passed, "utc": utc_now(), "core_config_hash": core_config_hash(second.cfg), "git_commit": git_commit, "device": str(second.device), "hardware": second.hw,
           "micro_batch": second.cfg.batch_size, "accum_steps": second.cfg.accum_steps, "checks": checks, "seconds": round(time.time() - t0, 1), "estimate": est,
           "peak_gpu_gb": second.history[-1].get("gpu_peak_alloc_gb")}
    if passed:
        atomic_write_json(paths.preflight_record, rec)
    if cleanup:
        for h in list(second.log.handlers):                  # Windows cannot delete a folder while training.log is still open
            second.log.removeHandler(h)
            h.close()
        shutil.rmtree(smoke.exp, ignore_errors=True)
    return rec


def preflight_status(paths: ExperimentPaths, cfg: ColabTrainConfig) -> tuple[bool, str]:
    rec = read_json(paths.preflight_record)
    if not rec or not rec.get("passed"):
        return False, "no passing preflight record: run the smoke-test cell (cell 22) first"
    if rec.get("core_config_hash") != core_config_hash(dataclasses.replace(cfg, batch_size=rec["micro_batch"], accum_steps=rec["accum_steps"])):
        return False, "the preflight was run with different memory/speed settings (patch size, batch, workers, AMP, cache, loss): re-run the smoke test"
    return True, f"preflight passed {rec['utc']} on {rec.get('hardware', {}).get('gpu', rec.get('device'))}"
