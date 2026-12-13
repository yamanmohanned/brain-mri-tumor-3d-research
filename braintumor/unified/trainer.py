"""Fine-tune ONE cross-validation fold of the unified model (resumable, interrupt-safe).

Built on the earlier ``braintumor.colab.trainer.Trainer`` (atomic verified checkpoints every epoch, resume, wall-clock budget, history, logs): only
what differs for the unified model is overridden. Differences, each with its reason:

* starts from the glioma checkpoint (read-only, hash-verified); the new head is warmed up alone for ``head_only_epochs`` so its random gradients
  cannot damage the encoder,
* type-balanced sampling with glioma REPLAY, lower learning rate for the old weights, L2-SP towards them: three guards against forgetting,
* weight EMA (validated and saved), gradient clipping, robust per-case loss weights,
* the checkpoint is selected by a combined score (Dice per tumour type + balanced accuracy) and one that forgot glioma ranks last.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import REGIONS, __version__
from ..colab.checkpointing import CheckpointError, CheckpointManager, assert_finite
from ..colab.hardware import gpu_memory_snapshot, set_runtime_flags
from ..colab.paths import ExperimentPaths, atomic_write_json, atomic_write_text, read_json, sha256_file, utc_now
from ..colab.trainer import ColabTrainConfig, Trainer, cfg_to_dict
from ..inference import pick_device
from ..model import update_card
from ..train import adapt_batch
from .losses import LossConfig, MultiTaskLoss, WeightEMA, l2sp
from .net import UnifiedNet, load_bundle, member_payload, save_bundle, zero_t2
from .oof import evaluate_loader, selection_score
from .plan import sample_epoch
from .transforms import build_unified_transforms

PROTECTED_EXPERIMENTS = ("SegResNet_BraTS2023",)                       # earlier results: this code reads them and never writes into them
CACHE_GB_PER_CASE = 0.045
HISTORY = ("epoch", "train_loss", "train_seg_loss", "train_cls_loss", "down_weighted_cases", "val_selection_score", "val_macro_dice", "val_glioma_dice",
           "val_balanced_accuracy", "val_macro_f1", "val_cls_nll", *[f"val_dice_{r}" for r in REGIONS], "val_forgetting", "lr", "epoch_seconds", "train_seconds",
           "val_seconds", "gpu_peak_alloc_gb", "is_best", "cumulative_train_seconds", "skipped_batches", "utc")
EXTRA_LOCKED = ("fold", "init_sha256", "samples_per_epoch", "class_probs", "t2_dropout", "cls_weight", "sp_weight", "ema_decay", "head_only_epochs",
                "backbone_lr_scale", "robust_loss", "robust_k", "label_smoothing", "p_tumour", "robust_aug", "select_cls_weight", "grad_clip")


@dataclass
class FoldConfig(ColabTrainConfig):
    experiment: str = "Unified_CV_v2/fold0"
    epochs: int = 40
    val_interval: int = 5
    patience: int = 0
    grad_clip: float = 1.0
    cache_mode: str = "auto"              # auto = persistent disk cache when the VM has room for it, otherwise none
    fold: int = 0
    init_checkpoint: str = ""             # the glioma best_seg_resnet.pth (read only)
    init_sha256: str = ""                 # its expected SHA-256 ("" = not checked)
    samples_per_epoch: int = 240          # one "epoch" = this many cases drawn type-balanced
    class_probs: tuple = (1 / 3, 1 / 3, 1 / 3)
    t2_dropout: float = 0.5               # fraction of samples with T2 hidden; the classifier learns only from those
    p_tumour: float = 0.75
    robust_aug: bool = True
    cls_weight: float = 0.5
    label_smoothing: float = 0.1
    sp_weight: float = 0.01               # L2-SP strength (not ablated: compare 0 / 0.01 / 0.1 on one fold if GPU time allows)
    robust_loss: bool = True
    robust_k: float = 3.0
    ema_decay: float = 0.995
    head_only_epochs: int = 2
    backbone_lr_scale: float = 0.3        # old weights learn at lr * this
    select_cls_weight: float = 0.4
    baseline_glioma_dice: float = -1.0    # starting model's Dice on this fold's glioma validation cases (< 0 = not measured, no forgetting guard)
    forgetting_tolerance: float = 0.01


class UnifiedPaths(ExperimentPaths):
    @property
    def best_checkpoint(self) -> Path:
        return self.best_model / "best_unified_fold.pth"

    def with_experiment(self, name: str) -> "UnifiedPaths":
        return UnifiedPaths(self.root, name)


def archive_previous_models(root: str | Path, experiments=PROTECTED_EXPERIMENTS, log=print) -> list[dict]:
    """COPY (never move) the best models of earlier experiments into ``<root>/model_archive/`` and record their SHA-256. Existing copies are verified."""
    root = Path(root)
    records = []
    for name in experiments:
        for src in sorted((root / "experiments" / name / "best_model").glob("*")):
            if not src.is_file():
                continue
            dst = root / "model_archive" / name / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            sha = sha256_file(src)
            if dst.exists() and sha256_file(dst) != sha:
                dst = dst.with_name(f"{dst.stem}_{sha[:10]}{dst.suffix}")             # the source changed since: keep both
            if not dst.exists():
                shutil.copy2(src, dst)
                if sha256_file(dst) != sha:
                    raise OSError(f"copy of {src.name} does not match its source")
            records.append({"experiment": name, "file": src.name, "sha256": sha, "archive": str(dst)})
            log(f"  preserved {name}/{src.name}  sha256 {sha[:12]}")
    if records:
        atomic_write_json(root / "model_archive" / "archive_index.json", {"entries": records, "utc": utc_now()})
    return records


class UnifiedCheckpointManager(CheckpointManager):
    """Same atomic latest / periodic checkpoints; the "best" file is a one-member unified bundle holding the AVERAGED (EMA) weights."""

    def __init__(self, paths, log, trainer: "FoldTrainer"):
        super().__init__(paths, log)
        self.trainer = trainer

    def save_best(self, model, arch: str, meta: dict, card: dict | None = None, keep_versions: bool = True) -> dict:
        ema = self.trainer.ema
        backup = ema.swap_in(model)
        try:
            assert_finite(model.state_dict(), "best model")
            member = member_payload(model, fold=self.trainer.cfg.fold, epoch=int(meta["epoch"]), score=float(meta["val_mean_dice"]), seg_kwargs=model.seg_kwargs)
        finally:
            ema.swap_out(model, backup)
        path = self.paths.best_checkpoint
        bundle_meta = {**meta, "card": card or {}}
        save_bundle(path, [member], meta=bundle_meta, overwrite=True)
        if keep_versions:
            save_bundle(self.paths.best_model / "versions" / f"best_epoch_{int(meta['epoch']):03d}.pth", [member], meta=bundle_meta, overwrite=True)
        _, info = load_bundle(path)                                          # strict load into a fresh network proves it is usable
        update_card(path, **{"epoch": meta.get("epoch"), **(card or {}), "checkpoint_sha256": info["sha256"], "verified_utc": utc_now()})
        return {"path": str(path), "sha256": info["sha256"], "epoch": meta.get("epoch")}


class FoldTrainer(Trainer):
    cfg: FoldConfig

    # ------------------------------------------------------------------------------------------ build
    def _cache_mode(self) -> str:
        cfg = self.cfg
        if cfg.cache_mode != "auto":
            return cfg.cache_mode
        base = self.cache_root
        while not base.exists():
            base = base.parent
        need = CACHE_GB_PER_CASE * (len(self.train_items) + len(self.val_items))
        free = shutil.disk_usage(base).free / 2 ** 30
        mode = "persistent" if free > 1.3 * need else "none"
        self.log.info("cache_mode auto -> %s (about %.0f GB needed, %.0f GB free)", mode, need, free)
        return mode

    def _load_init(self) -> None:
        cfg = self.cfg
        if not cfg.init_checkpoint:
            if not cfg.allow_cpu:
                raise CheckpointError("init_checkpoint is empty: the unified model must start from the glioma checkpoint, not from random weights")
            return
        p = Path(cfg.init_checkpoint)
        if cfg.init_sha256 and sha256_file(p) != cfg.init_sha256:
            raise CheckpointError(f"{p.name}: SHA-256 differs from the expected starting checkpoint - refusing to start from an unknown file")
        self.model.load_legacy_segmentation(p)
        self.log.info("segmentation weights initialised from %s", p.name)

    def build(self) -> None:
        if self.built:
            return
        cfg = self.cfg
        if self.paths.experiment.split("/")[0] in PROTECTED_EXPERIMENTS:
            raise ValueError(f"{self.paths.experiment} belongs to an earlier experiment and is read-only: choose a new experiment name")
        self.device = pick_device(cfg.device)
        if self.device.type != "cuda" and not cfg.allow_cpu:
            raise RuntimeError("No CUDA GPU: refusing to train on CPU (Runtime > Change runtime type > GPU). allow_cpu=True is for smoke tests only.")
        set_runtime_flags(cfg.cudnn_benchmark, cfg.allow_tf32)
        self.hw = adapt_batch(cfg, self.device)
        self._seed_all()
        from monai.data import CacheDataset, DataLoader, Dataset, PersistentDataset
        tr_t = build_unified_transforms(True, cfg.roi, cfg.flip_axes, p_tumour=cfg.p_tumour, robust_aug=cfg.robust_aug)
        va_t = build_unified_transforms(False)
        # one cache shared by all folds: entries are keyed by the case, and the deterministic transforms do not depend on the fold
        cache = Path(cfg.cache_dir) if cfg.cache_dir else self.cache_root / "unified"
        mode = self._cache_mode()
        if mode == "persistent":
            self.train_ds = PersistentDataset(self.train_items, tr_t, cache_dir=cache / "train")
            self.val_ds = PersistentDataset(self.val_items, va_t, cache_dir=cache / "val") if cfg.cache_val else Dataset(self.val_items, va_t)
        elif mode == "ram":
            self.train_ds = CacheDataset(self.train_items, tr_t, cache_rate=cfg.cache_rate, num_workers=max(cfg.num_workers, 1))
            self.val_ds = Dataset(self.val_items, va_t)
        elif mode == "none":
            self.train_ds, self.val_ds = Dataset(self.train_items, tr_t), Dataset(self.val_items, va_t)
        else:
            raise ValueError("cache_mode must be 'auto', 'persistent', 'ram' or 'none'")
        self._DataLoader = DataLoader
        self.val_loader = DataLoader(self.val_ds, batch_size=1, shuffle=False, num_workers=min(cfg.num_workers, 2),
                                     pin_memory=cfg.pin_memory and self.device.type == "cuda")
        self.model = UnifiedNet().to(self.device)
        self._load_init()
        self.anchor = [p.detach().clone().float() for p in self.model.seg.parameters()]
        self.criterion = MultiTaskLoss(LossConfig(cfg.cls_weight, cfg.label_smoothing, cfg.robust_loss, cfg.robust_k)).to(self.device)
        self.opt = torch.optim.AdamW([{"params": list(self.model.seg.parameters()), "lr": cfg.lr * cfg.backbone_lr_scale},
                                      {"params": list(self.model.head.parameters()), "lr": cfg.lr}], weight_decay=cfg.weight_decay)
        warm = max(cfg.warmup_epochs, 0)
        self.sched = torch.optim.lr_scheduler.SequentialLR(
            self.opt, [torch.optim.lr_scheduler.LinearLR(self.opt, 0.1, 1.0, total_iters=max(warm, 1)),
                       torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, max(cfg.epochs - warm, 1), 1e-6)], [warm])
        self.use_amp = bool(cfg.amp and self.device.type == "cuda")
        self.amp_dtype = torch.float16 if cfg.amp_dtype == "float16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.ema = WeightEMA(self.model, cfg.ema_decay)
        self.ckpt = UnifiedCheckpointManager(self.paths, self.log.info, self)
        self.last_records: list[dict] = []
        self._epoch_stats: dict = {}
        self.built = True

    # ------------------------------------------------------------------------------------------ state
    def _state(self, epoch: int) -> dict:
        robust = self.criterion.robust
        return {**super()._state(epoch), "ema": self.ema.state_dict(), "robust": robust.state_dict() if robust else {}}

    def _check_compat(self, ck: dict) -> None:
        super()._check_compat(ck)
        saved, now = ck["config"], cfg_to_dict(self.cfg)
        diffs = {k: (saved.get(k), now.get(k)) for k in EXTRA_LOCKED if saved.get(k) != now.get(k)}
        if diffs:
            msg = "; ".join(f"{k}: saved={a!r} now={b!r}" for k, (a, b) in diffs.items())
            if not self.cfg.allow_config_change_on_resume:
                raise CheckpointError(f"the configuration differs from the checkpoint's ({msg}). Restore it, or set allow_config_change_on_resume=True.")
            self.log.warning("RESUMING WITH CHANGED SETTINGS (explicitly allowed): %s", msg)

    def restore(self) -> int:
        start = super().restore()
        if start > 1:
            ck = self.ckpt.find_resume()[1]
            self.ema.load_state_dict(ck["ema"])
            if self.criterion.robust and ck.get("robust"):
                self.criterion.robust.load_state_dict(ck["robust"])
        else:
            self.ema = WeightEMA(self.model, self.cfg.ema_decay)
        return start

    # ------------------------------------------------------------------------------------------ epochs
    def _train_loader(self, epoch: int):
        cfg = self.cfg
        if hasattr(self.train_ds, "set_random_state"):
            self.train_ds.set_random_state(cfg.seed + epoch)
        idx = sample_epoch(self.train_items, cfg.samples_per_epoch, seed=cfg.seed + cfg.fold, epoch=epoch, class_probs=cfg.class_probs)
        kw = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, generator=torch.Generator().manual_seed(cfg.seed + epoch),
                  pin_memory=cfg.pin_memory and self.device.type == "cuda")
        if cfg.num_workers > 0:
            kw.update(prefetch_factor=cfg.prefetch_factor)
        return self._DataLoader(torch.utils.data.Subset(self.train_ds, idx), **kw)

    def train_one_epoch(self, epoch: int, max_batches: int | None = None) -> dict:
        from tqdm.auto import tqdm
        cfg, dev = self.cfg, self.device
        head_only = epoch <= cfg.head_only_epochs
        self.model.set_backbone_trainable(not head_only)
        self.model.train()
        if head_only:
            self.model.seg.eval()
        loader = self._train_loader(epoch)
        n_batches = min(len(loader), max_batches) if max_batches else len(loader)
        gen = torch.Generator().manual_seed(1000 * (cfg.seed + cfg.fold) + epoch)
        sums = {"total": 0.0, "seg": 0.0, "cls": 0.0}
        n, skipped, bad_in_row, down = 0, 0, 0, 0
        self.opt.zero_grad(set_to_none=True)
        bar = tqdm(loader, total=n_batches, desc=f"fold {cfg.fold} epoch {epoch}/{cfg.epochs}" + (" (head only)" if head_only else ""), leave=False,
                   dynamic_ncols=True, mininterval=3.0)
        for i, b in enumerate(bar, 1):
            if i > n_batches:
                break
            x, y = b["image"].to(dev, non_blocking=True).float(), b["label"].to(dev, non_blocking=True).float()
            cls_t, seg_ok = b["cls"].to(dev).long(), b["seg_ok"].to(dev).bool()
            drop = (torch.rand(len(cls_t), generator=gen) < cfg.t2_dropout).to(dev)
            x = zero_t2(x, drop)
            with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                if head_only:
                    seg_logit, cls_logit = None, self.model.classify_logits(x)
                else:
                    seg_logit, cls_logit = self.model(x)
            res = self.criterion(seg_logit, cls_logit, y, cls_t, seg_ok, drop, seg_scale=0.0 if head_only else 1.0)
            loss = res["total"]
            if not head_only and cfg.sp_weight > 0:
                loss = loss + cfg.sp_weight * l2sp(self.model.seg.parameters(), self.anchor)
            if not bool(torch.isfinite(loss)):
                skipped, bad_in_row = skipped + 1, bad_in_row + 1
                self.opt.zero_grad(set_to_none=True)
                self.log.warning("epoch %d step %d: non-finite loss - batch skipped (cases %s)", epoch, i, list(b["id"]))
                if bad_in_row >= 5:
                    raise FloatingPointError("5 consecutive non-finite losses: training has diverged (lower the learning rate or check the data)")
                continue
            bad_in_row = 0
            self.scaler.scale(loss / cfg.accum_steps).backward()
            if i % cfg.accum_steps == 0 or i == n_batches:
                if cfg.grad_clip > 0:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], cfg.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
                self.ema.update(self.model)
            sums["total"] += float(loss.detach())
            sums["seg"] += float(res["seg"])
            sums["cls"] += float(res["cls"])
            down += res["n_down_weighted"]
            n += 1
            if i % 10 == 0:
                bar.set_postfix(loss=f"{sums['total'] / n:.4f}")
        bar.close()
        if n == 0:
            raise RuntimeError("every batch of the epoch had a non-finite loss")
        self.model.set_backbone_trainable(True)
        self._epoch_stats = {"train_seg_loss": sums["seg"] / n, "train_cls_loss": sums["cls"] / n, "down_weighted_cases": down}
        return {"train_loss": sums["total"] / n, "skipped_batches": skipped}

    def validate(self, max_patients: int | None = None) -> dict:
        cfg = self.cfg
        backup = self.ema.swap_in(self.model)
        try:
            recs = evaluate_loader(self.model, self.val_loader, roi=cfg.roi, overlap=cfg.sw_overlap, device=self.device, amp=self.use_amp,
                                   amp_dtype=self.amp_dtype, sw_batch_size=cfg.sw_batch_size, max_cases=max_patients)
        finally:
            self.ema.swap_out(self.model, backup)
        self.last_records = recs
        s = selection_score(recs, cls_weight=cfg.select_cls_weight, tolerance=cfg.forgetting_tolerance,
                            baseline_glioma=cfg.baseline_glioma_dice if cfg.baseline_glioma_dice >= 0 else None)
        by_type = s["seg_by_type"]
        per_region = {r: float(np.mean([v[r] for v in by_type.values()])) if by_type else float("nan") for r in REGIONS}
        nan = float("nan")
        # "val_dice_mean" is the key the base trainer ranks checkpoints by: here it carries the combined rank score
        return {"val_loss": s["classification"]["nll"], "val_dice_mean": s["rank_score"], "n": len(recs), "val_cls_nll": s["classification"]["nll"],
                "val_selection_score": s["score"], "val_macro_dice": s["macro_dice"], "val_glioma_dice": s["glioma_dice"] if s["glioma_dice"] is not None else nan,
                "val_balanced_accuracy": s["balanced_accuracy"], "val_macro_f1": s["macro_f1"], "val_forgetting": int(s["forgetting"]),
                **{f"val_dice_{r}": per_region[r] for r in REGIONS}, **{f"val_precision_{r}": nan for r in REGIONS}, **{f"val_recall_{r}": nan for r in REGIONS}}

    # ------------------------------------------------------------------------------------------ outputs
    def _write_csv(self) -> None:
        if self.history and "train_seg_loss" not in self.history[-1]:
            self.history[-1].update(self._epoch_stats)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=HISTORY, extrasaction="ignore")
        w.writeheader()
        for row in self.history:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in HISTORY})
        atomic_write_text(self.paths.history_csv, buf.getvalue())

    def _tb(self, row: dict) -> None:
        if self.writer is None:
            return
        for k in HISTORY:
            if k not in ("epoch", "utc") and isinstance(row.get(k), (int, float)) and np.isfinite(row[k]):
                self.writer.add_scalar(k, row[k], row["epoch"])
        self.writer.flush()

    def _log_epoch(self, row: dict, saved: list[str], t_session: float) -> None:
        v = ""
        if row.get("val_selection_score") is not None:
            v = (f" | val score {row['val_selection_score']:.4f} = Dice(type mean) {row['val_macro_dice']:.4f} + bal.acc {row['val_balanced_accuracy']:.3f}"
                 f" | glioma Dice {row['val_glioma_dice']:.4f}" + (" ** FORGETTING: below the starting model **" if row["val_forgetting"] else "")
                 + (" * NEW BEST" if row["is_best"] else ""))
        gpu = f" | GPU peak {row['gpu_peak_alloc_gb']:.1f} GB" if row.get("gpu_peak_alloc_gb") is not None else ""
        self.log.info("fold %d epoch %03d/%d | train %.4f%s%s | %.0f s", self.cfg.fold, row["epoch"], self.cfg.epochs, row["train_loss"], v, gpu, row["epoch_seconds"])
        self.log.info("    saved & verified: %s", "; ".join(saved))

    def _card(self, epoch: int, row: dict) -> dict:
        return {"trained_by": f"braintumor {__version__} (unified CV)", "run_dir": str(self.paths.exp), "epoch": epoch, "fold": self.cfg.fold,
                "val_selection_score": row.get("val_selection_score"), "val_macro_dice": row.get("val_macro_dice"), "val_balanced_accuracy": row.get("val_balanced_accuracy"),
                "val_glioma_dice": row.get("val_glioma_dice"), "forgetting_flag": bool(row.get("val_forgetting")), "manifest_sha256": self.manifest_sha256,
                "init_sha256": self.cfg.init_sha256, "config": cfg_to_dict(self.cfg), "evaluation": None,
                "note": "Fold validation was used for checkpoint selection; it is NOT a test result. The locked test set is evaluated once, after all folds."}


def fold_is_complete(paths: UnifiedPaths) -> bool:
    st = read_json(paths.status_json) or {}
    return st.get("state") == "completed" and paths.best_checkpoint.exists()
