"""Multi-task loss and the safeguards that keep fine-tuning from damaging what the model already knows.

* Segmentation: the same Dice (squared, no smoothing in the numerator) + BCE as the glioma run, but computed PER SAMPLE so that cases without region
  labels can be left out of it (they still train the classifier) and so that single cases can be weighted.
* Outlier robustness: a case whose loss is far above the recent typical loss (a wrong mask, a broken scan that slipped through) is down-weighted, never
  discarded: its weight is capped so that it cannot contribute more than a "typical-bad" case would.
* Classification: cross-entropy with class weights and label smoothing, only on the samples whose T2 channel was hidden (see ``net.py``).
* L2-SP: a penalty on the distance of the segmentation weights from the glioma checkpoint they started at, so new tumour types are learned without
  wandering far from what was learned before.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def seg_loss_per_sample(logits: torch.Tensor, target: torch.Tensor, smooth_dr: float = 1e-5) -> torch.Tensor:
    """(B,) loss = mean over regions of [1 - Dice(sigmoid(logits)^2 form)] + BCE. Equals ``braintumor.train.CombinedLoss('dicece')`` when averaged over the batch."""
    logits = logits.float()
    p = torch.sigmoid(logits)
    dims = (2, 3, 4)
    dice = 1 - 2 * (p * target).sum(dims) / ((p * p).sum(dims) + (target * target).sum(dims) + smooth_dr)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dims)
    return (dice + bce).mean(1)


class RobustWeights:
    """Weights in (0, 1] for a batch of per-sample losses: 1 for losses up to ``median + k * 1.4826 * MAD`` of the recent history, ``threshold / loss`` above it."""

    def __init__(self, k: float = 3.0, history: int = 512, min_history: int = 64):
        self.k, self.min_history = k, min_history
        self.h: deque = deque(maxlen=history)

    def __call__(self, losses: torch.Tensor) -> torch.Tensor:
        vals = losses.detach().float().cpu().numpy()
        w = np.ones_like(vals)
        if len(self.h) >= self.min_history:
            hist = np.fromiter(self.h, float)
            med = float(np.median(hist))
            mad = 1.4826 * float(np.median(np.abs(hist - med)))
            thr = med + self.k * max(mad, 1e-3)
            w = np.where(vals > thr, thr / np.maximum(vals, 1e-8), 1.0)
        self.h.extend(float(v) for v in vals)
        return torch.as_tensor(w, dtype=losses.dtype, device=losses.device)

    def state_dict(self) -> dict:
        return {"history": [float(v) for v in self.h], "k": self.k}

    def load_state_dict(self, state: dict) -> None:
        self.h.clear()
        self.h.extend(state.get("history", []))


@dataclass
class LossConfig:
    cls_weight: float = 0.5
    label_smoothing: float = 0.1
    robust: bool = True
    robust_k: float = 3.0


class MultiTaskLoss(torch.nn.Module):
    def __init__(self, cfg: LossConfig | None = None, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg or LossConfig()
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)
        self.robust = RobustWeights(self.cfg.robust_k) if self.cfg.robust else None

    def forward(self, seg_logits, cls_logits, target, cls_target, seg_ok, cls_ok, *, seg_scale: float = 1.0) -> dict:
        """``seg_ok`` / ``cls_ok``: bool (B,) - which samples have region labels / had T2 hidden."""
        zero = cls_logits.sum() * 0.0
        seg, n_down = zero, 0
        if seg_scale > 0 and seg_logits is not None and bool(seg_ok.any()):
            per = seg_loss_per_sample(seg_logits[seg_ok], target[seg_ok])
            w = self.robust(per) if self.robust is not None else torch.ones_like(per)
            n_down = int((w < 0.999).sum())
            seg = (w.detach() * per).sum() / per.numel()
        cls = zero
        if bool(cls_ok.any()):
            cls = F.cross_entropy(cls_logits[cls_ok].float(), cls_target[cls_ok], weight=self.class_weights, label_smoothing=self.cfg.label_smoothing)
        total = seg_scale * seg + self.cfg.cls_weight * cls
        return {"total": total, "seg": seg.detach(), "cls": cls.detach(), "n_down_weighted": n_down}


def l2sp(parameters, anchor: list[torch.Tensor]) -> torch.Tensor:
    """Sum of squared distances of the (trainable) segmentation weights from their starting values."""
    return sum(((p.float() - a) ** 2).sum() for p, a in zip(parameters, anchor) if p.requires_grad)


def class_weights_from_counts(counts, power: float = 0.5) -> torch.Tensor:
    """Inverse-frequency weights softened by ``power`` (1 = fully balanced), normalised to mean 1."""
    c = np.asarray(counts, float)
    w = (c.sum() / np.maximum(c, 1)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class WeightEMA:
    """Exponential moving average of the model weights (evaluated and saved instead of the raw weights: smoother, usually more accurate, less sensitive to a bad batch)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay, self.updates = decay, 0
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    @torch.no_grad()
    def swap_in(self, model: torch.nn.Module) -> dict:
        """Put the averaged weights into ``model``; returns the originals for ``swap_out``."""
        sd = model.state_dict()
        backup = {k: sd[k].detach().clone() for k in self.shadow}
        for k, v in self.shadow.items():
            sd[k].copy_(v.to(sd[k].dtype))
        return backup

    @torch.no_grad()
    def swap_out(self, model: torch.nn.Module, backup: dict) -> None:
        sd = model.state_dict()
        for k, v in backup.items():
            sd[k].copy_(v)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "updates": self.updates, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.decay, self.updates = state["decay"], state["updates"]
        # the checkpoint is read on the CPU: keep each average on the device of the weight it follows, or the next update fails on a GPU
        self.shadow = {k: v.float().clone().to(self.shadow[k].device) for k, v in state["shadow"].items()}
