"""The unified network: ONE model that segments (TC / WT / ET), classifies the tumour type and feeds measurement, report and 3D reconstruction.

Design (each point has a reason):

* The segmentation part is the SAME MONAI SegResNet as the earlier experiments (same keyword arguments), so the glioma checkpoint
  ``best_seg_resnet.pth`` loads into ``UnifiedNet.seg`` with ``strict=True``. The new model therefore *starts from* what the old one knew.
* The classification head reads the bottleneck features of that very encoder (global average + global max pooling), so segmentation and
  classification share what they learn from the images.
* The classifier must never see the T2 channel: in the UCSF metastasis data T2 is synthetic, which would let a network "recognise the
  collection instead of the tumour". Training zeroes T2 for a fraction of the samples and trains the classifier ONLY on those samples; at
  inference the classification pass always has T2 zeroed. Segmentation keeps using all four sequences.
* Deployment unit = a *bundle*: the fold models (same architecture, different training folds) averaged at inference, plus the calibration
  (temperature, abstention thresholds) fitted on out-of-fold predictions. ``UnifiedEnsemble`` is a drop-in ``nn.Module`` for the existing
  pipeline (its ``forward`` returns segmentation logits) and adds ``classify``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import MODALITIES, REGIONS
from ..model import ARCHS, CheckpointError, _extract_state, read_card, sha256_file

CLASSES = ("glioma", "meningioma", "metastasis")
BUNDLE_FORMAT = "braintumor_unified_v1"
UNIFIED_ARCH = "segresnet_unified"
CLASSIFIER_CHANNELS = ("t1", "t1ce", "flair")                      # the sequences the classifier may use
T2_INDEX = MODALITIES.index("t2")
_EPS = 1e-6


class UnifiedNet(nn.Module):
    """SegResNet (segmentation) + classification head on its bottleneck. ``forward`` returns ``(seg_logits, cls_logits)``."""

    def __init__(self, n_classes: int = len(CLASSES), head_dropout: float = 0.3, seg_kwargs: dict | None = None):
        super().__init__()
        from monai.networks.nets import SegResNet
        kw = {**ARCHS["segresnet"], **(seg_kwargs or {})}
        self.seg_kwargs = {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}
        self.seg = SegResNet(**kw)
        self.feat_dim = int(kw["init_filters"] * 2 ** (len(kw["blocks_down"]) - 1))
        self.n_classes = n_classes
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(2 * self.feat_dim, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(head_dropout), nn.Linear(128, n_classes))

    @staticmethod
    def pool(z: torch.Tensor) -> torch.Tensor:
        return torch.cat([z.mean(dim=(2, 3, 4)), z.amax(dim=(2, 3, 4))], dim=1)

    def forward(self, x: torch.Tensor, with_cls: bool = True):
        z, down = self.seg.encode(x)
        cls = self.head(self.pool(z)) if with_cls else None
        down.reverse()
        return self.seg.decode(z, down), cls

    def segment(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x, with_cls=False)[0]

    def classify_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder + head only (no decoder)."""
        return self.head(self.pool(self.seg.encode(x)[0]))

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.seg.parameters():
            p.requires_grad_(trainable)

    def load_legacy_segmentation(self, source) -> dict:
        """Load a glioma checkpoint (path or state dict) into the segmentation part, strictly. Returns what was loaded."""
        if isinstance(source, (str, Path)):
            try:
                obj = torch.load(source, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise CheckpointError(f"cannot read {source}: {exc}") from exc
            state, fmt, meta = _extract_state(obj)
        else:
            state, fmt, meta = source, "state_dict", {}
        try:
            self.seg.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise CheckpointError(f"the checkpoint does not match the SegResNet architecture: {str(exc).splitlines()[0][:200]}") from exc
        return {"format": fmt, "meta": meta}


def zero_t2(x: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
    """Copy of ``x`` (B,C,...) with the T2 channel set to zero for the selected rows (all rows when ``rows`` is None)."""
    out = x.clone()
    if rows is None:
        out[:, T2_INDEX] = 0
    elif bool(rows.any()):
        out[rows.to(out.device), T2_INDEX] = 0
    return out


# ------------------------------------------------------------------------------------------------------- bundle (files)

def member_payload(model: UnifiedNet, **info) -> dict:
    return {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **info}


def save_bundle(path: str | Path, members: list[dict], *, calibration: dict | None = None, meta: dict | None = None, classes=CLASSES,
                overwrite: bool = False) -> Path:
    """Atomically write the deployment bundle. Refuses to overwrite an existing file (earlier versions are kept) unless asked."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists: bundles are never overwritten silently (choose a new file name)")
    if not members:
        raise ValueError("a bundle needs at least one member")
    payload = {"format": BUNDLE_FORMAT, "arch": UNIFIED_ARCH, "classes": list(classes), "modalities": list(MODALITIES), "regions": list(REGIONS),
               "classifier_channels": list(CLASSIFIER_CHANNELS), "seg_kwargs": members[0].get("seg_kwargs", UnifiedNet().seg_kwargs),
               "members": [{k: v for k, v in m.items() if k != "seg_kwargs"} for m in members], "calibration": calibration or {},
               "meta": json.loads(json.dumps(meta or {}, default=str))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def is_unified_file(path: str | Path) -> bool:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    return isinstance(obj, dict) and obj.get("format") == BUNDLE_FORMAT


class UnifiedEnsemble(nn.Module):
    """Average of the bundle's members. ``forward`` = segmentation logits (drop-in for the existing pipeline); ``classify`` = tumour type."""

    def __init__(self, members: list[UnifiedNet], calibration: dict | None = None, classes=CLASSES, meta: dict | None = None):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.calibration = dict(calibration or {})
        self.classes = tuple(classes)
        self.meta = dict(meta or {})
        self.is_unified = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.stack([torch.sigmoid(m.segment(x).float()) for m in self.members]).mean(0).clamp(_EPS, 1 - _EPS)
        return torch.log(p / (1 - p))

    # ---- classification
    @property
    def temperature(self) -> float:
        return float(self.calibration.get("temperature", 1.0))

    @torch.inference_mode()
    def class_probabilities(self, crop: torch.Tensor, tta: bool = True) -> dict:
        """``crop`` (C,X,Y,Z) normalised, T2 is zeroed here. Returns ensemble probabilities and the disagreement between members / flips."""
        dev = next(self.parameters()).device
        x = zero_t2(crop[None].to(dev, torch.float32))
        views = [x, torch.flip(x, dims=[2])] if tta else [x]                   # left-right flip only: the one anatomically plausible flip
        per = []
        for m in self.members:
            m.eval()
            for v in views:
                per.append(torch.softmax(m(v)[1].float() / self.temperature, dim=1)[0].cpu().numpy())
        per = np.stack(per)
        mean = per.mean(0)
        entropy = float(-(mean * np.log(np.clip(mean, _EPS, 1))).sum() / math.log(len(mean)))
        return {"probs": mean, "member_probs": per, "entropy": entropy, "disagreement": float(per.std(0).max())}

    def classify(self, tensor: np.ndarray, wt_mask: np.ndarray | None = None, size: int = 128, tta: bool = True) -> dict:
        """Tumour-type prediction for a prepared case. ``tensor`` (4,X,Y,Z) in model-input form, ``wt_mask`` the predicted whole tumour (same grid)."""
        from .infer import classify_prepared
        return classify_prepared(self, tensor, wt_mask, size=size, tta=tta)


def load_bundle(path: str | Path, device: str | torch.device = "cpu") -> tuple[UnifiedEnsemble, dict]:
    """Load a bundle strictly. Returns ``(ensemble, info)`` shaped like ``braintumor.model.load_checkpoint``."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint not found: {path}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"Cannot read checkpoint {path.name}: {exc}") from exc
    if not (isinstance(obj, dict) and obj.get("format") == BUNDLE_FORMAT):
        raise CheckpointError(f"{path.name} is not a {BUNDLE_FORMAT} bundle")
    members = []
    for i, m in enumerate(obj["members"]):
        net = UnifiedNet(len(obj["classes"]), seg_kwargs=obj.get("seg_kwargs"))
        try:
            net.load_state_dict(m["state_dict"], strict=True)
        except RuntimeError as exc:
            raise CheckpointError(f"bundle member {i} does not match the architecture: {str(exc).splitlines()[0][:200]}") from exc
        members.append(net)
    model = UnifiedEnsemble(members, obj.get("calibration"), obj["classes"], obj.get("meta")).to(device).eval()
    meta = {**obj.get("meta", {}), "arch": UNIFIED_ARCH, "n_members": len(members), "classes": obj["classes"]}
    info = {"path": str(path), "sha256": sha256_file(path), "arch": UNIFIED_ARCH, "format": BUNDLE_FORMAT, "n_params": int(sum(p.numel() for p in model.parameters())),
            "meta": meta, "card": read_card(path) or obj.get("meta", {}).get("card", {}), "unified": True, "classes": list(obj["classes"]),
            "members": [{k: v for k, v in m.items() if k != "state_dict"} for m in obj["members"]], "calibration": obj.get("calibration", {})}
    return model, info
