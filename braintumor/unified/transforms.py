"""Training / validation transforms of the unified model.

The deterministic part is EXACTLY the earlier one (``braintumor.data.build_transforms``: RAS, foreground crop, per-channel z-score on non-zero voxels),
so what the glioma checkpoint saw and what the desktop pipeline feeds the model stay identical. What changes is the random part:

* crops contain the tumour most of the time (the classifier must see it; small meningiomas / metastases would otherwise be missed by random crops),
* appearance augmentation (blur, gamma, bias field) that hides the sharpness / contrast habits of a particular scanner or collection - the main way a
  classifier could cheat on this data.
"""
from __future__ import annotations

import numpy as np
from monai.transforms import MapTransform, Randomizable


class UnifiedLabelsd(MapTransform):
    """label -> 3 channels [TC, WT, ET] using the case's own integers. Cases that only have a binary mask (``seg_ok == 0``) get that mask in all three
    channels: it is used to aim the crop and the classifier, never as a segmentation target."""

    def __call__(self, data):
        import torch
        d = dict(data)
        for key in self.key_iterator(d):
            lab = d[key]
            if not int(d.get("seg_ok", 1)):
                m = lab > 0
                d[key] = torch.cat([m, m, m], 0).float()
                continue
            ncr, ed, et = int(d.get("ncr", 1)), int(d.get("ed", 2)), int(d.get("et", 3))
            tc = (lab == ncr) | (lab == et)
            d[key] = torch.cat([tc, tc | (lab == ed), lab == et], 0).float()
        return d


class RandTumourCropd(Randomizable, MapTransform):
    """Random ``roi`` crop of image and label that, with probability ``p_tumour``, contains a randomly chosen tumour voxel (off-centre by chance)."""

    def __init__(self, keys=("image", "label"), roi=(128, 128, 128), p_tumour: float = 0.75, guide_key: str = "label"):
        MapTransform.__init__(self, keys)
        self.roi, self.p_tumour, self.guide_key = tuple(roi), float(p_tumour), guide_key

    def __call__(self, data):
        d = dict(data)
        guide = np.asarray((d[self.guide_key] > 0).any(0))
        shape = guide.shape
        room = [max(s - r, 0) for s, r in zip(shape, self.roi)]
        if self.R.random() < self.p_tumour and guide.any():
            flat = np.flatnonzero(guide)
            point = np.unravel_index(int(flat[self.R.randint(len(flat))]), shape)
            start = [int(np.clip(p - self.R.randint(r // 8, r - r // 8), 0, m)) for p, r, m in zip(point, self.roi, room)]
        else:
            start = [int(self.R.randint(m + 1)) for m in room]
        sl = (slice(None), *(slice(s, s + r) for s, r in zip(start, self.roi)))
        for key in self.key_iterator(d):
            d[key] = d[key][sl]
        return d


def build_unified_transforms(train: bool, roi=(128, 128, 128), flip_axes=(0,), *, p_tumour: float = 0.75, robust_aug: bool = True,
                             affine_prob: float = 0.2, noise_prob: float = 0.1):
    import torch
    from monai.transforms import (CastToTyped, Compose, CropForegroundd, DeleteItemsd, EnsureChannelFirstd, EnsureTyped, LoadImaged, NormalizeIntensityd,
                                  Orientationd, RandAdjustContrastd, RandAffined, RandBiasFieldd, RandFlipd, RandGaussianNoised, RandGaussianSmoothd,
                                  RandScaleIntensityd, RandShiftIntensityd, SpatialPadd)
    keys = ["image", "label"]
    det = [
        LoadImaged(keys=keys, image_only=True), EnsureChannelFirstd(keys=keys), UnifiedLabelsd(keys="label"), Orientationd(keys=keys, axcodes="RAS"),
        CropForegroundd(keys=keys, source_key="image", allow_smaller=True), NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        DeleteItemsd(keys=["foreground_start_coord", "foreground_end_coord"]),
    ]
    if not train:
        return Compose([*det, EnsureTyped(keys=keys, dtype=torch.float32)])
    extra = []
    if robust_aug:                                             # applied to the normalised image; zero background stays close to zero
        extra = [RandGaussianSmoothd(keys="image", prob=0.2, sigma_x=(0.25, 1.0), sigma_y=(0.25, 1.0), sigma_z=(0.25, 1.0)),
                 RandAdjustContrastd(keys="image", prob=0.25, gamma=(0.75, 1.4)), RandBiasFieldd(keys="image", prob=0.15, coeff_range=(0.0, 0.08))]
    return Compose([
        *det,
        SpatialPadd(keys=keys, spatial_size=roi), CastToTyped(keys=keys, dtype=(np.float16, np.uint8)),        # cached up to here
        RandTumourCropd(keys=keys, roi=roi, p_tumour=p_tumour),
        EnsureTyped(keys=keys, dtype=torch.float32),
        *[RandFlipd(keys=keys, prob=0.5, spatial_axis=a) for a in flip_axes],
        RandAffined(keys=keys, prob=affine_prob, rotate_range=(0.17, 0.17, 0.17), scale_range=(0.1, 0.1, 0.1), mode=("bilinear", "nearest"), padding_mode="zeros"),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5), RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        RandGaussianNoised(keys="image", prob=noise_prob, std=0.05),
        *extra,
    ])
