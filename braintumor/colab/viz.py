"""Figures: training curves, dataset inspection and qualitative predictions (all saved to Drive by the caller's ``out_path``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import MODALITIES, REGIONS

# label colours used everywhere (and in the legends): necrotic/non-enhancing core, oedema, enhancing tumour
LABEL_COLORS = {"NCR (necrotic / non-enhancing core)": "#d7191c", "ED (peritumoral oedema)": "#1a9641", "ET (enhancing tumour)": "#ffd92f"}
MOD_TITLES = {"t1": "T1 (t1n)", "t1ce": "T1ce (t1c)", "t2": "T2 (t2w)", "flair": "FLAIR (t2f)"}


def _plt():
    import matplotlib
    if "agg" not in matplotlib.get_backend().lower() and not _in_notebook():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


def _legend(ax, loc="lower center", ncol=3):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, edgecolor="k", label=n) for n, c in LABEL_COLORS.items()], loc=loc, ncol=ncol, fontsize=8, frameon=True)


def label_rgba(lab2d: np.ndarray, ncr: int, ed: int, et: int, alpha: float = 0.55) -> np.ndarray:
    from matplotlib.colors import to_rgba
    out = np.zeros((*lab2d.shape, 4), np.float32)
    for val, col in ((ed, "#1a9641"), (ncr, "#d7191c"), (et, "#ffd92f")):
        out[lab2d == val] = to_rgba(col, alpha)
    return out


def best_axial_slice(wt: np.ndarray) -> int:
    area = wt.reshape(-1, wt.shape[-1]).sum(0)
    return int(area.argmax()) if area.max() > 0 else wt.shape[-1] // 2


def _show(ax, img2d, title, overlay=None):
    ax.imshow(np.rot90(img2d), cmap="gray", interpolation="nearest")
    if overlay is not None:
        ax.imshow(np.rot90(overlay), interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_training_curves(history_csv: str | Path, out_path: str | Path, title: str = "") -> Path:
    import pandas as pd
    plt = _plt()
    df = pd.read_csv(history_csv)
    val = df.dropna(subset=["val_dice_mean"]) if "val_dice_mean" in df else df.iloc[0:0]
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
    ax = ax.ravel()
    ax[0].plot(df.epoch, df.train_loss, label="train loss")
    if len(val):
        ax[0].plot(val.epoch, val.val_loss, "o-", label="validation loss")
    ax[0].set(title="Loss (Dice + BCE)", xlabel="epoch")
    ax[0].legend()
    if len(val):
        for r in REGIONS:
            ax[1].plot(val.epoch, val[f"val_dice_{r}"], "o-", ms=3, label=r, alpha=0.8)
        ax[1].plot(val.epoch, val.val_dice_mean, "k--", lw=2, label="mean")
        b = val.loc[val.val_dice_mean.idxmax()]
        ax[1].axvline(b.epoch, color="gray", ls=":")
        ax[1].annotate(f"best {b.val_dice_mean:.4f}\n@ epoch {int(b.epoch)}", (b.epoch, b.val_dice_mean), textcoords="offset points", xytext=(6, -28), fontsize=9)
        ax[1].legend()
    ax[1].set(title="Validation Dice (BraTS empty-region convention)", xlabel="epoch", ylim=(0, 1))
    ax[2].plot(df.epoch, df.lr, color="tab:purple")
    ax[2].set(title="Learning rate (used in the epoch)", xlabel="epoch", yscale="log")
    ax[3].plot(df.epoch, df.epoch_seconds / 60, label="epoch")
    ax[3].plot(df.epoch, df.train_seconds / 60, label="train")
    ax[3].set(title="Epoch duration (min)", xlabel="epoch")
    ax[3].legend()
    if "gpu_peak_alloc_gb" in df and df.gpu_peak_alloc_gb.notna().any():
        ax[4].plot(df.epoch, df.gpu_peak_alloc_gb, label="peak allocated")
        ax[4].plot(df.epoch, df.gpu_peak_reserved_gb, label="peak reserved")
        ax[4].set(title="GPU memory (GB)", xlabel="epoch")
        ax[4].legend()
    else:
        ax[4].text(0.5, 0.5, "no GPU memory recorded", ha="center")
        ax[4].axis("off")
    if len(val):
        for r in REGIONS:
            ax[5].plot(val.epoch, val[f"val_precision_{r}"], "-", label=f"precision {r}")
            ax[5].plot(val.epoch, val[f"val_recall_{r}"], "--", label=f"recall {r}")
        ax[5].legend(fontsize=7, ncol=2)
    ax[5].set(title="Validation precision / recall (patient mean)", xlabel="epoch", ylim=(0, 1))
    done = int(df.epoch.max()) if len(df) else 0
    fig.suptitle(f"{title}  -  {done} epochs, {df.epoch_seconds.sum() / 3600:.2f} h of training recorded" if title else "", fontsize=12)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    _show_or_close(plt, fig)
    return out


def _show_or_close(plt, fig) -> None:
    if _in_notebook():
        plt.show()
    plt.close(fig)


def plot_dataset_samples(items: list[dict], out_path: str | Path, n: int = 3, seed: int = 0) -> Path:
    """Raw files straight from disk: the four modalities and the label overlay (orientation as stored in the file)."""
    import nibabel as nib
    plt = _plt()
    rng = np.random.default_rng(seed)
    pick = [items[i] for i in rng.choice(len(items), size=min(n, len(items)), replace=False)]
    fig, axes = plt.subplots(len(pick), 5, figsize=(17, 3.6 * len(pick)), squeeze=False)
    for r, it in enumerate(pick):
        seg = np.rint(np.asarray(nib.load(it["label"]).dataobj)).astype(np.int16)
        z = best_axial_slice(seg > 0)
        for c, (m, f) in enumerate(zip(MODALITIES, it["image"])):
            vol = np.asarray(nib.load(f).dataobj[..., z], dtype=np.float32)
            _show(axes[r, c], vol, f"{it['id']}\n{MOD_TITLES[m]}" if c == 0 else MOD_TITLES[m])
        _show(axes[r, 4], np.asarray(nib.load(it["image"][1]).dataobj[..., z], dtype=np.float32), "ground truth on T1ce",
              label_rgba(seg[..., z], it["ncr"], it["ed"], it["et"]))
    _legend(axes[-1, 4], loc="upper center", ncol=1)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    _show_or_close(plt, fig)
    return out


def plot_prediction_grid(samples: list[dict], out_path: str | Path, titles: list[str] | None = None) -> Path:
    """samples from ``evaluation.predict_case``: per row  T1ce | FLAIR | ground truth | prediction | whole-tumour error map (false positive / false negative).

    Images are shown on the model's working grid (RAS, foreground-cropped, z-scored per channel), axial slice with the largest ground-truth tumour area."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    from .evaluation import labels_from_regions
    plt = _plt()
    fig, axes = plt.subplots(len(samples), 5, figsize=(17, 3.6 * len(samples)), squeeze=False)
    for r, s in enumerate(samples):
        gt, pred = s["gt"], s["pred"]                                    # (3, X, Y, Z) bool [TC, WT, ET]
        z = best_axial_slice(gt[1])
        gl = labels_from_regions(gt, s["ncr"], s["ed"], s["et"])[..., z]
        pl = labels_from_regions(pred, s["ncr"], s["ed"], s["et"])[..., z]
        t1ce, flair = s["image"][1][..., z], s["image"][3][..., z]
        err = np.zeros((*gl.shape, 4), np.float32)
        fp, fn = pred[1][..., z] & ~gt[1][..., z], gt[1][..., z] & ~pred[1][..., z]
        err[pred[1][..., z] & gt[1][..., z]] = to_rgba("#bdbdbd", 0.35)
        err[fp] = to_rgba("#d01c8b", 0.85)
        err[fn] = to_rgba("#2c7bb6", 0.85)
        label = titles[r] if titles else s["id"]
        _show(axes[r, 0], t1ce, f"{label}\nT1ce")
        _show(axes[r, 1], flair, "FLAIR")
        _show(axes[r, 2], t1ce, "ground truth", label_rgba(gl, s["ncr"], s["ed"], s["et"]))
        _show(axes[r, 3], t1ce, "model prediction", label_rgba(pl, s["ncr"], s["ed"], s["et"]))
        _show(axes[r, 4], t1ce, "whole-tumour agreement", err)
    _legend(axes[-1, 2], loc="lower center", ncol=1)
    axes[-1, 4].legend(handles=[Patch(facecolor="#bdbdbd", label="agreement"), Patch(facecolor="#d01c8b", label="false positive"), Patch(facecolor="#2c7bb6", label="false negative")],
                       loc="lower center", fontsize=8, frameon=True)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    _show_or_close(plt, fig)
    return out
