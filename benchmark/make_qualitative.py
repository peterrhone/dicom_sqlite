"""Qualitative thesis figures for the retrained 2D U-Net (and the model comparison).

1. figures/<organ>/segmentation_grid_v2.png: three best and three worst hold-out patients
   (per-patient mean DSC on the thesis DB slices); columns: slice, ground truth, prediction.
2. figures/comparison/overlay_combined_v2.png: both models on the same slice (P031, P051, P060).
3. figures/comparison/model_comparison_slice.png: one medial slice of an unseen test CBCT
   with the ground truth and the U-Net 2D, nnU-Net 2D and nnU-Net 3D outlines.

Images shown are pseudonymised sagittal CBCT slices of the same kind as already in the thesis.
"""
import os
import sqlite3

import matplotlib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from skimage import measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.environ.setdefault("UNET_MODELS", os.path.expanduser("~/Datasets/unet2d_v2"))
os.environ.setdefault("UNET_TAG", "custom2d_v2")
from evaluate_custom2d import (THESIS_DB, VAL, NORM, RAW, SLICES, LABEL, load, predict)  # noqa: E402
from metrics import all_metrics  # noqa: E402

from thesis_i18n import FIGROOT, num, tr  # noqa: E402

THESIS = FIGROOT   # thesis_<lang>/figures; THESIS_LANG=en|de
ASPECT = 1.98849 / 0.90802          # physical aspect of a sagittal pixel (rows are 1.99 mm, columns 0.91 mm)
XLIM = (110, 440)                   # crop couch and air; contours keep full-image coordinates
PANEL = 88 * ASPECT / (XLIM[1] - XLIM[0])   # height/width of one cropped panel
GT_C, PR_C = "#00b894", "#f47230"
MCOL = {"U-Net 2D": "#257de0", "nnU-Net 2D": "#f47230", "nnU-Net 3D": "#6a4ce2"}
ORGAN_C = {"bladder": "#f2c12e", "rectum": "#257de0"}


def show(ax, img):
    lo, hi = np.percentile(img, [1, 99.5])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect=ASPECT, interpolation="bilinear")
    ax.set_xlim(*XLIM)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def outline(ax, mask, color, lw=1.4, ls="-"):
    for c in measure.find_contours(mask.astype(float), 0.5):
        ax.plot(c[:, 1], c[:, 0], color=color, lw=lw, ls=ls)


def db_records(organ):
    con = sqlite3.connect(THESIS_DB.format(o=organ))
    q = con.execute("SELECT pat_id, cbct_id, sag_slice_idx, cbct_image, cbct_mask, img_height, img_width "
                    "FROM dicom WHERE structure_id=?", (organ,)).fetchall()
    recs = [(p, c, s, np.frombuffer(a, np.uint16).reshape(h, w), np.frombuffer(b, np.uint8).reshape(h, w) > 0)
            for p, c, s, a, b, h, w in q if (h, w) == (88, 512)]
    return [r for r in recs if r[4].any()]


def grid(organ, model):
    recs = [r for r in db_records(organ) if r[0] in VAL[organ]]
    pred = predict(model, np.stack([r[3] / NORM for r in recs]))
    d = pd.DataFrame([{"pat": r[0], "i": i, "dsc": all_metrics(pr, r[4], (1.98849, 0.90802))["dsc"]}
                      for i, (r, pr) in enumerate(zip(recs, pred))])
    pm = d.groupby("pat").dsc.mean().sort_values(ascending=False)
    pats = list(pm.index[:3]) + list(pm.index[-3:][::-1])
    fig, axes = plt.subplots(6, 3, figsize=(9, 6 * 3 * PANEL + 0.8))
    for k, p in enumerate(pats):
        sub = d[d.pat == p]
        i = int(sub.iloc[(sub.dsc - pm[p]).abs().argsort().iloc[0]].i)
        img, gt, pr = recs[i][3], recs[i][4], pred[i]
        for j in range(3):
            show(axes[k, j], img)
        outline(axes[k, 1], gt, GT_C)
        outline(axes[k, 2], pr, PR_C)
        axes[k, 0].set_ylabel(num(f"{p}\nDSC {pm[p]:.2f}"), rotation=0, ha="right", va="center", fontsize=8)
    for j, t in enumerate(["CBCT slice", "Ground truth", "Prediction"]):
        axes[0, j].set_title(tr(t), fontsize=9)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    f = os.path.join(THESIS, organ, "segmentation_grid_v2.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f, "best:", pats[:3], "worst:", pats[3:], pm[pats].round(3).to_dict())
    return pm


def overlay(models, pats=("P031", "P051", "P060")):
    recs = {o: db_records(o) for o in models}
    fig, axes = plt.subplots(len(pats), 1, figsize=(6, len(pats) * 6 * PANEL + 0.5))
    for ax, p in zip(axes, pats):
        # the medial slice 256 of the first CBCT of this patient that has both organs
        cb = sorted({r[1] for r in recs["bladder"] if r[0] == p and r[2] == 256} &
                    {r[1] for r in recs["rectum"] if r[0] == p and r[2] == 256})[0]
        img = [r for r in recs["bladder"] if r[1] == cb and r[2] == 256][0][3]
        show(ax, img)
        for o, m in models.items():
            outline(ax, predict(m, (img / NORM)[None])[0], ORGAN_C[o], lw=1.6)
        ax.set_ylabel(p, rotation=0, ha="right", va="center", fontsize=9)
    h = [plt.Line2D([], [], color=ORGAN_C[o], lw=2, label=tr(f"{o} (predicted)")) for o in models]
    axes[0].legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(THESIS, "comparison", "overlay_combined_v2.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f)


def model_comparison(case=None):
    """One medial slice; 2D U-Net, nnU-Net 2D and 3D outlines vs ground truth, both organs."""
    preds = {"U-Net 2D": "custom2d_v2", "nnU-Net 2D": "nnunet_2d", "nnU-Net 3D": "nnunet_3d"}
    pdir = os.path.expanduser("~/Datasets/predictions")
    avail = {k: v for k, v in preds.items() if os.path.isdir(os.path.join(pdir, v))}
    if case is None:   # an unseen-patient CBCT without prosthesis whose 3D DSC is near the median for nnU-Net 3D
        e = pd.read_csv(os.path.join(os.path.dirname(__file__), "results", "per_cbct_slices.csv"))
        e = e[(e.group == "unseen") & (~e.prosthesis) & (e.model == "custom2d_v2")]
        r = e[e.organ == "rectum"]
        case = r.iloc[(r.dsc - r.dsc.median()).abs().argsort().iloc[0]].case
    img = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz")))[::-1, ::-1, :]
    lab = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{case}.nii.gz")))[::-1, ::-1, :]
    s = 256
    fig, axes = plt.subplots(1, len(avail), figsize=(4 * len(avail), 4 * PANEL + 0.7))
    axes = np.atleast_1d(axes)
    for ax, (name, d) in zip(axes, avail.items()):
        pr = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(pdir, d, f"{case}.nii.gz")))[::-1, ::-1, :]
        show(ax, img[:, :, s])
        for o, lv in LABEL.items():
            outline(ax, lab[:, :, s] == lv, "white", lw=1.2, ls="--")
            outline(ax, pr[:, :, s] == lv, MCOL[name], lw=1.5)
        ax.set_title(name, fontsize=9)
    h = [plt.Line2D([], [], color="#666666", lw=1.2, ls="--", label=tr("ground truth"))] + \
        [plt.Line2D([], [], color=MCOL[n], lw=2, label=n) for n in avail]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(h), frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(THESIS, "comparison", "model_comparison_slice.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f, case)


def filling_variation(full="PELV_P059_06", small="PELV_P059_04", s=256):
    """Same patient, two fractions: full bladder / empty rectum vs small bladder / gas-filled rectum.
    Chosen from all 787 CBCTs as the pair with the largest bladder change plus rectal gas
    (P059: bladder 585 vs 292 ml, rectal gas 1 vs 37 ml)."""
    vox = 1.98849 * 0.90802 ** 2 / 1000
    fig, axes = plt.subplots(1, 2, figsize=(8, 4 * PANEL + 0.7))
    for ax, case in zip(axes, (full, small)):
        img = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz")))[::-1, ::-1, :]
        lab = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{case}.nii.gz")))[::-1, ::-1, :]
        show(ax, img[:, :, s])
        for o, lv in LABEL.items():
            outline(ax, lab[:, :, s] == lv, ORGAN_C[o], lw=1.5)
        vb, vr = (lab == 1).sum() * vox, (lab == 2).sum() * vox
        ax.set_title(f"{tr('Fraction')} {int(case.split('_')[-1])}: {tr('bladder')} {vb:.0f} ml, "
                     f"{tr('rectum')} {vr:.0f} ml", fontsize=9)
    h = [plt.Line2D([], [], color=ORGAN_C[o], lw=2, label=tr(o)) for o in LABEL]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(THESIS, "comparison", "filling_variation.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "filling":
        filling_variation()
        sys.exit()
    models = {o: load(o) for o in ("bladder", "rectum")}
    for o in models:
        grid(o, models[o])
    overlay(models)
    model_comparison(sys.argv[1] if len(sys.argv) > 1 else None)
