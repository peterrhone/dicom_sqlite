"""Figures for the introduction, methods and results chapters.

  python make_methods_figures.py [five|split|augment|metrics|volumes|all]

five     comparison/five_slices.png       axial overview + the five medial sagittal slices of one
                                           typical CBCT (PELV_P123_05: median bladder and rectum volume)
split    comparison/patient_split.png     shared patient-level split (no patient data)
augment  comparison/augmentation.png      one training slice and its five augmented versions
metrics  comparison/metrics_schematic.png DSC, precision/recall, HD/HD95 and surface DSC on synthetic shapes
volumes  comparison/organ_volumes.png     reference organ volume per CBCT, training vs test
THESIS_LANG=en|de selects labels and output folder.
"""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import ndimage  # noqa: E402

from make_qualitative import ASPECT, LABEL, ORGAN_C, RAW, XLIM, outline, show  # noqa: E402
from thesis_i18n import FIGROOT, LANG, num, tr  # noqa: E402

OUT = os.path.join(FIGROOT, "comparison")
COLS = {"bladder": [251, 253, 256, 259, 261], "rectum": [254, 255, 256, 257, 258]}
EXAMPLE = "PELV_P123_05"


def save(fig, name):
    f = os.path.join(OUT, name)
    fig.savefig(f, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f)


def five_slices(case=EXAMPLE):
    img = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz")))
    lab = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{case}.nii.gz")))
    vol, lv = img[::-1, ::-1, :], lab[::-1, ::-1, :]          # display orientation used in the thesis
    z = int(np.argmax((lv == 1).sum(axis=(1, 2)) + (lv == 2).sum(axis=(1, 2))))   # axial slice with most organ
    fig = plt.figure(figsize=(10, 3.3))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.25, 1, 1, 1, 1, 1], wspace=0.04)
    ax = fig.add_subplot(gs[0])
    ax_img = vol[z]
    lo, hi = np.percentile(ax_img, [1, 99.5])
    ax.imshow(ax_img, cmap="gray", vmin=lo, vmax=hi)
    for o, v in LABEL.items():
        outline(ax, lv[z] == v, ORGAN_C[o], lw=1.0)
    for c in COLS["bladder"]:
        ax.axvline(c, color="#f47230", lw=0.6)
    ax.set_xlim(130, 400); ax.set_ylim(420, 120)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(tr("Axial slice, five sagittal planes"), fontsize=8)
    mm = {251: "-4.5", 253: "-2.7", 256: "0", 259: "+2.7", 261: "+4.5"}
    for k, c in enumerate(COLS["bladder"]):
        a = fig.add_subplot(gs[k + 1])
        show(a, vol[:, :, c])
        for o, v in LABEL.items():
            outline(a, lv[:, :, c] == v, ORGAN_C[o], lw=1.0)
        a.set_title(f"{num(mm[c])} mm", fontsize=8)
    h = [plt.Line2D([], [], color=ORGAN_C[o], lw=2, label=tr(o)) for o in LABEL]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=8)
    save(fig, "five_slices.png")


def patient_split():
    """Shared patient-level split (2026-12-19): one bar per model family."""
    sp = json.load(open(os.path.expanduser("~/Datasets/joint2d/split_joint.json")))
    unseen = [p for p in sp["test"] if int(p[1:]) >= 133]
    n_fit, n_val, n_t1, n_t2 = len(sp["fit"]), len(sp["internal_val"]), len(sp["test"]) - len(unseen), len(unseen)
    C = {"fit": "#257de0", "val": "#6a4ce2", "t1": "#f47230", "t2": "#c2410c"}
    rows = [("nnU-Net 2D / 3D", [(n_fit + n_val, C["fit"]), (n_t1, C["t1"]), (n_t2, C["t2"])]),
            ("2D U-Net", [(n_fit, C["fit"]), (n_val, C["val"]), (n_t1, C["t1"]), (n_t2, C["t2"])])]
    fig, ax = plt.subplots(figsize=(8, 1.9))
    for y, (_, segs) in enumerate(rows):
        x = 0
        for n, c in segs:
            ax.barh(y, n, left=x, color=c, edgecolor="white", linewidth=2, height=0.6)
            ax.text(x + n / 2, y, str(n), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            x += n
    ax.set_yticks([0, 1], [tr(r[0]) for r in rows])
    ax.set_xlabel(tr("Patients"))
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [Patch(color=C["fit"], label=tr("Training")), Patch(color=C["val"], label=tr("Internal validation")),
         Patch(color=C["t1"], label=tr("Test, P001–P132")), Patch(color=C["t2"], label=tr("Test, P133–P144"))]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8)
    save(fig, "patient_split.png")


def augmentation():
    """One fit slice of the joint dataset with bladder and rectum outlines, and five augmentations made with
    the same transforms as the joint U-Net training (joint_unet_training.ipynb), each shown on its own."""
    import sqlite3

    import torch
    import torch.nn.functional as F
    sp = json.load(open(os.path.expanduser("~/Datasets/joint2d/split_joint.json")))
    con = sqlite3.connect(os.path.expanduser("~/Datasets/joint2d/images_joint.sqlite"))
    pat = sorted(sp["fit"])[len(sp["fit"]) // 2]
    rows = con.execute("SELECT cbct_id, sag_slice_idx, structure_id, cbct_image, cbct_mask, img_height, img_width "
                       "FROM dicom WHERE pat_id=? AND sag_slice_idx=256 ORDER BY cbct_id", (pat,)).fetchall()
    cb = rows[0][0]
    rr = {r[2]: r for r in rows if r[0] == cb}
    h, w = rr["bladder"][5], rr["bladder"][6]
    img = np.frombuffer(rr["bladder"][3], np.uint16).reshape(h, w) / 8000.0
    m = np.stack([np.frombuffer(rr[o][4], np.uint8).reshape(h, w) for o in ("bladder", "rectum")])

    def warp(ang=0.0, shear=0.0, sc=1.0, tx=0.0, ty=0.0):
        a = np.deg2rad(ang)
        th = torch.tensor([[[np.cos(a) / sc, -np.sin(a) / sc + shear, tx], [np.sin(a) / sc, np.cos(a) / sc, ty]]],
                          dtype=torch.float32)
        x = torch.from_numpy(img[None, None].astype(np.float32)); y = torch.from_numpy(m[None].astype(np.float32))
        g = F.affine_grid(th, x.shape, align_corners=False)
        return (F.grid_sample(x, g, align_corners=False)[0, 0].numpy(),
                F.grid_sample(y, g, mode="nearest", align_corners=False)[0].numpy() > 0.5)

    rng = np.random.default_rng(1)
    items = [((img, m), "Original"), (warp(ang=8), "Rotation 8°"), (warp(shear=0.1, sc=1.1), "Shear + scaling"),
             (warp(tx=0.05, ty=-0.05), "Translation"), ((img * 1.1 + 0.02, m), "Brightness / contrast"),
             ((img + rng.normal(0, 0.03, img.shape), m), "Gaussian noise")]
    fig, axes = plt.subplots(2, 3, figsize=(9, 2 * 88 * ASPECT / (XLIM[1] - XLIM[0]) * 3 + 0.6))
    for ax, ((im, mm), t_) in zip(axes.ravel(), items):
        ax.imshow(im, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5), aspect=ASPECT,
                  interpolation="bilinear")
        ax.set_xlim(*XLIM); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        outline(ax, mm[0], ORGAN_C["bladder"], lw=1.2)
        outline(ax, mm[1], ORGAN_C["rectum"], lw=1.2)
        ax.set_title(tr(t_), fontsize=9)
    fig.tight_layout()
    save(fig, "augmentation.png")


def _blob(cx, cy, rx, ry, n=200, wobble=0.0, seed=0):
    yy, xx = np.mgrid[0:n, 0:n]
    th = np.arctan2(yy - cy, xx - cx)
    r = 1 + wobble * np.sin(3 * th + seed)
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= r ** 2


def _boundary(m):
    return m & ~ndimage.binary_erosion(m)


def metrics_schematic():
    G = _blob(95, 100, 55, 42)
    P = _blob(103, 97, 53, 41, wobble=0.04, seed=1)
    P[60:68, 160:168] = True                         # small false-positive island -> drives HD
    cg, cp, ci = "#f2c12e", "#257de0", "#2a9d5b"
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    ext = (0, 200, 200, 0)
    # 1 DSC
    a = axes[0]
    rgb = np.ones((200, 200, 3))
    rgb[G & ~P] = matplotlib.colors.to_rgb(cg); rgb[P & ~G] = matplotlib.colors.to_rgb(cp)
    rgb[G & P] = matplotlib.colors.to_rgb(ci)
    a.imshow(rgb)
    dsc = 2 * (G & P).sum() / (G.sum() + P.sum())
    a.set_title(f"DSC = 2|P∩G| / (|P|+|G|) = {num(f'{dsc:.2f}')}", fontsize=8)
    a.legend(handles=[Patch(color=cg, label=tr("ground truth only (FN)")), Patch(color=cp, label=tr("prediction only (FP)")),
                      Patch(color=ci, label=tr("overlap (TP)"))], loc="upper center", bbox_to_anchor=(0.5, 0.02),
             fontsize=6.5, frameon=False, ncol=1)
    # 2 precision / recall
    a = axes[1]
    a.imshow(rgb)
    prec, rec = (G & P).sum() / P.sum(), (G & P).sum() / G.sum()
    a.set_title(f"{tr('Precision')} = TP/(TP+FP) = {num(f'{prec:.2f}')}\n{tr('Recall')} = TP/(TP+FN) = {num(f'{rec:.2f}')}",
                fontsize=8)
    # 3 HD / HD95
    a = axes[2]
    bg, bp = _boundary(G), _boundary(P)
    dtg = ndimage.distance_transform_edt(~bg)
    dtp = ndimage.distance_transform_edt(~bp)
    a.contour(G, [0.5], colors=[cg], linewidths=1.6)
    a.contour(P, [0.5], colors=[cp], linewidths=1.6)
    py, px = np.where(bp)
    d = dtg[py, px]
    i = np.argmax(d)
    gy, gx = np.where(bg)
    j = np.argmin((gy - py[i]) ** 2 + (gx - px[i]) ** 2)
    a.annotate("", xy=(gx[j], gy[j]), xytext=(px[i], py[i]), arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.4))
    all_d = np.concatenate([d, dtp[gy, gx]])
    a.text(px[i] - 30, py[i] - 8, f"HD = {num(f'{all_d.max():.0f}')} px", fontsize=7.5, color="#c0392b")
    a.set_title(f"HD = {tr('largest boundary distance')}\nHD95 = {tr('95th percentile')} = {num(f'{np.percentile(all_d, 95):.0f}')} px",
                fontsize=8)
    # 4 surface DSC
    a = axes[3]
    tau = 6
    ok_p, ok_g = d <= tau, dtp[gy, gx] <= tau
    a.contour(G, [0.5], colors=["#cccccc"], linewidths=4)
    a.scatter(px[ok_p], py[ok_p], s=1.2, color=ci)
    a.scatter(px[~ok_p], py[~ok_p], s=1.2, color="#c0392b")
    a.scatter(gx[ok_g], gy[ok_g], s=1.2, color=ci)
    a.scatter(gx[~ok_g], gy[~ok_g], s=1.2, color="#c0392b")
    sd = (ok_p.sum() + ok_g.sum()) / (len(ok_p) + len(ok_g))
    a.set_title(f"sDSC$_\\tau$ = {num(f'{sd:.2f}')} (τ = {tau} px)", fontsize=8)
    a.legend(handles=[Patch(color=ci, label=tr("boundary within τ")), Patch(color="#c0392b", label=tr("boundary beyond τ"))],
             loc="upper center", bbox_to_anchor=(0.5, 0.02), fontsize=6.5, frameon=False)
    for a in axes:
        a.set_xlim(20, 190); a.set_ylim(175, 35); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    h = [plt.Line2D([], [], color=cg, lw=2, label=tr("Ground truth") + " G"),
         plt.Line2D([], [], color=cp, lw=2, label=tr("Prediction") + " P")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "metrics_schematic.png")


def organ_volumes():
    """Reference organ volume per CBCT, training (111 patients) vs test (30 patients)."""
    c = pd.read_csv(os.path.join(RAW, "cases.csv")).dropna(subset=["case"])
    test = set(pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "shared_slices.csv")).pat_id)
    c["set"] = np.where(c.pat_id.isin(test), "test", "train")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    rng = np.random.RandomState(0)
    for ax, o in zip(axes, ("bladder", "rectum")):
        data = [c[c.set == g][f"{o}_ml"].values for g in ("train", "test")]
        bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.5))
        for bx, alpha in zip(bp["boxes"], (0.75, 0.35)):
            bx.set_facecolor(ORGAN_C[o]); bx.set_alpha(alpha)
        for k, d in enumerate(data, 1):
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(d)), d, s=4, color="#555555", alpha=0.35, lw=0)
            ax.text(k + 0.3, np.median(d), num(f"{np.median(d):.0f}"), ha="left", va="center", fontsize=8)
        n = [c[c.set == g].pat_id.nunique() for g in ("train", "test")]
        ax.set_xticks([1, 2], [f"{tr('Training')}\n({n[0]} {tr('patients')},\n{len(data[0])} CBCTs)",
                               f"{tr('Test')}\n({n[1]} {tr('patients')},\n{len(data[1])} CBCTs)"], fontsize=8)
        ax.set_title(tr(o.capitalize()), fontsize=9)
        ax.set_ylabel(tr("Reference volume [ml]"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "organ_volumes.png")
    print(c.groupby("set")[["bladder_ml", "rectum_ml"]].median().round(0))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"five": five_slices, "split": patient_split, "augment": augmentation,
           "metrics": metrics_schematic, "volumes": organ_volumes}
    for k, f in fns.items():
        if what in (k, "all"):
            f()
