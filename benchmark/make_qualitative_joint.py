"""Qualitative thesis figures for the joint 2D U-Net on the shared split (2026-12-19).

  python make_qualitative_joint.py            grids, overlay and model comparison
THESIS_LANG=en|de selects labels and output folder. Needs results/shared_slices.csv and
~/Datasets/predictions/joint2d_shared_slices.npz (both written by evaluate_shared.py).

1. figures/<organ>/segmentation_grid_joint.png: three best and three worst test patients (per-patient mean
   DSC of the joint U-Net on the five slices); columns: slice, ground truth, prediction.
2. figures/comparison/overlay_joint.png: bladder and rectum from the one joint model on the central slice of
   three test patients (typical cases: per-patient DSC near the median for both organs).
3. figures/comparison/model_comparison_slice.png: central slice of one test CBCT with the ground truth and the
   joint U-Net, nnU-Net 2D and nnU-Net 3D outlines.
Images are pseudonymised sagittal CBCT slices; the figures stay local (thesis folders), never shared.
"""
import os

import matplotlib
import numpy as np
import pandas as pd
import SimpleITK as sitk

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from make_qualitative import ASPECT, GT_C, LABEL, MCOL, ORGAN_C, PANEL, PR_C, RAW, XLIM, outline, show  # noqa: E402,F401
from thesis_i18n import FIGROOT, num, tr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = [251, 253, 256, 259, 261]
JP = np.load(os.path.expanduser("~/Datasets/predictions/joint2d_shared_slices.npz"))
S = pd.read_csv(os.path.join(HERE, "results", "shared_slices.csv"))
NNRES = os.path.expanduser("~/Datasets/nnUNet_results/Dataset501_PelvisCBCT")
UNET = "U-Net 2D (joint)"
AV = pd.read_csv(os.path.join(HERE, "results", "area_volume_raw_shared.csv"))
_fit = pd.read_csv(os.path.join(HERE, "results", "area_volume_summary.csv")).query("organ == 'bladder'").iloc[0]
LIN_A, LIN_B = _fit.lin_a, _fit.lin_b       # V [ml] = a * mean area on the five slices [cm^2] + b (training fit)


def est_bladder(case):
    """(estimated volume from the U-Net area, reference 3D volume) in ml."""
    r = AV[(AV.organ == "bladder") & (AV.case == case)].iloc[0]
    return LIN_A * r.area_pred_cm2 + LIN_B, r.vol_gt_ml


def textbox(ax, txt, color="black", fc="white", fs=8, loc=(0.02, 0.97)):
    ax.text(*loc, txt, transform=ax.transAxes, ha="left", va="top", fontsize=fs, color=color,
            bbox=dict(boxstyle="round,pad=0.3", fc=fc, ec="none", alpha=0.85))


def vol(case, kind="img"):
    f = os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz") if kind == "img" else os.path.join(RAW, "labelsTr", f"{case}.nii.gz")
    return sitk.GetArrayFromImage(sitk.ReadImage(f))[::-1, ::-1, :]


def nn_pred(cfg, case):
    f = os.path.join(NNRES, f"nnUNetTrainer_250epochs__nnUNetPlans__{cfg}", "fold_1", "validation", f"{case}.nii.gz")
    return sitk.GetArrayFromImage(sitk.ReadImage(f))[::-1, ::-1, :] if os.path.exists(f) else None


def grid(organ):
    u = S[(S.model == UNET) & (S.organ == organ)]
    pm = u.groupby("pat_id").dsc.mean().sort_values(ascending=False)
    pats = list(pm.index[:3]) + list(pm.index[-3:][::-1])
    fig, axes = plt.subplots(6, 3, figsize=(9, 6 * 3 * PANEL + 0.8))
    k_ = LABEL[organ]
    for k, p in enumerate(pats):
        sub = u[u.pat_id == p]
        r = sub.iloc[(sub.dsc - pm[p]).abs().argsort().iloc[0]]          # the slice closest to the patient mean
        img, lab = vol(r.case), vol(r.case, "lab")
        n = COLS.index(int(r.slice))
        pr = JP[r.case][n, k_ - 1][: img.shape[0]] > 0
        for j in range(3):
            show(axes[k, j], img[:, :, int(r.slice)])
        outline(axes[k, 1], lab[:, :, int(r.slice)] == k_, GT_C)
        outline(axes[k, 2], pr, PR_C)
        axes[k, 0].set_ylabel(num(f"{p}\nDSC {pm[p]:.2f}"), rotation=0, ha="right", va="center", fontsize=8)
    for j, t in enumerate(["CBCT slice", "Ground truth", "Prediction"]):
        axes[0, j].set_title(tr(t), fontsize=9)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    f = os.path.join(FIGROOT, organ, "segmentation_grid_joint.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f, "best/worst:", pm[pats].round(3).to_dict())


def typical_cases(n=3):
    u = S[S.model == UNET].groupby(["pat_id", "case", "organ"]).dsc.mean().unstack()
    u = u.dropna()
    score = (u - u.median()).abs().sum(axis=1)
    best = score.sort_values()
    out, seen = [], set()
    for (p, c) in best.index:
        if p not in seen:
            out.append((p, c)); seen.add(p)
        if len(out) == n:
            break
    return out


def overlay():
    cases = typical_cases()
    fig, axes = plt.subplots(len(cases), 1, figsize=(6, len(cases) * 6 * PANEL + 0.5))
    for ax, (p, c) in zip(axes, cases):
        img = vol(c)
        show(ax, img[:, :, 256])
        for o, k in LABEL.items():
            outline(ax, JP[c][2, k - 1][: img.shape[0]] > 0, ORGAN_C[o], lw=1.6)
        ax.set_ylabel(p, rotation=0, ha="right", va="center", fontsize=9)
        e, g = est_bladder(c)
        textbox(ax, num(tr("est_box").format(e=f"{e:.0f}", g=f"{g:.0f}")))
    h = [plt.Line2D([], [], color=ORGAN_C[o], lw=2, label=tr(f"{o} (predicted)")) for o in LABEL]
    axes[0].legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(FIGROOT, "comparison", "overlay_joint.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f, cases)


def model_comparison():
    """A test CBCT of P133-P144 without prosthesis whose joint-U-Net rectum DSC is near the median."""
    e = S[(S.model == UNET) & (S.group == "unseen") & (~S.prosthesis) & (S.organ == "rectum")]
    e = e.groupby("case").dsc.mean()
    case = (e - e.median()).abs().idxmin()
    img, lab = vol(case), vol(case, "lab")
    preds = {"U-Net 2D": None, "nnU-Net 2D": nn_pred("2d", case), "nnU-Net 3D": nn_pred("3d_fullres", case)}
    preds = {k: v for k, v in preds.items() if k == "U-Net 2D" or v is not None}
    fig, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 4 * PANEL + 0.7))
    for ax, (name, pr) in zip(np.atleast_1d(axes), preds.items()):
        show(ax, img[:, :, 256])
        for o, k in LABEL.items():
            outline(ax, lab[:, :, 256] == k, "white", lw=1.2, ls="--")
            m = (JP[case][2, k - 1][: img.shape[0]] > 0) if pr is None else (pr[:, :, 256] == k)
            outline(ax, m, MCOL[name], lw=1.5)
        ax.set_title(name, fontsize=9)
    h = [plt.Line2D([], [], color="#666666", lw=1.2, ls="--", label=tr("ground truth"))] + \
        [plt.Line2D([], [], color=MCOL[n], lw=2, label=n) for n in preds]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(h), frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(FIGROOT, "comparison", "model_comparison_slice.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f, case)


def mockup():
    """Concept of the operator advice: a test CBCT (no prosthesis, accurate bladder) whose estimated bladder
    volume is far below the patient's median on the earlier CBCTs."""
    u = S[(S.model == UNET) & (S.organ == "bladder") & (~S.prosthesis)].groupby(["pat_id", "case"]).dsc.mean().reset_index()
    rows = []
    for p, g in u.groupby("pat_id"):
        g = g.sort_values("case")
        est = [est_bladder(c)[0] for c in g.case]
        for i in range(2, len(g)):
            m = float(np.median(est[:i]))
            if g.dsc.iloc[i] > 0.9 and m > 0:
                rows.append((est[i] / m, p, g.case.iloc[i], est[i], m))
    ratio, p, case, e, m = sorted(rows)[0]
    img = vol(case)
    fig, ax = plt.subplots(figsize=(6, 6 * PANEL + 0.9))
    show(ax, img[:, :, 256])
    for o, k in LABEL.items():
        outline(ax, JP[case][2, k - 1][: img.shape[0]] > 0, ORGAN_C[o], lw=1.8)
    ax.set_title(tr("mock_title"), fontsize=10, loc="left")
    textbox(ax, tr("mock_warn"), color="white", fc="#c0392b", fs=10)
    ax.text(0.0, -0.03, tr("mock_body").format(e=f"{e:.0f}", m=f"{m:.0f}"), transform=ax.transAxes, ha="left",
            va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#fdecea", ec="#c0392b"))
    ax.text(0.99, 0.02, tr("mock_note"), transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            color="white", style="italic")
    h = [plt.Line2D([], [], color=ORGAN_C[o], lw=2, label=tr(f"{o} (predicted)")) for o in LABEL]
    ax.legend(handles=h, loc="upper right", bbox_to_anchor=(1.0, -0.02), ncol=1, frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(FIGROOT, "comparison", "console_mockup.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f, case, round(e), round(m), round(ratio, 2))


if __name__ == "__main__":
    for o in LABEL:
        grid(o)
    overlay()
    model_comparison()
    mockup()
