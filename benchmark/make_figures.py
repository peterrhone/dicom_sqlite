"""Thesis figures and LaTeX tables for the 2D-vs-3D / nnU-Net comparison.

Reads benchmark/results/*.csv and writes to thesis_<lang>/figures/comparison/ (*.pdf, *.png and
tables_comparison.tex). THESIS_LANG=en|de selects the language (see thesis_i18n.py).
Only aggregate charts here; the qualitative figure (make_qualitative.py) shows CBCT slices.
"""
import glob
import os

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
from thesis_i18n import FIGROOT, LANG, num, setup_matplotlib, tr  # noqa: E402

setup_matplotlib()
FIG = os.path.join(FIGROOT, "comparison")
os.makedirs(FIG, exist_ok=True)

# validated default categorical slots (light mode), fixed order per model
MODELS = {  # key (model column of evaluate_shared.py): (label, colour)
    "U-Net 2D (joint)": ("U-Net 2D", "#257de0"),   # joint bladder+rectum U-Net, shared split
    "nnU-Net 2D": ("nnU-Net 2D", "#f47230"),
    "nnU-Net 3D": ("nnU-Net 3D", "#00b894"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PROSTHESIS = {"P040", "P057", "P059", "P061", "P063", "P069", "P070", "P085", "P093", "P111", "P118", "P125",
              "P127", "P132", "P141", "P143", "P144"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def load(kind):
    """Shared-split results of evaluate_shared.py (kind: slices | 3d)."""
    f = os.path.join(RES, f"shared_{kind}.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    d = d[d.model.isin(MODELS)]
    # common case set: every model must have the case
    n_models = d.model.nunique()
    ok = d.groupby(["organ", "case"]).model.nunique()
    keep = ok[ok == n_models].index
    d = d.set_index(["organ", "case"]).loc[keep].reset_index()
    d["prosthesis"] = d.pat_id.isin(PROSTHESIS)
    return d


def per_cbct(d):
    cols = [k for k in ["dsc", "sdsc_2mm", "sdsc_3mm", "precision", "recall", "hd_mm", "hd95_mm", "msd_mm", "hd_px_thesis",
                        "vol_pred_ml", "vol_gt_ml"] if k in d]
    return d.groupby(["model", "organ", "group", "case", "pat_id", "prosthesis"], as_index=False)[cols].mean()


def boxpanel(ax, d, metric, organ, ylabel):
    ms = [m for m in MODELS if m in d.model.unique()]
    data = [d[(d.model == m) & (d.organ == organ)][metric].dropna().values for m in ms]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=INK2),
                    capprops=dict(color=INK2), boxprops=dict(linewidth=0))
    for patch, m in zip(bp["boxes"], ms):
        patch.set_facecolor(MODELS[m][1])
        patch.set_alpha(0.85)
    rng = np.random.default_rng(0)
    for i, v in enumerate(data):
        ax.scatter(i + 1 + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color=INK2, alpha=0.35, linewidths=0)
    ax.set_xticks(range(1, len(ms) + 1), [tr(MODELS[m][0]).replace(" (", "\n(") for m in ms])
    ax.set_ylabel(tr(ylabel))
    ax.set_title(tr(organ.capitalize()), color=INK, fontsize=10, loc="left")
    ax.grid(axis="x", visible=False)


def fig_metrics(kind, title_suffix):
    d = load(kind)
    if d is None:
        return None
    c = per_cbct(d)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for j, organ in enumerate(["bladder", "rectum"]):
        boxpanel(axes[0, j], c, "dsc", organ, "DSC")
        boxpanel(axes[1, j], c, "hd95_mm", organ, "HD95 [mm]")
        axes[0, j].set_ylim(0, 1.0)
    fig.suptitle(tr(f"Segmentation accuracy per CBCT, {title_suffix}"), x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, f"metrics_{kind}")
    return c


def fmt(v):
    return num(f"{np.mean(v):.2f} $\\pm$ {np.std(v):.2f}") if len(v) else "--"


def table(c, kind, caption, label):
    ms = [m for m in MODELS if m in c.model.unique()]
    lines = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             rf"\textbf{{{tr('Organ')}}} & \textbf{{{tr('Model')}}} & \textbf{{DSC}} & \textbf{{sDSC\textsubscript{{2\,mm}}}} & \textbf{{HD95 [mm]}} & \textbf{{HD [mm]}} & "
             r"\textbf{MSD [mm]} & \textbf{$n$} \\", r"\midrule"]
    for organ in ["bladder", "rectum"]:
        for i, m in enumerate(ms):
            s = c[(c.model == m) & (c.organ == organ)]
            lines.append(f"{tr(organ.capitalize()) if i == 0 else ''} & {tr(MODELS[m][0])} & {fmt(s.dsc)} & {fmt(s.sdsc_2mm)} & "
                         f"{fmt(s.hd95_mm.dropna())} & {fmt(s.hd_mm.dropna())} & {fmt(s.msd_mm.dropna())} & {len(s)} \\\\")
        lines.append(r"\midrule" if organ == "bladder" else r"\bottomrule")
    lines += [r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(lines)


def subgroup_table(c):
    ms = [m for m in MODELS if m in c.model.unique()]
    lines = []
    lines += [r"\begin{table}[H]", r"\centering", r"\small", r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
              rf"& & \multicolumn{{2}}{{c}}{{\textbf{{{tr('Without hip prosthesis')}}}}} & \multicolumn{{2}}{{c}}{{\textbf{{{tr('With hip prosthesis')}}}}} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"\textbf{Organ} & \textbf{Model} & \textbf{DSC} & \textbf{HD95 [mm]} & \textbf{DSC} & \textbf{HD95 [mm]} \\",
              r"\midrule"]
    for organ in ["bladder", "rectum"]:
        for i, m in enumerate(ms):
            row = [organ.capitalize() if i == 0 else "", MODELS[m][0]]
            for g in [False, True]:
                s = c[(c.model == m) & (c.organ == organ) & (c.prosthesis == g)]
                row += [fmt(s.dsc), fmt(s.hd95_mm.dropna())]
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\midrule" if organ == "bladder" else r"\bottomrule")
    n_p = c[c.prosthesis].pat_id.nunique()
    lines += [r"\end{tabular}",
              f"\\caption{{{tr('cap_prosthesis').format(n=n_p)}}}",
              r"\label{tab:cmp-prosthesis}", r"\end{table}", ""]
    return "\n".join(lines)


def paired_tests(c):
    """Wilcoxon signed-rank on per-patient means, each nnU-Net vs the retrained 2D U-Net."""
    out = []
    p = c.groupby(["model", "organ", "pat_id"], as_index=False)[["dsc", "hd95_mm"]].mean()
    for organ in ["bladder", "rectum"]:
        base = p[(p.model == "U-Net 2D (joint)") & (p.organ == organ)].set_index("pat_id")
        for m in MODELS:
            if m == "U-Net 2D (joint)" or m not in p.model.unique() or base.empty:
                continue
            o = p[(p.model == m) & (p.organ == organ)].set_index("pat_id")
            j = base.add_suffix("_a").join(o.add_suffix("_b")).dropna()
            for met in ["dsc", "hd95_mm"]:
                stat = wilcoxon(j[f"{met}_a"], j[f"{met}_b"])
                out.append({"organ": organ, "model": m, "metric": met, "n_patients": len(j),
                            "mean_diff": (j[f"{met}_b"] - j[f"{met}_a"]).mean(), "p": stat.pvalue})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RES, "paired_tests.csv"), index=False)
    print(df.round(4))
    return df


def fig_timing():
    rows = []
    for dev, devlabel in [("cuda", "GPU (RTX 3090)"), ("cpu", "CPU (i9-14900K)")]:
        f = os.path.join(RES, f"timing_joint2d_{dev}.csv")
        if os.path.exists(f):
            t = pd.read_csv(f)
            rows += [{"pipeline": "U-Net 2D, 5 slices", "device": devlabel, "sec": v} for v in t.total_5slice]
        for cfg, lab in [("2d", "nnU-Net 2D"), ("3d_fullres", "nnU-Net 3D")]:
            for suf, extra in [("_nomirror", ", no mirroring"), ("", ", with mirroring")]:
                f = os.path.join(RES, f"timing_nnunet_{cfg}_{dev}{suf}.csv")
                if os.path.exists(f):
                    rows += [{"pipeline": lab + extra, "device": devlabel, "sec": v} for v in pd.read_csv(f).total]
    if not rows:
        return
    t = pd.DataFrame(rows)
    order = [p for p in ["U-Net 2D, 5 slices", "U-Net 2D, all 512 slices",
                         "nnU-Net 2D, no mirroring", "nnU-Net 2D, with mirroring",
                         "nnU-Net 3D, no mirroring", "nnU-Net 3D, with mirroring"] if p in t.pipeline.unique()]
    devs = list(dict.fromkeys(t.device))
    cols = {"GPU (RTX 3090)": "#257de0", "CPU (i9-14900K)": "#f47230"}
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.75 * len(order)))
    h = 0.36
    for k, dv in enumerate(devs):
        for i, p in enumerate(order):
            v = t[(t.pipeline == p) & (t.device == dv)].sec
            if not len(v):
                continue
            y = i + (k - (len(devs) - 1) / 2) * (h + 0.04)
            med, q1, q3 = v.median(), v.quantile(0.25), v.quantile(0.75)
            ax.barh(y, med, height=h, color=cols[dv], label=tr(dv) if i == 0 else None)
            ax.errorbar(med, y, xerr=[[med - q1], [q3 - med]], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
            ax.text(med * 1.12, y, num(f"{med:.2f} s") if med < 10 else f"{med:.0f} s", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(order)), [tr(o) for o in order])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel(tr("Inference time per CBCT, bladder + rectum [s] (median, IQR; log scale)"))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=t.sec.max() * 5)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(devs))
    fig.tight_layout()
    save(fig, "timing_comparison")
    summary = t.groupby(["pipeline", "device"]).sec.describe()[["count", "50%", "25%", "75%", "min", "max"]]
    summary.to_csv(os.path.join(RES, "timing_summary.csv"))
    print(summary.round(3))


def fig_loss_curves():
    """Joint U-Net: training loss and internal-validation DSC per organ over the 150 epochs."""
    f = os.path.expanduser("~/Datasets/joint2d/history_joint.csv")
    if not os.path.exists(f):
        return
    h = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(h.epoch, h.train_loss, color="#257de0", lw=2)
    axes[0].set_ylabel(tr("BCE + Dice loss")); axes[0].set_title(tr("Training loss"), loc="left", color=INK, fontsize=10)
    axes[0].set_ylim(0, min(1.0, h.train_loss.max() * 1.05))
    ax = axes[1]
    ax.plot(h.epoch, h.val_dsc_bladder, color="#f2b705", lw=2, label=tr("Bladder"))
    ax.plot(h.epoch, h.val_dsc_rectum, color="#6a4ce2", lw=2, label=tr("Rectum"))
    b = h.val_dsc_mean.idxmax()
    ax.axvline(h.epoch[b], color=INK2, lw=1, ls="--")
    ax.annotate(tr("selected epoch") + f" ({h.epoch[b]})", (h.epoch[b], 0.935), textcoords="offset points", xytext=(4, 0), va="center",
                color=INK2, fontsize=8)
    ax.set_ylim(0.6, 0.95); ax.set_ylabel("DSC")
    ax.set_title(tr("DSC on the internal validation patients"), loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    for a_ in axes:
        a_.set_xlabel(tr("Epoch")); a_.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "loss_curves_joint")


def fig_area_volume():
    """Fitted 3D volume = a * (2D midline area) + b with 95 % confidence and prediction bands (training
    patients, ground truth), training and test CBCTs as points. Results from area_volume.py."""
    f = os.path.join(RES, "area_volume_cases.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, organ in zip(axes, ["bladder", "rectum"]):
        x = d[d.organ == organ]
        tr_, te = x[x.split == "train"], x[x.split == "test"]
        X, Y = tr_.area_gt_cm2.values, tr_.vol_gt_ml.values
        n = len(X)
        a, b = np.polyfit(X, Y, 1)
        res = Y - (a * X + b)
        s = np.sqrt((res ** 2).sum() / (n - 2))
        xm, sxx = X.mean(), ((X - X.mean()) ** 2).sum()
        from scipy.stats import t as tdist
        tq = tdist.ppf(0.975, n - 2)
        g = np.linspace(0, max(X.max(), te.area_gt_cm2.max()) * 1.05, 200)
        ci = tq * s * np.sqrt(1 / n + (g - xm) ** 2 / sxx)
        pi = tq * s * np.sqrt(1 + 1 / n + (g - xm) ** 2 / sxx)
        ax.fill_between(g, a * g + b - pi, a * g + b + pi, color="#257de0", alpha=0.12, linewidth=0,
                        label=tr("95% prediction interval"))
        ax.fill_between(g, a * g + b - ci, a * g + b + ci, color="#257de0", alpha=0.35, linewidth=0,
                        label=tr("95% confidence interval"))
        ax.plot(g, a * g + b, color="#257de0", lw=2, label=tr("fit (training patients)"))
        ax.scatter(tr_.area_gt_cm2, tr_.vol_gt_ml, s=6, color=INK2, alpha=0.35, linewidths=0,
                   label=tr("training CBCTs") + f" (n={len(tr_)})")
        ax.scatter(te.area_gt_cm2, te.vol_gt_ml, s=14, color="#f47230", edgecolor="white", linewidth=0.5,
                   label=tr("test CBCTs") + f" (n={len(te)})")
        e = (a * te.area_gt_cm2 + b) - te.vol_gt_ml
        r2 = 1 - (e ** 2).sum() / ((te.vol_gt_ml - te.vol_gt_ml.mean()) ** 2).sum()
        eq = num(f"V = {a:.2f}·A {'+' if b >= 0 else '−'} {abs(b):.1f}") + num(f"\nR² (test) = {r2:.2f}")
        ax.text(0.03, 0.97, eq.replace("\\n", "\n"), transform=ax.transAxes, va="top", color=INK, fontsize=8)
        ax.set_title(tr(organ.capitalize()), loc="left", color=INK, fontsize=10)
        ax.set_xlabel(tr("Mean organ area on the five medial sagittal slices [cm²]"))
        ax.set_ylabel(tr("3D organ volume [ml]"))
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h, [t.split(" (n=")[0] for t in l], frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "area_volume")


if __name__ == "__main__":
    tex = []
    c = fig_metrics("slices", "five medial sagittal slices")
    if c is not None:
        c.to_csv(os.path.join(RES, "per_cbct_slices.csv"), index=False)
        tex.append(table(c, "slices", tr("cap_slices"), "tab:cmp-slices"))
        tex.append(subgroup_table(c))
        paired_tests(c)
    v = fig_metrics("3d", "whole CBCT volume")
    if v is not None:
        v.to_csv(os.path.join(RES, "per_cbct_3d.csv"), index=False)
        tex.append(table(v, "3d", tr("cap_3d"), "tab:cmp-3d"))
    fig_timing()
    fig_loss_curves()
    fig_area_volume()
    open(os.path.join(FIG, "tables_comparison.tex"), "w").write("\n".join(tex))
