"""Fit and plot the learning curve of the joint 2D U-Net (results of learning_curve_joint.py).

Model: inverse power law DSC(n) = a - b * n^(-c) per organ, n = number of fitting patients, fitted to the
mean DSC per CBCT on the 30 test patients. 95 % intervals (reported, not drawn) by bootstrapping the test patients (2000 resamples,
the same resample for every training-set size, then refit). Extrapolated to 300 patients.
Also fitted for the test patients without a hip endoprosthesis.

    THESIS_LANG=en|de python learning_curve_fit.py
Writes results/learning_curve_fit.csv and thesis_<lang>/figures/comparison/learning_curve.{pdf,png}.
"""
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thesis_i18n import FIGROOT, LANG, setup_matplotlib, tr  # noqa: E402

setup_matplotlib()
HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.expanduser("~/Datasets/joint2d")
SIZES = [10, 20, 30, 45, 60, 75]
N_FULL = 94
PROSTHESIS = {"P061", "P063", "P127", "P141", "P143", "P144"}   # test patients with hip endoprosthesis
COL = {"bladder": "#f2b705", "rectum": "#6a4ce2"}
NNU = {"bladder": 0.931, "rectum": 0.841}                        # nnU-Net 3D, mean DSC per CBCT, all test patients
EXTRA = [150, 200, 300]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def f(n, a, b, c):
    return a - b * np.power(n, -c)


def fit(n, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p, _ = curve_fit(f, n, y, p0=(y.max() + 0.02, 0.5, 0.5), bounds=([0, 0, 0.01], [1, 10, 3]), maxfev=20000)
    return p


def per_cbct():
    """DataFrame: n, organ, pat_id, cbct_id, dsc (mean over the five slices)."""
    out = []
    for n in SIZES + [N_FULL]:
        fn = os.path.join(J, "test_metrics_per_slice.csv") if n == N_FULL else os.path.join(J, "learning_curve", f"n{n:02d}", "test_metrics_per_slice.csv")
        d = pd.read_csv(fn).groupby(["organ", "pat_id", "cbct_id"]).dsc.mean().reset_index()
        d["n"] = n
        out.append(d)
    return pd.concat(out)


def main():
    D = per_cbct()
    ns = np.array(SIZES + [N_FULL], float)
    grid = np.geomspace(8, 320, 200)
    rng = np.random.default_rng(42)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, organ in zip(axes, ["bladder", "rectum"]):
        for sub, ls, mk in [("all", "-", "o"), ("without", "--", "s")]:
            d = D[D.organ == organ]
            if sub == "without":
                d = d[~d.pat_id.isin(PROSTHESIS)]
            piv = d.pivot_table(index=["pat_id", "cbct_id"], columns="n", values="dsc")
            pats = piv.index.get_level_values(0)
            y = piv.mean().reindex(ns).values
            a, b, c = fit(ns, y)
            boot, bp = [], []
            up = pats.unique()
            for _ in range(2000):
                s = rng.choice(up, len(up))
                yy = pd.concat([piv[pats == p] for p in s]).mean().reindex(ns).values
                try:
                    pb = fit(ns, yy)
                except RuntimeError:
                    continue
                bp.append(pb); boot.append(f(grid, *pb))
            boot, bp = np.array(boot), np.array(bp)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            rec = dict(organ=organ, subset=sub, a=a, b=b, c=c, a_lo=np.percentile(bp[:, 0], 2.5), a_hi=np.percentile(bp[:, 0], 97.5),
                       **{f"dsc_n{n}": v for n, v in zip(SIZES + [N_FULL], y)})
            for e in EXTRA:
                pe = np.array([f(e, *p) for p in bp])
                rec.update({f"pred_{e}": f(e, a, b, c), f"pred_{e}_lo": np.percentile(pe, 2.5), f"pred_{e}_hi": np.percentile(pe, 97.5)})
            rows.append(rec)
            lab = tr("all test patients") if sub == "all" else tr("without hip prosthesis")
            alpha = 1.0 if sub == "all" else 0.6
            ax.plot(ns, y, mk, color=COL[organ], alpha=alpha, ms=5, mfc=COL[organ] if sub == "all" else "white", label=lab, zorder=3)
            inside, outside = grid <= N_FULL, grid >= N_FULL
            ax.plot(grid[inside], f(grid[inside], a, b, c), ls, color=COL[organ], alpha=alpha, lw=1.6)
            ax.plot(grid[outside], f(grid[outside], a, b, c), ":", color=COL[organ], alpha=alpha, lw=1.6)
        ax.axhline(NNU[organ], color=INK2, lw=1, ls="--")
        ax.annotate(tr("nnU-Net 3D (all test patients)"), (9, NNU[organ]), textcoords="offset points", xytext=(0, 3), fontsize=7.5, color=INK2)
        ax.axvline(N_FULL, color=GRID, lw=1)
        ax.set_xscale("log"); ax.set_xticks([10, 20, 30, 50, 100, 200, 300]); ax.set_xticklabels(["10", "20", "30", "50", "100", "200", "300"])
        ax.set_xlabel(tr("Training patients (log scale)")); ax.set_ylabel(tr("Mean DSC per CBCT"))
        ax.set_title(tr(organ.capitalize()), loc="left", color=INK, fontsize=10)
        ax.set_ylim({"bladder": (0.82, 0.97), "rectum": (0.64, 0.88)}[organ])
        ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGROOT, "comparison", f"learning_curve.{ext}"), dpi=200, bbox_inches="tight")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "results", "learning_curve_fit.csv"), index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).T)


if __name__ == "__main__":
    main()
