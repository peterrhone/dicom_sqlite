"""Discussion figure: mean DSC of this work next to published pelvic auto-segmentation results.

  THESIS_LANG=en|de python make_literature_figure.py  ->  figures/comparison/literature_dsc.png
Literature values as reported in the papers (volumetric 3D DSC); this work: mean DSC per CBCT on the five
medial sagittal slices (results/shared_slices.csv summary) and, for nnU-Net, on the whole volume.
No patient data.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thesis_i18n import FIGROOT, LANG, num, setup_matplotlib, tr  # noqa: E402

setup_matplotlib()
OWN = "this work" if LANG == "en" else "diese Arbeit"
SL = "5 slices" if LANG == "en" else "5 Schichten"
VO = "volume" if LANG == "en" else "Volumen"
COM = "commercial 3D" if LANG == "en" else "kommerziell, 3D"
# (label, bladder, rectum, image, own work?)
ROWS = [
    (f"Radici et al. 2024, {COM}", 0.90, 0.86, "CBCT", False),
    (f"Maduro Bustos et al. 2023, {COM}", 0.94, 0.81, "CT", False),
    (f"Hu et al. 2023, {COM}", 0.90, 0.72, "CT", False),
    (f"2D U-Net, {OWN} ({SL})", 0.87, 0.77, "CBCT", True),
    (f"nnU-Net 2D, {OWN} ({SL})", 0.92, 0.84, "CBCT", True),
    (f"nnU-Net 3D, {OWN} ({SL})", 0.93, 0.84, "CBCT", True),
    (f"nnU-Net 2D, {OWN} ({VO})", 0.91, 0.86, "CBCT", True),
    (f"nnU-Net 3D, {OWN} ({VO})", 0.92, 0.86, "CBCT", True),
]
MARK = {"CBCT": "o", "CT": "s"}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    y = list(range(len(ROWS)))[::-1]
    for ax, k, organ, col in [(axes[0], 1, "Bladder", "#d4a20f"), (axes[1], 2, "Rectum", "#257de0")]:
        for yi, r in zip(y, ROWS):
            ax.scatter(r[k], yi, marker=MARK[r[3]], s=46 if r[4] else 36, color=col if r[4] else "white",
                       edgecolor=col, lw=1.5, zorder=3)
            ax.text(r[k] + 0.006, yi, num(f"{r[k]:.2f}"), va="center", fontsize=7.5)
        ax.set_xlim(0.68, 1.0)
        ax.set_title(tr(organ), fontsize=9)
        ax.set_xlabel("DSC")
        ax.xaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
        ax.axhline(4.5, color="#bbbbbb", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, [r[0] for r in ROWS], fontsize=8)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", label="CBCT"),
         plt.Line2D([], [], marker="s", ls="", mfc="white", mec="#555555", label="CT"),
         plt.Line2D([], [], marker="o", ls="", mfc="#555555", mec="#555555", label=OWN)]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.6, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    f = os.path.join(FIGROOT, "comparison", "literature_dsc.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f)


if __name__ == "__main__":
    main()
