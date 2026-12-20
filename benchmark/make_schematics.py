"""Didactic schematic for the introduction (no patient data):
figures/comparison/convolution_schematic.png - a 3x3 kernel sliding over a toy image,
the resulting feature map and a segmentation mask."""
import os

import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thesis_i18n import FIGROOT, num, tr  # noqa: E402

IMG = np.ones((8, 8), int)
IMG[2:6, 2:7] = 9
IMG[3:5, 1] = 9
K = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
FEAT = np.array([[(IMG[i:i + 3, j:j + 3] * K).sum() for j in range(6)] for i in range(6)])
MASK = (IMG[1:7, 1:7] > 4).astype(int)
WIN = (1, 0)          # top-left of highlighted 3x3 window in IMG -> FEAT[1, 0]
HL = "#f47230"


def grid(ax, a, cmap, vmin, vmax, title, fmt="{:d}", fs=7, hl=None, hlsize=1):
    ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
    n, m = a.shape
    for i in range(n):
        for j in range(m):
            v = a[i, j]
            r, g, b, _ = plt.get_cmap(cmap)(min(max((v - vmin) / (vmax - vmin), 0), 1))
            c = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fs, color=c)
    ax.set_xticks(np.arange(-.5, m), minor=True); ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)
    if hl is not None:
        ax.add_patch(Rectangle((hl[1] - .5, hl[0] - .5), hlsize, hlsize, fill=False, ec=HL, lw=2.2))
    ax.set_title(title, fontsize=9)


def main():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), gridspec_kw={"width_ratios": [8, 3, 6, 6], "wspace": 0.35})
    grid(axes[0], IMG, "gray", 0, 10, tr("(a) Input image"), hl=WIN, hlsize=3)
    grid(axes[1], K, "coolwarm", -8, 8, tr("(b) 3×3 kernel"), fmt="{:+d}", fs=8)
    grid(axes[2], FEAT, "coolwarm", -40, 40, tr("(c) Feature map"), hl=(WIN[0], WIN[1]))
    grid(axes[3], MASK, "Greens", 0, 1.6, tr("(d) Segmentation mask"))
    i, j = WIN
    axes[2].text(2.5, 6.0, num(f"{tr('sum of')} 9 {tr('products')} = {FEAT[i, j]}"), ha="center", va="top",
                 fontsize=8, color=HL)
    fig.canvas.draw()
    for a, b, lab in [(0, 1, ""), (1, 2, tr("slide kernel,\nmultiply and add")), (2, 3, tr("further layers,\ntraining"))]:
        pa, pb = axes[a].get_position(), axes[b].get_position()
        y = (pb.y0 + pb.y1) / 2
        fig.add_artist(FancyArrowPatch((pa.x1 + 0.006, y), (pb.x0 - 0.006, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=12, color="#555555"))
    f = os.path.join(FIGROOT, "comparison", "convolution_schematic.png")
    fig.savefig(f, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f)


if __name__ == "__main__":
    main()
