"""Review sheet of the poorly segmented test images (DSC < 0.7) of patients WITHOUT hip prosthesis,
for visual error classification (Table tab:error-classes).

  python make_review_sheet.py
Writes, locally only (patient images; never upload):
  ~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/review/poor_cases_no_prosthesis.pdf   one row per image:
      CBCT slice | ground truth | 2D U-Net prediction
  ~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/review/poor_cases_no_prosthesis.csv   the same list with an
      empty "error_class" column to fill in (e.g. ground-truth error, low contrast, rectal gas,
      cranial extent, model error).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from make_qualitative import GT_C, LABEL, PR_C, outline, show  # noqa: E402
from make_qualitative_joint import COLS, JP, S, UNET, vol  # noqa: E402

OUT = os.path.expanduser("~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/review")
ROWS = 5


def main():
    os.makedirs(OUT, exist_ok=True)
    e = S[(S.model == UNET) & (~S.prosthesis) & (S.dsc < 0.7)].sort_values(["organ", "dsc"])
    e = e[["organ", "pat_id", "case", "slice", "dsc", "empty_pred"]].reset_index(drop=True)
    e.insert(0, "no", e.index + 1)
    e.assign(error_class="", comment="").round({"dsc": 3}).to_csv(
        os.path.join(OUT, "poor_cases_no_prosthesis.csv"), index=False)
    cache = {}
    with PdfPages(os.path.join(OUT, "poor_cases_no_prosthesis.pdf")) as pdf:
        for start in range(0, len(e), ROWS):
            chunk = e.iloc[start:start + ROWS]
            fig, axes = plt.subplots(ROWS, 3, figsize=(8.27, 11.0))
            for k in range(ROWS):
                for j in range(3):
                    axes[k, j].axis("off")
            for k, (_, r) in enumerate(chunk.iterrows()):
                if r.case not in cache:
                    cache = {r.case: (vol(r.case), vol(r.case, "lab"))}
                img, lab = cache[r.case]
                s = int(r.slice)
                kk = LABEL[r.organ]
                pr = JP[r.case][COLS.index(s), kk - 1][: img.shape[0]] > 0
                for j in range(3):
                    axes[k, j].axis("on")
                    show(axes[k, j], img[:, :, s])
                outline(axes[k, 1], lab[:, :, s] == kk, GT_C)
                outline(axes[k, 2], pr, PR_C)
                axes[k, 0].set_ylabel(f"#{r.no}  {r.organ}\n{r.case}\nslice {s}\nDSC {r.dsc:.2f}"
                                      + ("\n(empty prediction)" if r.empty_pred else ""),
                                      rotation=0, ha="right", va="center", fontsize=7)
            for j, t in enumerate(["CBCT slice", "Ground truth", "2D U-Net prediction"]):
                axes[0, j].set_title(t, fontsize=8)
            fig.suptitle("Test images with DSC < 0.7, patients without hip prosthesis "
                         f"({start + 1}-{start + len(chunk)} of {len(e)})", fontsize=9)
            fig.tight_layout(rect=(0.08, 0, 1, 0.97))
            pdf.savefig(fig); plt.close(fig)
    print(len(e), "images:", e.organ.value_counts().to_dict(), "->", OUT)


if __name__ == "__main__":
    main()
