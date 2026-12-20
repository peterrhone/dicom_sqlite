"""Score saved 3D predictions (e.g. nnU-Net 2d / 3d_fullres) exactly like evaluate_custom2d.py part B:
on the 5 thesis sagittal slices per organ and on the whole volume.

    python evaluate_predictions.py --pred ~/Datasets/predictions/nnunet_3d --model nnunet_3d
Outputs benchmark/results/eval_slices_<model>.csv and eval_3d_<model>.csv
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import SimpleITK as sitk

from evaluate_custom2d import LABEL, RAW, SAG_SPACING, SLICES, SPLIT, UNSEEN, VAL, OUT
from metrics import all_metrics, thesis_hd_px

SP3 = (1.98849, 0.90802, 0.90802)


def score(args):
    case, pat, pred_dir, model = args
    pf = os.path.join(pred_dir, f"{case}.nii.gz")
    if not os.path.exists(pf):
        return [], []
    lab = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{case}.nii.gz")))[::-1, ::-1, :]
    pred = sitk.GetArrayFromImage(sitk.ReadImage(pf))[::-1, ::-1, :]
    group = "unseen" if pat in UNSEEN else "thesis_val"
    srows, vrows = [], []
    for o, k in LABEL.items():
        gt, pr = lab == k, pred == k
        in_val = group == "unseen" or pat in VAL[o]
        for s in SLICES[o]:
            srows.append({"model": model, "organ": o, "case": case, "pat_id": pat, "group": group, "organ_val": in_val,
                          "slice": s, **all_metrics(pr[:, :, s], gt[:, :, s], SAG_SPACING),
                          "hd_px_thesis": thesis_hd_px(pr[:, :, s], gt[:, :, s])})
        vrows.append({"model": model, "organ": o, "case": case, "pat_id": pat, "group": group, "organ_val": in_val,
                      **all_metrics(pr, gt, SP3),
                      "vol_pred_ml": pr.sum() * np.prod(SP3) / 1000, "vol_gt_ml": gt.sum() * np.prod(SP3) / 1000})
    return srows, vrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cases = pd.read_csv(os.path.join(RAW, "cases.csv")).query("status == 'ok'").set_index("case")
    val_cases = json.load(open(SPLIT))[0]["val"]
    S, V = [], []
    with Pool(a.workers) as p:
        for s, v in p.imap(score, [(c, cases.loc[c, "pat_id"], os.path.expanduser(a.pred), a.model) for c in val_cases]):
            S += s
            V += v
    S, V = pd.DataFrame(S), pd.DataFrame(V)
    S.to_csv(os.path.join(OUT, f"eval_slices_{a.model}.csv"), index=False)
    V.to_csv(os.path.join(OUT, f"eval_3d_{a.model}.csv"), index=False)
    print(S[S.organ_val].groupby(["organ", "group"])[["dsc", "hd95_mm", "hd_mm", "msd_mm"]].mean().round(3))
    print(V[V.organ_val].groupby(["organ", "group"])[["dsc", "hd95_mm", "hd_mm", "msd_mm"]].mean().round(3))


if __name__ == "__main__":
    main()
