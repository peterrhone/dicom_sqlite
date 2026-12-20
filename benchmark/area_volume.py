"""How well does the 2D midline area track the 3D organ volume?

For every CBCT (787, 141 patients) the ground-truth 3D volume of bladder and rectum is compared with
the mean organ area on the organ's five medial sagittal slices (the slices the 2D U-Net uses).
A formula volume = f(area) is fitted on the 111 training patients of the shared split and tested on its
30 test patients, so the formula can also be applied to the areas predicted by the joint 2D U-Net on the
same CBCTs (end-to-end volume estimate). Fitting uses ground truth only.

Two forms are fitted: linear  V = a*A + b  and power law  V = c*A**k  (log-log least squares).
Outputs: results/area_volume_cases.csv, results/area_volume_summary.csv, figure via make_figures.
"""
import json
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

from evaluate_custom2d import LABEL, RAW, OUT

# Shared split (2026-12-19): same five slices for both organs (those of the joint U-Net), test = the 30 shared
# test patients, predicted areas from the joint U-Net (written by evaluate_shared.py).
SLICES = {o: [251, 253, 256, 259, 261] for o in LABEL}
SPLIT = json.load(open(os.path.expanduser("~/Datasets/split_shared_2026-12-19.json")))
JOINT_PRED = os.path.expanduser("~/Datasets/predictions/joint2d_shared_slices.npz")

PIX_CM2 = 1.98849 * 0.90802 / 100          # sagittal pixel area
VOX_ML = 1.98849 * 0.90802 ** 2 / 1000


def collect():
    cases = pd.read_csv(os.path.join(RAW, "cases.csv")).query("status == 'ok'")
    jp = np.load(JOINT_PRED)
    rows = []
    for case, pat in zip(cases.case, cases.pat_id):
        lab = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{case}.nii.gz")))[::-1, ::-1, :]
        for o, k in LABEL.items():
            gt = lab == k
            r = {"organ": o, "case": case, "pat_id": pat, "vol_gt_ml": gt.sum() * VOX_ML,
                 "area_gt_cm2": np.mean([gt[:, :, s].sum() for s in SLICES[o]]) * PIX_CM2}
            if case in jp.files:
                r["area_pred_cm2"] = jp[case][:, k - 1].sum(axis=(1, 2)).mean() * PIX_CM2
            rows.append(r)
    return pd.DataFrame(rows)


def fit(train):
    a, b = np.polyfit(train.area_gt_cm2, train.vol_gt_ml, 1)
    k, logc = np.polyfit(np.log(train.area_gt_cm2), np.log(train.vol_gt_ml), 1)
    return {"linear": lambda x: a * x + b, "power": lambda x: np.exp(logc) * x ** k}, \
        {"lin_a": a, "lin_b": b, "pow_c": np.exp(logc), "pow_k": k}


def scores(y, yhat):
    e = yhat - y
    return {"n": len(y), "r2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "pearson_r": np.corrcoef(y, yhat)[0, 1],
            "mae_ml": np.abs(e).mean(), "bias_ml": e.mean(), "loa_ml": 1.96 * e.std(ddof=1),
            "mape_pct": (np.abs(e) / y).mean() * 100, "median_ape_pct": np.median(np.abs(e) / y) * 100}


def main():
    raw = os.path.join(OUT, "area_volume_raw_shared.csv")
    if not os.path.exists(raw):
        collect().to_csv(raw, index=False)
    d = pd.read_csv(raw)
    f = os.path.join(OUT, "area_volume_cases.csv")
    d = d[(d.vol_gt_ml > 0) & (d.area_gt_cm2 > 0)]
    out, parts = [], []
    for o in LABEL:
        x = d[d.organ == o].copy()
        test_p = set(SPLIT["test"])
        x["split"] = np.where(x.pat_id.isin(test_p), "test", "train")
        fns, par = fit(x[x.split == "train"])
        for name, fn in fns.items():
            x[f"vol_{name}_from_gt"] = fn(x.area_gt_cm2)
            if "area_pred_cm2" in x:
                x[f"vol_{name}_from_pred"] = fn(x.area_pred_cm2)
            for split in ("train", "test"):
                s = x[x.split == split]
                out.append({"organ": o, "form": name, "input": "GT area", "split": split,
                            "n_patients": s.pat_id.nunique(), **par, **scores(s.vol_gt_ml, s[f"vol_{name}_from_gt"])})
            s = x[(x.split == "test") & x.area_pred_cm2.notna()] if "area_pred_cm2" in x else x.iloc[:0]
            if len(s):
                out.append({"organ": o, "form": name, "input": "U-Net area", "split": "test",
                            "n_patients": s.pat_id.nunique(), **par, **scores(s.vol_gt_ml, s[f"vol_{name}_from_pred"])})
        x["corr_spearman_all"] = x[["area_gt_cm2", "vol_gt_ml"]].corr("spearman").iloc[0, 1]
        parts.append(x)
    pd.concat(parts).to_csv(f, index=False)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(OUT, "area_volume_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(res[["organ", "form", "input", "split", "n", "n_patients", "r2", "pearson_r", "mae_ml", "bias_ml",
               "loa_ml", "mape_pct", "median_ape_pct", "lin_a", "lin_b", "pow_c", "pow_k"]].round(3).to_string())


if __name__ == "__main__":
    main()
