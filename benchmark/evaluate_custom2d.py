"""Evaluate the thesis 2D U-Nets (checkpoints from aquinas models/) with metrics in mm.

Part A  reproduces the thesis hold-out evaluation from the thesis SQLite DBs
        (26 validation patients per organ, 88x512 slices, non-empty masks) and adds
        HD/HD95/MSD in mm next to the thesis-style HD in pixels.
Part B  runs the same models on the 3D test cases (nnU-Net split 'val': thesis
        validation patients + unseen P133-P144), on
          - the 5 medial sagittal slices used in the thesis, and
          - all 512 sagittal slices, stacked to a 3D prediction (slice-wise 2D -> 3D),
        and scores them against the 3D polygon labels. 3D predictions are saved as
        NIfTI for later comparison with nnU-Net.

Model dir and name: env UNET_MODELS, UNET_TAG.
Outputs: benchmark/results/eval_<tag>_thesisdb.csv, eval_slices_custom2d.csv,
eval_3d_custom2d.csv and ~/Datasets/predictions/custom2d/<case>.nii.gz
"""
import csv
import json
import os
import sqlite3

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from metrics import all_metrics, thesis_hd_px
from unet2d import UNet

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
MODELS = os.path.expanduser(os.environ.get("UNET_MODELS", "~/Datasets/aquinas_models"))
TAG = os.environ.get("UNET_TAG", "custom2d")   # custom2d = thesis checkpoints, custom2d_v2 = retrained
THESIS_DB = os.path.expanduser("~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis/images/{o}/images_{o}.sqlite")
RAW = os.path.expanduser("~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT")
SPLIT = os.path.expanduser("~/Datasets/nnUNet_preprocessed/Dataset501_PelvisCBCT/splits_final.json")
PRED_DIR = os.path.expanduser(f"~/Datasets/predictions/{TAG}")
SLICES = {"bladder": [251, 253, 256, 259, 261], "rectum": [254, 255, 256, 257, 258]}
LABEL = {"bladder": 1, "rectum": 2}
NORM = 8000.0          # max raw pixel value in the thesis DBs; images were divided by it
SAG_SPACING = (1.98849, 0.90802)   # rows (cranio-caudal), columns (antero-posterior), mm
VAL = {
    "rectum": ['P005', 'P007', 'P029', 'P031', 'P033', 'P037', 'P043', 'P048', 'P051', 'P052', 'P060', 'P061', 'P063',
               'P066', 'P068', 'P073', 'P074', 'P082', 'P100', 'P112', 'P114', 'P120', 'P122', 'P124', 'P129', 'P131'],
    "bladder": ['P012', 'P019', 'P027', 'P031', 'P038', 'P045', 'P047', 'P050', 'P051', 'P055', 'P056', 'P060', 'P062',
                'P065', 'P067', 'P068', 'P090', 'P107', 'P109', 'P112', 'P116', 'P118', 'P119', 'P124', 'P127', 'P132']}
UNSEEN = {f"P{i:03d}" for i in range(133, 145)}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(o):
    m = UNet()
    m.load_state_dict(torch.load(os.path.join(MODELS, f"model_{o}.pth"), map_location="cpu"))
    return m.to(dev).eval()


@torch.no_grad()
def predict(model, slices, bs=32):
    out = []
    for i in range(0, len(slices), bs):
        x = torch.from_numpy(np.ascontiguousarray(slices[i:i + bs], dtype=np.float32))[:, None].to(dev)
        out.append((torch.sigmoid(model(x)) > 0.5).cpu().numpy()[:, 0])
    return np.concatenate(out)


def part_a(models):
    rows = []
    for o, m in models.items():
        con = sqlite3.connect(THESIS_DB.format(o=o))
        q = con.execute("SELECT pat_id, cbct_id, sag_slice_idx, cbct_image, cbct_mask, img_height, img_width "
                        "FROM dicom WHERE structure_id=?", (o,)).fetchall()
        recs = [(p, c, s, np.frombuffer(a, np.uint16).reshape(h, w), np.frombuffer(b, np.uint8).reshape(h, w))
                for p, c, s, a, b, h, w in q if p in VAL[o] and (h, w) == (88, 512)]
        recs = [r for r in recs if r[4].any()]
        pred = predict(m, np.stack([r[3] / NORM for r in recs]))
        for (p, c, s, _, gt), pr in zip(recs, pred):
            met = all_metrics(pr, gt > 0, SAG_SPACING)
            rows.append({"organ": o, "pat_id": p, "cbct_id": c, "slice": s, **met, "hd_px_thesis": thesis_hd_px(pr, gt > 0)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"eval_{TAG}_thesisdb.csv"), index=False)
    print(df.groupby("organ")[["dsc", "precision", "recall", "hd_px_thesis", "hd_mm", "hd95_mm", "msd_mm", "empty_pred"]]
          .agg(["mean", "std"]).round(4).T)


def part_b(models):
    os.makedirs(PRED_DIR, exist_ok=True)
    cases = pd.read_csv(os.path.join(RAW, "cases.csv"))
    cases = cases[cases.status == "ok"].set_index("case")
    val_cases = json.load(open(SPLIT))[0]["val"]
    srows, vrows = [], []
    for k, case in enumerate(val_cases):
        pat = cases.loc[case, "pat_id"]
        img = sitk.ReadImage(os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz"))
        vol = sitk.GetArrayFromImage(img).astype(np.float32) + 1000.0          # back to raw CBCT values
        lab = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(RAW, "labelsTr", f"{case}.nii.gz")))
        if vol.shape != (88, 512, 512):
            continue
        sag = vol[::-1, ::-1, :] / NORM                 # thesis orientation: (88 rows, 512 cols) per x column
        lab_s = lab[::-1, ::-1, :]
        group = "unseen" if pat in UNSEEN else "thesis_val"
        out3d = np.zeros(lab.shape, dtype=np.uint8)
        pred_file = os.path.join(PRED_DIR, f"{case}.nii.gz")
        cached = sitk.GetArrayFromImage(sitk.ReadImage(pred_file))[::-1, ::-1, :] if os.path.exists(pred_file) else None
        for o, m in models.items():
            gt = lab_s == LABEL[o]
            if cached is not None:                                # resume: reuse saved prediction
                allpred = cached == LABEL[o]
            else:
                allpred = predict(m, sag.transpose(2, 0, 1))      # (512, 88, 512): every sagittal slice
                allpred = allpred.transpose(1, 2, 0)              # back to (88, 512, 512) in sag orientation
            in_val = group == "unseen" or pat in VAL[o]
            for s in SLICES[o]:
                met = all_metrics(allpred[:, :, s], gt[:, :, s], SAG_SPACING)
                srows.append({"model": TAG, "organ": o, "case": case, "pat_id": pat, "group": group,
                              "organ_val": in_val, "slice": s, **met, "hd_px_thesis": thesis_hd_px(allpred[:, :, s], gt[:, :, s])})
            met3 = all_metrics(allpred, gt, (1.98849, 0.90802, 0.90802))
            vrows.append({"model": f"{TAG}_all512", "organ": o, "case": case, "pat_id": pat, "group": group,
                          "organ_val": in_val, **met3,
                          "vol_pred_ml": allpred.sum() * 1.98849 * 0.90802 ** 2 / 1000,
                          "vol_gt_ml": gt.sum() * 1.98849 * 0.90802 ** 2 / 1000})
            out3d[allpred[::-1, ::-1, :]] = LABEL[o]
        if cached is None:
            o_img = sitk.GetImageFromArray(out3d)
            o_img.CopyInformation(img)
            sitk.WriteImage(o_img, pred_file, useCompression=True)
        if k % 20 == 0:
            print(f"{k}/{len(val_cases)} {case}", flush=True)
    pd.DataFrame(srows).to_csv(os.path.join(OUT, f"eval_slices_{TAG}.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(OUT, f"eval_3d_{TAG}.csv"), index=False)
    s = pd.DataFrame(srows)
    print(s[s.organ_val].groupby(["organ", "group"])[["dsc", "hd95_mm", "hd_mm", "msd_mm"]].mean().round(3))
    v = pd.DataFrame(vrows)
    print(v[v.organ_val].groupby(["organ", "group"])[["dsc", "hd95_mm", "hd_mm", "msd_mm"]].mean().round(3))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    import sys
    models = {o: load(o) for o in ("bladder", "rectum")}
    if "--skip_a" not in sys.argv:
        part_a(models)
    part_b(models)
