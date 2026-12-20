"""Evaluation on the shared split (2026-12-19): joint 2D U-Net, nnU-Net 2D and nnU-Net 3D (fold 1),
all on the 176 test CBCTs of the 30 test patients.

(a) five medial sagittal slices (columns 251, 253, 256, 259, 261; the slices the joint U-Net uses), both organs;
(b) whole volume for nnU-Net.
Reference: the 3D label maps (Dataset501), as in evaluate_predictions.py. Slices whose reference was removed as
faulty during the manual cleaning (flags from the joint database, see joint_unet_training.ipynb) are excluded.

    python evaluate_shared.py
Writes results/shared_slices.csv, results/shared_3d.csv.
"""
import json
import os
import sqlite3
from multiprocessing import Pool

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from metrics import all_metrics
from unet2d import UNet

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
D = os.path.expanduser("~/Datasets")
RAW = f"{D}/nnUNet_raw/Dataset501_PelvisCBCT"
RES = f"{D}/nnUNet_results/Dataset501_PelvisCBCT/nnUNetTrainer_250epochs__nnUNetPlans__{{c}}/fold_1/validation"
JOINT = f"{D}/joint2d"
OLD_DB = os.path.expanduser("~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis/images/{o}/images_{o}.sqlite")
COLS = [251, 253, 256, 259, 261]
LABEL = {"bladder": 1, "rectum": 2}
SAG = (1.98849, 0.90802)
SP3 = (1.98849, 0.90802, 0.90802)
NORM = 8000.0
SPLIT = json.load(open(f"{D}/split_shared_2026-12-19.json"))
UNSEEN = {f"P{i:03d}" for i in range(133, 145)}
# hip endoprostheses: cohort spreadsheet (TEP column) plus metal detected on CBCT in P141, P143, P144
TEP = {f"P{i:03d}" for i in (40, 57, 59, 61, 63, 69, 70, 85, 93, 111, 118, 125, 127, 132, 141, 143, 144)}


def availability():
    """(series_uid, column, organ) -> 0/1, same rules as the notebook."""
    j = pd.read_sql("SELECT pat_id, cbct_id, sag_slice_idx, structure_id FROM dicom", sqlite3.connect(f"{JOINT}/images_joint.sqlite"))
    old = {o: pd.read_sql("SELECT pat_id, cbct_id, sag_slice_idx FROM dicom", sqlite3.connect(OLD_DB.format(o=o))) for o in LABEL}
    old_pats = set(old["bladder"].pat_id) | set(old["rectum"].pat_id)
    old_bl = set(zip(old["bladder"].cbct_id, old["bladder"].sag_slice_idx))
    rect_ok = set(old["rectum"].groupby("cbct_id").size().loc[lambda s: s == 5].index)
    have = set(zip(j.cbct_id, j.sag_slice_idx, j.structure_id))
    pat = dict(zip(j.cbct_id, j.pat_id))
    av = {}
    for uid in set(j.cbct_id):
        for s in COLS:
            for o in LABEL:
                ok = (uid, s, o) in have
                if ok and pat[uid] in old_pats:
                    ok = (uid, s) in old_bl if o == "bladder" else uid in rect_ok
                av[(uid, s, o)] = int(ok)
    return av


def load(case):
    img = sitk.GetArrayFromImage(sitk.ReadImage(f"{RAW}/imagesTr/{case}_0000.nii.gz"))[::-1, ::-1, :]
    lab = sitk.GetArrayFromImage(sitk.ReadImage(f"{RAW}/labelsTr/{case}.nii.gz"))[::-1, ::-1, :]
    return img, lab


def nn_pred(cfg, case):
    f = os.path.join(RES.format(c=cfg), f"{case}.nii.gz")
    return sitk.GetArrayFromImage(sitk.ReadImage(f))[::-1, ::-1, :] if os.path.exists(f) else None


def score_case(args):
    case, pat, uid, unet_pred, av = args
    img, lab = load(case)
    group = "unseen" if pat in UNSEEN else "test_P001_P132"
    meta = dict(case=case, pat_id=pat, group=group, prosthesis=pat in TEP)
    preds = {"U-Net 2D (joint)": unet_pred, "nnU-Net 2D": nn_pred("2d", case), "nnU-Net 3D": nn_pred("3d_fullres", case)}
    S, V = [], []
    for model, pr in preds.items():
        if pr is None:
            continue
        for o, k in LABEL.items():
            gt = lab == k
            for n, s in enumerate(COLS):
                if not av.get((uid, s, o), 1):
                    continue
                p = pr[n, LABEL[o] - 1] if model.startswith("U-Net") else (pr[:, :, s] == k)
                S.append({**meta, "model": model, "organ": o, "slice": s, **all_metrics(p, gt[:, :, s], SAG)})
            if not model.startswith("U-Net"):
                V.append({**meta, "model": model, "organ": o, **all_metrics(pr == k, gt, SP3),
                          "vol_pred_ml": (pr == k).sum() * np.prod(SP3) / 1000, "vol_gt_ml": gt.sum() * np.prod(SP3) / 1000})
    return S, V


def unet_predict(cases):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = UNet(1, 2).to(dev)
    m.load_state_dict(torch.load(f"{JOINT}/model_joint.pth", map_location=dev))
    m.eval()
    out = {}
    with torch.no_grad():
        for case in cases:
            img, _ = load(case)
            x = np.zeros((len(COLS), 1, 88, 512), np.float32)
            for n, s in enumerate(COLS):
                sl = np.clip((img[:, :, s].astype(np.float32) + 1000) / NORM, 0, 1)[:88]
                x[n, 0, :sl.shape[0]] = sl
            p = torch.sigmoid(m(torch.from_numpy(x).to(dev))).cpu().numpy() > 0.5
            out[case] = p[:, :, :img.shape[0], :]
    return out


def main():
    cases = pd.read_csv(f"{RAW}/cases.csv").dropna(subset=["case"])
    test = cases[cases.pat_id.isin(SPLIT["test"])]
    av = availability()
    up = unet_predict(list(test.case))
    np.savez_compressed(f"{D}/predictions/joint2d_shared_slices.npz", **{c: v.astype(np.uint8) for c, v in up.items()})
    S, V = [], []
    with Pool(8) as p:
        for s, v in p.imap(score_case, [(r.case, r.pat_id, r.series_uid, up[r.case], av) for r in test.itertuples()]):
            S += s
            V += v
    S, V = pd.DataFrame(S), pd.DataFrame(V)
    S.to_csv(os.path.join(OUT, "shared_slices.csv"), index=False)
    V.to_csv(os.path.join(OUT, "shared_3d.csv"), index=False)
    cb = S.groupby(["model", "organ", "case"]).mean(numeric_only=True).reset_index()
    print(cb.groupby(["organ", "model"])[["dsc", "hd95_mm", "sdsc_2mm"]].agg(["mean", "std"]).round(3))
    if len(V):
        print(V.groupby(["organ", "model"])[["dsc", "hd95_mm", "sdsc_2mm"]].mean().round(3))


if __name__ == "__main__":
    main()
