"""Retrain the 2D sagittal-slice U-Net (bladder or rectum) with the training-loop fixes.

Same data, split, preprocessing, augmentation, architecture, optimiser and batch size
as data_prep_and_training_<organ>.ipynb, with these changes (all listed for the thesis):
  1. BUGFIX  validation loss is computed from the validation batch (the notebook
             reused the last training-batch loss, so early stopping and the LR
             schedule followed training noise).
  2. CHANGE  early stopping / ReduceLROnPlateau use an internal validation set of
             15 % of the *training* patients (patient-disjoint, stratified by volume).
             The 20 % hold-out is never seen during training or model selection.
  3. CHANGE  the weights of the epoch with the lowest internal validation loss are
             restored and saved (the notebook saved the last epoch).
  4. CHANGE  loss = BCE-with-logits + soft Dice (Dice term counters class imbalance;
             the organ covers only a few % of the 88x512 slice).
  5. CHANGE  fixed random seeds (numpy, torch, python) for reproducibility.
  6. BUGFIX  distorted masks are re-binarised (typo 'distored_mask' in the notebook).

    python train_unet2d.py --organ bladder [--loss bce] [--out ~/Datasets/unet2d_v2]
Writes model_<organ>.pth, history_<organ>.csv and split_<organ>.json to --out.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.transform import AffineTransform, rotate, warp
from skimage.util import random_noise
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sqlitedata import SqliteData  # noqa: E402
from unet2d import UNet  # noqa: E402

THESIS_DB = os.path.expanduser("~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis/images/{o}/images_{o}.sqlite")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_df(organ):
    db = SqliteData(THESIS_DB.format(o=organ))
    images, masks, pat_ids, cbct_ids, vols, _, spacings = db.get_images_and_masks(organ)
    db.close()
    df = pd.DataFrame({"pat_id": [str(p) for p in pat_ids], "cbct_id": [str(c) for c in cbct_ids],
                       "images": images, "masks": masks, "stored_volume_ml": vols})
    df = df[df["masks"].apply(lambda x: x is not None and len(x) > 0)]
    df = df[df["images"].apply(lambda x: x.shape == (88, 512))]
    max_pixel = float(np.max([im.max() for im in df["images"]]))
    df["images"] = df["images"].apply(lambda x: (x / max_pixel).astype(np.float32))
    df["masks"] = df["masks"].apply(lambda x: (x > 0).astype(np.uint8))
    return df, max_pixel


def split_patients(df, test_size, seed, ids=None):
    sub = df if ids is None else df[df["pat_id"].isin(ids)]
    unique_pat_ids = sub["pat_id"].unique()
    pv = sub.groupby("pat_id")["stored_volume_ml"].mean().reset_index()
    pv["bin"] = pd.qcut(pv["stored_volume_ml"], q=4, labels=False)
    # notebook passes the groupby (sorted) bins with unique() order; identical when IDs are sorted
    assert list(pv["pat_id"]) == list(unique_pat_ids), "patient order differs from notebook assumption"
    return train_test_split(unique_pat_ids, test_size=test_size, random_state=seed, stratify=pv["bin"])


def augment(df):
    rows = []
    for _, r in df.iterrows():
        img, mask = r["images"], r["masks"]
        angle = np.random.randint(-10, 10)
        rot_i = rotate(img, angle, preserve_range=True)
        rot_m = rotate(mask, angle, preserve_range=True, order=0)
        tform = AffineTransform(rotation=np.random.uniform(-0.1, 0.1), shear=np.random.uniform(-0.1, 0.1))
        dis_i = warp(img, tform.inverse, preserve_range=True)
        dis_m = warp(mask, tform.inverse, preserve_range=True, order=0)
        sc = AffineTransform(scale=np.random.uniform(0.9, 1.1)).inverse
        sc_i = warp(img, sc, preserve_range=True)
        sc_m = warp(mask, sc, preserve_range=True, order=0)
        for im, m in [(img, mask), (rot_i, rot_m), (np.fliplr(img), np.fliplr(mask)),
                      (random_noise(img, mode="gaussian", var=0.001), mask), (dis_i, dis_m), (sc_i, sc_m)]:
            m = (m > 0.5).astype(np.uint8)
            if m.any():
                rows.append((np.ascontiguousarray(im, dtype=np.float32), np.ascontiguousarray(m)))
    return rows


class SliceDS(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        im, m = self.pairs[i]
        return torch.from_numpy(im)[None], torch.from_numpy(m.astype(np.float32))[None]


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", required=True, choices=["bladder", "rectum"])
    ap.add_argument("--out", default=os.path.expanduser("~/Datasets/unet2d_v2"))
    ap.add_argument("--loss", default="bce_dice", choices=["bce", "bce_dice"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device("cuda")

    df, max_pixel = load_df(a.organ)
    train_ids, test_ids = split_patients(df, 0.2, 42)                       # identical to the notebook
    fit_ids, ival_ids = split_patients(df, 0.15, a.seed, ids=train_ids)     # internal validation
    json.dump({"test": sorted(test_ids), "internal_val": sorted(ival_ids), "fit": sorted(fit_ids),
               "max_pixel": max_pixel, "args": vars(a)},
              open(os.path.join(a.out, f"split_{a.organ}.json"), "w"), indent=1)
    print(f"{a.organ}: fit {len(fit_ids)} pts, internal val {len(ival_ids)} pts, hold-out test {len(test_ids)} pts")

    fit_pairs = augment(df[df["pat_id"].isin(fit_ids)])
    ival_pairs = [(r["images"], r["masks"]) for _, r in df[df["pat_id"].isin(ival_ids)].iterrows() if r["masks"].any()]
    print(f"training images after augmentation: {len(fit_pairs)}, internal val images: {len(ival_pairs)}", flush=True)
    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(SliceDS(fit_pairs), batch_size=a.batch, shuffle=True, num_workers=4, pin_memory=True, generator=g)
    vl = DataLoader(SliceDS(ival_pairs), batch_size=a.batch, shuffle=False, num_workers=4, pin_memory=True)

    model = UNet().to(dev)
    bce = nn.BCEWithLogitsLoss()
    crit = (lambda o, m: bce(o, m) + dice_loss(o, m)) if a.loss == "bce_dice" else bce
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda")
    best, best_state, no_imp, hist = float("inf"), None, 0, []
    for ep in range(a.epochs):
        t0 = time.time()
        model.train()
        tr = 0.0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            with torch.autocast("cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr += loss.item() * x.size(0)
        tr /= len(tl.dataset)
        model.eval()
        va, vd = 0.0, []
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast("cuda"):
                    o = model(x)
                    loss = crit(o, y)                                    # FIX 1: real validation loss
                va += loss.item() * x.size(0)
                p = (o > 0).float()
                vd += (2 * (p * y).sum((1, 2, 3)) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1e-6)).tolist()
        va /= len(vl.dataset)
        sched.step(va)
        hist.append({"epoch": ep + 1, "train_loss": tr, "val_loss": va, "val_dice": float(np.mean(vd)),
                     "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        print(hist[-1], flush=True)
        if va < best:
            best, no_imp = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # FIX 3
        else:
            no_imp += 1
            if no_imp >= a.patience:
                print(f"early stopping at epoch {ep + 1}; best val loss {best:.4f}")
                break
    torch.save(best_state, os.path.join(a.out, f"model_{a.organ}.pth"))
    pd.DataFrame(hist).to_csv(os.path.join(a.out, f"history_{a.organ}.csv"), index=False)


if __name__ == "__main__":
    main()
