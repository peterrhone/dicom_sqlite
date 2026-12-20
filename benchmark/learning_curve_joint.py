"""Learning curve of the joint 2D U-Net: retrain on nested subsets of the training (fit) patients.

Same data, flags, augmentation, loss, optimiser, schedule (150 epochs, one-cycle cosine) and internal validation
patients as joint_unet_training.ipynb; only the fit patients are subsampled (nested random subsets, seed 42).
Every model is tested on the same 30 test patients (five medial slices, metrics per CBCT).
The 100 % point is the existing model (~/Datasets/joint2d/test_metrics_per_slice.csv).

    python learning_curve_joint.py [--sizes 10 20 30 45 60 75]
Writes ~/Datasets/joint2d/learning_curve/n<NN>/{model.pth,history.csv,test_metrics_per_slice.csv} (resumable:
finished sizes are skipped) and benchmark/results/learning_curve_joint.csv.
"""
import argparse
import json
import os
import random
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics import all_metrics  # noqa: E402
from unet2d import UNet  # noqa: E402

DATA = os.path.expanduser('~/Datasets')
J = os.path.join(DATA, 'joint2d')
LC = os.path.join(J, 'learning_curve')
DB = os.path.join(J, 'images_joint.sqlite')
OLD_DB = os.path.expanduser('~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis/images/{o}/images_{o}.sqlite')
ORGANS = ('bladder', 'rectum')
ROWS, COLS, NORM, SEED = 88, 512, 8000.0, 42
CFG = dict(epochs=150, batch=16, lr=1e-3, wd=1e-4, warmup=5)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def load():
    con = sqlite3.connect(DB)
    rows = pd.read_sql('SELECT pat_id, cbct_id, sag_slice_idx, structure_id FROM dicom', con)
    old = {o: pd.read_sql('SELECT pat_id, cbct_id, sag_slice_idx FROM dicom', sqlite3.connect(OLD_DB.format(o=o))) for o in ORGANS}
    old_pats = set(old['bladder'].pat_id) | set(old['rectum'].pat_id)
    old_bl = set(zip(old['bladder'].cbct_id, old['bladder'].sag_slice_idx))
    rect_ok = set(old['rectum'].groupby('cbct_id').size().loc[lambda s: s == 5].index)
    keys = rows[['pat_id', 'cbct_id', 'sag_slice_idx']].drop_duplicates().reset_index(drop=True)
    have = set(zip(rows.cbct_id, rows.sag_slice_idx, rows.structure_id))

    def flag(r, organ):
        if (r.cbct_id, r.sag_slice_idx, organ) not in have:
            return 0
        if r.pat_id in old_pats:
            if organ == 'bladder' and (r.cbct_id, r.sag_slice_idx) not in old_bl:
                return 0
            if organ == 'rectum' and r.cbct_id not in rect_ok:
                return 0
        return 1
    for o in ORGANS:
        keys[f'has_{o}'] = keys.apply(flag, axis=1, organ=o)
    keys = keys[(keys.has_bladder + keys.has_rectum) > 0].reset_index(drop=True)
    q = {}
    for r in con.execute('SELECT cbct_id, sag_slice_idx, structure_id, cbct_image, cbct_mask, img_height, img_width FROM dicom'):
        q[(r[0], r[1], r[2])] = r[3:]
    X = np.zeros((len(keys), 1, ROWS, COLS), np.float32)
    Y = np.zeros((len(keys), 2, ROWS, COLS), np.uint8)
    for i, k in enumerate(keys.itertuples()):
        for c, o in enumerate(ORGANS):
            v = q.get((k.cbct_id, k.sag_slice_idx, o))
            if v is None:
                continue
            h, w = v[2], v[3]
            img = np.frombuffer(v[0], np.uint16).reshape(h, w)[:ROWS, :COLS]
            X[i, 0, :img.shape[0], :img.shape[1]] = np.clip(img / NORM, 0, 1)
            m = np.frombuffer(v[1], np.uint8).reshape(h, w)[:ROWS, :COLS]
            Y[i, c, :m.shape[0], :m.shape[1]] = m
    A = keys[['has_bladder', 'has_rectum']].values.astype(np.float32)
    return keys, X, Y, A


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def augment(x, y):
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) * 2 - 1) * np.deg2rad(10)
    shear = (torch.rand(B, device=x.device) * 2 - 1) * 0.1
    sc = 0.9 + torch.rand(B, device=x.device) * 0.2
    tx, ty = [(torch.rand(B, device=x.device) * 2 - 1) * 0.05 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + shear, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    y = (F.grid_sample(y, grid, mode='nearest', padding_mode='zeros', align_corners=False) > 0.5).float()
    gain = 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.1
    bias = (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * 0.02
    x = x * gain + bias + torch.randn_like(x) * 0.03 * (torch.rand(B, 1, 1, 1, device=x.device) < 0.5)
    return x, y


def masked_loss(logits, y, a):
    w = a[:, :, None, None]
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction='none') * w).sum() / (w.sum() * y[0, 0].numel() + 1e-6)
    p = torch.sigmoid(logits)
    inter, den = (p * y).sum((2, 3)), (p + y).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return bce + (dice * a).sum() / (a.sum() + 1e-6)


@torch.no_grad()
def predict(model, Xn, bs=32):
    model.eval(); out = []
    for i in range(0, len(Xn), bs):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            out.append(torch.sigmoid(model(torch.from_numpy(Xn[i:i + bs]).to(dev))).float().cpu().numpy())
    return np.concatenate(out) > 0.5


def dice_np(p, g):
    s = p.sum() + g.sum()
    return 2 * (p & g).sum() / s if s else 1.0


def train(X, Y, A, fit, val, out):
    seed_all(SEED)
    model = UNet(in_channels=1, out_channels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    steps = CFG['epochs'] * int(np.ceil(len(fit) / CFG['batch']))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG['lr'], total_steps=steps,
                                                pct_start=CFG['warmup'] / CFG['epochs'], anneal_strategy='cos')
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    Xt, Yt, At = torch.from_numpy(X[fit]), torch.from_numpy(Y[fit]), torch.from_numpy(A[fit])
    hist, best, t0 = [], -1, time.time()
    for ep in range(1, CFG['epochs'] + 1):
        model.train(); perm = torch.randperm(len(Xt)); tl = []
        for b in range(0, len(perm), CFG['batch']):
            j = perm[b:b + CFG['batch']]
            x, y, a = Xt[j].to(dev), Yt[j].to(dev).float(), At[j].to(dev)
            x, y = augment(x, y)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
                logits = model(x)
            loss = masked_loss(logits.float(), y, a)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl.append(loss.item())
        P = predict(model, X[val])
        d = {o: np.mean([dice_np(P[k, c], Y[i, c].astype(bool)) for k, i in enumerate(val) if A[i, c]])
             for c, o in enumerate(ORGANS)}
        m = float(np.mean(list(d.values())))
        hist.append(dict(epoch=ep, train_loss=np.mean(tl), val_dsc_bladder=d['bladder'], val_dsc_rectum=d['rectum'],
                         val_dsc_mean=m, sec=time.time() - t0))
        if m > best:
            best = m
            torch.save(model.state_dict(), os.path.join(out, 'model.pth'))
        if ep % 10 == 0:
            print(f'  ep {ep} val {m:.3f} best {best:.3f} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    pd.DataFrame(hist).to_csv(os.path.join(out, 'history.csv'), index=False)
    model.load_state_dict(torch.load(os.path.join(out, 'model.pth'), map_location=dev))
    return model


def test(model, keys, X, Y, A, ti):
    P = predict(model, X[ti]); recs = []
    for k, i in enumerate(ti):
        kk = keys.iloc[i]
        for c, o in enumerate(ORGANS):
            if A[i, c]:
                m = all_metrics(P[k, c], Y[i, c].astype(bool), spacing=(1.98849, 0.90802))
                recs.append(dict(pat_id=kk.pat_id, cbct_id=kk.cbct_id, slice=kk.sag_slice_idx, organ=o, **m))
    return pd.DataFrame(recs)


def summarise(res, n, n_fit_total, cbcts, minutes):
    cb = res.groupby(['organ', 'cbct_id']).mean(numeric_only=True).reset_index()
    return [dict(n_patients=n, frac=n / n_fit_total, fit_cbcts=cbcts, organ=o, dsc_mean=g.dsc.mean(), dsc_sd=g.dsc.std(),
                 hd95_mm=g.hd95_mm.mean(), sdsc_2mm=g.sdsc_2mm.mean(), n_test_cbcts=len(g), train_min=minutes)
            for o, g in cb.groupby('organ')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', type=int, nargs='+', default=[10, 20, 30, 45, 60, 75])
    args = ap.parse_args()
    sp = json.load(open(os.path.join(J, 'split_joint.json')))
    keys, X, Y, A = load()
    idx = lambda pats: np.where(keys.pat_id.isin(pats))[0]
    val, ti = idx(sp['internal_val']), idx(sp['test'])
    order = list(np.random.RandomState(SEED).permutation(sorted(sp['fit'])))   # nested subsets
    N = len(order)
    out_rows = []
    for n in sorted(args.sizes):
        out = os.path.join(LC, f'n{n:02d}'); os.makedirs(out, exist_ok=True)
        pats = order[:n]; fit = idx(pats)
        f = os.path.join(out, 'test_metrics_per_slice.csv')
        if not os.path.exists(f):
            print(f'n={n} patients, {keys.cbct_id.iloc[fit].nunique()} CBCTs, {len(fit)} slices', flush=True)
            json.dump({'fit': sorted(pats)}, open(os.path.join(out, 'patients.json'), 'w'), indent=1)
            model = train(X, Y, A, fit, val, out)
            test(model, keys, X, Y, A, ti).to_csv(f, index=False)
        h = pd.read_csv(os.path.join(out, 'history.csv'))
        out_rows += summarise(pd.read_csv(f), n, N, keys.cbct_id.iloc[fit].nunique(), h.sec.iloc[-1] / 60)
        pd.DataFrame(out_rows).to_csv(os.path.join(HERE, 'results', 'learning_curve_joint.csv'), index=False)
    full = pd.read_csv(os.path.join(J, 'test_metrics_per_slice.csv'))
    hj = pd.read_csv(os.path.join(J, 'history_joint.csv'))
    out_rows += summarise(full, N, N, keys.cbct_id.iloc[idx(sp['fit'])].nunique(), hj.sec.iloc[-1] / 60)
    df = pd.DataFrame(out_rows); df.to_csv(os.path.join(HERE, 'results', 'learning_curve_joint.csv'), index=False)
    print(df.round(3).to_string())


if __name__ == '__main__':
    main()
