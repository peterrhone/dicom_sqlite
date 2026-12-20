"""Writes ../joint_unet_training.ipynb (run once; edit the notebook afterwards, not this file)."""
import os

import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Joint 2D U-Net for bladder and rectum

One U-Net predicts **both organs at once** (two output channels) on five medial sagittal kV-CBCT slices.

Steps:
1. **Extraction** with the existing tools of this repository (`ZipFileContents`, `ImageAndMaskExtractor`,
   `SqliteData`): both organs on the *same* five slices of every CBCT, saved to one SQLite database.
2. **Missing or faulty contours**: a per-slice, per-organ availability flag. Where an organ has no contour, or
   where the slice was removed during the manual cleaning of the single-organ databases, the loss for that organ is
   switched off for that slice, so the model is never told that a missing organ is background.
3. **Shared patient-level split** (`~/Datasets/split_shared_2026-12-19.json`): 111 training patients, 30 test
   patients (P133–P144 plus 18 of P001–P132). nnU-Net uses the same split (fold 1).
4. Training (masked BCE + soft Dice, on-the-fly augmentation, AdamW with cosine schedule, mixed precision,
   best epoch by internal validation DSC).
5. Evaluation on the 30 test patients (DSC, precision, recall, HD95, surface DSC) and saving of the predictions.

All data stays local under `~/Datasets`. Each section can be re-run on its own; extraction resumes where it stopped.
""")

code(r"""
import contextlib, glob, io, json, os, random, sqlite3, sys, time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

REPO = os.path.abspath('.')
sys.path[:0] = [REPO, os.path.join(REPO, 'benchmark')]
from zipfilecontents import ZipFileContents
from ImageAndMaskExtractor import ImageAndMaskExtractor
from sqlitedata import SqliteData
from unet2d import UNet
from metrics import all_metrics

DATA = os.path.expanduser('~/Datasets')
ZIPS = os.path.join(DATA, 'md_data')
OUT = os.path.join(DATA, 'joint2d'); os.makedirs(OUT, exist_ok=True)
DB = os.path.join(OUT, 'images_joint.sqlite')
OLD_DB = os.path.expanduser('~/Nextcloud/Documents/Doktorarbeit_Kuhnt_AI/thesis/images/{o}/images_{o}.sqlite')
SPLIT = json.load(open(os.path.join(DATA, 'split_shared_2026-12-19.json')))
ORGANS = ('bladder', 'rectum')
OFFSETS = (-5, -3, 0, 3, 5)      # slice offsets from the midline (same five slices for both organs)
ROWS, COLS = 88, 512
NORM = 8000.0                    # fixed intensity scaling, as in the single-organ models
SEED = 42
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(dev, torch.__version__, len(SPLIT['train']), 'train /', len(SPLIT['test']), 'test patients')
""")

md(r"""
## 1. Extraction with the repository tools

Same logic as `sqlite_dicom2.py` (save mode), without the GUI, for both organs. For every CBCT series with at most
88 axial slices, the bladder and rectum ROIs are looked up by name, the sagittal slices are generated with
`ImageAndMaskExtractor.get_sag_contour_pixels`, and the five midline slices are stored for **each organ whose ROI
exists**, also when the organ mask happens to be empty on a slice. A missing ROI therefore means "no row" in the
database, which becomes the availability flag later.
""")

code(r"""
def roi_names(ex, organ):
    return sorted({n for n in ex.roi_names_dict if organ in n.lower()})

def extract_zip(fn, db, done):
    zc = ZipFileContents(ZIPS, fn)
    if not zc.contains_dicom_files:
        return 0
    pat = zc.get_patient_id(); n = 0
    for series in zc.get_all_series():
        sid = series.get_series_id()
        if sid in done:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            ex = ImageAndMaskExtractor(series, zc)
        if not ex.has_contours or not (0 < series.get_num_image_files() <= 88):
            continue
        sp = ex.get_voxel_spacing()
        for organ in ORGANS:
            names = roi_names(ex, organ)
            if not names:
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):     # the extractor is chatty
                    sag = ex.get_sag_contour_pixels(names[0])
            except Exception as e:
                print(f'{pat} {sid[-12:]} {organ}: {e}')
                continue
            nvox = int(sum(int((m > 0).sum()) for _, m in sag))
            vol_ml = nvox * sp[0] * sp[1] * sp[2] / 1000
            mid = len(sag) // 2
            for off in OFFSETS:
                img, mask = sag[mid + off]
                db.insert_db(pat, sid, mid + off, img, (mask > 0).astype(np.uint8), organ, vol_ml, nvox, *sp)
                n += 1
    return n

db = SqliteData(DB)
done = {r[0] for r in db.conn.execute('SELECT DISTINCT cbct_id FROM dicom')}
t0 = time.time()
for i, fn in enumerate(sorted(os.listdir(ZIPS))):
    if fn.endswith('.zip'):
        n = extract_zip(fn, db, done)
        if n:
            print(f'{fn}: {n} rows ({time.time() - t0:.0f} s)', flush=True)
db.close()
""")

code(r"""
con = sqlite3.connect(DB)
rows = pd.read_sql('SELECT pat_id, cbct_id, sag_slice_idx, structure_id, img_height, img_width, mask_volume_ml FROM dicom', con)
print(rows.groupby('structure_id').agg(rows=('cbct_id', 'size'), cbcts=('cbct_id', 'nunique'), patients=('pat_id', 'nunique')))
print('image heights:', rows.img_height.value_counts().to_dict())
""")

md(r"""
## 2. Availability flags (missing and faulty contours)

* Organ ROI missing in a CBCT → no rows → flag 0 for that organ on all five slices.
* The single-organ databases (P001–P132) were cleaned by hand; slices with a faulty reference (mislabelled contour,
  bladder contoured only in its lower half, organ not visible) were deleted there. Those deletions are carried over:
  * bladder: the old database used the same five slices, so a deleted slice switches off the bladder on that slice;
  * rectum: the old database used the five central slices (−2…+2), so a CBCT whose rectum entries were deleted or
    incomplete has its rectum switched off on all five slices.
* Patients P133–P144 were never in the old databases and keep their contours as exported.
""")

code(r"""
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
print(len(keys), 'slices;', keys[['has_bladder', 'has_rectum']].mean().round(3).to_dict())
print('slices with neither organ usable:', int(((keys.has_bladder == 0) & (keys.has_rectum == 0)).sum()))
keys = keys[(keys.has_bladder + keys.has_rectum) > 0].reset_index(drop=True)
""")

code(r"""
def load_arrays(keys):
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
            X[i, 0, :img.shape[0], :img.shape[1]] = np.clip(img / NORM, 0, 1)   # zero-pad CBCTs with < 88 slices
            m = np.frombuffer(v[1], np.uint8).reshape(h, w)[:ROWS, :COLS]
            Y[i, c, :m.shape[0], :m.shape[1]] = m
    A = keys[['has_bladder', 'has_rectum']].values.astype(np.float32)
    return X, Y, A

X, Y, A = load_arrays(keys)
print(X.shape, Y.shape, f'{X.nbytes / 1e9:.1f} GB images')
""")

md("## 3. Shared patient-level split")

code(r"""
from sklearn.model_selection import train_test_split

train_pats = [p for p in SPLIT['train'] if p in set(keys.pat_id)]
test_pats = [p for p in SPLIT['test'] if p in set(keys.pat_id)]
vol = rows[rows.structure_id == 'bladder'].groupby('pat_id').mask_volume_ml.mean().reindex(train_pats)
fit_pats, val_pats = train_test_split(train_pats, test_size=0.15, random_state=SEED,
                                      stratify=pd.qcut(vol.fillna(vol.median()), 4, labels=False))
idx = {n: np.where(keys.pat_id.isin(p))[0] for n, p in [('fit', fit_pats), ('val', val_pats), ('test', test_pats)]}
for n, i in idx.items():
    print(f'{n:5s} {keys.pat_id.iloc[i].nunique():3d} patients {keys.cbct_id.iloc[i].nunique():4d} CBCTs {len(i):5d} slices')
assert not set(fit_pats) & set(test_pats) and not set(val_pats) & set(test_pats)
json.dump({'fit': sorted(fit_pats), 'internal_val': sorted(val_pats), 'test': sorted(test_pats)},
          open(os.path.join(OUT, 'split_joint.json'), 'w'), indent=1)
""")

md(r"""
## 4. Training

Changes compared with the single-organ models (architecture unchanged, `unet2d.UNet`, now with 2 output channels):
* **one model, two sigmoid outputs** (bladder, rectum), loss masked per organ with the availability flags;
* **on-the-fly augmentation** on the GPU (new random transform each epoch instead of five fixed copies):
  rotation ±10°, shear ±0.1, scaling 0.9–1.1, small shifts, Gaussian noise, brightness/contrast ±10 %.
  No horizontal flip: in a sagittal slice it swaps anterior and posterior, which never occurs in real anatomy;
* **AdamW** with a short warm-up and a cosine learning-rate schedule, mixed precision, gradient clipping;
* model selection by the **mean DSC on the internal validation patients**: all 150 epochs are trained so the
  cosine learning-rate schedule runs to its end, and the epoch with the best validation DSC is kept.
""")

code(r"""
CFG = dict(epochs=150, batch=16, lr=1e-3, wd=1e-4, warmup=5, patience=None)   # full cosine schedule, no early stop

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def augment(x, y):
    # x: B,1,H,W float, y: B,2,H,W float, on the GPU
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
    # BCE + soft Dice per organ, only where the organ's reference is available (a: B,2)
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

def val_dsc(model):
    P = predict(model, X[idx['val']])
    d = {o: np.mean([dice_np(P[k, c], Y[i, c].astype(bool)) for k, i in enumerate(idx['val']) if A[i, c]])
         for c, o in enumerate(ORGANS)}
    return d, float(np.mean(list(d.values())))
""")

code(r"""
seed_all(SEED)
model = UNet(in_channels=1, out_channels=2).to(dev)
print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters')
opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
steps = CFG['epochs'] * int(np.ceil(len(idx['fit']) / CFG['batch']))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG['lr'], total_steps=steps,
                                            pct_start=CFG['warmup'] / CFG['epochs'], anneal_strategy='cos')
scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
Xt, Yt, At = (torch.from_numpy(X[idx['fit']]), torch.from_numpy(Y[idx['fit']]), torch.from_numpy(A[idx['fit']]))
hist, best, wait = [], -1, 0
t0 = time.time()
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
    d, m = val_dsc(model)
    hist.append(dict(epoch=ep, train_loss=np.mean(tl), val_dsc_bladder=d['bladder'], val_dsc_rectum=d['rectum'],
                     val_dsc_mean=m, lr=sched.get_last_lr()[0], sec=time.time() - t0))
    flag = ''
    if m > best:
        best, wait, flag = m, 0, ' *'
        torch.save(model.state_dict(), os.path.join(OUT, 'model_joint.pth'))
    else:
        wait += 1
    print(f"ep {ep:3d} loss {np.mean(tl):.4f} val DSC bladder {d['bladder']:.3f} rectum {d['rectum']:.3f}{flag} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    if CFG['patience'] and wait >= CFG['patience']:
        print('early stopping'); break
hist = pd.DataFrame(hist); hist.to_csv(os.path.join(OUT, 'history_joint.csv'), index=False)
print(f'best mean val DSC {best:.3f} at epoch {int(hist.val_dsc_mean.idxmax()) + 1}; '
      f'training time {hist.sec.iloc[-1] / 60:.1f} min')
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(hist.epoch, hist.train_loss); ax[0].set_title('training loss (masked BCE + Dice)'); ax[0].set_xlabel('epoch')
for o in ORGANS:
    ax[1].plot(hist.epoch, hist[f'val_dsc_{o}'], label=o)
ax[1].axvline(hist.val_dsc_mean.idxmax() + 1, color='gray', ls='--', label='selected epoch')
ax[1].set_title('internal validation DSC'); ax[1].set_xlabel('epoch'); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 5. Evaluation on the 30 test patients

Metrics per slice (only where the organ's reference is available), averaged over the five slices of a CBCT and then
over CBCTs, as in the thesis. Predictions are saved for the comparison with nnU-Net.
""")

code(r"""
model.load_state_dict(torch.load(os.path.join(OUT, 'model_joint.pth'), map_location=dev))
ti = idx['test']; P = predict(model, X[ti])
recs = []
sp_cache = rows.drop_duplicates('cbct_id').set_index('cbct_id')
for k, i in enumerate(ti):
    kk = keys.iloc[i]
    for c, o in enumerate(ORGANS):
        if not A[i, c]:
            continue
        m = all_metrics(P[k, c], Y[i, c].astype(bool), spacing=(1.98849, 0.90802))
        recs.append(dict(pat_id=kk.pat_id, cbct_id=kk.cbct_id, slice=kk.sag_slice_idx, organ=o, **m))
res = pd.DataFrame(recs); res.to_csv(os.path.join(OUT, 'test_metrics_per_slice.csv'), index=False)
per_cbct = res.groupby(['organ', 'pat_id', 'cbct_id']).mean(numeric_only=True).reset_index()
cols = ['dsc', 'precision', 'recall', 'hd95_mm', 'msd_mm', 'sdsc_2mm', 'sdsc_3mm']
summary = per_cbct.groupby('organ')[cols].agg(['mean', 'std']).round(3)
print(per_cbct.groupby('organ').cbct_id.nunique().to_dict(), 'test CBCTs'); summary
""")

code(r"""
np.savez_compressed(os.path.join(DATA, 'predictions', 'joint2d_test.npz'), pred=P.astype(np.uint8),
                    pat_id=keys.pat_id.values[ti], cbct_id=keys.cbct_id.values[ti],
                    slice=keys.sag_slice_idx.values[ti], avail=A[ti])
print('saved', os.path.join(DATA, 'predictions', 'joint2d_test.npz'))
""")

code(r"""
# best and worst test CBCTs (mean DSC over both organs): image, reference (solid) and prediction (dashed)
from skimage import measure
cb = per_cbct.groupby('cbct_id').dsc.mean().sort_values()
show = list(cb.index[:2]) + list(cb.index[-2:])
fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
for ax, cid in zip(axes, show):
    k = [n for n, i in enumerate(ti) if keys.cbct_id.iloc[i] == cid and keys.sag_slice_idx.iloc[i] == keys[keys.cbct_id == cid].sag_slice_idx.median()]
    k = k[0] if k else [n for n, i in enumerate(ti) if keys.cbct_id.iloc[i] == cid][0]
    i = ti[k]
    ax.imshow(X[i, 0], cmap='gray', aspect=1.98849 / 0.90802)
    for c, col in enumerate(('gold', 'deepskyblue')):
        for ct in measure.find_contours(Y[i, c].astype(float), 0.5):
            ax.plot(ct[:, 1], ct[:, 0], color=col, lw=1.2)
        for ct in measure.find_contours(P[k, c].astype(float), 0.5):
            ax.plot(ct[:, 1], ct[:, 0], color=col, lw=1.2, ls='--')
    ax.set_title(f'{keys.pat_id.iloc[i]}  mean DSC {cb[cid]:.2f}'); ax.axis('off')
plt.tight_layout(); plt.show()
""")

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "joint_unet_training.ipynb")
nbf.write(nb, out)
print("wrote", os.path.abspath(out))
