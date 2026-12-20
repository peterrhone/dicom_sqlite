"""Inference-time benchmark for the custom 2D sagittal-slice U-Net pipeline.

For each CBCT the steps of thesis Table 'runtime' are timed separately:
  load    read the CBCT series (88 DICOM files) from the local patient zip
  extract stack the volume and cut the medial sagittal slices, normalise (/8000)
  bladder bladder U-Net on those slices (one batch)
  rectum  rectum U-Net on those slices (one batch)
  overlay threshold at 0.5 and build an RGB overlay per slice
Additionally, 'full volume 2D' runs each U-Net on *all* sagittal slices of the
CBCT (512), which is what a slice-wise 2D model needs to produce a 3D result.

Run on GPU and CPU:
    python time_custom_2d.py --device cuda --n 20
    python time_custom_2d.py --device cpu  --n 5
Results go to benchmark/results/timing_custom2d_<device>.csv (per CBCT and step).
"""
import argparse
import csv
import os
import platform
import resource
import time
import zipfile

import numpy as np
import pydicom
import torch

from unet2d import UNet

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_DATA = os.environ.get("MD_DATA_DIR", os.path.expanduser("~/Datasets/md_data"))
CASES = os.path.expanduser("~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT/cases.csv")
# slice indices used in the thesis databases (x column of the 512x512 CBCT)
SLICES = {"bladder": [251, 253, 256, 259, 261], "rectum": [254, 255, 256, 257, 258]}
NORM = 8000.0


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def index_zip(path, uid):
    """Return the zip member names of one CT series (not timed: a PACS export
    would deliver only this series)."""
    z = zipfile.ZipFile(path)
    names = []
    for n in z.namelist():
        if n.endswith(".dcm") and "/CT" in n:
            ds = pydicom.dcmread(z.open(n), stop_before_pixels=True)
            if ds.SeriesInstanceUID == uid:
                names.append(n)
    return names


def load_series(path, names):
    z = zipfile.ZipFile(path)
    dss = [pydicom.dcmread(z.open(n)) for n in names]
    dss.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    return np.stack([d.pixel_array for d in dss])            # raw values, as in the SQLite DBs


def load_model(path, dev):
    m = UNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=20, help="number of CBCTs")
    ap.add_argument("--patients", default="P133-P144", help="range of patient IDs to draw CBCTs from")
    ap.add_argument("--bladder_model", default=os.path.join(REPO, "model_bladder.pth"))
    ap.add_argument("--rectum_model", default=os.path.join(REPO, "model_rectum.pth"))
    ap.add_argument("--joint", default=None, help="joint bladder+rectum model (UNet(1, 2)); one pass on slices 251-261")
    ap.add_argument("--full_volume", action="store_true", help="also time all 512 sagittal slices")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    torch.backends.cudnn.benchmark = False

    lo, hi = (int(p[1:]) for p in a.patients.split("-"))
    cases = [r for r in csv.DictReader(open(CASES))
             if r["status"] == "ok" and lo <= int(r["pat_id"][1:]) <= hi][: a.n]

    if a.joint:
        jm = UNet(1, 2)
        jm.load_state_dict(torch.load(a.joint, map_location="cpu"))
        models = {"joint": jm.to(dev).eval()}
    else:
        models = {"bladder": load_model(a.bladder_model, dev), "rectum": load_model(a.rectum_model, dev)}
    # warm-up (CUDA context, cuDNN algorithm selection)
    with torch.no_grad():
        for m in models.values():
            for bs in (5, 32):
                m(torch.zeros(bs, 1, 88, 512, device=dev))
    sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for c in cases:
        zpath = os.path.join(DEFAULT_DATA, c["pat_id"] + ".zip")
        names = index_zip(zpath, c["series_uid"])
        t = {}
        t0 = time.perf_counter()
        vol = load_series(zpath, names)
        t["load"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        sag = vol[::-1, ::-1, :].astype(np.float32) / NORM         # (Z, Y, X) -> sagittal planes along X
        sl = {"bladder": SLICES["bladder"], "rectum": SLICES["bladder"] if a.joint else SLICES["rectum"]}
        inputs = {o: torch.from_numpy(np.ascontiguousarray(sag[:, :, sl[o]].transpose(2, 0, 1)))[:, None].to(dev)
                  for o in (["bladder"] if a.joint else SLICES)}
        sync(dev)
        t["extract"] = time.perf_counter() - t0

        probs = {}
        with torch.no_grad():
            if a.joint:
                t0 = time.perf_counter()
                pj = torch.sigmoid(models["joint"](inputs["bladder"]))      # same five slices for both organs
                sync(dev)
                t["segment"] = time.perf_counter() - t0
                probs = {"bladder": pj[:, :1], "rectum": pj[:, 1:]}
            else:
                for o, m in models.items():
                    t0 = time.perf_counter()
                    probs[o] = torch.sigmoid(m(inputs[o]))
                    sync(dev)
                    t[o] = time.perf_counter() - t0

        t0 = time.perf_counter()
        overlays = []
        img = inputs["bladder"][:, 0].cpu().numpy()
        b = (probs["bladder"][:, 0] > 0.5).cpu().numpy()
        r = (probs["rectum"][:, 0] > 0.5).cpu().numpy()
        for k in range(img.shape[0]):
            rgb = np.repeat(np.clip(img[k], 0, 1)[..., None], 3, axis=2)
            rgb[b[k]] = 0.5 * rgb[b[k]] + 0.5 * np.array([1.0, 0.85, 0.0])
            rgb[r[k]] = 0.5 * rgb[r[k]] + 0.5 * np.array([0.1, 0.4, 1.0])
            overlays.append((rgb * 255).astype(np.uint8))
        t["overlay"] = time.perf_counter() - t0
        t["total_5slice"] = sum(t[s] for s in ("load", "extract", "segment", "bladder", "rectum", "overlay") if s in t)

        if a.full_volume:
            allslices = torch.from_numpy(np.ascontiguousarray(sag.transpose(2, 0, 1)))[:, None]
            with torch.no_grad():
                for o, m in models.items():
                    sync(dev)
                    t0 = time.perf_counter()
                    for i in range(0, allslices.shape[0], 32):
                        m(allslices[i:i + 32].to(dev)).sigmoid_().cpu()
                    sync(dev)
                    t[f"{o}_all512"] = time.perf_counter() - t0
        rows.append({"case": c["case"], "pat_id": c["pat_id"], **{k: round(v, 5) for k, v in t.items()}})
        print(rows[-1], flush=True)

    peak_gpu = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"timing_{'joint2d' if a.joint else 'custom2d'}_{dev.type}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out.replace(".csv", "_meta.txt"), "w") as f:
        f.write(f"device={dev} torch={torch.__version__} cuda={torch.version.cuda} "
                f"gpu={torch.cuda.get_device_name() if dev.type == 'cuda' else '-'} cpu={platform.processor() or platform.machine()} "
                f"threads={torch.get_num_threads()} n={len(rows)} peak_gpu_MiB={peak_gpu:.0f} peak_rss_MiB={peak_rss:.0f}\n")
    print(open(out.replace(".csv", "_meta.txt")).read())


if __name__ == "__main__":
    main()
