"""Inference-time benchmark for nnU-Net v2 (2d and 3d_fullres) on whole CBCT volumes.

Timed per CBCT: load NIfTI, nnU-Net preprocessing + sliding-window prediction
(+ test-time mirroring if enabled), resampling/export to a label array.
Uses the same CBCTs as time_custom_2d.py (patients P133-P144 by default).

    source ../nnunet/env.sh
    python time_nnunet.py --config 3d_fullres --device cuda --n 20
    python time_nnunet.py --config 2d --device cuda --n 20 --no_mirroring
"""
import argparse
import csv
import os
import resource
import time

import numpy as np
import SimpleITK as sitk
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.expanduser("~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT")
RESULTS = os.environ.get("nnUNet_results", os.path.expanduser("~/Datasets/nnUNet_results"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="3d_fullres")
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--fold", default="0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--patients", default="P133-P144")
    ap.add_argument("--no_mirroring", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    lo, hi = (int(p[1:]) for p in a.patients.split("-"))
    cases = [r for r in csv.DictReader(open(os.path.join(RAW, "cases.csv")))
             if r["status"] == "ok" and lo <= int(r["pat_id"][1:]) <= hi][: a.n]

    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not a.no_mirroring,
                           perform_everything_on_device=dev.type == "cuda", device=dev, verbose=False,
                           verbose_preprocessing=False, allow_tqdm=False)
    model_dir = os.path.join(RESULTS, "Dataset501_PelvisCBCT", f"{a.trainer}__nnUNetPlans__{a.config}")
    pred.initialize_from_trained_model_folder(model_dir, use_folds=(int(a.fold) if a.fold != "all" else "all",),
                                              checkpoint_name="checkpoint_final.safetensors")

    def run(case):
        t = {}
        t0 = time.perf_counter()
        img = sitk.ReadImage(os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz"))
        arr = sitk.GetArrayFromImage(img).astype(np.float32)[None]
        props = {"spacing": list(img.GetSpacing())[::-1]}
        t["load"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        seg = pred.predict_single_npy_array(arr, props, None, None, False)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t["predict"] = time.perf_counter() - t0
        t["total"] = t["load"] + t["predict"]
        return t, seg

    run(cases[0]["case"])                      # warm-up
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for c in cases:
        t, _ = run(c["case"])
        rows.append({"case": c["case"], "pat_id": c["pat_id"], **{k: round(v, 4) for k, v in t.items()}})
        print(rows[-1], flush=True)
    tag = f"{a.config}_{dev.type}{'_nomirror' if a.no_mirroring else ''}"
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"timing_nnunet_{tag}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    peak_gpu = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    open(out.replace(".csv", "_meta.txt"), "w").write(
        f"config={a.config} device={dev} mirroring={not a.no_mirroring} n={len(rows)} threads={torch.get_num_threads()} "
        f"peak_gpu_MiB={peak_gpu:.0f} peak_rss_MiB={peak_rss:.0f}\n")


if __name__ == "__main__":
    main()
