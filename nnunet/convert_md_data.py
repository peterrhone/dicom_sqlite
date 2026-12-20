"""Convert the patient zip files (one zip per patient, CBCT + RTSTRUCT) into 3D
NIfTI volumes and label maps in nnU-Net v2 raw format.

Labels: 0 background, 1 bladder, 2 rectum (exact ROI names 'Bladder' / 'Rectum').
Masks are rasterised from the contour polygons (even-odd point-in-polygon fill,
so holes are kept), not convex hulls.

Only CBCT series (<= MAX_SLICES slices) that have an RT structure set with both
Bladder and Rectum are exported. One nnU-Net case per CBCT, named
PELV_<patient>_<nn>. A cases.csv maps cases to patient and SeriesInstanceUID.

Patient data stays local: write the output under ~/Datasets, never into a
synced folder.

Usage:
    python convert_md_data.py [--src ~/Datasets/md_data] [--out ~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT]
"""
import argparse
import csv
import glob
import json
import os
import zipfile
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pydicom
import SimpleITK as sitk
from skimage.draw import polygon

MAX_SLICES = 100          # planning CTs have ~150 slices, CBCTs 88
LABELS = {"background": 0, "bladder": 1, "rectum": 2}
ROI_NAMES = {"bladder": "bladder", "rectum": "rectum"}   # exact, case-insensitive


def read_zip(path):
    """Return {series_uid: {'ct': [ds,...], 'rs': [ds,...]}} for one zip."""
    z = zipfile.ZipFile(path)
    series = defaultdict(lambda: {"ct": [], "rs": []})
    for name in z.namelist():
        if not name.endswith(".dcm"):
            continue
        ds = pydicom.dcmread(z.open(name))
        cls = ds.SOPClassUID.name
        if cls == "CT Image Storage":
            series[ds.SeriesInstanceUID]["ct"].append(ds)
        elif cls == "RT Structure Set Storage":
            uid = (ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                   .RTReferencedSeriesSequence[0].SeriesInstanceUID)
            series[uid]["rs"].append(ds)
    return series


def rasterise(rs, roi_number, slices, shape):
    """Fill all contours of one ROI into a (Z, Y, X) uint8 mask."""
    z_pos = np.array([float(s.ImagePositionPatient[2]) for s in slices])
    uid_to_k = {s.SOPInstanceUID: k for k, s in enumerate(slices)}
    origin = np.array(slices[0].ImagePositionPatient, dtype=float)
    dy, dx = (float(v) for v in slices[0].PixelSpacing)   # row spacing, column spacing
    mask = np.zeros(shape, dtype=np.uint8)
    roi = [r for r in rs.ROIContourSequence if r.ReferencedROINumber == roi_number]
    if not roi or not hasattr(roi[0], "ContourSequence"):
        return None
    for c in roi[0].ContourSequence:
        pts = np.array(c.ContourData, dtype=float).reshape(-1, 3)
        k = None
        if hasattr(c, "ContourImageSequence"):
            k = uid_to_k.get(c.ContourImageSequence[0].ReferencedSOPInstanceUID)
        if k is None:
            k = int(np.argmin(np.abs(z_pos - pts[0, 2])))
        cols = (pts[:, 0] - origin[0]) / dx
        rows = (pts[:, 1] - origin[1]) / dy
        rr, cc = polygon(rows, cols, shape[1:])
        layer = np.zeros(shape[1:], dtype=np.uint8)
        layer[rr, cc] = 1
        mask[k] ^= layer          # even-odd: inner contours become holes
    return mask


def convert_patient(args):
    zpath, out_dir = args
    pat = os.path.basename(zpath).split(".")[0]
    rows = []
    try:
        series = read_zip(zpath)
    except Exception as e:  # noqa: BLE001
        return [{"pat_id": pat, "status": f"zip error: {e}"}]
    n = 0
    for uid, d in sorted(series.items(), key=lambda kv: min(
            (s.get("AcquisitionDate", "") + s.get("AcquisitionTime", "") for s in kv[1]["ct"]), default="")):
        cts = d["ct"]
        if not cts or len(cts) > MAX_SLICES or not d["rs"]:
            continue
        if len(d["rs"]) != 1:
            rows.append({"pat_id": pat, "series_uid": uid, "status": f"{len(d['rs'])} RS files"})
            continue
        rs = d["rs"][0]
        cts.sort(key=lambda s: float(s.ImagePositionPatient[2]))
        iop = [round(float(v)) for v in cts[0].ImageOrientationPatient]
        if iop != [1, 0, 0, 0, 1, 0]:
            rows.append({"pat_id": pat, "series_uid": uid, "status": f"orientation {iop}"})
            continue
        names = {r.ROIName.strip().lower(): r.ROINumber for r in rs.StructureSetROISequence}
        if not all(v in names for v in ROI_NAMES.values()):
            rows.append({"pat_id": pat, "series_uid": uid, "status": "missing bladder/rectum"})
            continue
        vol = np.stack([s.pixel_array.astype(np.float32) * float(s.RescaleSlope) + float(s.RescaleIntercept)
                        for s in cts])
        lab = np.zeros(vol.shape, dtype=np.uint8)
        vols_ml = {}
        dy, dx = (float(v) for v in cts[0].PixelSpacing)
        dz = float(np.median(np.diff([float(s.ImagePositionPatient[2]) for s in cts])))
        ok = True
        for organ, roi_name in ROI_NAMES.items():
            m = rasterise(rs, names[roi_name], cts, vol.shape)
            if m is None or m.sum() == 0:
                ok = False
                break
            overlap = int(((lab > 0) & (m > 0)).sum())
            lab[m > 0] = LABELS[organ]          # rectum overwrites bladder on overlap
            vols_ml[organ] = m.sum() * dx * dy * dz / 1000.0
            vols_ml[organ + "_overlap_vox"] = overlap
        if not ok:
            rows.append({"pat_id": pat, "series_uid": uid, "status": "empty contour"})
            continue
        n += 1
        case = f"PELV_{pat}_{n:02d}"
        origin = [float(v) for v in cts[0].ImagePositionPatient]
        for arr, path, dtype in [(vol, f"imagesTr/{case}_0000.nii.gz", np.int16),
                                 (lab, f"labelsTr/{case}.nii.gz", np.uint8)]:
            img = sitk.GetImageFromArray(arr.astype(dtype))
            img.SetSpacing((dx, dy, dz))
            img.SetOrigin(origin)
            sitk.WriteImage(img, os.path.join(out_dir, path), useCompression=True)
        rows.append({"pat_id": pat, "series_uid": uid, "case": case, "status": "ok",
                     "n_slices": vol.shape[0], "dx": dx, "dy": dy, "dz": dz,
                     "bladder_ml": round(vols_ml["bladder"], 2), "rectum_ml": round(vols_ml["rectum"], 2),
                     "overlap_vox": vols_ml["rectum_overlap_vox"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("MD_DATA_DIR", os.path.expanduser("~/Datasets/md_data")))
    ap.add_argument("--out", default=os.path.expanduser("~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for sub in ("imagesTr", "labelsTr"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    zips = sorted(glob.glob(os.path.join(a.src, "*.zip")))
    print(f"{len(zips)} zip files in {a.src}")
    all_rows = []
    with Pool(a.workers) as pool:
        for rows in pool.imap_unordered(convert_patient, [(z, a.out) for z in zips]):
            all_rows.extend(rows)
            ok = sum(r.get("status") == "ok" for r in rows)
            print(f"{rows[0]['pat_id'] if rows else '?'}: {ok} CBCTs", flush=True)
    all_rows.sort(key=lambda r: (r["pat_id"], r.get("case", "~")))
    keys = ["pat_id", "case", "series_uid", "status", "n_slices", "dx", "dy", "dz",
            "bladder_ml", "rectum_ml", "overlap_vox"]
    with open(os.path.join(a.out, "cases.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    n_ok = sum(r.get("status") == "ok" for r in all_rows)
    json.dump({"channel_names": {"0": "CT"}, "labels": LABELS, "numTraining": n_ok,
               "file_ending": ".nii.gz", "name": "PelvisCBCT",
               "description": "kV-CBCT bladder/rectum, Leipzig (pseudonymised, local only)"},
              open(os.path.join(a.out, "dataset.json"), "w"), indent=2)
    print(f"done: {n_ok} cases from {len({r['pat_id'] for r in all_rows if r.get('status') == 'ok'})} patients")


if __name__ == "__main__":
    main()
