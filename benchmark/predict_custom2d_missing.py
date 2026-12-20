"""Write slice-wise custom U-Net 3D predictions for val cases that don't have one yet."""
import json, os
import numpy as np, SimpleITK as sitk
from evaluate_custom2d import load, predict, RAW, SPLIT, PRED_DIR, NORM, LABEL
models = {o: load(o) for o in ("bladder", "rectum")}
for case in json.load(open(SPLIT))[0]["val"]:
    pf = os.path.join(PRED_DIR, f"{case}.nii.gz")
    if os.path.exists(pf):
        try:
            sitk.ReadImage(pf); continue
        except Exception:
            print("rewriting broken", case)
    img = sitk.ReadImage(os.path.join(RAW, "imagesTr", f"{case}_0000.nii.gz"))
    vol = sitk.GetArrayFromImage(img).astype(np.float32) + 1000.0
    if vol.shape != (88, 512, 512):
        print("skip shape", case, vol.shape); continue
    sag = vol[::-1, ::-1, :] / NORM
    out = np.zeros(vol.shape, np.uint8)
    for o, m in models.items():
        p = predict(m, sag.transpose(2, 0, 1)).transpose(1, 2, 0)
        out[p[::-1, ::-1, :]] = LABEL[o]
    o_img = sitk.GetImageFromArray(out); o_img.CopyInformation(img)
    sitk.WriteImage(o_img, pf, useCompression=True); print("wrote", case)
