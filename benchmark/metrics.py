"""Segmentation metrics in physical units (2D slices and 3D volumes, anisotropic spacing)."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from scipy.spatial.distance import directed_hausdorff

SDSC_TOL_MM = (2.0, 3.0)   # surface-DSC tolerances in mm


def _surface(m):
    return m & ~binary_erosion(m, generate_binary_structure(m.ndim, 1), border_value=0)


def surface_distances(pred, gt, spacing):
    """Distances (mm) from each surface voxel of pred to gt surface and vice versa."""
    sp, sg = _surface(pred), _surface(gt)
    dt_g = distance_transform_edt(~sg, sampling=spacing)
    dt_p = distance_transform_edt(~sp, sampling=spacing)
    return dt_g[sp], dt_p[sg]


def overlap(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    ps, gs = pred.sum(), gt.sum()
    dice = 2 * tp / (ps + gs) if ps + gs else 1.0
    prec = tp / ps if ps else np.nan
    rec = tp / gs if gs else np.nan
    return dice, prec, rec


def all_metrics(pred, gt, spacing):
    """pred, gt: boolean arrays. Returns dict with DSC, precision, recall, HD/HD95/MSD in mm and surface DSC at 2 and 3 mm.
    Distances are NaN when either mask is empty."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    dice, prec, rec = overlap(pred, gt)
    out = {"dsc": dice, "precision": prec, "recall": rec, "empty_pred": int(pred.sum() == 0)}
    if pred.any() and gt.any():
        d1, d2 = surface_distances(pred, gt, spacing)
        d = np.concatenate([d1, d2])
        out.update(hd_mm=max(d1.max(), d2.max()), hd95_mm=max(np.percentile(d1, 95), np.percentile(d2, 95)),
                   msd_mm=d.mean())
        for tau in SDSC_TOL_MM:   # surface DSC (Nikolov et al. 2021), boundary-point approximation
            out[f"sdsc_{tau:g}mm"] = ((d1 <= tau).sum() + (d2 <= tau).sum()) / (len(d1) + len(d2))
    else:
        out.update(hd_mm=np.nan, hd95_mm=np.nan, msd_mm=np.nan)
        for tau in SDSC_TOL_MM:   # one mask empty: no surface agreement (both empty cannot occur here)
            out[f"sdsc_{tau:g}mm"] = 0.0 if pred.any() != gt.any() else 1.0
    return out


def thesis_hd_px(pred, gt):
    """Hausdorff as computed in the thesis notebooks: over all mask pixels, in pixels."""
    a, b = np.argwhere(pred), np.argwhere(gt)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])
