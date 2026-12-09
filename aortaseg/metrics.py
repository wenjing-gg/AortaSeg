import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects
from scipy.spatial import cKDTree


def _surface_metrics(pred, target, spacing):
    if not pred.any() or not target.any():
        return np.nan, np.nan

    def surface(mask):
        edge = mask & ~binary_erosion(mask, structure=np.ones((3, 3, 3)))
        return np.argwhere(edge) * np.asarray(spacing)

    a, b = surface(pred), surface(target)
    ab = cKDTree(b).query(a)[0]
    ba = cKDTree(a).query(b)[0]
    return max(np.percentile(ab, 95), np.percentile(ba, 95)), (ab.mean() + ba.mean()) / 2


def _diameter(mask, spacing):
    best, position = 0.0, np.nan
    for z in np.flatnonzero(mask.any(axis=(0, 1))):
        distance = distance_transform_edt(np.pad(mask[:, :, z], 1), sampling=spacing[:2])
        diameter = 2 * distance.max()
        if diameter > best:
            best, position = diameter, z
    return best, position


def _geometry(pred, target, spacing):
    a, b = pred > 0, target > 0
    p, g = pred == 2, target == 2
    av, bv, pv, gv = map(np.count_nonzero, (a, b, p, g))
    dp, zp = _diameter(p, spacing)
    dg, zg = _diameter(g, spacing)
    slices = np.flatnonzero(b.any(axis=(0, 1)))
    span = np.ptp(slices) if slices.size else 0

    def relative(x, y):
        return 100 * abs(x - y) / y if y else np.nan

    return {
        "FLRE": 100 * abs(pv / av - gv / bv) if av and bv else np.nan,
        "FLVE": relative(pv, gv),
        "MFLDE": relative(dp, dg),
        "MFLPE": (100 * abs(zp - zg) / span if span else 0.0) if pv and gv else np.nan,
        "TAVE": relative(av, bv),
    }


def case_metrics(pred, target, spacing, *, geometry=True):
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("Expected matching 3D masks")
    if not np.isin(pred, [0, 1, 2]).all() or not np.isin(target, [0, 1, 2]).all():
        raise ValueError("Expected labels 0, 1 and 2")
    bounds = find_objects((pred != 0) | (target != 0), max_label=1)[0]
    if bounds is not None:
        pred, target = pred[bounds], target[bounds]
    result = {}
    for label, name in ((1, "TL"), (2, "FL")):
        p, g = pred == label, target == label
        n, m, hit = map(np.count_nonzero, (p, g, p & g))
        hd, assd = _surface_metrics(p, g, spacing)
        result.update(
            {
                f"dice_{name}": 2 * hit / (n + m) if n + m else 1.0,
                f"iou_{name}": hit / (n + m - hit) if n + m else 1.0,
                f"sensitivity_{name}": hit / m if m else np.nan,
                f"ppv_{name}": hit / n if n else np.nan,
                f"hd95_{name}": hd,
                f"assd_{name}": assd,
            }
        )
    for key in ("dice", "iou", "sensitivity", "ppv", "hd95", "assd"):
        result[f"{key}_mean"] = (result[f"{key}_TL"] + result[f"{key}_FL"]) / 2
    if geometry:
        result.update(_geometry(pred, target, spacing))
    return result
