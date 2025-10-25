import numpy as np
from image_utils import rotate_preserve_size

# === UTILITIES ===
def _masked_rgb_arrays(A_rgba, B_rgba, mask_L=None):
    """
    Extract flattened RGB arrays from RGBA images, restricted to mask>0.
    If mask is None, use union of alpha>0 from A or B.
    Returns A_vec, B_vec (float32).
    """
    A = np.array(A_rgba, dtype=np.float32)  # H,W,4
    B = np.array(B_rgba, dtype=np.float32)
    if mask_L is None:
        mask = ((A[..., 3] > 0) | (B[..., 3] > 0))
    else:
        m = np.array(mask_L, dtype=np.uint8)
        mask = (m > 0)
    if mask.sum() == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    A_vec = A[..., :3][mask].reshape(-1)
    B_vec = B[..., :3][mask].reshape(-1)
    return A_vec, B_vec

def _masked_gray(img_rgba, mask_L=None):
    """
    Convert RGBA to grayscale float in [0,1] and return (gray, valid_bool_mask).
    If mask_L is provided, valid = mask>0; else valid = alpha>0.
    """
    A = np.array(img_rgba, dtype=np.float32) / 255.0  # H,W,4 (set's range to be [0,1])

    # Luminosity of image computed using grayscale; weighted sum of RGB based on the human-eye's perception of the
    # brightness of these colours
    # https://pillow.readthedocs.io/en/stable/reference/Image.html

    gray = 0.299 * A[..., 0] + 0.587 * A[..., 1] + 0.114 * A[..., 2]
    if mask_L is None:
        valid = (A[..., 3] > 0)
    else:
        m = np.array(mask_L, dtype=np.uint8)
        valid = (m > 0)
    return gray, valid

# === METRICS ===

# 1) Mean Squared Error (MSE), a.k.a average Euclidean distance
def masked_mse(A_rgba, B_rgba, mask_L=None):
    A_vec, B_vec = _masked_rgb_arrays(A_rgba, B_rgba, mask_L)
    if A_vec.size == 0:
        return 0.0
    diff = A_vec - B_vec
    return float(np.mean(diff**2))

# 2) Mean Absolute Error (MAE), a.k.a average Manhattan distance
def masked_mae(A_rgba, B_rgba, mask_L=None):
    A_vec, B_vec = _masked_rgb_arrays(A_rgba, B_rgba, mask_L)
    if A_vec.size == 0:
        return 0.0
    diff = np.abs(A_vec - B_vec)
    return float(np.mean(diff))

# 3) Angle between vectors
def cosine_distance_masked(A_rgba, B_rgba, mask_L=None, demean=True):
    """
    1 - cosine similarity over masked RGB vectors.
    Lower is better (0 means identical up to scaling).
    """
    A_vec, B_vec = _masked_rgb_arrays(A_rgba, B_rgba, mask_L)
    if A_vec.size == 0:
        return 1.0
    if demean:
        A_vec = A_vec - A_vec.mean()
        B_vec = B_vec - B_vec.mean()
    denom = np.linalg.norm(A_vec) * np.linalg.norm(B_vec)
    if denom == 0:
        return 1.0
    cos_sim = float(np.dot(A_vec, B_vec) / denom)
    cos_sim = max(min(cos_sim, 1.0), -1.0)  # Safety precaution to keep range between [0,1]
    return 1.0 - cos_sim  # distance-style (lower is better)

# 4) Intersection over Union (INTENSITY-BASED)
def iou_from_intensity(ref_rgba, cand_rgba, mask_L=None, percentile=90.0, auto_polarity=True):
    """
    IoU computed from intensity-thresholded masks.
    - Convert both images to grayscale between [0,1].
    - Optionally auto-detect polarity: if mean brightness > 0.5, assume object darker than background and invert
      intensities (1 - gray) so object is 'bright'.
    - Choose a threshold as the given percentile over the combined intensities within the valid region, then binarize
      and compute IoU.
    Returns: 1 - IoU (distance), so lower is better.
    """
    gA, vA = _masked_gray(ref_rgba, mask_L)
    gB, vB = _masked_gray(cand_rgba, mask_L)
    valid = (vA | vB)
    if valid.sum() == 0:
        return 1.0

    if auto_polarity:
        meanA = float(gA[valid].mean())
        meanB = float(gB[valid].mean())
        mean_brightness = 0.5 * (meanA + meanB)
        if mean_brightness > 0.5:
            gA = 1.0 - gA
            gB = 1.0 - gB

    pool = np.concatenate([gA[valid], gB[valid]])
    t = np.percentile(pool, percentile)

    A = (gA >= t)
    B = (gB >= t)
    inter = np.logical_and(A, B) & valid
    union = np.logical_or(A, B) & valid
    u = int(union.sum())
    if u == 0:
        return 1.0
    iou = float(inter.sum()) / u
    return 1.0 - iou

# === GRID SEARCH OVER ROTATION: COMPUTING SELECTED METRICS ===
def grid_search_all_metrics(
    ref_rgba, tgt_rgba, mask_L,
    ref_shape_rgba=None, tgt_shape_rgba=None,  # kept for backward-compat; unused now
    angle_min=-90, angle_max=90, step=0.5,
    active_metrics=("mse", "mae", "cosd", "iou"),
    iou_percentile=90.0,
):
    """
    For each angle 'a', rotate the target by -a and compute selected metrics:
      - 'mse'  : masked MSE
      - 'mae'  : masked MAE
      - 'cosd' : 1 - cosine similarity
      - 'iou'  : 1 - IoU (INTENSITY-BASED, not alpha)
    Returns:
      angles (np.array),
      metrics_arrs (dict[str -> np.array]),
      best_angles (dict[str -> float]),
      best_candidates (dict[str -> PIL.Image RGBA])
    Only keys in 'active_metrics' are present in the returned dicts.
    """
    active = set(active_metrics)
    angles = np.arange(angle_min, angle_max + 1e-9, step)

    metrics_arrs = {k: [] for k in active}
    best = {k: (+np.inf, None, None) for k in active}  # (val, angle, candidate RGBA)

    for a in angles:
        cand_rgba = rotate_preserve_size(tgt_rgba, -a)

        if "mse" in active:
            v = masked_mse(ref_rgba, cand_rgba, mask_L)
            metrics_arrs["mse"].append(v)
            if v < best["mse"][0]: best["mse"] = (v, a, cand_rgba)

        if "mae" in active:
            v = masked_mae(ref_rgba, cand_rgba, mask_L)
            metrics_arrs["mae"].append(v)
            if v < best["mae"][0]: best["mae"] = (v, a, cand_rgba)

        if "cosd" in active:
            v = cosine_distance_masked(ref_rgba, cand_rgba, mask_L)
            metrics_arrs["cosd"].append(v)
            if v < best["cosd"][0]: best["cosd"] = (v, a, cand_rgba)

        if "iou" in active:
            v = iou_from_intensity(ref_rgba, cand_rgba, mask_L, percentile=iou_percentile, auto_polarity=True)
            metrics_arrs["iou"].append(v)
            if v < best["iou"][0]: best["iou"] = (v, a, cand_rgba)

    for k in list(metrics_arrs.keys()):
        metrics_arrs[k] = np.array(metrics_arrs[k], dtype=float)

    best_angles = {k: v[1] for k, v in best.items()}
    best_candidates = {k: v[2] for k, v in best.items()}
    return angles, metrics_arrs, best_angles, best_candidates
