import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from image_utils import make_galaxy_pair, side_by_side
from metrics import grid_search_all_metrics

# Matplotlib defaults
mpl.rcParams.update({"figure.dpi": 120, "axes.titlesize": 12, "axes.labelsize": 10})

def show_img(img, title=""):
    arr = np.asarray(img)
    plt.figure()
    plt.imshow(arr)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

# === Experiment knobs (galaxy) ===
W, H = 1000, 1000
TRUE_ANGLE   = 60
ADD_NOISE    = False
NOISE_SIGMA  = 50
NOISE_SEED   = 42
MASK_RADIUS  = None      # auto = 0.47*min(W,H)
MASK_FEATHER = 2

GALAXY_KW = dict(
    n_arms=2, pitch_deg=20, arm_contrast=0.45, arm_sharpness=1.3,
    disk_scale=0.40, bulge_scale=0.10, extent=0.80,
    supersample=3, blur_px=0.8, seed=123
)

# Toggle which metrics to RUN (and plot)
RUN_METRICS = {
    "mse":  False,   # Mean squared error (masked)
    "mae":  False,   # Mean absolute error (masked)
    "cosd": False,   # 1 - cosine similarity (angle between vectors)
    "iou":  True,   # 1 - IoU (intensity)
}
ACTIVE_KEYS = [k for k, v in RUN_METRICS.items() if v]

# === Build masked galaxy pair ===

bundle = make_galaxy_pair(
    W=W, H=H,
    true_angle=TRUE_ANGLE,
    add_noise=ADD_NOISE, noise_sigma=NOISE_SIGMA, noise_seed=NOISE_SEED,
    mask_radius=MASK_RADIUS, mask_feather=MASK_FEATHER,
    # resample uses image_utils default; omit to avoid Pillow None error
    **GALAXY_KW
)

# Unpacking what's needed for display + metrics
ref_display_rgb = bundle["ref_display_rgb"]   # masked reference pasted on white
tgt_display_rgb = bundle["tgt_display_rgb"]   # masked target pasted on white
ref_rgba_masked = bundle["ref_masked_rgba"]   # masked RGBA (for pixel metrics)
tgt_rgba_masked = bundle["tgt_masked_rgba"]   # masked RGBA (for pixel metrics)
mask_L          = bundle["mask_L"]            # L mask

ref_shape_rgba  = ref_rgba_masked
tgt_shape_rgba  = tgt_rgba_masked

# === Show ONLY the combined masked reference + target ===

combined = side_by_side(ref_display_rgb, tgt_display_rgb)
subtitle = f"Masked Reference (left) vs Target (right) | Target rotated: {TRUE_ANGLE} deg | " \
           f"Noise: {'ON' if ADD_NOISE else 'OFF'}"

show_img(combined, subtitle)

# === Grid search (masked metrics) — per-metric toggles ===

angles, metrics_arrs, best_angles, _best_cands = grid_search_all_metrics(
    ref_rgba=ref_rgba_masked,
    tgt_rgba=tgt_rgba_masked,
    mask_L=mask_L,
    ref_shape_rgba=ref_shape_rgba,   # IoU uses alpha>0 as shape
    tgt_shape_rgba=tgt_shape_rgba,
    angle_min=-180, angle_max=180, step=0.5,
    iou_percentile=90,
    active_metrics=ACTIVE_KEYS,
)

print(f"Ground truth angle: {TRUE_ANGLE:.1f}°")
for k in ACTIVE_KEYS:
    print(f"Best by {k.upper():>4}: {best_angles[k]:.1f}°")

# Plot only the metrics that are active
labels = {"mse": "Masked MSE", "mae": "Masked MAE", "cosd": "1 − Cosine similarity", "iou": "1 − IoU (intensity)"}
order  = ["mse", "mae", "cosd", "iou"]

# Compute how many subplots we actually need
active_order = [k for k in order if k in ACTIVE_KEYS]
n_active = len(active_order)
rows = 1 if n_active <= 2 else 2
cols = n_active if n_active <= 2 else 2

fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 3.8*rows), sharex=True)
axes = np.array(axes).reshape(-1)  # ensure iterable

subtitle2 = f"Noise: {'ON' if ADD_NOISE else 'OFF'} | σ={NOISE_SIGMA if ADD_NOISE else 0} | Seed={NOISE_SEED if ADD_NOISE else '—'} | True angle={TRUE_ANGLE}°"
fig.suptitle(subtitle2, y=0.98, fontsize=11)

for ax, key in zip(axes, active_order):
    y = metrics_arrs[key]
    bi = int(np.argmin(y))
    ax.plot(angles, y, lw=2)
    ax.scatter(angles[bi], y[bi], s=40, zorder=3)
    ax.axvline(TRUE_ANGLE, ls="--", lw=1, alpha=0.7)
    ax.axvline(angles[bi], ls=":", lw=1, alpha=0.8)
    ax.set_title(f"{labels[key]} (best={angles[bi]:.1f}°)")
    ax.set_ylabel("Distance (lower is better)")
    ax.grid(True, alpha=0.25)

# Label x-axes
for ax in axes:
    ax.set_xlabel("Rotation angle (deg)")

# Hide any extra axes (if rows*cols > n_active)
for j in range(len(active_order), len(axes)):
    axes[j].set_visible(False)

fig.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
