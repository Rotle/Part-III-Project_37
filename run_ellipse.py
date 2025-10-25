from image_utils import make_masked_pair, paste_on_white, side_by_side
from metrics import grid_search_all_metrics
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# === Experiment knobs (tweak here) ====
W, H = 1000, 1000
BBOX = (400, 50, 600, 900)

TRUE_ANGLE   = 37
ADD_NOISE    = True      # Toggle noise ON/OFF here
NOISE_SIGMA  = 50        # Noise strength
NOISE_SEED   = 42        # Seed for reproducibility

MASK_RADIUS  = None      # If none, mask_radius = min(W, H) // 2 - 20
MASK_FEATHER = 2

ANGLE_MIN    = -90
ANGLE_MAX    =  90
ANGLE_STEP   =  0.5

# === Which metrics to compute ===
RUN_METRICS = {
    "mse":  True,   # Mean squared error (masked)
    "mae":  True,   # Mean absolute error (masked)
    "cosd": True,   # 1 - cosine similarity (angle between vectors)
    "iou":  True,   # 1 - IoU (shape overlap using alpha>0)
}
ACTIVE_KEYS = [k for k, v in RUN_METRICS.items() if v]

# === Visualization toggles ===
SHOW_IMAGES = True  # show best-aligned images
SHOW_INPUTS = True  # show reference + rotated pair

# === Build data ===
(
    ref_rgba_masked, tgt_rgba_masked, mask_L,
    ref_display_rgb, tgt_display_rgb,
    ref_shape_rgba, tgt_shape_rgba
) = make_masked_pair(
    W=W, H=H,
    bbox=BBOX,
    true_angle=TRUE_ANGLE,
    mask_radius=MASK_RADIUS,
    mask_feather=MASK_FEATHER,
    add_noise=ADD_NOISE,
    noise_sigma=NOISE_SIGMA,
    noise_seed=NOISE_SEED,
)

# Optional quick view
if SHOW_INPUTS:
    side_by_side(ref_display_rgb, tgt_display_rgb).show()

# === Run grid search (only active metrics) ===

angles, metrics_arrs, best_angles, best_candidates = grid_search_all_metrics(
    ref_rgba=ref_rgba_masked,
    tgt_rgba=tgt_rgba_masked,
    mask_L=mask_L,
    angle_min=ANGLE_MIN,
    angle_max=ANGLE_MAX,
    step=ANGLE_STEP,
    iou_percentile=90.0,  # Maybe try 80-95?
    active_metrics=ACTIVE_KEYS,
)

print(f"Ground truth angle: {TRUE_ANGLE:.1f}°")
for name in ACTIVE_KEYS:
    print(f"Best angle by {name.upper():>4}: {best_angles[name]:.1f}°")

# === Plot only active metrics (in 2×2 layout) ===

labels = {
    "mse":  "Masked MSE",
    "mae":  "Masked MAE",
    "cosd": "1 − Cosine similarity",
    "iou":  "1 − IoU (intensity)",
}

# fixed order so subplots are consistent
order = ["mse", "mae", "cosd", "iou"]

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
axes = axes.ravel()

# small subtitle with noise settings
noise_status = "ON" if ADD_NOISE else "OFF"
subtitle = f"Noise: {noise_status} | σ={NOISE_SIGMA if ADD_NOISE else 0} | Seed={NOISE_SEED if ADD_NOISE else '—'} | True angle={TRUE_ANGLE}°"
fig.suptitle(subtitle, y=0.98, fontsize=11)

for i, key in enumerate(order):
    ax = axes[i]
    if key not in ACTIVE_KEYS:
        ax.set_visible(False)
        continue

    y = metrics_arrs[key]
    best_idx = y.argmin()
    best_y = y[best_idx]
    best_a = angles[best_idx]

    # curve
    ax.plot(angles, y, linewidth=2)
    # best point
    ax.scatter(best_a, best_y, s=40, zorder=3)
    # vertical lines: true angle (dashed), best estimate (dotted)
    ax.axvline(TRUE_ANGLE, linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(best_a, linestyle=":", linewidth=1, alpha=0.8)

    ax.set_title(f"{labels[key]} (best={best_a:.1f}°)")
    ax.set_ylabel("Distance (lower is better)")
    ax.grid(True, alpha=0.25)

# label x-axis only on bottom row
axes[2].set_xlabel("Rotation angle hypothesis (deg)")
axes[3].set_xlabel("Rotation angle hypothesis (deg)")

# tighten layout but leave space for suptitle
fig.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# === Optional: visualize best-aligned images ===
if SHOW_IMAGES:
    for name in ACTIVE_KEYS:
        cand_rgba = best_candidates[name]
        print(f"Showing best-aligned image for {name.upper()}")
        side_by_side(ref_display_rgb, paste_on_white(cand_rgba)).show()
