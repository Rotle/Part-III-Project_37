import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from image_utils import make_portrait_pair, side_by_side
from metrics import grid_search_all_metrics

mpl.rcParams.update({"figure.dpi": 120, "axes.titlesize": 12, "axes.labelsize": 10})

def show_img(img, title=""):
    arr = np.asarray(img)
    plt.figure()
    plt.imshow(arr)
    if title: plt.title(title)
    plt.axis("off"); plt.tight_layout(); plt.show()

# === SETTINGS ===
IMAGE_PATH  = r"C:\Users\Hp\Desktop\Part III Project\portrait.JPG"   # insert file path here
W, H        = 1000, 1000
TRUE_ANGLE  = 37                 # non-multiple of 90 to avoid trivial symmetry
ADD_NOISE   = True
NOISE_SIGMA = 50
NOISE_SEED  = 42
MASK_RADIUS = None               # auto = 0.47*min(W,H)
MASK_FEATHER= 2
ANGLE_MIN, ANGLE_MAX, STEP = -180, 180, 0.5

# which metrics to run & plot
RUN_METRICS = {
    "mse":  True,   # Mean squared error (masked)
    "mae":  True,   # Mean absolute error (masked)
    "cosd": True,   # 1 - cosine similarity (angle between vectors)
    "iou":  True,   # 1 - IoU (intensity)
}
ACTIVE_KEYS = [k for k, v in RUN_METRICS.items() if v]
IOU_PERCENTILE = 90.0

# === BUILD PAIR ===
bundle = make_portrait_pair(
    path=IMAGE_PATH,
    W=W, H=H,
    true_angle=TRUE_ANGLE,
    add_noise=ADD_NOISE, noise_sigma=NOISE_SIGMA, noise_seed=NOISE_SEED,
    mask_radius=MASK_RADIUS, mask_feather=MASK_FEATHER,
    resample=None,  # use default from image_utils
)

ref_display_rgb   = bundle["ref_display_rgb"]
tgt_display_rgb   = bundle["tgt_display_rgb"]
ref_rgba_masked   = bundle["ref_masked_rgba"]
tgt_rgba_masked   = bundle["tgt_masked_rgba"]
mask_L            = bundle["mask_L"]

# === QUICK VISUAL ===
combined = side_by_side(ref_display_rgb, tgt_display_rgb)
subtitle = f"Masked Reference (left) vs Target (right) | Noise: {'ON' if ADD_NOISE else 'OFF'}"
show_img(combined, subtitle)

# === GRID SEARCH ===
angles, metrics_arrs, best_angles, _best = grid_search_all_metrics(
    ref_rgba=ref_rgba_masked,
    tgt_rgba=tgt_rgba_masked,
    mask_L=mask_L,
    angle_min=ANGLE_MIN, angle_max=ANGLE_MAX, step=STEP,
    active_metrics=ACTIVE_KEYS,
    iou_percentile=IOU_PERCENTILE,
)

print(f"Ground truth angle: {TRUE_ANGLE:.1f}°")
for k in ACTIVE_KEYS:
    print(f"Best by {k.upper():>4}: {best_angles[k]:.1f}°")

# plotting (only active metrics)
labels = {"mse":"Masked MSE", "mae":"Masked MAE", "cosd":"1 − Cosine similarity", "iou":"1 − IoU (intensity)"}
order  = [k for k in ["mse","mae","cosd","iou"] if k in ACTIVE_KEYS]
n = len(order); rows = 1 if n <= 2 else 2; cols = n if n <= 2 else 2

fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 3.8*rows), sharex=True)
axes = np.array(axes).reshape(-1)
subtitle2 = f"Noise: {'ON' if ADD_NOISE else 'OFF'} | σ={NOISE_SIGMA if ADD_NOISE else 0} | Seed={NOISE_SEED if ADD_NOISE else '—'} | True angle={TRUE_ANGLE}°"
fig.suptitle(subtitle2, y=0.98, fontsize=11)

for ax, key in zip(axes, order):
    y = metrics_arrs[key]
    bi = int(np.argmin(y))
    ax.plot(angles, y, lw=2)
    ax.scatter(angles[bi], y[bi], s=40, zorder=3)
    ax.axvline(TRUE_ANGLE, ls="--", lw=1, alpha=0.7)
    ax.axvline(angles[bi], ls=":", lw=1, alpha=0.8)
    ax.set_title(f"{labels[key]} (best={angles[bi]:.1f}°)")
    ax.set_ylabel("Distance (lower is better)")
    ax.grid(True, alpha=0.25)

for ax in axes: ax.set_xlabel("Rotation angle (deg)")
for j in range(len(order), len(axes)): axes[j].set_visible(False)
fig.tight_layout(rect=[0,0,1,0.95])
plt.show()
