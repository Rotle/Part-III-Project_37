from PIL import Image, ImageDraw, ImageFilter, ImageOps, Image as _Image
import numpy as np
import math

# === RESAMPLING DEFAULT ===

# Resample for rotations
# Use BICUBIC for smooth visuals; switch to BILINEAR/NEAREST for “debug pixel exactness”.
_DEFAULT_RESAMPLE = _Image.Resampling.BICUBIC

# === TOOLS FOR ECLIPSE IMAGE GENERATION ===
def draw_ellipse_rgb(W=1000, H=1000, bbox=(400, 50, 600, 900),
                     fill="lightblue", outline="black", width=3):
    """Create a white RGB canvas and draw an ellipse."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.ellipse(bbox, fill=fill, outline=outline, width=width)
    return img

def ellipse_layer_rgba(W=1000, H=1000, bbox=(400, 50, 600, 900),
                       fill="lightblue", outline="black", width=3):
    """Create a transparent RGBA layer with the ellipse drawn on it."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse(bbox, fill=fill, outline=outline, width=width)
    return layer

# === SHARED CORE UTILITIES ===
def rotate_preserve_size(layer_rgba, angle_degrees, resample=_DEFAULT_RESAMPLE):
    """
    Rotate an RGBA layer about its center WITHOUT scaling/clipping:
      1) pad to safe square, 2) rotate, 3) crop back to original size.
    Returns RGBA same size as input.
    """

    # Treat None as "use module default"
    if resample is None:
        resample = _DEFAULT_RESAMPLE

    W, H = layer_rgba.size
    pad = int(math.ceil((W**2 + H**2) ** 0.5))
    temp = Image.new("RGBA", (pad, pad), (0, 0, 0, 0))
    offset = ((pad - W) // 2, (pad - H) // 2)
    temp.paste(layer_rgba, offset, layer_rgba)
    rot = temp.rotate(angle_degrees, expand=False, resample=resample)
    left = (pad - W) // 2
    top  = (pad - H) // 2
    return rot.crop((left, top, left + W, top + H))

def add_gaussian_noise(img_rgb, sigma=10, seed=None):
    """Add Gaussian noise to an RGB image (per-channel). Returns RGB."""
    if seed is not None:
        np.random.seed(seed)
    arr = np.array(img_rgb).astype(np.int16)
    noise = np.random.normal(0, sigma, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)  # Adds arr + noise. Then, set bounds to be between 0 and 255
    return Image.fromarray(noisy, mode="RGB")

def make_circular_mask(W, H, center=None, radius=None, feather=0):
    """Return an L mask (255 inside circle, 0 outside). Optional feather via Gaussian blur."""
    if center is None:
        center = (W // 2, H // 2)
    if radius is None:
        radius = min(W, H) // 2
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    cx, cy = center
    d.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    return mask

def apply_alpha_mask(img_rgb_or_rgba, mask_L):
    """Apply an L-mode mask as alpha. Returns RGBA."""
    rgba = img_rgb_or_rgba.convert("RGBA")
    rgba.putalpha(mask_L)
    return rgba

def paste_on_white(layer_rgba):
    """Composite an RGBA layer onto a white RGB background of the same size."""
    W, H = layer_rgba.size
    white = Image.new("RGB", (W, H), "white")
    white.paste(layer_rgba, (0, 0), layer_rgba)
    return white

def side_by_side(left_img, right_img):
    """Concatenate two images horizontally on a white background (for viewing)."""
    W1, H1 = left_img.size
    W2, H2 = right_img.size
    H = max(H1, H2)
    combo = Image.new("RGB", (W1 + W2, H), "white")
    combo.paste(left_img.convert("RGB"), (0, 0))
    combo.paste(right_img.convert("RGB"), (W1, 0))
    return combo

# === ELLIPSE: making masked pair ===
def make_masked_pair(
    W=1000, H=1000,
    bbox=(400, 50, 600, 900),
    true_angle=30,
    mask_radius=None,
    mask_feather=2,
    add_noise=False,
    noise_sigma=20,
    noise_seed=None,
    fill="lightblue",
    outline="black",
    width=3,
    resample=_DEFAULT_RESAMPLE,
):
    """
    Build a reference ellipse and a rotated comparator, both circular-masked.

    Returns 7-tuple:
      ref_rgba_masked, tgt_rgba_masked, mask_L, ref_display_rgb, tgt_display_rgb,
      ref_shape_rgba, tgt_shape_rgba

    Notes:
      - Pixel metrics (MSE/MAE/Cos) -> use ref_rgba_masked/tgt_rgba_masked (masked RGBA).
      - IoU (intensity-based)       -> uses grayscale thresholding; pass the same masked RGBA
                                       (or any RGBA of the same content).
    """
    # 1) Reference: RGB for viewing + RGBA shape (ellipse on transparent)
    ref_rgb = draw_ellipse_rgb(W, H, bbox, fill, outline, width)
    ref_shape_rgba = ellipse_layer_rgba(W, H, bbox, fill, outline, width)  # clean ellipse-only layer

    # 2) Target shape = rotate the clean ellipse RGBA (no background, no noise)
    tgt_shape_rgba = rotate_preserve_size(ref_shape_rgba, true_angle, resample=resample)

    # 3) For viewing/noise: composite target on white, then optionally add noise
    tgt_rgb = paste_on_white(tgt_shape_rgba)
    tgt_rgb_noisy = add_gaussian_noise(tgt_rgb, sigma=noise_sigma, seed=noise_seed) if add_noise else tgt_rgb

    # 4) Circular mask (shared)
    if mask_radius is None:
        mask_radius = min(W, H)//2 - 20
    mask_L = make_circular_mask(W, H, radius=mask_radius, feather=mask_feather)

    # Apply the circular mask as alpha to the *RGB* versions (for pixel metrics)
    ref_rgba_masked = apply_alpha_mask(ref_rgb,         mask_L)
    tgt_rgba_masked = apply_alpha_mask(tgt_rgb_noisy,   mask_L)

    # 5) Display (paste masked RGBA onto white so the circle is visible)
    ref_display_rgb = paste_on_white(ref_rgba_masked)
    tgt_display_rgb = paste_on_white(tgt_rgba_masked)

    return (
        ref_rgba_masked, tgt_rgba_masked, mask_L,
        ref_display_rgb, tgt_display_rgb,
        ref_shape_rgba, tgt_shape_rgba
    )


# === GALAXY: generator + masked pair ===
def make_log_spiral_galaxy(
    W=1000, H=1000,
    n_arms=2, pitch_deg=15, arm_contrast=0.4, arm_sharpness=1.2,
    disk_scale=0.38, bulge_scale=0.12, extent=0.75,
    supersample=2, blur_px=1.0, seed=None
):
    """
    Returns a smooth RGB PIL.Image of a synthetic logarithmic-spiral 'galaxy'.
    No external deps beyond numpy + Pillow.
    """
    # supersampled grid
    Ws, Hs = int(W*supersample), int(H*supersample)
    yc, xc = (Hs-1)/2.0, (Ws-1)/2.0
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    X = (xx - xc); Y = (yy - yc)

    # normalize by inscribed circle radius and shrink by extent
    Rcirc = 0.5 * min(Ws, Hs)
    r = np.hypot(X, Y) / (Rcirc * extent) + 1e-8
    theta = np.arctan2(Y, X)

    # base: bulge + disk
    bulge = np.exp(- (r / bulge_scale)**2)
    disk  = np.exp(- r / disk_scale)
    base  = 0.65*disk + 0.35*bulge

    # log-spiral modulation
    b = 1.0 / np.tan(np.deg2rad(pitch_deg))
    phase = n_arms * (theta - b * np.log(r))
    arms = 0.5 * (1.0 + np.cos(phase))
    arms = np.clip(arms, 0.0, 1.0) ** arm_sharpness

    I = base * (1.0 + arm_contrast * (arms - 0.5))
    I = np.clip(I, 0.0, 1.0)

    # colorization
    warm_w = np.clip(np.exp(- (r / (bulge_scale*1.4))**2), 0.0, 1.0)
    arm_boost = 0.15 * arms
    R = I * (0.95*warm_w + 0.55*(1.0 - warm_w))
    G = I * (0.90*warm_w + 0.70*(1.0 - warm_w))
    B = I * (0.70*warm_w + 0.95*(1.0 - warm_w) + arm_boost)

    if seed is not None:
        rng = np.random.default_rng(seed)
        jitter = (rng.normal(0, 0.01, R.shape)).astype(np.float32)
        R = np.clip(R + jitter, 0, 1); G = np.clip(G + jitter, 0, 1); B = np.clip(B + jitter, 0, 1)

    rgb = np.dstack([R, G, B])
    img_hi = Image.fromarray((rgb*255.0).astype(np.uint8), mode="RGB")

    if blur_px and blur_px > 0:
        img_hi = img_hi.filter(ImageFilter.GaussianBlur(blur_px * supersample))

    return img_hi.resize((W, H), resample=_Image.Resampling.LANCZOS)

def make_galaxy_pair(
    W=1000, H=1000,
    true_angle=30,
    n_arms=2, pitch_deg=18, arm_contrast=0.45, arm_sharpness=1.3,
    disk_scale=0.40, bulge_scale=0.10, extent=0.75,
    supersample=3, blur_px=0.8, seed=123,
    add_noise=False, noise_sigma=20, noise_seed=42,
    mask_radius=None, mask_feather=2,
    resample=_DEFAULT_RESAMPLE
):
    """
    Reference = smooth galaxy (RGB/converted to RGBA)
    Target    = rotated reference (+optional noise), both circular-masked.
    Returns dict with stepwise intermediates (see keys below).
    """
    ref_rgb = make_log_spiral_galaxy(
        W=W, H=H,
        n_arms=n_arms, pitch_deg=pitch_deg,
        arm_contrast=arm_contrast, arm_sharpness=arm_sharpness,
        disk_scale=disk_scale, bulge_scale=bulge_scale,
        extent=extent, supersample=supersample, blur_px=blur_px,
        seed=seed
    )
    ref_rgba = ref_rgb.convert("RGBA")

    rot_rgba = rotate_preserve_size(ref_rgba, true_angle, resample=resample)
    tgt_rgb = paste_on_white(rot_rgba)
    tgt_rgb_noisy = add_gaussian_noise(tgt_rgb, sigma=noise_sigma, seed=noise_seed) if add_noise else tgt_rgb

    if mask_radius is None:
        mask_radius = int(0.47 * min(W, H))
    mask_L = make_circular_mask(W, H, radius=mask_radius, feather=mask_feather)

    ref_masked_rgba = apply_alpha_mask(ref_rgb, mask_L)
    tgt_masked_rgba = apply_alpha_mask(tgt_rgb_noisy, mask_L)

    ref_display_rgb = paste_on_white(ref_masked_rgba)
    tgt_display_rgb = paste_on_white(tgt_masked_rgba)

    return {
        "ref_rgb": ref_rgb,
        "ref_rgba": ref_rgba,
        "rot_rgba": rot_rgba,
        "tgt_rgb": tgt_rgb,
        "tgt_rgb_noisy": tgt_rgb_noisy,
        "mask_L": mask_L,
        "ref_masked_rgba": ref_masked_rgba,
        "tgt_masked_rgba": tgt_masked_rgba,
        "ref_display_rgb": ref_display_rgb,
        "tgt_display_rgb": tgt_display_rgb,
    }



# === PORTRAIT / ARBITRARY IMAGE PIPELINE ===

def load_image_fit_canvas(path, W=1000, H=1000, fill_color="white", mode="RGB"):
    """
    Load an image from disk, fix EXIF orientation, letterbox onto a WxH canvas (preserving aspect),
    and return as an RGB PIL.Image.
    """
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # handle phone-captured EXIF rotations
    if mode:
        img = img.convert(mode)

    # letterbox to fit inside W x H (preserve aspect)
    iw, ih = img.size
    scale = min(W / iw, H / ih)
    new_size = (max(1, int(round(iw * scale))), max(1, int(round(ih * scale))))
    img_resized = img.resize(new_size, resample=_Image.Resampling.LANCZOS)

    canvas = Image.new(mode, (W, H), fill_color)
    off = ((W - new_size[0]) // 2, (H - new_size[1]) // 2)
    canvas.paste(img_resized, off)
    return canvas

def make_portrait_pair(
    path,
    W=1000, H=1000,
    true_angle=30,
    add_noise=False, noise_sigma=15, noise_seed=42,
    mask_radius=None, mask_feather=2,
    resample=None  # None -> use _DEFAULT_RESAMPLE internally
):
    """
    Reference = your portrait loaded + letterboxed onto WxH.
    Target    = rotated reference (+ optional noise). Both circular-masked.

    Returns dict with keys:
      ref_rgb, ref_rgba, rot_rgba, tgt_rgb, tgt_rgb_noisy,
      mask_L, ref_masked_rgba, tgt_masked_rgba, ref_display_rgb, tgt_display_rgb
    """
    # 1) Load & prepare
    ref_rgb = load_image_fit_canvas(path, W=W, H=H, fill_color="white", mode="RGB")
    ref_rgba = ref_rgb.convert("RGBA")

    # 2) Rotate to create target
    rot_rgba = rotate_preserve_size(ref_rgba, true_angle, resample=resample)

    # 3) Optional noise (visual realism)
    tgt_rgb = paste_on_white(rot_rgba)
    tgt_rgb_noisy = add_gaussian_noise(tgt_rgb, sigma=noise_sigma, seed=noise_seed) if add_noise else tgt_rgb

    # 4) Circular mask
    if mask_radius is None:
        mask_radius = int(0.47 * min(W, H))
    mask_L = make_circular_mask(W, H, radius=mask_radius, feather=mask_feather)

    ref_masked_rgba = apply_alpha_mask(ref_rgb, mask_L)
    tgt_masked_rgba = apply_alpha_mask(tgt_rgb_noisy, mask_L)

    # 5) Display versions
    ref_display_rgb = paste_on_white(ref_masked_rgba)
    tgt_display_rgb = paste_on_white(tgt_masked_rgba)

    return {
        "ref_rgb": ref_rgb,
        "ref_rgba": ref_rgba,
        "rot_rgba": rot_rgba,
        "tgt_rgb": tgt_rgb,
        "tgt_rgb_noisy": tgt_rgb_noisy,
        "mask_L": mask_L,
        "ref_masked_rgba": ref_masked_rgba,
        "tgt_masked_rgba": tgt_masked_rgba,
        "ref_display_rgb": ref_display_rgb,
        "tgt_display_rgb": tgt_display_rgb,
    }

