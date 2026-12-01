"""NEW (Phase 3 / M1): image augmentation of the TRAINING frames (--augment), as TF ops.

Applied by models/pipeline.make_dataset(augment=True) after get_pairs, so get_pairs, the val
pipeline, evaluate, the baselines and the analysis scripts never see an augmented frame.
Every random parameter is drawn ONCE per pair and applied to both frame t (image_input) and
frame t+1 (next_image_output): the WM target is the next frame of the same augmented view.
State, actions, history and anchor are untouched (small transforms: the labels stay valid).

Values: UMI (Chi et al. 2024, train_diffusion_unet_timm_umi_workspace.yaml): RandomCrop 0.95 and
ColorJitter(brightness 0.3, contrast 0.4, saturation 0.5, hue 0.08), with three changes
(decided 2026-12-01):
- crop: a RANDOM zoom in [1, 1/0.95] (UMI: always 0.95, and the same centre crop at eval);
  val stays untouched, so zoom 1 (= the val frames) must be inside the training range;
- hue 0.02 instead of 0.08 (tissue colour carries information);
- rotation ±5° (commented out in UMI's file: "not compatible with BF16").
The colour ops follow torchvision's definitions (multiplicative factors, per image, clipped
to [0, 1] after each op), in a fixed order (torchvision: a random order per call).
"""
import numpy as np
import tensorflow as tf

# --- A: fixed choices (saved in config.json as "augment_config") ---
MAX_CROP = 0.95          # smallest crop (side fraction): zoom s ~ U[1, 1/MAX_CROP]
MAX_ROTATION_DEG = 5.0   # θ ~ U[-5°, 5°], around the image centre
BRIGHTNESS = 0.3         # x * b,                b ~ U[0.7, 1.3]
CONTRAST = 0.4           # c x + (1-c) mean(gray), c ~ U[0.6, 1.4]
SATURATION = 0.5         # s x + (1-s) gray,     s ~ U[0.5, 1.5]
HUE = 0.02               # hue + h (fraction of the colour circle), h ~ U[-0.02, 0.02]
FILL_MODE = "REFLECT"    # rotation corners: a 5° turn needs ~20 px, a 0.95 crop leaves ~6 px
CONFIG = {"max_crop": MAX_CROP, "max_rotation_deg": MAX_ROTATION_DEG, "brightness": BRIGHTNESS,
          "contrast": CONTRAST, "saturation": SATURATION, "hue": HUE, "fill_mode": FILL_MODE}


# --- B: parameters (one set per pair) ---
def sample_params(n, seed):
    """n parameter sets from a stateless seed (shape (2,) int): the same seed gives the same
    parameters, whatever the order in which tf.data's parallel calls run."""
    k = tf.random.experimental.stateless_split(seed, 8)
    u = lambda i, lo, hi, shape=(n,): tf.random.stateless_uniform(shape, k[i], lo, hi)
    return {"zoom": u(0, 1.0, 1.0 / MAX_CROP),
            "angle": u(1, -MAX_ROTATION_DEG, MAX_ROTATION_DEG) * (np.pi / 180.0),
            "shift": u(2, -1.0, 1.0, (n, 2)),   # where the crop window sits, -1..1 of the margin
            "brightness": u(3, 1 - BRIGHTNESS, 1 + BRIGHTNESS),
            "contrast": u(4, 1 - CONTRAST, 1 + CONTRAST),
            "saturation": u(5, 1 - SATURATION, 1 + SATURATION),
            "hue": u(6, -HUE, HUE)}

def identity_params(n):
    """Parameters that change nothing (zoom 1, angle 0, factors 1, hue 0): for the checks."""
    one, zero = tf.ones([n]), tf.zeros([n])
    return {"zoom": one, "angle": zero, "shift": tf.zeros([n, 2]), "brightness": one,
            "contrast": one, "saturation": one, "hue": zero}


# --- C: the transforms (images: (n, H, W, 3) float in [0, 1]) ---
def geometry(images, p):
    """Zoom s, rotation θ and shift in ONE bilinear resampling. For each output pixel o the
    input pixel is c + R(θ) (o - c) / s + t (c = image centre; t within the crop margin
    (1 - 1/s) H/2, so the crop window stays inside the image before the rotation)."""
    h, w = images.shape[1], images.shape[2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    s, a = p["zoom"], p["angle"]
    tx = p["shift"][:, 0] * (1 - 1 / s) * w / 2
    ty = p["shift"][:, 1] * (1 - 1 / s) * h / 2
    a0, a1 = tf.cos(a) / s, -tf.sin(a) / s
    b0, b1 = tf.sin(a) / s, tf.cos(a) / s
    zero = tf.zeros_like(s)
    m = tf.stack([a0, a1, cx - a0 * cx - a1 * cy + tx,
                  b0, b1, cy - b0 * cx - b1 * cy + ty, zero, zero], axis=1)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=images, transforms=m, output_shape=[h, w], fill_value=0.0,
        interpolation="BILINEAR", fill_mode=FILL_MODE)

def colour(images, p):
    """torchvision's ColorJitter ops, per image, each clipped to [0, 1]."""
    f = lambda v: v[:, None, None, None]
    x = tf.clip_by_value(images * f(p["brightness"]), 0.0, 1.0)
    mean = tf.reduce_mean(tf.image.rgb_to_grayscale(x), axis=[1, 2, 3], keepdims=True)
    x = tf.clip_by_value(f(p["contrast"]) * x + (1 - f(p["contrast"])) * mean, 0.0, 1.0)
    gray = tf.image.rgb_to_grayscale(x)
    x = tf.clip_by_value(f(p["saturation"]) * x + (1 - f(p["saturation"])) * gray, 0.0, 1.0)
    hsv = tf.image.rgb_to_hsv(x)
    hue = tf.math.floormod(hsv[..., 0] + p["hue"][:, None, None], 1.0)
    return tf.clip_by_value(tf.image.hsv_to_rgb(tf.stack([hue, hsv[..., 1], hsv[..., 2]], -1)),
                            0.0, 1.0)

def augment_pair(image_t, image_t1, p):
    """The same transform for frame t and frame t+1: both stacked into one (2n) batch, the
    parameters repeated, so the two halves cannot drift apart."""
    n = tf.shape(image_t)[0]
    both = tf.concat([image_t, image_t1], axis=0)
    p2 = {k: tf.concat([v, v], axis=0) for k, v in p.items()}
    out = colour(geometry(both, p2), p2)
    return out[:n], out[n:]
