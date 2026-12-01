"""Phase 3 / M1: what --augment does to the training frames, and checks of models/augment.py.

Figures (outputs/analysis/augmentation/):
- pairs.png: a few train pairs, original frame t and t+1, then N augmentations of each pair
  (t | t+1 side by side, the same parameters for both).
- extremes.png: one frame with each parameter alone at its bound (zoom max, rotation ±5°,
  brightness / contrast / saturation / hue at both ends), to judge the strength.
Checks (exit 1 if one fails):
- identity parameters: geometry exact, colour within 1e-6 (the hue op goes RGB -> HSV -> RGB);
- the same frame given as t and t+1 comes out identical (the parameters are shared);
- the same seed gives the same batch twice (stateless);
- every output in [0, 1].
Reads a few train episodes only (decoded directly, the frame cache is never read or built),
with the statistics of an existing run (only needed to load the split; frames are not
normalised).

  python -m scripts.analysis.look_augmentation [--run <run>] [--episodes 2] [--pairs 4] [--n 3]
"""
import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from models import augment as aug
from models import data
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref

OUT = OUTPUTS / "analysis" / "augmentation"
RUN = "star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-wmoff-abs-skipoff-l1-val1000-seed0"


# --- A: a few train pairs ---
def load_pairs(run, episodes, n_pairs):
    out = OUTPUTS / run
    cfg = json.loads((out / "config.json").read_text())
    root = dataset_root(cfg)
    split = data.load_split("train", root=root, stats=data.load_norm_stats(out / "norm_stats.json"),
                            quat_ref=run_quat_ref(cfg, out),
                            episodes=data.get_split_episodes("train", root)[:episodes],
                            keep_ranges=run_keep_ranges(cfg, out))
    t = split["pair_index"]
    t = t[np.linspace(0, len(t) - 1, n_pairs).astype(int)]   # evenly spaced through the episodes
    inputs, targets = data.get_pairs(split, t)                # the model's own [0, 1] frames
    return inputs["image_input"], targets["next_image_output"], t


# --- B: checks of models/augment.py ---
def checks(x_t, x_t1):
    n, ok = len(x_t), True
    def report(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"  {'ok  ' if passed else 'FAIL'} {name}: {detail}")
    ident = aug.identity_params(n)
    geo = aug.geometry(tf.constant(x_t), ident).numpy()
    report("identity geometry", np.array_equal(geo, x_t), f"max |diff| {np.abs(geo - x_t).max():.2e}")
    col = aug.colour(tf.constant(x_t), ident).numpy()
    report("identity colour", np.abs(col - x_t).max() <= 1e-6, f"max |diff| {np.abs(col - x_t).max():.2e}")
    seed = tf.constant([0, 7], tf.int64)
    p = aug.sample_params(n, seed)
    a_t, a_t1 = aug.augment_pair(tf.constant(x_t), tf.constant(x_t), p)
    report("same frame as t and t+1 -> identical", np.array_equal(a_t.numpy(), a_t1.numpy()), "shared parameters")
    b_t, b_t1 = aug.augment_pair(tf.constant(x_t), tf.constant(x_t1), aug.sample_params(n, seed))
    c_t, c_t1 = aug.augment_pair(tf.constant(x_t), tf.constant(x_t1), aug.sample_params(n, seed))
    report("same seed -> same batch", np.array_equal(b_t.numpy(), c_t.numpy())
           and np.array_equal(b_t1.numpy(), c_t1.numpy()), "stateless")
    lo, hi = float(min(b_t.numpy().min(), b_t1.numpy().min())), float(max(b_t.numpy().max(), b_t1.numpy().max()))
    report("range [0, 1]", 0.0 <= lo and hi <= 1.0, f"[{lo:.3f}, {hi:.3f}]")
    return ok


# --- C: figures ---
def show(ax, img, title=None):
    ax.imshow(np.clip(img, 0, 1))
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=7)

def fig_pairs(x_t, x_t1, t, n_aug):
    cols = 1 + n_aug
    fig, axes = plt.subplots(len(x_t), cols, figsize=(3.2 * cols, 1.7 * len(x_t)), squeeze=False)
    for j in range(cols):
        if j == 0:
            a_t, a_t1 = x_t, x_t1
        else:
            p = aug.sample_params(len(x_t), tf.constant([1, j], tf.int64))
            a_t, a_t1 = (v.numpy() for v in aug.augment_pair(tf.constant(x_t), tf.constant(x_t1), p))
        for i in range(len(x_t)):
            if j == 0:
                title = f"original t | t+1 (pair t={t[i]})"
            else:
                title = (f"zoom {p['zoom'][i]:.3f}, {np.degrees(p['angle'][i]):+.1f}°, b {p['brightness'][i]:.2f}\n"
                         f"c {p['contrast'][i]:.2f}, s {p['saturation'][i]:.2f}, h {p['hue'][i]:+.3f}")
            show(axes[i, j], np.concatenate([a_t[i], np.ones((a_t.shape[1], 4, 3)), a_t1[i]], 1),
                 title)
    fig.tight_layout()
    fig.savefig(OUT / "pairs.png", dpi=130)
    plt.close(fig)

def fig_extremes(x):
    one = aug.identity_params(1)
    cases = [("original", {}), ("zoom max", {"zoom": 1 / aug.MAX_CROP}),
             ("rotation -5°", {"angle": -np.radians(aug.MAX_ROTATION_DEG)}),
             ("rotation +5°", {"angle": np.radians(aug.MAX_ROTATION_DEG)}),
             ("brightness low", {"brightness": 1 - aug.BRIGHTNESS}),
             ("brightness high", {"brightness": 1 + aug.BRIGHTNESS}),
             ("contrast low", {"contrast": 1 - aug.CONTRAST}), ("contrast high", {"contrast": 1 + aug.CONTRAST}),
             ("saturation low", {"saturation": 1 - aug.SATURATION}),
             ("saturation high", {"saturation": 1 + aug.SATURATION}),
             ("hue -0.02", {"hue": -aug.HUE}), ("hue +0.02", {"hue": aug.HUE})]
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for ax, (name, change) in zip(axes.flat, cases):
        p = {k: tf.constant([change[k]], tf.float32) if k in change else v for k, v in one.items()}
        img = aug.colour(aug.geometry(tf.constant(x[None]), p), p).numpy()[0]
        show(ax, img, name)
    fig.tight_layout()
    fig.savefig(OUT / "extremes.png", dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=RUN, help="run whose statistics load the split")
    p.add_argument("--episodes", type=int, default=2, help="first N train episodes")
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--n", type=int, default=3, help="augmentations per pair")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x_t, x_t1, t = load_pairs(args.run, args.episodes, args.pairs)
    print("checks of models/augment.py:")
    ok = checks(x_t, x_t1)
    fig_pairs(x_t, x_t1, t, args.n)
    fig_extremes(x_t[0])
    print(f"saved pairs.png and extremes.png in {OUT}/")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
