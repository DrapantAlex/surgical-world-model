"""Image ID card, figures: how the image (input frame t, target frame t+1) is distributed.

Measurement only: nothing is trained, nothing in models/ is changed. For one run (default: the
history seed-0 run) the frames of a FEW episodes per split (evenly spaced over the split, so the
between-episode view is fair), decoded directly from the videos: load_split(episodes=...) never
reads or builds the frame cache. Pairs t are the run's pairs (pair_index: keep ranges, chunk).

    pixel value     x = uint8 / 255 in [0, 1]: exactly what image_input and the next-image target are
                    (simple_cnn uses it as is; the image head ends in a sigmoid, loss MSE x 0.1)
    change          Δx = x(t+1) - x(t), per pixel and channel
    references      MSE on the val pairs of: constant 0.5, the train mean image, copy frame (x(t));
                    the trained run's val next_image_mse (full val) from its val_metrics.json

Figures -> outputs/analysis/image_distributions/
    image_hist.png          per channel: pixel values and per-frame mean, train vs val (densities);
                            between-episode share of the per-frame mean
    image_examples.png      three val pairs (small / median / large change): frame t, frame t+1, |Δx|
    image_delta_hist.png    per channel Δx (log counts), and the per-pair copy-frame MSE
    image_change_map.png    train mean frame, per-pixel std, mean |Δx| per pixel (where change happens)
    image_loss_scale.png    the MSE of the reference predictors and of the trained model (log)
    image_summary.json      the numbers behind the figures

    python -m scripts.analysis.plot_image_distributions
    python -m scripts.analysis.plot_image_distributions --train-episodes 10 --val-episodes 5
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data
from models.run_config import (OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref)
from scripts.analysis.plot_action_distributions import DEFAULT_RUN, SPLIT_STYLE, between_share

# --- A: fixed choices ---
OUT = OUTPUTS / "analysis" / "image_distributions"
CHANNELS = ("R", "G", "B")
CH_COLOR = ("#e34948", "#008300", "#2a78d6")    # dataviz palette: red, green, blue (semantic)
LOSS_WEIGHT = 0.1                                # LOSS_WEIGHTS["next_image_output"]
BIG = 0.1                                        # "large change": |Δx| > 0.1 (≈ 25 grey levels)
BATCH = 256                                      # frames per chunk (float32 work stays small)


# --- B: loading a few evenly spaced episodes ---
def pick(episodes, n):
    """n episodes evenly spaced over the split (deterministic), all of them if n >= len."""
    if n >= len(episodes):
        return list(episodes)
    return [episodes[i] for i in np.linspace(0, len(episodes) - 1, n).round().astype(int)]


def load_frames(run, split, n):
    cfg = json.loads((run / "config.json").read_text())
    stats = data.load_norm_stats(run / "norm_stats.json")
    root = dataset_root(cfg)
    eps, _ = data.drop_missing_videos(split, data.get_split_episodes(split, root), root=root,
                                      verbose=False)
    sp = data.load_split(split, root=root, stats=stats, episodes=pick(eps, n),
                         quat_ref=run_quat_ref(cfg, run), chunk=cfg.get("chunk"),
                         keep_ranges=run_keep_ranges(cfg, run))
    return sp


def chunks(idx):
    for i in range(0, len(idx), BATCH):
        yield idx[i:i + BATCH]


# --- C: statistics, streamed in chunks (frames stay uint8 in memory) ---
def measure(sp, mean_img=None):
    """Per split: exact pixel and Δ histograms (bincount on uint8 / int16), per-frame channel
    means, per-pair copy MSE, and (train) per-pixel sums for the maps; (val, with mean_img) the
    reference MSEs. All on the pairs t (pair_index): x(t) and x(t+1)."""
    f, t = sp["frames"], sp["pair_index"]
    H, W = f.shape[1:3]
    pix = np.zeros((3, 256), np.int64)
    dlt = np.zeros((3, 511), np.int64)
    frame_mean = np.empty((len(t), 3))
    copy_mse = np.empty(len(t))
    s1 = np.zeros((H, W, 3))
    s2 = np.zeros((H, W, 3))
    absd = np.zeros((H, W))
    ref = {"const_0.5": 0.0, "mean_image": 0.0, "copy_frame": 0.0}
    for c in chunks(np.arange(len(t))):
        x0, x1 = f[t[c]], f[t[c] + 1]                                   # uint8 (b, H, W, 3)
        d = x1.astype(np.int16) - x0.astype(np.int16)                   # -255 .. 255
        for ch in range(3):
            pix[ch] += np.bincount(x0[..., ch].ravel(), minlength=256)
            dlt[ch] += np.bincount((d[..., ch] + 255).ravel(), minlength=511)
        x0f = x0.astype(np.float32) / 255
        x1f = x1.astype(np.float32) / 255
        df = d.astype(np.float32) / 255
        frame_mean[c] = x0f.mean((1, 2))
        copy_mse[c] = (df ** 2).mean((1, 2, 3))
        s1 += x0f.sum(0)
        s2 += (x0f.astype(np.float64) ** 2).sum(0)
        absd += np.abs(df).mean(3).sum(0)
        if mean_img is not None:
            ref["const_0.5"] += float(((x1f - 0.5) ** 2).mean((1, 2, 3)).sum())
            ref["mean_image"] += float(((x1f - mean_img) ** 2).mean((1, 2, 3)).sum())
            ref["copy_frame"] += float(copy_mse[c].sum())
    n = len(t)
    mean = s1 / n
    return {"pix": pix, "dlt": dlt, "frame_mean": frame_mean, "copy_mse": copy_mse,
            "episode": sp["episode_index"][t], "mean_img": mean.astype(np.float32),
            "std_img": np.sqrt(np.maximum(s2 / n - mean ** 2, 0)), "absd": absd / n,
            "ref": {k: v / n for k, v in ref.items()} if mean_img is not None else None,
            "n_pairs": n, "episodes": [int(e) for e in np.unique(sp["episode_index"][t])]}


def hist_moments(h, values):
    p = h / h.sum()
    m = (p * values).sum()
    return m, np.sqrt((p * (values - m) ** 2).sum())


# --- D: figures ---
def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = OUT / name
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


def box(ax, txt):
    ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7,
            color="0.15", bbox=dict(fc="white", ec="0.8", alpha=0.85))


def style_ax(ax):
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)


def plot_hist(M, run_name):
    values = np.arange(256) / 255
    share = {s: between_share(M[s]["frame_mean"], M[s]["episode"]) for s in M}
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), squeeze=False)
    for ch in range(3):
        ax = axes[ch, 0]
        for s in M:
            h = M[s]["pix"][ch]
            st = dict(SPLIT_STYLE[s])
            st.setdefault("color", CH_COLOR[ch])
            ax.hist(values, bins=np.linspace(0, 1, 129), weights=h / h.sum() * 128,
                    label=f"{s} ({len(M[s]['episodes'])} episodes)", **st)
        m, sd = hist_moments(M["train"]["pix"][ch], values)
        h = M["train"]["pix"][ch]
        box(ax, f"train mean {m:.3f}  std {sd:.3f}\n"
                f"exactly 0: {100 * h[0] / h.sum():.1f}%   exactly 1: {100 * h[-1] / h.sum():.1f}%")
        ax.set_ylabel(f"{CHANNELS[ch]}\ndensity", fontsize=8)
        style_ax(ax)
        ax = axes[ch, 1]
        bins = np.linspace(min(M[s]["frame_mean"][:, ch].min() for s in M),
                           max(M[s]["frame_mean"][:, ch].max() for s in M), 80)
        for s in M:
            st = dict(SPLIT_STYLE[s])
            st.setdefault("color", CH_COLOR[ch])
            ax.hist(M[s]["frame_mean"][:, ch], bins=bins, density=True, **st)
        box(ax, f"between-episode share of the\nper-frame mean: train "
                f"{share['train'][ch]:.0%}, val {share['val'][ch]:.0%}")
        style_ax(ax)
    axes[0, 0].set_title("pixel values x = uint8 / 255 (image_input, next-image target)", fontsize=9)
    axes[0, 1].set_title("per-frame mean (brightness of the whole frame)", fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="upper center")
    axes[2, 0].set_xlabel("x  [0, 1]", fontsize=8)
    axes[2, 1].set_xlabel("frame mean  [0, 1]", fontsize=8)
    fig.suptitle(f"Image values: train vs val  [{run_name}]", fontsize=10)
    save(fig, "image_hist.png")
    return {s: dict(zip(CHANNELS, share[s].round(4).tolist())) for s in share}


def plot_examples(sp_val, M_val, run_name):
    """Three val pairs at the 10th, 50th and 99th percentile of the copy-frame MSE."""
    t = sp_val["pair_index"]
    order = np.argsort(M_val["copy_mse"], kind="stable")
    picks = [order[int(q * (len(order) - 1))] for q in (0.10, 0.50, 0.99)]
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), squeeze=False)
    for r, i in enumerate(picks):
        x0, x1 = sp_val["frames"][t[i]], sp_val["frames"][t[i] + 1]
        d = np.abs(x1.astype(np.float32) - x0.astype(np.float32)).mean(2) / 255
        axes[r, 0].imshow(x0)
        axes[r, 1].imshow(x1)
        im = axes[r, 2].imshow(d, cmap="magma", vmin=0, vmax=max(0.1, float(d.max())))
        fig.colorbar(im, ax=axes[r, 2], fraction=0.046)
        ep = int(sp_val["episode_index"][t[i]])
        axes[r, 0].set_ylabel(f"episode {ep}\ncopy MSE {M_val['copy_mse'][i]:.2g}", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    for c, title in enumerate(("frame t (input)", "frame t+1 (target)", "|Δx|, mean over RGB")):
        axes[0, c].set_title(title, fontsize=9)
    fig.suptitle(f"Val pairs with small (p10), median (p50) and large (p99) change  "
                 f"[{run_name}]", fontsize=10)
    save(fig, "image_examples.png")


def plot_delta(M, run_name):
    values = np.arange(-255, 256) / 255
    tr = M["train"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), squeeze=False)
    for ch in range(3):
        ax = axes[0, ch]
        h = tr["dlt"][ch]
        ax.bar(values, h, width=1 / 255, color=CH_COLOR[ch], log=True)
        _, sd = hist_moments(h, values)
        zero = h[255] / h.sum()
        big = h[np.abs(values) > BIG].sum() / h.sum()
        box(ax, f"std {sd:.3f}\nexactly 0: {100 * zero:.1f}%\n|Δx| > {BIG:g}: {100 * big:.2f}%")
        ax.set_title(f"Δx, channel {CHANNELS[ch]}", fontsize=9)
        ax.set_xlabel("x(t+1) − x(t)", fontsize=8)
        style_ax(ax)
    axes[0, 0].set_ylabel("count of pixels (log)", fontsize=8)
    ax = axes[0, 3]
    cm = tr["copy_mse"]
    ax.hist(cm, bins=np.logspace(np.log10(max(cm.min(), 1e-7)), np.log10(cm.max()), 80),
            color="0.45")
    ax.set_xscale("log")
    p50, p99 = np.percentile(cm, [50, 99])
    box(ax, f"mean {cm.mean():.2g}\nmedian {p50:.2g}\np99 {p99:.2g}\n"
            f"top 1% of pairs = {100 * np.sort(cm)[-max(1, len(cm) // 100):].sum() / cm.sum():.0f}%"
            f" of the sum")
    ax.set_title("per-pair MSE of 'copy frame'", fontsize=9)
    ax.set_xlabel("MSE (log)", fontsize=8)
    ax.set_ylabel("pairs", fontsize=8)
    style_ax(ax)
    fig.suptitle(f"One-frame image change  [train, {tr['n_pairs']} pairs from "
                 f"{len(tr['episodes'])} episodes, {run_name}]", fontsize=10)
    save(fig, "image_delta_hist.png")


def plot_maps(M, run_name):
    tr = M["train"]
    absd = tr["absd"]
    flat = np.sort(absd.ravel())[::-1]
    top5 = flat[:max(1, len(flat) // 20)].sum() / flat.sum()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(np.clip(tr["mean_img"], 0, 1))
    axes[0].set_title("train mean frame (what 'mean image' predicts)", fontsize=9)
    im = axes[1].imshow(tr["std_img"].mean(2), cmap="viridis")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[1].set_title("per-pixel std over all train frames\n(between and within episodes)",
                      fontsize=9)
    im = axes[2].imshow(absd, cmap="magma")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    axes[2].set_title(f"mean |Δx| per pixel (where the change is)\n"
                      f"top 5% of pixels = {100 * top5:.0f}% of all |Δx|", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Where the image varies and where it changes  [train, {run_name}]",
                 fontsize=10)
    save(fig, "image_change_map.png")
    return float(top5)


def plot_scale(ref, model_mse, run_name):
    names = ["constant 0.5", "train mean image", "trained model (full val)", "copy frame"]
    vals = [ref["const_0.5"], ref["mean_image"], model_mse, ref["copy_frame"]]
    colors = ["0.6", "0.6", "#eb6834", "#2a78d6"]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.barh(y, vals, color=colors)
    ax.set_xscale("log")
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:.2g}  (× 0.1 in the loss = {LOSS_WEIGHT * v:.1g})", va="center",
                fontsize=8)
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("next-image MSE on val, pixels in [0, 1]  (log)", fontsize=8)
    style_ax(ax)
    ax.set_title(f"Where the image loss sits: reference predictors vs the trained model  "
                 f"[{run_name}]", fontsize=9)
    save(fig, "image_loss_scale.png")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=DEFAULT_RUN)
    p.add_argument("--train-episodes", type=int, default=20, help="evenly spaced train episodes")
    p.add_argument("--val-episodes", type=int, default=10, help="evenly spaced val episodes")
    args = p.parse_args()

    run = OUTPUTS / args.run
    OUT.mkdir(parents=True, exist_ok=True)
    sp_tr = load_frames(run, "train", args.train_episodes)
    M = {"train": measure(sp_tr)}
    del sp_tr                                                    # frees ~1 GB of uint8 frames
    sp_val = load_frames(run, "val", args.val_episodes)
    M["val"] = measure(sp_val, mean_img=M["train"]["mean_img"])
    metrics = json.loads((run / "val_metrics.json").read_text())
    model_mse = float(metrics["next_image_mse"])

    between = plot_hist(M, args.run)
    plot_examples(sp_val, M["val"], args.run)
    plot_delta(M, args.run)
    top5 = plot_maps(M, args.run)
    plot_scale(M["val"]["ref"], model_mse, args.run)

    tr = M["train"]
    rms_d = [float(np.sqrt((tr["dlt"][c] * (np.arange(-255, 256) / 255) ** 2).sum()
                           / tr["dlt"][c].sum())) for c in range(3)]
    std_x = [hist_moments(tr["pix"][c], np.arange(256) / 255)[1] for c in range(3)]
    summary = {"run": args.run,
               "episodes": {s: M[s]["episodes"] for s in M},
               "pairs": {s: M[s]["n_pairs"] for s in M},
               "between_episode_share_frame_mean": between,
               "rms_delta_over_std_x": dict(zip(CHANNELS, (np.array(rms_d) / std_x).round(4).tolist())),
               "delta_exactly_zero_pct": dict(zip(CHANNELS, (100 * tr["dlt"][:, 255] /
                                                              tr["dlt"].sum(1)).round(2).tolist())),
               "copy_frame_mse_train_mean": float(tr["copy_mse"].mean()),
               "top5pct_pixels_share_of_abs_delta": top5,
               "val_reference_mse": M["val"]["ref"],
               "model_next_image_mse_full_val": model_mse,
               "loss_weight": LOSS_WEIGHT}
    (OUT / "image_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT / 'image_summary.json'}")


if __name__ == "__main__":
    main()
