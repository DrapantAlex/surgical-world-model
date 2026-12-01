"""Action ID card, figures: how the actions and the actor's chunk target are distributed.

Measurement only: nothing is trained, nothing in models/ is changed. For one --chunk run (default:
the history seed-0 run), tables only (no frames). Chunk figures: TRAIN split; the same chunk offset

    o_i(t) = a(t+i) - a(t-1),   i = 0 .. k-1   (step k = i + 1; step 1 = a(t) - a(t-1))

is shown in three units, per action dim:
    raw         o_i                                   (position in mm, quaternion in its own units)
    z-scored    o_i / std_d   = a_n(t+i) - a_n(t-1)   (what you get from two normalised actions)
    chunk-sc.   o_i / scale[i, group(d)]              (the actor's real target, data.chunk_targets)

The statistics are the run's own train-only norm_stats.json (action mean/std, action_chunk scale),
quat_reference.json and keep_ranges.csv, so the values are exactly the ones training sees.

Figures -> outputs/analysis/action_distributions/
    hist_<group>_step<k>.png   one row per dim of the group, columns raw | z-scored | chunk-scaled
    horizon.png                size of the target at every step k = 1 .. K, per dim and per view
Absolute-action figures (could a(t+i) itself be the target?): TRAIN and VAL a(t) at every pair t
    abs_hist_<group>.png       a(t) per dim, raw | z-scored, train and val overlaid (densities)
    abs_episodes.png           per dim, each episode's p5..p95 range sorted by its median, and the
                               share of the variance that is between episodes (train)
    abs_vs_delta.png           RMS of the offset a(t+k-1) - a(t-1) / std of a(t), k = 1 .. K (train):
                               the precision an absolute target needs to beat "copy a(t-1)"
    abs_summary.json           the numbers behind the three figures

    python -m scripts.analysis.plot_action_distributions
    python -m scripts.analysis.plot_action_distributions --steps 1 8 16 --max-episodes 20
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref

# --- A: fixed choices ---
DEFAULT_RUN = "star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-val1000-seed0"
OUT = OUTPUTS / "analysis" / "action_distributions"
VIEWS = ("raw", "z-scored", "chunk-scaled")
GROUP_COLOR = {"position": "#2a78d6", "quaternion": "#eb6834"}   # dataviz default slots 1, 2
MM = 1000.0                      # position offsets are plotted in mm (the table is in m)
BINS = 200
TAIL = 5.0                       # "% |y| > 5" in the text box of the scaled views


# --- B: loading, and the three views of the chunk offsets ---
def load_tables(run, split, max_episodes=None):
    """One split's tables (no frames) with the run's options and train-only stats. Returns
    (sp, stats, names, groups); groups is {"position": [dims], "quaternion": [dims]}."""
    cfg = json.loads((run / "config.json").read_text())
    if not cfg.get("chunk"):
        raise SystemExit(f"{run.name}: not a --chunk run (no chunk target to show)")
    stats = data.load_norm_stats(run / "norm_stats.json")
    root = dataset_root(cfg)
    eps = data.get_split_episodes(split, root)
    eps, _ = data.drop_missing_videos(split, eps, root=root, verbose=False)
    sp = data.load_split(split, root=root, stats=stats, episodes=eps[:max_episodes],
                         quat_ref=run_quat_ref(cfg, run), with_frames=False,
                         chunk=cfg["chunk"], keep_ranges=run_keep_ranges(cfg, run))
    names = data.feature_names(root)[1]
    q = set(i for s in data.quaternion_starts(names) for i in range(s, s + 4))
    groups = {"position": [d for d in range(len(names)) if d not in q],
              "quaternion": sorted(q)}
    return sp, stats, names, groups


def load_offsets(sp, stats):
    """Chunk offsets of every pair t of sp, in the three units: {view: (P, k, action_dim) float64}."""
    t = sp["pair_index"]
    k = stats["action_chunk"]["k"]
    a_n = sp["actions"].astype(np.float64)                           # normalised actions
    z = a_n[t[:, None] + np.arange(k)] - a_n[t - 1][:, None]         # (P, k, D) = o_i / std
    std = np.asarray(stats["action"]["std"], np.float64) + 1e-8      # the 1e-8 of normalise()
    raw = z * std                                                    # o_i in the table's units
    scaled = data.chunk_targets(sp, t).astype(np.float64)            # the real target (float32)
    # sanity: the target really is raw / scale (float32 rounding only)
    expect = raw / data.chunk_scale_per_dim(stats).astype(np.float64)
    assert np.allclose(scaled, expect, rtol=1e-4, atol=1e-4), "chunk target != o_i / scale"
    return {"raw": raw, "z-scored": z, "chunk-scaled": scaled}


def absolute(sp, stats):
    """Absolute action a(t) at every pair t of sp (the step-1 absolute target, the WM's action_input):
    (raw (P, D) in the table's units, z (P, D) = (a - mean) / std, episode (P,))."""
    t = sp["pair_index"]
    z = sp["actions"][t].astype(np.float64)
    raw = data.unnormalise(sp["actions"][t], stats, "action").astype(np.float64)
    return raw, z, sp["episode_index"][t]


def unit(view, group):
    if view == "raw":
        return "mm" if group == "position" else "quaternion units"
    return "std of a_d" if view == "z-scored" else "scale[k, group]"


def display(x, view, group):
    """Values as plotted: raw position in mm, everything else unchanged."""
    return x * MM if (view == "raw" and group == "position") else x


# --- C: histograms (one figure per group and step) ---
def plot_histograms(views, names, groups, step, n_pairs, run_name):
    i = step - 1
    for group, dims in groups.items():
        color = GROUP_COLOR[group]
        fig, axes = plt.subplots(len(dims), 3, figsize=(13, 2.3 * len(dims)), squeeze=False)
        for r, d in enumerate(dims):
            for c, view in enumerate(VIEWS):
                ax = axes[r, c]
                y = display(views[view][:, i, d], view, group)
                ax.hist(y, bins=BINS, color=color, log=True)
                p1, p99 = np.percentile(y, [1, 99])
                for p in (p1, p99):
                    ax.axvline(p, color="0.35", lw=0.8, ls="--")
                txt = (f"std {y.std():.3g}\np1 {p1:.3g}  p99 {p99:.3g}\n"
                       f"min {y.min():.3g}  max {y.max():.3g}\n"
                       f"exactly 0: {100 * (y == 0).mean():.1f}%")
                if view != "raw":
                    txt += f"\n|y| > {TAIL:g}: {100 * (np.abs(y) > TAIL).mean():.2f}%"
                ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                        color="0.15", bbox=dict(fc="white", ec="0.8", alpha=0.85))
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.25, lw=0.5)
                if r == 0:
                    ax.set_title(view, fontsize=10)
                if r == len(dims) - 1:
                    ax.set_xlabel(unit(view, group), fontsize=8)
                if c == 0:
                    ax.set_ylabel(f"{names[d]}\ncount (log)", fontsize=8)
        fig.suptitle(f"Actor chunk target, {group}, step {step}: a(t+{i}) − a(t−1)   "
                     f"[train, {n_pairs} pairs, {run_name}]", fontsize=10)
        fig.tight_layout()
        path = OUT / f"hist_{group}_step{step:02d}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"wrote {path}")


# --- D: size of the target along the horizon ---
def horizon_summary(abs_y):
    """abs_y: |target| of one dim and one view, shape (P, k) (pairs x horizon steps).
    Returns (center, low, high), each shape (k,): the line and the band drawn at each step."""
    # median (the scale is a median too, so a scaled median of 1 = "as large as the scale"),
    # band = the middle half of the pairs (p25 .. p75)
    low, high = np.percentile(abs_y, [25, 75], axis=0)
    return np.median(abs_y, axis=0), low, high


def plot_horizon(views, names, groups, n_pairs, run_name):
    k = next(iter(views.values())).shape[1]
    steps = np.arange(1, k + 1)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), squeeze=False)
    for r, (group, dims) in enumerate(groups.items()):
        for c, view in enumerate(VIEWS):
            ax = axes[r, c]
            for j, d in enumerate(dims):
                y = np.abs(display(views[view][:, :, d], view, group))
                center, lo, hi = horizon_summary(y)
                ls = ("-", "--", ":", "-.")[j]
                ax.plot(steps, center, color=GROUP_COLOR[group], ls=ls, lw=2, label=names[d])
                ax.fill_between(steps, lo, hi, color=GROUP_COLOR[group], alpha=0.08)
            ax.set_xticks(steps)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_title(f"{group}: {view}", fontsize=10)
            ax.set_xlabel("horizon step k  (offset a(t+k−1) − a(t−1))", fontsize=8)
            ax.set_ylabel(f"|target|  [{unit(view, group)}]", fontsize=8)
            if c == 0:
                ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Size of the actor chunk target at each horizon step  "
                 f"[train, {n_pairs} pairs, {run_name}]", fontsize=10)
    fig.tight_layout()
    path = OUT / "horizon.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


# --- E: absolute actions a(t) ---
SPLIT_STYLE = {"train": dict(alpha=0.55, histtype="stepfilled"),
               "val": dict(color="0.1", lw=1.2, histtype="step")}


def plot_abs_histograms(abs_, names, groups, run_name):
    """abs_[split] = (raw, z, episode). One figure per group: rows = dims, columns raw | z-scored."""
    for group, dims in groups.items():
        fig, axes = plt.subplots(len(dims), 2, figsize=(10, 2.3 * len(dims)), squeeze=False)
        for r, d in enumerate(dims):
            for c, view in enumerate(("raw", "z-scored")):
                ax = axes[r, c]
                xs = {s: display(abs_[s][c][:, d], view, group) for s in abs_}
                lo = min(x.min() for x in xs.values())
                hi = max(x.max() for x in xs.values())
                bins = np.linspace(lo, hi, BINS // 2)
                for s, x in xs.items():
                    style = dict(SPLIT_STYLE[s])
                    style.setdefault("color", GROUP_COLOR[group])
                    ax.hist(x, bins=bins, density=True, label=f"{s} ({len(x)})", **style)
                tr, va = xs["train"], xs["val"]
                out = 100 * ((va < np.percentile(tr, 0.5)) | (va > np.percentile(tr, 99.5))).mean()
                txt = (f"train mean {tr.mean():.3g}  std {tr.std():.3g}\n"
                       f"val   mean {va.mean():.3g}  std {va.std():.3g}\n"
                       f"val outside train p0.5..p99.5: {out:.1f}%")
                ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                        color="0.15", bbox=dict(fc="white", ec="0.8", alpha=0.85))
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.25, lw=0.5)
                if r == 0:
                    ax.set_title(view, fontsize=10)
                    if c == 0:
                        ax.legend(fontsize=7, loc="upper left")
                if r == len(dims) - 1:
                    ax.set_xlabel("mm" if (view == "raw" and group == "position") else
                                  ("quaternion units" if view == "raw" else "std of a_d (train)"),
                                  fontsize=8)
                if c == 0:
                    ax.set_ylabel(f"{names[d]}\ndensity", fontsize=8)
        fig.suptitle(f"Absolute action a(t), {group}: train vs val  [{run_name}]", fontsize=10)
        fig.tight_layout()
        path = OUT / f"abs_hist_{group}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"wrote {path}")


def between_share(z, episode):
    """Per dim, the share of the variance of z (P, D) that is between episodes:
    var(episode means, weighted by length) / total var (law of total variance)."""
    eps, inv, n = np.unique(episode, return_inverse=True, return_counts=True)
    means = np.stack([np.bincount(inv, weights=z[:, d]) / n for d in range(z.shape[1])], 1)
    between = (n[:, None] * (means - z.mean(0)) ** 2).sum(0) / len(z)
    return between / z.var(0)


def plot_abs_episodes(abs_, names, groups, run_name):
    """Per dim: every episode's p5..p95 range of a(t) (z units), episodes sorted by their median;
    train in the group color, val in black. Title: between-episode share of the variance."""
    dims = [d for g in groups.values() for d in g]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
    share = {s: between_share(abs_[s][1], abs_[s][2]) for s in abs_}
    for j, d in enumerate(dims):
        ax = axes.flat[j]
        group = next(g for g, ds in groups.items() if d in ds)
        rows = []
        for s in abs_:
            z, ep = abs_[s][1][:, d], abs_[s][2]
            for e in np.unique(ep):
                p5, p50, p95 = np.percentile(z[ep == e], [5, 50, 95])
                rows.append((p50, p5, p95, s))
        rows.sort(key=lambda r: r[0])
        for x, (p50, p5, p95, s) in enumerate(rows):
            col = GROUP_COLOR[group] if s == "train" else "0.1"
            ax.vlines(x, p5, p95, color=col, lw=0.8, alpha=0.6 if s == "train" else 0.9)
            ax.plot(x, p50, ".", color=col, ms=2)
        ax.set_title(f"{names[d]}\nbetween-episode share: train {share['train'][d]:.0%}, "
                     f"val {share['val'][d]:.0%}", fontsize=9)
        ax.set_xlabel("episodes, sorted by median", fontsize=8)
        ax.set_ylabel("a(t)  [std of a_d]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.5, "one bar = one episode, p5..p95 of a(t)\n"
                       "dot = its median\ncolored = train, black = val",
                       fontsize=9, va="center", transform=axes.flat[-1].transAxes)
    fig.suptitle(f"Absolute action per episode (z units)  [{run_name}]", fontsize=10)
    fig.tight_layout()
    path = OUT / "abs_episodes.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")
    return {s: dict(zip([names[d] for d in range(len(names))], share[s].round(4).tolist()))
            for s in share}


def plot_abs_vs_delta(views, z_abs, names, groups, run_name):
    """RMS of the z-scored offset a_n(t+k-1) - a_n(t-1) divided by the std of the absolute a_n(t),
    per dim and step (train), log scale. If the actor's target were the absolute a(t+k-1), an MSE
    of exactly this ratio squared (x std^2) is what "copy a(t-1)" already scores."""
    z_off = views["z-scored"]                                    # (P, k, D)
    k = z_off.shape[1]
    steps = np.arange(1, k + 1)
    ratio = np.sqrt((z_off ** 2).mean(0)) / z_abs.std(0)         # (k, D)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (group, dims) in zip(axes, groups.items()):
        for j, d in enumerate(dims):
            ax.plot(steps, ratio[:, d], color=GROUP_COLOR[group], ls=("-", "--", ":", "-.")[j],
                    lw=2, label=names[d])
        ax.set_yscale("log")
        ax.set_xticks(steps)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5, which="both")
        ax.set_title(f"{group}: size of the motion vs spread of the absolute value", fontsize=10)
        ax.set_xlabel("horizon step k  (offset a(t+k−1) − a(t−1))", fontsize=8)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("RMS(offset) / std(a)   [log]", fontsize=8)
    fig.suptitle(f"How small the motion is inside the absolute target  [train, {run_name}]",
                 fontsize=10)
    fig.tight_layout()
    path = OUT / "abs_vs_delta.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")
    return {names[d]: {"k1": round(float(ratio[0, d]), 5), "k8": round(float(ratio[7, d]), 5),
                       f"k{k}": round(float(ratio[-1, d]), 5)} for d in range(len(names))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=DEFAULT_RUN)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 16], help="histogram steps, 1-based")
    p.add_argument("--max-episodes", type=int, default=None, help="first N episodes per split (default: all)")
    figs = ["hist", "horizon", "abs-hist", "abs-episodes", "abs-vs-delta"]
    p.add_argument("--figures", nargs="+", choices=figs, default=figs)
    args = p.parse_args()

    run = OUTPUTS / args.run
    sp, stats, names, groups = load_tables(run, "train", args.max_episodes)
    views = load_offsets(sp, stats)
    n_pairs = len(sp["pair_index"])
    OUT.mkdir(parents=True, exist_ok=True)
    if "hist" in args.figures:
        for step in args.steps:
            plot_histograms(views, names, groups, step, n_pairs, args.run)
    if "horizon" in args.figures:
        plot_horizon(views, names, groups, n_pairs, args.run)
    if any(f.startswith("abs") for f in args.figures):
        val = load_tables(run, "val", args.max_episodes)[0]
        abs_ = {"train": absolute(sp, stats), "val": absolute(val, stats)}
        summary = {"run": args.run, "pairs": {s: len(a[0]) for s, a in abs_.items()}}
        if "abs-hist" in args.figures:
            plot_abs_histograms(abs_, names, groups, args.run)
        if "abs-episodes" in args.figures:
            summary["between_episode_share"] = plot_abs_episodes(abs_, names, groups, args.run)
        if "abs-vs-delta" in args.figures:
            summary["rms_offset_over_std_abs"] = plot_abs_vs_delta(views, abs_["train"][1], names,
                                                                   groups, args.run)
        (OUT / "abs_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"wrote {OUT / 'abs_summary.json'}")


if __name__ == "__main__":
    main()
