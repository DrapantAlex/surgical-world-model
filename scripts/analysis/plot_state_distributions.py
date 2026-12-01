"""State ID card, figures: how the state (input and next-state target) is distributed.

Measurement only: nothing is trained, nothing in models/ is changed. For one run (default: the
history seed-0 run, --state-skip, next-state loss = MSE in z units), tables only (no frames), the
run's own train-only norm_stats.json and keep ranges, the run's pairs t (pair_index).

    absolute    s(t): raw (degrees for display; the table is in rad) and z = (s - mean) / std
    change      Δs(t) = s(t+1) - s(t), the one-frame change, in three units:
                  raw        degrees
                  z units    Δs / std_s = s_n(t+1) - s_n(t): with --state-skip (next_state =
                             state + Dense, the Dense zero-initialised) the model starts as "copy
                             state", so this is exactly its error at init, and what MSE sees
                  median     Δs / max(median|Δs|, 0.25 mean|Δs|) per dim (the E7 ruler, computed
                             here on the same pairs; for reference, not used by this run)

Figures -> outputs/analysis/state_distributions/
    state_hist.png          s(t) per dim, raw | z-scored, train and val overlaid (densities)
    state_episodes.png      per dim, each episode's p5..p95 of s(t), sorted by its median, and the
                            share of the variance that is between episodes (train and val)
    state_delta_hist.png    Δs per dim, raw | z units | median ruler (train, log counts)
    state_loss_share.png    per dim: RMS(Δs) / std(s), and its share of the next-state MSE of the
                            copy predictor (= the loss at init with --state-skip), train
    state_summary.json      the numbers behind the figures

    python -m scripts.analysis.plot_state_distributions
    python -m scripts.analysis.plot_state_distributions --max-episodes 20
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data
from models.run_config import OUTPUTS, dataset_root
from scripts.analysis.plot_action_distributions import (BINS, DEFAULT_RUN, SPLIT_STYLE, TAIL,
                                                        between_share, load_tables)

# --- A: fixed choices ---
OUT = OUTPUTS / "analysis" / "state_distributions"
DEG = 180.0 / np.pi              # joint angles are plotted in degrees (the table is in rad)
GROUP_COLOR = {"kuka_joint_pos": "#2a78d6", "endo360_joint_pos": "#eb6834"}   # dataviz slots 1, 2
FLOOR_C = 0.25                   # the E7 ruler's floor: max(median, FLOOR_C x mean) of |Δs|


# --- B: the state of every pair t, absolute and change ---
def state_views(sp, stats):
    """For every pair t of sp: absolute s(t) (raw rad, z) and the change Δs = s(t+1) - s(t)
    (raw rad, z units), plus the episode of t. z units of Δs = s_n(t+1) - s_n(t)."""
    t = sp["pair_index"]
    z = sp["states"].astype(np.float64)
    std = np.asarray(stats["observation.state"]["std"], np.float64) + 1e-8   # as normalise()
    raw = data.unnormalise(sp["states"], stats, "observation.state").astype(np.float64)
    return {"abs_raw": raw[t], "abs_z": z[t], "d_raw": raw[t + 1] - raw[t],
            "d_z": z[t + 1] - z[t], "episode": sp["episode_index"][t], "std": std}


def median_ruler(d_raw):
    """The E7 ruler per dim, raw units: max(median |Δs|, FLOOR_C x mean |Δs|)."""
    a = np.abs(d_raw)
    return np.maximum(np.median(a, 0), FLOOR_C * a.mean(0))


def group_of(names):
    """Per dim, its group name (kuka_joint_pos / endo360_joint_pos), from data.state_groups."""
    g = {d: name for name, dims in data.state_groups(names).items() for d in dims}
    return [g[d] for d in range(len(names))]


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.985))      # keep the suptitle clear of the column titles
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


# --- C: absolute state ---
def plot_state_hist(v, names, groups, run_name):
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 2.0 * len(names)), squeeze=False)
    for d, name in enumerate(names):
        color = GROUP_COLOR[groups[d]]
        for c, (key, scale, xlabel) in enumerate([("abs_raw", DEG, "degrees"),
                                                  ("abs_z", 1.0, "std of s_d (train)")]):
            ax = axes[d, c]
            xs = {s: v[s][key][:, d] * scale for s in v}
            bins = np.linspace(min(x.min() for x in xs.values()),
                               max(x.max() for x in xs.values()), BINS // 2)
            for s, x in xs.items():
                st = dict(SPLIT_STYLE[s])
                st.setdefault("color", color)
                ax.hist(x, bins=bins, density=True, label=f"{s} ({len(x)})", **st)
            tr, va = xs["train"], xs["val"]
            out = 100 * ((va < np.percentile(tr, 0.5)) | (va > np.percentile(tr, 99.5))).mean()
            box(ax, f"train mean {tr.mean():.3g}  std {tr.std():.3g}\n"
                    f"val   mean {va.mean():.3g}  std {va.std():.3g}\n"
                    f"val outside train p0.5..p99.5: {out:.1f}%")
            style_ax(ax)
            if d == 0:
                ax.set_title(("raw" if c == 0 else "z-scored (state_input)"), fontsize=10)
                if c == 0:
                    ax.legend(fontsize=7, loc="upper left")
            if d == len(names) - 1:
                ax.set_xlabel(xlabel, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{name}\ndensity", fontsize=8)
    fig.suptitle(f"Absolute state s(t): train vs val  [{run_name}]", fontsize=10)
    save(fig, "state_hist.png")


def plot_state_episodes(v, names, groups, run_name):
    share = {s: between_share(v[s]["abs_z"], v[s]["episode"]) for s in v}
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
    for d, name in enumerate(names):
        ax = axes.flat[d]
        rows = []
        for s in v:
            z, ep = v[s]["abs_z"][:, d], v[s]["episode"]
            for e in np.unique(ep):
                p5, p50, p95 = np.percentile(z[ep == e], [5, 50, 95])
                rows.append((p50, p5, p95, s))
        rows.sort(key=lambda r: r[0])
        for x, (p50, p5, p95, s) in enumerate(rows):
            col = GROUP_COLOR[groups[d]] if s == "train" else "0.1"
            ax.vlines(x, p5, p95, color=col, lw=0.8, alpha=0.6 if s == "train" else 0.9)
            ax.plot(x, p50, ".", color=col, ms=2)
        ax.set_title(f"{name}\nbetween-episode share: train {share['train'][d]:.0%}, "
                     f"val {share['val'][d]:.0%}", fontsize=9)
        ax.set_xlabel("episodes, sorted by median", fontsize=8)
        ax.set_ylabel("s(t)  [std of s_d]", fontsize=8)
        style_ax(ax)
    fig.suptitle(f"Absolute state per episode (z units): one bar = one episode (p5..p95), "
                 f"dot = median, colored = train, black = val  [{run_name}]", fontsize=10)
    save(fig, "state_episodes.png")
    return {s: dict(zip(names, share[s].round(4).tolist())) for s in share}


# --- D: one-frame change ---
def plot_delta_hist(v, names, groups, ruler, run_name):
    tr = v["train"]
    cols = [("raw", tr["d_raw"] * DEG, "degrees / frame"),
            ("z units = next-state error at init (MSE)", tr["d_z"], "std of s_d"),
            ("median ruler (E7, reference)", tr["d_raw"] / ruler, "typical |Δs_d|")]
    fig, axes = plt.subplots(len(names), 3, figsize=(14, 2.0 * len(names)), squeeze=False)
    for d, name in enumerate(names):
        for c, (title, x, xlabel) in enumerate(cols):
            ax = axes[d, c]
            y = x[:, d]
            ax.hist(y, bins=BINS, color=GROUP_COLOR[groups[d]], log=True)
            p1, p99 = np.percentile(y, [1, 99])
            for p in (p1, p99):
                ax.axvline(p, color="0.35", lw=0.8, ls="--")
            txt = (f"std {y.std():.3g}\np1 {p1:.3g}  p99 {p99:.3g}\n"
                   f"min {y.min():.3g}  max {y.max():.3g}\n"
                   f"exactly 0: {100 * (y == 0).mean():.1f}%")
            if c == 2:
                txt += f"\n|y| > {TAIL:g}: {100 * (np.abs(y) > TAIL).mean():.2f}%"
            box(ax, txt)
            style_ax(ax)
            if d == 0:
                ax.set_title(title, fontsize=10)
            if d == len(names) - 1:
                ax.set_xlabel(xlabel, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{name}\ncount (log)", fontsize=8)
    fig.suptitle(f"One-frame state change Δs = s(t+1) − s(t)  [train, {len(tr['d_z'])} pairs, "
                 f"{run_name}]", fontsize=10)
    save(fig, "state_delta_hist.png")


def plot_loss_share(v, names, groups, run_name):
    tr = v["train"]
    ratio = np.sqrt((tr["d_z"] ** 2).mean(0)) / tr["abs_z"].std(0)   # RMS(Δs) / std(s)
    mse = (tr["d_z"] ** 2).mean(0)                                    # copy-state MSE per dim
    share = mse / mse.sum()
    colors = [GROUP_COLOR[g] for g in groups]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    axes[0].barh(y, ratio, color=colors)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("RMS(Δs) / std(s)   [log]: one frame of motion vs the spread", fontsize=8)
    axes[0].set_title("How small one frame of motion is", fontsize=10)
    for i, r in enumerate(ratio):
        axes[0].text(r, i, f" {r:.2g}", va="center", fontsize=7)
    axes[1].barh(y, 100 * share, color=colors)
    axes[1].set_xlabel("% of the next-state MSE of 'copy state' (= the loss at init)", fontsize=8)
    axes[1].set_title(f"Who the state loss is made of  (total MSE {mse.mean():.2g})", fontsize=10)
    for i, s in enumerate(share):
        axes[1].text(100 * s, i, f" {100 * s:.1f}%", va="center", fontsize=7)
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].invert_yaxis()
    for ax in axes:
        style_ax(ax)
    fig.suptitle(f"State: motion vs spread, and the per-joint share of the state loss  "
                 f"[train, {run_name}]", fontsize=10)
    save(fig, "state_loss_share.png")
    return ({n: round(float(r), 5) for n, r in zip(names, ratio)},
            {n: round(float(s), 4) for n, s in zip(names, share)}, float(mse.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=DEFAULT_RUN)
    p.add_argument("--max-episodes", type=int, default=None, help="first N episodes per split (default: all)")
    args = p.parse_args()

    run = OUTPUTS / args.run
    sp, stats, _, _ = load_tables(run, "train", args.max_episodes)
    val = load_tables(run, "val", args.max_episodes)[0]
    cfg = json.loads((run / "config.json").read_text())
    names = data.feature_names(dataset_root(cfg))[0]          # state names
    groups = group_of(names)
    v = {"train": state_views(sp, stats), "val": state_views(val, stats)}
    ruler = median_ruler(v["train"]["d_raw"])
    OUT.mkdir(parents=True, exist_ok=True)

    plot_state_hist(v, names, groups, args.run)
    between = plot_state_episodes(v, names, groups, args.run)
    plot_delta_hist(v, names, groups, ruler, args.run)
    ratio, share, mse = plot_loss_share(v, names, groups, args.run)
    summary = {"run": args.run, "pairs": {s: len(v[s]["episode"]) for s in v},
               "between_episode_share": between, "rms_delta_over_std_abs": ratio,
               "copy_state_mse_share": share, "copy_state_mse_mean": mse,
               "median_ruler_rad": dict(zip(names, ruler.round(6).tolist())),
               "delta_exactly_zero_pct": dict(zip(names, (100 * (v["train"]["d_raw"] == 0)
                                                           .mean(0)).round(2).tolist()))}
    (OUT / "state_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT / 'state_summary.json'}")


if __name__ == "__main__":
    main()
