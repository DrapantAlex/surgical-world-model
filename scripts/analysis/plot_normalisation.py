"""Phase N1: distributions of the actor's normalised inputs, zscore vs group-minmax (before N1).

One figure per normalisation group (outputs/figures/normalisation/<key>_<group>.png): one row
per dim, zscore left, group-minmax right; train pairs filled, val pairs as an outline (the
inputs the actor sees: s_n(t), a_n(t-1)), log counts so the tails stay visible. Marked: the
train min/max (solid, kept rows: they define group-minmax) and p0.1/p99.9 (dashed), ±1 (dotted);
each panel's title gives the % of val outside [-1, 1] and the dim's spread (p0.1..p99.9 half-range).
Stats from run_config.prepare_stats with the A1 run's options (as check_norm.py).

Printed report:
  - glitches (state only; the repo's rule, references.glitch_frames, GLITCH_G = 5): per state
    group, the divisor from the kept train rows with and without the glitch rows; a group whose
    divisor changes has its range set by a glitch;
  - squeeze: per dim, its p0.1..p99.9 half-range in group-minmax units (1/1.1 = the group's
    widest dim; a small value = a dim pressed into a narrow band by its group's divisor).

  python -m scripts.analysis.plot_normalisation [--run <A1 run>]
"""
import argparse
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data
from models.references import glitch_frames, glitch_thresholds
from models.run_config import OUTPUTS, dataset_root
from scripts.analysis.check_norm import RUN, load

TRAIN, VAL, INK = "#2a78d6", "#eb6834", "#555555"   # categorical slots 1, 2 (as the other plots)
FIG = OUTPUTS / "figures" / "normalisation"


def kept_rows(split, keep_ranges):
    """(N,) bool: the row lies in its episode's kept window (the rows the stats are made from)."""
    ep = split["episode_index"]
    out = np.zeros(len(ep), bool)
    episodes, starts, lengths = np.unique(ep, return_index=True, return_counts=True)
    for e, s, T in zip(episodes, starts, lengths):
        lo, hi = data.kept_window(int(e), int(T), keep_ranges)
        out[s + lo:s + hi + 1] = True
    return out


def panel(ax, tr, va, ref, title):
    """Histogram of train (filled) and val (outline); ref = the kept train rows (markers)."""
    lo, hi = min(tr.min(), va.min(), -1.05), max(tr.max(), va.max(), 1.05)
    bins = np.linspace(lo, hi, 121)
    ax.hist(tr, bins, color=TRAIN, alpha=0.55, label="train pairs")
    ax.hist(va, bins, histtype="step", color=VAL, linewidth=1.5, label="val pairs")
    ax.set_yscale("log")
    for x in (ref.min(), ref.max()):
        ax.axvline(x, color=INK, linewidth=1.2)
    for x in np.percentile(ref, (0.1, 99.9)):
        ax.axvline(x, color=INK, linewidth=1.0, linestyle="--")
    for x in (-1, 1):
        ax.axvline(x, color=INK, linewidth=0.8, linestyle=":")
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=7)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose options are used (A1)")
    args = p.parse_args()
    cfg = json.loads((OUTPUTS / args.run / "config.json").read_text())
    root = dataset_root(cfg)
    state_names, action_names = data.feature_names(root, cfg["rot6d"])
    norms = {}
    for norm in ("zscore", "group-minmax"):
        stats, _, keep_ranges, splits = load(cfg, norm)
        norms[norm] = (stats, splits)
    FIG.mkdir(parents=True, exist_ok=True)

    m_stats, m_splits = norms["group-minmax"]
    kept = kept_rows(m_splits["train"], keep_ranges)

    # glitches: state groups' divisor with and without the glitch rows (kept train rows)
    print("\nglitch rows (references.glitch_frames on train, kept rows) and the state divisors:")
    g = glitch_frames(m_splits["train"], glitch_thresholds(m_splits["train"]))
    raw = data.unnormalise(m_splits["train"]["states"], m_stats, "observation.state").astype(np.float64)
    for dims in m_stats["observation.state"]["groups"]:
        x = raw[kept][:, dims]
        clean = np.where(g[kept][:, dims], np.nan, x)
        div = data.group_divisor(x.min(0), x.max(0), [list(range(len(dims)))])[0]
        div_c = data.group_divisor(np.nanmin(clean, 0), np.nanmax(clean, 0), [list(range(len(dims)))])[0]
        n_g = int(g[kept][:, dims].sum())
        print(f"   {state_names[dims[0]]}..({len(dims)} dims): {n_g} glitch rows; divisor {div:.5g}, "
              f"without them {div_c:.5g} (ratio {div / div_c:.4f})"
              f"{'  <-- range set by a glitch' if div / div_c > 1 + 1e-9 else ''}")

    # one figure per group, and the squeeze table
    print("\nsqueeze: p0.1..p99.9 half-range in group-minmax units (the group's widest dim ~ 0.9); "
          "% val outside [-1, 1]")
    for key, names, col in (("observation.state", state_names, "states"),
                            ("action", action_names, "actions")):
        shift = 0 if key == "observation.state" else 1   # inputs: s_n(t), a_n(t-1)
        for dims in m_stats[key]["groups"]:
            fig, axes = plt.subplots(len(dims), 2, figsize=(10, 1.7 * len(dims) + 0.8), squeeze=False)
            for r, d in enumerate(dims):
                for c, (norm, (stats, splits)) in enumerate(norms.items()):
                    tr = splits["train"][col][splits["train"]["pair_index"] - shift, d]
                    va = splits["val"][col][splits["val"]["pair_index"] - shift, d]
                    ref = splits["train"][col][kept, d]
                    q = np.percentile(ref, (0.1, 99.9))
                    out_pct = 100 * np.mean(np.abs(va) > 1)
                    panel(axes[r, c], tr, va, ref,
                          f"{names[d]} - {norm}: val outside ±1 {out_pct:.2f} %, "
                          f"half-range {(q[1] - q[0]) / 2:.3f}")
                    if norm == "group-minmax":
                        print(f"   {names[d]:22s} {(q[1] - q[0]) / 2:.3f}   {out_pct:.2f} %")
            axes[0, 0].legend(fontsize=7, loc="upper right")
            label = ("s_n(t)" if shift == 0 else "a_n(t-1)") + f", group {names[dims[0]]} ({len(dims)} dims)"
            fig.suptitle(f"{label}: zscore (left) vs group-minmax (right); solid = train min/max, "
                         f"dashed = p0.1/p99.9 (kept rows), dotted = ±1", fontsize=9)
            fig.tight_layout()
            path = FIG / f"{'state' if shift == 0 else 'action'}_{re.sub(r'[^A-Za-z0-9]+', '_', names[dims[0]]).strip('_')}.png"
            fig.savefig(path, dpi=130)
            plt.close(fig)
            print(f"   saved {path}")


if __name__ == "__main__":
    main()
