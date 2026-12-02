"""Phase A1, before training: the 6D rotation offsets per component under the shared group scale.

The actor's chunk target (option C) is o_i / scale_g(i), o_i = a(t+i) - a(t-1), with ONE
scale per step and group: with --rot6d the 6 components of the 6D share it. A component
that moves much less than the others gets a tiny target and little weight in the loss (the
old z/w problem of the quaternion). This script measures it, per component, at steps 1, 8, 16
(step 1 = a(t), the CHUNK_STEPS convention).

- The scale is data.compute_chunk_scale(rot6d=True) on the train split: the numbers training uses.
- Near-constant vs informative is decided from the data: a component whose |level| is > 0.9 on
  most rows can change only to second order (cos), see diary A1 step 1.
- Position x/y/z under their own group scale, for reference (A2).
Tables only (no frames); train split only (default: all of it, as prepare_stats).

  python -m scripts.analysis.look_rot6d_offsets [--run <run>] [--max-episodes N]
Output: outputs/analysis/rot6d_offsets/ (offsets_hist.png, summary.json)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data
from models.metrics import CHUNK_STEPS
from models.run_config import (CHUNK_FLOOR_C, OUTPUTS, dataset_root, run_keep_ranges,
                               run_quat_ref)

OUT = OUTPUTS / "analysis" / "rot6d_offsets"
RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-seed0"   # the bar
STEPS = (1, 8, 16)
LEVEL = 0.9          # |component| above this on most rows = near-constant


# --- A: offsets of the train split, as compute_chunk_scale builds them ---
def train_offsets(root, episodes, quat_ref, keep, k):
    """o_i = a(t+i) - a(t-1), i = 0..k-1, raw 6D action, valid t as compute_chunk_scale;
    also the anchors a(t-1) and every kept row's action (for the levels).
    Returns (offsets (P, k, D), anchors (P, D), rows (R, D))."""
    offsets, anchors, rows = [], [], []
    for ep in episodes:
        a = data.load_kept_table(ep, root, quat_ref, keep, rot6d=True)[1].astype(np.float64)
        rows.append(a)
        T = len(a)
        if T < k + 1:
            continue
        t = np.arange(1, T - k + 1)
        offsets.append(a[t[:, None] + np.arange(k)] - a[t - 1][:, None])
        anchors.append(a[t - 1])
    return np.concatenate(offsets), np.concatenate(anchors), np.concatenate(rows)


# --- B: per-component summary ---
def summary(scaled, dims, names):
    """{name: {std, median_abs, p95_abs}} of the scaled offsets of one step."""
    return {names[d]: {"std": float(scaled[:, d].std()),
                       "median_abs": float(np.median(np.abs(scaled[:, d]))),
                       "p95_abs": float(np.percentile(np.abs(scaled[:, d]), 95))} for d in dims}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose keep ranges, chunk and dataset are used")
    p.add_argument("--max-episodes", type=int, default=None,
                   help="first N train episodes only (quick look; default: the whole train split)")
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    root, keep, quat_ref, k = dataset_root(cfg), run_keep_ranges(cfg, out), run_quat_ref(cfg, out), cfg["chunk"]
    names = data.feature_names(root, rot6d=True)[1]
    r6 = data.rot6d_starts(names)
    if len(r6) != 1:
        raise ValueError(f"expected one 6D group, found {len(r6)} in {names}")
    rot_dims = list(range(r6[0], r6[0] + 6))
    pos_dims = [names.index(f"{names[r6[0]].rsplit('.', 2)[0]}.{c}") for c in "xyz"]

    episodes, _ = data.drop_missing_videos("train", data.get_split_episodes("train", root),
                                           root=root, verbose=False)   # as prepare_stats
    episodes = episodes[:args.max_episodes]
    chunk = data.compute_chunk_scale(episodes, root, quat_ref, k, CHUNK_FLOOR_C, keep, rot6d=True)
    scale = data.chunk_scale_per_dim({"action_chunk": chunk,
                                      "action": {"std": [1.0] * len(names)}})   # (k, D), raw units
    g_rot = next(g for g, dims in enumerate(chunk["groups"]) if rot_dims[0] in dims)
    g_pos = next(g for g, dims in enumerate(chunk["groups"]) if pos_dims[0] in dims)
    offsets, anchors, rows = train_offsets(root, episodes, quat_ref, keep, k)
    scaled = offsets / scale                                                     # the targets
    print(f"{len(episodes)} train episodes, {len(offsets)} chunk windows, {len(rows)} kept rows")

    # levels: which 6D components sit near +-1 (they can only change to second order)
    level = {names[d]: {"mean": float(rows[:, d].mean()), "mean_abs": float(np.abs(rows[:, d]).mean()),
                        "share_abs_gt_0.9": float(np.mean(np.abs(rows[:, d]) > LEVEL))}
             for d in rot_dims}
    near = [names[d] for d in rot_dims if level[names[d]]["share_abs_gt_0.9"] > 0.5]
    info = [names[d] for d in rot_dims if names[d] not in near]
    print("\n6D levels (all kept train rows):")
    for n, v in level.items():
        tag = "near-constant" if n in near else "informative"
        print(f"  {n:22s} mean {v['mean']:+.3f}  mean|.| {v['mean_abs']:.3f}  "
              f"|.|>{LEVEL}: {100 * v['share_abs_gt_0.9']:5.1f} %  -> {tag}")

    report = {"episodes": len(episodes), "windows": int(len(offsets)), "levels": level,
              "near_constant": near, "informative": info, "steps": {}}
    for s in STEPS:
        i = s - 1
        rot = summary(scaled[:, i], rot_dims, names)
        pos = summary(scaled[:, i], pos_dims, names)
        info_mean = np.mean([rot[n]["std"] for n in info])
        for n in rot:
            rot[n]["std_over_informative_mean"] = rot[n]["std"] / info_mean
        report["steps"][f"step_{s:02d}"] = {"group_scale_rot": float(chunk["scale"][i][g_rot]),
                                            "group_scale_pos": float(chunk["scale"][i][g_pos]),
                                            "rot": rot, "pos": pos}
        print(f"\nstep {s} (group scale: rot {chunk['scale'][i][g_rot]:.3e}, pos {chunk['scale'][i][g_pos]:.3e} raw)")
        print(f"  {'component':22s} {'std':>8s} {'med|.|':>8s} {'p95|.|':>8s} {'std/info':>9s}")
        for group, label in [(info, "informative"), (near, "near-constant")]:
            for n in group:
                v = rot[n]
                print(f"  {n:22s} {v['std']:8.4f} {v['median_abs']:8.4f} {v['p95_abs']:8.4f} "
                      f"{v['std_over_informative_mean']:9.3f}   ({label})")
        stds = [rot[n]["std"] for n in info]
        meds = [rot[n]["median_abs"] for n in info]
        print(f"  informative: max/min std = {max(stds) / min(stds):.2f}, "
              f"max/min median|.| = {max(meds) / min(meds):.2f}")
        # per ROW: each component split by its own anchor level |a(t-1)| > LEVEL ("near") or not
        # ("free"): measures the second-order effect without fixing which components are near +-1
        by_level = {}
        print(f"  by the component's own anchor level (|a(t-1)| > {LEVEL} = near):")
        print(f"  {'component':22s} {'near %':>7s} {'med near':>9s} {'med free':>9s} {'p95 free':>9s} {'free/all-free':>13s}")
        free_meds = {names[d]: float(np.median(np.abs(scaled[np.abs(anchors[:, d]) <= LEVEL, i, d])))
                     for d in rot_dims}
        free_mean = np.mean(list(free_meds.values()))
        for d in rot_dims:
            nr = np.abs(anchors[:, d]) > LEVEL
            x = np.abs(scaled[:, i, d])
            by_level[names[d]] = {"share_near": float(nr.mean()),
                                  "median_abs_near": float(np.median(x[nr])) if nr.any() else None,
                                  "median_abs_free": free_meds[names[d]],
                                  "p95_abs_free": float(np.percentile(x[~nr], 95)),
                                  "free_over_mean_free": free_meds[names[d]] / free_mean}
            v = by_level[names[d]]
            near_txt = f"{v['median_abs_near']:9.4f}" if nr.any() else f"{'-':>9s}"
            print(f"  {names[d]:22s} {100 * v['share_near']:6.1f}% {near_txt} {v['median_abs_free']:9.4f} "
                  f"{v['p95_abs_free']:9.4f} {v['free_over_mean_free']:13.3f}")
        fm = list(free_meds.values())
        print(f"  free rows, all 6: max/min median|.| = {max(fm) / min(fm):.2f}")
        report["steps"][f"step_{s:02d}"]["rot_by_anchor_level"] = by_level
        for n, v in pos.items():
            print(f"  {n:22s} {v['std']:8.4f} {v['median_abs']:8.4f} {v['p95_abs']:8.4f}   (position)")

    # figure: steps x 6D components, near-constant in grey
    fig, ax = plt.subplots(len(STEPS), 6, figsize=(18, 3 * len(STEPS)))
    for r, s in enumerate(STEPS):
        for c, d in enumerate(rot_dims):
            x = scaled[:, s - 1, d]
            lim = np.percentile(np.abs(scaled[:, s - 1, rot_dims]), 99.5)
            ax[r, c].hist(np.clip(x, -lim, lim), bins=80, range=(-lim, lim),
                          color="grey" if names[d] in near else f"C{c}")
            ax[r, c].set_title(f"{names[d].rsplit('.', 1)[1]}, step {s}: std {x.std():.3f}", fontsize=9)
            ax[r, c].set_yscale("log")
    fig.suptitle("6D offsets / shared group scale (option-C target), train split; "
                 "grey = near-constant; x clipped at the 99.5th pct of |all 6|")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "offsets_hist.png", dpi=100)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
