"""Phase A1, steps 0-1: timelines of the action's position and orientation along val episodes.

One figure per episode (outputs/analysis/pose_timelines/<split>_ep<NNN>.png), panels on a
shared frame axis:
  1. position x, y, z (mm);
  2. quaternion components: canonical (solid, what the model sees), the file's own sign
     (faint dashed; where they differ, the stored sign is on the other side: double cover)
     and the round trip q -> 6D -> Gram-Schmidt -> q (black dotted, on the canonical side;
     it must lie exactly on the solid lines);
  3. the 6D representation (columns 1 and 2 of R), what the actor sees with 6D;
  4. per-frame motion: |p(t) - p(t-1)| (mm) and the angle between q(t-1) and q(t) (deg).
Frames outside the keep range are shaded (training never uses them).
Prints one summary line per episode (length, kept window, largest per-frame moves, the
largest angle from the episode's first kept frame).

Reads the action tables of a few episodes only (no frames, no TF). The canonical sign and
the keep ranges are those of an existing run.

  python -m scripts.analysis.look_pose_timelines [--run <run>] [--split val] [--episodes 2]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data, rotation
from models.metrics import POSITION_TO_MM, quaternion_angle_deg
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref

OUT = OUTPUTS / "analysis" / "pose_timelines"
RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-seed0"   # the bar


# --- A: one episode, raw units ---
def position_dims(names, quat_start):
    """The 3 position dims of the same prefix as the quaternion ("kuka_pose.x/y/z")."""
    prefix = names[quat_start].rsplit(".", 2)[0]            # "kuka_pose.ori.x" -> "kuka_pose"
    dims = [names.index(f"{prefix}.{c}") for c in "xyz"]
    return dims, prefix

def episode_pose(ep, root, quat_ref, names, q0):
    """Raw action table of one episode: position (T, 3) in mm, quaternion canonical and as
    stored (T, 4 each)."""
    _, raw = data.load_table(ep, root, None)                 # the file's own signs
    _, canon = data.load_table(ep, root, quat_ref) if quat_ref else (None, raw)
    pos_dims, _ = position_dims(names, q0)
    pos = canon[:, pos_dims].astype(np.float64) * POSITION_TO_MM
    return pos, canon[:, q0:q0 + 4].astype(np.float64), raw[:, q0:q0 + 4].astype(np.float64)


# --- B: figure and summary ---
def plot_episode(ep, split, pos, q, q_raw, window, prefix, path):
    T = len(pos)
    t = np.arange(T)
    step_mm = np.r_[np.nan, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
    step_deg = np.r_[np.nan, quaternion_angle_deg(q[1:], q[:-1])]

    # step 1: round trip q -> 6D -> Gram-Schmidt -> q; its sign is arbitrary (double cover),
    # so it is drawn on the canonical side
    r6 = rotation.quat_to_6d(q)
    q_rt = rotation.matrix_to_quat(rotation.gram_schmidt_6d(r6))
    q_rt *= np.where(np.sum(q_rt * q, axis=1) < 0, -1, 1)[:, None]

    fig, ax = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    for i, c in enumerate("xyz"):
        ax[0].plot(t, pos[:, i], label=c)
    ax[0].set_ylabel(f"{prefix} position (mm)")
    for i, c in enumerate("xyzw"):
        line, = ax[1].plot(t, q[:, i], label=f"{c} (canonical)")
        ax[1].plot(t, q_raw[:, i], "--", color=line.get_color(), alpha=0.35, lw=0.8)
        ax[1].plot(t, q_rt[:, i], ":", color="k", lw=1.2,
                   label="via 6D (round trip)" if i == 0 else None)
    ax[1].set_ylabel("quaternion (dashed: file sign)")
    for i, c in enumerate(["c1x", "c1y", "c1z", "c2x", "c2y", "c2z"]):
        ax[2].plot(t, r6[:, i], "-" if i < 3 else "--", color=f"C{i % 3}", label=c)
    ax[2].set_ylabel("6D (columns 1, 2 of R)")
    ax[2].legend(loc="upper right", ncol=6, fontsize=8)
    ax[3].plot(t, step_mm, color="C0", lw=0.8)
    ax[3].set_ylabel("|Δp| per frame (mm)", color="C0")
    twin = ax[3].twinx()
    twin.plot(t, step_deg, color="C3", lw=0.8)
    twin.set_ylabel("rotation per frame (deg)", color="C3")
    ax[3].set_xlabel("frame")
    lo, hi = window
    for a in ax:
        if lo > 0:
            a.axvspan(-0.5, lo - 0.5, color="grey", alpha=0.15, lw=0)
        if hi < T - 1:
            a.axvspan(hi + 0.5, T - 0.5, color="grey", alpha=0.15, lw=0)
    ax[0].legend(loc="upper right", ncol=3, fontsize=8)
    ax[1].legend(loc="upper right", ncol=4, fontsize=8)
    fig.suptitle(f"{split} episode {ep}: action pose (grey = outside the keep range)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

    k = slice(lo, hi + 1)                                    # summary on the kept rows only
    flipped = np.mean(np.sum(q[k] * q_raw[k], axis=1) < 0)
    from_start = quaternion_angle_deg(q[k], np.broadcast_to(q[lo], q[k].shape))
    print(f"ep {ep:4d}: T={T:4d} kept [{lo}, {hi}]  max step {np.nanmax(step_mm[lo + 1:hi + 1]):6.3f} mm "
          f"{np.nanmax(step_deg[lo + 1:hi + 1]):6.3f} deg  max from start {from_start.max():6.2f} deg  "
          f"file sign flipped on {100 * flipped:.0f} % of kept rows")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose quaternion reference and keep ranges are used")
    p.add_argument("--split", default="val", choices=["train", "val"])   # never the test split
    p.add_argument("--episodes", type=int, default=2, help="first N episodes of the split")
    args = p.parse_args()

    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    root = dataset_root(cfg)
    quat_ref, keep = run_quat_ref(cfg, out), run_keep_ranges(cfg, out)
    names = data.feature_names(root)[1]                       # action names
    starts = data.quaternion_starts(names)
    if len(starts) != 1:
        raise ValueError(f"expected one action quaternion, found {len(starts)} in {names}")
    q0 = starts[0]
    _, prefix = position_dims(names, q0)

    OUT.mkdir(parents=True, exist_ok=True)
    episodes, _ = data.drop_missing_videos(args.split, data.get_split_episodes(args.split, root),
                                           root=root, verbose=False)   # the episodes training uses
    for ep in episodes[:args.episodes]:
        pos, q, q_raw = episode_pose(ep, root, quat_ref, names, q0)
        window = data.kept_window(ep, len(pos), keep)
        plot_episode(ep, args.split, pos, q, q_raw, window, prefix,
                     OUT / f"{args.split}_ep{ep:03d}.png")
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
