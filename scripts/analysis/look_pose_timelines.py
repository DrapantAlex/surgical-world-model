"""Phase A1: timelines of the action's position and orientation along val episodes (GT, and
with --runs the predictions of trained state-only chunk runs).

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

NEW (A1, after the run): --runs <run> [<run> ...] (state-only --chunk runs, quaternion or --rot6d)
adds a second figure per episode (<split>_ep<NNN>_pred.png). Each run is rebuilt from its own
config and stats and predicts that episode's pairs; a prediction made at t for step s is drawn
at its target frame t + s - 1:
  1. position at step 16, GT vs each run (mm, relative to the first drawn GT frame);
  2. orientation at step 16: angle from the first drawn GT orientation, GT vs each run (deg);
  3. position error per pair at steps 1 and 16 (mm, log scale), each run;
  4. rotation error per pair at steps 1 and 16 (deg, log scale), each run (quaternion runs:
     quaternion -> R; --rot6d runs: Gram-Schmidt, as in the evaluation);
  5. the c1z check: GT |Δc1z| per frame next to the GT rotation per frame.
Prints the per-episode mean errors and, over all episodes, how often c1z is the 6D component
that moves most on the largest per-frame rotations (the top 5 %).

NEW (A3b): when every --runs entry is a group-minmax run (actions in about (-1, 1)), a third
figure per episode (<split>_ep<NNN>_norm.png): one row per action dim, the absolute output at
step 16 in normalised units, GT vs each run, the ±1 limits, and the frames where |GT a_n| > EDGE
shaded (near the edge: does the tanh run lag or under-predict there?). Prints, per run and step
(1, 16), on the near-edge elements vs the rest: mean |â - a| and the edge bias
sign(a) (â - a) (< 0 = the output stays short of the edge, towards the centre).
NEW (A3b) --inputs: one illustration figure (<split>_ep<NNN>_inputs.png, the first episode) of
the normalised inputs s_n(t) and a_n(t) of the first --runs entry, one panel per normalisation
group, with the ±1 band (for Michael).

  python -m scripts.analysis.look_pose_timelines [--run <run>] [--split val] [--episodes 2]
      [--runs <run> <run> --labels bar A1] [--inputs]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import data, rotation
from models.metrics import POSITION_TO_MM, quaternion_angle_deg
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref, run_rot6d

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


# --- C: NEW (A1) predictions of trained runs on one episode ---
PRED_STEPS = (1, 16)
EDGE = 0.8           # NEW (A3b): |a_n| above this = near the edge of (-1, 1)
SPIKE_TOP = 0.05     # the c1z check: the largest 5 % of per-frame rotations

def run_predictions(run, ep, split):
    """One state-only chunk run on one episode's pairs. Returns {t (P,), pos_pred / pos_true
    (P, k, 3) mm, R_pred / R_true (P, k, 3, 3)}; t = frame index in the episode."""
    from models.state_only import build_from_config     # TF only when --runs is given
    from scripts.train_state_only import xy
    out = OUTPUTS / run
    cfg = json.loads((out / "config.json").read_text())
    if cfg.get("model_type") != "state_only" or not cfg.get("chunk"):
        raise SystemExit(f"{run}: not a state-only chunk run")
    stats, root, rot6d = data.load_norm_stats(out / "norm_stats.json"), dataset_root(cfg), run_rot6d(cfg)
    sp = data.load_split(split, root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                         with_frames=False, episodes=[ep], chunk=cfg["chunk"],
                         keep_ranges=run_keep_ranges(cfg, out), history=cfg.get("history", False),
                         rot6d=rot6d)
    model = build_from_config(cfg, *data.feature_dims(root, rot6d), chunk_factor=sp["chunk_factor"])
    model.load_weights(str(out / "best.weights.h5"))
    t = sp["pair_index"]
    pred = model.predict(xy(sp, cfg.get("absolute"))[0], batch_size=1024, verbose=0)
    anchor_n = data.chunk_anchors(sp, t)[0]
    if cfg.get("absolute"):
        pred = data.absolute_to_offsets(pred, anchor_n, sp["chunk_factor"])
    scale = data.chunk_scale_per_dim(stats)
    anchor = data.unnormalise(anchor_n, stats, "action").astype(np.float64)[:, None, :]
    raw_pred = anchor + pred * scale                    # absolute a(t+i), raw units
    raw_true = anchor + data.chunk_targets(sp, t) * scale
    names = data.feature_names(root, rot6d)[1]
    if rot6d:
        d = data.rot6d_starts(names)[0]
        to_R = lambda x: rotation.gram_schmidt_6d(x[..., d:d + 6])
        prefix = names[d].rsplit(".", 2)[0]
    else:
        d = data.quaternion_starts(names)[0]
        to_R = lambda x: rotation.quat_to_matrix(x[..., d:d + 4])
        prefix = names[d].rsplit(".", 2)[0]
    pos = [names.index(f"{prefix}.{c}") for c in "xyz"]
    return {"t": t, "pos_pred": raw_pred[..., pos] * POSITION_TO_MM,
            # NEW (A3b): the absolute outputs and targets in normalised units, and the norm
            "abs_pred": data.offsets_to_absolute(pred, anchor_n, sp["chunk_factor"]),
            "abs_true": data.chunk_absolute_targets(sp, t), "norm": stats["norm"], "names": names,
            "pos_true": raw_true[..., pos] * POSITION_TO_MM,
            "R_pred": to_R(raw_pred), "R_true": to_R(raw_true)}

def plot_predictions(ep, split, preds, r6_gt, step_deg, window, path):
    """The prediction figure of one episode; preds = {label: run_predictions(...)}."""
    labels = list(preds)
    first = preds[labels[0]]
    for lab in labels[1:]:
        if not np.array_equal(preds[lab]["t"], first["t"]):
            raise SystemExit(f"episode {ep}: the runs have different pairs")
    t, k = first["t"], first["pos_true"].shape[1]
    styles = ["--", ":", "-."]
    fig, ax = plt.subplots(5, 1, figsize=(13, 16), sharex=True)
    # 1-2: step 16 trajectories (GT from the first run's targets; identical in every run)
    s16 = k - 1
    x16 = t + s16
    ref_p, ref_R = first["pos_true"][0, s16], first["R_true"][0, s16]
    for i, c in enumerate("xyz"):
        ax[0].plot(x16, first["pos_true"][:, s16, i] - ref_p[i], color=f"C{i}", lw=1.5, label=f"GT {c}")
        for j, lab in enumerate(labels):
            ax[0].plot(x16, preds[lab]["pos_pred"][:, s16, i] - ref_p[i], styles[j], color=f"C{i}",
                       lw=1, label=f"{lab} {c}")
    ax[0].set_ylabel(f"position, step {k} (mm from first)")
    ax[0].legend(loc="upper right", ncol=3, fontsize=7)
    gt_ang = rotation.rotation_angle_deg(np.broadcast_to(ref_R, first["R_true"][:, s16].shape),
                                         first["R_true"][:, s16])
    ax[1].plot(x16, gt_ang, color="k", lw=1.5, label="GT")
    for j, lab in enumerate(labels):
        ang = rotation.rotation_angle_deg(np.broadcast_to(ref_R, preds[lab]["R_pred"][:, s16].shape),
                                          preds[lab]["R_pred"][:, s16])
        ax[1].plot(x16, ang, styles[j], color=f"C{3 + j}", lw=1, label=lab)
    ax[1].set_ylabel(f"orientation, step {k} (deg from first)")
    ax[1].legend(loc="upper right", fontsize=8)
    # 3-4: errors per pair at steps 1 and 16
    print(f"ep {ep:4d} ({len(t)} pairs):", end="")
    for j, lab in enumerate(labels):
        r = preds[lab]
        for s, lw in zip(PRED_STEPS, (0.7, 1.2)):
            i = s - 1
            e_mm = np.linalg.norm(r["pos_pred"][:, i] - r["pos_true"][:, i], axis=-1)
            e_deg = rotation.rotation_angle_deg(r["R_pred"][:, i], r["R_true"][:, i])
            ax[2].plot(t + i, e_mm, styles[j], color=f"C{j}" if s == 1 else f"C{j + 2}", lw=lw,
                       label=f"{lab} step {s}")
            ax[3].plot(t + i, e_deg, styles[j], color=f"C{j}" if s == 1 else f"C{j + 2}", lw=lw,
                       label=f"{lab} step {s}")
            print(f"  {lab} s{s}: {e_mm.mean():.4f} mm {e_deg.mean():.4f} deg", end="")
    print()
    for a, unit in ((ax[2], "mm"), (ax[3], "deg")):
        a.set_yscale("log")
        a.set_ylabel(f"error per pair ({unit})")
        a.legend(loc="upper right", ncol=2, fontsize=7)
    # 5: the c1z check
    d_c1z = np.r_[np.nan, np.abs(np.diff(r6_gt[:, 2]))]
    ax[4].plot(np.arange(len(r6_gt)), d_c1z, color="C2", lw=0.8)
    ax[4].set_ylabel("GT |Δc1z| per frame", color="C2")
    twin = ax[4].twinx()
    twin.plot(np.arange(len(step_deg)), step_deg, color="C3", lw=0.8, alpha=0.7)
    twin.set_ylabel("GT rotation per frame (deg)", color="C3")
    ax[4].set_xlabel("frame (the target frame of each prediction)")
    lo, hi = window
    for a in ax:
        a.axvspan(-0.5, lo - 0.5, color="grey", alpha=0.15, lw=0)
        a.axvspan(hi + 0.5, len(r6_gt) - 0.5, color="grey", alpha=0.15, lw=0)
    fig.suptitle(f"{split} episode {ep}: GT vs predicted ({', '.join(labels)})")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

def plot_normalised(ep, split, preds, window, n_frames, path):
    """NEW (A3b): step-16 absolute outputs in normalised units, one row per action dim, and the
    near-edge statistics (printed). preds: group-minmax runs only (checked by the caller)."""
    labels = list(preds)
    first = preds[labels[0]]
    t, names = first["t"], first["names"]
    k = first["abs_true"].shape[1]
    styles = ["--", ":", "-."]
    fig, ax = plt.subplots(len(names), 1, figsize=(13, 1.6 * len(names) + 1), sharex=True)
    x = t + k - 1
    for d, a in enumerate(ax):
        gt = first["abs_true"][:, k - 1, d]
        a.fill_between(x, -1.05, 1.05, where=np.abs(gt) > EDGE, color="grey", alpha=0.25, lw=0,
                       step="mid", label=f"|GT| > {EDGE}")
        a.plot(x, gt, color="k", lw=1.3, label="GT")
        for j, lab in enumerate(labels):
            a.plot(x, preds[lab]["abs_pred"][:, k - 1, d], styles[j], color=f"C{j}", lw=1, label=lab)
        for y in (-1, 1):
            a.axhline(y, color="#555555", lw=0.8)
        a.set_ylim(-1.08, 1.08)
        a.set_ylabel(names[d].replace("kuka_pose.", ""), fontsize=8)
    ax[0].legend(loc="upper right", ncol=len(labels) + 2, fontsize=7)
    lo, hi = window
    for a in ax:
        a.axvspan(-0.5, lo - 0.5, color="grey", alpha=0.1, lw=0)
        a.axvspan(hi + 0.5, n_frames - 0.5, color="grey", alpha=0.1, lw=0)
    ax[-1].set_xlabel(f"frame (the target frame of the step-{k} prediction)")
    fig.suptitle(f"{split} episode {ep}: absolute output a_n at step {k} (group-minmax units), "
                 f"GT vs {', '.join(labels)}; ±1 limits, shaded = |GT| > {EDGE}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    for s in PRED_STEPS:
        a_true = first["abs_true"][:, s - 1]
        edge = np.abs(a_true) > EDGE
        line = f"  ep {ep} step {s:2d}: {edge.sum()} near-edge elements of {edge.size};"
        for lab in labels:
            err = preds[lab]["abs_pred"][:, s - 1] - a_true
            bias = np.sign(a_true) * err
            near = (f"|err| {np.abs(err[edge]).mean():.4f}, bias {bias[edge].mean():+.4f}"
                    if edge.any() else "-")
            line += f"  {lab}: near edge {near}; rest |err| {np.abs(err[~edge]).mean():.4f}"
        print(line)

def plot_inputs(ep, split, run, path):
    """NEW (A3b): the normalised inputs s_n(t), a_n(t) of one episode, one panel per normalisation
    group of the run's own stats, the ±1 band and the kept window (illustration)."""
    out = OUTPUTS / run
    cfg = json.loads((out / "config.json").read_text())
    stats, root, rot6d = data.load_norm_stats(out / "norm_stats.json"), dataset_root(cfg), run_rot6d(cfg)
    keep = run_keep_ranges(cfg, out)
    sp = data.load_split(split, root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                         with_frames=False, episodes=[ep], rot6d=rot6d)
    state_names, action_names = data.feature_names(root, rot6d)
    panels = [("state", "states", state_names, g) for g in stats["observation.state"]["groups"]] + \
             [("action", "actions", action_names, g) for g in stats["action"]["groups"]]
    fig, ax = plt.subplots(len(panels), 1, figsize=(13, 2.4 * len(panels) + 1), sharex=True)
    frames = np.arange(len(sp["states"]))
    for a, (kind, col, names, dims) in zip(ax, panels):
        a.axhspan(-1, 1, color="#2a78d6", alpha=0.06, lw=0)
        for y in (-1, 1):
            a.axhline(y, color="#555555", lw=0.8)
        for d in dims:
            a.plot(frames, sp[col][:, d], lw=1, label=names[d].replace("kuka_pose.", ""))
        div = stats["observation.state" if kind == "state" else "action"]["divisor"][dims[0]]
        a.set_ylim(-1.15, 1.15)
        a.set_ylabel(f"{kind} (normalised)", fontsize=8)
        a.set_title(f"{kind} group {names[dims[0]]} ({len(dims)} dims), one divisor {div:.4g}",
                    fontsize=9)
        a.legend(loc="upper right", ncol=min(len(dims), 7), fontsize=7)
    lo, hi = data.kept_window(ep, len(frames), keep)
    for a in ax:
        a.axvspan(-0.5, lo - 0.5, color="grey", alpha=0.15, lw=0)
        a.axvspan(hi + 0.5, len(frames) - 0.5, color="grey", alpha=0.15, lw=0)
    ax[-1].set_xlabel("frame")
    fig.suptitle(f"{split} episode {ep}: the actor's inputs under {stats['norm']} "
                 f"(offset = each dim's mid-range, one divisor per group, x 1.1); grey = outside the keep range")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

def c1z_spikes(r6_list, step_list, windows):
    """Over the kept frames of every episode: on the largest SPIKE_TOP per-frame rotations,
    how often is c1z the 6D component with the largest |change|? And the correlation of
    |Δc1z| with the rotation per frame."""
    d6, rot = [], []
    for r6, sd, (lo, hi) in zip(r6_list, step_list, windows):
        d6.append(np.abs(np.diff(r6[lo:hi + 1], axis=0)))
        rot.append(sd[lo + 1:hi + 1])
    d6, rot = np.concatenate(d6), np.concatenate(rot)
    top = rot >= np.quantile(rot, 1 - SPIKE_TOP)
    winner = np.argmax(d6[top], axis=1)
    share = np.bincount(winner, minlength=6) / top.sum()
    corr = np.corrcoef(d6[:, 2], rot)[0, 1]
    names = ["c1x", "c1y", "c1z", "c2x", "c2y", "c2z"]
    print(f"\nc1z check ({top.sum()} of {len(rot)} kept frames = the top {100 * SPIKE_TOP:.0f} % "
          f"per-frame rotations, >= {np.quantile(rot, 1 - SPIKE_TOP):.3f} deg):")
    print("  largest-moving 6D component on those frames: "
          + ", ".join(f"{n} {100 * v:.0f} %" for n, v in zip(names, share)))
    print(f"  correlation |Δc1z| vs rotation per frame (all kept frames): {corr:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose quaternion reference and keep ranges are used")
    p.add_argument("--split", default="val", choices=["train", "val"])   # never the test split
    p.add_argument("--episodes", type=int, default=2, help="first N episodes of the split")
    p.add_argument("--runs", nargs="+", default=None,   # NEW (A1)
                   help="trained state-only chunk runs: their predictions, one figure per episode")
    p.add_argument("--labels", nargs="+", default=None, help="short names for --runs (legend)")
    p.add_argument("--inputs", action="store_true",   # NEW (A3b)
                   help="also the normalised-inputs illustration of the first episode (first --runs entry)")
    args = p.parse_args()
    labels = args.labels or args.runs
    if args.runs and len(labels) != len(args.runs):
        p.error("--labels needs one name per --runs entry")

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
    r6_list, step_list, windows = [], [], []
    for ep in episodes[:args.episodes]:
        pos, q, q_raw = episode_pose(ep, root, quat_ref, names, q0)
        window = data.kept_window(ep, len(pos), keep)
        plot_episode(ep, args.split, pos, q, q_raw, window, prefix,
                     OUT / f"{args.split}_ep{ep:03d}.png")
        r6 = rotation.quat_to_6d(q)
        step_deg = np.r_[np.nan, quaternion_angle_deg(q[1:], q[:-1])]
        r6_list.append(r6), step_list.append(step_deg), windows.append(window)
        if args.runs:   # NEW (A1)
            preds = {lab: run_predictions(run, ep, args.split) for lab, run in zip(labels, args.runs)}
            plot_predictions(ep, args.split, preds, r6, step_deg, window,
                             OUT / f"{args.split}_ep{ep:03d}_pred.png")
            if all(r["norm"] == "group-minmax" for r in preds.values()):   # NEW (A3b)
                plot_normalised(ep, args.split, preds, window, len(pos),
                                OUT / f"{args.split}_ep{ep:03d}_norm.png")
        if args.inputs and args.runs and ep == episodes[0]:   # NEW (A3b)
            plot_inputs(ep, args.split, args.runs[0], OUT / f"{args.split}_ep{ep:03d}_inputs.png")
    if args.runs:
        c1z_spikes(r6_list, step_list, windows)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
