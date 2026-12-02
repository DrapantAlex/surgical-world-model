"""Phase A1, step 3: checks of the 6D metrics in models/metrics.py (exit 1 if one fails).

The same val pairs are loaded twice, with quaternions and with --rot6d (each with its own
statistics from the first train episodes, as a run computes them), then:
  1. stand-still is the same physical prediction in both: chunk/*_mm identical (1e-9 mm),
     chunk/kuka_pose.ori_deg within TOL_DEG, every reported step and the mean;
  2. a perfect 6D predictor (pred = true): 0 mm, < TOL_DEG;
  3. a known rotation: every true rotation turned by 1 deg about its own x axis (R @ Rx(1)),
     given as the 6D prediction -> TOL_DEG of 1 deg at every step;
  4. standstill_ratio_physical(stand-still, stand-still) = 1 for every key;
and, with --pred-run (a trained --rot6d state-only run, e.g. a smoke run):
  5. GS vs SVD: the mean and max angle between GS(pred) and the SVD projection of the
     predicted 6D (nearest pair of orthonormal columns: symmetric in c1 and c2). Printed only:
     how much the choice of projection (D3: GS) matters for that model's predictions.
Tables only (no frames); train and val episodes are subsets (--train-episodes, --episodes).

  python -m scripts.analysis.check_rot6d_metrics [--run <run>] [--episodes 3] [--train-episodes 20]
                                                 [--pred-run <rot6d run>]
"""
import argparse
import json
import sys

import numpy as np

from models import data, metrics, rotation
from models.evaluation import chunk_baseline_metrics
from models.run_config import (CHUNK_FLOOR_C, OUTPUTS, dataset_root, run_keep_ranges,
                               run_quat_ref, run_rot6d)

RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-seed0"   # the bar
TOL_DEG = 1e-4
TOL_MM = 1e-9


# --- A: the same val pairs in both representations ---
def setup(root, quat_ref, keep, k, train_eps, val_eps, rot6d):
    stats = data.compute_norm_stats(train_eps, root, quat_ref, keep, rot6d)
    stats["action_chunk"] = data.compute_chunk_scale(train_eps, root, quat_ref, k, CHUNK_FLOOR_C,
                                                     keep, rot6d)
    val = data.load_split("val", root=root, stats=stats, quat_ref=quat_ref, with_frames=False,
                          episodes=val_eps, chunk=k, keep_ranges=keep, rot6d=rot6d)
    return stats, val, data.feature_names(root, rot6d)[1]

def rot_x(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def svd_6d(r6):
    """(..., 6) -> (..., 3, 3): the nearest orthonormal pair to [a1 a2] (U V^T of the thin SVD),
    third column = c1 x c2. Unlike Gram-Schmidt, symmetric in the two columns."""
    A = np.stack([r6[..., :3], r6[..., 3:]], -1)                    # (..., 3, 2)
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    Q = U @ Vt
    return np.concatenate([Q, np.cross(Q[..., 0], Q[..., 1])[..., None]], -1)


# --- B: GS vs SVD on a trained run's predictions (TF only here) ---
def gs_vs_svd(run):
    from models.state_only import build_from_config
    from scripts.train_state_only import xy
    out = OUTPUTS / run
    cfg = json.loads((out / "config.json").read_text())
    if not run_rot6d(cfg) or cfg.get("model_type") != "state_only":
        raise SystemExit(f"--pred-run {run}: not a --rot6d state-only run")
    stats, root = data.load_norm_stats(out / "norm_stats.json"), dataset_root(cfg)
    val = data.load_split("val", root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                          with_frames=False, episodes=cfg.get("val_episodes"), chunk=cfg["chunk"],
                          keep_ranges=run_keep_ranges(cfg, out), history=cfg.get("history", False),
                          rot6d=True)
    model = build_from_config(cfg, *data.feature_dims(root, True), chunk_factor=val["chunk_factor"])
    model.load_weights(str(out / "best.weights.h5"))
    t = val["pair_index"]
    pred = model.predict(xy(val, cfg.get("absolute"))[0], batch_size=1024, verbose=0)
    anchor_n = data.chunk_anchors(val, t)[0]
    if cfg.get("absolute"):
        pred = data.absolute_to_offsets(pred, anchor_n, val["chunk_factor"])
    raw = (data.unnormalise(anchor_n, stats, "action").astype(np.float64)[:, None, :]
           + pred * data.chunk_scale_per_dim(stats))                 # predicted absolute, raw
    names = data.feature_names(root, True)[1]
    d = data.rot6d_starts(names)[0]
    r6 = raw[..., d:d + 6]
    angle = rotation.rotation_angle_deg(rotation.gram_schmidt_6d(r6), svd_6d(r6))
    col = np.degrees(np.arccos(np.clip(
        np.sum(r6[..., :3] * r6[..., 3:], -1)
        / (np.linalg.norm(r6[..., :3], axis=-1) * np.linalg.norm(r6[..., 3:], axis=-1)), -1, 1)))
    print(f"\n5. GS vs SVD on {run} ({len(t)} val pairs x {r6.shape[1]} steps):")
    print(f"   angle(GS(pred), SVD(pred)): mean {angle.mean():.2e} deg, max {angle.max():.2e} deg")
    print(f"   angle between the predicted columns c1, c2 (90 = orthogonal): mean {col.mean():.3f}, "
          f"min {col.min():.3f}, max {col.max():.3f} deg")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose keep ranges, chunk and dataset are used")
    p.add_argument("--episodes", type=int, default=3, help="first N val episodes")
    p.add_argument("--train-episodes", type=int, default=20, help="first N train episodes (stats)")
    p.add_argument("--pred-run", default=None, help="a trained --rot6d run for the GS-vs-SVD print")
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    root, keep, quat_ref, k = dataset_root(cfg), run_keep_ranges(cfg, out), run_quat_ref(cfg, out), cfg["chunk"]
    train_eps = data.get_split_episodes("train", root)[:args.train_episodes]
    val_eps = data.get_split_episodes("val", root)[:args.episodes]
    sq, vq, nq = setup(root, quat_ref, keep, k, train_eps, val_eps, rot6d=False)
    s6, v6, n6 = setup(root, quat_ref, keep, k, train_eps, val_eps, rot6d=True)
    if not np.array_equal(vq["pair_index"], v6["pair_index"]):
        raise SystemExit("the two representations give different pairs")
    t = v6["pair_index"]
    print(f"{len(t)} val pairs (episodes {val_eps}), stats from train episodes 0..{len(train_eps) - 1}")

    ok = True
    def report(name, value, tol):
        nonlocal ok
        passed = bool(value <= tol)
        ok &= passed
        print(f"  {'ok  ' if passed else 'FAIL'} {name}: max {value:.3e} (tolerance {tol:g})")

    # 1. stand-still, quaternion vs 6D
    ss_q = chunk_baseline_metrics(vq, sq, root, rot6d=False)["standstill"]
    ss_6 = chunk_baseline_metrics(v6, s6, root, rot6d=True)["standstill"]
    mm = [k_ for k_ in ss_q if "_mm/" in k_]
    deg = [k_ for k_ in ss_q if "_deg/" in k_]
    if not mm or not deg or any(k_ not in ss_6 for k_ in mm + deg):
        raise SystemExit(f"missing keys: quaternion {sorted(ss_q)}, 6D {sorted(ss_6)}")
    print(f"1. stand-still: deg mean {ss_q['chunk/kuka_pose.ori_deg/mean']:.4f} (quaternion) vs "
          f"{ss_6['chunk/kuka_pose.ori_deg/mean']:.4f} (6D)")
    report("stand-still mm, quaternion vs 6D", max(abs(ss_q[x] - ss_6[x]) for x in mm), TOL_MM)
    report("stand-still deg, quaternion vs 6D", max(abs(ss_q[x] - ss_6[x]) for x in deg), TOL_DEG)

    # 2. perfect predictor
    true = data.chunk_targets(v6, t)
    anchor_n = data.chunk_anchors(v6, t)[0]
    perfect = metrics.chunk_metrics(true, true, anchor_n, s6, n6)
    report("perfect 6D predictor, mm", max(perfect[x] for x in mm), TOL_MM)
    report("perfect 6D predictor, deg", max(perfect[x] for x in deg), TOL_DEG)

    # 3. known rotation: R_pred = R_true @ Rx(1 deg) -> angle 1 deg
    scale = data.chunk_scale_per_dim(s6)
    anchor_raw = data.unnormalise(anchor_n, s6, "action").astype(np.float64)[:, None, :]
    d = data.rot6d_starts(n6)[0]
    true_raw = anchor_raw + true * scale
    R_pred = rotation.gram_schmidt_6d(true_raw[..., d:d + 6]) @ rot_x(1.0)
    pred_raw = true_raw.copy()
    pred_raw[..., d:d + 6] = rotation.matrix_to_6d(R_pred)
    turned = metrics.chunk_metrics((pred_raw - anchor_raw) / scale, true, anchor_n, s6, n6)
    report("1 deg about the tool's x axis, |deg - 1|", max(abs(turned[x] - 1.0) for x in deg), TOL_DEG)

    # 4. the physical ratio of stand-still to itself
    ratio = metrics.standstill_ratio_physical(ss_6, ss_6)
    expected = {x.replace("chunk/", "ratio_standstill/", 1) for x in mm + deg}
    if set(ratio) != expected:
        ok = False
        print(f"  FAIL ratio keys: {sorted(set(ratio) ^ expected)}")
    report("standstill_ratio_physical(stand-still, stand-still), |ratio - 1|",
           max(abs(v - 1) for v in ratio.values()), 1e-12)

    if args.pred_run:
        gs_vs_svd(args.pred_run)
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
