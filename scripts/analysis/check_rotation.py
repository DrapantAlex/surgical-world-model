"""Phase A1, step 1: numerical checks of models/rotation.py (exit 1 if one fails).

On the kept action rows of the first N train episodes (file signs, i.e. not canonicalised):
  1. round trip q -> 6D -> Gram-Schmidt -> q: angle to the original < TOL_DEG, and
     GS(6D(R)) == R to 1e-12;
  2. rotation_angle_deg(R(q(t-1)), R(q(t))) == metrics.quaternion_angle_deg (consecutive
     frames) within TOL_DEG;
  3. 6D(q) == 6D(-q) exactly (no double cover);
on random inputs (fixed seed):
  4. Gram-Schmidt of noisy and of fully random 6D: R^T R = I (1e-12), det R = +1 (1e-12).
Reads the action tables only (no frames, no TF).

  python -m scripts.analysis.check_rotation [--run <run>] [--episodes 5]
"""
import argparse
import json
import sys

import numpy as np

from models import data, rotation
from models.metrics import quaternion_angle_deg
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges

RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-seed0"
TOL_DEG = 1e-4
TOL = 1e-12


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose keep ranges and dataset are used")
    p.add_argument("--episodes", type=int, default=5, help="first N train episodes")
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    root, keep = dataset_root(cfg), run_keep_ranges(cfg, out)
    q0 = data.quaternion_starts(data.feature_names(root)[1])[0]

    eps = data.get_split_episodes("train", root)[:args.episodes]
    per_ep = [data.load_kept_table(ep, root, None, keep)[1][:, q0:q0 + 4] for ep in eps]
    q = np.concatenate(per_ep).astype(np.float64)
    print(f"{len(q)} kept action rows from train episodes {eps}")

    ok = True
    def report(name, value, tol):
        nonlocal ok
        passed = bool(value <= tol)
        ok &= passed
        print(f"  {'ok  ' if passed else 'FAIL'} {name}: max {value:.3e} (tolerance {tol:g})")

    # 1. round trip
    R = rotation.quat_to_matrix(q)
    R_gs = rotation.gram_schmidt_6d(rotation.matrix_to_6d(R))
    report("GS(6D(R)) == R", np.abs(R_gs - R).max(), TOL)
    q_rt = rotation.matrix_to_quat(R_gs)
    report("round trip q -> 6D -> GS -> q, angle (deg)", quaternion_angle_deg(q_rt, q).max(), TOL_DEG)
    # the data use (almost) only Shepperd's |x|-largest branch: random q exercise all four
    q_rand = np.random.default_rng(1).normal(size=(10_000, 4))
    branches = np.bincount(np.argmax(np.abs(q_rand), -1), minlength=4)
    q_rand_rt = rotation.matrix_to_quat(rotation.gram_schmidt_6d(rotation.quat_to_6d(q_rand)))
    report(f"round trip, random q (largest |x|,|y|,|z|,|w|: {branches.tolist()}), angle (deg)",
           quaternion_angle_deg(q_rand_rt, q_rand).max(), TOL_DEG)

    # 2. the new angle vs the existing quaternion angle, on consecutive frames of each episode
    diffs = []
    for qe in per_ep:
        qe = qe.astype(np.float64)
        Re = rotation.quat_to_matrix(qe)
        diffs.append(np.abs(rotation.rotation_angle_deg(Re[:-1], Re[1:])
                            - quaternion_angle_deg(qe[1:], qe[:-1])))
    report("rotation_angle_deg == quaternion_angle_deg (deg)", np.concatenate(diffs).max(), TOL_DEG)

    # 3. no double cover
    report("6D(q) == 6D(-q)", np.abs(rotation.quat_to_6d(q) - rotation.quat_to_6d(-q)).max(), 0.0)

    # 4. Gram-Schmidt always gives a rotation
    rng = np.random.default_rng(0)
    for name, r6 in [("noisy 6D (sigma 0.1)", rotation.matrix_to_6d(R) + rng.normal(0, 0.1, (len(R), 6))),
                     ("random 6D", rng.normal(size=(10_000, 6)))]:
        G = rotation.gram_schmidt_6d(r6)
        report(f"{name}: |R^T R - I|", np.abs(np.swapaxes(G, -1, -2) @ G - np.eye(3)).max(), TOL)
        report(f"{name}: |det R - 1|", np.abs(np.linalg.det(G) - 1).max(), TOL)

    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
