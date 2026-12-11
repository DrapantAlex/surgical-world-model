"""Phase B3a (fine-tuned encoder): check the per-group learning rate and what trains.

For a run with a trainable Keras Applications backbone (no --freeze-encoder), rebuilt from its
config.json / norm_stats.json, on the first --max-episodes train episodes (nothing is saved to
the run):

  model A = the run's optimizer (--backbone-lr-ratio R: two Adams, backbone at R x lr)
  model B = the same weights with one Adam(lr) for every variable (ratio 1.0)
Both take the same --steps training batches (the run's augmentation, fixed in memory),
deterministic ops on, one train_on_batch at a time. The variables fall into four groups:
  backbone   the backbone's trainable variables (conv kernels and biases)
  actor      the other trainable variables with a gradient path from action_output
  WM only    trainable variables with no gradient path from action_output (state head,
             image decoder, ...)
  frozen     non-trainable variables (BatchNorm gamma / beta / moving mean / variance)

  1. Step 1: no gradient passes the zero-initialised R1-C change layer, so the backbone moves
     by exactly 0 in A and B (reported; expected).
  2. Learning rate (step 2: A and B are still identical, both backbones still at ImageNet,
     so their gradients and Adam moments are the same and only the learning rate differs):
     backbone update A = R x update B for every weight, up to float32 storage: a stored
     update is w_new - w_old, exact only to one rounding step of w_new (np.spacing), and Adam
     computes the update itself in float32 (a few roundings), so the test is
     |dA - R dB| <= ulp(wA_new) + R ulp(wB_new) + ADAM_ROUND |dA|. (A plain ratio dA / dB fails
     on the smallest updates: below one ulp they read as 0 or 2 ulps. Without the Adam term,
     weights that start at 0, such as the conv biases, fail: there w_new is the update itself,
     so its ulp is far below Adam's rounding.) The ratio of the largest
     updates is also printed (its median must be R; its spread, ~1e-3 here, is the storage
     rounding of the large weights those updates sit on); actor update A = B bit for bit.
  3. WM branch (loss weights 0 -> zero gradient -> Adam update 0): every WM-only variable
     bit-identical after all steps; every backbone and actor variable changed by the last step;
     every non-trainable variable bit-identical.

  python -m scripts.analysis.check_fine_tune --run <run> [--max-episodes 2] [--steps 3]
Exit code 1 if any check fails.
"""
import argparse
import json
import sys

import numpy as np

from models import data
from models.encoders import APPLICATIONS
from models.pipeline import make_dataset
from models.run_config import (OUTPUTS, build_model, dataset_root, loss_weights,
                               run_backbone_lr_ratio, run_history, run_history_steps,
                               run_keep_ranges, run_quat_ref, run_rot6d)

REL_TOL = 1e-6   # the median ratio of the largest updates (float32 rounding of R x lr)
ADAM_ROUND = 8 * np.finfo(np.float32).eps   # Adam's own float32 operations, relative to the update


def main():
    import keras
    import tensorflow as tf
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--max-episodes", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    if cfg["encoder"] not in APPLICATIONS or cfg["freeze_encoder"]:
        raise SystemExit(f"{args.run}: not a fine-tuned Keras Applications run")
    ratio = run_backbone_lr_ratio(cfg)
    stats = data.load_norm_stats(out / "norm_stats.json")
    root = dataset_root(cfg)
    keras.utils.set_random_seed(cfg.get("seed", 0))
    tf.config.experimental.enable_op_determinism()   # A and B must see identical gradients

    tr = data.load_split("train", root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                         episodes=data.get_split_episodes("train", root)[:args.max_episodes],
                         chunk=cfg.get("chunk"), keep_ranges=run_keep_ranges(cfg, out),
                         history=run_history(cfg), absolute=bool(cfg.get("absolute")),
                         rot6d=run_rot6d(cfg), history_steps=run_history_steps(cfg))
    ds = make_dataset(tr, cfg["batch_size"], shuffle=True, seed=cfg.get("seed", 0),
                      augment=cfg.get("augment", False))
    batches = [b for _, b in zip(range(args.steps), ds)]

    a = build_model(cfg, stats)                               # the run's optimizer
    b = build_model({**cfg, "backbone_lr_ratio": 1.0}, stats)   # one Adam
    b.set_weights(a.get_weights())
    print(f"{args.run}: backbone_lr_ratio {ratio:g}; optimizer A {type(a.optimizer).__name__}, "
          f"B {type(b.optimizer).__name__}; lr {cfg['lr']:g}; loss weights {loss_weights(cfg)}")

    # groups, by variable position (A and B have the same variable order)
    x0, _ = batches[0]
    with tf.GradientTape() as tape:
        act = dict(zip(a.output_names, a(x0, training=True)))["action_output"]
    grads = tape.gradient(act, a.trainable_variables)
    bb_ids = {id(v) for v in a.get_layer(cfg["encoder"]).trainable_variables}
    group = ["backbone" if id(v) in bb_ids else "WM only" if g is None else "actor"
             for v, g in zip(a.trainable_variables, grads)]
    counts = {k: (group.count(k), sum(int(np.prod(v.shape)) for v, g in
                                      zip(a.trainable_variables, group) if g == k))
              for k in ("backbone", "actor", "WM only")}
    print("trainable variables / parameters: " + ", ".join(f"{k} {n} / {p:,}" for k, (n, p) in counts.items())
          + f"; non-trainable {len(a.non_trainable_variables)} / "
            f"{sum(int(np.prod(v.shape)) for v in a.non_trainable_variables):,}")

    start_t = [v.numpy().copy() for v in a.trainable_variables]
    start_n = [v.numpy().copy() for v in a.non_trainable_variables]
    ok = True
    for step, (x, y) in enumerate(batches, 1):
        before_a = [v.numpy().copy() for v in a.trainable_variables]
        before_b = [v.numpy().copy() for v in b.trainable_variables]
        a.train_on_batch(x, y)
        b.train_on_batch(x, y)
        after_a = [v.numpy() for v in a.trainable_variables]
        after_b = [v.numpy() for v in b.trainable_variables]
        da = [np.abs(n - w) for n, w in zip(after_a, before_a)]
        db = [np.abs(n - w) for n, w in zip(after_b, before_b)]
        cat = lambda d, k: np.concatenate([x.ravel() for x, g in zip(d, group) if g == k])
        print(f"\nstep {step}: max |update|  " + ", ".join(
            f"{k} A {cat(da, k).max():.3e} B {cat(db, k).max():.3e}" for k in ("backbone", "actor", "WM only")))
        if step == 1:
            zero = cat(da, "backbone").max() == 0 and cat(db, "backbone").max() == 0
            ok &= zero
            print(f"  1. backbone update exactly 0 in A and B (zero-initialised R1-C change "
                  f"layer): {zero}  {'OK' if zero else 'FAIL'}")
        if step == 2:
            ua, ub = cat(da, "backbone"), cat(db, "backbone")
            ulp_a = np.abs(np.spacing(cat(after_a, "backbone")))
            ulp_b = np.abs(np.spacing(cat(after_b, "backbone")))
            err = np.abs(ua - ratio * ub) - (ulp_a + ratio * ulp_b + ADAM_ROUND * ua)
            top = ub >= np.quantile(ub, 0.99)   # the largest 1 % of updates: far above one ulp
            r = ua[top] / ub[top]
            lr_ok = bool(np.all(err <= 0)) and abs(np.median(r) / ratio - 1) <= REL_TOL
            actor_same = all(np.array_equal(x, z) for x, z, g in zip(da, db, group) if g == "actor")
            ok &= lr_ok and actor_same
            print(f"  2. backbone |dA - {ratio:g} dB| <= ulp(wA) + {ratio:g} ulp(wB) + Adam rounding on "
                  f"{int(np.sum(err <= 0)):,} of {err.size:,} weights; ratio dA / dB on the largest "
                  f"1 % ({top.sum():,}): min {r.min():.7f}, median {np.median(r):.7f}, max "
                  f"{r.max():.7f} (expected {ratio:g})  {'OK' if lr_ok else 'FAIL'}\n"
                  f"     max |update| A / B: {ua.max() / ub.max():.7f}; actor update A = B bit "
                  f"for bit: {actor_same}  {'OK' if actor_same else 'FAIL'}")

    end_t = [v.numpy() for v in a.trainable_variables]
    wm_same = [np.array_equal(s, e) for s, e, g in zip(start_t, end_t, group) if g == "WM only"]
    moved = [not np.array_equal(s, e) for s, e, g in zip(start_t, end_t, group) if g != "WM only"]
    frozen_same = [np.array_equal(s, v.numpy()) for s, v in zip(start_n, a.non_trainable_variables)]
    wm_ok = all(wm_same) and all(moved) and all(frozen_same)
    ok &= wm_ok
    print(f"\n3. after {args.steps} steps (model A): WM-only variables bit-identical "
          f"{sum(wm_same)} of {len(wm_same)}; backbone + actor variables changed {sum(moved)} of "
          f"{len(moved)}; non-trainable (BatchNorm) bit-identical {sum(frozen_same)} of "
          f"{len(frozen_same)}  {'OK' if wm_ok else 'FAIL'}")
    print(f"\n{'ALL OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
