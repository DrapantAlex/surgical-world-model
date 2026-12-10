"""Phase A4 (separate position/orientation paths): check --split-paths and the per-group loss
metrics, with the K4 run's own statistics, F, groups and real val inputs (nothing is trained).

  1. K4 re-evaluated with the new code (flags off) = its saved val_metrics.json (exact on GPU).
  2. The untrained split model = a_n(t-1) exactly, output (k, D) = (16, 9).
  3. Dim order: a bias of 1 in path g's change layer moves exactly group g's dims (the others
     stay a_n(t-1) bit for bit), so the paths are joined in the original dim order.
  4. Independence (random weights everywhere): noise on every weight of the orientation path
     leaves the position outputs bit-identical (and changes the orientation), and vice versa.
  5. Parameter counts: K4 (shared, H = 256), split (2 x H = 256), wide (shared, H = WIDE_H).
  6. The per-group loss metrics: sum_g (d_g / D) * L_g = the action loss (offset_loss over
     all D dims), on the val pairs, with the run's loss (L1).

  python -m scripts.analysis.check_split_paths [--run <K4 run>]
Exit code 1 if any check fails.
"""
import argparse
import json
import sys

import numpy as np

from models import data
from models.run_config import LOSSES, OUTPUTS
from scripts.analysis.check_history_steps import n1_setup, reevaluate

K4 = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-rot6d-gminmax-histk4-seed0"
WIDE_H = 352    # the shared model's width closest to the split model's parameter count
SEED = 0


def main():
    import keras
    from models.state_only import build_state_only_actor, offset_group_loss, offset_loss
    from scripts.train_state_only import xy
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=K4)
    args = p.parse_args()
    ok = True

    print(f"1. {args.run} re-evaluated (flags off) vs its saved val_metrics.json")
    ok &= reevaluate(args.run)

    out, cfg, stats, kw, keep_ranges = n1_setup(args.run)
    kw = {k: v for k, v in kw.items() if k != "history"}
    val = data.load_split("val", keep_ranges=keep_ranges, history=True,
                          history_steps=cfg["history_steps"], **kw)
    state_dim, action_dim = data.feature_dims(kw["root"], kw["rot6d"])
    F, groups, k = val["chunk_factor"], stats["action_chunk"]["groups"], cfg["chunk"]
    x = xy(val, "skip-offset")[0]
    anchor = data.chunk_anchors(val, val["pair_index"])[0]
    hist = x["history_input"].shape[1]
    build = lambda H, split: build_state_only_actor(
        state_dim, action_dim, H, action_chunk=k, history_dim=hist, absolute="skip-offset",
        chunk_factor=F, split_groups=groups if split else None)
    predict = lambda m: m.predict(x, batch_size=4096, verbose=0)

    # 2. untrained = stand-still exactly, shape (k, D)
    model = build(cfg["hidden"], True)
    y0 = predict(model)
    same0 = y0.shape[1:] == (k, action_dim) and np.array_equal(y0, np.repeat(anchor[:, None], k, 1))
    ok &= same0
    print(f"\n2. untrained split model: output {y0.shape}, = a_n(t-1) exactly: {same0}")

    # 3. dim order: path g's bias moves exactly its group's dims
    print("\n3. dim order (bias 1 in one path's change layer)")
    for g, dims in enumerate(groups):
        m = build(cfg["hidden"], True)
        layer = m.get_layer(f"path{g}_change")
        layer.set_weights([layer.get_weights()[0], np.ones_like(layer.get_weights()[1])])
        moved = np.flatnonzero((predict(m) != y0).any(axis=(0, 1)))
        good = moved.tolist() == list(dims)
        ok &= good
        print(f"  path {g} (group {dims}): dims that moved {moved.tolist()}  {'OK' if good else 'FAIL'}")

    # 4. independence, with random weights everywhere
    print("\n4. independence (random weights; noise on one path's weights)")
    rng = np.random.default_rng(SEED)
    m = build(cfg["hidden"], True)
    for layer in m.layers:
        if layer.weights:
            layer.set_weights([0.05 * rng.standard_normal(w.shape).astype(np.float32)
                               for w in layer.get_weights()])
    y_r = predict(m)
    for g, dims in enumerate(groups):
        saved = {n: m.get_layer(n).get_weights() for n in (f"path{g}_hidden", f"path{g}_change")}
        for n, ws in saved.items():
            m.get_layer(n).set_weights([w + 0.05 * rng.standard_normal(w.shape).astype(np.float32)
                                        for w in ws])
        y_p = predict(m)
        others = [i for i in range(action_dim) if i not in dims]
        untouched = np.array_equal(y_p[..., others], y_r[..., others])
        changed = not np.array_equal(y_p[..., dims], y_r[..., dims])
        ok &= untouched and changed
        print(f"  noise on path {g} (group {dims}): other dims bit-identical {untouched}, "
              f"own dims changed {changed}  {'OK' if untouched and changed else 'FAIL'}")
        for n, ws in saved.items():
            m.get_layer(n).set_weights(ws)
    y_back = predict(m)
    ok &= np.array_equal(y_back, y_r)

    # 5. parameter counts
    n_k4, n_split, n_wide = (build(256, False).count_params(), build(256, True).count_params(),
                             build(WIDE_H, False).count_params())
    n_lo, n_hi = build(WIDE_H - 1, False).count_params(), build(WIDE_H + 1, False).count_params()
    print(f"\n5. parameters ({state_dim} + {action_dim} + {hist} = {state_dim + action_dim + hist} "
          f"inputs): K4 {n_k4:,} (saved {cfg['params_total']:,}); split {n_split:,}; wide H = "
          f"{WIDE_H} {n_wide:,} ({n_wide - n_split:+,}; H = {WIDE_H - 1}: {n_lo - n_split:+,}, "
          f"H = {WIDE_H + 1}: {n_hi - n_split:+,})")
    ok &= n_k4 == cfg["params_total"] and abs(n_wide - n_split) <= min(abs(n_lo - n_split),
                                                                       abs(n_hi - n_split))

    # 6. group metrics: weighted sum = the action loss (random-weight model, real val pairs)
    base = LOSSES[cfg["loss"]][1]
    y_true = data.chunk_absolute_targets(val, val["pair_index"])
    full = float(np.mean(offset_loss(F, base)(y_true, y_r)))
    parts = [float(np.mean(offset_group_loss(F, d, base)(y_true, y_r))) for d in groups]
    mix = sum(len(d) / action_dim * v for d, v in zip(groups, parts))
    rel = abs(mix - full) / full
    good = rel < 1e-5
    ok &= good
    print(f"\n6. {cfg['loss']} per group {[round(v, 5) for v in parts]}; weighted sum {mix:.7f} vs "
          f"full {full:.7f} (rel diff {rel:.1e})  {'OK' if good else 'FAIL'}")
    print(f"\n{'ALL OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
