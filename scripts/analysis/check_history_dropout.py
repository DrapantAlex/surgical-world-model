"""C1-drop: checks of --history-dropout p (HistoryDropout on the actor's copy of the history).

For a train.py run with the history input (its config and norm stats; the first MAX_EPISODES val
episodes, no training), two models are built from the run's config: one with p = 0 (the graph
without the layer) and one with p (the run's own p, or --rate when the run has none, e.g. C1):

  1. initial weights bit-identical (same seed), and the same parameter counts (total, trainable,
     non-trainable, number of weight variables): the layer has no weights, and its
     SeedGenerator state is not a model weight;
  2. the run's best.weights.h5 loads into BOTH models; with them, training=False outputs are
     bit-identical (evaluation never drops);
  3. training=True: every row of the layer's output is either exactly its input or exactly 0;
     the share of zeroed rows over N_BATCHES batches is p within 4 binomial sigmas; masks differ
     between batches; a rebuild with the same seed draws the same masks;
  4. the WM is untouched: next_state / next_image (and future-state) outputs with training=True
     bit-identical between the two models (same weights); the actor output differs on some rows;
  5. the untrained model with p: action_output = a_n(t-1) exactly, also with training=True.
Exit 1 on any failure.

  python -m scripts.analysis.check_history_dropout --run <run> [--rate 0.3]
"""
import argparse
import json
import sys

import numpy as np

from models import data
from models.run_config import (OUTPUTS, build_model, dataset_root, run_history_dropout,
                               run_history_steps, run_keep_ranges, run_quat_ref, run_rot6d)

MAX_EPISODES, BATCH, N_BATCHES = 2, 64, 50


def build(cfg, stats, p):
    import keras
    keras.utils.set_random_seed(cfg.get("seed", 0))   # as train.py, before building
    return build_model({**cfg, "history_dropout": p}, stats)


def counts(m):
    return {"total": m.count_params(),
            "trainable": int(sum(np.prod(v.shape) for v in m.trainable_weights)),
            "non_trainable": int(sum(np.prod(v.shape) for v in m.non_trainable_weights)),
            "variables": len(m.weights)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--rate", type=float, default=0.3, help="p when the run has none")
    args = ap.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    if not cfg.get("history"):
        raise SystemExit(f"{args.run}: no history input")
    stats = data.load_norm_stats(out / "norm_stats.json")
    p = run_history_dropout(cfg) or args.rate
    root = dataset_root(cfg)
    val = data.load_split("val", root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                          episodes=data.get_split_episodes("val", root)[:MAX_EPISODES],
                          chunk=cfg["chunk"], keep_ranges=run_keep_ranges(cfg, out),
                          history=True, rot6d=run_rot6d(cfg),
                          history_steps=run_history_steps(cfg),
                          absolute=cfg.get("absolute") == "skip-offset")
    t = val["pair_index"]
    fails = []

    def check(ok, msg):
        print(f"  [{'OK' if ok else 'FAIL'}] {msg}")
        if not ok:
            fails.append(msg)

    print(f"{args.run}: p = {p}, {len(t)} val pairs of {MAX_EPISODES} episodes")
    # 1. initial weights and counts
    m0, md = build(cfg, stats, 0.0), build(cfg, stats, p)
    c0, cd = counts(m0), counts(md)
    print(f"  counts p=0: {c0}\n  counts p={p}: {cd}")
    check(c0 == cd, "parameter counts and number of weight variables identical")
    check(all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(m0.weights, md.weights)),
          "initial weights bit-identical")
    names = [l.name for l in md.layers if "history_dropout" in l.name]
    check(names == ["actor_history_dropout"] and not any("history_dropout" in l.name for l in m0.layers),
          f"one HistoryDropout layer, only with p > 0 ({names})")

    # 5. untrained: actor = a_n(t-1), also in training mode
    x, _ = data.get_pairs(val, t[:BATCH])
    for training in (False, True):
        a = np.asarray(md(x, training=training)[0])
        check(np.array_equal(a, np.repeat(x["anchor_input"][:, None], a.shape[1], axis=1)),
              f"untrained action_output = a_n(t-1) exactly (training={training})")

    # 2. the run's weights load into both; evaluation identical
    for m in (m0, md):
        m.load_weights(str(out / "best.weights.h5"))
    same = all(np.array_equal(np.asarray(u), np.asarray(v))
               for i in range(0, min(len(t), 4 * BATCH), BATCH)
               for u, v in zip(m0(data.get_pairs(val, t[i:i + BATCH])[0], training=False),
                               md(data.get_pairs(val, t[i:i + BATCH])[0], training=False)))
    check(same, "best.weights.h5 loads into both; training=False outputs bit-identical")

    # 3. the masks, in training mode
    import keras
    sub = keras.Model(md.inputs, md.get_layer("actor_history_dropout").output)
    rng = np.random.default_rng(0)
    batches = [np.sort(rng.choice(t, BATCH, replace=False)) for _ in range(N_BATCHES)]

    def masks(model):
        res, exact = [], True
        for b in batches:
            xb = data.get_pairs(val, b)[0]
            h, y = xb["history_input"], np.asarray(model(xb, training=True))
            kept, zero = np.all(y == h, axis=1), np.all(y == 0, axis=1)
            exact &= bool(np.all(kept | zero))
            live = np.any(h != 0, axis=1)   # rows that are 0 anyway say nothing
            res.append(np.where(live, zero, -1))
        return res, exact

    mk, exact = masks(sub)
    check(exact, "every row is exactly its input or exactly 0 (no rescale)")
    drawn = np.concatenate([m[m >= 0] for m in mk])
    share, sigma = drawn.mean(), np.sqrt(p * (1 - p) / len(drawn))
    check(abs(share - p) < 4 * sigma, f"zeroed share {share:.3f} vs p = {p} (4 sigma = {4 * sigma:.3f}, "
                                      f"{len(drawn)} rows)")
    check(len({m.tobytes() for m in mk}) > 1, "masks differ between batches")
    # two FRESH builds (md has already drawn in check 5: each training=True call takes one draw)
    fresh = [masks(keras.Model(m.inputs, m.get_layer("actor_history_dropout").output))[0]
             for m in (build(cfg, stats, p), build(cfg, stats, p))]
    check(all(np.array_equal(a, b) for a, b in zip(*fresh)), "two builds with the same seed draw the same masks")

    # 4. the WM untouched in training mode; the actor changes on some rows
    xb = data.get_pairs(val, batches[0])[0]
    o0, od = dict(zip(m0.output_names, m0(xb, training=True))), dict(zip(md.output_names, md(xb, training=True)))
    wm = [k for k in o0 if k != "action_output"]
    check(all(np.array_equal(np.asarray(o0[k]), np.asarray(od[k])) for k in wm),
          f"WM outputs bit-identical with training=True ({', '.join(wm)})")
    diff = np.any(np.asarray(o0["action_output"]) != np.asarray(od["action_output"]), axis=(1, 2))
    check(diff.any() and not diff.all(), f"action_output differs on {diff.mean():.0%} of rows (training=True)")

    print("ALL OK" if not fails else f"{len(fails)} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
