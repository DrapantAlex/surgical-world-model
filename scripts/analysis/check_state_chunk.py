"""Phase C2: checks of the future-state heads (--state-chunk) on a run (a smoke run is enough).
Nothing trains and nothing is written to the run. Exit 1 on any failure.

  1. scale    stats["state_chunk"]["scale"] = an independent recomputation from the train
              split's kept state tables (a loop per horizon instead of one fancy index), and
              which (step, group) cells took the floor (floor_c x mean > median).
  2. targets  data.state_chunk_targets = a hand loop (row t+i, or the episode's last row past
              its end) on 500 random val pairs AND on rows right before each episode's end
              (where the clamp acts); no target row from another episode.
  3. untrained  a freshly built model: every future head = s_n(t) repeated, exactly.
  4. independent  the run's best weights; noise on one group's head layers leaves every other
              group's future output, the actor and the WM image output bit-identical.
  5. loss     the compiled loss of each future head on one val batch = mean |(ŝ - s) * F_s|
              (metrics.state_chunk_metrics' model_l1), to float32 rounding.

    python -m scripts.analysis.check_state_chunk --run <run>
"""
import argparse
import json
import sys

import numpy as np
from tensorflow import keras

from models import data, metrics
from models.run_config import (OUTPUTS, build_model, dataset_root, run_history_steps,
                               run_keep_ranges, run_quat_ref, run_rot6d, run_state_chunk)


def scale_by_hand(root, keep_ranges, quat_ref, k, floor_c, groups):
    eps, _ = data.drop_missing_videos("train", data.get_split_episodes("train", root), root=root,
                                      verbose=False)
    per_step = [[] for _ in range(k)]
    for ep in eps:
        s = data.load_kept_table(ep, root, quat_ref, keep_ranges)[0].astype(np.float64)
        n_t = len(s) - k                     # t = 0 .. T-1-k
        if n_t < 1:
            continue
        for i in range(1, k + 1):
            d = s[i:i + n_t] - s[:n_t]
            per_step[i - 1].append(np.stack([np.sqrt((d[:, g] ** 2).sum(1)) for g in groups], 1))
    out = np.zeros((k, len(groups)))
    floor = np.zeros((k, len(groups)), bool)
    for i in range(k):
        x = np.concatenate(per_step[i])
        med, mean = np.median(x, 0), x.mean(0)
        out[i] = np.maximum(med, floor_c * mean)
        floor[i] = floor_c * mean > med
    return out, floor


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    k = run_state_chunk(cfg)
    if not k:
        raise SystemExit(f"{args.run}: not a --state-chunk run")
    stats, root = data.load_norm_stats(out / "norm_stats.json"), dataset_root(cfg)
    keep, quat_ref = run_keep_ranges(cfg, out), run_quat_ref(cfg, out)
    sc, ok = stats["state_chunk"], True

    # 1. scale
    hand, floor = scale_by_hand(root, keep, quat_ref, k, sc["floor_c"], sc["groups"])
    diff = float(np.max(np.abs(hand - np.asarray(sc["scale"])) / hand))
    print(f"1. scale: max relative difference from the hand recomputation {diff:.2e}"
          f" -> {'OK' if diff < 1e-12 else 'FAIL'}")
    ok &= diff < 1e-12
    for g, name in enumerate(sc["names"]):
        steps = [i + 1 for i in range(k) if floor[i, g]]
        print(f"   {name}: floor (0.25 x mean) at steps {steps or 'none'}; scale step 1 "
              f"{sc['scale'][0][g]:.3g}, step {k} {sc['scale'][k - 1][g]:.3g} (raw)")

    # 2. targets
    val = data.load_split("val", root=root, stats=stats, quat_ref=quat_ref,
                          episodes=None if cfg.get("max_episodes") is None
                          else data.get_split_episodes("val", root)[:cfg["max_episodes"]],
                          chunk=cfg["chunk"], keep_ranges=keep, history=cfg.get("history", False),
                          absolute=True, rot6d=run_rot6d(cfg), history_steps=run_history_steps(cfg),
                          state_chunk=True)
    ep, N = val["episode_index"], len(val["episode_index"])
    rng = np.random.default_rng(0)
    pairs = rng.choice(val["pair_index"], min(500, len(val["pair_index"])), replace=False)
    ends = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])          # last row of each episode
    near_end = np.concatenate([np.arange(max(e - k - 2, 0), e + 1) for e in ends])
    t = np.concatenate([pairs, near_end])
    got = data.state_chunk_targets(val, t)
    want = np.empty_like(got)
    bad_episode = 0
    for n, tt in enumerate(t):
        last = tt
        while last + 1 < N and ep[last + 1] == ep[tt]:
            last += 1
        for i in range(1, k + 1):
            row = tt + i if tt + i <= last else last
            bad_episode += int(ep[row] != ep[tt])
            want[n, i - 1] = val["states"][row]
    same = np.array_equal(got, want)
    print(f"2. targets: {len(pairs)} random val pairs + {len(near_end)} rows near episode ends: "
          f"{'identical' if same else 'DIFFERENT'} to the hand loop; rows from another episode: "
          f"{bad_episode} -> {'OK' if same and not bad_episode else 'FAIL'}")
    ok &= same and not bad_episode

    # 3. untrained
    keras.utils.set_random_seed(cfg["seed"])
    model = build_model(cfg, stats)
    x, y = data.get_pairs(val, val["pair_index"][:64])
    o = dict(zip(model.output_names, model(x, training=False)))
    exact = all(np.array_equal(o[n].numpy(), np.broadcast_to(x["state_input"][:, None, d], o[n].shape))
                for n, d in val["state_chunk_outputs"])
    print(f"3. untrained: every future head = s_n(t) exactly -> {'OK' if exact else 'FAIL'}")
    ok &= exact

    # 4. independent
    model.load_weights(str(out / "best.weights.h5"))
    base = {n: v.numpy() for n, v in zip(model.output_names, model(x, training=False))}
    for name, _ in val["state_chunk_outputs"]:
        layers = [model.get_layer(f"{name}_hidden"), model.get_layer(f"{name}_change")]
        saved = [l.get_weights() for l in layers]
        for l in layers:
            l.set_weights([w + rng.normal(0, 0.05, w.shape).astype(w.dtype) for w in l.get_weights()])
        now = {n: v.numpy() for n, v in zip(model.output_names, model(x, training=False))}
        moved = not np.array_equal(now[name], base[name])
        others = [n for n in base if n != name]
        untouched = all(np.array_equal(now[n], base[n]) for n in others)
        print(f"4. noise on {name}'s head: its output moved {moved}; {', '.join(others)} "
              f"bit-identical {untouched} -> {'OK' if moved and untouched else 'FAIL'}")
        ok &= moved and untouched
        for l, w in zip(layers, saved):
            l.set_weights(w)

    # 5. loss
    sub = {**val, "pair_index": val["pair_index"][:64]}
    m = metrics.state_chunk_metrics({n: base[n] for n, _ in val["state_chunk_outputs"]}, sub, stats,
                                    data.prev_in_window(sub, keep))
    for name, _ in val["state_chunk_outputs"]:
        compiled = float(np.mean(model.loss[name](y[name], base[name])))   # Keras: the mean
        mine = m[f"state_chunk/{name[len('future_'):]}/mean/model_l1"]
        rel = abs(compiled - mine) / max(mine, 1e-12)
        print(f"5. loss {name}: compiled {compiled:.6f}, metrics {mine:.6f} (rel {rel:.1e})"
              f" -> {'OK' if rel < 1e-5 else 'FAIL'}")
        ok &= rel < 1e-5
    print("ALL OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
