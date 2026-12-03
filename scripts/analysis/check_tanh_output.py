"""Phase A3b: checks of the tanh output (models/state_only.TanhSkip, --tanh-output), exit 1 on failure.

The state-only R1-C actor (`free`: â = a + Δ) and the A3b actor (`tanh`: â = tanh(atanh(a) + Δ)),
built with the N1 run's shapes and option-C factor F, on N1's REAL val inputs (group-minmax,
tables only), with the SAME weights in both models (so both see the same Δ):
  1. untrained (zero head): A3b = a_n(t-1) within 1e-6 on every val pair (tanh(atanh(a)) is
     exact only to float32 rounding);
  2. small change (head scaled so max |Δ| = 1e-3): â - a = (1 - a²) Δ, the edge factor, within
     1 % of the largest change (the second-order term a (1 - a²) Δ² is ~1e-6);
  3. any weights (head scaled so max |Δ| = 100): every |â| <= 1; reports how many outputs float32
     rounds to exactly ±1 (tanh of an argument beyond ~9);
  4. report: the % of actor targets a_n(t+i) outside (-1, 1) on train and val (unreachable).

  python -m scripts.analysis.check_tanh_output [--run <N1 run>]
"""
import argparse
import json
import sys

import numpy as np

from models import data
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref, run_rot6d
from models.state_only import build_state_only_actor
from scripts.train_state_only import xy

RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-rot6d-gminmax-seed0"   # N1


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="group-minmax run whose shapes, F and val pairs are used")
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    stats = data.load_norm_stats(out / "norm_stats.json")
    if stats["norm"] != "group-minmax":
        raise SystemExit(f"{args.run} is {stats['norm']}: --tanh-output needs group-minmax")
    root, rot6d = dataset_root(cfg), run_rot6d(cfg)
    splits = {s: data.load_split(s, root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                                 with_frames=False, chunk=cfg["chunk"],
                                 keep_ranges=run_keep_ranges(cfg, out),
                                 history=cfg["history"], rot6d=rot6d)
              for s in ("train", "val")}
    val = splits["val"]
    x = xy(val, "skip-offset")[0]
    a = np.broadcast_to(x["anchor_input"][:, None], (len(val["pair_index"]), cfg["chunk"],
                                                      cfg["action_dim"])).astype(np.float64)
    kw = dict(action_chunk=cfg["chunk"], absolute="skip-offset", chunk_factor=val["chunk_factor"],
              history_dim=cfg["state_dim"] + cfg["action_dim"] if cfg["history"] else 0)
    free = build_state_only_actor(cfg["state_dim"], cfg["action_dim"], **kw)
    tanh = build_state_only_actor(cfg["state_dim"], cfg["action_dim"], **kw, tanh_output=True)
    predict = lambda m: m.predict(x, batch_size=4096, verbose=0).astype(np.float64)
    ok = True
    def report(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"  {'ok  ' if passed else 'FAIL'} {name}: {detail}")

    # 1. untrained
    err0 = np.abs(predict(tanh) - a).max()
    report(f"untrained A3b = a_n(t-1) on {len(a)} val pairs", err0 <= 1e-6, f"max |â - a| {err0:.2e}")

    # the same random weights in both models; only the head is scaled below
    rng = np.random.default_rng(0)
    weights = [rng.normal(scale=0.05, size=w.shape).astype(np.float32) for w in free.get_weights()]
    head = [i for i, w in enumerate(free.weights) if "action_chunk" in w.path]
    def set_head(max_delta):
        w = [v.copy() for v in weights]
        free.set_weights(w)
        d = predict(free) - a                                   # R1-C: Δ = â - a
        for i in head:
            w[i] *= max_delta / np.abs(d).max()
        free.set_weights(w)
        tanh.set_weights(w)
        return predict(free) - a, predict(tanh)

    # 2. small change: the edge factor 1 - a²
    d, out_t = set_head(1e-3)
    lin = (1 - a ** 2) * d
    rel = np.abs((out_t - a) - lin).max() / np.abs(d).max()
    report("small Δ: â - a = (1 - a²) Δ", rel <= 1e-2,
           f"max deviation {rel:.2e} of max |Δ|; factor at max |a| {np.abs(a).max():.3f}: "
           f"{1 - np.abs(a).max() ** 2:.3f}")

    # 3. any weights: bounded
    d, out_t = set_head(100.0)
    report("any weights: |â| <= 1", np.abs(out_t).max() <= 1,
           f"max |Δ| {np.abs(d).max():.1f}, max |â| {np.abs(out_t).max():.7f}, "
           f"{100 * np.mean(np.abs(out_t) == 1):.2f} % of outputs rounded to exactly ±1 in float32")

    # 4. unreachable targets
    for s, split in splits.items():
        y = np.abs(data.chunk_absolute_targets(split, split["pair_index"]))
        print(f"  {s}: {100 * np.mean(y >= 1):.4f} % of the targets a_n(t+i) outside (-1, 1) "
              f"(max |a| {y.max():.4f}; > 0.95: {100 * np.mean(y > 0.95):.3f} %)")
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
