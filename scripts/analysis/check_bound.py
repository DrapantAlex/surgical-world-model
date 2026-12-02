"""Phase A3: checks of the bounded head (models/state_only.Bound, --bound c), exit 1 on failure.

The state-only R1-C actor with and without the bound, with the SAME weights (A1's shapes and
option-C factor F, from the A1 run's norm_stats.json), on random inputs:
  1. untrained (zero head): the bounded actor = a_n(t-1) exactly (stand-still);
  2. linear region: head weights scaled so |z| <= 1 (c = 20): the bounded change = the unbounded
     one within the tanh expansion, |c tanh(z/c) - z| <= |z|^3 / (3 c^2), and the measured
     relative difference is printed;
  3. any weights: head weights scaled up so |z| reaches >> c: every bounded change |Δ| <= c
     (tanh rounds to 1 in float32; + 1e-4 relative for the round trip through ÷F, +a, -a, xF),
     while the unbounded change exceeds c (so the bound is really active in this test).
The change is read in option-C units: (â - a(t-1)) * F. CPU, no data beyond the stats.

  python -m scripts.analysis.check_bound [--run <A1 run>] [--bound 20]
"""
import argparse
import json
import sys

import numpy as np

from models import data
from models.run_config import OUTPUTS
from models.state_only import build_state_only_actor

RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-rot6d-seed0"   # A1
N = 2048


def change(model, x, F):
    """The model's predicted change in option-C units, (N, k, D), float64."""
    pred = model.predict(x, batch_size=N, verbose=0).astype(np.float64)
    return (pred - x["anchor_input"][:, None].astype(np.float64)) * F


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose shapes, chunk and F are used")
    p.add_argument("--bound", type=float, default=20.0)
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    stats = data.load_norm_stats(out / "norm_stats.json")
    F = data.chunk_factor(stats)
    k, (state_dim, action_dim) = cfg["chunk"], (cfg["state_dim"], cfg["action_dim"])
    hist = state_dim + action_dim if cfg.get("history") else 0
    kw = dict(action_chunk=k, history_dim=hist, absolute="skip-offset", chunk_factor=F)
    free = build_state_only_actor(state_dim, action_dim, **kw)
    bounded = build_state_only_actor(state_dim, action_dim, **kw, bound=args.bound)
    rng = np.random.default_rng(0)
    x = {"state_input": rng.normal(size=(N, state_dim)).astype(np.float32),
         "anchor_input": rng.normal(size=(N, action_dim)).astype(np.float32)}
    if hist:
        x["history_input"] = rng.normal(size=(N, hist)).astype(np.float32)
    c = args.bound
    ok = True
    def report(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"  {'ok  ' if passed else 'FAIL'} {name}: {detail}")

    # 1. untrained
    pred0 = bounded.predict(x, batch_size=N, verbose=0)
    report("untrained bounded actor = a_n(t-1)",
           np.array_equal(pred0, np.broadcast_to(x["anchor_input"][:, None], pred0.shape)), "exact")

    # random weights for every layer, the same in both models (only the head is scaled below)
    weights = [rng.normal(scale=0.05, size=w.shape).astype(np.float32) for w in free.get_weights()]
    head = [i for i, w in enumerate(free.weights) if "action_chunk" in w.path]
    for name, target in (("linear region", 1.0), ("any weights", 20 * c)):
        w = [a.copy() for a in weights]
        free.set_weights(w)
        z = change(free, x, F)                                  # unbounded change = z
        for i in head:
            w[i] *= target / np.abs(z).max()                    # scale the head: max |z| = target
        free.set_weights(w)
        bounded.set_weights(w)
        z, b = change(free, x, F), change(bounded, x, F)
        if name == "linear region":
            excess = np.abs(b - z) - np.abs(z) ** 3 / (3 * c ** 2)
            report("linear region: |c tanh(z/c) - z| <= |z|^3 / (3 c^2) (+ float32 slack 1e-3)",
                   excess.max() <= 1e-3,
                   f"max |z| {np.abs(z).max():.2f}, max |Δ - z| {np.abs(b - z).max():.2e}, "
                   f"relative {np.abs(b - z).max() / np.abs(z).max():.2e}")
        else:
            report(f"any weights: |Δ| <= c = {c:g}", np.abs(b).max() <= c * (1 + 1e-4),
                   f"max |Δ| {np.abs(b).max():.4f}, while max |z| (unbounded) = {np.abs(z).max():.1f}")
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
