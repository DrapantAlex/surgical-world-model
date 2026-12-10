"""Phase A5 (longer motion history): check --history-steps K (models/data.py D3: history_lag_changes, load_split(history_steps=K)).

Uses the N1 run's own statistics, quaternion reference and keep ranges (nothing is trained):
  1. Lags, on the first --max-episodes train and val episodes, with N1's keep ranges and without
     any (without: many episode-start zeros), for K = 4 and 16:
     - every lag j equals a hand-written per-pair loop (episode found by walking the rows),
       bit for bit: Δs(t-j+1) only if s(t-j) is in t's kept window, Δa(t-j) only if a(t-j-1)
       is in t's episode, otherwise exactly 0;
     - block 0 (lag 1) equals the K = 1 array bit for bit;
     - other episodes: with every other episode's states and actions set to NaN, every lag of
       one episode's pairs is unchanged and finite (no other episode's row is ever read);
     - how many Δa lags read real frames BEFORE the keep window (allowed: same episode).
  2. --n1: N1 rebuilt from its config and best weights on the full val split (tables only),
     its val metrics recomputed with the calls of train_state_only.py section D and compared
     key by key with its saved val_metrics.json. On a GPU (as N1 was evaluated) all 72 keys
     are exactly equal (2026-12-10); on CPU they differ by up to ~1.5e-4 relative (TF32 vs
     float32: device noise, the CPU predictions are bit-identical before and after the change).
  3. The history arrays' size for the full splits at K = 1, 4, 8, 16 (from the N1 row counts).

  python -m scripts.analysis.check_history_steps [--max-episodes 2] [--n1]
Exit code 1 if any check fails.
"""
import argparse
import json
import sys

import numpy as np

from models import data, metrics
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref, run_rot6d

N1 = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-rot6d-gminmax-seed0"
KS = (4, 16)
REL_TOL = 1e-3   # N1 saved (GPU, TF32) vs recomputed: the tolerance of look_phase_a


# --- A: a run's setup (default: N1) ---
def n1_setup(run=N1):
    out = OUTPUTS / run
    cfg = json.loads((out / "config.json").read_text())
    stats = data.load_norm_stats(out / "norm_stats.json")
    kw = dict(root=dataset_root(cfg), stats=stats, quat_ref=run_quat_ref(cfg, out),
              with_frames=False, chunk=cfg["chunk"], history=True, rot6d=run_rot6d(cfg))
    return out, cfg, stats, kw, run_keep_ranges(cfg, out)


# --- B: the hand-written reference (one pair at a time) ---
def hand_lags(split, keep_ranges, K, scale):
    """(P, K * D) float32, by explicit loops: the rule written out once more."""
    s, a, ep = split["states"], split["actions"], split["episode_index"]
    D = len(scale)
    out = np.zeros((len(split["pair_index"]), K * D), np.float32)
    n_prewindow = 0
    for p, t in enumerate(split["pair_index"]):
        e0 = t
        while e0 > 0 and ep[e0 - 1] == ep[t]:   # walk back to the episode's first row
            e0 -= 1
        T = int((ep == ep[t]).sum())
        k0 = e0 + data.kept_window(int(ep[t]), T, keep_ranges)[0]   # first kept row
        for j in range(1, K + 1):
            row = np.zeros(D)
            if t - j >= k0:
                row[:s.shape[1]] = s[t - j + 1].astype(np.float64) - s[t - j]
            if t - j - 1 >= e0:
                row[s.shape[1]:] = a[t - j].astype(np.float64) - a[t - j - 1]
                n_prewindow += t - j - 1 < k0
            out[p, (j - 1) * D:j * D] = (row / scale).astype(np.float32)
    return out, n_prewindow


def check_lags(kw, keep_ranges, episodes_of, label):
    ok = True
    scale = np.asarray(kw["stats"]["history_scale"]["scale"], np.float64)
    D = len(scale)
    for split_name in ("train", "val"):
        eps = episodes_of(split_name)
        base = data.load_split(split_name, episodes=eps, keep_ranges=keep_ranges, **kw)
        t = base["pair_index"]
        for K in KS:
            sp = data.load_split(split_name, episodes=eps, keep_ranges=keep_ranges,
                                 history_steps=K, **kw)
            H = sp["history"][t]
            ref, n_pre = hand_lags(sp, keep_ranges, K, scale)
            same_hand = H.tobytes() == ref.tobytes()
            same_k1 = H[:, :D].tobytes() == base["history"][t].tobytes()
            # other episodes -> NaN: one episode's pairs must not change
            e = int(sp["episode_index"][t[len(t) // 2]])
            rows = sp["episode_index"] == e
            nan = dict(sp, states=np.where(rows[:, None], sp["states"], np.nan).astype(np.float32),
                       actions=np.where(rows[:, None], sp["actions"], np.nan).astype(np.float32),
                       pair_index=t[sp["episode_index"][t] == e])
            iso = True
            for j in range(2, K + 1):
                h_nan = data.history_lag_changes(nan, keep_ranges, j)[0]
                h_all = data.history_lag_changes(sp, keep_ranges, j)[0][sp["episode_index"][t] == e]
                iso &= bool(np.isfinite(h_nan).all() and np.array_equal(h_nan, h_all))
            # lag 1 through the general function = history_changes (the K = 1 code)
            g1 = data.history_lag_changes(sp, keep_ranges, 1)[0]
            same_g1 = np.array_equal(g1, data.history_changes(sp, keep_ranges)[0])
            zeros = sp["n_history_fallback_per_lag"]
            good = same_hand and same_k1 and iso and same_g1
            ok &= good
            print(f"  [{label}] {split_name} K={K:2d}: {len(t)} pairs, shape {H.shape}; "
                  f"= hand loop: {same_hand}; block 0 = K=1: {same_k1}; lag-1 general = "
                  f"history_changes: {same_g1}; other episodes NaN (ep {e}): unchanged & finite "
                  f"{iso}; Δa lags reading pre-window frames: {n_pre}  {'OK' if good else 'FAIL'}")
            print(f"      zeros per lag: Δs {zeros['state']}\n                     Δa {zeros['action']}")
    return ok


# --- C: re-evaluation of a state-only R1-C run (val, tables only); default N1 ---
def reevaluate(run=N1):
    """NEW (A4): any state-only skip-offset run (also --history-steps / --split-paths), used by
    check_split_paths.py too. True if every saved key is within REL_TOL (exact on GPU)."""
    return check_n1(*n1_setup(run))

def check_n1(out, cfg, stats, kw, keep_ranges):
    from models.evaluation import chunk_baseline_metrics   # TF only here
    from models.state_only import build_from_config
    from scripts.train_state_only import xy
    root, rot6d = kw["root"], kw["rot6d"]
    val = data.load_split("val", keep_ranges=keep_ranges, history=cfg.get("history", False),
                          history_steps=cfg.get("history_steps", 1),
                          **{k: v for k, v in kw.items() if k != "history"})
    model = build_from_config(cfg, *data.feature_dims(root, rot6d), chunk_factor=val["chunk_factor"],
                              groups=stats["action_chunk"]["groups"])   # NEW (A4)
    model.load_weights(str(out / "best.weights.h5"))
    t = val["pair_index"]
    # train_state_only.py section D, the R1-C branch (no --bound, no --tanh-output)
    pred, anchor_n = model.predict(xy(val, "skip-offset")[0], batch_size=1024, verbose=0), \
        data.chunk_anchors(val, t)[0]
    pred = data.absolute_to_offsets(pred, anchor_n, val["chunk_factor"])
    true = data.chunk_targets(val, t)
    names = data.feature_names(root, rot6d)[1]
    m = metrics.chunk_metrics(pred, true, anchor_n, stats, names)
    base = chunk_baseline_metrics(val, stats, root, rot6d)
    m.update(metrics.standstill_ratio(m, base["standstill"]))
    m.update(metrics.standstill_ratio_physical(m, base["standstill"]))
    m.update(metrics.copycat_metrics(pred, true, anchor_n, stats, names))
    saved = json.loads((out / "val_metrics.json").read_text())
    same_keys = set(m) == set(saved)
    diffs = {k: abs(m[k] - saved[k]) / max(abs(saved[k]), 1e-12) for k in saved if k in m}
    n_exact = sum(d == 0 for d in diffs.values())
    worst = max(diffs, key=diffs.get)
    print(f"  {len(saved)} saved keys, same key set: {same_keys}; exactly equal: {n_exact}; "
          f"max relative difference {diffs[worst]:.2e} ({worst})")
    return same_keys and diffs[worst] < REL_TOL


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--max-episodes", type=int, default=2)
    p.add_argument("--n1", action="store_true", help="also re-evaluate N1 on the full val split")
    args = p.parse_args()
    out, cfg, stats, kw, keep_ranges = n1_setup()
    episodes_of = lambda s: data.get_split_episodes(s, kw["root"])[:args.max_episodes]

    print(f"1. lags vs the hand loop ({args.max_episodes} train + {args.max_episodes} val episodes)")
    ok = check_lags(kw, keep_ranges, episodes_of, "N1 keep ranges")
    ok &= check_lags(kw, None, episodes_of, "no keep ranges")

    if args.n1:
        print(f"\n2. N1 re-evaluated (val, new code, K = 1) vs its saved val_metrics.json")
        ok &= reevaluate(N1)

    print("\n3. history array size, full splits (float32, all rows; N from N1's splits)")
    # rows = untrimmed chunk pairs + k per episode (a chunk-k episode of T rows has T - k pairs)
    N = {s: cfg[f"n_{s}_pairs_untrimmed"] + len(cfg[f"{s}_episodes"]) * cfg["chunk"]
         for s in ("train", "val")}
    D = len(stats["history_scale"]["scale"])
    for K in (1, 4, 8, 16):
        print(f"  K={K:2d}: ({N['train']}, {K * D}) train {N['train'] * K * D * 4 / 1e6:6.1f} MB, "
              f"val {N['val'] * K * D * 4 / 1e6:5.1f} MB")
    print(f"\n{'ALL OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
