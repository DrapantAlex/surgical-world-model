"""Phase N1: checks of --norm group-minmax (models/data.py section D), exit 1 on failure.

The stats are made by run_config.prepare_stats (the code a run calls) with A1's options
(canonical quaternion, chunk 16, history, keep ranges, --rot6d), once per norm, in a temporary
folder; train and val are loaded as tables only (load_split, with_frames=False).
  1. zscore through the new code = the A1 run's saved norm_stats.json (mean/std, chunk scale,
     history scale): bit-identical.
  2. Round trip: unnormalise(normalise(x)) = x on the raw val tables, both norms.
  3. The actor target (option-C chunk offsets) and the history input h(t) are the same under
     both norms: max |diff| per step, against the float32 rounding bound of each element
     (4 u (|x1| + |x2|) x factor, summed over both norms; u = 2^-24).
  4. Report (no exit code): the groups and their divisors; per dim the raw train min, p0.1,
     p99.9, max (and where min and max are); each group's divisor from min/max vs from
     p0.1/p99.9, flagged when min/max make it more than FLAG times larger.
  5. Report: each input's normalised min/max on train and val pairs (state s_n(t), anchor
     a_n(t-1)) under both norms, and the % of val outside [-1, 1].

  python -m scripts.analysis.check_norm [--run <A1 run>]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from models import data
from models.run_config import OUTPUTS, dataset_root, prepare_stats

RUN = "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-rot6d-seed0"   # A1
U = 2.0 ** -24   # float32 unit roundoff
PCT = (0.1, 99.9)
FLAG = 1.25      # a group's divisor from min/max > FLAG x the one from p0.1/p99.9: report it


def load(cfg, norm):
    """prepare_stats + both splits (tables only) with the run's options and `norm`."""
    root = dataset_root(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        stats, quat_ref, keep_ranges, _ = prepare_stats(
            root, Path(tmp), cfg["canonical_quaternion"], cfg["keep_ranges"], cfg["chunk"],
            cfg["history"], rot6d=cfg["rot6d"], norm=norm)
    splits = {s: data.load_split(s, root=root, stats=stats, quat_ref=quat_ref, with_frames=False,
                                 chunk=cfg["chunk"], keep_ranges=keep_ranges,
                                 history=cfg["history"], rot6d=cfg["rot6d"])
              for s in ("train", "val")}
    return stats, quat_ref, keep_ranges, splits


def bound_ratio(diff, terms):
    """max |diff| / its rounding bound (<= 1 expected); terms = the summed bound, same shape."""
    return float(np.max(np.abs(diff) / np.maximum(terms, 1e-30)))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=RUN, help="run whose options (and saved zscore stats) are used")
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    root = dataset_root(cfg)
    state_names, action_names = data.feature_names(root, cfg["rot6d"])
    ok = True

    z_stats, quat_ref, keep_ranges, z = load(cfg, "zscore")
    m_stats, _, _, m = load(cfg, "group-minmax")

    # 1. zscore through the new code = the run's saved stats, bit for bit
    saved = json.loads((out / "norm_stats.json").read_text())
    same = all(z_stats[key][a] == saved[key][b] for key in ("observation.state", "action")
               for a, b in (("offset", "mean"), ("divisor", "std"), ("mean", "mean"), ("std", "std")))
    same &= all(z_stats[k] == saved[k] for k in ("action_chunk", "history_scale"))
    same &= z_stats["action_chunk"] == m_stats["action_chunk"]   # raw units: norm-free
    print(f"\n1. zscore = {args.run}'s norm_stats.json (offset/divisor = mean/std, chunk and "
          f"history scale), chunk scale equal under both norms: {'OK' if same else 'FAIL'}")
    ok &= same

    # 2. round trip on the raw val tables
    val_eps, _ = data.drop_missing_videos("val", data.get_split_episodes("val", root), root=root,
                                          verbose=False)
    raw = [data.load_table(ep, root, quat_ref, cfg["rot6d"]) for ep in val_eps]
    print("\n2. unnormalise(normalise(x)) = x on the raw val tables (max |diff| / (|x| + |offset|)):")
    for norm, stats in (("zscore", z_stats), ("group-minmax", m_stats)):
        for i, key in enumerate(("observation.state", "action")):
            x = np.concatenate([r[i] for r in raw]).astype(np.float32)
            back = data.unnormalise(data.normalise(x, stats, key), stats, key)
            rel = np.max(np.abs(back - x) / (np.abs(x) + np.abs(stats[key]["offset"]) + 1e-12))
            good = rel < 8 * U
            ok &= good
            print(f"   {norm:12s} {key:17s} {rel:.2e}  {'OK' if good else 'FAIL'} (< 8u = {8 * U:.1e})")

    # 3. same actor target and history input under both norms
    print("\n3. actor target (option-C offsets) and history h(t): zscore vs group-minmax")
    for s in ("train", "val"):
        t = z[s]["pair_index"]
        assert np.array_equal(t, m[s]["pair_index"])
        diff = data.chunk_targets(z[s], t).astype(np.float64) - data.chunk_targets(m[s], t)
        steps = t[:, None] + np.arange(cfg["chunk"])
        terms = sum(4 * U * data.chunk_factor(d[s]["stats"])
                    * (np.abs(d[s]["actions"][steps]) + np.abs(d[s]["actions"][t - 1])[:, None])
                    for d in (z, m))
        r = bound_ratio(diff, terms)
        per_step = np.abs(diff).max(axis=(0, 2))
        print(f"   {s:5s} target: max |diff| {np.abs(diff).max():.2e} (step 1 / 8 / 16: "
              f"{per_step[0]:.1e} / {per_step[7]:.1e} / {per_step[15]:.1e}); "
              f"/ rounding bound = {r:.2f}  {'OK' if r <= 1 else 'FAIL'}")
        ok &= r <= 1
        h_z, h_m = z[s]["history"][t].astype(np.float64), m[s]["history"][t]
        h_terms = 2 * U * (np.abs(h_z) + np.abs(h_m))
        for d in (z, m):   # 4u (|x(t)| + |x(t-1)|) / scale: the two normalised values of each change
            sc = np.asarray(d[s]["stats"]["history_scale"]["scale"])
            prev2 = np.maximum(t - 2, 0)
            x = np.concatenate([np.abs(d[s]["states"][t]) + np.abs(d[s]["states"][t - 1]),
                                np.abs(d[s]["actions"][t - 1]) + np.abs(d[s]["actions"][prev2])], 1)
            h_terms = h_terms + 4 * U * x / sc
        r = bound_ratio(h_z - h_m, h_terms)
        print(f"   {s:5s} h(t):   max |diff| {np.abs(h_z - h_m).max():.2e} (max |h| "
              f"{np.abs(h_z).max():.1f}); / rounding bound = {r:.2f}  {'OK' if r <= 1 else 'FAIL'}")
        ok &= r <= 1

    # 4. groups, divisors, and how far min/max lie beyond p0.1/p99.9 (train, kept rows)
    train_eps, _ = data.drop_missing_videos("train", data.get_split_episodes("train", root),
                                            root=root, verbose=False)
    lengths = data.load_episode_lengths(root)
    tables, where = [], []
    for ep in train_eps:
        st, ac = data.load_kept_table(ep, root, quat_ref, keep_ranges, cfg["rot6d"])
        lo = data.kept_window(ep, lengths[ep], keep_ranges)[0]
        tables.append((st, ac))
        where.append(np.stack([np.full(len(st), ep), lo + np.arange(len(st))], 1))
    where = np.concatenate(where)
    print(f"\n4. group-minmax on train (kept rows, {len(where)} rows): per dim raw min, p0.1, "
          f"p99.9, max; tail = (min/max beyond p0.1/p99.9) / the half-range p0.1..p99.9")
    flagged = []
    for i, (key, names) in enumerate((("observation.state", state_names), ("action", action_names))):
        x = np.concatenate([tb[i] for tb in tables]).astype(np.float64)
        q_lo, q_hi = np.percentile(x, PCT, axis=0)
        half_q = (q_hi - q_lo) / 2
        for dims in m_stats[key]["groups"]:
            div = m_stats[key]["divisor"][dims[0]]
            div_q = data.NORM_MARGIN * half_q[dims].max()
            widest = dims[int(np.argmax(np.asarray(m_stats[key]["max"])[dims]
                                        - np.asarray(m_stats[key]["min"])[dims]))]
            flag = div / div_q > FLAG
            print(f"   {key} group {[names[d] for d in dims][0]}..({len(dims)} dims): divisor "
                  f"{div:.4g} (set by {names[widest]}); from p0.1/p99.9 {div_q:.4g}; "
                  f"ratio {div / div_q:.2f}{'  <-- FLAG' if flag else ''}")
            if flag:
                flagged.append(names[dims[0]])
            for d in dims:
                lo, hi = x[:, d].min(), x[:, d].max()
                tail = max(q_lo[d] - lo, hi - q_hi[d]) / max(half_q[d], 1e-12)
                e_lo, e_hi = where[np.argmin(x[:, d])], where[np.argmax(x[:, d])]
                print(f"      {names[d]:22s} {lo:+.4g} {q_lo[d]:+.4g} {q_hi[d]:+.4g} {hi:+.4g}  "
                      f"tail {tail:5.2f}  min at ep {e_lo[0]} row {e_lo[1]}, max at ep {e_hi[0]} "
                      f"row {e_hi[1]}")

    # 5. normalised ranges of the actor's inputs that the norm changes
    print("\n5. normalised inputs on the pairs: train min..max | val min..max | % val outside [-1, 1]")
    for norm, d in (("zscore", z), ("group-minmax", m)):
        print(f"   {norm}")
        cols = {}
        for s in ("train", "val"):
            t = d[s]["pair_index"]
            cols[s] = [("s_n(t) " + n, d[s]["states"][t, j]) for j, n in enumerate(state_names)] + \
                      [("a_n(t-1) " + n, d[s]["actions"][t - 1, j]) for j, n in enumerate(action_names)]
        for (name, tr), (_, va) in zip(cols["train"], cols["val"]):
            out_pct = 100 * np.mean(np.abs(va) > 1)
            print(f"      {name:30s} {tr.min():+7.3f}..{tr.max():+7.3f} | {va.min():+7.3f}.."
                  f"{va.max():+7.3f} | {out_pct:6.2f} %")

    print(f"\nflagged groups (min/max divisor > {FLAG} x the percentile one): "
          f"{flagged if flagged else 'none'}")
    print("ALL CHECKS OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
