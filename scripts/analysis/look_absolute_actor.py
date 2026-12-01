"""Absolute vs offset chunks on the state-only actor: R0 (B, offsets), R1 (--absolute skip),
R1-C (--absolute skip-offset), R2 (--absolute direct, dropped 12-01), measured the same way.

Question: does predicting absolute z-scored actions change how good the actor is, and does it
make the actor a copycat of a(t-1) (stand-still)?

Inference only, from each run's best.weights.h5 (nothing is trained or saved into the runs).
For each run: its own config, norm stats, quaternion reference, keep ranges, chunk and history
rebuild the val split (tables only); --absolute predictions are converted back to option-C
offsets (data.absolute_to_offsets). Then, for every run and for stand-still / constant velocity:
  - chunk/... : metrics.chunk_metrics (Huber in option-C units, mm, degrees), B's keys
  - ratio_standstill/... : chunk/huber ÷ stand-still's (the diary's "x stand-still")
  - copycat/... : metrics.copycat_metrics (predicted move ÷ true move; 0 = stand-still)
Self-check: every chunk/... value must reproduce the run's saved val_metrics.json within
REL_TOL (relative), else exit 1. All runs must share the same val pairs (one table).

Outputs (outputs/analysis/absolute_actor/): table.csv (metric x predictor), table.json

  python -m scripts.analysis.look_absolute_actor                 # R0, R1, R1-C (seed 0)
  python -m scripts.analysis.look_absolute_actor <run> [<run> ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import data, metrics
from models.evaluation import chunk_baseline_metrics
from models.run_config import (OUTPUTS, dataset_root, episodes_for, run_keep_ranges,
                               run_quat_ref, save_json)
from models.state_only import build_from_config
from scripts.train_state_only import xy

OUT = OUTPUTS / "analysis" / "absolute_actor"
RUNS = ("star-il-stateonly-canonq-chunk16-trim-hist-val1000-seed0",              # R0 (B)
        "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skip-seed0",     # R1
        "star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-seed0")  # R1-C
# R2 (dropped 12-01): ...-abs-direct-seed0, by name
REL_TOL = 1e-3   # saved vs recomputed. Runs are evaluated on an A100 with TF32 matmuls (TF's
                 # default): there R0 reproduces exactly (0.0); on CPU (no TF32) up to 3.5e-4
                 # (chunk/kuka_pose_mm/step_01), measured 2026-12-01. Wrong pairs or weights: >> 1e-3
PREFIXES = ("ratio_standstill/", "chunk/", "copycat/")


# --- A: one run: its val split, its prediction in option-C offsets, its metrics ---
def measure(run):
    out = OUTPUTS / run
    cfg = json.loads((out / "config.json").read_text())
    if cfg.get("model_type") != "state_only" or not cfg.get("chunk"):
        raise SystemExit(f"{run}: not a state-only chunk run")
    stats = data.load_norm_stats(out / "norm_stats.json")
    root = dataset_root(cfg)
    val = data.load_split("val", root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                          with_frames=False, episodes=episodes_for("val", cfg.get("max_episodes"), root),
                          chunk=cfg["chunk"], keep_ranges=run_keep_ranges(cfg, out),
                          history=cfg.get("history", False))
    state_dim, action_dim = data.feature_dims(root)
    model = build_from_config(cfg, state_dim, action_dim, chunk_factor=val["chunk_factor"])
    model.load_weights(str(out / "best.weights.h5"))
    absolute = cfg.get("absolute")   # None: runs saved before --absolute (B)
    t = val["pair_index"]
    pred = model.predict(xy(val, absolute)[0], batch_size=1024, verbose=0)
    anchor_n = data.chunk_anchors(val, t)[0]
    if absolute:
        pred = data.absolute_to_offsets(pred, anchor_n, val["chunk_factor"])
    true = data.chunk_targets(val, t)
    names = data.feature_names(root)[1]
    m = metrics.chunk_metrics(pred, true, anchor_n, stats, names)
    check_saved(run, m, json.loads((out / "val_metrics.json").read_text()))
    baselines = chunk_baseline_metrics(val, stats, root)
    columns = {run: m}
    for who, p in metrics.chunk_baselines(anchor_n, data.chunk_anchors(val, t)[1], stats).items():
        columns[who] = baselines[who]
        columns[who].update(metrics.copycat_metrics(p, true, anchor_n, stats, names))
    m.update(metrics.copycat_metrics(pred, true, anchor_n, stats, names))
    for col in columns.values():
        col.update(metrics.standstill_ratio(col, baselines["standstill"]))
    return columns, (str(root), tuple(np.unique(val["episode_index"])), len(t))


# --- B: the self-check against the numbers saved at the end of training ---
def check_saved(run, m, saved):
    diffs = {k: abs(m[k] - saved[k]) / max(abs(saved[k]), 1e-12) for k in m if k in saved}
    worst = max(diffs, key=diffs.get)
    print(f"{run}: {len(diffs)} saved keys, max relative difference {diffs[worst]:.2e} ({worst})")
    if diffs[worst] > REL_TOL:
        raise SystemExit(f"{run}: does not reproduce val_metrics.json ({worst}: "
                         f"{m[worst]} vs saved {saved[worst]})")


# --- C: all runs in one table ---
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", default=list(RUNS))
    p.add_argument("--out", type=Path, default=OUT, help="output folder (tests: elsewhere)")
    args = p.parse_args()
    missing = [r for r in args.runs if not (OUTPUTS / r / "best.weights.h5").exists()]
    if missing:
        raise SystemExit(f"runs without best.weights.h5: {missing}")

    table, pairs = {}, None
    for run in args.runs:
        columns, run_pairs = measure(run)
        if pairs is not None and run_pairs != pairs:
            raise SystemExit(f"{run}: other val pairs than {args.runs[0]} (dataset, episodes, "
                             f"count {run_pairs[2]} vs {pairs[2]}): not one table")
        pairs = run_pairs
        table.update({k: v for k, v in columns.items() if k not in table})   # baselines: once
    table = {who: {k: v for k, v in col.items() if k.startswith(PREFIXES)}
             for who, col in table.items()}
    rows = sorted({k for col in table.values() for k in col},
                  key=lambda k: (PREFIXES.index(next(p for p in PREFIXES if k.startswith(p))), k))
    print(f"\nval pairs: {pairs[2]} ({len(pairs[1])} episodes)\n")
    print(metrics.format_table({who: {k: col[k] for k in rows if k in col}
                                for who, col in table.items()}))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).reindex(rows).to_csv(args.out / "table.csv")
    save_json({"runs": args.runs, "n_val_pairs": pairs[2], "table": table}, args.out / "table.json")
    print(f"\nsaved {args.out / 'table.csv'} and table.json")


if __name__ == "__main__":
    main()
