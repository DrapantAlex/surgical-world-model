"""Phase A: one comparison table for R1-C chunk runs (the A1 rule: mm and degree keys only):
state-only runs and NEW (B1) train.py (image) runs, measured by the same code.

For each run (rebuilt from its own config, stats and best weights, on its own val pairs):
  - means from val_metrics.json, checked against a recomputation from the predictions (the
    mean error per pair, <= REL_TOL relative; a mismatch = wrong pairs or weights, exit 1);
  - × stand-still in mm and degrees (metrics.standstill_ratio_physical, from the saved
    val_metrics.json and chunk_baselines.json: also for runs saved before the function existed);
  - copycat (position, rotation) and the best check;
  - the TAILS of the per-pair error (not in val_metrics.json): p99, p99.9 and max of the
    position error (mm) and the rotation error (deg), at step 1, step 16 and over all steps;
  - --bound runs: the share of predicted changes above 0.9 c, and the max |change| (option C);
  - NEW (A3b) group-minmax runs (actions in about (-1, 1)): max |â| and the share of outputs and
    of targets with |a| > 0.95 (near the edges); "-" for zscore runs (no fixed range);
  - NEW (A5, --history-steps): step 8 too; the train/val gap at the best check (history.csv:
    the train loss is the running mean over that check's batches); and the START/STOP
    quadrants: past motion |pos a(t-1) - pos a(t-17)| (episode start: a(first row)) and future
    motion |pos a(t+15) - pos a(t-1)| (the true step-16 move), both in mm, each split at its
    median over the FIRST run's val pairs (the same masks for every run): still->still, START
    (still->moving), STOP (moving->still), moving->moving; per quadrant the mean mm / deg (all
    steps, step 16) and x stand-still (the model's mean error / stand-still's, same pairs);
  - NEW (A4, --split-paths): split runs rebuilt with their groups; the final per-group loss
    (the run's own loss, option C: L_pos, L_rot, and the full action loss) on the FULL train and
    val pairs, recomputed from the best weights (also for runs trained before the metrics);
  - NEW (B1) train.py runs (no model_type): frames from the cache, absolute=True,
    run_config.build_model; val predicted with evaluate()'s exact loop and the run's batch size
    (state-only: train_state_only.py's batch 1024), and every saved chunk/* and copycat/* key
    recomputed and compared (exit 1 above REL_TOL; the count of exactly equal keys is shown).
    L_rot of a quaternion run is in quaternion option-C units: not comparable with --rot6d runs
    (L_pos is: position is the same in both, and option C does not depend on the norm).
Rotation per pair: quaternion runs -> quaternion_angle_deg (as chunk_metrics); --rot6d runs ->
Gram-Schmidt angle (rotation_6d_angle_deg). Every run must have the same val pairs (checked).
"ratio_standstill/step_XX" (Huber, option C) is NOT shown: not comparable across representations.

  python -m scripts.analysis.look_phase_a --runs <run> [<run> ...] --labels bar A1 A3
Output: outputs/analysis/phase_a/<labels joined>.json (all numbers) + the table on stdout.
"""
import argparse
import json
import sys

import numpy as np

from models import data, evaluation, metrics
from models.metrics import POSITION_TO_MM, quaternion_angle_deg, rotation_6d_angle_deg
from models.run_config import (OUTPUTS, dataset_root, run_history_steps, run_keep_ranges,
                               run_quat_ref, run_rot6d)

OUT = OUTPUTS / "analysis" / "phase_a"
REL_TOL = 1e-3   # saved vs recomputed means: CPU vs A100 (TF32) differences, as look_absolute_actor
STEPS = (1, 8, 16)   # NEW (A5): + step 8
PAST = 16            # NEW (A5): past motion over a(t-17) .. a(t-1), as the 16-step future
QUADRANTS = (("still>still", False, False), ("START", False, True),
             ("STOP", True, False), ("moving>moving", True, True))   # (name, past, future moving)
QS = (99, 99.9, 100)


# --- A: one run's per-pair errors on its val pairs ---
def group_losses(y_pred, split, F, groups, names, loss):
    """NEW (A4): {group name: the run's loss on that group's dims, option C} + "all", over every
    pair of the split (best weights). sum_g (d_g / D) * L_g = "all"."""
    from models.state_only import offset_group_loss, offset_loss
    from models.run_config import LOSSES
    base = LOSSES[loss][1]
    y_true = data.chunk_absolute_targets(split, split["pair_index"])
    m = {metrics.group_name(names, d): float(np.mean(offset_group_loss(F, d, base)(y_true, y_pred)))
         for d in groups}
    m["all"] = float(np.mean(offset_loss(F, base)(y_true, y_pred)))
    return m


def image_predictions(model, split, batch_size):
    """NEW (B1): a train.py run's absolute action predictions, with evaluate()'s exact loop
    (make_dataset in fixed order, model(inputs, training=False), output 0 = action_output)."""
    from models.pipeline import make_dataset
    return np.concatenate([model(x, training=False)[0].numpy()
                           for x, _ in make_dataset(split, batch_size, shuffle=False)])


def load_run(run):
    """(cfg, stats, root, rot6d, model, load(split name) -> split, predict(split, exact) -> â).
    State-only R1-C runs: tables only, build_from_config, model.predict on xy() (batch 1024
    when `exact`, as train_state_only.py).
    NEW (B1) train.py R1-C runs: frames (the memory-mapped cache), absolute=True,
    run_config.build_model; predict = evaluate()'s loop with the run's batch size when `exact`
    (val: bit-identical to the saved metrics on the same device), batch 256 otherwise."""
    out = OUTPUTS / run
    cfg = stopped_run_fields(run, json.loads((out / "config.json").read_text()))   # NEW (B2/B3a)
    if cfg.get("absolute") != "skip-offset":
        raise SystemExit(f"{run}: not an R1-C (--absolute skip-offset) run")
    stats, root, rot6d = data.load_norm_stats(out / "norm_stats.json"), dataset_root(cfg), run_rot6d(cfg)
    image = cfg.get("model_type") != "state_only"   # train.py runs have no model_type
    load = lambda split: data.load_split(
        split, root=root, stats=stats, quat_ref=run_quat_ref(cfg, out), with_frames=image,
        episodes=None if cfg.get("max_episodes") is None
        else data.get_split_episodes(split, root)[:cfg["max_episodes"]],
        chunk=cfg["chunk"], keep_ranges=run_keep_ranges(cfg, out),
        history=cfg.get("history", False), rot6d=rot6d,
        history_steps=run_history_steps(cfg),   # NEW (A5)
        **({"absolute": True} if image else {}))   # NEW (B1): anchor_input + absolute target
    if image:   # NEW (B1)
        from models.run_config import build_model
        model = build_model(cfg, stats)
        predict = lambda split, exact: image_predictions(model, split,
                                                         cfg["batch_size"] if exact else 256)
    else:
        from models.state_only import build_from_config     # TF only here
        from scripts.train_state_only import xy
        model = build_from_config(cfg, *data.feature_dims(root, rot6d),
                                  chunk_factor=data.chunk_factor(stats),
                                  groups=stats["action_chunk"]["groups"])   # NEW (A4): split runs
        # exact: train_state_only.py section D's batch (1024), so val is bit-identical on GPU
        predict = lambda split, exact: model.predict(xy(split, "skip-offset")[0], verbose=0,
                                                     batch_size=1024 if exact else 4096)
    model.load_weights(str(out / "best.weights.h5"))
    return cfg, stats, root, rot6d, model, load, predict


def per_pair_errors(run):
    """{t, mm (P, k), deg (P, k), change (P, k, D) option C, cfg, m (saved), base (saved)}."""
    cfg, stats, root, rot6d, model, load, predict = load_run(run)
    out = OUTPUTS / run
    val = load("val")
    groups, names_a = stats["action_chunk"]["groups"], data.feature_names(root, rot6d)[1]
    pred_abs = predict(val, True)
    # NEW (A4): the final per-group loss on the full train and val pairs
    train = load("train")
    losses = {"train": group_losses(predict(train, False), train, val["chunk_factor"], groups,
                                    names_a, cfg.get("loss", "huber")),
              "val": group_losses(pred_abs, val, val["chunk_factor"], groups, names_a,
                                  cfg.get("loss", "huber"))}
    del train
    t = val["pair_index"]
    anchor_n = data.chunk_anchors(val, t)[0]
    change = data.absolute_to_offsets(pred_abs, anchor_n, val["chunk_factor"])
    true = data.chunk_targets(val, t)
    # NEW (B1): every saved chunk/* and copycat/* key recomputed from these predictions
    saved = json.loads((out / cfg["metrics_file"]).read_text())
    re_m = metrics.chunk_metrics(change, true, anchor_n, stats, names_a)
    re_m.update(metrics.copycat_metrics(change, true, anchor_n, stats, names_a))
    keys = [k for k in re_m if k in saved]
    rel = {k: abs(re_m[k] - saved[k]) / max(abs(saved[k]), 1e-12) for k in keys}
    worst = max(rel, key=rel.get)
    print(f"{run}: {len(keys)} saved chunk/copycat keys recomputed, {sum(v == 0 for v in rel.values())} "
          f"exactly equal, max rel diff {rel[worst]:.2e} ({worst})")
    if rel[worst] > REL_TOL:
        raise SystemExit(f"{run}: recomputed {worst} differs from val_metrics.json by {rel[worst]:.2e}")
    scale = data.chunk_scale_per_dim(stats)
    anchor = data.unnormalise(anchor_n, stats, "action").astype(np.float64)[:, None, :]
    p_raw, t_raw = anchor + change * scale, anchor + true * scale
    names = data.feature_names(root, rot6d)[1]
    if rot6d:
        d = data.rot6d_starts(names)[0]
        deg = rotation_6d_angle_deg(p_raw[..., d:d + 6], t_raw[..., d:d + 6])
        deg_ss = rotation_6d_angle_deg(np.broadcast_to(anchor, t_raw.shape)[..., d:d + 6],
                                       t_raw[..., d:d + 6])   # NEW (A5): stand-still per pair
    else:
        d = data.quaternion_starts(names)[0]
        deg = quaternion_angle_deg(p_raw[..., d:d + 4], t_raw[..., d:d + 4])
        deg_ss = quaternion_angle_deg(np.broadcast_to(anchor, t_raw.shape)[..., d:d + 4],
                                      t_raw[..., d:d + 4])
    prefix = names[d].rsplit(".", 2)[0]
    pos = [names.index(f"{prefix}.{c}") for c in "xyz"]
    mm = np.linalg.norm(p_raw[..., pos] - t_raw[..., pos], axis=-1) * POSITION_TO_MM
    # NEW (A5): stand-still per pair (error = the true move), and the past / future motion
    mm_ss = np.linalg.norm(anchor[..., pos] - t_raw[..., pos], axis=-1) * POSITION_TO_MM
    first_row = data.first_rows(val, None)[0][t]
    past = data.unnormalise(val["actions"][np.maximum(t - 1 - PAST, first_row)], stats,
                            "action").astype(np.float64)
    past_mm = np.linalg.norm(anchor[:, 0, pos] - past[:, pos], axis=-1) * POSITION_TO_MM
    return {"t": t, "mm": mm, "deg": deg, "mm_ss": mm_ss, "deg_ss": deg_ss,
            "past_mm": past_mm, "future_mm": mm_ss[:, -1],
            "change": change, "cfg": cfg, "prefix": prefix, "run": run, "losses": losses,
            "keys_exact": f"{sum(v == 0 for v in rel.values())}/{len(keys)}",
            "abs": np.abs(pred_abs), "abs_true": np.abs(data.chunk_absolute_targets(val, t)),
            "m": saved,
            "base": json.loads((out / "chunk_baselines.json").read_text())
            if (out / "chunk_baselines.json").exists()   # NEW (B2/B3a): stopped runs have none
            else evaluation.chunk_baseline_metrics(val, stats, root, rot6d)}


def stopped_run_fields(run, cfg):
    """NEW (B2/B3a): a run stopped with Ctrl-C has no end-of-run fields in config.json and no
    val_metrics.json (and no chunk_baselines.json, recomputed in load_run). Its best check is
    then read from history.csv: the first minimum of val_action_output_loss = the check whose
    weights ModelCheckpoint saved (it saves on strict improvement of MONITOR); its metrics come
    from `train.py --eval-only` (val_metrics_reeval.json, same keys, same best weights).
    Finished runs: unchanged (val_metrics.json, config's best_epoch)."""
    import csv
    out = OUTPUTS / run
    if cfg.get("best_epoch") is not None:
        return {**cfg, "metrics_file": "val_metrics.json", "stopped": False}
    if not (out / "val_metrics_reeval.json").exists():
        raise SystemExit(f"{run}: stopped run without val_metrics_reeval.json: run train.py --eval-only first")
    with open(out / "history.csv") as f:
        rows = list(csv.DictReader(f))
    val = [float(r["val_action_output_loss"]) for r in rows]
    best = int(np.argmin(val))   # first minimum
    return {**cfg, "best_epoch": best + 1, "best_epoch_equiv": float(rows[best]["epochs_seen"]),
            "metrics_file": "val_metrics_reeval.json", "stopped": True, "checks_run": len(rows)}


# --- B: the numbers of one run ---
def train_val_gap(run, best):
    """NEW (A5): (train loss, val loss) of the actor at the best check, from history.csv."""
    import csv
    with open(OUTPUTS / run / "history.csv") as f:
        row = list(csv.DictReader(f))[best - 1]   # best_epoch counts checks from 1
    return float(row["action_output_loss"]), float(row["val_action_output_loss"])

def quadrant_masks(r):
    """NEW (A5): {name: mask} from one run's past / future motion, split at their medians."""
    past, fut = r["past_mm"] > np.median(r["past_mm"]), r["future_mm"] > np.median(r["future_mm"])
    return {name: (past == p) & (fut == f) for name, p, f in QUADRANTS}

def summarise(r, quadrants=None):
    m, base, p = dict(r["m"]), r["base"], r["prefix"]
    m.update(metrics.standstill_ratio_physical(m, base["standstill"]))
    s = {}
    for unit, e in (("mm", r["mm"]), ("deg", r["deg"])):
        key = f"chunk/{p}_mm" if unit == "mm" else f"chunk/{p}.ori_deg"
        for step in STEPS:
            s[f"{unit} step {step}"] = m[f"{key}/step_{step:02d}"]
            for q in QS:
                s[f"{unit} step {step} p{q:g}"] = float(np.percentile(e[:, step - 1], q))
        s[f"{unit} mean"] = m[f"{key}/mean"]
        for q in QS:
            s[f"{unit} all steps p{q:g}"] = float(np.percentile(e, q))
        s[f"x ss {unit} mean"] = m[f"ratio_standstill/{key[6:]}/mean"]
        for step in STEPS:
            s[f"x ss {unit} step {step}"] = m[f"ratio_standstill/{key[6:]}/step_{step:02d}"]
        # self-check: the recomputed mean error = the saved one
        rel = abs(e.mean() - m[f"{key}/mean"]) / m[f"{key}/mean"]
        if rel > REL_TOL:
            raise SystemExit(f"{unit}: recomputed mean {e.mean():.5f} vs saved {m[f'{key}/mean']:.5f}")
        s[f"check rel diff {unit}"] = float(rel)
    s["copycat pos"] = m[f"copycat/{p}_motion_ratio/mean"]
    s["copycat rot"] = m[f"copycat/{p}.ori_motion_ratio/mean"]
    tr, va = train_val_gap(r["run"], r["cfg"]["best_epoch"])   # NEW (A5)
    s["train loss @best"], s["val loss @best"], s["val / train"] = tr, va, va / tr
    for name, q in (quadrants or {}).items():   # NEW (A5): START / STOP quadrants
        s[f"[{name}] pairs"] = int(q.sum())
        for unit in ("mm", "deg"):
            e, ss = r[unit][q], r[f"{unit}_ss"][q]
            s[f"[{name}] {unit} mean"] = float(e.mean())
            s[f"[{name}] {unit} step 16"] = float(e[:, -1].mean())
            s[f"[{name}] x ss {unit} mean"] = float(e.mean() / ss.mean())
            s[f"[{name}] x ss {unit} step 16"] = float(e[:, -1].mean() / ss[:, -1].mean())
    for split, ls in r["losses"].items():   # NEW (A4): final per-group loss, option C
        for g, v in ls.items():
            s[f"final {split} loss {g}"] = v
    s["saved keys exactly reproduced"] = r["keys_exact"]   # NEW (B1)
    s["image model"] = str(r["cfg"].get("model_type") != "state_only")
    s["split paths / hidden"] = f"{r['cfg'].get('split_paths', False)}/{r['cfg'].get('hidden', 256)}"
    s["best check"] = r["cfg"]["best_epoch"]
    s["checks run (stopped?)"] = (f"{r['cfg']['checks_run']} stop" if r["cfg"]["stopped"]
                                  else str(r["cfg"].get("epochs_run")))   # NEW (B2/B3a)
    s["best epochs"] = r["cfg"].get("best_epoch_equiv")
    c = r["cfg"].get("bound")
    if c:
        s["bound: share |change| > 0.9c"] = float(np.mean(np.abs(r["change"]) > 0.9 * c))
        s["bound: max |change|"] = float(np.abs(r["change"]).max())
    s["max |change| (option C)"] = float(np.abs(r["change"]).max())
    if r["cfg"].get("norm", "zscore") == "group-minmax":   # NEW (A3b): near the edges of (-1, 1)
        s["max |a_hat|"] = float(r["abs"].max())
        s["share |a_hat| > 0.95"] = float(np.mean(r["abs"] > 0.95))
        s["share |a| > 0.95 (targets)"] = float(np.mean(r["abs_true"] > 0.95))
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None)
    args = p.parse_args()
    labels = args.labels or args.runs
    if len(labels) != len(args.runs):
        p.error("--labels needs one name per run")
    results = {lab: per_pair_errors(run) for lab, run in zip(labels, args.runs)}
    first = results[labels[0]]["t"]
    if any(not np.array_equal(r["t"], first) for r in results.values()):
        raise SystemExit("the runs have different val pairs")
    quadrants = quadrant_masks(results[labels[0]])   # NEW (A5): the first run's masks for all
    r0 = results[labels[0]]
    print(f"quadrant thresholds (val medians): past {np.median(r0['past_mm']):.3f} mm, "
          f"future (step-16 move) {np.median(r0['future_mm']):.3f} mm")
    table = {lab: summarise(r, quadrants) for lab, r in results.items()}
    rows = list(dict.fromkeys(k for col in table.values() for k in col))
    print(f"{len(first)} val pairs (the same for every run)\n")
    print(f"{'':36s}" + "".join(f"{lab:>12s}" for lab in labels))
    for row in rows:
        vals = [table[lab].get(row) for lab in labels]
        print(f"{row:36s}" + "".join(f"{v:12.4f}" if isinstance(v, float) else
                                     f"{v if v is not None else '-':>12}" for v in vals))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{'_'.join(labels)}.json"
    path.write_text(json.dumps({"runs": dict(zip(labels, args.runs)), "table": table}, indent=2))
    print(f"\n-> {path}")


if __name__ == "__main__":
    sys.exit(main())
