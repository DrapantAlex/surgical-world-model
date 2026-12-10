"""E2 / B: train the state-only actor (state t [+ history] -> action t or chunk, no image).

Everything except the model is the same as scripts/train.py: train-only normalisation
statistics (run_config.prepare_stats), optional canonical quaternions, the same episodes and
pairs (episodes without video are dropped here too), Huber loss, Adam, early stopping on the
val action loss. Frames are never loaded.

E2 (no new flag): action t from state t; at the end the best weights are measured with
scripts/analysis/check_orientation_error.py (check_orientation_error.json, read by compare_runs.py).
NEW (B): --chunk, --history, --keep-ranges, --val-every with the meaning of scripts/train.py:
the history runs' actor without the image and the WM. With --chunk / --history the logs use
the names of scripts/train.py (val_action_output_loss, ..._huber, the reference lines).

  python -m scripts.train_state_only --run-name smoke-state-only --max-episodes 2 --epochs 2 \
      --dataset-root data/open_h/Surgical/jhu/imerse/star_il/star_il --canonical-quaternion --wandb-mode offline
  python -m scripts.train_state_only ... --chunk 16 --history \
      --keep-ranges configs/keep_ranges/star_il_tool_visible.csv --val-every 1000   # experiment B
  python -m scripts.train_state_only ... --absolute skip   # R1 (direct: R2), needs --chunk
  python -m scripts.train_state_only ... --absolute skip-offset   # R1-C: R1's output, R0's loss

NEW (absolute): --absolute skip | direct, the chunk as absolute z-scored actions a_n(t+i) with
a_n(t-1) as an input (models/state_only.py). The loss is in z-units (not comparable to B's);
the evaluation converts the prediction back to option-C offsets, so val_metrics.json has B's
keys, + ratio_standstill/... and copycat/... (scripts/analysis/look_absolute_actor.py: the
same numbers for B's runs too).
skip-offset (R1-C): R1's skip, but the head works in option-C units (÷F before the skip) and the
loss is R0's (state_only.offset_loss): the logged loss and reference lines are B's units.
NEW (experiment 3): --loss l1 trains with L1 instead of Huber (the same target and units);
the reference lines are computed with the same loss. The evaluation stays B's (Huber x
stand-still, mm, degrees), so runs with either loss are measured the same way.
NEW (Phase A1): --rot6d (needs --chunk) gives the action's orientation as 6D instead of the
quaternion (models/data.py D2): anchor, history Δa, target and every statistic. Saved in
config.json as "rot6d" (run_config.run_rot6d reads it for older runs as off).
NEW (Phase A3): --bound c (needs --absolute skip-offset) bounds the predicted change in option-C
units, c * tanh(z / c), before the skip (models/state_only.Bound). Prints the share of train
targets above c; val_metrics.json gets bound/max_abs_change and bound/share_above_0.9c.
NEW (Phase A3b): --tanh-output (needs --absolute skip-offset and --norm group-minmax; not with
--bound) puts the skip inside a tanh on the final output, â = tanh(atanh(a_n(t-1)) + Δ)
(models/state_only.TanhSkip); the head, loss and target are R1-C's. Prints the % of the
actor targets a_n(t+i) outside (-1, 1) (unreachable); untrained = a_n(t-1) within 1e-6;
val_metrics.json gets tanh/max_abs_output and tanh/share_above_0.95 (+ the targets' share).
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import wandb
from tensorflow import keras

from models import data, metrics
from models.callbacks import (AliasLogs, CheckMonitor, ConstantLogs, EpochTimer,
                              TrainingProgress, WandbLogger)
from models.evaluation import chunk_baseline_metrics, comparison_table
from models.references import (absolute_reference_huber, constvel_huber, standstill_huber,
                               trainmean_huber)
from models.run_config import (LOSSES, OUTPUTS, check_schedule, episodes_for, git_commit,
                               prepare_stats, save_json)
from models.state_only import (ABSOLUTE, HIDDEN, Z_LOSS, build_state_only_actor, offset_group_loss,
                               offset_loss)
from scripts.analysis.check_orientation_error import check_run
from scripts.train import WANDB_PROJECT

MONITOR_E2 = "val_loss"                 # old E2: one output only, the loss IS the action loss
MONITOR = "val_action_output_loss"      # NEW (B): the same value under train.py's name (AliasLogs)
ALIASES = {"action_output_loss": "loss", "action_output_huber": "huber"}   # NEW (B)
# NEW (experiment 3): --loss -> LOSSES (models/run_config.py since Phase 2: shared with train.py)


# --- A: command line ---
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--dataset-root", default=data.ROOT.as_posix())
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=10, help="early stopping, in epochs")
    p.add_argument("--hidden", type=int, default=HIDDEN)
    p.add_argument("--max-episodes", type=int,
                   help="only the first N train and N val episodes (smoke test)")
    p.add_argument("--canonical-quaternion", action="store_true")
    # NEW (B): the same options as scripts/train.py
    p.add_argument("--chunk", type=int, default=None,
                   help="E8: actor predicts this many offsets a(t+i) - a(t-1), option-C scale "
                        "per step and group (saved in norm_stats.json); default: a(t) only")
    p.add_argument("--history", action="store_true",
                   help="history input: h(t) = [Δs(t), Δa(t-1)] / train std (scale saved in "
                        "norm_stats.json); 0 where the earlier row is missing")
    p.add_argument("--history-steps", type=int, default=1,   # NEW (history steps)
                   help="K: the history holds the K most recent one-step changes, lag by lag, "
                        "[Δs(t), Δa(t-1)] | ... | [Δs(t-K+1), Δa(t-K)], each / the same history "
                        "scale (lag 1's rule at every lag); needs --history; default 1 (as before)")
    p.add_argument("--keep-ranges", default=None,
                   help="CSV episode, first_visible, last_visible: use only those frames for "
                        "pairs and statistics (copied into the run folder, with its hash)")
    p.add_argument("--val-every", type=int, default=None,
                   help="validate (full val split) every N training batches instead of once per "
                        "epoch; --epochs and --patience stay in real epochs")
    p.add_argument("--absolute", choices=ABSOLUTE, default=None,   # NEW (absolute)
                   help="the chunk as absolute z-scored actions, a(t-1) as an input: skip = R1 "
                        "(a(t-1) + zero-initialised change: untrained = stand-still exactly), "
                        "direct = R2 (linear head), skip-offset = R1-C (R1's output trained "
                        "with B's offset loss); needs --chunk; default: offsets (B)")
    p.add_argument("--loss", choices=list(LOSSES), default="huber",   # NEW (experiment 3)
                   help="actor loss on the run's target: huber (default, as before) or l1; the "
                        "reference lines are computed with the same loss")
    p.add_argument("--rot6d", action="store_true",   # NEW (Phase A1)
                   help="action orientation as 6D (first two columns of R) instead of the "
                        "quaternion, for the anchor, history, target and statistics; needs --chunk")
    p.add_argument("--bound", type=float, default=None,   # NEW (Phase A3)
                   help="bound the predicted change in option-C units: c * tanh(z / c) before the "
                        "skip; needs --absolute skip-offset; default: unbounded (R1-C)")
    p.add_argument("--tanh-output", action="store_true",   # NEW (Phase A3b)
                   help="the skip inside a tanh on the final output: tanh(atanh(a(t-1)) + change "
                        "÷ F); needs --absolute skip-offset and --norm group-minmax; not with --bound")
    p.add_argument("--norm", choices=list(data.NORMS), default="zscore",   # NEW (N1)
                   help="state/action normalisation: zscore (mean/std, every earlier run) or "
                        "group-minmax (own mid-range, one half-range x 1.1 per group)")
    p.add_argument("--split-paths", action="store_true",   # NEW (Phase A4)
                   help="one hidden path per action group (position / orientation): Dense(hidden, "
                        "relu) on all inputs -> zero-initialised change per group, joined before "
                        "R1-C's ÷F and skip; needs --absolute skip-offset; not with --bound / "
                        "--tanh-output; default: one shared path (R1-C)")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    args = p.parse_args()
    if args.val_every is not None and args.val_every <= 0:
        p.error("--val-every must be a positive number of batches")
    if args.history_steps < 1 or (args.history_steps > 1 and not args.history):   # NEW (history steps)
        p.error("--history-steps K needs --history and K >= 1")
    if args.absolute and not args.chunk:   # NEW (absolute)
        p.error("--absolute needs --chunk")
    if args.split_paths and (args.absolute != "skip-offset" or args.bound is not None
                             or args.tanh_output):   # NEW (A4)
        p.error("--split-paths needs --absolute skip-offset, and not --bound / --tanh-output")
    if args.rot6d and not args.chunk:   # NEW (A1): the old E2 path measures quaternions itself
        p.error("--rot6d needs --chunk (A1 is defined on the chunk actor)")
    if args.bound is not None and (args.absolute != "skip-offset" or args.bound <= 0):   # NEW (A3)
        p.error("--bound needs --absolute skip-offset (option-C units) and a value > 0")
    if args.tanh_output and (args.absolute != "skip-offset" or args.norm != "group-minmax"
                             or args.bound is not None):   # NEW (A3b)
        p.error("--tanh-output needs --absolute skip-offset and --norm group-minmax (with zscore "
                "the actions are not in (-1, 1)), and not --bound")
    # keep-ranges file checked here, before the run folder exists (as in scripts/train.py)
    if args.keep_ranges:
        if not Path(args.keep_ranges).is_file():
            p.error(f"--keep-ranges: {args.keep_ranges} not found")
        try:   # exactly train + val of this dataset
            data.check_keep_ranges(data.load_keep_ranges(args.keep_ranges), Path(args.dataset_root))
        except ValueError as e:
            p.error(f"--keep-ranges: {e}")
    return args

def new_mode(args):
    """NEW (B): the history runs' setup (chunk and/or history): train.py's log names."""
    return bool(args.chunk or args.history)


def group_loss_metrics(args, F, stats, root):
    """NEW (A4): the run's own loss on each action group's dims (skip-offset runs only), as
    metrics (no gradient): "loss_<group>" in history.csv, e.g. loss_kuka_pose (L_pos) and
    loss_kuka_pose_ori (L_rot). sum_g (d_g / D) * loss_<g> = the action loss over all D dims."""
    if args.absolute != "skip-offset":
        return []
    names = data.feature_names(root, args.rot6d)[1]
    return [keras.metrics.MeanMetricWrapper(
                offset_group_loss(F, dims, LOSSES[args.loss][1]),
                name="loss_" + metrics.group_name(names, dims).replace(".", "_"))
            for dims in stats["action_chunk"]["groups"]]


# --- B: data: the model's inputs and targets for every pair t, as in get_pairs (no image) ---
def xy(split, absolute=None):
    t = split["pair_index"]
    if "chunk_factor" not in split and "history" not in split:
        return split["states"][t], split["actions"][t]          # old E2: unchanged
    x = {"state_input": split["states"][t]}                     # NEW (B): named inputs
    if absolute:   # NEW (absolute): a_n(t-1), the chunk's anchor
        x["anchor_input"] = data.chunk_anchors(split, t)[0]
    if "history" in split:
        x["history_input"] = split["history"][t]                # [Δs(t), Δa(t-1)] (| older lags) / scale
    if absolute:   # NEW (absolute): a_n(t+i), z-scored
        y = data.chunk_absolute_targets(split, t)
    else:
        y = data.chunk_targets(split, t) if "chunk_factor" in split else split["actions"][t]
    return x, y

def make_dataset(split, batch_size, shuffle=False, seed=0, repeat=False, absolute=None):
    x, y = xy(split, absolute)
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(split["pair_index"]), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if repeat:   # NEW (B), --val-every: after batch, as models/pipeline.py
        ds = ds.repeat()
    return ds.prefetch(tf.data.AUTOTUNE)

def prepare_data(args, out):
    """Statistics (saved in `out`), both splits (tables only) and the actor's reference lines.
    Shared by main() and the section C check, so both run exactly this code."""
    root = Path(args.dataset_root)
    stats, quat_ref, keep_ranges, keep_hash = prepare_stats(
        root, out, args.canonical_quaternion, args.keep_ranges, args.chunk, args.history,
        rot6d=args.rot6d, norm=args.norm)   # NEW (A1), NEW (N1)
    splits = {s: data.load_split(s, root=root, stats=stats, quat_ref=quat_ref, with_frames=False,
                                 episodes=episodes_for(s, args.max_episodes, root),
                                 chunk=args.chunk, keep_ranges=keep_ranges, history=args.history,
                                 rot6d=args.rot6d,   # NEW (A1)
                                 history_steps=args.history_steps)   # NEW (history steps)
              for s in ("train", "val")}
    reference_logs = {}
    loss = LOSSES[args.loss][0]()   # NEW (experiment 3): the lines in the run's own loss
    if args.absolute in Z_LOSS:   # NEW (absolute): the same three lines, in the z-units of this loss
        lines = absolute_reference_huber(splits["train"], splits["val"], stats, loss)
        reference_logs = {f"val_action_output_loss_{who}": v for who, v in lines.items()}
    elif args.chunk:   # E8: stand-still, input-free mean train offset, constant velocity
        reference_logs["val_action_output_loss_standstill"] = standstill_huber(splits["val"], loss)
        reference_logs["val_action_output_loss_trainmean"] = trainmean_huber(splits["train"],
                                                                             splits["val"], loss)
        reference_logs["val_action_output_loss_constvel"] = constvel_huber(splits["val"], stats, loss)
    return root, stats, keep_hash, splits, reference_logs


# --- C: training ---
def main():
    args = parse_args()
    out = OUTPUTS / args.run_name
    if out.exists():
        raise SystemExit(f"{out} already exists: choose another --run-name")
    out.mkdir(parents=True)
    keras.utils.set_random_seed(args.seed)

    # same statistics, pairs and labels as scripts/train.py (train split only)
    root, stats, keep_hash, splits, reference_logs = prepare_data(args, out)
    train_split, val = splits["train"], splits["val"]
    # vis_every=1: no timeline here (no image); only the other schedule values are used
    schedule = check_schedule(len(train_split["pair_index"]), args.batch_size, args.epochs,
                              args.patience, 1, args.val_every)
    schedule.pop("vis_every_checks")

    state_dim, action_dim = data.feature_dims(root, args.rot6d)   # NEW (A1): 9 with 6D
    F = train_split.get("chunk_factor")   # E8 / NEW (absolute, R1-C): None without --chunk
    model = build_state_only_actor(state_dim, action_dim, args.hidden, action_chunk=args.chunk,
                                   history_dim=(state_dim + action_dim) * args.history_steps
                                   if args.history else 0,   # NEW (history steps): x K
                                   absolute=args.absolute, chunk_factor=F,   # NEW (absolute)
                                   bound=args.bound,                         # NEW (A3)
                                   tanh_output=args.tanh_output,             # NEW (A3b)
                                   split_groups=(stats["action_chunk"]["groups"]   # NEW (A4)
                                                 if args.split_paths else None))
    tanh_targets = {}
    if args.tanh_output:   # NEW (A3b): targets the tanh cannot reach (|a| >= 1)
        for s, split in (("train", train_split), ("val", val)):
            y = np.abs(data.chunk_absolute_targets(split, split["pair_index"]))
            tanh_targets[f"tanh_targets_outside_{s}_pct"] = float(100 * np.mean(y >= 1))
            print(f"--tanh-output: {tanh_targets[f'tanh_targets_outside_{s}_pct']:.4f} % of the {s} "
                  f"targets a_n(t+i) outside (-1, 1) (max |a| {y.max():.4f})")
    if args.bound is not None:   # NEW (A3): how much of the train target lies beyond the bound
        y_abs = np.abs(data.chunk_targets(train_split, train_split["pair_index"]))
        print(f"--bound {args.bound:g}: {100 * np.mean(y_abs > args.bound):.3f} % of the train "
              f"targets (option-C units) are beyond it (max {y_abs.max():.1f})")
    if args.absolute in ("skip", "skip-offset"):   # NEW (absolute): untrained R1 / R1-C = stand-still
        x_val = xy(val, args.absolute)[0]
        pred0 = model.predict(x_val, batch_size=1024, verbose=0)
        anchor0 = np.broadcast_to(x_val["anchor_input"][:, None], pred0.shape)
        if args.tanh_output:   # NEW (A3b): tanh(atanh(a)) = a only to float32 rounding
            err0 = float(np.abs(pred0.astype(np.float64) - anchor0).max())
            if err0 > 1e-6:
                raise SystemExit(f"--tanh-output: the untrained prediction is {err0:.2e} from a_n(t-1)")
            print(f"--tanh-output: untrained prediction = a_n(t-1) within {err0:.1e} on all "
                  f"{len(pred0)} val pairs (stand-still)")
        elif not np.array_equal(pred0, anchor0):
            raise SystemExit(f"--absolute {args.absolute}: the untrained prediction is not a_n(t-1) exactly")
        else:
            print(f"--absolute {args.absolute}: untrained prediction = a_n(t-1) exactly on all "
                  f"{len(pred0)} val pairs (stand-still)")
    monitor = MONITOR if new_mode(args) else MONITOR_E2
    # the actor loss of scripts/train.py (NEW (experiment 3): or L1, --loss);
    # NEW (absolute, R1-C): R0's loss on the absolute output, via the offsets
    loss_class, loss_fn = LOSSES[args.loss]
    huber = offset_loss(F) if args.absolute == "skip-offset" else keras.losses.huber
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=args.lr),
                  loss=offset_loss(F, loss_fn) if args.absolute == "skip-offset" else loss_class(),
                  # NEW (B): the exact per-pair Huber, as run_config.build_model (in the loss's units)
                  metrics=([keras.metrics.MeanMetricWrapper(huber, name="huber")]
                           + group_loss_metrics(args, F, stats, root)   # NEW (A4)
                           if new_mode(args) else None))

    cfg = {**vars(args), "model_type": "state_only", "encoder": "state_only",
           **tanh_targets,   # NEW (A3b): {} without --tanh-output
           "monitor": monitor, "params_total": int(model.count_params()),
           "n_train_pairs": int(len(train_split["pair_index"])),
           "n_val_pairs": int(len(val["pair_index"])),
           "train_episodes": np.unique(train_split["episode_index"]).tolist(),
           "val_episodes": np.unique(val["episode_index"]).tolist(),
           "state_dim": state_dim, "action_dim": action_dim,
           "tensorflow": tf.__version__, "git_commit": git_commit(),
           "started": datetime.now().isoformat(timespec="seconds")}
    cfg.update(   # NEW (B): the records of scripts/train.py that exist without a WM
        **reference_logs, **schedule,
        shuffle_order="repeat" if args.val_every else "keras_epochs",
        n_train_pairs_untrimmed=int(train_split["n_pairs_untrimmed"]),
        n_val_pairs_untrimmed=int(val["n_pairs_untrimmed"]),
        n_train_history_fallback=train_split.get("n_history_fallback"),
        n_val_history_fallback=val.get("n_history_fallback"),
        # NEW (history steps): per lag 1..K; None when K = 1 (no new key's content then)
        n_train_history_fallback_per_lag=train_split.get("n_history_fallback_per_lag"),
        n_val_history_fallback_per_lag=val.get("n_history_fallback_per_lag"),
        keep_ranges_sha256=keep_hash,
        train_skipped_episodes=train_split["skipped_episodes"],
        val_skipped_episodes=val["skipped_episodes"],
        keras=getattr(keras, "__version__", "unknown"))
    save_json(cfg, out / "config.json")
    print(f"run {args.run_name}: {cfg['params_total']:,} parameters, "
          f"{cfg['n_train_pairs']} train pairs, {cfg['n_val_pairs']} val pairs")

    run = wandb.init(project=WANDB_PROJECT, name=args.run_name, config=cfg, mode=args.wandb_mode)
    # order matters: the aliases and reference lines are in the logs before checkpointing
    new = new_mode(args)
    callbacks = [
        EpochTimer(),
        *([TrainingProgress(schedule["batches_per_check"], schedule["batches_per_epoch"]),
           AliasLogs(ALIASES), CheckMonitor(monitor)] if new else []),   # NEW (B)
        *([ConstantLogs(reference_logs)] if reference_logs else []),     # NEW (B): chunk only
        keras.callbacks.ModelCheckpoint(str(out / "best.weights.h5"), monitor=monitor, mode="min",
                                        save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor=monitor, mode="min",
                                      patience=schedule["patience_checks"], verbose=1),
        keras.callbacks.CSVLogger(str(out / "history.csv")),
        WandbLogger(run),
    ]
    t0 = time.time()
    history = model.fit(make_dataset(train_split, args.batch_size, shuffle=True, seed=args.seed,
                                     repeat=bool(args.val_every), absolute=args.absolute),
                        validation_data=make_dataset(val, args.batch_size, absolute=args.absolute),
                        epochs=schedule["max_checks"],
                        steps_per_epoch=args.val_every,   # None = one full pass per "epoch"
                        callbacks=callbacks, verbose=2)
    monitored = history.history[monitor]
    # best_epoch = index of the best check (= the real epoch for normal runs, as before)
    cfg.update(epochs_run=len(monitored), best_epoch=int(np.argmin(monitored)) + 1,
               train_time_min=round((time.time() - t0) / 60, 2))
    cfg["best_batch"] = cfg["best_epoch"] * schedule["batches_per_check"]
    cfg["best_epoch_equiv"] = cfg["best_batch"] / schedule["batches_per_epoch"]
    save_json(cfg, out / "config.json")

    # --- D: evaluate the BEST weights: normalised metrics + mm / degrees (same code as train.py) ---
    model.load_weights(str(out / "best.weights.h5"))
    predict = lambda split: model.predict(xy(split, args.absolute)[0], batch_size=1024, verbose=0)
    action_names = data.feature_names(root, args.rot6d)[1]   # NEW (A1)
    t = val["pair_index"]
    chunk_base = None
    if args.chunk:   # NEW (B): the chunk branch of models/evaluation.evaluate, + its baselines
        pred, anchor_n = predict(val), data.chunk_anchors(val, t)[0]
        if args.tanh_output:   # NEW (A3b): the absolute outputs, before the offset conversion
            out_abs, y_abs = np.abs(pred), np.abs(data.chunk_absolute_targets(val, t))
            if out_abs.max() > 1:
                raise SystemExit(f"--tanh-output: an output is {out_abs.max():.6f} (> 1)")
            tanh_metrics = {"tanh/max_abs_output": float(out_abs.max()),
                            "tanh/share_above_0.95": float(np.mean(out_abs > 0.95)),
                            "tanh/share_above_0.95_targets": float(np.mean(y_abs > 0.95))}
            print(f"--tanh-output: max |â| {out_abs.max():.6f}; share > 0.95: outputs "
                  f"{100 * tanh_metrics['tanh/share_above_0.95']:.3f} %, targets "
                  f"{100 * tanh_metrics['tanh/share_above_0.95_targets']:.3f} %")
        if args.absolute:   # NEW (absolute): back to option-C offsets, then B's metrics
            pred = data.absolute_to_offsets(pred, anchor_n, val["chunk_factor"])
        if args.bound is not None:   # NEW (A3): pred = the bounded change itself (option C)
            max_change = float(np.abs(pred).max())
            if max_change > args.bound * (1 + 1e-4):   # float32 round trip through ÷F, +a, -a, xF
                raise SystemExit(f"--bound {args.bound:g}: a predicted change is {max_change:.4f}")
            bound_metrics = {"bound/max_abs_change": max_change,
                             "bound/share_above_0.9c": float(np.mean(np.abs(pred) > 0.9 * args.bound))}
        true = data.chunk_targets(val, t)
        val_metrics = metrics.chunk_metrics(pred, true, anchor_n, stats, action_names)
        chunk_base = chunk_baseline_metrics(val, stats, root, args.rot6d)   # NEW (A1)
        save_json(chunk_base, out / "chunk_baselines.json")
        if args.absolute:   # NEW (absolute): x stand-still and the copycat check
            val_metrics.update(metrics.standstill_ratio(val_metrics, chunk_base["standstill"]))
            # NEW (A1): x stand-still in mm and degrees (the --rot6d comparison; the Huber
            # ratio above is in option-C 6D units then, not comparable with quaternion runs)
            val_metrics.update(metrics.standstill_ratio_physical(val_metrics, chunk_base["standstill"]))
            val_metrics.update(metrics.copycat_metrics(pred, true, anchor_n, stats, action_names))
        if args.bound is not None:   # NEW (A3)
            val_metrics.update(bound_metrics)
        if args.tanh_output:   # NEW (A3b)
            val_metrics.update(tanh_metrics)
    else:
        val_metrics = metrics.action_metrics(predict(val), val["actions"][t], stats,
                                             metrics.has_tissue_lift_layout(root), action_names)
    save_json(val_metrics, out / "val_metrics.json")
    run.summary.update({f"best/{k}": v for k, v in val_metrics.items()})
    run.summary.update({"best_epoch": cfg["best_epoch"], "best_batch": cfg["best_batch"],
                        "best_epoch_equiv": cfg["best_epoch_equiv"],
                        "train_time_min": cfg["train_time_min"]})
    unit = "check" if args.val_every else "epoch"
    print(f"\nbest {unit} {cfg['best_epoch']} of {cfg['epochs_run']} (batch {cfg['best_batch']}, "
          f"{cfg['best_epoch_equiv']:.2f} epochs)\n")
    if args.chunk:
        print(comparison_table(args.run_name, val_metrics, root, args.canonical_quaternion,
                               chunk_base, keep_hash, args.norm))   # NEW (N1)
    else:
        print(metrics.format_table({args.run_name: val_metrics}))

    smoke = args.max_episodes is not None
    # check_orientation_error loads its own splits (no chunk, history or keep ranges): old E2 only
    if not (new or args.keep_ranges):
        check_run(out, cfg, stats, predict, with_frames=False,
                  train_episodes=min(20, len(cfg["train_episodes"])),
                  val_episodes=args.max_episodes)
    else:
        print("\ncheck_orientation_error skipped (not chunk / history / keep-ranges aware yet)")

    if smoke:
        print("\nsmoke run (--max-episodes): not added to results.csv")
    else:
        metrics.append_results({"run_name": args.run_name, "dataset": root.name,
                                "encoder": "state_only",
                                "canonical_quaternion": args.canonical_quaternion,
                                "seed": args.seed, "chunk": args.chunk, "history": args.history,
                                "history_steps": args.history_steps,   # NEW (history steps)
                                "absolute": args.absolute,   # NEW (absolute)
                                "loss": args.loss,           # NEW (experiment 3)
                                "rot6d": args.rot6d,         # NEW (A1)
                                "bound": args.bound,         # NEW (A3)
                                "norm": args.norm,           # NEW (N1)
                                "tanh_output": args.tanh_output,   # NEW (A3b)
                                "split_paths": args.split_paths,   # NEW (A4)
                                "hidden": args.hidden,             # NEW (A4): the capacity control
                                "keep_ranges": Path(args.keep_ranges).name if args.keep_ranges else None,
                                "epochs": cfg["epochs_run"], "best_epoch": cfg["best_epoch"],
                                "val_every": args.val_every, "best_batch": cfg["best_batch"],
                                "train_time_min": cfg["train_time_min"], **val_metrics})
        print(f"\nadded a row to {metrics.RESULTS_CSV}")
    run.finish()


if __name__ == "__main__":
    main()
