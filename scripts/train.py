"""File 2: train the actor-world model on the train split, validate on the val split.

- normalisation statistics from the TRAIN split only, saved with the run
- best weights chosen by the validation action loss (weights only, no model.keras)
- logs to TensorBoard (logs/<run>) and Weights & Biases, plus the GT/PRED timeline
- at the end, the best weights are evaluated on val with models/metrics.py (the same
  code as scripts/baselines.py), saved as JSON and appended to outputs/results.csv
The test split is never loaded.

  python -m scripts.train --run-name smoke --max-episodes 2 --epochs 2 --wandb-mode offline
  python -m scripts.train --run-name smoke --eval-only
  python -m scripts.train --run-name <run> --eval-only --eval-keep-ranges <file>   # other val pairs
  python -m scripts.train --dataset-root data/open_h/Surgical/jhu/imerse/star_il/star_il
  python -m scripts.train ... --w-next-state 0 --w-next-image 0   # world model off (actor only)
  python -m scripts.train ... --state-delta   # E7: WM state head predicts the change (skip)
  python -m scripts.train ... --state-skip    # 1a: state + zero-initialised Dense, MSE (starts = copy)
  python -m scripts.train ... --state-layers 3   # 1b: 3 hidden Dense(128) in the state head
  python -m scripts.train ... --wm-mixer-blocks 3   # 1c: 3 ConvMixer blocks in the WM branch
  python -m scripts.train ... --chunk 16      # E8: actor predicts 16 offsets from a(t-1)
  python -m scripts.train ... --keep-ranges configs/keep_ranges/star_il_tool_visible.csv
                                              # only the kept frames (pairs + statistics)
  python -m scripts.train ... --val-every 500 # one check (full val) every 500 train batches
  python -m scripts.train ... --history       # + [Δs(t), Δa(t-1)] as input to both branches
  python -m scripts.train ... --chunk 16 --absolute skip-offset --loss l1
                                              # Phase 2: the state-only R1-C + L1 actor head
  python -m scripts.train ... --augment       # Phase 3: augment the TRAINING frames (t and t+1)
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import wandb
from tensorflow import keras

from models import augment, data, metrics
from models.callbacks import (CheckMonitor, ConstantLogs, EpochTimer, StateGroupLogs,
                              TrainingProgress, WandbLogger, timeline_callback)
from models.encoders import ENCODERS
from models.evaluation import chunk_baseline_metrics, comparison_table, evaluate
from models.pipeline import make_dataset
from models.references import (constvel_huber, constvel_state_mse_per_dim, copy_frame_mse,
                               copy_state_mse, copy_state_mse_per_dim, glitch_thresholds,
                               standstill_huber, trainmean_huber)
from models.run_config import (LOSS_WEIGHTS, LOSSES, OUTPUTS, build_model, check_schedule,
                               dataset_root, delta_factor, episodes_for, freeze_label,
                               git_commit, loss_weights, metric_name, prepare_stats,
                               run_absolute, run_history, run_history_steps, run_keep_ranges, run_state_chunk, run_loss,
                               run_norm, run_quat_ref, run_rot6d, save_json)
from models.simple_world_model.swm import WM_MIXER_KERNEL

# --- 0: fixed choices (deliberately not command-line options) ---
# the loss weights (LOSS_WEIGHTS) live in models/run_config.py: rebuilding a run needs them
MONITOR = "val_action_output_loss"     # best checkpoint and early stopping (kept as in every
                                       # earlier run; the exact per-pair value is val_action_output_huber)
WANDB_PROJECT = "surgical-world-model"
# DELTA_FLOOR_C / CHUNK_FLOOR_C (the Δ and chunk scale floors) live in models/run_config.py
LOGS = Path("logs")


# --- A: command line ---
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", help="default: built from encoder, freeze, latent, seed, time")
    p.add_argument("--dataset-root", default=data.ROOT.as_posix(),
                   help="LeRobot dataset folder (default: tissue lift)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=10, help="early stopping, in epochs")
    p.add_argument("--latent-dim", type=lambda v: None if v.lower() == "none" else int(v),
                   default=512, help="512 or none")
    p.add_argument("--encoder", choices=ENCODERS, default="simple_cnn")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--unfreeze-last-n", type=int, default=0,
                   help="with --freeze-encoder: train the last N backbone layers again")
    p.add_argument("--max-episodes", type=int,
                   help="only the first N train and N val episodes (smoke test)")
    p.add_argument("--canonical-quaternion", action="store_true",
                   help="flip every quaternion label to the sign of the train mean rotation "
                        "(saved as quat_reference.json); off = the dataset's own signs")
    p.add_argument("--w-next-state", type=float, default=LOSS_WEIGHTS["next_state_output"],
                   help="loss weight of the next-state head (0 = no gradient from it)")
    p.add_argument("--w-next-image", type=float, default=LOSS_WEIGHTS["next_image_output"],
                   help="loss weight of the next-image head (0 = no gradient from it)")
    p.add_argument("--state-delta", action="store_true",
                   help="E7: state head predicts the change f, next_state = state + f (skip); "
                        "loss = Huber on Δ / scale (scale saved in norm_stats.json)")
    p.add_argument("--state-skip", action="store_true",
                   help="1a: next_state = state + Dense(...) zero-initialised (starts as "
                        "copy_state); loss stays MSE on the normalised next state")
    p.add_argument("--state-layers", type=int, default=1,
                   help="1b: hidden Dense(128, relu) layers in the WM state head (1 = original)")
    p.add_argument("--wm-mixer-blocks", type=int, default=0,
                   help="1c: residual ConvMixer blocks on the encoder map, WM branch only "
                        "(both heads; 0 = original; simple_cnn only)")
    p.add_argument("--chunk", type=int, default=None,
                   help="E8: actor predicts this many offsets a(t+i) - a(t-1), option-C scale "
                        "per step and group (saved in norm_stats.json); default: a(t) only")
    p.add_argument("--history", action="store_true",
                   help="history inputs: h(t) = [Δs(t), Δa(t-1)] / train std, to the actor and "
                        "the WM (scale saved in norm_stats.json); 0 where the earlier row is missing")
    p.add_argument("--history-steps", type=int, default=1,                # NEW (B1)
                   help="K: the history holds the K most recent one-step changes, lag by lag "
                        "(data.load_split history_steps; state-only A5); needs --history; "
                        "default 1 (as before)")
    p.add_argument("--history-dropout", type=float, default=0.0,         # NEW (C1-drop)
                   help="p: in training, the actor's whole history input is set to 0 on a share p "
                        "of pairs (no rescale; the WM keeps it; evaluation never drops); needs "
                        "--history; default 0 (as before)")
    p.add_argument("--state-chunk", type=int, default=None,              # NEW (C2)
                   help="k: one future-state head per state group, s(t+1..t+k), R1-C-style "
                        "(zero-initialised change ÷ F_s + s(t)), L1 on the option-C-style "
                        "offsets; F_s from the train split (norm_stats.json state_chunk); needs "
                        "--w-state-groups; the one-step head stays (its weight: --w-next-state)")
    p.add_argument("--w-state-groups", default=None,                     # NEW (C2)
                   help="loss weight of each future-state head, by state group, e.g. "
                        "kuka_joint_pos=0.3,endo360_joint_pos=0.3 (every group, none twice)")
    p.add_argument("--rot6d", action="store_true",                        # NEW (B1)
                   help="action orientation as 6D (first two columns of R) instead of the "
                        "quaternion, for the anchor, history, target, WM action input and "
                        "statistics (state-only A1); needs --chunk")
    p.add_argument("--absolute", choices=["skip-offset"], default=None,   # NEW (Phase 2)
                   help="needs --chunk: the state-only R1-C actor head, a(t-1) as an actor input, "
                        "output = a(t-1) + zero-initialised change ÷ F (absolute chunk), trained "
                        "on the option-C offsets")
    p.add_argument("--loss", choices=list(LOSSES), default="huber",       # NEW (Phase 2)
                   help="the actor loss (huber = every earlier run)")
    p.add_argument("--norm", choices=list(data.NORMS), default="zscore",  # NEW (N1)
                   help="state/action normalisation: zscore (mean/std, every earlier run) or "
                        "group-minmax (own mid-range, one half-range x 1.1 per group)")
    p.add_argument("--augment", action="store_true",                     # NEW (Phase 3)
                   help="augment the TRAINING frames t and t+1 with the same random zoom, "
                        "rotation and colour jitter (models/augment.py); val never")
    p.add_argument("--actor-img", choices=["flat", "avg"], default="flat",   # NEW (M2)
                   help="the actor's image input: flat = the 14x14x256 encoder map flattened "
                        "(every earlier run); avg = global average pooling of the map (256). "
                        "The WM branch always reads the flat map")
    p.add_argument("--keep-ranges", default=None,
                   help="CSV episode, first_visible, last_visible: use only those frames for "
                        "pairs and statistics (copied into the run folder, with its hash)")
    p.add_argument("--eval-keep-ranges", default=None,
                   help="with --eval-only: evaluate on the pairs of THIS keep-ranges file (the "
                        "run's own statistics), saved as val_metrics_keep_<file stem>.json")
    p.add_argument("--vis-every",type=int, default=5, help="timeline image every N epochs")
    p.add_argument("--val-every", type=int, default=None,
                   help="validate (full val split) every N training batches instead of once per "
                        "epoch; --epochs, --patience, --vis-every stay in real epochs")
    p.add_argument("--backbone-lr-ratio", type=float, default=1.0,   # NEW (B3a)
                   help="fine-tuned backbone (no --freeze-encoder): its learning rate = RATIO x "
                        "--lr, with its own Adam (MultiOptimizer); 1.0 = one Adam for everything")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    p.add_argument("--deterministic", action="store_true", help="deterministic TF ops (slower)")
    p.add_argument("--eval-only", action="store_true",
                   help="re-evaluate the saved best weights of outputs/<run-name> on val")
    args = p.parse_args()
    if args.unfreeze_last_n and not args.freeze_encoder:
        p.error("--unfreeze-last-n needs --freeze-encoder")
    if args.eval_only and not args.run_name:
        p.error("--eval-only needs --run-name")
    if args.w_next_state < 0 or args.w_next_image < 0:
        p.error("loss weights must be >= 0")
    if args.val_every is not None and args.val_every <= 0:
        p.error("--val-every must be a positive number of batches")
    if args.state_layers < 1:
        p.error("--state-layers must be >= 1")
    if args.wm_mixer_blocks < 0:
        p.error("--wm-mixer-blocks must be >= 0")
    if args.absolute and not args.chunk:   # NEW (Phase 2)
        p.error("--absolute needs --chunk")
    if args.history_steps < 1 or (args.history_steps > 1 and not args.history):   # NEW (B1)
        p.error("--history-steps K needs --history and K >= 1")
    if not 0.0 <= args.history_dropout < 1.0 or (args.history_dropout > 0 and not args.history):
        p.error("--history-dropout p needs --history and 0 <= p < 1")   # NEW (C1-drop)
    if args.state_chunk is not None or args.w_state_groups is not None:   # NEW (C2)
        if args.state_chunk is None or args.w_state_groups is None:
            p.error("--state-chunk and --w-state-groups go together")
        if args.state_chunk < 1:
            p.error("--state-chunk k needs k >= 1")
        groups = list(data.state_groups(data.feature_names(Path(args.dataset_root))[0]))
        try:
            pairs = [kv.split("=") for kv in args.w_state_groups.split(",")]
            weights = {g.strip(): float(v) for g, v in pairs}
        except ValueError:
            p.error(f"--w-state-groups: 'group=weight,...', got {args.w_state_groups!r}")
        if sorted(weights) != sorted(groups) or len(pairs) != len(weights):
            p.error(f"--w-state-groups needs each state group once: {groups}")
        if min(weights.values()) < 0:
            p.error("--w-state-groups: weights must be >= 0")
        args.w_state_groups = {g: weights[g] for g in groups}   # saved as a dict in config.json
    if args.rot6d and not args.chunk:   # NEW (B1): as train_state_only.py (A1)
        p.error("--rot6d needs --chunk (A1 is defined on the chunk actor)")
    if args.actor_img != "flat" and args.encoder != "simple_cnn":   # NEW (M2)
        p.error("--actor-img avg needs the spatial map of simple_cnn (backbones are already pooled)")
    if args.backbone_lr_ratio <= 0:   # NEW (B3a)
        p.error("--backbone-lr-ratio must be > 0")
    if args.backbone_lr_ratio != 1.0 and (args.freeze_encoder or args.encoder == "simple_cnn"):
        p.error("--backbone-lr-ratio needs a trainable pretrained backbone (no --freeze-encoder, "
                "not simple_cnn)")
    if args.state_skip and args.state_delta:
        p.error("--state-skip and --state-delta are two different state heads: choose one")
    # keep-ranges files are checked here, before the run folder exists
    if args.eval_keep_ranges and not args.eval_only:
        p.error("--eval-keep-ranges needs --eval-only (use --keep-ranges for training)")
    for flag, path in (("--keep-ranges", args.keep_ranges), ("--eval-keep-ranges", args.eval_keep_ranges)):
        if path and not Path(path).is_file():
            p.error(f"{flag}: {path} not found")
    if args.keep_ranges and not args.eval_only:   # exactly train + val of this dataset
        try:
            data.check_keep_ranges(data.load_keep_ranges(args.keep_ranges), Path(args.dataset_root))
        except ValueError as e:
            p.error(f"--keep-ranges: {e}")
    return args


# --- B: helpers (the --val-every schedule: run_config.check_schedule) ---
def log_tensorboard(val_metrics, log_dir, step):
    """Final metrics of the best weights, same names as results.csv ("extra/..." its own group)."""
    with tf.summary.create_file_writer(str(Path(log_dir) / "best_val")).as_default():
        for k, v in val_metrics.items():
            tf.summary.scalar(k, v, step=step)


# --- C: training ---
def train(args):
    run_name = args.run_name or (f"{args.encoder}-{freeze_label(vars(args))}-lat{args.latent_dim}"
                                 f"-s{args.seed}-{datetime.now():%Y%m%d-%H%M}")
    out, log_dir = OUTPUTS / run_name, LOGS / run_name
    if out.exists():
        raise SystemExit(f"{out} already exists: choose another --run-name")
    out.mkdir(parents=True)

    # reproducibility: Python, NumPy and TensorFlow seeds (+ the tf.data shuffle seed)
    keras.utils.set_random_seed(args.seed)
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()

    # data: training-only statistics (keep ranges, quaternion reference, norm stats, Δ / chunk /
    # history scales), saved with the run; never the test split (run_config.prepare_stats)
    root = Path(args.dataset_root)
    stats, quat_ref, keep_ranges, keep_hash = prepare_stats(
        root, out, args.canonical_quaternion, args.keep_ranges, args.chunk, args.history,
        args.state_delta, rot6d=args.rot6d,   # NEW (B1)
        state_chunk=args.state_chunk,         # NEW (C2)
        norm=args.norm)   # keep ranges checked in parse_args; NEW (N1) norm
    train_split = data.load_split("train", root=root, stats=stats, quat_ref=quat_ref,
                                  episodes=episodes_for("train", args.max_episodes, root),
                                  chunk=args.chunk, keep_ranges=keep_ranges, history=args.history,
                                  absolute=bool(args.absolute),   # NEW (Phase 2)
                                  rot6d=args.rot6d, history_steps=args.history_steps,   # NEW (B1)
                                  state_chunk=bool(args.state_chunk))                   # NEW (C2)
    val = data.load_split("val", root=root, stats=stats, quat_ref=quat_ref,
                          episodes=episodes_for("val", args.max_episodes, root), chunk=args.chunk,
                          keep_ranges=keep_ranges, history=args.history,
                          absolute=bool(args.absolute),
                          rot6d=args.rot6d, history_steps=args.history_steps,   # NEW (B1)
                          state_chunk=bool(args.state_chunk))                   # NEW (C2)

    # evaluation schedule: one Keras "epoch" = one check (run_config.check_schedule; shuffle
    # order: see below)
    schedule = check_schedule(len(train_split["pair_index"]), args.batch_size, args.epochs,
                              args.patience, args.vis_every, args.val_every)
    batches_per_epoch, batches_per_check, max_checks, patience_checks, vis_every_checks = (
        schedule[k] for k in ("batches_per_epoch", "batches_per_check", "max_checks",
                              "patience_checks", "vis_every_checks"))
    # shuffle order: every new iterator draws the next reshuffle. Normal epochs: Keras 3.15
    # creates two iterators between epochs and uses only the second (shuffles #1, #3, #5...,
    # "keras_epochs"); .repeat() uses every one (#1, #2, #3..., "repeat"). So epoch 1 is
    # identical to old runs (checked bitwise: scripts/analysis/check_val_every_weights.py), later
    # epochs see a different but equally random order.
    train_ds = make_dataset(train_split, args.batch_size, shuffle=True, seed=args.seed,
                            repeat=bool(args.val_every), augment=args.augment)   # NEW (Phase 3)
    val_ds = make_dataset(val, args.batch_size, shuffle=False)   # never augmented

    # model + full configuration, saved before training starts
    cfg = {k: v for k, v in vars(args).items() if k != "eval_only"}
    cfg["run_name"] = run_name
    model = build_model(cfg, stats)
    factor = delta_factor(cfg, stats)
    # reference lines for the state branch, flat in every epoch's logs and saved in config.json:
    # copy_state (every run; 1a: the untrained --state-skip model) and, for E7, f = 0
    reference_logs = {"val_next_state_output_loss_copy": copy_state_mse(val)}
    # the image branch's reference: copy_frame (one pass over the val frames, in chunks)
    reference_logs["val_next_image_output_loss_copyframe"] = copy_frame_mse(val)
    print(f"copy_frame val image MSE: {reference_logs['val_next_image_output_loss_copyframe']:.6g}")
    # copy_state per state dimension, next to the per-dimension val metrics (same names)
    state_names = data.feature_names(root)[0]
    copy_dim = copy_state_mse_per_dim(val)
    for name, value in zip(state_names, copy_dim):
        reference_logs[f"val_next_state_output_mse_{metric_name(name)}_copy"] = float(value)
    # per state group (data.state_groups): copy_state and constant velocity, next to the
    # group curves of StateGroupLogs (the mean of the group's per-dim values)
    groups = data.state_groups(state_names)
    constvel_dim, n_fallback = constvel_state_mse_per_dim(val, keep_ranges)
    for g, dims in groups.items():
        reference_logs[f"val_next_state_{metric_name(g)}_mse_copy"] = float(copy_dim[dims].mean())
        reference_logs[f"val_next_state_{metric_name(g)}_mse_constvel"] = float(constvel_dim[dims].mean())
    glitch_thr = glitch_thresholds(train_split)   # for the glitch report of the final evaluation
    if args.chunk:   # E8: the actor's reference lines, in the loss units:
        # stand-still (offsets 0), the input-free mean train offset and constant velocity
        # NEW (Phase 2): in the run's own loss (--loss; huber = Huber(), as before). Also right for
        #   --absolute: its loss is on the option-C offsets, where these lines are measured
        line_loss = LOSSES[args.loss][0]()
        reference_logs["val_action_output_loss_standstill"] = standstill_huber(val, line_loss)
        reference_logs["val_action_output_loss_trainmean"] = trainmean_huber(train_split, val, line_loss)
        reference_logs["val_action_output_loss_constvel"] = constvel_huber(val, stats, line_loss)
    if factor is not None:
        reference_logs["val_next_state_output_loss_zero"] = metrics.state_delta_metrics(
            val["states"][val["pair_index"]], val["states"][val["pair_index"]],
            val["states"][val["pair_index"] + 1], factor)["next_state_delta_huber_zero"]
    if args.state_chunk:   # NEW (C2): each future-state head's lines, in its loss units (L1)
        lines = metrics.state_chunk_metrics(
            {name: np.zeros((len(val["pair_index"]), args.state_chunk, len(dims)))
             for name, dims in val["state_chunk_outputs"]},   # (no model: only the lines are kept)
            val, stats, data.prev_in_window(val, keep_ranges))
        for name, _ in val["state_chunk_outputs"]:
            g = name[len("future_"):]
            for w in ("copy", "constvel"):
                reference_logs[f"val_{name}_loss_{w}"] = lines[f"state_chunk/{g}/mean/{w}_l1"]
            print(f"{name}: val L1 copy {reference_logs[f'val_{name}_loss_copy']:.4f}, "
                  f"constvel {reference_logs[f'val_{name}_loss_constvel']:.4f}")
    cfg.update(**reference_logs)
    if args.state_skip:   # 1a: before any training, the state head must be exactly copy_state
        inputs, _ = next(iter(val_ds))
        pred_state = model(inputs, training=False)[1].numpy()
        gap = float(np.max(np.abs(pred_state - inputs["state_input"].numpy())))
        print(f"state skip check: max |next_state - state_input| = {gap} (must be 0)")
        if gap != 0.0:
            raise AssertionError(f"untrained --state-skip model is not copy_state (gap {gap})")
    if args.state_chunk:   # NEW (C2): before any training, each future head must be copy exactly
        inputs, _ = next(iter(val_ds))
        out_ = dict(zip(model.output_names, model(inputs, training=False)))
        s_now = inputs["state_input"].numpy()
        for name, dims in val["state_chunk_outputs"]:
            pred = out_[name].numpy()
            if not np.array_equal(pred, np.broadcast_to(s_now[:, None, dims], pred.shape)):
                raise SystemExit(f"--state-chunk: the untrained {name} is not s_n(t) exactly")
        print(f"--state-chunk: untrained future heads = s_n(t) exactly on the first val batch "
              f"({len(s_now)} pairs x {args.state_chunk} steps)")
    if args.absolute:   # NEW (Phase 2): before any training, the actor must be stand-still exactly
        inputs, _ = next(iter(val_ds))
        pred_action = model(inputs, training=False)[0].numpy()
        anchor = inputs["anchor_input"].numpy()[:, None]
        if not np.array_equal(pred_action, np.broadcast_to(anchor, pred_action.shape)):
            raise SystemExit("--absolute: the untrained actor is not a_n(t-1) exactly")
        print(f"--absolute: untrained actor = a_n(t-1) exactly on the first val batch "
              f"({len(anchor)} pairs x {pred_action.shape[1]} steps)")
    cfg.update(
        freeze=freeze_label(cfg), monitor=MONITOR, loss_weights=loss_weights(cfg),
        wm_mixer_kernel=WM_MIXER_KERNEL,   # 1c: fixed in swm.py, recorded with every run
        augment_config=augment.CONFIG if args.augment else None,   # NEW (Phase 3): the fixed values
        params_total=int(model.count_params()),
        params_trainable=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        n_train_pairs=int(len(train_split["pair_index"])), n_val_pairs=int(len(val["pair_index"])),
        n_train_pairs_untrimmed=int(train_split["n_pairs_untrimmed"]),
        n_val_pairs_untrimmed=int(val["n_pairs_untrimmed"]),
        batches_per_epoch=batches_per_epoch, batches_per_check=batches_per_check,
        max_checks=max_checks, patience_checks=patience_checks,
        vis_every_checks=vis_every_checks,
        shuffle_order="repeat" if args.val_every else "keras_epochs",
        n_val_constvel_fallback=n_fallback,   # pairs without s(t-1) in the kept window: copy
        # history: pairs whose Δs / Δa is 0 because the earlier row is missing (None: off)
        n_train_history_fallback=train_split.get("n_history_fallback"),
        n_val_history_fallback=val.get("n_history_fallback"),
        glitch_threshold=glitch_thr.tolist(),  # per state dim, normalised (references.GLITCH_G x train p99 |Δ|)
        keep_ranges_sha256=keep_hash,
        train_episodes=np.unique(train_split["episode_index"]).tolist(),
        val_episodes=np.unique(val["episode_index"]).tolist(),
        train_skipped_episodes=train_split["skipped_episodes"],
        val_skipped_episodes=val["skipped_episodes"],
        state_dim=data.feature_dims(root, args.rot6d)[0],   # NEW (B1): 9 action dims with 6D
        action_dim=data.feature_dims(root, args.rot6d)[1],
        tensorflow=tf.__version__, keras=getattr(keras, "__version__", "unknown"),
        git_commit=git_commit(), started=datetime.now().isoformat(timespec="seconds"))
    save_json(cfg, out / "config.json")
    print(f"run {run_name}: {cfg['params_total']:,} parameters "
          f"({cfg['params_trainable']:,} trainable), {cfg['n_train_pairs']} train pairs, "
          f"{cfg['n_val_pairs']} val pairs")

    run = wandb.init(project=WANDB_PROJECT, name=run_name, config=cfg, mode=args.wandb_mode)
    callbacks = [
        EpochTimer(),
        TrainingProgress(batches_per_check, batches_per_epoch),
        CheckMonitor(MONITOR),
        ConstantLogs(reference_logs),
        StateGroupLogs({metric_name(g): [metric_name(state_names[i]) for i in dims]
                        for g, dims in groups.items()}),
        keras.callbacks.ModelCheckpoint(str(out / "best.weights.h5"), monitor=MONITOR, mode="min",
                                        save_best_only=True, save_weights_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor=MONITOR, mode="min", patience=patience_checks,
                                      verbose=1),
        keras.callbacks.CSVLogger(str(out / "history.csv")),
        keras.callbacks.TensorBoard(log_dir=str(log_dir)),
        timeline_callback(val, run, log_dir, vis_every_checks, root),
        WandbLogger(run),
    ]
    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=max_checks,
                        steps_per_epoch=args.val_every,   # None = one full pass per "epoch"
                        callbacks=callbacks, verbose=2)
    train_time_min = (time.time() - t0) / 60

    # --- D: evaluate the BEST weights with the same metrics as the baselines ---
    model.load_weights(str(out / "best.weights.h5"))
    val_metrics = evaluate(model, val, stats, args.batch_size, root, factor, keep_ranges, glitch_thr,
                           rot6d=args.rot6d)   # NEW (B1)
    chunk_base = chunk_baseline_metrics(val, stats, root, args.rot6d) if args.chunk else None
    if chunk_base is not None:
        save_json(chunk_base, out / "chunk_baselines.json")
    if args.absolute:   # NEW (Phase 2): x stand-still per step (copycat/...: in evaluate)
        val_metrics.update(metrics.standstill_ratio(val_metrics, chunk_base["standstill"]))
    monitored = history.history[MONITOR]
    # best_epoch = index of the best check (= the real epoch for normal runs, as before)
    cfg.update(epochs_run=len(monitored), best_epoch=int(np.argmin(monitored)) + 1,
               train_time_min=round(train_time_min, 2))
    cfg["best_batch"] = cfg["best_epoch"] * batches_per_check
    cfg["best_epoch_equiv"] = cfg["best_batch"] / batches_per_epoch
    save_json(cfg, out / "config.json")
    save_json(val_metrics, out / "val_metrics.json")
    log_tensorboard(val_metrics, log_dir, cfg["best_epoch"])
    run.summary.update({f"best/{k}": v for k, v in val_metrics.items()})
    run.summary.update({"best_epoch": cfg["best_epoch"], "best_batch": cfg["best_batch"],
                        "best_epoch_equiv": cfg["best_epoch_equiv"],
                        "train_time_min": cfg["train_time_min"]})

    unit = "check" if args.val_every else "epoch"
    print(f"\nbest {unit} {cfg['best_epoch']} of {cfg['epochs_run']} (batch {cfg['best_batch']}, "
          f"{cfg['best_epoch_equiv']:.2f} epochs), training {train_time_min:.1f} min\n")
    print(comparison_table(run_name, val_metrics, root, args.canonical_quaternion, chunk_base,
                           keep_hash, args.norm))   # NEW (N1)
    if args.max_episodes is None:
        metrics.append_results({"run_name": run_name, "dataset": root.name,
                                "encoder": args.encoder,
                                "canonical_quaternion": args.canonical_quaternion,
                                "freeze": cfg["freeze"], "seed": args.seed,
                                "latent_dim": args.latent_dim,
                                "w_next_state": args.w_next_state,
                                "w_next_image": args.w_next_image,
                                "state_delta": args.state_delta, "state_skip": args.state_skip,
                                "state_layers": args.state_layers,
                                "wm_mixer_blocks": args.wm_mixer_blocks,
                                "chunk": args.chunk, "history": args.history,
                                "absolute": args.absolute, "loss": args.loss,   # NEW (Phase 2)
                                "norm": args.norm,                              # NEW (N1)
                                "augment": args.augment,                        # NEW (Phase 3)
                                "actor_img": args.actor_img,                    # NEW (M2)
                                "rot6d": args.rot6d,                            # NEW (B1)
                                "history_steps": args.history_steps,            # NEW (B1)
                                "history_dropout": args.history_dropout,        # NEW (C1-drop)
                                "state_chunk": args.state_chunk,                # NEW (C2)
                                "backbone_lr_ratio": args.backbone_lr_ratio,    # NEW (B3a)
                                "keep_ranges": Path(args.keep_ranges).name if args.keep_ranges else None,
                                "epochs": cfg["epochs_run"],
                                "best_epoch": cfg["best_epoch"],
                                "val_every": args.val_every, "best_batch": cfg["best_batch"],
                                "train_time_min": cfg["train_time_min"], **val_metrics})
        print(f"\nadded a row to {metrics.RESULTS_CSV}")
    else:
        print("\nsmoke run (--max-episodes): not added to results.csv")
    run.finish()


# --- E: re-evaluate a finished run with ITS saved statistics ---
def eval_only(args):
    out = OUTPUTS / args.run_name
    cfg = json.loads((out / "config.json").read_text())
    stats = data.load_norm_stats(out / "norm_stats.json")
    root = dataset_root(cfg)
    quat_ref = run_quat_ref(cfg, out)
    keep_ranges = run_keep_ranges(cfg, out)        # None: untrimmed (and older runs)
    keep_hash = cfg.get("keep_ranges_sha256")
    # glitch thresholds from the run's own train split (tables only), as in train(); always the
    # run's keep ranges, also with --eval-keep-ranges (older runs did not save them)
    train_tables = data.load_split("train", root=root, stats=stats, quat_ref=quat_ref,
                                   episodes=episodes_for("train", cfg["max_episodes"], root),
                                   chunk=cfg.get("chunk"), keep_ranges=keep_ranges,
                                   with_frames=False, rot6d=run_rot6d(cfg))   # NEW (B1)
    glitch_thr = glitch_thresholds(train_tables)
    if args.eval_keep_ranges:   # other pairs, same weights and statistics (nothing recomputed)
        keep_ranges = data.load_keep_ranges(args.eval_keep_ranges)
        keep_hash = data.file_sha256(args.eval_keep_ranges)
        data.check_keep_ranges(keep_ranges, root)
    val = data.load_split("val", root=root, stats=stats, quat_ref=quat_ref,
                          episodes=episodes_for("val", cfg["max_episodes"], root),
                          chunk=cfg.get("chunk"),   # runs before E8: no "chunk" key
                          keep_ranges=keep_ranges, history=run_history(cfg),
                          absolute=bool(run_absolute(cfg)),   # NEW (Phase 2); older runs: off
                          history_steps=run_history_steps(cfg),   # NEW (history steps); older: 1
                          rot6d=run_rot6d(cfg),                   # NEW (B1); older runs: off
                          state_chunk=bool(run_state_chunk(cfg)))   # NEW (C2); older runs: off
    model = build_model(cfg, stats)
    model.load_weights(str(out / "best.weights.h5"))
    val_metrics = evaluate(model, val, stats, cfg["batch_size"], root, delta_factor(cfg, stats),
                           keep_ranges, glitch_thr, rot6d=run_rot6d(cfg))   # NEW (B1)
    chunk_base = (chunk_baseline_metrics(val, stats, root, run_rot6d(cfg)) if cfg.get("chunk")
                  else None)
    if run_absolute(cfg):   # NEW (Phase 2): as in train()
        val_metrics.update(metrics.standstill_ratio(val_metrics, chunk_base["standstill"]))
    model_mse, copy_mse = val_metrics["next_state_mse"], val_metrics["next_state_mse_copy"]
    copy_line = (f"next_state_mse: model {model_mse:.3g} vs copy_state {copy_mse:.3g} "
                 f"(model / copy = {model_mse / copy_mse:.2f})")
    for g in data.state_groups(data.feature_names(root)[0]):
        k = f"state_group/{metric_name(g)}"
        copy_line += "\n" + " ".join(
            f"{g} {who}: model / copy = {val_metrics[f'{k}/model_mse{sfx}'] / val_metrics[f'{k}/copy_mse{sfx}']:.3f}, "
            f"constvel / copy = {val_metrics[f'{k}/constvel_mse{sfx}'] / val_metrics[f'{k}/copy_mse{sfx}']:.3f};"
            for who, sfx in (("all pairs", ""), ("no glitch", "_noglitch")))
    if args.eval_keep_ranges:   # its own JSON: val_metrics*.json of the run stay untouched
        path = out / f"val_metrics_keep_{Path(args.eval_keep_ranges).stem}.json"
        save_json({"keep_ranges": args.eval_keep_ranges, "keep_ranges_sha256": keep_hash,
                   "n_val_pairs": int(len(val["pair_index"])),
                   "n_val_pairs_untrimmed": int(val["n_pairs_untrimmed"]),
                   "metrics": val_metrics, "chunk_baselines": chunk_base}, path)
        print(comparison_table(f"{args.run_name} (keep ranges)", val_metrics, root,
                               quat_ref is not None, chunk_base, keep_hash, run_norm(cfg)))
        print(f"\n{copy_line}")
        print(f"saved {path}")
        return
    save_json(val_metrics, out / "val_metrics_reeval.json")
    print(comparison_table(f"{args.run_name} (re-eval)", val_metrics, root, quat_ref is not None,
                           chunk_base, keep_hash, run_norm(cfg)))   # NEW (N1)
    print(f"\n{copy_line}")

    saved = out / "val_metrics.json"
    if saved.exists():
        before = json.loads(saved.read_text())
        common = before.keys() & val_metrics.keys()   # metric names changed over time
        diff = max(abs(before[k] - val_metrics[k]) for k in common)
        print(f"\nlargest difference from val_metrics.json: {diff:.2e}")


if __name__ == "__main__":
    args = parse_args()
    if args.eval_only:
        eval_only(args)
    else:
        train(args)
