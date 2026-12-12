"""Everything about a run folder outputs/<run>/: rebuilding a run, and writing its records.
Rebuilding: the backward-compatible readers of config.json (older runs lack newer keys and
get the value they were trained with), the run's own files (quaternion reference, keep
ranges) and build_model. Records: git_commit (saved in config.json) and save_json.
Setting up a new run: prepare_stats (the training-only statistics) and check_schedule
(--val-every). Shared by scripts/train.py (training and --eval-only),
scripts/train_state_only.py and the analysis scripts that reload saved weights. Moved here
from scripts/train.py on 2026-11-19 (refactor steps 3 and 4a) and 2026-11-23 (section E),
unchanged.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import data
from models.metrics import group_name
from models.simple_world_model.swm import build_actor_world_model
from models.state_only import offset_group_loss, offset_loss

# --- A: fixed choices needed to rebuild a run ---
# the action weight is fixed; the two world-model weights are only the DEFAULTS of
# --w-next-state / --w-next-image (and the values of runs saved before those options)
LOSS_WEIGHTS = {"action_output": 1.0, "next_state_output": 1.0, "next_image_output": 0.1}
DELTA_FLOOR_C = 0.25   # --state-delta: scale = max(median|Δ|, DELTA_FLOOR_C * mean|Δ|) per dim
CHUNK_FLOOR_C = 0.25   # --chunk: scale = max(median, CHUNK_FLOOR_C * mean) of each group's offset norm
# NEW (C2): --state-chunk uses the same rule and floor for the future-state offsets, and L1 on
#   them for every group, whatever the actor's --loss (decided 12-11: robust to endo360's bursts
#   and glitches; for a mostly still signal its optimum is "no move")
STATE_CHUNK_LOSS = "l1"
# --loss -> (compiled loss class, element-wise function with a mean over the last axis); huber =
# the actor loss of every run before experiment 3. Moved here from scripts/train_state_only.py
# (Phase 2), unchanged: scripts/train.py and build_model need it too.
LOSSES = {"huber": (keras.losses.Huber, keras.losses.huber),
          "l1": (keras.losses.MeanAbsoluteError, keras.losses.mae)}   # mae = mean_absolute_error
OUTPUTS = Path("outputs")
REPO = Path(__file__).resolve().parents[1]   # models/run_config.py -> the repo root


# --- B: readers of a run's config.json and files (defaults = older runs) ---
def freeze_label(cfg):
    if not cfg["freeze_encoder"]:
        r = run_backbone_lr_ratio(cfg)   # NEW (B3a): "ft-x0.1" = fine-tuned at 0.1 x lr (no space: also in default run names)
        return "trainable" if r == 1.0 else f"ft-x{r:g}"
    return f"frozen+last{cfg['unfreeze_last_n']}" if cfg["unfreeze_last_n"] else "frozen"

def dataset_root(cfg):
    """Runs saved before --dataset-root existed were all tissue lift. An absolute path inside
    the repo (the first STAR-IL runs, 2026-10-16/20) becomes the repo-relative one that every
    other run, baselines.json and the frame-cache manifest use: Path equality compares the
    spelling, not the folder. Scripts run from the repo root, so both name the same files."""
    root = Path(cfg.get("dataset_root", data.ROOT))
    if root.is_absolute() and root.is_relative_to(REPO):
        return root.relative_to(REPO)
    return root

def run_quat_ref(cfg, out):
    """The run's saved reference rotations, or None (runs before the option: raw signs)."""
    if not cfg.get("canonical_quaternion", False):
        return None
    return data.load_quat_reference(out / "quat_reference.json")

def run_keep_ranges(cfg, out):
    """The run's own copy of the keep-ranges file, checked against the saved hash;
    None for runs without --keep-ranges (and runs saved before the option)."""
    if not cfg.get("keep_ranges"):
        return None
    copy = out / "keep_ranges.csv"
    if data.file_sha256(copy) != cfg["keep_ranges_sha256"]:
        raise ValueError(f"{copy} does not match the hash in config.json")
    return data.load_keep_ranges(copy)

def episodes_for(split, max_episodes, root):
    """None = the whole split (read from the frame cache); else its first N episodes."""
    return None if max_episodes is None else data.get_split_episodes(split, root)[:max_episodes]

def loss_weights(cfg):
    """Runs saved before --w-next-state / --w-next-image used the LOSS_WEIGHTS defaults.
    NEW (C2): + one weight per future-state head (--w-state-groups, keyed by state group)."""
    w = {"action_output": LOSS_WEIGHTS["action_output"],
         "next_state_output": cfg.get("w_next_state", LOSS_WEIGHTS["next_state_output"]),
         "next_image_output": cfg.get("w_next_image", LOSS_WEIGHTS["next_image_output"])}
    if run_state_chunk(cfg):
        w.update({data.future_output_name(g): v for g, v in cfg["w_state_groups"].items()})
    return w

def run_history_dropout(cfg):
    """NEW (C1-drop): the share of training pairs whose actor history is set to 0; older runs: 0."""
    return cfg.get("history_dropout", 0.0)


def run_state_chunk(cfg):
    """NEW (C2): k of the future-state heads (--state-chunk); runs saved before it: None (off)."""
    return cfg.get("state_chunk")

def delta_factor(cfg, stats):
    """E7 runs: k = scale / std (see data.state_delta_factor); None for runs without
    --state-delta (and runs saved before the option)."""
    return data.state_delta_factor(stats) if cfg.get("state_delta", False) else None

def run_history(cfg):
    """History inputs on? Runs saved before --history: off."""
    return cfg.get("history", False)

def run_history_steps(cfg):
    """NEW (history steps): K one-step lags in the history input; runs saved before
    --history-steps (and runs without --history): 1."""
    return cfg.get("history_steps", 1)

def run_absolute(cfg):
    """NEW (Phase 2): the actor head ("skip-offset" = R1-C); runs saved before the option: None."""
    return cfg.get("absolute")

def run_loss(cfg):
    """NEW (Phase 2): the actor loss (a key of LOSSES); runs saved before the option: "huber"."""
    return cfg.get("loss", "huber")

def run_actor_img(cfg):
    """NEW (M2): the actor's image input ("flat" or "avg"); runs saved before the option: "flat"."""
    return cfg.get("actor_img", "flat")

def run_rot6d(cfg):
    """NEW (A1): action orientation as 6D? Runs saved before the option: off (quaternion).
    Every script that rebuilds a run passes THIS to the data functions (data.load_split's
    checks stop a script that forgets it)."""
    return cfg.get("rot6d", False)

def run_backbone_lr_ratio(cfg):
    """NEW (B3a): the backbone's learning rate as a ratio of --lr; runs saved before
    --backbone-lr-ratio: 1.0 (one Adam for every variable)."""
    return cfg.get("backbone_lr_ratio", 1.0)

def run_norm(cfg):
    """NEW (N1): the input normalisation (one of data.NORMS); runs saved before --norm: "zscore".
    (A rebuilt run reads offset/divisor from its own norm_stats.json; this is for records and
    for the checks that the file and the config agree.)"""
    return cfg.get("norm", "zscore")


# --- C: model, losses and metrics as compiled for training ---
def scaled_huber(factor):
    """Huber(next_state / k) = Huber(f, Δ / scale): next_state = state + k * f, so
    (pred - true) / k = f - Δ / scale. The loss on the change, with the s(t+1) target."""
    k = tf.constant(factor, tf.float32)
    def loss(y_true, y_pred):
        return keras.losses.huber(y_true / k, y_pred / k)
    return loss

def metric_name(feature):
    """A feature name as a Keras metric name: Keras would silently drop "[", "]", "." itself,
    so every run of other characters becomes one "_" here ("kuka_joint_pos[0]" ->
    "kuka_joint_pos_0") and the metric and its _copy line share exactly this name."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", feature).strip("_")

def state_dim_metrics(state_names):
    """One val metric per state dimension: the MSE of that dimension only, logged as
    (val_)next_state_output_mse_<name>. Keras averages metrics per SAMPLE, so the mean over
    dimensions = the per-sample MSE of next_state_output (= next_state_mse in val_metrics.json),
    not exactly the logged loss (an unweighted mean of batch means, see standstill_huber)."""
    names = [metric_name(n) for n in state_names]
    if len(set(names)) != len(names):
        raise ValueError(f"state names are not unique as metric names: {names}")
    def one(i, name):
        def fn(y_true, y_pred):
            return keras.ops.square(y_true[:, i] - y_pred[:, i])
        fn.__name__ = f"mse_{name}"
        return fn
    return [one(i, n) for i, n in enumerate(names)]

def build_model(cfg, stats):
    if stats["norm"] != run_norm(cfg):   # NEW (N1): the run's own stats, not another run's
        raise ValueError(f"norm_stats.json is {stats['norm']!r}, config.json {run_norm(cfg)!r}")
    state_dim, action_dim = data.feature_dims(dataset_root(cfg), run_rot6d(cfg))   # NEW (A1)
    factor = delta_factor(cfg, stats)
    # NEW (Phase 2): the actor head and loss. skip-offset: the absolute output, trained on the
    #   option-C offsets (offset_loss: (â - a) * F, a(t-1) cancels) with the run's loss; the
    #   logged "huber" metric is option-C Huber, as in every E8 run. Otherwise: LOSSES[loss]()
    #   on the target as before (huber = Huber(), the loss of every older run).
    absolute, (loss_class, loss_fn) = run_absolute(cfg), LOSSES[run_loss(cfg)]
    F = data.chunk_factor(stats) if absolute else None
    action_loss = offset_loss(F, loss_fn) if absolute else loss_class()
    action_huber = offset_loss(F) if absolute else keras.losses.huber
    model = build_actor_world_model(state_dim, action_dim,
                                    latent_dim=cfg["latent_dim"], encoder=cfg["encoder"],
                                    freeze_encoder=cfg["freeze_encoder"],
                                    unfreeze_last_n=cfg["unfreeze_last_n"],
                                    delta_factor=factor, action_chunk=cfg.get("chunk"),
                                    state_skip=cfg.get("state_skip", False),   # 1a; older runs: off
                                    state_layers=cfg.get("state_layers", 1),   # 1b; older runs: 1
                                    init_seed=cfg.get("seed", 0),   # 1b/1c: seeds of the extra layers
                                    wm_mixer_blocks=cfg.get("wm_mixer_blocks", 0),   # 1c; older runs: 0
                                    history_dim=(state_dim + action_dim) * run_history_steps(cfg) if run_history(cfg) else 0,
                                    absolute=absolute, chunk_factor=F,   # NEW (Phase 2)
                                    actor_img=run_actor_img(cfg),        # NEW (M2)
                                    state_chunk=None if not run_state_chunk(cfg) else
                                    {"factor": data.state_chunk_factor(stats),   # NEW (C2)
                                     "outputs": data.state_chunk_outputs(stats)},
                                    history_dropout=run_history_dropout(cfg))   # NEW (C1-drop)
    losses = {"action_output": action_loss,   # NEW (Phase 2): was keras.losses.Huber()
              "next_state_output": "mse" if factor is None else scaled_huber(factor),
              "next_image_output": "mse"}
    if run_state_chunk(cfg):   # NEW (C2): L1 on (ŝ - s) * F_s per group, s_n(t) cancels
        F_s = data.state_chunk_factor(stats)
        for name, dims in data.state_chunk_outputs(stats):
            losses[name] = offset_loss(F_s[:, dims], LOSSES[STATE_CHUNK_LOSS][1])
    model.compile(optimizer=make_optimizer(cfg, model),   # NEW (B3a): was Adam(lr) inline
                  loss=losses,
                  loss_weights=loss_weights(cfg),
                  # metrics only (no gradient): the exact per-pair actor Huber and image MSE (Keras
                  # logs the LOSS as an unweighted mean of batch means, see standstill_huber;
                  # metrics are averaged per sample) and the per-dimension state error
                  metrics={"action_output":
                           [keras.metrics.MeanMetricWrapper(action_huber, name="huber")]
                           + group_loss_metrics(cfg, stats, F, loss_fn),   # NEW (B1)
                           "next_state_output":
                           state_dim_metrics(data.feature_names(dataset_root(cfg))[0]),
                           "next_image_output":
                           [keras.metrics.MeanMetricWrapper(keras.losses.mse, name="mse")]})
    return model


def make_optimizer(cfg, model):
    """NEW (B3a): ratio 1.0 (the default, every older run) = one Adam(lr), as before.
    Otherwise two Adams in Keras' MultiOptimizer: the backbone's trainable variables (its conv
    kernels and biases; BatchNorm is frozen) at ratio x lr, every other variable at lr.
    - Not gradient scaling: Adam divides each update by the gradient's running size, so a
      gradient x 0.1 gives the same step. The learning rate itself must differ.
    - Selected by variable identity, not by a path regex: the backbone's variable paths carry
      no backbone prefix (e.g. "conv1_conv/kernel")."""
    ratio = run_backbone_lr_ratio(cfg)
    if ratio == 1.0:
        return keras.optimizers.Adam(learning_rate=cfg["lr"])
    backbone = {id(v) for v in model.get_layer(cfg["encoder"]).trainable_variables}
    backbone_adam = keras.optimizers.Adam(learning_rate=ratio * cfg["lr"])
    rest_adam = keras.optimizers.Adam(learning_rate=cfg["lr"])
    return keras.optimizers.MultiOptimizer(
        lambda v: backbone_adam if id(v) in backbone else rest_adam)


def group_loss_metrics(cfg, stats, F, loss_fn):
    """NEW (B1): as train_state_only.group_loss_metrics (A4), for skip-offset runs: the run's
    loss on each action group's dims, metrics only (no gradient, not in evaluate()); in
    history.csv as action_output_loss_<group> (e.g. ..._kuka_pose = L_pos, ..._kuka_pose_ori =
    L_rot). Σ (d_g / D) L_g = the action loss. Other runs: none (older runs: unchanged)."""
    if run_absolute(cfg) != "skip-offset":
        return []
    names = data.feature_names(dataset_root(cfg), run_rot6d(cfg))[1]
    return [keras.metrics.MeanMetricWrapper(offset_group_loss(F, dims, loss_fn),
                                            name="loss_" + group_name(names, dims).replace(".", "_"))
            for dims in stats["action_chunk"]["groups"]]


# --- D: writing a run's records ---
def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except OSError:
        return "unknown"

def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


# --- E: setting up a new run: its statistics and its evaluation schedule ---
# Moved here from scripts/train.py on 2026-11-23 (shared with scripts/train_state_only.py), unchanged.
def prepare_stats(root, out, canonical_quaternion=False, keep_ranges_path=None, chunk=None,
                  history=False, state_delta=False, rot6d=False, norm="zscore", state_chunk=None):
    """The run's training-only statistics, saved in the run folder `out`; never the test split.
    compute_norm_stats raises if the train split is incomplete: no fallback here.
    Returns (stats, quat_ref, keep_ranges, keep_hash); quat_ref / keep_ranges / keep_hash are
    None when the option is off.
    NEW (A1) rot6d: the action stats, chunk scale and history scale on the 6D action (the
    quaternion reference is still computed on quaternions: canonicalisation comes first).
    NEW (N1) norm: offset/divisor of the state and action (data.NORMS). The chunk scale is in raw
    units (unchanged); the history scale is in normalised units, so its numbers follow the norm
    (h(t) itself does not: the divisor cancels)."""
    root = Path(root)
    train_eps, _ = data.drop_missing_videos("train", data.get_split_episodes("train", root),
                                            root=root, verbose=False)
    # optional keep ranges: copied into the run (eval-only reads the copy, checked by hash);
    # used for every statistic below AND both splits' pairs
    keep_ranges, keep_hash = None, None
    if keep_ranges_path:
        shutil.copyfile(keep_ranges_path, out / "keep_ranges.csv")
        keep_hash = data.file_sha256(out / "keep_ranges.csv")
        keep_ranges = data.load_keep_ranges(out / "keep_ranges.csv")   # checked by the caller
    # optional canonical quaternion signs: reference from the full train split, saved
    # with the run, and used for the stats AND both splits (all through load_table)
    quat_ref = None
    if canonical_quaternion:
        quat_ref = data.compute_quat_reference(train_eps, root, keep_ranges)
        data.save_quat_reference(quat_ref, out / "quat_reference.json")
    stats = data.compute_norm_stats(train_eps, root, quat_ref, keep_ranges, rot6d, norm)
    if state_delta:   # E7: Δ scale from the full train split, like the norm stats
        stats["state_delta"] = data.compute_delta_scale(train_eps, root, quat_ref, DELTA_FLOOR_C,
                                                        keep_ranges)
    if chunk:   # E8: option-C chunk scale from the full train split, like the norm stats
        stats["action_chunk"] = data.compute_chunk_scale(train_eps, root, quat_ref, chunk,
                                                         CHUNK_FLOOR_C, keep_ranges, rot6d)
    if state_chunk:   # NEW (C2): future-state scale from the full train split, raw units
        stats["state_chunk"] = data.compute_state_chunk_scale(train_eps, root, quat_ref,
                                                              state_chunk, CHUNK_FLOOR_C,
                                                              keep_ranges)
    if history:   # history: per-dim std of h(t) over the full train split's pairs
        stats["history_scale"] = data.compute_history_scale(train_eps, root, stats, quat_ref,
                                                            chunk, keep_ranges, rot6d)
    data.save_norm_stats(stats, out / "norm_stats.json")
    return stats, quat_ref, keep_ranges, keep_hash

def checks(x_epochs, batches_per_epoch, val_every):
    """--val-every: a count in real epochs -> the number of checks (N batches each) it spans."""
    return int(np.ceil(x_epochs * batches_per_epoch / val_every))

def check_schedule(n_train_pairs, batch_size, epochs, patience, vis_every, val_every=None):
    """Evaluation schedule: one Keras "epoch" = one check. Normal runs: a check per real epoch.
    --val-every N: the passes repeated endlessly, cut into checks of N batches;
    --epochs/--patience/--vis-every converted from real epochs."""
    batches_per_epoch = int(np.ceil(n_train_pairs / batch_size))
    if val_every:
        batches_per_check = val_every
        max_checks, patience_checks, vis_every_checks = (
            checks(x, batches_per_epoch, val_every) for x in (epochs, patience, vis_every))
        print(f"--val-every {val_every}: {batches_per_epoch} batches per epoch -> "
              f"{max_checks} checks max (= {epochs} epochs), patience {patience_checks} "
              f"checks (= {patience} epochs), timeline every {vis_every_checks} checks")
    else:
        batches_per_check = batches_per_epoch
        max_checks, patience_checks, vis_every_checks = epochs, patience, vis_every
    return {"batches_per_epoch": batches_per_epoch, "batches_per_check": batches_per_check,
            "max_checks": max_checks, "patience_checks": patience_checks,
            "vis_every_checks": vis_every_checks}
