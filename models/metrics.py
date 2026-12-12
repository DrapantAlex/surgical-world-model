"""Shared validation metrics, used by scripts/baselines.py AND scripts/train.py.

Both scripts call these same functions, so a trivial baseline and a trained
model are always measured in exactly the same way. Inputs are in normalised
units (what the model sees); physical errors are computed after un-normalising
with the run's training statistics.
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from models import rotation   # NEW (A1): 6D -> degrees (Gram-Schmidt, evaluation only)
from models.data import chunk_scale_per_dim, quaternion_starts, rot6d_starts, unnormalise

# --- A: units and layout of the 16-D state / action vectors (tissue lift ONLY) ---
POSITION_TO_MM = 1000.0          # ASSUMPTION: positions in the dataset are in metres
HUBER_DELTA = 1.0                # default of keras.losses.Huber(), used in training
ARMS = {"psm1": 0, "psm2": 8}    # where each arm starts in the 16-D vector
POS, QUAT, JAW = slice(0, 3), slice(3, 7), 7   # inside one arm: [x y z | qx qy qz qw | jaw]
RESULTS_CSV = Path("outputs/results.csv")
TISSUE_LIFT = "srt_tissue_lift"  # the only dataset whose layout is known (see ARMS)

# Core metrics: normalised units, the SAME names for every dataset (logs, TensorBoard,
# results.csv). Physical errors are extras, under EXTRA, and exist for tissue lift only.
CORE_METRICS = ("action_mse", "action_huber", "next_state_mse", "next_image_mse")
EXTRA = "extra/"
PER_DIM = "per_dim/"   # one MSE per vector dimension, named from info.json (every dataset)


# TODO: replace with an explicit per-dataset layout config (which slices are
# position / quaternion / jaw, per arm), instead of recognising tissue lift by name.
def has_tissue_lift_layout(root):
    """True only for tissue lift, the one dataset whose ARMS / POS / QUAT / JAW
    layout is known: only then are the physical "extra/" metrics computed."""
    return Path(root).name == TISSUE_LIFT


# --- B: errors in normalised units (the same formulas as the training losses) ---
def huber_per_element(pred, true, delta=HUBER_DELTA):
    """keras.losses.Huber per element: 0.5*e^2 for |e| <= delta, delta*(|e| - delta/2) above."""
    err = np.abs(np.asarray(pred, np.float64) - true)
    small = np.minimum(err, delta)
    return 0.5 * small ** 2 + delta * (err - small)

def huber(pred, true, delta=HUBER_DELTA):
    return float(np.mean(huber_per_element(pred, true, delta)))

def mse(pred, true):
    return float(np.mean((np.asarray(pred, np.float64) - true) ** 2))

def per_dim_mse(pred, true, names, prefix):
    """MSE of each dimension separately: {"per_dim/<prefix>_mse/<name>": value}.
    In normalised units ~1.0 = no better than the train mean for that dimension."""
    err = np.mean((np.asarray(pred, np.float64) - true) ** 2, axis=0)   # (D,): mean over samples
    return {f"{PER_DIM}{prefix}_mse/{name}": float(e) for name, e in zip(names, err)}

class ImageMSE:
    """Image MSE added up batch by batch, so a whole split never exists as float."""
    def __init__(self):
        self.sum, self.count = 0.0, 0

    def update(self, pred, true):
        diff = np.asarray(pred, np.float32) - true
        self.sum += float(np.sum(diff * diff, dtype=np.float64))
        self.count += diff.size

    def result(self):
        return self.sum / self.count


# --- C: errors in physical units ---
def quaternion_angle_deg(q_pred, q_true):
    """Angle (degrees) of the rotation between two orientations.
    Both are scaled to unit length first; |dot| makes q and -q the same rotation."""
    q1 = q_pred / np.maximum(np.linalg.norm(q_pred, axis=-1, keepdims=True), 1e-12)
    q2 = q_true / np.maximum(np.linalg.norm(q_true, axis=-1, keepdims=True), 1e-12)
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))

def physical_errors(pred_raw, true_raw, prefix):
    """Mean position (mm), rotation (deg) and jaw (raw units) error, per arm and both arms."""
    out, per_arm = {}, {"pos_mm": [], "rot_deg": [], "jaw_raw": []}
    for arm, s in ARMS.items():
        p = np.asarray(pred_raw[:, s:s + 8], np.float64)
        t = np.asarray(true_raw[:, s:s + 8], np.float64)
        errors = {"pos_mm": np.linalg.norm(p[:, POS] - t[:, POS], axis=1) * POSITION_TO_MM,
                  "rot_deg": quaternion_angle_deg(p[:, QUAT], t[:, QUAT]),
                  "jaw_raw": np.abs(p[:, JAW] - t[:, JAW])}
        for name, e in errors.items():
            out[f"{EXTRA}{prefix}_{name}_{arm}"] = float(e.mean())
            per_arm[name].append(e)
    for name, es in per_arm.items():
        out[f"{EXTRA}{prefix}_{name}"] = float(np.concatenate(es).mean())
    return out


# --- D: one function per model output (core always; "extra/" only if physical) ---
def action_metrics(pred, true, stats, physical, names):
    """names: the action dimension names (data.feature_names), for the per_dim/ metrics."""
    m = {"action_mse": mse(pred, true), "action_huber": huber(pred, true)}
    m.update(per_dim_mse(pred, true, names, "action"))
    if physical:
        m.update(physical_errors(unnormalise(pred, stats, "action"),
                                 unnormalise(true, stats, "action"), "action"))
    return m

def next_state_metrics(pred, true, stats, physical, names):
    """names: the state dimension names (data.feature_names), for the per_dim/ metrics."""
    key = "observation.state"
    m = {"next_state_mse": mse(pred, true)}
    m.update(per_dim_mse(pred, true, names, "next_state"))
    if physical:
        m.update(physical_errors(unnormalise(pred, stats, key),
                                 unnormalise(true, stats, key), "next_state"))
    return m

def state_delta_metrics(pred, state, true, factor):
    """E7: Huber on the change f = (next state - state) / factor, i.e. Δ / scale (the training
    loss), for the model and for f = 0 ("no change" = copy the state). All in normalised units."""
    true_f = (np.asarray(true, np.float64) - state) / factor
    pred_f = (np.asarray(pred, np.float64) - state) / factor
    return {"next_state_delta_huber": huber(pred_f, true_f),
            "next_state_delta_huber_zero": huber(np.zeros_like(true_f), true_f)}

def next_image_metrics(image_mse):
    """image_mse: a finished ImageMSE accumulator."""
    return {"next_image_mse": image_mse.result()}


# --- D2: action chunks (E8): offsets from a(t-1), option-C units ---
CHUNK_STEPS = (1, 2, 4, 8, 12, 16)   # steps reported one by one (1 = a(t)); "mean" = all k

def chunk_baselines(anchor_n, prev_n, stats):
    """No-learning predictions in target units, shape (N, k, D):
    stand-still (offset 0: a(t+i) = a(t-1)) and constant velocity
    (offset_i = (i+1) * (a(t-1) - a(t-2)))."""
    scale = chunk_scale_per_dim(stats)
    velocity = (unnormalise(anchor_n, stats, "action").astype(np.float64)
                - unnormalise(prev_n, stats, "action"))
    steps = np.arange(1, len(scale) + 1)[None, :, None]
    return {"standstill": np.zeros((len(anchor_n),) + scale.shape),
            "constvel": steps * velocity[:, None, :] / scale}

def group_name(names, dims):
    """Shared prefix of a group ("kuka_pose", "kuka_pose.ori"), or the single dim's name."""
    return names[dims[0]].rsplit(".", 1)[0] if len(dims) > 1 else names[dims[0]]

def chunk_metrics(pred, true, anchor_n, stats, names, steps=CHUNK_STEPS):
    """One predictor, (N, k, D) in target units. Huber/MSE in target units (the training
    loss) and per-group errors after reconstruction: offsets x scale + a(t-1), raw units.
    Quaternion groups -> degrees (renormalised by quaternion_angle_deg), other 3-D groups
    -> mm (POSITION_TO_MM assumption), anything else -> mean |error| in raw units.
    NEW (A1): 6D groups -> degrees too, under the quaternion's key ("kuka_pose.ori_deg"), so
    --rot6d runs and quaternion runs share the key: rotation_6d_angle_deg."""
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    m = {"action_mse": mse(pred, true), "action_huber": huber(pred, true)}
    errors = {"huber": huber_per_element(pred, true).mean(axis=-1)}   # (N, k)
    scale = chunk_scale_per_dim(stats)
    off_pred, off_true = pred * scale, true * scale
    anchor = unnormalise(anchor_n, stats, "action").astype(np.float64)[:, None, :]
    quats, r6 = quaternion_starts(names), rot6d_starts(names)
    for dims in stats["action_chunk"]["groups"]:
        name = group_name(names, dims)
        p, t = off_pred[..., dims], off_true[..., dims]
        if len(dims) == 4 and dims[0] in quats:
            a = anchor[..., dims]
            errors[f"{name}_deg"] = quaternion_angle_deg(a + p, a + t)
        elif len(dims) == 6 and dims[0] in r6:   # NEW (A1)
            a = anchor[..., dims]
            errors[f"{name}_deg"] = rotation_6d_angle_deg(a + p, a + t)
        elif len(dims) == 3:
            errors[f"{name}_mm"] = np.linalg.norm(p - t, axis=-1) * POSITION_TO_MM
        else:
            errors[f"{name}_raw"] = np.abs(p - t).mean(axis=-1)
    for key, e in errors.items():
        for s in steps:
            if s <= e.shape[1]:
                m[f"chunk/{key}/step_{s:02d}"] = float(e[:, s - 1].mean())
        m[f"chunk/{key}/mean"] = float(e.mean())
    return m

STATE_CHUNK_STEPS = (1, 2, 4, 8, 16)   # NEW (C2): the horizons reported (those <= k)

def state_chunk_metrics(pred, split, stats, prev_ok, steps=STATE_CHUNK_STEPS):
    """NEW (C2): the future-state heads on every pair t of `split`, per state group and horizon
    i (1-based: s(t+i)), next to two no-learning lines on the same pairs:
      copy      s(t) at every step (= the untrained head);
      constvel  s(t) + i·Δs(t), Δs(t) = s(t) - s(t-1) where prev_ok (data.prev_in_window, the
                history rule), else 0 (= copy).
    pred = {output name: (P, k, d_g) normalised}. Keys "state_chunk/<group>/...":
      step_XX/{model,copy,constvel}_l1  the training loss's units: mean |(ŝ - s) * F_s|
      step_XX/{model,copy,constvel}_rad mean ||ŝ - s|| of the group, raw units (STAR-IL: rad)
      step_XX/ratio_copy                model_l1 / copy_l1 (< 1: better than copy)
      step_XX/moving_share              share of pairs whose true move ||s(t+i) - s(t)|| > 0
      step_XX/moving_{model,copy}_l1    the L1 on those pairs only (endo360 is still ~84 %)
      mean/{model,copy,constvel}_l1     over all k steps (= the logged loss for the model)."""
    from models.data import state_chunk_targets, state_chunk_factor
    t = split["pair_index"]
    true = state_chunk_targets(split, t).astype(np.float64)          # (P, k, state_dim)
    s_t = split["states"][t].astype(np.float64)
    vel = np.where(prev_ok[:, None], s_t - split["states"][t - 1], 0.0)
    k = true.shape[1]
    F = state_chunk_factor(stats).astype(np.float64)                 # (k, state_dim)
    i = np.arange(1, k + 1)[None, :, None]
    lines = {"copy": np.broadcast_to(s_t[:, None], true.shape), "constvel": s_t[:, None] + i * vel[:, None]}
    m = {}
    for name, dims in split["state_chunk_outputs"]:
        g = name[len("future_"):]
        preds = {"model": np.asarray(pred[name], np.float64), **{w: p[..., dims] for w, p in lines.items()}}
        tr, tr_raw = true[..., dims], unnormalise_group(true[..., dims], stats, dims)
        l1 = {w: np.abs((p - tr) * F[:, dims]).mean(axis=-1) for w, p in preds.items()}   # (P, k)
        rad = {w: np.linalg.norm(unnormalise_group(p, stats, dims) - tr_raw, axis=-1)
               for w, p in preds.items()}                                              # (P, k)
        moving = rad["copy"] > 0                     # the true move ||s(t+i) - s(t)||, raw
        for step in (s for s in steps if s <= k):
            j, key = step - 1, f"state_chunk/{g}/step_{step:02d}"
            for w in preds:
                m[f"{key}/{w}_l1"] = float(l1[w][:, j].mean())
                m[f"{key}/{w}_rad"] = float(rad[w][:, j].mean())
            m[f"{key}/ratio_copy"] = m[f"{key}/model_l1"] / max(m[f"{key}/copy_l1"], 1e-12)
            mv = moving[:, j]
            m[f"{key}/moving_share"] = float(mv.mean())
            for w in ("model", "copy"):
                m[f"{key}/moving_{w}_l1"] = float(l1[w][mv, j].mean()) if mv.any() else float("nan")
        for w in preds:
            m[f"state_chunk/{g}/mean/{w}_l1"] = float(l1[w].mean())
    return m

def unnormalise_group(x, stats, dims):
    """NEW (C2): the dims `dims` of normalised states (..., d_g) back to raw units."""
    offset = np.asarray(stats["observation.state"]["offset"], np.float64)[dims]
    divisor = np.asarray(stats["observation.state"]["divisor"], np.float64)[dims]
    return np.asarray(x, np.float64) * (divisor + 1e-8) + offset   # as data.unnormalise

def rotation_6d_angle_deg(r6_pred, r6_true):
    """NEW (A1): angle (degrees) between two raw 6D orientations, (..., 6) each. Both are read
    through Gram-Schmidt (D3: GS only in the evaluation); a 6D that comes from a rotation is
    unchanged by it. GS keeps column 1's direction and adjusts column 2 (not symmetric; the
    symmetric alternative would be the SVD projection, compared in check_rot6d_metrics)."""
    return rotation.rotation_angle_deg(rotation.gram_schmidt_6d(r6_pred),
                                       rotation.gram_schmidt_6d(r6_true))

def chunk_motion(off_raw, anchor_raw, dims, quats, r6=()):
    """NEW (absolute): size of the move a(t+i) - a(t-1) of one group, (N, k), in chunk_metrics'
    units: quaternion -> degrees from the anchor, 3-D -> mm, anything else -> mean |move| raw.
    NEW (A1) r6 (rot6d_starts): 6D groups -> degrees from the anchor, as quaternions."""
    o = off_raw[..., dims]
    if len(dims) == 4 and dims[0] in quats:
        a = anchor_raw[..., dims]
        return quaternion_angle_deg(a + o, np.broadcast_to(a, o.shape)), "deg"
    if len(dims) == 6 and dims[0] in r6:   # NEW (A1)
        a = anchor_raw[..., dims]
        return rotation_6d_angle_deg(a + o, np.broadcast_to(a, o.shape)), "deg"
    if len(dims) == 3:
        return np.linalg.norm(o, axis=-1) * POSITION_TO_MM, "mm"
    return np.abs(o).mean(axis=-1), "raw"

def copycat_metrics(off_pred, off_true, anchor_n, stats, names, steps=CHUNK_STEPS):
    """NEW (absolute): how close a predictor is to stand-still (a copycat of a(t-1)). Inputs as
    chunk_metrics (option-C offsets, (N, k, D), and a_n(t-1)); per group, the predicted and the
    true move from a(t-1), measured by chunk_motion. Separate from chunk_metrics, so E8's keys
    stay exactly as they were."""
    scale = chunk_scale_per_dim(stats)
    anchor = unnormalise(anchor_n, stats, "action").astype(np.float64)[:, None, :]
    quats, r6 = quaternion_starts(names), rot6d_starts(names)   # NEW (A1): r6
    m = {}
    for dims in stats["action_chunk"]["groups"]:
        name = group_name(names, dims)
        move_pred, unit = chunk_motion(np.asarray(off_pred, np.float64) * scale, anchor, dims, quats, r6)
        move_true, _ = chunk_motion(np.asarray(off_true, np.float64) * scale, anchor, dims, quats, r6)
        # move_pred, move_true: (N, k) arrays, the size of the predicted / true move at each
        # pair and chunk step, in `unit` ("mm", "deg" or "raw").
        # --- copycat: how much the prediction moves vs the truth (ratio of means, per step) ---
        num = move_pred.mean(axis=0)                       # (k,) mean predicted move per step, over the pairs
        den = move_true.mean(axis=0)                       # (k,) mean true move per step
        ratio = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)   # 0 = stand-still, 1 = moves like the truth
        for s in (s for s in steps if s <= len(num)):   # as chunk_metrics: only steps in the chunk
            m[f"copycat/{name}_motion_ratio/step_{s:02d}"] = float(ratio[s - 1])
            m[f"copycat/{name}_move_{unit}/step_{s:02d}"] = float(num[s - 1])        # the predicted move itself (mm / deg)
        m[f"copycat/{name}_motion_ratio/mean"] = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
        m[f"copycat/{name}_move_{unit}/mean"] = float(num.mean())
    return m

def standstill_ratio(m, standstill):
    """NEW (absolute): the diary's "x stand-still": chunk/huber of a predictor ÷ chunk/huber of
    stand-still (chunk_baseline_metrics), per reported step and mean. Both in option-C units on
    the same pairs, so R0 (offsets) and the --absolute runs are directly comparable."""
    return {k.replace("chunk/huber/", "ratio_standstill/"): v / standstill[k]
            for k, v in m.items() if k.startswith("chunk/huber/")}

def standstill_ratio_physical(m, standstill):
    """NEW (A1): "x stand-still" in physical units: chunk/<group>_mm and chunk/<group>_deg of a
    predictor ÷ the same key of stand-still, per reported step and mean, e.g.
    ratio_standstill/kuka_pose_mm/step_01. Stand-still (a(t+i) = a(t-1)) is the same physical
    prediction in every representation, so these ratios compare quaternion and --rot6d runs;
    standstill_ratio (Huber, option-C units) does not, with --rot6d."""
    return {k.replace("chunk/", "ratio_standstill/", 1): v / standstill[k]
            for k, v in m.items()
            if k.startswith("chunk/") and k.split("/")[1].endswith(("_mm", "_deg"))
            and standstill.get(k)}


# --- E: reporting ---
def format_table(columns):
    """{predictor: {metric: value}} -> text table, one metric per row, '-' if missing."""
    names = list(columns)
    rows = list(dict.fromkeys(k for c in columns.values() for k in c))
    w = max(len(r) for r in rows) + 2
    cw = max(12, max(len(n) for n in names) + 2)
    lines = ["metric".ljust(w) + "".join(n.rjust(cw) for n in names)]
    for r in rows:
        cells = [f"{columns[n][r]:.4f}" if r in columns[n] else "-" for n in names]
        lines.append(r.ljust(w) + "".join(c.rjust(cw) for c in cells))
    return "\n".join(lines)

def append_results(row, path=RESULTS_CSV):
    """Add one row to the shared results table. New columns are added; old rows get blanks."""
    path = Path(path)
    table = pd.DataFrame([{"date": datetime.now().isoformat(timespec="seconds"), **row}])
    if path.exists():
        table = pd.concat([pd.read_csv(path), table], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
