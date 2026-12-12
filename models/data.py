"""Load Open-H (LeRobot v2.1) episodes and build world-model triplets."""
import hashlib
import json
import os
import re
from pathlib import Path

import av
import numpy as np
import pandas as pd

from models import rotation   # NEW (A1): 6D orientation (NumPy only)

ROOT =Path("data/open_h/Surgical/jhu/imerse/srt_tissue_lift")
CAMERA = "observation.images.endoscope.left"   # the right view is a copy
IMG_SIZE = 224                                  # the size the model expects
CACHE_DIR = Path("data/cache")                  # decoded, resized uint8 frames per split
ALLOWED_SPLITS = ("train", "val")               # the test split stays untouched for now


# --- A: metadata ---
def load_info(root=ROOT):
    return json.loads((root / "meta" / "info.json").read_text())

def load_stats(root=ROOT):
    """The dataset's own meta/stats.json (mean/std only): used as zscore (with_zscore_fallback)."""
    return with_zscore_fallback(json.loads((root / "meta" / "stats.json").read_text()))

def get_split_episodes(split, root=ROOT):
    """Episode indices of a split from info.json, e.g. "train": "0:180" -> 0..179."""
    start, stop = load_info(root)["splits"][split].split(":")
    return list(range(int(start), int(stop)))

def feature_dims(root=ROOT, rot6d=False):
    """(state_dim, action_dim), read from info.json instead of hard-coding them.
    NEW (A1) rot6d: the action width with every quaternion as 6D (+2 per quaternion)."""
    features = load_info(root)["features"]
    action_dim = (len(feature_names(root, rot6d=True)[1]) if rot6d
                  else features["action"]["shape"][0])
    return features["observation.state"]["shape"][0], action_dim

def feature_names(root=ROOT, rot6d=False):
    """(state_names, action_names) from info.json, e.g. "kuka_pose.x".
    Open-H nests them in one list ([[...]]), other LeRobot datasets in a dict
    ({"motors": [...]}); "dim0", "dim1", ... if a dataset has none.
    NEW (A1) rot6d: the action's quaternions renamed as 6D (rot6d_names); the state unchanged."""
    features = load_info(root)["features"]
    def names(key):
        n = features[key].get("names")
        n = next(iter(n.values())) if isinstance(n, dict) else n
        n = n[0] if n and isinstance(n[0], list) else n
        return list(n) if n else [f"dim{i}" for i in range(features[key]["shape"][0])]
    actions = names("action")
    return names("observation.state"), rot6d_names(actions) if rot6d else actions

def load_episode_lengths(root=ROOT):
    """Number of frames per episode, from meta/episodes.jsonl."""
    lengths = {}
    with open(root / "meta" / "episodes.jsonl") as f:
        for line in f:
            ep = json.loads(line)
            lengths[ep["episode_index"]] = ep["length"]
    return lengths


# --- B: the table (state and action) ---
def table_path(episode, root=ROOT):
    info = load_info(root)
    chunk = episode // info["chunks_size"]
    return root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)

def load_table(episode, root=ROOT, quat_ref=None, rot6d=False):
    """Raw state and action of one episode. With quat_ref (see D1), every quaternion
    gets the sign of its reference rotation: the one place where labels are canonicalised,
    so normalisation stats and training data always see the same values.
    NEW (A1) rot6d (see D2): the action's quaternions become 6D, after canonicalisation (6D
    does not depend on the sign): the one place where the representation changes, so the
    anchor, the history's Δa, the targets and every statistic are all 6D."""
    df = pd.read_parquet(table_path(episode, root))
    states = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    actions = np.stack(df["action"].to_numpy()).astype(np.float32)
    if quat_ref is not None:
        states = canonicalise_quaternions(states, quat_ref, "observation.state")
        actions = canonicalise_quaternions(actions, quat_ref, "action")
    if rot6d:
        actions = quaternions_to_rot6d(actions, feature_names(root)[1])
    return states, actions


# --- B1: keep ranges (optional: use only part of each episode) ---
# A CSV "episode, first_visible, last_visible" (inclusive frame indices) says which rows of
# each episode are kept, e.g. configs/keep_ranges/star_il_tool_visible.csv (frames where the
# tool is in view). Kept = [lo, hi]. Frames are never deleted: only the pairs and the
# statistics are restricted, so the frame cache stays valid. None = the whole episode.
def load_keep_ranges(path):
    """{episode: (first, last)}; an empty first/last cell = keep nothing (None)."""
    df = pd.read_csv(path)
    missing = {"episode", "first_visible", "last_visible"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return {int(r.episode): None if pd.isna(r.first_visible) or pd.isna(r.last_visible)
            else (int(r.first_visible), int(r.last_visible)) for r in df.itertuples()}

def check_keep_ranges(keep_ranges, root=ROOT, camera=CAMERA):
    """The file must list exactly the train + val episodes of this dataset (after
    drop_missing_videos). Catches a file made for another dataset or another split, where
    every range might still happen to fit its episode."""
    expected = set()
    for split in ALLOWED_SPLITS:
        kept, _ = drop_missing_videos(split, get_split_episodes(split, root), camera, root,
                                      verbose=False)
        expected |= set(kept)
    missing, extra = sorted(expected - set(keep_ranges)), sorted(set(keep_ranges) - expected)
    if missing or extra:
        raise ValueError(f"keep ranges do not match train + val of {root}: "
                         f"{len(missing)} episodes missing (first {missing[:5]}), "
                         f"{len(extra)} not in train/val (first {extra[:5]})")

def file_sha256(path):
    """Hash of a keep-ranges file: saved with runs and baselines, so they are only
    compared when they used exactly the same ranges."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def kept_window(episode, T, keep_ranges):
    """(lo, hi), inclusive. (0, T-1) without keep_ranges, (0, -1) (empty) for an episode
    that keeps nothing. Raises if the episode is missing or its range does not fit."""
    if keep_ranges is None:
        return 0, T - 1
    if episode not in keep_ranges:
        raise KeyError(f"episode {episode} is not in the keep-ranges file")
    if keep_ranges[episode] is None:
        return 0, -1
    lo, hi = keep_ranges[episode]
    if not 0 <= lo <= hi <= T - 1:
        raise ValueError(f"episode {episode}: keep range {lo}..{hi} outside 0..{T - 1}")
    return lo, hi

def load_kept_table(episode, root=ROOT, quat_ref=None, keep_ranges=None, rot6d=False):
    """load_table restricted to the kept rows [lo, hi]: what every statistic sees."""
    states, actions = load_table(episode, root, quat_ref, rot6d)
    lo, hi = kept_window(episode, len(states), keep_ranges)
    return states[lo:hi + 1], actions[lo:hi + 1]

def pair_positions(lo, hi, chunk=None):
    """Positions t whose whole window lies in [lo, hi] (empty if the window is too short):
    plain pairs (t, t+1): t = lo .. hi-1;  chunk k (t-1 .. t+k-1): t = lo+1 .. hi-k+1.
    With (lo, hi) = (0, T-1) these are the original rules."""
    if chunk is None:
        return np.arange(lo, hi)
    return np.arange(lo + 1, hi - chunk + 2)


# --- C: the video (frames) ---
def video_path(episode, camera=CAMERA, root=ROOT):
    info = load_info(root)
    chunk = episode // info["chunks_size"]
    return root / info["video_path"].format(
        episode_chunk=chunk, video_key=camera, episode_index=episode)

def drop_missing_videos(split, episodes, camera=CAMERA, root=ROOT, verbose=True):
    """Keep only the episodes that have a video file for `camera`.
    Returns (kept, skipped); prints how many were dropped from the split."""
    kept = [ep for ep in episodes if video_path(ep, camera, root).exists()]
    skipped = sorted(set(episodes) - set(kept))
    if verbose:
        print(f"{split}: dropped {len(skipped)} of {len(episodes)} episodes "
              f"(no {camera} video){': ' + str(skipped) if skipped else ''}")
    return kept, skipped

def load_frames(episode, camera=CAMERA, size=IMG_SIZE, root=ROOT):
    path = video_path(episode, camera, root)
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="rgb24", width=size, height=size)
                  for f in container.decode(video=0)]
    return np.stack(frames)


# --- D: normalisation ---
# NEW (N1, --norm): x_n = (x - offset) / (divisor + 1e-8), per dim. zscore: offset = mean,
# divisor = std (every run before N1). group-minmax (Michael): offset = the dim's own
# mid-range (min+max)/2, divisor = ONE value per group = max over its dims of (max-min)/2,
# x NORM_MARGIN, so the widest dim of a group spans ±1/1.1 on train and the group keeps its
# geometry (x, y, z in the same units). Groups: state_groups (state), action_groups (action).
NORMS = ("zscore", "group-minmax")
NORM_MARGIN = 1.1

def normalise(x, stats, key):
    offset = np.asarray(stats[key]["offset"], dtype=np.float32)
    divisor = np.asarray(stats[key]["divisor"], dtype=np.float32)
    return (x - offset) / (divisor + 1e-8)

def unnormalise(x, stats, key):
    """Exact inverse of normalise(): back to the dataset's own units."""
    offset = np.asarray(stats[key]["offset"], dtype=np.float32)
    divisor = np.asarray(stats[key]["divisor"], dtype=np.float32)
    return x * (divisor + 1e-8) + offset

def group_divisor(lo, hi, groups):
    """NEW (N1) group-minmax: per dim, the largest half-range (max-min)/2 of its group, x 1.1."""
    half = (hi - lo) / 2
    divisor = np.empty_like(half)
    for dims in groups:
        divisor[dims] = NORM_MARGIN * half[dims].max()
    return divisor

def compute_norm_stats(episodes, root=ROOT, quat_ref=None, keep_ranges=None, rot6d=False,
                       norm="zscore"):
    """Mean/std/min/max of state and action over the given (training) episodes only, and the
    offset/divisor that normalise() uses (NEW (N1): chosen by `norm`, one of NORMS).
    mean/std are always kept: the train-mean baseline and the inspection scripts read them.
    quat_ref: computed on canonicalised quaternions (must match load_split's quat_ref).
    keep_ranges (B1): only the kept rows of each episode.
    NEW (A1) rot6d: the action stats on the 6D action (must match load_split's rot6d).
    Raises (never falls back) if any episode's table is missing."""
    if norm not in NORMS:
        raise ValueError(f"unknown norm {norm!r}: one of {NORMS}")
    missing = [ep for ep in episodes if not table_path(ep, root).exists()]
    if not episodes or missing:
        raise FileNotFoundError(
            f"cannot compute normalisation stats for {root}: {len(missing)} of "
            f"{len(episodes)} episodes have no parquet file (first: {missing[:10]})")
    states, actions = zip(*(load_kept_table(ep, root, quat_ref, keep_ranges, rot6d)
                            for ep in episodes))
    state_names, action_names = feature_names(root, rot6d)
    stats = {"norm": norm}
    for key, x, groups in [
            ("observation.state", np.concatenate(states), list(state_groups(state_names).values())),
            ("action", np.concatenate(actions), action_groups(action_names))]:
        mean = x.mean(axis=0)
        std = np.maximum(x.std(axis=0), 1e-6)   # guard: a constant dimension would divide by ~0
        lo, hi = x.min(axis=0), x.max(axis=0)
        if norm == "zscore":
            offset, divisor = mean, std
        else:
            offset, divisor = (lo + hi) / 2, group_divisor(lo, hi, groups)
            if (divisor <= 0).any():
                raise ValueError(f"{key}: groups that never move in the train split: "
                                 f"{[g for g in groups if divisor[g[0]] <= 0]}")
        stats[key] = {"mean": mean.tolist(), "std": std.tolist(),
                      "min": lo.tolist(), "max": hi.tolist(), "groups": groups,
                      "offset": offset.tolist(), "divisor": divisor.tolist()}
    return stats

def compute_delta_scale(episodes, root=ROOT, quat_ref=None, floor_c=0.25, keep_ranges=None):
    """E7: per-dimension scale of the one-frame state change Δ = s(t+1) - s(t), from the
    given (training) episodes, raw units, pairs within an episode (and its kept rows) only.
    The world-model state target is Δ / scale. Saved in norm_stats.json as "state_delta"."""
    deltas = [np.diff(load_kept_table(ep, root, quat_ref, keep_ranges)[0].astype(np.float64), axis=0)
              for ep in episodes]
    abs_delta = np.abs(np.concatenate(deltas))   # (P, state_dim)
    median = np.median(abs_delta, axis=0)        # typical change per joint, shape (8,)
    floor = floor_c * abs_delta.mean(axis=0)     # 0.25 x mean change per joint
    scale = np.maximum(median, floor)            # the larger of the two, joint by joint
    if (scale <= 0).any():                       # a joint that never moves: k = 0 later
        raise ValueError(f"state dims that never move in the train split: {np.flatnonzero(scale <= 0)}")
    return {"scale": scale.tolist(), "floor_c": floor_c}

def state_delta_factor(stats):
    """k = scale / divisor: one unit of f (Δ / scale) in normalised-state units,
    so next_state = state + k * f (the same 1e-8 as normalise()). NEW (N1): divisor, = std
    for zscore runs (unchanged)."""
    scale = np.asarray(stats["state_delta"]["scale"], dtype=np.float32)
    divisor = np.asarray(stats["observation.state"]["divisor"], dtype=np.float32)
    return scale / (divisor + 1e-8)

def action_groups(names):
    """E8: action dims that share one chunk scale. Every quaternion is one group; the other
    dims are grouped by name prefix ("kuka_pose.x/y/z" -> one group); a dim with no shared
    prefix (e.g. "psm1_jaw_sp") is a group of its own. Returns lists of indices, in order."""
    quat = {s: list(range(s, s + 4)) for s in quaternion_starts(names)}
    in_quat = {i for g in quat.values() for i in g}
    groups, by_prefix = [], {}
    for i, n in enumerate(names):
        if i in quat:
            groups.append(quat[i])
        elif i not in in_quat:
            prefix = n.rsplit(".", 1)[0] if "." in n else n
            if prefix not in by_prefix:
                by_prefix[prefix] = []
                groups.append(by_prefix[prefix])
            by_prefix[prefix].append(i)
    return groups

def state_groups(names):
    """State dims grouped by their base feature name, for per-group metrics (measurement only):
    a trailing index "[i]" is removed ("kuka_joint_pos[3]" -> "kuka_joint_pos"), otherwise the
    last ".part" ("psm1_pose.position.x" -> "psm1_pose.position"); a name with neither is a
    group of its own ("psm1_jaw"). Returns {group: [indices]}, in order of first appearance."""
    groups = {}
    for i, n in enumerate(names):
        base = re.sub(r"\[\d+\]$", "", n)
        if base == n and "." in n:
            base = n.rsplit(".", 1)[0]
        groups.setdefault(base, []).append(i)
    return groups

def compute_chunk_scale(episodes, root=ROOT, quat_ref=None, k=16, floor_c=0.25, keep_ranges=None,
                        rot6d=False):
    """E8 (option C): scale of the chunk offsets o_i = a(t+i) - a(t-1), i = 0..k-1, from the
    given (training) episodes, raw units. One number per step and group: the group norm
    ||o_i,g||, scale = max(median, floor_c x mean). Valid t: 1 <= t <= T-k (anchor and the
    whole chunk in the same episode; with keep_ranges, T = the kept rows, so the window
    stays inside them). Saved in norm_stats.json as "action_chunk".
    NEW (A1) rot6d: on the 6D action; the 6 dims of a 6D share one group (action_groups' prefix
    rule: "kuka_pose.ori.c1x" .. "c2z" -> "kuka_pose.ori"), as the quaternion's 4 did."""
    groups = action_groups(feature_names(root, rot6d)[1])
    norms = []                                       # per episode: (n_t, k, n_groups)
    for ep in episodes:
        a = load_kept_table(ep, root, quat_ref, keep_ranges, rot6d)[1].astype(np.float64)
        T = len(a)
        if T < k + 1:
            continue                                 # too short for one chunk
        t = np.arange(1, T - k + 1)
        offsets = a[t[:, None] + np.arange(k)] - a[t - 1][:, None]   # (n_t, k, action_dim)
        norms.append(np.stack([np.linalg.norm(offsets[..., g], axis=-1) for g in groups], -1))
    norms = np.concatenate(norms)
    scale = np.maximum(np.median(norms, axis=0), floor_c * norms.mean(axis=0))   # (k, n_groups)
    if (scale <= 0).any():
        raise ValueError(f"chunk steps/groups that never move in the train split: "
                         f"{np.argwhere(scale <= 0).tolist()}")
    return {"k": k, "anchor": "t-1", "groups": groups, "scale": scale.tolist(), "floor_c": floor_c}

def compute_state_chunk_scale(episodes, root=ROOT, quat_ref=None, k=16, floor_c=0.25,
                              keep_ranges=None):
    """NEW (C2): scale of the future-state offsets o_i = s(t+i) - s(t), i = 1..k, from the given
    (training) episodes, raw units, by compute_chunk_scale's rule: one number per step and state
    group (state_groups), the group norm ||o_i,g||, scale = max(median, floor_c x mean). Valid t:
    s(t) and s(t+k) in the kept rows (0 <= t <= T-1-k). A group that is still most of the time
    (STAR-IL endo360: median 0 up to i = 8) gets floor_c x mean. Saved in norm_stats.json as
    "state_chunk"."""
    named = state_groups(feature_names(root)[0])
    groups = list(named.values())
    norms = []                                       # per episode: (n_t, k, n_groups)
    for ep in episodes:
        s = load_kept_table(ep, root, quat_ref, keep_ranges)[0].astype(np.float64)
        T = len(s)
        if T < k + 1:
            continue                                 # too short for one chunk
        t = np.arange(0, T - k)
        offsets = s[t[:, None] + np.arange(1, k + 1)] - s[t][:, None]   # (n_t, k, state_dim)
        norms.append(np.stack([np.linalg.norm(offsets[..., g], axis=-1) for g in groups], -1))
    norms = np.concatenate(norms)
    scale = np.maximum(np.median(norms, axis=0), floor_c * norms.mean(axis=0))   # (k, n_groups)
    if (scale <= 0).any():
        raise ValueError(f"state chunk steps/groups that never move in the train split: "
                         f"{np.argwhere(scale <= 0).tolist()}")
    return {"k": k, "anchor": "t", "names": list(named), "groups": groups,
            "scale": scale.tolist(), "floor_c": floor_c}

def future_output_name(group):
    """NEW (C2): the future-state head's output name of a state group, e.g. "kuka_joint_pos" ->
    "future_kuka_joint_pos" (every non [A-Za-z0-9_] character as "_": a Keras layer name)."""
    return "future_" + re.sub(r"[^A-Za-z0-9_]", "_", group)

def state_chunk_outputs(stats):
    """NEW (C2): [(output name, state dims)] of the future-state heads, one per state group:
    "future_" + the group name with every non [A-Za-z0-9_] character as "_" (a Keras layer
    name), e.g. "future_kuka_joint_pos". Shared by the model, the loss and get_pairs."""
    c = stats["state_chunk"]
    return [(future_output_name(n), list(dims)) for n, dims in zip(c["names"], c["groups"])]

def state_chunk_factor(stats):
    """NEW (C2): F_s[i, d] = divisor_d / scale[i, group(d)], shape (k, state_dim), as
    chunk_factor: (s_n(t+i) - s_n(t)) * F_s = o_i / scale (the offset cancels, the divisor
    against F_s)."""
    c = stats["state_chunk"]
    per_dim = np.empty((c["k"], len(stats["observation.state"]["divisor"])), np.float32)
    for g, dims in enumerate(c["groups"]):
        per_dim[:, dims] = np.asarray(c["scale"], np.float32)[:, g:g + 1]
    divisor = np.asarray(stats["observation.state"]["divisor"], np.float32)
    return (divisor + 1e-8) / per_dim

def chunk_scale_per_dim(stats):
    """scale[i, group(d)] spread over the dims of each group, shape (k, action_dim), raw units."""
    c = stats["action_chunk"]
    per_dim = np.empty((c["k"], len(stats["action"]["std"])), np.float32)
    for g, dims in enumerate(c["groups"]):
        per_dim[:, dims] = np.asarray(c["scale"], np.float32)[:, g:g + 1]
    return per_dim

def chunk_factor(stats):
    """F[i, d] = divisor_d / scale[i, group(d)], shape (k, action_dim): the chunk target is
    (a_n(t+i) - a_n(t-1)) * F = o_i / scale (the offset cancels in the difference, the divisor
    against F). NEW (N1): divisor, = std for zscore runs (unchanged)."""
    divisor = np.asarray(stats["action"]["divisor"], dtype=np.float32)
    return (divisor + 1e-8) / chunk_scale_per_dim(stats)

def prev2_in_episode(split, t):
    """For each position t: is t-2 in the same episode? (The rule of chunk_anchors.)"""
    t = np.asarray(t)
    before = np.maximum(t - 2, 0)
    return (t >= 2) & (split["episode_index"][before] == split["episode_index"][t])

def chunk_anchors(split, t):
    """E8: a_n(t-1) (the anchor) and a_n(t-2) for the constant-velocity baseline, normalised.
    Where t-2 is not in t's episode (t = 1), a_n(t-1) is returned again: velocity 0."""
    t = np.asarray(t)
    same = prev2_in_episode(split, t)
    anchor = split["actions"][t - 1]
    prev = np.where(same[:, None], split["actions"][np.maximum(t - 2, 0)], anchor)
    return anchor, prev

def first_rows(split, keep_ranges):
    """NEW (history steps): per row of the split, (first row of its episode, first KEPT row of
    its episode), flat indices. Factored out of prev_in_window (same loop, same numbers)."""
    ep = split["episode_index"]
    episodes, starts, lengths = np.unique(ep, return_index=True, return_counts=True)
    first_row = np.empty(len(ep), np.int64)
    first_kept = np.empty(len(ep), np.int64)   # first kept row of each row's episode
    for e, s, T in zip(episodes, starts, lengths):
        first_row[s:s + T] = s
        first_kept[s:s + T] = s + kept_window(int(e), int(T), keep_ranges)[0]
    return first_row, first_kept

def prev_in_window(split, keep_ranges):
    """For each pair t: is s(t-1) in the same episode AND inside its kept window? (Frames
    outside the window exist in the split, but the run never uses them.)
    Moved here from models/references.py (history inputs), unchanged."""
    t = split["pair_index"]
    return t - 1 >= first_rows(split, keep_ranges)[1][t]


# --- D3: history inputs (--history): the last state change and the last command change ---
# h(t) = [Δs(t), Δa(t-1)] = [s_n(t) - s_n(t-1), a_n(t-1) - a_n(t-2)], normalised units, each dim
# divided by a train std (no mean subtracted: 0 still means "no change"). Each change uses the
# rule of its own constant-velocity reference line, so the history carries exactly that
# information: Δs -> prev_in_window (constvel_state), Δa -> chunk_anchors (constvel_huber).
def history_changes(split, keep_ranges):
    """Per pair t of split["pair_index"]: (P, state_dim + action_dim) float64, unscaled, 0 where
    the earlier row is not available; and the two masks (ok_s, ok_a), True = a real change."""
    t, s = split["pair_index"], split["states"]
    ok_s = prev_in_window(split, keep_ranges)
    ok_a = prev2_in_episode(split, t)
    ds = np.where(ok_s[:, None], s[t].astype(np.float64) - s[t - 1], 0.0)
    anchor, prev = chunk_anchors(split, t)            # prev = anchor where ok_a is False
    da = anchor.astype(np.float64) - prev             # so exactly 0 there
    return np.concatenate([ds, da], axis=1), ok_s, ok_a

# NEW (history steps, --history-steps K): lags j = 2..K, with the SAME rule as lag 1 at every
# lag: Δs(t-j+1) = s(t-j+1) - s(t-j) only if both frames are in t's kept window (as
# prev_in_window), Δa(t-j) = a(t-j) - a(t-j-1) only if both are in t's episode (as
# prev2_in_episode); otherwise 0 ("unknown"). Lag 1 stays history_changes itself.
def history_lag_changes(split, keep_ranges, lag):
    """Per pair t: [Δs(t-lag+1), Δa(t-lag)], (P, state_dim + action_dim) float64, unscaled,
    0 where a frame is missing; and the masks (ok_s, ok_a). lag = 1 gives history_changes."""
    t, s, a = split["pair_index"], split["states"], split["actions"]
    first_row, first_kept = first_rows(split, keep_ranges)
    # the OLDER frame of each difference decides (the newer one is between it and t)
    ok_s = t - lag >= first_kept[t]          # s(t-lag) inside t's kept window
    ok_a = t - lag - 1 >= first_row[t]       # a(t-lag-1) inside t's episode
    # masked pairs read row t (always valid, always t's own episode) and then get 0, so no
    # other episode's row and no negative index is ever read
    i_s = np.where(ok_s, t - lag + 1, t)     # newer state frame; older = i_s - 1
    i_a = np.where(ok_a, t - lag, t)         # newer action frame; older = i_a - 1
    ds = np.where(ok_s[:, None], s[i_s].astype(np.float64) - s[np.where(ok_s, i_s - 1, t)], 0.0)
    da = np.where(ok_a[:, None], a[i_a].astype(np.float64) - a[np.where(ok_a, i_a - 1, t)], 0.0)
    return np.concatenate([ds, da], axis=1), ok_s, ok_a

def compute_history_scale(episodes, root=ROOT, stats=None, quat_ref=None, chunk=None,
                          keep_ranges=None, rot6d=False):
    """Per history dim: the std of that change over the given (training) episodes' pairs (the
    run's pair rule: chunk and keep ranges), normalised units. Tables only. Saved in
    norm_stats.json as "history_scale". Raises if a dim has std 0.
    NEW (A1) rot6d: Δa(t-1) on the 6D action."""
    split = load_split("train", root=root, stats=stats, episodes=episodes, quat_ref=quat_ref,
                       with_frames=False, chunk=chunk, keep_ranges=keep_ranges, rot6d=rot6d)
    h, ok_s, ok_a = history_changes(split, keep_ranges)
    state_dim = split["states"].shape[1]
    # the std of the CHANGE: only real changes count (a fallback 0 is "unknown", not "still");
    # each part has its own mask. ddof = 0, as compute_norm_stats
    scale = np.concatenate([h[ok_s, :state_dim].std(axis=0), h[ok_a, state_dim:].std(axis=0)])
    if (scale <= 0).any():
        raise ValueError(f"history dims with std 0 in the train split: {np.flatnonzero(scale <= 0)}")
    return {"scale": scale.tolist(), "n_pairs": int(len(h)),
            "n_fallback": {"state": int((~ok_s).sum()), "action": int((~ok_a).sum())}}

def save_norm_stats(stats, path):
    Path(path).write_text(json.dumps(stats, indent=2))

def with_zscore_fallback(stats):
    """NEW (N1): stats saved before --norm have only mean/std: they are zscore, so
    offset = mean and divisor = std (the same numbers normalise() used then)."""
    stats.setdefault("norm", "zscore")
    for key in ("observation.state", "action"):
        stats[key].setdefault("offset", stats[key]["mean"])
        stats[key].setdefault("divisor", stats[key]["std"])
    return stats

def load_norm_stats(path):
    """A run's norm_stats.json (older runs: zscore, filled in here; the file is never rewritten)."""
    return with_zscore_fallback(json.loads(Path(path).read_text()))


# --- D1: quaternion sign (optional, train.py --canonical-quaternion) ---
# q and -q are the same rotation, but far apart for an MSE loss. Open-H stores either
# sign (STAR-IL: 37% of train episodes on the "other" side). Canonical = every quaternion
# flipped to the side of one reference rotation (the train Markley mean), at load time;
# the dataset files are never changed.
QUAT_KEYS = ("observation.state", "action")
QUAT_SAFE_DEG = 150.0   # beyond this from the reference, the sign is close to ambiguous again

def quaternion_starts(names):
    """Start index of every quaternion [<p>.x, <p>.y, <p>.z, <p>.w] whose prefix <p> ends
    in an orientation word, e.g. "kuka_pose.ori", "psm1_sp.orientation"."""
    starts = []
    for i in range(len(names) - 3):
        prefix = names[i].rsplit(".", 1)[0]
        if (prefix.rsplit(".", 1)[-1].startswith("ori")
                and names[i:i + 4] == [f"{prefix}.{c}" for c in "xyzw"]):
            starts.append(i)
    return starts

def average_quaternion(qs):
    """Markley mean: eigenvector of sum(q q^T) with the largest eigenvalue.
    q q^T = (-q)(-q)^T, so the result does not depend on the stored signs."""
    _, vecs = np.linalg.eigh(qs.T @ qs)
    return vecs[:, -1]

def compute_quat_reference(episodes, root=ROOT, keep_ranges=None):
    """{key: [{"start", "names", "q", "max_angle_deg"}]} from the given (training) episodes
    (with keep_ranges: their kept rows only, like every other statistic).
    Raises if neither state nor action contains a quaternion (the option would do nothing)."""
    names = dict(zip(QUAT_KEYS, feature_names(root)))
    states, actions = zip(*(load_kept_table(ep, root, None, keep_ranges)   # raw signs
                            for ep in episodes))
    tables = {"observation.state": np.concatenate(states), "action": np.concatenate(actions)}
    ref = {}
    for key in QUAT_KEYS:
        ref[key] = []
        for s in quaternion_starts(names[key]):
            q = tables[key][:, s:s + 4].astype(np.float64)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            r = average_quaternion(q)
            max_deg = float(np.degrees(2 * np.arccos(np.clip(np.abs(q @ r).min(), 0, 1))))
            ref[key].append({"start": s, "names": names[key][s:s + 4], "q": r.tolist(),
                             "max_angle_deg": max_deg})
            print(f"quaternion {key}[{s}:{s + 4}]: reference {np.round(r, 3)}, "
                  f"max {max_deg:.1f} deg from it")
            if max_deg > QUAT_SAFE_DEG:
                print(f"  WARNING: some train orientations are > {QUAT_SAFE_DEG:g} deg from the "
                      f"reference; their canonical sign is close to ambiguous")
    if not any(ref.values()):
        raise ValueError(f"canonical quaternions requested, but no quaternion found in the "
                         f"info.json names of {root}")
    return ref

def canonicalise_quaternions(x, quat_ref, key):
    """Copy of x (raw units, (N, D)) with each quaternion's sign flipped where dot(q, ref) < 0."""
    x = np.array(x, copy=True)
    for entry in quat_ref.get(key, []):
        q = x[:, entry["start"]:entry["start"] + 4]
        q *= np.where(q @ np.asarray(entry["q"], q.dtype) < 0, -1, 1)[:, None].astype(q.dtype)
    return x

# --- D2: 6D orientation (optional, train_state_only.py --rot6d; NEW (Phase A1)) ---
# The action's quaternion [p.x p.y p.z p.w] is replaced, in place, by the first two columns of
# its rotation matrix [p.c1x p.c1y p.c1z p.c2x p.c2y p.c2z] (models/rotation.py): continuous
# and without double cover. Only the action; the state is unchanged. The prefix p stays, so
# the 6 dims form one group with the quaternion's name ("kuka_pose.ori").
ROT6D_PARTS = ("c1x", "c1y", "c1z", "c2x", "c2y", "c2z")

def rot6d_names(names):
    """Names with every quaternion (quaternion_starts) replaced by its 6 6D names.
    Raises if there is none: the option would do nothing."""
    starts = set(quaternion_starts(names))
    if not starts:
        raise ValueError(f"--rot6d requested, but no quaternion found in the action names {names}")
    out, i = [], 0
    while i < len(names):
        if i in starts:
            prefix = names[i].rsplit(".", 1)[0]
            out += [f"{prefix}.{c}" for c in ROT6D_PARTS]
            i += 4
        else:
            out.append(names[i])
            i += 1
    return out

def rot6d_starts(names):
    """Start index of every 6D group [<p>.c1x .. <p>.c2z] (the names of rot6d_names)."""
    return [i for i in range(len(names) - 5)
            if names[i:i + 6] == [f"{names[i].rsplit('.', 1)[0]}.{c}" for c in ROT6D_PARTS]]

def quaternions_to_rot6d(x, names):
    """(N, D) raw action with the names `names` -> (N, D + 2 per quaternion), float32: each
    quaternion's 4 columns replaced in place by its 6D (rotation.quat_to_6d, float64 inside)."""
    starts = set(quaternion_starts(names))
    if not starts:
        raise ValueError(f"--rot6d requested, but no quaternion found in the action names {names}")
    cols, i = [], 0
    while i < x.shape[1]:
        if i in starts:
            cols.append(rotation.quat_to_6d(x[:, i:i + 4]))
            i += 4
        else:
            cols.append(x[:, i:i + 1].astype(np.float64))
            i += 1
    return np.concatenate(cols, axis=1).astype(np.float32)


def save_quat_reference(ref, path):
    Path(path).write_text(json.dumps(ref, indent=2))

def load_quat_reference(path):
    return json.loads(Path(path).read_text())


# --- E: triplets ---
def load_episode_triplets(episode, root=ROOT, stats=None):
    """One episode as triplets. Stats: the given ones, else meta/stats.json, else
    (single-episode scripts only) computed from this episode, with a warning."""
    if not video_path(episode, CAMERA, root).exists():
        raise FileNotFoundError(f"episode {episode} has no {CAMERA} video in {root}")
    states, actions = load_table(episode, root)
    frames = load_frames(episode, root=root)
    assert len(frames) == len(states), (
        f"episode {episode}: {len(frames)} frames vs {len(states)} rows")

    if stats is None and (root / "meta" / "stats.json").exists():
        stats = load_stats(root)
    elif stats is None:
        print(f"WARNING: {root}/meta/stats.json not found: normalising episode {episode} "
              f"with ITS OWN mean/std. Fine for shape checks and overfitting, not for training.")
        stats = compute_norm_stats([episode], root)
    states = normalise(states, stats, "observation.state")
    actions = normalise(actions, stats, "action")
    images = frames.astype(np.float32) / 255.0

    T = len(states)
    inputs = {
        "image_input":    images[:-1],                         # frame t
        "state_input":    states[:-1],                         # state t
        "language_input": np.zeros((T - 1, 512), np.float32),  # one task: no information
        "action_input":   actions[:-1],                        # action t
    }
    targets = {
        "action_output":     actions[:-1],   # actor head: imitate action t
        "next_state_output": states[1:],     # world model: state t+1
        "next_image_output": images[1:],     # world model: frame t+1
    }
    return inputs, targets

def load_instruction(episode, root=ROOT):
    path = table_path(episode, root)
    return str(pd.read_parquet(path, columns=["instruction.text"])["instruction.text"].iloc[0])


# --- F0: frame cache (decode the videos once per split) ---
def check_split(split):
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split {split!r} is not allowed (allowed: {ALLOWED_SPLITS})")

def _cache_manifest(split, episodes, camera, size, root):
    """Everything the cached frames depend on. If any of it changes, the cache is rebuilt."""
    info, lengths = load_info(root), load_episode_lengths(root)
    return {"dataset": root.as_posix(), "codebase_version": info["codebase_version"],
            "split": split, "camera": camera, "size": size,
            "episodes": [int(ep) for ep in episodes],
            "lengths": [lengths[ep] for ep in episodes],
            "video_bytes": [video_path(ep, camera, root).stat().st_size for ep in episodes]}

def cached_frames(split, episodes, camera=CAMERA, size=IMG_SIZE, root=ROOT, cache_dir=CACHE_DIR):
    """All frames of a split as a read-only memory-mapped uint8 array (N, size, size, 3).
    Built once in cache_dir; rebuilt if missing or if it no longer matches the metadata."""
    check_split(split)
    npy = Path(cache_dir) / root.name / f"{split}_{camera.split('.', 2)[-1]}_{size}.npy"
    meta = npy.with_suffix(".json")
    manifest = _cache_manifest(split, episodes, camera, size, root)
    shape = (sum(manifest["lengths"]), size, size, 3)

    if npy.exists() and meta.exists() and json.loads(meta.read_text()) == manifest:
        frames = np.load(npy, mmap_mode="r")
        if frames.shape == shape and frames.dtype == np.uint8:
            return frames
    print(f"building frame cache {npy} ({shape[0]} frames, {np.prod(shape) / 1e9:.2f} GB)")

    # write into a temporary file episode by episode, rename only when complete:
    # an interrupted build can never leave a cache that looks valid
    npy.parent.mkdir(parents=True, exist_ok=True)
    meta.unlink(missing_ok=True)
    tmp = npy.with_name(npy.stem + ".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    start = 0
    for i, (ep, T) in enumerate(zip(manifest["episodes"], manifest["lengths"])):
        ep_frames = load_frames(ep, camera=camera, size=size, root=root)
        assert len(ep_frames) == T, f"episode {ep}: {len(ep_frames)} frames vs {T} in episodes.jsonl"
        out[start:start + T] = ep_frames
        start += T
        if (i + 1) % 20 == 0 or i + 1 == len(episodes):
            print(f"  cached {i + 1}/{len(episodes)} episodes")
    out.flush()
    del out
    os.replace(tmp, npy)
    meta.write_text(json.dumps(manifest, indent=1))
    return np.load(npy, mmap_mode="r")


# --- F: many episodes (a whole split) ---
def load_split(split, root=ROOT, camera=CAMERA, size=IMG_SIZE, stats=None, episodes=None,
               use_cache=True, cache_dir=CACHE_DIR, quat_ref=None, with_frames=True, chunk=None,
               keep_ranges=None, history=False, absolute=False, rot6d=False, history_steps=1,
               state_chunk=False):
    """Load every episode of a split ("train" or "val") into flat arrays.

    Each frame is stored once (uint8). `pair_index` lists the positions t whose
    t+1 is in the same episode, so a pair never crosses an episode boundary.
    If `stats` is None, they are computed on the training split.
    `episodes` optionally restricts the split to a subset (e.g. for quick checks).
    Episodes without a video for `camera` are skipped (listed in "skipped_episodes").
    `quat_ref` (D1): canonical quaternion signs; `stats` must have been computed with it.
    Full splits read their frames from the memory-mapped cache (built on first use);
    subsets decode their videos directly and never touch the cache.
    `with_frames=False` (state-only models): tables only, "frames" is None. Episodes are
    still filtered by video, so the pairs are exactly those of an image model.
    `chunk=k` (E8): pairs are the t with a(t-1) .. a(t+k-1) in the episode (1 <= t <= T-k),
    and the split carries "chunk_factor" (needs stats["action_chunk"]) for get_pairs.
    `keep_ranges` (B1): pairs only where the whole window (t, t+1 or t-1 .. t+k-1) lies in
    the episode's kept rows; frames, states and actions stay complete (the cache is unchanged).
    "n_pairs_untrimmed" = the count without keep_ranges, for comparison.
    `history=True` (D3): the split carries "history" (N, state_dim + action_dim) float32, the
    scaled h(t) at every pair row (needs stats["history_scale"]), for get_pairs, and
    "n_history_fallback" (pairs whose Δs / Δa fell back to 0).
    NEW (history steps) `history_steps=K`: "history" is (N, K * (state_dim + action_dim)),
    lag-major blocks [Δs(t), Δa(t-1)] | [Δs(t-1), Δa(t-2)] | ..., every block divided by the
    same history scale; block 0 = the K = 1 array exactly. K > 1 adds
    "n_history_fallback_per_lag" (K counts each for Δs and Δa).
    NEW (Phase 2) `absolute=True` (needs `chunk`): the split carries the marker "absolute", and
    get_pairs gives the full model the state-only R1-C inputs and target: anchor_input =
    a_n(t-1) and the absolute chunk a_n(t+i) (chunk_absolute_targets) instead of the offsets.
    NEW (A1) `rot6d=True`: the action with 6D orientation (load_table); `stats` must have been
    computed with it. Checked: the names fit the array and the stats, and they are 6D exactly
    when rot6d is on (a script that forgets the flag for a 6D run stops here).
    NEW (C2) `state_chunk=True` (needs stats["state_chunk"]): the split carries
    "state_chunk_factor" (k, state_dim), "state_chunk_outputs" and "state_last_row" (the last
    row of each row's episode), and get_pairs adds the future-state targets s_n(t+1..t+k), one
    per state group (state_chunk_targets: past the episode's last row, its last state is
    repeated; "n_state_chunk_clamped" counts those pairs).
    """
    check_split(split)
    if history_steps < 1 or (history_steps > 1 and not history):   # NEW (history steps)
        raise ValueError(f"history_steps={history_steps} needs history=True and K >= 1")
    if absolute and chunk is None:
        raise ValueError("absolute=True needs chunk (the absolute chunk a_n(t..t+k-1))")
    action_names = feature_names(root, rot6d)[1]   # NEW (A1): raises if rot6d finds no quaternion
    from_cache = with_frames and use_cache and episodes is None
    if episodes is None:
        episodes = get_split_episodes(split, root)
    episodes, skipped = drop_missing_videos(split, episodes, camera, root)
    if stats is None:
        train_eps, _ = drop_missing_videos("train", get_split_episodes("train", root),
                                           camera, root, verbose=False)
        stats = compute_norm_stats(train_eps, root, quat_ref, keep_ranges, rot6d)
    # NEW (A1): the representation of the names, the arrays and the stats must agree
    if len(stats["action"]["mean"]) != len(action_names):
        raise ValueError(f"the stats have {len(stats['action']['mean'])} action dims, the "
                         f"{'6D' if rot6d else 'quaternion'} names {len(action_names)}: "
                         f"were they computed with the other rot6d setting?")
    # 6D names exactly when rot6d is on, and then no quaternion left (a dataset without any
    # quaternion is valid with rot6d off: feature_names already raised if it is on)
    if bool(rot6d_starts(action_names)) != rot6d or (rot6d and quaternion_starts(action_names)):
        raise ValueError(f"rot6d={rot6d} but the action names are {action_names}")

    # allocate once, so all frames never exist twice in memory
    lengths = load_episode_lengths(root)
    N = sum(lengths[ep] for ep in episodes)
    if not with_frames:
        frames = None
    elif from_cache:
        frames = cached_frames(split, episodes, camera, size, root, cache_dir)
    else:
        frames = np.empty((N, size, size, 3), np.uint8)
    state_dim, action_dim = feature_dims(root, rot6d)
    states = np.empty((N, state_dim), np.float32)
    actions = np.empty((N, action_dim), np.float32)
    episode_index = np.empty(N, np.int64)
    last_row = np.empty(N, np.int64)   # NEW (C2): the last row of each row's episode
    pair_index = []
    n_untrimmed = 0

    start = 0
    for ep in episodes:
        ep_states, ep_actions = load_table(ep, root, quat_ref, rot6d)
        assert ep_actions.shape[1] == len(action_names), \
            f"episode {ep}: {ep_actions.shape[1]} action columns vs {len(action_names)} names"
        T = len(ep_states)
        assert T == lengths[ep], f"episode {ep}: {T} rows vs {lengths[ep]} in episodes.jsonl"
        if with_frames and not from_cache:
            ep_frames = load_frames(ep, camera=camera, size=size, root=root)
            assert len(ep_frames) == T, f"episode {ep}: {len(ep_frames)} frames vs {T} rows"
            frames[start:start + T] = ep_frames
        states[start:start + T] = normalise(ep_states, stats, "observation.state")
        actions[start:start + T] = normalise(ep_actions, stats, "action")
        episode_index[start:start + T] = ep
        last_row[start:start + T] = start + T - 1
        # plain: t and t+1 in the kept rows; E8 chunk: anchor t-1 and the whole chunk in them
        lo, hi = kept_window(ep, T, keep_ranges)                 # (0, T-1) without keep_ranges
        pair_index.append(start + pair_positions(lo, hi, chunk))
        n_untrimmed += len(pair_positions(0, T - 1, chunk))
        start += T

    pair_index = np.concatenate(pair_index)
    if keep_ranges is not None:
        print(f"{split}: {len(pair_index)} pairs kept of {n_untrimmed} "
              f"({len(pair_index) / max(n_untrimmed, 1) - 1:+.1%}, keep ranges)")
    out = {
        "frames": frames,                 # (N, size, size, 3) uint8, or None (with_frames=False)
        "states": states,                 # (N, state_dim) normalised
        "actions": actions,               # (N, action_dim) normalised
        "episode_index": episode_index,   # (N,) which episode each frame is from
        "pair_index": pair_index,         # (P,) valid t, with t+1 = t + 1
        "n_pairs_untrimmed": n_untrimmed, # P without keep_ranges (= P when it is None)
        "skipped_episodes": skipped,      # episodes dropped: no video for `camera`
        "stats": stats,
        **({} if chunk is None else {"chunk_factor": chunk_factor(stats)}),   # E8: (k, action_dim)
        **({"absolute": True} if absolute else {}),   # NEW (Phase 2): marker for get_pairs
    }
    if state_chunk:   # NEW (C2): the future-state targets (get_pairs, state_chunk_targets)
        k = stats["state_chunk"]["k"]
        out["state_chunk_factor"] = state_chunk_factor(stats)
        out["state_chunk_outputs"] = state_chunk_outputs(stats)
        out["state_last_row"] = last_row
        out["n_state_chunk_clamped"] = int((pair_index + k > last_row[pair_index]).sum())
        print(f"{split}: state chunk k = {k}, last state repeated (episode end) on "
              f"{out['n_state_chunk_clamped']} of {len(pair_index)} pairs")
    if history:   # NEW (history): h(t) / scale at the pair rows (other rows are never read)
        h, ok_s, ok_a = history_changes(out, keep_ranges)
        scale = np.asarray(stats["history_scale"]["scale"], np.float64)
        D = len(scale)
        out["history"] = np.zeros((N, history_steps * D), np.float32)
        out["history"][pair_index, :D] = (h / scale).astype(np.float32)
        out["n_history_fallback"] = {"state": int((~ok_s).sum()), "action": int((~ok_a).sum())}
        if history_steps > 1:   # NEW (history steps): lags 2..K, block by block, same scale
            per_lag = {"state": [out["n_history_fallback"]["state"]],
                       "action": [out["n_history_fallback"]["action"]]}
            for lag in range(2, history_steps + 1):
                h, ok_s, ok_a = history_lag_changes(out, keep_ranges, lag)
                out["history"][pair_index, (lag - 1) * D:lag * D] = (h / scale).astype(np.float32)
                per_lag["state"].append(int((~ok_s).sum()))
                per_lag["action"].append(int((~ok_a).sum()))
            out["n_history_fallback_per_lag"] = per_lag
            print(f"{split}: history K = {history_steps}, fallback per lag: Δs {per_lag['state']}, "
                  f"Δa {per_lag['action']}")
        print(f"{split}: history fallback (change = 0) on {out['n_history_fallback']['state']} "
              f"pairs for Δs, {out['n_history_fallback']['action']} for Δa, of {len(pair_index)}")
    return out


def chunk_targets(data, t):
    """E8: (a_n(t+i) - a_n(t-1)) * F for i = 0..k-1, shape (B, k, action_dim): the chunk
    offsets in option-C units. Used by get_pairs and by the label-only baselines."""
    F = data["chunk_factor"]                       # (k, action_dim)
    steps = t[:, None] + np.arange(len(F))         # (B, k): t, t+1, ..., t+k-1
    anchor = data["actions"][t - 1][:, None]       # (B, 1, D): a_n(t-1), the last command
    return ((data["actions"][steps] - anchor) * F).astype(np.float32)

# NEW (absolute): the state-only actor's --absolute target, and the conversions to and from
# the option-C offsets, so an absolute prediction is measured by the same chunk_metrics as E8.
def chunk_absolute_targets(data, t):
    """--absolute: a_n(t+i) for i = 0..k-1, shape (B, k, action_dim), z-scored (no offset, no F)."""
    steps = t[:, None] + np.arange(len(data["chunk_factor"]))   # (B, k): t, t+1, ..., t+k-1
    return data["actions"][steps].astype(np.float32)

def state_chunk_targets(data, t):
    """NEW (C2): s_n(t+i) for i = 1..k, shape (B, k, state_dim), normalised (no offset, no F):
    the future-state heads' absolute target (their loss is on (ŝ - s) * F_s, s_n(t) cancels).
    A step past the episode's last row repeats its last state, so a target never leaves the
    episode (the actor's pairs end at t+k-1; t+k can be past the end)."""
    k = len(data["state_chunk_factor"])
    steps = np.minimum(t[:, None] + np.arange(1, k + 1), data["state_last_row"][t][:, None])
    return data["states"][steps].astype(np.float32)

def absolute_to_offsets(pred_abs, anchor_n, F):
    """(B, k, D) absolute a_n -> option-C offsets (a_n - a_n(t-1)) * F: chunk_targets' units."""
    return (np.asarray(pred_abs) - np.asarray(anchor_n)[:, None]) * F

def offsets_to_absolute(off, anchor_n, F):
    """The inverse: option-C offsets -> absolute a_n = a_n(t-1) + offsets / F."""
    return np.asarray(anchor_n)[:, None] + np.asarray(off) / F


def get_pairs(data, idx):
    """Turn pair positions t (from data["pair_index"]) into the model's inputs/targets.
    Images become float in [0, 1] only here, for this batch."""
    t = np.asarray(idx)
    images_t = data["frames"][t].astype(np.float32) / 255.0
    images_t1 = data["frames"][t + 1].astype(np.float32) / 255.0
    inputs = {
        "image_input":    images_t,                                  # frame t
        "state_input":    data["states"][t],                         # state t
        "language_input": np.zeros((len(t), 512), np.float32),       # one task: no information
        "action_input":   data["actions"][t],                        # action t
    }
    targets = {
        "action_output":     data["actions"][t],       # actor head: imitate action t
        "next_state_output": data["states"][t + 1],    # world model: state t+1
        "next_image_output": images_t1,                # world model: frame t+1
    }
    if "chunk_factor" in data:   # E8: the actor imitates the chunk offsets instead
        targets["action_output"] = chunk_targets(data, t)
    if data.get("absolute"):     # NEW (Phase 2): R1-C, a_n(t-1) in, the absolute chunk out
        inputs["anchor_input"] = chunk_anchors(data, t)[0]
        targets["action_output"] = chunk_absolute_targets(data, t)
    if "history" in data:        # NEW (history): [Δs(t), Δa(t-1)] (| older lags) / scale
        inputs["history_input"] = data["history"][t]
    if "state_chunk_factor" in data:   # NEW (C2): s_n(t+1..t+k), one target per state group
        future = state_chunk_targets(data, t)
        for name, dims in data["state_chunk_outputs"]:
            targets[name] = future[:, :, dims]
    return inputs, targets