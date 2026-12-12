"""Phase B (B1 / B2 / B3a): does the actor of an image run USE the image?

Evaluation only (nothing trains), on the run's full val pairs (keep ranges as in training),
the run's best weights, rebuilt by look_phase_a.load_run (the same code as the comparison):

  (a) real    the real frame t of every pair
  (b) other   frame t replaced by a frame of a DIFFERENT val episode (a random row of another
              episode, fixed seed): the scene of the wrong demonstration
  (c) mean    frame t replaced by the mean train frame (the mean of N_MEAN train frames drawn
              with a fixed seed): no scene at all
For each: the actor loss on the option-C offsets per pair (the run's loss, L1 or Huber; the
val_action_output_loss of Keras is a mean of batch means, so it can differ slightly) and the
mm / degree means of the run's tool, and their relative change vs (a).
State, a(t-1) and the history are never changed, so the difference is the image's alone.

Reading (threshold THRESH = 1 %, about one seed spread of R0):
  (b) and (c) within 1 % of (a)          -> image ignored
  (b) worse by >= 1 %, (c) within 1 %    -> image used as an episode ID (a familiar scene)
  (b) and (c) worse by >= 1 %            -> image used (it carries information)
  anything else (e.g. better without)    -> printed as is

Also, the first Dense layer of the actor (kernel rows = [image | state | language | a(t-1) |
history]): mean |weight| per input block, and mean |weight| x the input's std on val (a weight
on an input that hardly varies does little; ResNet features after fine-tuning are mostly 0).

NEW (C1): for a run whose WM image head trains (w_next_image > 0), also the next-image MSE
under (a), (b), (c): the input frame t replaced, the target frame t+1 always the REAL one.
Does the world model itself use the frame it is given?

  python -m scripts.analysis.check_image_use --run <run>
-> outputs/analysis/image_use/<run>.json

NEW (C1b) --zero-history: does the image overlap the history? A 2x2 of frame (real / mean train
frame) x history input (real / all 0), on the same val pairs:
  (a) real frame, real history    (c) mean frame, real history
  (d) real frame, history = 0     (e) mean frame, history = 0
history penalty = d/a - 1; image penalty with history = c/a - 1, without = e/d - 1. Overlap: the
image matters more once the history is gone. (a) and (d) also per START/STOP group (the masks of
look_phase_a, rebuilt from the data). State-only runs (K4): (a) and (d) only. History = 0 means
"no motion in the last K steps" (seen at window starts), not "missing".
  python -m scripts.analysis.check_image_use --run <run> --zero-history
-> outputs/analysis/history_overlap/<run>.json
"""
import argparse
import json
import sys

import numpy as np

from models import data, metrics
from models.run_config import OUTPUTS, loss_weights, save_json
from scripts.analysis.look_phase_a import load_run

SEED, N_MEAN, N_STD, THRESH = 0, 4000, 4096, 0.01


def other_episode_rows(episode, rng):
    """For every frame row, a random row of a different episode (fixed seed)."""
    n = len(episode)
    perm = rng.permutation(n)
    bad = episode[perm] == episode
    while bad.any():
        perm[bad] = rng.integers(0, n, bad.sum())
        bad = episode[perm] == episode
    return perm


def scores(val, pred_abs, stats, names_a, loss):
    t = val["pair_index"]
    anchor_n = data.chunk_anchors(val, t)[0]
    change = data.absolute_to_offsets(pred_abs, anchor_n, val["chunk_factor"])
    true = data.chunk_targets(val, t)
    d = change - true   # option C: the run's loss is on this difference
    per_pair = np.abs(d) if loss == "l1" else np.where(np.abs(d) <= 1, 0.5 * d ** 2, np.abs(d) - 0.5)
    m = metrics.chunk_metrics(change, true, anchor_n, stats, names_a)
    mm = next(v for k, v in m.items() if k.endswith("_mm/mean"))
    deg = next(v for k, v in m.items() if k.endswith("ori_deg/mean"))
    return {"loss": float(per_pair.mean()), "mm": float(mm), "deg": float(deg)}


def first_dense_blocks(model, cfg, val, stats, root, rot6d):
    """Mean |w| and mean |w| x input std per input block of the actor's first Dense layer."""
    import keras
    state_dim, action_dim = data.feature_dims(root, rot6d)
    concat = next(l for l in model.layers if isinstance(l, keras.layers.Concatenate)
                  and "anchor_input" in [t._keras_history[0].name for t in l.input])   # the actor's
    # (the WM's Concatenate also takes state_input, but a(t-1) only enters the actor: R1-C runs)
    dense = next(l for l in model.layers if isinstance(l, keras.layers.Dense)
                 and l.input is concat.output)
    w = np.abs(dense.kernel.numpy())   # (rows, 256)
    hist = val["history"].shape[1] if "history" in val else 0
    img = w.shape[0] - state_dim - 512 - action_dim - hist
    edges = np.cumsum([0, img, state_dim, 512, action_dim, hist])
    names = ["image", "state", "language (zeros)", "a(t-1)", "history"]
    # the input's std on N_STD val pairs (fixed seed)
    from models.pipeline import make_dataset
    rng = np.random.default_rng(SEED)
    sub = {**val, "pair_index": np.sort(rng.choice(val["pair_index"], min(N_STD, len(val["pair_index"])),
                                                   replace=False))}
    feat_model = keras.Model(model.inputs, concat.output)
    x = np.concatenate([feat_model(b, training=False).numpy()
                        for b, _ in make_dataset(sub, 256, shuffle=False)])
    std = x.std(axis=0)
    out = {}
    for name, a, b in zip(names, edges[:-1], edges[1:]):
        if b > a:
            out[name] = {"rows": int(b - a), "mean_abs_w": float(w[a:b].mean()),
                         "mean_abs_w_x_std": float((w[a:b] * std[a:b, None]).mean()),
                         "share_inputs_std0": float(np.mean(std[a:b] == 0))}
    return out


def wm_image_mse(model, cond, val, batch=256):
    """NEW (C1): next-image MSE per pair (mean over pixels, then pairs) with the frames of
    `cond` as the input and val's real frame t+1 as the target (in `cond` it is replaced too)."""
    t, tot = val["pair_index"], 0.0
    for i in range(0, len(t), batch):
        x, _ = data.get_pairs(cond, t[i:i + batch])
        _, y = data.get_pairs(val, t[i:i + batch])
        img = model(x, training=False)[2].numpy()   # output 2 = next_image_output
        tot += float(np.sum(np.mean((img - y["next_image_output"]) ** 2, axis=(1, 2, 3))))
    return tot / len(t)


def mean_train_frame(cfg, root, stats, rot6d, rng):
    """The mean of N_MEAN train frames drawn with `rng` (condition (c))."""
    train = data.load_split("train", root=root, stats=stats, with_frames=True,
                            episodes=None if cfg.get("max_episodes") is None
                            else data.get_split_episodes("train", root)[:cfg["max_episodes"]],
                            rot6d=rot6d)
    rows = np.sort(rng.choice(len(train["frames"]), min(N_MEAN, len(train["frames"])), replace=False))
    return np.asarray(train["frames"][rows], np.float64).mean(axis=0).astype(np.float32)


def motion_groups(val, stats, root, rot6d):
    """NEW (C1b): look_phase_a's START/STOP masks from the data alone (they do not depend on the
    model): past move |pos a(t-1) - pos a(t-1-PAST)| (episode start: its first row) and future move
    = the true step-16 move of the commanded position, each split at its val median."""
    from scripts.analysis.look_phase_a import PAST, QUADRANTS
    t = val["pair_index"]
    names = data.feature_names(root, rot6d)[1]
    d = (data.rot6d_starts(names) if rot6d else data.quaternion_starts(names))[0]
    prefix = names[d].rsplit(".", 2)[0]
    pos = [names.index(f"{prefix}.{c}") for c in "xyz"]
    anchor_n = data.chunk_anchors(val, t)[0]
    anchor = data.unnormalise(anchor_n, stats, "action").astype(np.float64)
    move = data.chunk_targets(val, t) * data.chunk_scale_per_dim(stats)   # raw true offsets
    future = np.linalg.norm(move[:, -1][:, pos], axis=-1) * metrics.POSITION_TO_MM
    first_row = data.first_rows(val, None)[0][t]
    past_a = data.unnormalise(val["actions"][np.maximum(t - 1 - PAST, first_row)], stats,
                              "action").astype(np.float64)
    past = np.linalg.norm(anchor[:, pos] - past_a[:, pos], axis=-1) * metrics.POSITION_TO_MM
    pm, fm = past > np.median(past), future > np.median(future)
    return {name: (pm == p) & (fm == f) for name, p, f in QUADRANTS}


def group_scores(val, pred_abs, stats, names_a, masks):
    """NEW (C1b): mm / degree means of each START/STOP group."""
    t = val["pair_index"]
    anchor_n = data.chunk_anchors(val, t)[0]
    change = data.absolute_to_offsets(pred_abs, anchor_n, val["chunk_factor"])
    true = data.chunk_targets(val, t)
    out = {}
    for name, m in masks.items():
        g = metrics.chunk_metrics(change[m], true[m], anchor_n[m], stats, names_a)
        out[name] = {"pairs": int(m.sum()),
                     "mm": float(next(v for k, v in g.items() if k.endswith("_mm/mean"))),
                     "deg": float(next(v for k, v in g.items() if k.endswith("ori_deg/mean")))}
    return out


def history_overlap(args, cfg, stats, root, rot6d, predict, load):
    """NEW (C1b): the 2x2 frame x history test (see the docstring)."""
    image = cfg.get("model_type") != "state_only"
    names_a = data.feature_names(root, rot6d)[1]
    loss = cfg.get("loss", "huber")
    val = load("val")
    if "history" not in val:
        raise SystemExit(f"{args.run}: the run has no history input")
    zero = {**val, "history": np.zeros_like(val["history"])}
    masks = motion_groups(val, stats, root, rot6d)
    res, groups = {}, {}
    for k, split in (("a", val), ("d", zero)):
        pred = predict(split, True)
        res[k] = scores(split, pred, stats, names_a, loss)
        groups[k] = group_scores(split, pred, stats, names_a, masks)
    if image:
        rng = np.random.default_rng(SEED)
        other_episode_rows(val["episode_index"], rng)   # draws as the default mode does, so the
        # mean frame is the same one as in image_use/<run>.json (condition (c) is comparable)
        mean_frame = mean_train_frame(cfg, root, stats, rot6d, rng)
        for k, split in (("c", val), ("e", zero)):
            cond = {**split, "frames": np.broadcast_to(mean_frame, val["frames"].shape)}
            res[k] = scores(cond, predict(cond, True), stats, names_a, loss)
    rel = lambda x, y: {m: res[x][m] / res[y][m] - 1 for m in ("loss", "mm", "deg")}
    summary = {"history_penalty": rel("d", "a")}
    if image:
        summary["image_penalty_with_history"] = rel("c", "a")
        summary["image_penalty_without_history"] = rel("e", "d")

    print(f"{args.run}: {len(val['pair_index'])} val pairs, loss {loss} (option C, per pair)")
    labels = {"a": "real frame, real history", "c": "mean frame, real history",
              "d": "real frame, history = 0", "e": "mean frame, history = 0"}
    for k in sorted(res):
        r = res[k]
        print(f"  ({k}) {labels[k]:26s} loss {r['loss']:.4f}  mm {r['mm']:.4f}  deg {r['deg']:.4f}")
    for name, v in summary.items():
        print(f"  {name:30s} " + ", ".join(f"{m} {100 * x:+.2f} %" for m, x in v.items()))
    print("  per group, (a) -> (d): mm, deg")
    for name in masks:
        a, d = groups["a"][name], groups["d"][name]
        print(f"    {name:14s} {a['pairs']:5d}  mm {a['mm']:.4f} -> {d['mm']:.4f} ({100 * (d['mm'] / a['mm'] - 1):+.1f} %)"
              f"  deg {a['deg']:.4f} -> {d['deg']:.4f} ({100 * (d['deg'] / a['deg'] - 1):+.1f} %)")
    path = OUTPUTS / "analysis" / "history_overlap" / f"{args.run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json({"run": args.run, "n_val_pairs": int(len(val["pair_index"])), "seed": SEED,
               "n_mean_frames": N_MEAN, "conditions": res, "summary": summary,
               "groups": groups}, path)
    print(f"-> {path}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--zero-history", action="store_true",
                   help="NEW (C1b): the 2x2 frame x history test (also for state-only runs)")
    args = p.parse_args()
    cfg, stats, root, rot6d, model, load, predict = load_run(args.run)
    if args.zero_history:
        return history_overlap(args, cfg, stats, root, rot6d, predict, load)
    if cfg.get("model_type") == "state_only":
        raise SystemExit(f"{args.run}: a state-only run has no image")
    names_a = data.feature_names(root, rot6d)[1]
    loss = cfg.get("loss", "huber")
    val = load("val")
    rng = np.random.default_rng(SEED)

    wm = loss_weights(cfg)["next_image_output"] > 0   # NEW (C1): the WM image head trains
    res = {"real": scores(val, predict(val, True), stats, names_a, loss)}
    perm = other_episode_rows(val["episode_index"], rng)
    other = {**val, "frames": np.asarray(val["frames"][perm])}
    res["other"] = scores(other, predict(other, True), stats, names_a, loss)
    if wm:
        res["real"]["wm_image_mse"] = wm_image_mse(model, val, val)
        res["other"]["wm_image_mse"] = wm_image_mse(model, other, val)
    del other
    mean_frame = mean_train_frame(cfg, root, stats, rot6d, rng)
    mean = {**val, "frames": np.broadcast_to(mean_frame, val["frames"].shape)}
    res["mean"] = scores(mean, predict(mean, True), stats, names_a, loss)
    if wm:
        res["mean"]["wm_image_mse"] = wm_image_mse(model, mean, val)
    keys = ("loss", "mm", "deg") + (("wm_image_mse",) if wm else ())
    for k in ("other", "mean"):
        res[k]["rel"] = {m: res[k][m] / res["real"][m] - 1 for m in keys}

    rb, rc = res["other"]["rel"]["loss"], res["mean"]["rel"]["loss"]
    if abs(rb) < THRESH and abs(rc) < THRESH:
        reading = "image ignored"
    elif rb >= THRESH and abs(rc) < THRESH:
        reading = "image used as an episode ID"
    elif rb >= THRESH and rc >= THRESH:
        reading = "image used (carries information)"
    else:
        reading = "other pattern (see numbers)"

    blocks = first_dense_blocks(model, cfg, val, stats, root, rot6d)
    print(f"{args.run}: {len(val['pair_index'])} val pairs, loss {loss} (option C, per pair)")
    for k in ("real", "other", "mean"):
        r = res[k]
        rel = "" if k == "real" else "   vs real: " + ", ".join(f"{m} {100 * v:+.2f} %" for m, v in r["rel"].items())
        img = f"  WM image MSE {r['wm_image_mse']:.6f}" if wm else ""
        print(f"  ({'abc'[('real', 'other', 'mean').index(k)]}) {k:5s} loss {r['loss']:.4f}  mm {r['mm']:.4f}  deg {r['deg']:.4f}{img}{rel}")
    print(f"  reading (threshold {100 * THRESH:g} % on the loss): {reading}")
    print("  first actor Dense, per input block: rows, mean |w|, mean |w| x input std, share of inputs with std 0")
    for name, b in blocks.items():
        print(f"    {name:17s} {b['rows']:5d}  {b['mean_abs_w']:.5f}  {b['mean_abs_w_x_std']:.5f}  {b['share_inputs_std0']:.3f}")
    path = OUTPUTS / "analysis" / "image_use" / f"{args.run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json({"run": args.run, "n_val_pairs": int(len(val["pair_index"])), "seed": SEED,
               "n_mean_frames": N_MEAN, "threshold": THRESH, "conditions": res,
               "reading": reading, "first_dense": blocks}, path)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
