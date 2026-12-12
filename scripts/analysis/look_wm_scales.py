"""Phase C0: how big is each head's loss and push on the shared encoder, before choosing the
WM loss weights? B1's model (the Phase A setup, simple_cnn, avg) with every head trained, on
--max-episodes, in two short loops (nothing is saved to any run):

  fresh  B1's initial weights (seed 0). Each step: the actor's gradient trains the encoder and
         the actor; each WM head's gradient trains only its OWN layers (stop at the encoder).
         So the encoder follows B1's WM-off path while the WM heads catch up, and nothing
         depends on the WM weights still to be chosen.
  b1     B1's best weights (encoder shaped by imitation for 122 checks; WM heads still at
         their initial values). Each step trains only the WM heads' own layers.

At the start and the end of each loop, on the same val pairs:
  - each head's loss: actor = the run's loss (L1 on option-C offsets), next state = MSE
    (group-minmax units, --state-skip), next image = MSE ([0, 1] pixels);
  - its reference lines on the same pairs: actor stand-still / constant velocity; state
    copy_state / constant velocity; image copy_frame / constant velocity (2 f(t) - f(t-1));
  - each head's gradient on the encoder's variables, ||g_k|| over fixed val batches, and the
    cosines between heads.
During each loop: the same norms on every training batch (median over windows, because the
image push oscillates within a few steps: diary 11-24).
Then the weights w_k that put a WM head at a fraction rho of the actor: w_k = rho ||g_a|| /
||g_k|| (push) or w_k = rho L_a / L_k (loss). Writes outputs/analysis/wm_scales/<label>.json.

    python -m scripts.analysis.look_wm_scales [--train-episodes 40 --val-episodes 8 --steps 500]
NEW (C1): --run <run> --steps 0 measures another run at its best weights (no loop, no fresh
point): its heads' losses, the push of each head on the encoder and the cosines, e.g. C1's
real image ÷ actor push at its best check.
    python -m scripts.analysis.look_wm_scales --run <run> --steps 0 --label <label>
NEW (C2): any set of heads (the model's outputs): with --state-chunk k on B1, the future-state
heads are added (their scale from the full train split, in memory; their weights do not
matter here, see "fresh"), with their L1 loss and copy / constant-velocity lines: C2-0, the
push of each group's head before choosing its weight. A --state-chunk run measures its own.
    python -m scripts.analysis.look_wm_scales --state-chunk 16 --label c2-0
"""
import argparse
import json

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import data, metrics
from models.pipeline import make_dataset
from models.references import constvel_state, copy_state_mse
from models.run_config import (CHUNK_FLOOR_C, LOSSES, OUTPUTS, STATE_CHUNK_LOSS, build_model,
                               dataset_root, run_history_steps, run_keep_ranges, run_quat_ref,
                               run_rot6d, run_state_chunk, save_json)
from models.state_only import offset_loss

B1 = "star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-wmoff-abs-skipoff-l1-aug-actavg-rot6d-gminmax-histk4-val1000-seed0"
SHORT = {"action_output": "actor", "next_state_output": "state", "next_image_output": "image"}
short = lambda h: SHORT.get(h, h.replace("future_", ""))   # NEW (C2): future_<group> -> <group>
N_GRAD_BATCHES = 20   # fixed val batches for the gradient norms (640 pairs at batch 32)
RHOS = (0.1, 0.3, 1.0)


# --- A: data and model ---
def load(cfg, stats, out, split, n):
    root = dataset_root(cfg)
    return data.load_split(split, root=root, stats=stats,
                           quat_ref=run_quat_ref(cfg, out),
                           episodes=data.get_split_episodes(split, root)[:n], chunk=cfg["chunk"],
                           keep_ranges=run_keep_ranges(cfg, out), history=cfg["history"],
                           absolute=True, rot6d=run_rot6d(cfg),
                           history_steps=run_history_steps(cfg),
                           state_chunk=bool(run_state_chunk(cfg)))   # NEW (C2)

def head_losses(cfg, stats):
    """Per-sample loss of each head, exactly as compiled (build_model): the actor's offset
    loss with the run's base loss, MSE for the state and the image."""
    F = data.chunk_factor(stats)
    actor = offset_loss(F, LOSSES[cfg["loss"]][1])
    mse = lambda y, p: keras.ops.mean(keras.ops.square(y - p), axis=tuple(range(1, len(p.shape))))
    out = {"action_output": lambda y, p: keras.ops.mean(actor(y, p), axis=-1),   # mean over k
           "next_state_output": mse, "next_image_output": mse}
    if run_state_chunk(cfg):   # NEW (C2): L1 on (ŝ - s) * F_s per group, as build_model
        F_s = data.state_chunk_factor(stats)
        for name, dims in data.state_chunk_outputs(stats):
            f = offset_loss(F_s[:, dims], LOSSES[STATE_CHUNK_LOSS][1])
            out[name] = lambda y, p, f=f: keras.ops.mean(f(y, p), axis=-1)
    return out

def variable_groups(model, losses, x, y):
    """encoder = variables that both the actor and a WM head reach; actor = the actor's
    others; wm = variables the actor never reaches (None gradient)."""
    v, heads = model.trainable_variables, model.output_names
    with tf.GradientTape(persistent=True) as tape:
        out = dict(zip(heads, model(x, training=True)))
        L = {h: keras.ops.mean(losses[h](y[h], out[h])) for h in heads}
    g = {h: tape.gradient(L[h], v) for h in heads}
    reach = {h: [gi is not None for gi in g[h]] for h in heads}
    wm = [h for h in heads if h != "action_output"]
    enc = [reach["action_output"][j] and any(reach[h][j] for h in wm) for j in range(len(v))]
    return {"encoder": [x for x, e in zip(v, enc) if e],
            "actor": [x for x, a, e in zip(v, reach["action_output"], enc) if a and not e],
            "wm": [x for x, a in zip(v, reach["action_output"]) if not a]}


# --- B: measurements ---
def flat_norm(gs):
    return float(tf.sqrt(sum(tf.reduce_sum(tf.square(g)) for g in gs)))

def flat_cos(a, b):
    dot = float(sum(tf.reduce_sum(x * y) for x, y in zip(a, b)))
    na, nb = flat_norm(a), flat_norm(b)
    return dot / (na * nb) if na > 0 and nb > 0 else None

def encoder_push(model, losses, enc, batches):
    """||sum over the fixed batches of dL_k/d(encoder)|| per head (Σ over batches, as
    look_encoder_gradients did on 11-23), and the cosines between heads."""
    heads = model.output_names
    tot = {h: [tf.zeros_like(v) for v in enc] for h in heads}
    for x, y in batches:
        with tf.GradientTape(persistent=True) as tape:
            out = dict(zip(heads, model(x, training=False)))
            L = {h: keras.ops.mean(losses[h](y[h], out[h])) for h in heads}
        for h in heads:
            tot[h] = [t if g is None else t + g for t, g in zip(tot[h], tape.gradient(L[h], enc))]
    res = {"norm": {short(h): flat_norm(tot[h]) / len(batches) for h in heads}}
    for h in heads[1:]:   # NEW (C2): the actor vs every WM head (cos_actor_state, _image, ...)
        res[f"cos_actor_{short(h)}"] = flat_cos(tot["action_output"], tot[h])
    res["cos_state_image"] = flat_cos(tot["next_state_output"], tot["next_image_output"])
    return res

def val_losses(model, losses, val, batch=256):
    t, tot = val["pair_index"], {h: 0.0 for h in model.output_names}
    for i in range(0, len(t), batch):
        x, y = data.get_pairs(val, t[i:i + batch])
        out = dict(zip(model.output_names, model(x, training=False)))
        for h in tot:
            tot[h] += float(keras.ops.sum(losses[h](y[h], out[h])))
    return {short(h): tot[h] / len(t) for h in tot}

def reference_lines(val, stats, keep_ranges, loss_name):
    """The no-learning lines on the same val pairs, in each head's loss units."""
    t = val["pair_index"]
    base = LOSSES[loss_name][1]
    true_c = data.chunk_targets(val, t)                              # option-C offsets
    cv_c = metrics.chunk_baselines(*data.chunk_anchors(val, t), stats)["constvel"]
    actor = {"standstill": float(np.mean(base(np.zeros_like(true_c), true_c))),
             "constvel": float(np.mean(base(cv_c.astype(np.float32), true_c)))}
    s_next = val["states"][t + 1].astype(np.float64)
    cv_s, _ = constvel_state(val, keep_ranges)
    state = {"copy": copy_state_mse(val), "constvel": float(np.mean((cv_s - s_next) ** 2))}
    # image: copy f(t), constant velocity clip(2 f(t) - f(t-1)) (copy where t-1 is another episode)
    ep, fr = val["episode_index"], val["frames"]
    prev = np.where((t >= 1) & (ep[np.maximum(t - 1, 0)] == ep[t]), t - 1, t)
    copy_sum = cv_sum = 0.0
    for i in range(0, len(t), 256):
        sl = slice(i, i + 256)
        f0, fp = fr[t[sl]].astype(np.float32) / 255, fr[prev[sl]].astype(np.float32) / 255
        f1 = fr[t[sl] + 1].astype(np.float32) / 255
        copy_sum += float(np.sum(np.mean((f0 - f1) ** 2, axis=(1, 2, 3))))
        cv_sum += float(np.sum(np.mean((np.clip(2 * f0 - fp, 0, 1) - f1) ** 2, axis=(1, 2, 3))))
    image = {"copy": copy_sum / len(t), "constvel": cv_sum / len(t)}
    res = {"actor": actor, "state": state, "image": image}
    if "state_chunk_outputs" in val:   # NEW (C2): each future head's lines, in its L1 units
        k = len(val["state_chunk_factor"])
        m = metrics.state_chunk_metrics({n: np.zeros((len(t), k, len(d)))
                                         for n, d in val["state_chunk_outputs"]},
                                        val, stats, data.prev_in_window(val, keep_ranges))
        for name, _ in val["state_chunk_outputs"]:
            g = short(name)
            res[g] = {w: m[f"state_chunk/{g}/mean/{w}_l1"] for w in ("copy", "constvel")}
    return res


# --- C: the two loops ---
def unit_layers(model):
    """NEW (C2-0): the ReLU layers whose dead units we count: the future heads' hidden Dense
    and the decoder's latent (when present)."""
    return [l.name for l in model.layers if l.name.endswith("_hidden") or l.name == "latent"]


def active_units(model, names, x):
    """NEW (C2-0): per layer, the number of units > 0 for at least one pair of the batch x."""
    sub = keras.Model(model.inputs, [model.get_layer(n).output for n in names])
    outs = sub(x, training=False)
    outs = outs if isinstance(outs, (list, tuple)) else [outs]
    return {short(n): int(np.sum(np.any(np.asarray(o) > 0, axis=0))) for n, o in zip(names, outs)}


def run_loop(model, losses, groups, train_ds, steps, encoder_learns, probe=None):
    """steps optimiser steps; returns the per-step encoder norms (actor, state, image).
    NEW (C2-0) probe = a val batch x: active units of unit_layers() after 0, 5, 20, 100 and
    `steps` steps -> also returned, as {step: {layer: count}}."""
    opt = keras.optimizers.Adam(learning_rate=3e-4)
    trained = (groups["encoder"] + groups["actor"] if encoder_learns else []) + groups["wm"]
    enc, n_enc = groups["encoder"], len(groups["encoder"])

    heads = model.output_names

    @tf.function
    def step(x, y):
        with tf.GradientTape(persistent=True) as tape:
            out = dict(zip(heads, model(x, training=True)))
            L = {h: keras.ops.mean(losses[h](y[h], out[h])) for h in heads}
            L_wm = tf.add_n([L[h] for h in heads[1:]])   # inside the tape; every WM head
        # None -> 0 by hand: unconnected_gradients="zero" fails on Keras 3 variables (TF 2.x)
        grad = lambda t, vs: [tf.zeros(v.shape) if g is None else g
                              for v, g in zip(vs, tape.gradient(t, vs))]
        ga = grad(L["action_output"], enc + groups["actor"])
        gw = grad(L_wm, groups["wm"])
        ge = [grad(L[h], enc) for h in heads]
        grads = (ga if encoder_learns else []) + gw   # WM: its own layers only
        opt.apply_gradients(zip(grads, trained))
        norms = [tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(g)) for g in gs])) for gs in ge]
        return tf.stack(norms), tf.stack([L[h] for h in heads])

    trace, units = [], {}
    names = unit_layers(model) if probe is not None else []
    at = {0, 5, 20, 100, steps}
    for k, (x, y) in enumerate(train_ds.take(steps)):
        if k in at and names:
            units[k] = active_units(model, names, probe)
        norms, L = step(x, y)
        trace.append(np.concatenate([norms.numpy(), L.numpy()]))
    if steps in at and names:
        units[steps] = active_units(model, names, probe)
    return np.array(trace), units   # trace (steps, 2 x heads): ||g_h|| per head, then L_h per head

def windows(trace, steps, heads):
    """Medians over windows of steps; heads in the model's output order (actor first)."""
    out, n = {}, len(heads)
    names = [short(h) for h in heads]
    for lo, hi in ((2, 10), (11, 100), (max(steps - 99, 2), steps)):
        w = trace[lo - 1:hi]
        o = {"median ||g_actor||": float(np.median(w[:, 0]))}
        for j, g in enumerate(names[1:], 1):
            r = w[:, j] / w[:, 0]
            o[f"median ||g_{g}|| / ||g_actor||"] = float(np.median(r))
            o[f"{g} ratio p10-p90"] = [float(np.percentile(r, 10)), float(np.percentile(r, 90))]
        o["median L " + " / ".join(names)] = [float(np.median(w[:, n + j])) for j in range(n)]
        out[f"steps {lo}-{hi}"] = o
    return out

def weights(point):
    """w_k for a WM head at a fraction rho of the actor (push and loss)."""
    n, L = point["push"]["norm"], point["loss"]
    out = {}
    for k in [h for h in n if h != "actor"]:
        out[k] = {f"rho {r}": {"push": r * n["actor"] / n[k] if n[k] > 0 else None,
                               "loss": r * L["actor"] / L[k]} for r in RHOS}
    return out


# --- D: main ---
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--train-episodes", type=int, default=40)
    p.add_argument("--val-episodes", type=int, default=8)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--label", default="c0")
    p.add_argument("--run", default=B1, help="the run whose config and best weights are used")
    p.add_argument("--state-chunk", type=int, default=None,
                   help="NEW (C2): add the future-state heads (k steps) to the run's model")
    args = p.parse_args()

    out_dir = OUTPUTS / args.run
    cfg = json.loads((out_dir / "config.json").read_text())
    stats = data.load_norm_stats(out_dir / "norm_stats.json")
    if args.state_chunk:   # NEW (C2): the heads and their train scale, in memory only
        root = dataset_root(cfg)
        eps, _ = data.drop_missing_videos("train", data.get_split_episodes("train", root),
                                          root=root, verbose=False)
        stats["state_chunk"] = data.compute_state_chunk_scale(
            eps, root, run_quat_ref(cfg, out_dir), args.state_chunk, CHUNK_FLOOR_C,
            run_keep_ranges(cfg, out_dir))
        cfg = {**cfg, "state_chunk": args.state_chunk,
               "w_state_groups": {g: 1.0 for g in stats["state_chunk"]["names"]}}
    keras.utils.set_random_seed(cfg["seed"])
    train = load(cfg, stats, out_dir, "train", args.train_episodes)
    val = load(cfg, stats, out_dir, "val", args.val_episodes)
    print(f"train {len(train['pair_index'])} pairs ({args.train_episodes} episodes), "
          f"val {len(val['pair_index'])} pairs ({args.val_episodes} episodes)")
    losses = head_losses(cfg, stats)
    grad_batches = [data.get_pairs(val, val["pair_index"][i * 32:(i + 1) * 32])
                    for i in range(min(N_GRAD_BATCHES, len(val["pair_index"]) // 32))]
    result = {"run": args.run, "args": vars(args), "lines": reference_lines(
        val, stats, run_keep_ranges(cfg, out_dir), cfg["loss"])}
    print(json.dumps(result["lines"], indent=1))

    # B1 (C0): both points with the loops; another run with --steps 0: its best weights only
    # NEW (C2-0): with --state-chunk any run gets both loops (its best weights = "best")
    modes = ("fresh", "b1") if args.run == B1 else (("fresh", "best") if args.state_chunk else ("best",))
    for mode in modes:
        keras.utils.set_random_seed(cfg["seed"])   # seed 0, as B1 (fresh: its kind of start)
        model = build_model(cfg, stats)
        if mode != "fresh":
            if args.state_chunk:   # NEW (C2): B1's weights layer by layer (same names), heads new
                base = build_model({k: v for k, v in cfg.items()
                                    if k not in ("state_chunk", "w_state_groups")}, stats)
                base.load_weights(str(out_dir / "best.weights.h5"))
                # by order, not name: a second model in one process gets other auto names
                #   (conv2d_8 ...); the heads' layers are left out, every shape is checked
                src = [l for l in base.layers if l.weights]
                dst = [l for l in model.layers if l.weights and not l.name.startswith("future_")]
                assert len(src) == len(dst), (len(src), len(dst))
                for a, b in zip(src, dst):
                    wa = a.get_weights()
                    assert [w.shape for w in wa] == [w.shape for w in b.get_weights()], (a.name, b.name)
                    b.set_weights(wa)
            else:
                model.load_weights(str(out_dir / "best.weights.h5"))
        groups = variable_groups(model, losses, *grad_batches[0])
        sizes = {k: int(sum(np.prod(v.shape) for v in vs)) for k, vs in groups.items()}
        res = {"variables": sizes}
        for when in ("start", "end") if args.steps else ("start",):
            if when == "end":
                ds = make_dataset(train, cfg["batch_size"], shuffle=True, seed=cfg["seed"],
                                  repeat=True, augment=cfg["augment"])
                trace, units = run_loop(model, losses, groups, ds, args.steps, mode == "fresh",
                                        probe=grad_batches[0][0])
                res["during"] = windows(trace, args.steps, model.output_names)
                res["active_units"] = units   # NEW (C2-0)
                print(mode, "active units", json.dumps(units))
            pt = {"loss": val_losses(model, losses, val),
                  "push": encoder_push(model, losses, groups["encoder"], grad_batches)}
            pt["weights"] = weights(pt)
            res[when] = pt
            print(mode, when, json.dumps(pt, indent=1))
        if args.steps:
            print(mode, "during", json.dumps(res["during"], indent=1))
        result[mode] = res
    (OUTPUTS / "analysis" / "wm_scales").mkdir(parents=True, exist_ok=True)
    save_json(result, OUTPUTS / "analysis" / "wm_scales" / f"{args.label}.json")
    print("->", OUTPUTS / "analysis" / "wm_scales" / f"{args.label}.json")


if __name__ == "__main__":
    main()
