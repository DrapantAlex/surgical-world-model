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
"""
import argparse
import json

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import data, metrics
from models.pipeline import make_dataset
from models.references import constvel_state, copy_state_mse
from models.run_config import (LOSSES, OUTPUTS, build_model, dataset_root, run_history_steps,
                               run_keep_ranges, run_quat_ref, run_rot6d, save_json)
from models.state_only import offset_loss

B1 = "star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-wmoff-abs-skipoff-l1-aug-actavg-rot6d-gminmax-histk4-val1000-seed0"
HEADS = ("action_output", "next_state_output", "next_image_output")
SHORT = {"action_output": "actor", "next_state_output": "state", "next_image_output": "image"}
N_GRAD_BATCHES = 20   # fixed val batches for the gradient norms (640 pairs at batch 32)
RHOS = (0.1, 0.3, 1.0)


# --- A: data and model ---
def load(cfg, out, split, n):
    root = dataset_root(cfg)
    return data.load_split(split, root=root, stats=data.load_norm_stats(out / "norm_stats.json"),
                           quat_ref=run_quat_ref(cfg, out),
                           episodes=data.get_split_episodes(split, root)[:n], chunk=cfg["chunk"],
                           keep_ranges=run_keep_ranges(cfg, out), history=cfg["history"],
                           absolute=True, rot6d=run_rot6d(cfg),
                           history_steps=run_history_steps(cfg))

def head_losses(cfg, stats):
    """Per-sample loss of each head, exactly as compiled (build_model): the actor's offset
    loss with the run's base loss, MSE for the state and the image."""
    F = data.chunk_factor(stats)
    actor = offset_loss(F, LOSSES[cfg["loss"]][1])
    mse = lambda y, p: keras.ops.mean(keras.ops.square(y - p), axis=tuple(range(1, len(p.shape))))
    return {"action_output": lambda y, p: keras.ops.mean(actor(y, p), axis=-1),   # mean over k
            "next_state_output": mse, "next_image_output": mse}

def variable_groups(model, losses, x, y):
    """encoder = variables that both the actor and a WM head reach; actor = the actor's
    others; wm = variables the actor never reaches (None gradient)."""
    v = model.trainable_variables
    with tf.GradientTape(persistent=True) as tape:
        out = dict(zip(model.output_names, model(x, training=True)))
        L = {h: keras.ops.mean(losses[h](y[h], out[h])) for h in HEADS}
    g = {h: tape.gradient(L[h], v) for h in HEADS}
    reach = {h: [gi is not None for gi in g[h]] for h in HEADS}
    enc = [a and (s or i) for a, s, i in zip(*(reach[h] for h in HEADS))]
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
    tot = {h: [tf.zeros_like(v) for v in enc] for h in HEADS}
    for x, y in batches:
        with tf.GradientTape(persistent=True) as tape:
            out = dict(zip(model.output_names, model(x, training=False)))
            L = {h: keras.ops.mean(losses[h](y[h], out[h])) for h in HEADS}
        for h in HEADS:
            tot[h] = [t if g is None else t + g for t, g in zip(tot[h], tape.gradient(L[h], enc))]
    n = {SHORT[h]: flat_norm(tot[h]) / len(batches) for h in HEADS}
    a, s, i = (tot[h] for h in HEADS)
    return {"norm": n, "cos_actor_state": flat_cos(a, s), "cos_actor_image": flat_cos(a, i),
            "cos_state_image": flat_cos(s, i)}

def val_losses(model, losses, val, batch=256):
    t, tot = val["pair_index"], {h: 0.0 for h in HEADS}
    for i in range(0, len(t), batch):
        x, y = data.get_pairs(val, t[i:i + batch])
        out = dict(zip(model.output_names, model(x, training=False)))
        for h in HEADS:
            tot[h] += float(keras.ops.sum(losses[h](y[h], out[h])))
    return {SHORT[h]: tot[h] / len(t) for h in HEADS}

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
    return {"actor": actor, "state": state, "image": image}


# --- C: the two loops ---
def run_loop(model, losses, groups, train_ds, steps, encoder_learns):
    """steps optimiser steps; returns the per-step encoder norms (actor, state, image)."""
    opt = keras.optimizers.Adam(learning_rate=3e-4)
    trained = (groups["encoder"] + groups["actor"] if encoder_learns else []) + groups["wm"]
    enc, n_enc = groups["encoder"], len(groups["encoder"])

    @tf.function
    def step(x, y):
        with tf.GradientTape(persistent=True) as tape:
            out = dict(zip(model.output_names, model(x, training=True)))
            L = {h: keras.ops.mean(losses[h](y[h], out[h])) for h in HEADS}
            L_wm = L["next_state_output"] + L["next_image_output"]   # inside the tape
        # None -> 0 by hand: unconnected_gradients="zero" fails on Keras 3 variables (TF 2.x)
        grad = lambda t, vs: [tf.zeros(v.shape) if g is None else g
                              for v, g in zip(vs, tape.gradient(t, vs))]
        ga = grad(L["action_output"], enc + groups["actor"])
        gw = grad(L_wm, groups["wm"])
        ge = [grad(L[h], enc) for h in HEADS]
        grads = (ga if encoder_learns else []) + gw   # WM: its own layers only
        opt.apply_gradients(zip(grads, trained))
        norms = [tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(g)) for g in gs])) for gs in ge]
        return tf.stack(norms), tf.stack([L[h] for h in HEADS])

    trace = []
    for k, (x, y) in enumerate(train_ds.take(steps)):
        norms, L = step(x, y)
        trace.append(np.concatenate([norms.numpy(), L.numpy()]))
    return np.array(trace)   # (steps, 6): ||g_a||, ||g_s||, ||g_i||, L_a, L_s, L_i

def windows(trace, steps):
    out = {}
    for lo, hi in ((2, 10), (11, 100), (max(steps - 99, 2), steps)):
        w = trace[lo - 1:hi]
        r_s, r_i = w[:, 1] / w[:, 0], w[:, 2] / w[:, 0]
        out[f"steps {lo}-{hi}"] = {
            "median ||g_actor||": float(np.median(w[:, 0])),
            "median ||g_state|| / ||g_actor||": float(np.median(r_s)),
            "median ||g_image|| / ||g_actor||": float(np.median(r_i)),
            "image ratio p10-p90": [float(np.percentile(r_i, 10)), float(np.percentile(r_i, 90))],
            "median L_actor / L_state / L_image": [float(np.median(w[:, j])) for j in (3, 4, 5)]}
    return out

def weights(point):
    """w_k for a WM head at a fraction rho of the actor (push and loss)."""
    n, L = point["push"]["norm"], point["loss"]
    out = {}
    for k in ("state", "image"):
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
    args = p.parse_args()

    out_dir = OUTPUTS / args.run
    cfg = json.loads((out_dir / "config.json").read_text())
    stats = data.load_norm_stats(out_dir / "norm_stats.json")
    keras.utils.set_random_seed(cfg["seed"])
    train, val = load(cfg, out_dir, "train", args.train_episodes), load(cfg, out_dir, "val", args.val_episodes)
    print(f"train {len(train['pair_index'])} pairs ({args.train_episodes} episodes), "
          f"val {len(val['pair_index'])} pairs ({args.val_episodes} episodes)")
    losses = head_losses(cfg, stats)
    grad_batches = [data.get_pairs(val, val["pair_index"][i * 32:(i + 1) * 32])
                    for i in range(min(N_GRAD_BATCHES, len(val["pair_index"]) // 32))]
    result = {"run": args.run, "args": vars(args), "lines": reference_lines(
        val, stats, run_keep_ranges(cfg, out_dir), cfg["loss"])}
    print(json.dumps(result["lines"], indent=1))

    # B1 (C0): both points with the loops; another run with --steps 0: its best weights only
    modes = ("fresh", "b1") if args.run == B1 else ("best",)
    for mode in modes:
        keras.utils.set_random_seed(cfg["seed"])   # seed 0, as B1 (fresh: its kind of start)
        model = build_model(cfg, stats)
        if mode != "fresh":
            model.load_weights(str(out_dir / "best.weights.h5"))
        groups = variable_groups(model, losses, *grad_batches[0])
        sizes = {k: int(sum(np.prod(v.shape) for v in vs)) for k, vs in groups.items()}
        res = {"variables": sizes}
        for when in ("start", "end") if args.steps else ("start",):
            if when == "end":
                ds = make_dataset(train, cfg["batch_size"], shuffle=True, seed=cfg["seed"],
                                  repeat=True, augment=cfg["augment"])
                trace = run_loop(model, losses, groups, ds, args.steps, mode == "fresh")
                res["during"] = windows(trace, args.steps)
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
