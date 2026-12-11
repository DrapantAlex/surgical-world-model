"""Phases B2 / B3a (pretrained encoder): check a frozen or fine-tuned Keras Applications run.

  1. Preprocessing: on real val frames in [0, 1], the output of the encoder's
     "preprocess_input" layer = the Applications' preprocess_input(frames x 255), bit for bit.
  2. Frozen: no trainable variable in the backbone, and every backbone variable (kernels and
     BatchNorm gamma / beta / moving mean / moving variance) in the run's best.weights.h5 =
     a fresh ImageNet build, bit for bit (training changed nothing).
     NEW (B3a), fine-tuned run (no --freeze-encoder): instead, the backbone's trainable variables
     are exactly its conv kernels and biases, every one of them CHANGED from ImageNet, and every
     BatchNorm variable (gamma, beta, moving mean, moving variance) bit-identical to ImageNet:
     BN stays frozen while the convolutions train (as ACT's FrozenBatchNorm2d).
  3. Feature statistics (the B2 stop rule): the pooled backbone features on the first
     --max-episodes val episodes (frame t of every pair, no augmentation): mean, std, max,
     share of exact zeros, and the per-feature std range. STOP if std > STD_MAX or max > MAX_MAX
     (then: ask before launching; the fix would be a fixed standardisation from train
     statistics, recorded as a second change).

  python -m scripts.analysis.check_frozen_backbone --run <run> [--max-episodes 2]
Exit code 1 if check 1 or 2 fails, 2 if the stop rule fires (frozen runs only: a fine-tuned
run's statistics are printed for the record).
"""
import argparse
import json
import sys

import numpy as np

from models import data
from models.encoders import APPLICATIONS
from models.run_config import OUTPUTS, build_model, dataset_root, run_keep_ranges, run_quat_ref

STD_MAX, MAX_MAX = 10.0, 50.0   # the stop rule (decided 12-11)
BATCH = 64


def main():
    import keras
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--max-episodes", type=int, default=2)
    args = p.parse_args()
    out = OUTPUTS / args.run
    cfg = json.loads((out / "config.json").read_text())
    if cfg["encoder"] not in APPLICATIONS or cfg.get("unfreeze_last_n"):
        raise SystemExit(f"{args.run}: not a frozen or fully fine-tuned Keras Applications run")
    fine_tuned = not cfg["freeze_encoder"]   # NEW (B3a)
    stats = data.load_norm_stats(out / "norm_stats.json")
    root = dataset_root(cfg)
    ok = True

    trained = build_model(cfg, stats)
    trained.load_weights(str(out / "best.weights.h5"))
    fresh = build_model(cfg, stats)   # keras_application loads the ImageNet weights
    bb_t, bb_f = trained.get_layer(cfg["encoder"]), fresh.get_layer(cfg["encoder"])

    # 1. preprocessing, on real val frames
    val = data.load_split("val", root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                          episodes=data.get_split_episodes("val", root)[:args.max_episodes],
                          chunk=cfg["chunk"], keep_ranges=run_keep_ranges(cfg, out),
                          rot6d=cfg.get("rot6d", False))
    frames = val["frames"][val["pair_index"]].astype(np.float32) / 255.0   # as get_pairs
    image_in = trained.get_layer("image_input").output
    pre_model = keras.Model(image_in, trained.get_layer("preprocess_input").output)
    pre = pre_model.predict(frames, batch_size=BATCH, verbose=0)
    ref = APPLICATIONS[cfg["encoder"]][1](frames * 255.0)
    same_pre = np.array_equal(pre, np.asarray(ref))
    ok &= same_pre
    print(f"1. preprocess_input layer = {cfg['encoder']} preprocess_input(frames x 255) on "
          f"{len(frames)} val frames: {same_pre} (max |diff| {np.abs(pre - ref).max():.2e}; "
          f"output range {pre.min():.1f} .. {pre.max():.1f})")

    # 2. frozen: nothing trainable, nothing changed
    n_trainable = sum(int(np.prod(w.shape)) for w in bb_t.trainable_weights)
    w_t, w_f = bb_t.get_weights(), bb_f.get_weights()
    names = [w.path for w in bb_t.weights]
    diff = [n for n, a, b in zip(names, w_t, w_f) if not np.array_equal(a, b)]
    bn = [n for n in names if "moving_mean" in n or "moving_variance" in n]
    if not fine_tuned:
        frozen = n_trainable == 0 and not diff and len(w_t) == len(w_f)
        ok &= frozen
        print(f"\n2. backbone {cfg['encoder']}: {bb_t.count_params():,} parameters, {n_trainable} "
              f"trainable; {len(w_t)} variables ({len(bn)} BN moving mean / variance), "
              f"{len(w_t) - len(diff)} bit-identical to ImageNet, {len(diff)} different"
              f"{' (' + ', '.join(diff[:5]) + ')' if diff else ''}  {'OK' if frozen else 'FAIL'}")
    else:   # NEW (B3a): convolutions trained, BatchNorm untouched
        train_names = {w.path for w in bb_t.trainable_weights}
        is_conv = {n: "_conv/" in n for n in names}
        bn_all = [n for n in names if "_bn/" in n]
        bn_changed = [n for n in bn_all if n in diff]
        conv_same = [n for n in names if is_conv[n] and n not in diff]
        right_set = train_names == {n for n in names if is_conv[n]}
        frozen = right_set and not bn_changed and not conv_same and len(w_t) == len(w_f)
        ok &= frozen
        print(f"\n2. fine-tuned backbone {cfg['encoder']}: {len(train_names)} trainable variables "
              f"({n_trainable:,} parameters), = exactly the conv kernels and biases: {right_set}\n"
              f"   conv variables changed from ImageNet: {sum(is_conv.values()) - len(conv_same)} of "
              f"{sum(is_conv.values())}{' (unchanged: ' + ', '.join(conv_same[:5]) + ')' if conv_same else ''}\n"
              f"   BatchNorm variables (gamma, beta, moving mean / variance) bit-identical to ImageNet: "
              f"{len(bn_all) - len(bn_changed)} of {len(bn_all)}"
              f"{' (changed: ' + ', '.join(bn_changed[:5]) + ')' if bn_changed else ''}  "
              f"{'OK' if frozen else 'FAIL'}")

    # 3. feature statistics: the stop rule
    # the backbone (a nested model: its .output is not in the outer graph) on the preprocessed
    # frames = what the encoder computes (it is always called in inference mode)
    f = bb_t.predict(pre, batch_size=BATCH, verbose=0).astype(np.float64)
    per_std, per_mean = f.std(axis=0), f.mean(axis=0)
    s = {"n_frames": len(f), "dim": f.shape[1], "mean": f.mean(), "std": f.std(), "max": f.max(),
         "min": f.min(), "share_zero": float(np.mean(f == 0)),
         "per_feature_std_min_median_max": [per_std.min(), np.median(per_std), per_std.max()],
         "per_feature_mean_min_median_max": [per_mean.min(), np.median(per_mean), per_mean.max()],
         "features_never_nonzero": int(np.sum((f == 0).all(axis=0)))}
    print(f"\n3. pooled features on {s['n_frames']} val frames ({s['dim']} dims): mean {s['mean']:.4f}, "
          f"std {s['std']:.4f}, min {s['min']:.4f}, max {s['max']:.4f}, share of zeros "
          f"{100 * s['share_zero']:.2f} %; per-feature std min / median / max "
          + " / ".join(f"{v:.4f}" for v in s["per_feature_std_min_median_max"])
          + "; per-feature mean min / median / max "
          + " / ".join(f"{v:.4f}" for v in s["per_feature_mean_min_median_max"])
          + f"; features always 0: {s['features_never_nonzero']}")
    stop = (s["std"] > STD_MAX or s["max"] > MAX_MAX) and not fine_tuned
    print(f"   stop rule (std > {STD_MAX:g} or max > {MAX_MAX:g}): {'not applied (fine-tuned run)' if fine_tuned else 'STOP: ask before launching' if stop else 'pass'}")

    path = OUTPUTS / "analysis" / "frozen_backbone" / f"{args.run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"preprocess_equal": bool(same_pre), "fine_tuned": fine_tuned,
                                "backbone_frozen" if not fine_tuned else "convs_trained_bn_frozen": bool(frozen),
                                "n_backbone_variables_changed": len(diff),
                                "features": {k: (np.asarray(v).tolist() if isinstance(v, list)
                                                 else float(v)) for k, v in s.items()},
                                "stop": bool(stop)}, indent=2))
    print(f"\n{'ALL OK' if ok else 'FAILED'} -> {path}")
    return 1 if not ok else (2 if stop else 0)


if __name__ == "__main__":
    sys.exit(main())
