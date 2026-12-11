"""Phase C2 (plan): at which horizon does each state group carry motion that copy and
constant velocity cannot predict? Data only (the train split's state table, no frames, no
model), normalised with B1's norm_stats.json (group-minmax) and its keep ranges.

For each state group (data.state_groups: KUKA joints, endo360) and horizon i = 1, 2, 4, 8, 16,
over the train pairs t (the actor's pairs: keep window from t-1 to t+15) whose s(t+i) is in
the same episode:
  - the true move ||s(t+i) - s(t)|| (group L2 norm) = the copy error, median and p90;
  - the constant-velocity error ||s(t) + i·Δs(t) - s(t+i)||, Δs(t) = s(t) - s(t-1) by the
    history rule (prev_in_window; 0 where s(t-1) is outside the window: then = copy);
both in raw units (rad) and normalised (group-minmax).
Noise per dim, from all rows inside an episode: sigma = median |s(t+1) - 2 s(t) + s(t-1)| /
(0.6745 · sqrt 6) (white noise of std sigma gives a second difference of std sqrt(6) sigma;
the median makes it robust to real accelerations and glitches). The group's noise floor
N = sqrt(2 Σ sigma_d²) is the size of ||s(t+i) - s(t)|| from noise alone; SNR(i) = median
move / N, and constvel ÷ N says how much is left after extrapolation, in noise units.
Also the median one-step change |Δs| per group.
A group that mostly stands still (STAR-IL endo360: a quantised encoder, still in ~84 % of the
steps) has median moves of 0, so its sigma is 0: for it, also the share of pairs that move
(move > 0), the move among those (median, p90), the quantum (smallest nonzero one-step |Δs|),
the quantisation noise floor sqrt(2) · q / sqrt(12), and the share of the copy MSE that comes
from the top 1 % of pairs (how bursty the target is).

    python -m scripts.analysis.look_state_horizons
-> outputs/analysis/state_horizons/train.json
"""
import json

import numpy as np

from models import data
from models.run_config import OUTPUTS, dataset_root, run_keep_ranges, run_quat_ref, save_json

B1 = "star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-wmoff-abs-skipoff-l1-aug-actavg-rot6d-gminmax-histk4-val1000-seed0"
HORIZONS = (1, 2, 4, 8, 16)


def stats_of(x):
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "mean": float(np.mean(x))}


def main():
    out = OUTPUTS / B1
    cfg = json.loads((out / "config.json").read_text())
    stats, root = data.load_norm_stats(out / "norm_stats.json"), dataset_root(cfg)
    keep = run_keep_ranges(cfg, out)
    split = data.load_split("train", root=root, stats=stats, quat_ref=run_quat_ref(cfg, out),
                            with_frames=False, chunk=cfg["chunk"], keep_ranges=keep,
                            rot6d=cfg.get("rot6d", False))   # the stats were made with it
    s_n = split["states"].astype(np.float64)
    s_raw = data.unnormalise(s_n, stats, "observation.state").astype(np.float64)
    ep, t = split["episode_index"], split["pair_index"]
    names = data.feature_names(root)[0]
    groups = data.state_groups(names)
    prev_ok = data.prev_in_window(split, keep)

    # noise per dim: second differences over every row with both neighbours in its episode
    r = np.arange(1, len(ep) - 1)
    r = r[(ep[r - 1] == ep[r]) & (ep[r + 1] == ep[r])]
    res = {"run": B1, "n_pairs": int(len(t)), "horizons": list(HORIZONS), "groups": {}}
    for units, s in (("raw", s_raw), ("norm", s_n)):
        d2 = s[r + 1] - 2 * s[r] + s[r - 1]
        sigma = np.median(np.abs(d2), axis=0) / (0.6745 * np.sqrt(6))
        d1 = s[r] - s[r - 1]
        vel = np.where(prev_ok[:, None], s[t] - s[np.maximum(t - 1, 0)], 0.0)
        for g, dims in groups.items():
            G = res["groups"].setdefault(g, {"dims": dims})
            floor = float(np.sqrt(2 * np.sum(sigma[dims] ** 2)))
            step = np.linalg.norm(d1[:, dims], axis=1)
            q = float(step[step > 0].min()) if (step > 0).any() else 0.0
            if floor == 0:   # a mostly still, quantised signal: the quantisation floor instead
                floor = float(np.sqrt(2) * q / np.sqrt(12))
            U = G.setdefault(units, {"sigma_per_dim": sigma[dims].tolist(), "noise_floor": floor,
                                     "quantum": q, "one_step_change": stats_of(step),
                                     "share_steps_moving": float((step > 0).mean()),
                                     "horizon": {}})
            for i in HORIZONS:
                ok = (t + i < len(ep)) & (ep[np.minimum(t + i, len(ep) - 1)] == ep[t])
                tt = t[ok]
                move = np.linalg.norm(s[tt + i][:, dims] - s[tt][:, dims], axis=1)
                cv = np.linalg.norm(s[tt][:, dims] + i * vel[ok][:, dims] - s[tt + i][:, dims], axis=1)
                moving = move[move > 0]
                top = np.sort(move ** 2)[-max(len(move) // 100, 1):].sum() / max((move ** 2).sum(), 1e-300)
                U["horizon"][str(i)] = {"n": int(ok.sum()), "copy": stats_of(move),
                                        "share_moving": float(len(moving) / len(move)),
                                        "moving": stats_of(moving) if len(moving) else None,
                                        "copy_mse_share_top1pct": float(top),
                                        "copy_mse": float(np.mean(move ** 2)),
                                        "constvel_mse": float(np.mean(cv ** 2)),
                                        "constvel": stats_of(cv),
                                        "snr_median": float(np.median(move) / floor),
                                        "constvel_over_noise_median": float(np.median(cv) / floor),
                                        "constvel_over_copy_median": float(np.median(cv) / np.median(move))}
    path = OUTPUTS / "analysis" / "state_horizons" / "train.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(res, path)

    print(f"train: {len(t)} pairs; noise sigma per dim from {len(r)} rows (second differences)")
    for g, G in res["groups"].items():
        for units in ("raw", "norm"):
            U = G[units]
            print(f"\n{g} ({len(G['dims'])} dims), {units}: noise floor {U['noise_floor']:.3g}, "
                  f"quantum {U['quantum']:.3g}, one-step |Δs| median {U['one_step_change']['median']:.3g}, "
                  f"steps moving {100 * U['share_steps_moving']:.1f} %")
            print("   i  pairs   move med    move p90   cv med     cv p90     SNR   cv/noise  cv/copy"
                  "  moving%  moving med  moving p90  MSE cv/copy  top1%MSE")
            for i in HORIZONS:
                h = U["horizon"][str(i)]
                print(f"  {i:2d} {h['n']:6d}  {h['copy']['median']:.3e}  {h['copy']['p90']:.3e}  "
                      f"{h['constvel']['median']:.3e}  {h['constvel']['p90']:.3e}  "
                      f"{h['snr_median']:6.1f}  {h['constvel_over_noise_median']:7.1f}  "
                      f"{h['constvel_over_copy_median']:6.2f}   {100 * h['share_moving']:5.1f}  "
                      f"{h['moving']['median']:.3e}   {h['moving']['p90']:.3e}   "
                      f"{h['constvel_mse'] / h['copy_mse']:6.2f}     {h['copy_mse_share_top1pct']:.2f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
