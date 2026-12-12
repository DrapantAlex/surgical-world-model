# Analysis scripts

Inspection, check and figure scripts: they measure, verify or plot something, but never
train a model for the thesis. Run them from the repo root:

```bash
python -m scripts.analysis.<name> [args]
```

Moved here from `scripts/` on 2026-11-19; diary entries before that date use the old paths
(`scripts/<name>.py`). "Supports" = the diary entry (or decision record) that reports the result.

## Checks (`check_*`): does the code or the data do what I think?

| Script | What it does | Supports |
|---|---|---|
| `check_bound.py` | Phase A3: the bounded head (`--bound c`): untrained = stand-still, linear region = the unbounded head within z³/(3c²), \|Δ\| ≤ c for any weights (exit 1 on failure) | 12-02 (Phase A3) |
| `check_norm.py` | Phase N1: `--norm group-minmax` (A1's options, stats through `prepare_stats`): zscore through the new code = A1's saved stats bit for bit; unnormalise(normalise(x)) = x; actor target and h(t) the same under both norms within the float32 rounding bound; groups, divisors, min/max vs p0.1/p99.9 (flag > 1.25×); normalised input ranges and % val outside [−1, 1] (exit 1 on failure) | 12-03 (Phase N1) |
| `check_state_chunk.py` | Phase C2: a `--state-chunk` run (a smoke run is enough), nothing trains: the train scale against an independent recomputation (and which steps took the floor), the targets against a hand loop on random val pairs and on rows before each episode's end (the clamp), no target from another episode; the untrained heads = s_n(t) exactly; noise on one group's head leaves every other output bit-identical; the compiled loss = the metrics' L1. Exit 1 on failure | 12-11 (Phase C2) |
| `check_tanh_output.py` | Phase A3b: the tanh output (`--tanh-output`, `TanhSkip`) with N1's stats and real val inputs: untrained = a_n(t−1) within 1e-6, small Δ gives â − a = (1 − a²)Δ, \|â\| ≤ 1 for any weights (and how many round to ±1), % of targets outside (−1, 1) on train and val (exit 1 on failure) | 12-03 (Phase A3b) |
| `check_history_steps.py` | Phase A5: `--history-steps K` with N1's stats on the first N train/val episodes, with and without keep ranges, K = 4 and 16: every lag = a hand-written per-pair loop bit for bit (Δs only inside the keep window, Δa only inside the episode, else 0), block 0 = the K = 1 array, lag 1 of the general function = `history_changes`, other episodes set to NaN change nothing, zeros per lag; `--n1`: N1 re-evaluated vs its saved `val_metrics.json` (exact on GPU); history array sizes (exit 1 on failure) | 12-10 (Phase A5) |
| `check_split_paths.py` | Phase A4: `--split-paths` with the K4 run's stats, F, groups and real val inputs: K4 re-evaluated (flags off) = its `val_metrics.json` (exact on GPU), untrained split = a_n(t−1) exactly, output (16, 9) in dim order (a bias in one path moves only its group), independence (noise on one path's weights leaves the other group's outputs bit-identical), parameter counts (K4, split, wide H = 352 and its neighbours), ⅓ L_pos + ⅔ L_rot = the action loss (exit 1 on failure) | 12-10 (Phase A4) |
| `check_image_use.py` | Phase B: does an image run's actor use the image? Evaluation only, on the full val pairs, best weights: the actor loss (option C, per pair) and mm / degree means with (a) the real frames, (b) frames of a different val episode (fixed seed), (c) the mean train frame; the relative change vs (a) and a reading at 1 % (ignored / episode ID / used); the first actor Dense layer's mean \|w\| and mean \|w\| × input std per input block → `outputs/analysis/image_use/`. NEW (C1): runs whose image head trains also get the next-image MSE under (a)/(b)/(c) (input frame replaced, real target) | 12-11 (Phases B2 / B3a, C1) |
| `check_fine_tune.py` | Phase B3a: a fine-tuned run's optimizer, on a few training batches (nothing saved): model A (the run's `--backbone-lr-ratio` R, MultiOptimizer) vs model B (one Adam), same weights and batches, deterministic ops. Step 1: backbone update exactly 0 (zero-initialised R1-C head). Step 2: backbone update A = R × B on every weight within float32 storage and Adam rounding, actor updates A = B bit for bit. After the steps: WM-only variables bit-identical (loss weights 0), every backbone and actor variable changed, BN unchanged (exit 1 on failure) | 12-11 (Phase B3a) |
| `check_frozen_backbone.py` | Phases B2 / B3a: a frozen or fine-tuned Keras Applications run. Fine-tuned (B3a): the trainable backbone variables are exactly the conv kernels and biases, all changed from ImageNet, and all BN variables (gamma, beta, moving mean / variance) bit-identical; the stop rule is not applied. Frozen (B2): the encoder's `preprocess_input` layer = the Applications' `preprocess_input(frames × 255)` bit for bit on real val frames; 0 trainable backbone variables and every backbone variable (kernels, BN moving statistics) in `best.weights.h5` = a fresh ImageNet build; the pooled feature statistics (mean, std, max, share of zeros, per-feature ranges) with the stop rule std > 10 or max > 50 (exit 1 on failure, 2 on stop) → `outputs/analysis/frozen_backbone/` | 12-11 (Phase B2) |
| `check_camera_duplicates.py` | Are the left and right endoscope videos identical, per episode? | diary 10-12, 10-15 (left camera only) |
| `check_eval_unchanged.py` | Did a change move any number? `save <label>` re-evaluates runs (`--eval-only`, CPU) before it, `compare <label>` after it, every key exactly (default: E7, E8, 1c) | diary 11-19 (refactor) |
| `check_model.py` | One batch of one episode through the model: shape check, no training | — (sanity tool) |
| `check_orientation_error.py` | Actor error in mm and degrees per run (`check_orientation_error.json`) | decision 10-20; `experiment-comparison.md` §2, §6 (E1, E2, E6, E7) |
| `check_quaternion_sign.py` | Is the action quaternion sign consistent across episodes? | decision 10-20 → `--canonical-quaternion` |
| `check_repeat_batches.py` | `--val-every`: does `.repeat()` give the same batches as plain passes? | diary 11-16 |
| `check_val_every_weights.py` | `--val-every`: weights bitwise identical to a normal run after epoch 1? | diary 11-16 |
| `check_rot6d_metrics.py` | Phase A1 step 3: the 6D degree metrics. The same val pairs with quaternions and `--rot6d`: stand-still identical (mm) and within 1e-4° (deg), a perfect predictor 0, a known 1° rotation measured as 1°, `standstill_ratio_physical` of stand-still = 1 (exit 1 on failure); `--pred-run`: angle between GS and SVD projections of a trained `--rot6d` run's predictions | 12-02 (Phase A1) |
| `check_rotation.py` | Phase A1 step 1: `models/rotation.py` on real and random rotations: round trip q → 6D → Gram–Schmidt → q, the new angle vs `quaternion_angle_deg`, 6D(q) = 6D(−q), GS always a rotation (exit 1 on failure) | 12-02 (Phase A1) |
| `check_wm_off_gradient.py` | E6: with both WM weights at 0, no gradient reaches the encoder from the WM heads | decision 10-20 (E6) |

## Inspections (`look_*`): what do the data or the runs show?

| Script | What it does | Supports |
|---|---|---|
| `look_absolute_actor.py` | R0 (B, offsets) vs R1 / R1-C / R2 (`--absolute skip / skip-offset / direct`) on the state-only actor: every run's best weights on its own val pairs, absolute predictions converted to option-C offsets; × stand-still per step, mm, degrees and the copycat motion ratio (predicted ÷ true move), next to stand-still and constant velocity. Self-check vs each run's `val_metrics.json` (≤ 1e-3 relative: exact on the A100, 3.5e-4 on CPU from TF32) → `outputs/analysis/absolute_actor/` | — (absolute actor, 12-01; diary entry to come) |
| `look_augmentation.py` | Phase 3 `--augment`: a few train pairs (first episodes, decoded directly) with N augmentations each (t \| t+1, same parameters) and one frame with each parameter at its bound; checks identity, shared t/t+1 parameters, stateless seeds, range [0, 1] (exit 1 on failure) → `outputs/analysis/augmentation/` | — (Phase 3 / M1, 12-01) |
| `look_chunk_baselines.py` | E8: no-learning chunk predictors on val, before training | diary 10-29, E8 decision (not cited by name) |
| `look_delta_predictability.py` | E7 D2: can the one-frame state change be predicted without the image? | diary 10-29; `experiment-comparison.md` §5 |
| `look_delta_reference.py` | E7 D1: reference losses of the Δ head on train and val | diary 10-29 |
| `look_endo360.py` | endo360 checks 1–3: glitches, sample-and-hold, share of the error | diary 11-17 |
| `look_frame_difference.py` | From which gap k does frame t − k clearly differ from frame t? | — (output in `outputs/analysis/frame_difference/`) |
| `look_history_ablation.py` | History inputs: best weights of the `--history` runs evaluated with Δs, Δa or both zeroed (GPU; "full" vs `val_metrics.json` within 1e-4 relative) → `outputs/analysis/history_ablation/` | 11-20 (history experiment: which half of h(t) the actor uses) |
| `look_phase_a.py` | Phase A comparison of R1-C runs, state-only and (B1) `train.py` image runs (each rebuilt on its own val pairs; means checked against `val_metrics.json`): mm / degrees, × stand-still in mm and degrees, copycat, best check, and the per-pair error tails (p99, p99.9, max at steps 1, 8, 16 and all steps); `--bound` saturation; the train/val gap at the best check; START/STOP quadrants (past vs future 16-step motion, median split on the first run's val pairs) with mm / degrees and × stand-still → `outputs/analysis/phase_a/` ; split runs (rebuilt with their groups) and the final L_pos / L_rot / full loss on the full train and val pairs from the best weights NEW (B2 / B3a): runs stopped with Ctrl-C (no `val_metrics.json`) are read from `val_metrics_reeval.json` (`train.py --eval-only` first), their best check from `history.csv` (first minimum of `val_action_output_loss`) and their stand-still baselines recomputed. | 12-02 (Phase A3), 12-10 (Phases A5, A4, B1) |
| `look_pose_timelines.py` | Phase A1 (`--runs`: + GT vs predicted position / orientation at step 16, errors per pair at steps 1 and 16, and the c1z-vs-spikes check, for trained state-only chunk runs); steps 0–1: action position (mm), quaternion (canonical vs file sign, + the round trip via 6D), the 6D components and per-frame motion (mm, deg) along a few episodes, frames outside the keep range shaded; one summary line per episode → `outputs/analysis/pose_timelines/` NEW (A3b): with group-minmax `--runs`, `_norm.png`: the step-16 absolute output in normalised units per action dim, GT vs runs, ±1, near-edge frames (\|a\| > 0.8) shaded, and the near-edge \|error\| and edge bias sign(a)(â − a) printed; `--inputs`: the normalised inputs of one episode per group with the ±1 band (illustration) | 12-02 (Phase A1), 12-03 (Phase A3b) |
| `look_rot6d_offsets.py` | Phase A1, before training: the 6D rotation offsets per component under the shared option-C group scale (`compute_chunk_scale(rot6d=True)`, train split, tables only) at steps 1, 8, 16; levels of each component, near-constant vs informative, and each component split by its own anchor level (\|a(t−1)\| > 0.9); position for reference → `outputs/analysis/rot6d_offsets/` | 12-02 (Phase A1) |
| `look_standstill_baseline.py` | Stand-still error of a(t) vs a(t+h), h = 1..60 | diary 10-23; `experiment-comparison.md` |
| `look_state_delta.py` | E7: size of the one-frame state change per dimension | diary 10-28 |
| `look_state_groups.py` | KUKA / endo360 state curves of finished runs, from `history.csv` | — (commit `6eabc07`, 11-18; for runs before the in-training group logs) |
| `look_state_horizons.py` | Phase C2 (plan): data only (the train split's state table, B1's group-minmax stats and keep ranges). Per state group and horizon i = 1, 2, 4, 8, 16: the true move ‖s(t+i) − s(t)‖ (= copy error) and the constant-velocity error (median, p90, MSE), raw and normalised; noise per dim from robust second differences (quantisation floor for a mostly still group); SNR and constant velocity in noise units; for bursty groups the share of pairs that move, the move among them, the quantum and the MSE share of the top 1 % → `outputs/analysis/state_horizons/` | 12-11 (Phase C2 plan) |
| `look_static_vs_moving.py` | E1 / E2 / E6 errors split by phase and speed | diary 10-27 |
| `look_tool_projection.py` | Projects the commanded tool position into the image; exports the keep ranges | diary 11-12; `configs/keep_ranges/README.md` |
| `look_wm_scales.py` | Phase C0: B1's model with every WM head on, two short loops on `--max-episodes` (fresh: the actor trains the encoder, the WM heads only their own layers; b1: B1's best weights, WM heads only): each head's val loss next to its copy / constant-velocity lines, each head's push on the encoder (‖∂L_k/∂θ_enc‖, per batch and over fixed val batches) and the cosines, and the weight that puts a head at ρ × the actor; `--run <run> --steps 0` measures any run at its best weights → `outputs/analysis/wm_scales/` NEW (C2): any set of heads; `--state-chunk k` adds the future-state heads to B1's model (scale from the full train split, in memory) for C2-0 | 12-11 (Phases C1, C2 plans) |

## Figures (`plot_*`): figures for the notes, from finished runs

| Script | What it does | Supports |
|---|---|---|
| `plot_action_distributions.py` | Action ID card: the actor's chunk offsets a(t+k−1) − a(t−1) per dim in three units (raw, z-scored, chunk-scaled); histograms per group (position / quaternion) at chosen steps, and the median and p25–p75 of \|target\| at every horizon step k. Absolute actions a(t): train vs val histograms, per-episode ranges with the between-episode share of the variance, and RMS(offset) / std(a) per step (could the absolute value be the target?). Train + val tables only, the run's own stats → `outputs/analysis/action_distributions/` | — (notes, action ID card, 11-26) |
| `plot_state_distributions.py` | State ID card: absolute s(t) train vs val, per-episode ranges with the between-episode share, the one-frame change Δs in raw / z units (= the next-state error at init with `--state-skip`) / the E7 median ruler, and each joint's motion ÷ spread and share of the copy-state MSE. Train + val tables only, the run's own stats → `outputs/analysis/state_distributions/` | — (notes, state ID card, 11-26) |
| `plot_image_distributions.py` | Image ID card, on a few evenly spaced episodes per split (decoded directly, the frame cache is never read or built): pixel values and per-frame brightness train vs val, three example pairs (small / median / large change), the one-frame change Δx and the per-pair copy-frame MSE, maps of where the image varies and changes, and the val MSE of reference predictors (constant 0.5, train mean image, copy frame) next to the trained model → `outputs/analysis/image_distributions/` | — (notes, image ID card, 11-26) |
| `plot_step1_summary.py` | Step 1 (1a, 1b, 1c) curves from `history.csv`: KUKA ÷ copy, image ÷ copy_frame, actor Huber → `outputs/analysis/step1_summary/` | — (notes, step 1) |
| `plot_normalisation.py` | Phase N1: the actor's inputs s_n(t), a_n(t−1), zscore vs group-minmax side by side, one figure per group: train pairs vs val pairs (log counts), train min/max and p0.1/p99.9 (kept rows), ±1, % val outside ±1; prints each state group's divisor with and without the glitch rows (`glitch_frames`) and each dim's p0.1..p99.9 half-range in group-minmax units (squeeze) → `outputs/figures/normalisation/` | 12-03 (Phase N1) |

## Reports (`report_*`): generated documentation

| Script | What it does | Supports |
|---|---|---|
| `report_data.py` | Data card of one run (default: history seed 0): every input, target and output with raw source and units, raw and final values per dim, each transformation with file:line and its train-only statistics, a float32-exact check of every formula against `get_pairs`, one worked example pair, and the measured prediction ranges. Tables: full train + val (no frames); images and predictions: first N episodes → `docs/data-card.md`, `docs/data-card/*.png` | — (data card, 11-25) |

## Shared code

Some scripts import from others; move or rename them together:
`plot_action_distributions` → `plot_state_distributions`, `plot_image_distributions`;
`look_state_delta` → `look_chunk_baselines`, `look_delta_reference`, `look_delta_predictability`;
`look_delta_reference` → `look_delta_predictability`;
`look_standstill_baseline` → `look_frame_difference`, `look_static_vs_moving`;
`check_quaternion_sign` → `check_orientation_error` → `look_static_vs_moving`, `scripts/train_state_only.py`.
