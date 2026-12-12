# Research Diary

---

## 2026-10-08

Today I talked with Davide and Michael about the goal of the project and the next steps.

I also understood how the simple world model works. The network has two branches:

- **The actor branch** learns to move the robot autonomously by copying human movements (imitation learning).
- **The world model branch** learns to predict the next state and the next camera frame, given the current image, state and an action.

After training:

- The actor can move the robot autonomously.
- The world model works as a simulator: given an action, it predicts what the next scene should look like.

Training both together is useful so that the actor does not only copy human movements, but also benefits from a representation that captures how the scene evolves.

**Goal.** Develop a model that lets the robot move and perform a surgery autonomously.

**Next steps and ideas.**

- Run the simple world model on the Open-H dataset.
- Run several experiments to improve the model's performance (ablation studies).
- Secondary goal: make the robot able to complete a brain surgery.

---

## 2026-10-09

Today I explored the Cosmos-H-Surgical-Simulator repository to understand how it handles data and evaluation. I also set up my own repository, `surgical-world-model`, where I began examining how the Open-H dataset is organized and how I can use it in my work.

I learned these concepts:

- **Episode:** one recorded attempt to complete the task, from start to end.
- **Video:** the sequence of frames collected by one camera during an episode. An episode has one video per camera.

---

## 2026-10-12

**Data.** I studied the structure of an Open-H episode (LeRobot v2.1, `srt_tissue_lift`). The JSON files in `meta/` describe the whole sub-dataset (225 episodes): file paths, features, episode lengths, tasks, statistics for normalisation, and (`modality.json`, NVIDIA-specific) the meaning of each slice of the state and action vectors. Each episode has one parquet file (one row per frame: 16D state, 16D action, text, bookkeeping columns) and one MP4 video per camera. Row *t* of the table corresponds to frame *t* of each video.

**Findings.**

1. The right endoscope video is an exact copy of the left one (verified on episode 0, consistent with the per-episode statistics), so the dataset has no real stereo; I use only the left view.
2. The state is the measured pose, the action is the commanded setpoint (`_sp`).

**Pipeline.** I wrote a loader that builds training triplets (frame *t*, state *t*, action *t* → frame *t+1*, state *t+1*), with images resized to 224 × 224 and state/action normalised with `stats.json`.

**Model.** I adapted the professor's actor-world model to Open-H (16D state and action). I added a 512-unit bottleneck before the image decoder: the original first decoder layer had about 2.5 billion parameters (about 40 GB to train); the adapted model has 72 M in total.

**Overfitting test** (episode 0, 300 epochs, DGX A100). Next-state MSE ≈ 0.0001 (normalised). Image MSE 0.000372 against 0.000825 for the "copy the current frame" baseline (ratio 0.45). The pipeline works end to end, but the image branch is not fully memorised.

**Infrastructure.** Set up the DGX (SSH key for GitHub, virtual environment, TensorFlow on one GPU with memory growth) and W&B logging.

---

## 2026-10-13

Today was a productive day: I now understand how training works and how to extract the model inputs from the raw data.

### Input pipeline

- **Frames:** the videos are decoded into individual frames, which are then resized into 224 × 224 × 3 image arrays that the visual encoder can take as input.
- **States and actions:** read directly from the Parquet files.

I grouped frames, states and actions into aligned arrays and used them as model inputs.

### Overfitting test (sanity check)

I trained the model on a single episode, without the latent *z* layer. The model overfits both actions and states well, but it beats the copy baseline on only about half of the [time steps / dimensions]. Since this is a single episode, the test only checks that the pipeline and the model work end to end; it says nothing about generalization. As a sanity check, the result is acceptable.

### Architecture: what I understood

The actor and the world model are two separate heads that share the visual encoder, which maps each image to an embedding. The actor predicts the action, while the world model predicts the next [frame / embedding]. Because the encoder is trained by both losses, the world model loss acts as an auxiliary signal that pushes the encoder towards representations that capture the dynamics of the scene, which can also help the actor.

For my goal, making the robot choose the right action, only the encoder and the actor are needed at inference time. The world model is still useful during training, because it shapes the shared encoder.

### Meeting with Michael

- Train the model on more episodes and compare different visual encoders from Keras Applications.
- Apply Michael's model to Open-H. This dataset is harder because some episodes involve robots with several arms.

**Open question:** how should I handle action prediction when the number of arms varies across episodes?

---

## 2026-10-14

Today I read a paper that tries to answer the question: *"Can large visual encoders, pre-trained on out-of-domain data, be useful for control tasks, instead of training the encoder from scratch?"*

I understood that frozen pre-trained visual encoders can perform better than encoders trained from scratch, especially when little training data is available. This supports Michael's suggestion to use pre-trained encoders. Since our task needs precise positions, I will also extract features from the middle of the network, not only from the last layer, and compare which works better for predicting the actions.

I also understood that an action is a single vector that describes the movement of all the arms at once. Each arm is described by 8 numbers:

- the position of the instrument tip (x, y, z: 3 numbers);
- the orientation of the tip (a quaternion: 4 numbers);
- the opening of the gripper (jaw: 1 number).

The state has the same structure:

- **State** = where the tip is now (measured).
- **Action** = where the tip is told to go (commanded).

I downloaded the full dataset (225 episodes) to the DGX, but only the left endoscope videos, because the right view seems to be a duplicate of the left one. I still need to check this for all episodes.

Finally, I extended `data.py` so that it loads the whole dataset with the official train/validation/test split, and I verified the result on the DGX.

### Questions for tomorrow

1. **Goal and evaluation:** "Is the final goal a model that predicts correct actions to control a real robot? If so, how can I evaluate it without access to the robot?"
2. **Pipeline:** "Could we outline the main steps from now to the end of the thesis? Michael suggested training on more episodes first, then comparing different encoders. Is that the right order?"
3. **Model:** "Should I build on the model Michael gave me, or also consider other world-model architectures?"
4. **Robots:** "Open-H contains robots with different numbers of arms. Should my model handle all of them, or should I focus on one type of robot?"
5. **PoliTo:** "How should I coordinate with my supervisor at Politecnico di Torino? Should they be involved in these discussions?"
6. **Research question:** "What is the main research question of the thesis? What should be its contribution?" For example: a comparison of pre-trained encoders for surgical imitation learning? Showing whether a world model helps the actor? The whole plan depends on this answer.
7. **Contact:** "Who is my day-to-day contact for technical questions: Michael?"

---

## 2026-10-15

### 1. Left and right cameras

I checked whether the left and right endoscope views contain the same images. In all 225 episodes of `srt_tissue_lift`, the right endoscope video is a byte-identical copy of the left one (identical statistics and identical file hashes). The right view therefore adds no information, and I use only `observation.images.endoscope.left`.

I also clarified that "left/right" means two different things in this dataset: for the endoscope, it refers to the two lenses of one stereo camera; for the wrist cameras, it refers to the left and right arms.

### 2. Paper: OmniRAS (sent by Davide)

OmniRAS is a family of large video encoders (1B and 2B parameters) based on Meta's V-JEPA 2.1. The authors continued its self-supervised pretraining on about 2,650 hours of surgical video, then evaluated it on several surgical tasks: phase and step recognition, action-triplet recognition, action segmentation and action detection.

**Main findings:** once partially fine-tuned, OmniRAS gives the best results on all benchmarks; when frozen, its advantage over the original encoder depends on the task.

### 3. JEPA

JEPA (Joint-Embedding Predictive Architecture) is a self-supervised method for training an encoder: the model predicts the embeddings of hidden parts of the input, instead of their pixels. Applied to my project, this suggests a possible future change: a world model that predicts the embedding of the next frame, so that its predictions live in the latent space and no image decoder is needed.

### 4. Baselines

I computed four trivial predictors on the validation split, to know what the trained model has to beat:

| Baseline | Rule | Result |
|---|---|---|
| `mean_action` | the action is always the mean action of the training episodes | Huber 0.41 (4.8 mm) |
| `action_eq_state` | the action is always equal to the current state | Huber 0.0011 (0.18 mm) |
| `copy_state` | the next state is always equal to the current state | MSE 0.0018 (0.15 mm) |
| `copy_frame` | the next frame is always equal to the current frame | MSE 0.0007 |

For each model output, the trained model has to beat the strongest baseline: `action_eq_state` for the action, `copy_state` for the next state, and `copy_frame` for the next image.

### 5. Metrics

- **Huber:** the Huber loss on normalised values, the same formula as the training loss for the action.
- **MSE:** the mean squared error on normalised values, the same as the training losses for the next state and the next image.
- **pos_mm:** the Euclidean distance in 3D between the predicted and the true instrument-tip position, in millimetres.
- **rot_deg:** the angle, in degrees, between the predicted and the true orientation.
- **jaw_raw:** the absolute error of the gripper opening.

The physical metrics are computed for each arm separately and for both arms together.

---

## 2026-10-16

### Goals

Understand the model architecture in detail. Switch to a single-arm Open-H subset. Launch a first training run.

### Architecture

I studied the actor–world model block by block:

- **Shared visual encoder:** 4 strided convolutions → 14 × 14 × 256 → 50,176 features
- **Actor:** concat → Dense 256 → action
- **World model:** next-state head, plus an image decoder (512 bottleneck *z* → Dense + Reshape 14 × 14 × 256 → 4 transposed convolutions → 224 × 224 × 3)

**Key point:** the actor and the world model share only the encoder. The world model therefore acts as an auxiliary task that shapes the encoder's visual features.

### Dataset: STAR-IL

- `Surgical/jhu/imerse/star_il/star_il`: KUKA LBR iiwa with Endo360, ex vivo suturing, 512 episodes (409/51/52), ~3.8 GB with the left endoscope only.
- State = 8 joint positions, action = 7D Cartesian pose (xyz + quaternion, no jaw). A single instruction ("suture throw"), so the language input is constant.
- Episodes 504–511 (test split) have no endoscope video on the Hub, although `info.json` reports 1024 videos. They're skipped automatically, so the test set has 44 episodes.

### Code (with Claude Code)

The pipeline is now dataset-agnostic:

- `--dataset-root`, with dimensions read from `info.json`
- missing videos skipped and logged
- train-only normalisation statistics
- the same core metrics for every dataset (`action_mse`, `action_huber`, `next_state_mse`, `next_image_mse`), with the tissue-lift physical metrics under `extra/`

### Checks

- Shape check ✓ (71.9 M parameters).
- STAR-IL val baselines: mean-action 1.008, copy-state 0.0002, copy-frame 0.0006.
- Tissue-lift val baselines: action = state 0.0022, i.e. the actor can shortcut by copying the state. STAR-IL has no such shortcut.
- Overfit on episode 0 ✓ (loss 1.26 → 7.2e-4), but the image head stays at 1.1e-4 vs 2.0e-5 for copying.
- Smoke test ✓.

### Insights

1. At 30 fps, consecutive steps are almost identical, so the copy baselines are very strong for the world-model heads. Candidates: residual targets, or a k-step horizon.
2. With `latent = None`, the checkpoint is ~10 GB, so use latent 512.

### Running

`star-il-simplecnn-latent512-seed0` on the DGX (GPU 3, tmux `swm`), with the same hyperparameters as tissue lift.

---

## 2026-10-19

### Setup

I connected VS Code to my repository on the DGX via the **Remote-SSH** extension, so I can work on the cluster files directly from VS Code.
I installed **Claude Code** in the repository and configured its settings files and `CLAUDE.md`, so that it can work on the repository following my conventions.

### Results of the first STAR-IL run

Run: `star-il-simplecnn-latent512-seed0` — **now my reference baseline**.

| Val metric     | Model | Baseline                |
|----------------|-------|-------------------------|
| action MSE     | [x]   | 1.008 (mean action)     |
| next-state MSE | [x]   | 0.0002 (copy state)     |
| next-image MSE | [x]   | 0.0006 (copy frame)     |

1. **The actor learns, but generalises poorly.**
   It is far better than the mean-action baseline. However, there is a large generalisation gap: after epoch 4, train action loss improves ~5× while val improves only ~10%, so the model mostly memorises the training episodes. The next-state head overfits for real (val loss rises after epoch 2).
   Likely causes:
   - only 409 demonstrations with nearly identical consecutive frames;
   - a 72M-parameter model;
   - no regularisation (no dropout, weight decay or augmentation).

2. **The world-model heads are worse than the copy baselines.**
   At 30 fps, consecutive frames and states are almost identical, so copying the input is already very accurate, while the model has to reconstruct the whole state and image.
   A possible fix is to predict the change (Δstate, Δimage) instead of the absolute values. This addresses problem 2, not the overfitting.

### Next steps

- [ ] **Diagnostics:** train/val overlay plot, per-dimension action error, state-only baseline.
- [ ] **First regularisation experiment:** weight decay (AdamW), compared against the reference run with everything else unchanged.
- [ ] **Later:** image augmentation, and residual targets for the world model (to discuss with Michael).

---

## 2026-10-20

### Reading

Today I read the paper "Generalized Recognition of Basic Surgical Actions…". It introduces **Basic Surgical Actions (BSA)** and shows that a video transformer, built on a pretrained ViT-B/16, can classify them very accurately in surgical videos.
This is a perception task, not control, so it relates to my **encoder** rather than my actor. Two ideas for future extensions:

1. break the evaluation down per action, to see which ones are hardest;
2. try an encoder that takes several frames as input.

### Diagnostics of the first STAR-IL run

I added per-dimension errors (action and next state) to the metrics and re-evaluated `star-il-simplecnn-latent512-seed0` with its saved weights (no retraining).

| | Position (x, y, z) | Orientation (quaternion) |
|---|---|---|
| Val MSE per dimension (normalised, ≈ 1 − R²) | 0.011–0.034 | 0.12–0.20 |
| Val / train | ×27–49 | ×100–335 |

1. **The model learns the tool position well, but not its orientation.**
   The quaternion is ~90% of the val action error. Rotation error on val: median 3.6°, mean 6.6° (train: 0.87° mean).
2. **Orientation is almost constant within an episode but varies a lot between episodes** (up to 122° from the mean orientation).
   So there are only about 409 distinct orientations, and the model has enough capacity to partly memorise them.
3. **The quaternion labels have an inconsistent sign.**
   The same rotation is stored as q in some episodes and as −q in others (259 vs 150 train episodes on the two sides), and MSE treats them as different targets. So on unseen episodes the model sometimes predicts the wrong sign (4.9% of val frames) or an average of the two (|q| < 0.7, 10.5% of val frames).
   The effect is mainly between episodes; within episodes it is rare (71 sign flips in 174k frames).

Overall, three causes:

- the sign inconsistency (measured: about **57%** of the val orientation MSE);
- few distinct orientations;
- general overfitting (position overfits too).

### The fix: canonical quaternion sign

I canonicalise the quaternion sign at load time (`--canonical-quaternion`, off by default). Every quaternion is flipped to the side of a reference rotation, the mean rotation of the train labels, which is saved with each run as `quat_reference.json`. The Open-H files stay unchanged.

**E0** confirmed that it works: 0 sign flips and 0 opposite-sign neighbours on train and val. Every orientation is at most 123.5° (train) / 120.8° (val) from the reference, well below 180°, where the sign would become ambiguous again.

Options, decision and success criteria: `docs/decisions/2026-10-20_next-direction.md`.

### Next steps

- [ ] **E1:** retrain with canonicalised labels, 3 seeds (running overnight), plus the old reference with seeds 1 and 2 to measure the seed-to-seed variation. Compare in degrees, not in normalised MSE.
- [ ] **E2:** a state-only MLP (joint angles → action), to check whether the image encoder helps.
- [ ] Then decide between regularisation (E3) and other choices (relative actions, 6D rotation).

---

## 2026-10-21

### E1: canonicalisation runs (3 seeds)

I checked the canonicalisation runs (E1, 3 seeds). **Just making the quaternion sign consistent reduced the val rotation error from 6.6° to 0.92° and the position error from 5.7 to 2.9 mm.**

The tissue-lift dataset doesn't have STAR-IL's sign problem, so the problem comes from STAR-IL's logging.
I also confirmed the units: positions in metres, joint angles in radians, orientation as quaternions.

### E2: state-only MLP

I ran E2, a state-only MLP with no image. **It performs better than the full image model** (0.41° / 1.2 mm vs 0.92° / 2.9 mm, better on 49 of 51 val episodes).
For an absolute pose, the target is almost forward kinematics from the joint angles, so the image isn't needed, and the CNN branch mostly memorises episodes (train/val gap ×7 vs ×2).

### Next steps

- [ ] **World-model-off ablation** (running, 3 seeds): does the world-model auxiliary task help the actor?
- [ ] **Relative action chunks:** the actor predicts the next k movements relative to the current pose, so it has to use the scene. To read: ACT (Sec. IV.A, VI.A) and Open-H (GR00T-H methods).
- [ ] **Delta state** for the world model, instead of the full next state.
- [ ] **Regularisation**, once the architecture is fixed.
- [ ] **Encoder comparison** and more Open-H datasets.

---

## 2026-10-22

### E6: world model off

E1 (WM on) vs E6 (WM loss weights = 0), 3 seeds, 51 val episodes:

| | WM on | WM off |
|---|---|---|
| Rotation | 0.92° | 0.89° |
| Position | 2.90 mm | 2.92 mm |

**Verdict: no detectable effect** (seed ranges overlap; E1 better on 26/51 episodes).
This was expected: the image isn't needed for this task (E2), so a loss that shapes the image encoder can't help.
To check: the nowm runs were trained from uncommitted code; some runs hit the 100-epoch limit.

### The shortcut

At 30 Hz the tool moves ~0.1 mm per frame, so action_t ≈ state_t+1 ≈ state_t.

- **Actor:** in STAR-IL the state is 8 joint angles, and the next pose ≈ forward kinematics(angles). The network learns this formula and ignores the image.
- **World model:** it gets action_t and predicts state_t+1 ≈ action_t, so it can copy.

### Papers

- **ACT:** predict a chunk of k actions from one observation, which reduces compounding errors (success 1% at k = 1 → 44% at k = 100). Temporal ensembling adds only ~3%. A plain CNN + MLP also benefits from chunking.
- **GR00T-H:** GR00T-N1.6 post-trained on 601 h of surgical data. Chunks of 50, relative EEF + 6D rotation, normalisation per chunk step. It beats ACT, especially in unseen scenes (54% vs 5%), so small models generalise poorly.
- **Related work:** Surgical WAM, FLARE, Cosmos-H-Surgical. None tests a WM auxiliary loss on/off in a small model on real data.

### Proposed changes (asked Davide and Michael)

- **Actor:** predict k relative actions (anchor a_t−1) → the target becomes the movement, which needs the image.
- **WM:** predict the change of state (open issue: Δstate ≈ Δaction).
- **Baselines:** stand still, state-only; error per chunk step; repeat E6.
- Chunks first, then the encoder comparison.

### Next steps

- [ ] Relative-action statistics and stand-still error per horizon (no training).
- [ ] Update the decision record; add Surgical WAM and FLARE to the Library.

---

## 2026-10-23

### Stand-still baseline per horizon

How wrong is the commanded pose a(t) as a prediction of a(t+h), for h = 1..60 frames? No training, labels only, loaded like train.py (canonical quaternions). Time = frame_index / 30, because STAR-IL timestamps are constant within an episode. Script: `scripts/look_standstill_baseline.py`.

Val split (51 episodes, mean / median):

| h | time | Position | Rotation |
|---|---|---|---|
| 1 | 0.03 s | 0.42 / 0.29 mm | 0.09 / 0.03° |
| 5 | 0.17 s | 1.92 / 1.35 mm | 0.36 / 0.12° |
| 10 | 0.33 s | 3.53 / 2.42 mm | 0.67 / 0.22° |
| 30 | 1.0 s | 8.78 / 5.88 mm | 1.69 / 0.56° |
| 60 | 2.0 s | 15.71 / 10.75 mm | 2.80 / 1.18° |

Train gives almost the same curve. Correction to yesterday: the tool moves ~0.3 mm per frame (median), not ~0.1 mm.

**Static frames** (a(t) → a(t+1) below 0.1 mm and 0.1°): 25% on val, 24% on train. Per episode from 5% to 54%.

### E1 and E2 in "frames of delay"

At h = 1 the stand-still baseline uses the same 20,111 val pairs as E1 and E2, so the errors can be compared directly:

| | Error (mean) | ≈ stand still for |
|---|---|---|
| E1 image model | 2.90 mm, 0.92° | 8 frames (pos), 14 frames (rot) |
| E2 state-only | 1.24 mm, 0.41° | 3 frames (pos), 6 frames (rot) |

**No model beats standing still for one frame** (0.42 mm, 0.09°). This is not a fair contest, because the actor never sees a(t). But it gives a physical scale: E2 is as wrong as a command 0.1–0.2 s old, E1 as one 0.3–0.5 s old.

### What this means for relative action chunks

- A quarter of the targets would be ≈ 0, so a model that always predicts "no motion" already scores well. Report chunk errors next to the stand-still curve, and separately for static and moving frames.
- The error keeps growing with h (~0.35 mm per frame up to h = 10, ~0.23 mm per frame from h = 30 to 60), so later chunk steps will dominate an unweighted loss. Normalisation per chunk step (as in GR00T-H) handles this.
- Rotation: mean ≈ 2.4–3.6× median, so most rotation change happens in a few large reorientations.

### Next steps

- [x] Stand-still error per horizon.
- [ ] Relative-action statistics (distribution of Δa per chunk step).
- [ ] Add Surgical WAM and FLARE to the Library.

---

## 2026-10-27 (World Model Day)

### Roadmap step 0: errors by phase and speed (no retraining)

Val errors of E1 (image + WM), E6 (image, WM off) and E2 (state-only), split by phase and speed, 3 seeds each. Script: `scripts/look_static_vs_moving.py`.

- **Static vs moving** (25% static frames, same threshold as the stand-still script): no model does better on static frames.
- **Speed bins** (moving frames only, 3 equal groups by Δpos per frame: slow 0.03–0.29, medium 0.29–0.61, fast 0.61–5.89 mm/frame): the error is flat across speed. A second speed measure (max-rank of position/rotation change) gives the same result.
- **State-only wins in every group**: ~1.2 mm / 0.4° vs ~2.9 mm / 0.9° (2.3–2.7× better on mean, median and p90). E1 ≈ E6 in every group.

**Interpretation:** the current actors predict where the tool should be now, which is almost where it already is (action ≈ FK(state)). They read the pose and don't predict motion. This is the "before" picture for the chunked actor, whose error should grow with speed.

### Davide (reply to my roadmap)

- Roadmap approved.
- WM targets from a frozen encoder: "ALPS e DINO fanno meglio di JEPA".
- Suggested Long-WAM (step-by-step with teacher forcing). My plan: start with parallel jumps (t+4, t+8, t+12, t+16), and use Long-WAM only if the WM doesn't help. Still to confirm with him.

### Meeting with Michael

- Distribution analysis of actions and states in Open-H.
- Penalise orientation errors more (exact meaning to clarify).
- Check the normalisation. Checked in the code: per-dimension z-score with train-split mean/std (`compute_norm_stats` / `normalise` in `models/data.py`, std floored at 1e-6, quaternions canonicalised before the stats).
- WM with two targets: Δstate (actions given as input) + future-image features from a frozen encoder.
- Action chunking. The action should be a "velocity".

### Open questions for Michael

- "Velocity": the change from the previous step, or offsets from the current pose? (Per-step changes pile up errors; ACMT found chained deltas worse.)
- Orientation penalty: a bigger loss weight, or an angle-based loss? Still needed with 6D?
- Δstate horizon (one frame or the whole chunk) and units (joint angles or tool pose).

### Planned WM ablation

All with the same chunked actor and 3 seeds:

| | WM |
|---|---|
| A | off |
| B | full (Δstate + image features) |
| C (optional) | image features only |

### Next steps

- [ ] Distribution analysis of actions and states (train vs val, absolute values and changes over 1 and 16 frames).
- [ ] Send the open questions to Michael.
- [ ] Chunked actor (k = 16) + 6D, with stand-still, constant-velocity and state-only baselines. Rerun the phase/speed table on it.

---

## 2026-10-28

### Today in five lines

- I studied the STAR-IL distributions to choose the normalisation from data (Michael said normalisation is the main problem).
- Positions are well-behaved, but changes (one frame or 16 frames) are tiny, smooth, heavy-tailed and often exactly zero.
- From this I chose: keep the z-score for positions; use a median-based scale + Huber for change targets; use option C for action chunks later.
- I prepared E7: the world model now predicts the change of the joints instead of the absolute next state.
- E7 is coded (one line written by me), the smoke test passed, and the 3 training runs are running.

### What the data showed → what I chose

| # | The data shows | So I chose |
|---|---|---|
| 1 | Positions look like a bell curve (kurtosis −1.3 to 1.4, max \|z\| 4.5), but scales differ ~40× (tool position std 0.025, joint 6 std 0.95); train and val means differ ≤ 0.25 std | train-only z-score for the state input; val is a fair test set |
| 2 | One frame moves ~1% of the pose spread (0.3 mm vs 24 mm); "copy the last action" already gets 0.42 mm / 0.09° on val | report every result next to the stand-still baseline; move to targets that are the motion itself |
| 3 | The 16-step change is ~13× the 1-step change (0.31 → 3.96 mm), close to 16 (steady motion), far from 4 (random noise) | 16-step action chunks + a constant-velocity baseline |
| 4 | Changes have heavy tails (kurtosis up to 339) and many exact zeros (endoscope still 84% of frames); joint 6 IQR/std ≈ 0.002 | scale changes by the median, with a floor, and train with Huber |
| 5 | Chunk offsets grow ~13× from step 1 to 16, while the ratio stays ~11.8 mm per degree at every step | option C: one median scale per group (position, rotation) per step, rotation as one angle (6D), Huber; fallback = option A (GR00T-H, Open-H Table S2 p. 52) |

**Key ideas to remember:**

- **Position vs change:** the z-score is good for positions, bad for changes (the std of changes is set by rare jumps).
- **Normalisation = hidden loss weights.** Per-step scaling makes step 1 and step 16 count equally (with one ruler and MSE, step 16 would count ~170× more).
- **Huber** stops rare jumps from dominating; it does not fix the step imbalance (that is the per-step scale's job).

### E7: what it is

E7 = E1 + one design change: the WM state branch predicts the change f (Δstate), not the absolute next state.

**Why:** with the absolute next state, "copy the current state" is almost perfect, so the WM had nothing to learn. This is a likely reason why E6 (WM off) = E1 (WM on).

### E7: what was implemented (by Claude Code, except one line)

| File | Change in plain words |
|---|---|
| `swm.py` | The state branch outputs f (the change). A fixed skip connection adds it back: next state = s(t) + k × f, with k = scale / std (normalised units). No new trainable weights. |
| `data.py` | `compute_delta_scale`: from raw train states, Δ = s(t+1) − s(t); one scale per joint, saved in `norm_stats.json` (`state_delta`). The WM target = Δ / scale. The scale line is mine. |
| `train.py` | New flag `--state-delta`; `DELTA_FLOOR_C = 0.25`; WM state loss = Huber on the scaled change; logs the "predict f = 0" baseline (`val_next_state_output_loss_zero`). Old runs still load. |
| `metrics.py` | `state_delta_metrics`: model's Huber on f vs Huber of f = 0. |

**How the loss is applied:** it sits on `next_state_output` with the usual s(t+1) target, but both are divided by k first. Since ŝ(t+1) − s(t+1) = k · (f − Δ/scale), this is exactly Huber(f, Δ/scale). So there are still 3 outputs and `get_pairs`, the pipeline and the plots stay unchanged.

**The scale rule** (8 numbers, one per joint): scale = max(median |Δ|, 0.25 × mean |Δ|), raising an error if a joint never moves.

- Median = typical movement, when the joint usually moves (e.g. kuka 1: 1.5e-4 rad).
- 0.25 × mean = safety floor for "lazy" joints whose median ≈ 0 (kuka 6 → 2.5e-5, endoscope → 2.5e-4).
- Why scale at all: raw changes (~0.00005 rad) are too small for the loss to notice, and joints differ ~25×.
- Why 0.25: it caps every joint's average target at 4; it is a judgement call (0.5 would also work).

Script for the per-joint numbers: `scripts/look_state_delta.py`.

### E7: status

- Smoke test `smoke-e7-delta` passed: `state_delta` in `norm_stats.json`, the f = 0 column in `history.csv`, both Huber values in the final table.
- Code committed as `6dd76b3`; 3 seeds launched in parallel (tmux `e7`, GPUs 2–4), same settings as E1 (state weight 1.0, image weight 0.1, Adam 3e-4, batch 32, patience 10).
- Off arm = the 3 existing E6 runs (older commit, same actor). If on vs off differ, rerun "off" on the same commit.
- **Compare the WM with the exact numbers in `val_metrics.json`** (`next_state_delta_huber` vs `next_state_delta_huber_zero`). The Keras val loss averages batch means equally, so the last, smaller batch is over-weighted: 3.912 vs 3.954 in the smoke run (25 batches), negligible on the full val split (629 batches).
- The val frame cache was rebuilt at launch: same 51 episodes, 20,111 pairs as E1/E6.

### Next steps

- [x] Distribution analysis of actions and states.
- [ ] E7 results: action error vs E6, and WM Huber vs f = 0.
- [ ] Send the open questions to Michael.
- [ ] Chunked actor (k = 16) + 6D, option C normalisation.

---

## 2026-10-29

### Today in five lines

- E7 (WM predicts Δstate) **failed**: the actor got ~12× worse, and the WM never beat "no motion" on val.
- Two label-only diagnostics (D1, D2) explain why: one-frame Δ can't be predicted from the WM inputs, so the WM memorised the train episodes.
- E7 also made the state loss ~1000× the action loss, so that memorisation took over the shared encoder.
- Michael's design (predict the absolute state, then subtract) is E1: the change in E7 was the loss scale, not the architecture.
- Decision: keep the E1 world model, and make the **actor** predict motion (chunk of 16 offsets) → E8 / E9.

### E7 results (3 seeds, 51 val episodes)

| | E1 (abs. state) | E6 (WM off) | E7 (Δ state) |
|---|---|---|---|
| val action Huber (best) | 0.0027–0.0031 | 0.0026–0.0035 | 0.032–0.041 |
| best epoch / epochs run | 45–100 | 74–100 | 1 / 11 |
| WM state Huber vs "f = 0" (val) | – | – | 3.07–3.11 vs 2.955 |

Every seed: val action rises from epoch 1 (0.032 → 0.063), train action fits ~20× worse than E1, and the state loss is ~200× (epoch 1) to ~900× (epoch 11) the action loss (in E1 they were ~1:1).

### D1: "no motion" on each split

Script: `scripts/look_delta_reference.py` (labels only). It reproduces E7's logged 2.955, so the target is the same as in training.

| | f = 0 | E7 head, epoch 1 | E7 head, epoch 11 |
|---|---|---|---|
| train | 3.59 | 3.49 | 2.10 |
| val | 2.955 | 3.1 | 4.0 |

**Memorisation, not a train/val shift**: below "no motion" on train, above it on val. A constant (the train mean motion) is worse than 0 on both splits.

### D2: can the one-frame Δ be predicted without the image?

Script: `scripts/look_delta_predictability.py`. Probes on train (ridge, MLP 2×256 Huber), val Huber relative to f = 0:

| Inputs | Best probe | val / (f = 0) |
|---|---|---|
| s, a (the WM inputs minus the image) | ridge | 1.13 (MLP: 1.23, same pattern as E7) |
| s, a, a(t) − a(t−1) | MLP | 0.63 |
| constant velocity f(t−1), no learning | – | 0.50 |
| s, a, f(t−1) | MLP | 0.42 |

- From absolute values, the network can't resolve a change of ~1/1000 of their spread. The same information given as a difference is learnable.
- The motion is smooth: history predicts it well. The WM inputs have no history.

**Conclusion on E7:** the target was not identifiable from the WM inputs, and the amplified loss let the memorisation damage the actor. E1 asked for the same information (the motion), but so quietly that the WM just copied the state.

### Decision: E8 = chunked actor on the E1 architecture

- WM unchanged (absolute s(t+1), MSE, same inputs). Only the actor target changes.
- k = 16; target = offsets from the last command, a(t+i) − a(t−1), i = 0..15.
- Quaternions as now, component difference; reconstruct with normalise(q(t−1) + Δq).
- Option C: one scale per group (position, rotation) per step = max(median, 0.25 × mean) of the group norm, train only; Huber.
- Baselines on the same pairs: stand-still (a(t−1)) and constant velocity.
- E9 = E8 with the WM off, same commit.
- Expect step 1 ≈ stand-still (D2). The test is steps 4–16.

### Next steps

- [ ] E8 code: groups + chunk scale, chunk pairs/targets, per-step metrics + baselines, chunk head, `--chunk` flag.
- [ ] E8 / E9, 3 seeds each.
- [ ] Send the open questions to Michael.

---

## 2026-11-12

### Today in five lines

- In many STAR-IL episodes the tool is out of view, mostly at the end. I checked whether the camera calibration can detect those frames: it can.
- The commanded tool position, projected into the endoscope image, lands on (slightly above) the tool tip, and its entry/exit frames match my hand annotations within a few frames.
- Over train + val, 11.8% of frames have the tool out of view (train 12.2%, val 8.3%), about 85% of them at the end of an episode.
- I implemented trimming: each episode keeps only [first visible, last visible] frame, for the pairs and for every train statistic (`--keep-ranges`).
- Re-evaluating E8 on the trimmed val pairs shows that E8 is at stand-still level (ratio 1.00 untrimmed, 1.016 trimmed). Trimming removes easy frames; it doesn't fix the actor.

### Step 1: does the projection find the tool?

Script: `scripts/look_tool_projection.py` (inspection only, no change to the model).

**Maths** (all numbers read from the dataset folder):
- the transform file gives the camera pose in the world (p_world = R p_cam + t), so world → camera is **p_cam = Rᵀ (p_world − t)**;
- pinhole at the calibration size (848×480), u = fx X/Z + cx, v = fy Y/Z + cy, then rescaled per axis to the video (960×540);
- visible ⇔ Z > 0 and the point lies inside the image;
- distortion only moves the drawn dot. The plumb_bob polynomial (k3 < 0) can fold points far outside the image back inside, so visibility is decided on the undistorted point.

**What I checked:**

| Check | Result |
|---|---|
| Ranges (10 train episodes) | Z > 0 in 100% of frames, depth 0.05–0.17 m: same frame, right direction, right units |
| Dot test (8 frames per episode) | dot on, slightly above, the tool tip; "OUT" with v < 0 (above the image) when the tool is withdrawn |
| Timing strips (`--strips`, 8 episodes) | projected entry/exit = first frame of the new state; matches the real tip entry/exit within a few frames (`timing_validation.csv`) |

**Lag:** `--lag-frames k` is a pure shift (projected frame + k), so annotating once is enough and the mean error is itself an estimate of the lag. **Decision:** lag 0, no margin. This is conservative: frames where only a few pixels of the tool remain count as invisible.

### Step 2: how many frames are invisible? (`--all`, tables only)

| | train (409 ep.) | val (51 ep.) |
|---|---|---|
| invisible frames | 12.2% | 8.3% |
| … start / end / middle | 1.8 / 10.2 / 0.2% | 0.6 / 7.6 / 0.1% |
| trail (end), seconds: mean / median / max | 1.44 / 1.10 / 13.2 | 1.00 / 0.00 / 6.2 |
| episodes: fully visible / middle absence / fully invisible | 175 / 14 / 0 | 29 / 3 / 0 |
| chunk-16 pairs, before → after trimming | 167,491 → 146,609 (−12.5%) | 19,346 → 17,692 (−8.5%) |

- **The problem is the end of the episode.** More than half of train episodes end with the tool out of view.
- **Middle absences are negligible** (0.2%), and each affected episode has a single absence. They are kept.
- **Outliers:** episode 317 has a 13.2 s tail (half the episode); episodes 393, 343, 369 and 434 have 6–7 s.
- **Val has fewer invisible frames than train**, so trimming changes train more than val.

### Step 3: trimming (implemented by Claude Code)

| File | Change in plain words |
|---|---|
| `configs/keep_ranges/star_il_tool_visible.csv` | tracked file `episode, first_visible, last_visible` (460 rows, train + val); regenerated exactly by `look_tool_projection --all --export-keep-ranges`; rule, command and result in its `README.md` |
| `data.py` | section B1: `load_keep_ranges`, `kept_window`, `load_kept_table`, `pair_positions`, `check_keep_ranges`, `file_sha256`. Pairs only where the whole window (t, t+1 or t−1 … t+15) lies in the kept range. Norm stats, quaternion reference, delta and chunk scales read only kept rows. Frames are not deleted, so the cache stays valid. `data.py` knows nothing about the projection. |
| `train.py` | `--keep-ranges`: the file is copied into the run folder with its hash; `--eval-only` reads the copy and checks the hash; `--eval-keep-ranges` evaluates any run on other val pairs (separate JSON); `keep_ranges` column in `results.csv`; baselines are only compared on the same hash |
| `baselines.py` | `--keep-ranges`, output in `outputs/baselines[_canonical]_trimmed/` |

**Safety checks:**
- a missing episode raises an error;
- a file whose episodes ≠ train + val of the dataset is rejected before the run folder exists (this caught a tissue-lift run with the STAR-IL file);
- old runs load as before: recomputing E8's stats without keep ranges reproduces its `norm_stats.json` exactly.

**Trimming changes the normalisation:** the train std of action z drops from 29.6 mm to 20.6 mm, because the tail is the tool being lifted out. **Normalised losses of trimmed and untrimmed runs are not comparable.** Compare them in mm / degrees, or as a ratio to the stand-still baseline on the same pairs.

### E8 on the trimmed val pairs (same weights, `--eval-keep-ranges`)

3 seeds, mean of the 16 steps, model / stand-still on the same pairs:

| | pairs | position mm | ratio | rotation deg | ratio |
|---|---|---|---|---|---|
| untrimmed val | 19,346 | 2.981 ± 0.034 (stand-still 2.986, const. vel. 2.573) | 0.998 ± 0.011 | 0.578 ± 0.003 | 1.005 ± 0.005 |
| trimmed val | 17,692 | 2.807 ± 0.028 (stand-still 2.764, const. vel. 2.452) | 1.016 ± 0.010 | 0.561 ± 0.003 | 1.008 ± 0.006 |

- **The error drops 6% only because the pairs are easier.** Stand-still drops by the same amount.
- **E8 is at stand-still level**, at every step (1, 8, 16). On the visible frames it is slightly worse than doing nothing.
- **Constant velocity beats both** in position up to about step 12. A model that uses the recent motion should at least match it.

**Conclusion:** trimming makes the data cleaner, but it does not fix the actor. The bottleneck is how much the inputs (frame, state) tell the model about future motion. This is consistent with D2: from absolute values the motion is not identifiable, but from history it is.

### Next steps

- [ ] Trimmed E8, 3 seeds (`star-il-simplecnn-latent512-canonq-chunk16-trim-seed{0,1,2}`): target ratio < 1.016 / 1.008.
- [ ] If they also stay at ≈ 1.0: give the actor the recent motion (a(t−1) − a(t−2), or a short history), and compare with constant velocity.
- [ ] Commit the projection script, the keep-ranges file and the trimming code.
- [ ] Send the open questions to Michael.

---

## 2026-11-13

### Today in five lines

- Trimmed E8 (tool-visible frames only, 3 seeds) is **exactly stand-still** (1.001 / 1.006), with a 10× smaller seed spread than E8: every seed = "offset ≈ 0". Trimming stays, but it doesn't fix the actor.
- All chunk runs keep their epoch-1 weights; after that train falls and val rises (memorisation).
- Step 1a (WM state = s(t) + zero-initialised Δ): the state head is now **at copy_state (1.03×)** instead of 23× worse, but never below it on val, while train goes below (memorisation).
- 1a made the actor **15% worse** than stand-still (1.152 / 1.141), like E9. Interpretation: the old head's large initial error only delayed the actor's memorisation; "WM = mild regulariser" was that delay.
- Every head is at or below its trivial baseline (actor vs stand-still, state vs copy, image 4–6× worse than copy_frame), while train loss falls in all of them: the bottleneck is input information, not capacity.

### Trimmed E8: setup

Same as E8 (simple_cnn, latent 512, canonical quaternions, chunk 16, WM on, 3 seeds) + `--keep-ranges configs/keep_ranges/star_il_tool_visible.csv`. Every train statistic (norm stats, quaternion reference, chunk scale) comes from the kept rows only.

**Which numbers compare:**

| Comparison | Same val pairs? | Same normalisation? | Valid metrics |
|---|---|---|---|
| Trimmed E8 vs E8 on trimmed val (`val_metrics_keep_star_il_tool_visible.json`) | yes, 17,692 | no (z std 29.6 → 20.6 mm) | mm, degrees, ratio to stand-still, `next_image_mse` |
| Trimmed E8 vs E8 on untrimmed val | no (17,692 vs 19,346) | no | only ratios to the baselines on each run's own pairs |

`action_mse` (8.35 vs 6.20) and `action_huber` (0.780 vs 0.639) differ only because of the normalisation: not used.

### Result: mean of the 16 steps (3 seeds, mean ± std)

| | pairs | position mm | ÷ stand-still | ÷ const. vel. | rotation ° | ÷ stand-still | ÷ const. vel. |
|---|---|---|---|---|---|---|---|
| E8, untrimmed val | 19,346 | 2.981 ± 0.034 | 0.998 ± 0.011 | 1.158 | 0.578 ± 0.003 | 1.005 ± 0.005 | 0.753 |
| E8, trimmed val | 17,692 | 2.807 ± 0.028 | 1.016 ± 0.010 | 1.145 | 0.561 ± 0.003 | 1.008 ± 0.006 | 0.737 |
| **Trimmed E8** | 17,692 | **2.768 ± 0.003** | **1.001 ± 0.001** | 1.129 | **0.560 ± 0.001** | **1.006 ± 0.002** | 0.735 |
| stand-still (trimmed val) | 17,692 | 2.764 | 1 | – | 0.557 | 1 | – |
| const. velocity (trimmed val) | 17,692 | 2.452 | – | 1 | 0.761 | – | 1 |

**Per step (trimmed E8 ÷ stand-still):** position 1.001 at every step 1–16; rotation 1.004 (step 1) → 1.006 (step 16). Flat across the horizon = the "no change" predictor.

**Per step (trimmed E8 ÷ const. velocity), position:** 2.06 (step 1), 1.59 (step 4), 1.22 (step 8), 1.06 (step 12), 0.97 (step 16). Constant velocity wins up to ~step 14. In rotation the model "wins" at every step (0.91 → 0.68), but only because constant velocity is bad at rotation (noisy angular velocity).

### What it means

**a) The gain over E8 is a move towards zero offsets, not learned motion.**
- Same pairs: 2.768 vs 2.807 mm (−1.4%). With 3 seeds, Welch t ≈ 2.4, df ≈ 2: **not significant**.
- The seed spread drops 10× (±0.003 vs ±0.028 mm). Three independent trainings within 0.1% of stand-still = the same trivial predictor.

**b) Why E8 was 0.998 on untrimmed val but 1.016 on trimmed val (hypothesis, not checked yet).**
- The removed pairs (1,654 on val) are not only the withdrawal tail but also the approach at the start: the tool is off-screen while the robot moves fast (val frames removed: 0.6% at the start, 7.6% at the end).
- They are fast pairs: stand-still ≈ 5.36 mm on them (vs 2.76 mm on the kept pairs), and E8 ≈ 4.84 mm = **0.90× stand-still** there. E8's small edge on untrimmed val comes entirely from these pairs.
- Two explanations: (1) a **constant drift** learned from these phases, which helps on them and hurts on visible pairs; (2) a **"no tool in image" cue**: E8 predicts motion only when the tool is not visible.
- Check: mean predicted offset (per axis, step 16) of E8 **separately on visible and removed pairs**. ≠ 0 on both = constant drift; ≠ 0 only on removed = image cue. Trimmed E8 should be ≈ 0 on both.

**c) The checkpoint is the barely trained model.** After epoch 1 it has seen every pair once and learned only the mean offset ≈ 0 (≈ the median, under Huber).

| | best epoch | val action loss: best → last | train action loss: first → last |
|---|---|---|---|
| E8, seeds 0 / 1 / 2 | 1 / 1 / 2 | 0.667 → 0.95 (+43%) | 0.66 → 0.25 |
| Trimmed E8, seeds 0 / 1 / 2 | 1 / 1 / 1 | 0.780 → 1.15 (+47%) | 0.76 → 0.28 |

- Every epoch that learns something makes val worse. Early stopping on `val_action_output_loss` therefore keeps the epoch-1 weights, which are ≈ the Huber-optimal constant (offset ≈ 0) = stand-still.
- So "E8 ≈ stand-still" means "the selected model has learned nothing beyond the mean offset", not "the model learned to stand still".
- Trimming doesn't change this pattern (same shape, same relative size). It matches D2 and the chunk probe: without history, (frame, state) doesn't identify the future motion.

**d) World model (auxiliary).**

| | next_image_mse (val) | next_state_mse (normalised) |
|---|---|---|
| E8, untrimmed val | 0.00302 ± 0.00021 | 0.0040 ± 0.0012 |
| E8, trimmed val | 0.00306 ± 0.00021 | 0.0041 ± 0.0013 |
| Trimmed E8 | 0.00314 ± 0.00003 | 0.0036 ± 0.0015 |

- Images: same on the same pairs. State: only roughly comparable (trimming moved the state std by up to 5%).
- Both WMs are evaluated at epoch 1, because the checkpoint is chosen on the action loss. Their val image loss keeps improving to ~0.0023 by epoch 10. The val state loss gets worse (0.003 → 0.017–0.027): the state head overfits too.

### Step 1a: Δstate with a skip connection

**What:** next_state = s(t) + Dense(...), with the last Dense zero-initialised, so the untrained model is exactly copy_state (checked before training: max difference 0.0). The loss stays MSE on s(t+1), as in E1 / trimmed E8. Same parameter count (71,975,675). Flag `--state-skip`, commit `2bde5ef`. New reference line in every run: `val_next_state_output_loss_copy` (history.csv) and `next_state_mse_copy` (val_metrics*.json).

**My five lines:**

| | |
|---|---|
| Question | Can the WM state head beat copy_state on val, with a stable curve? |
| Hypothesis | Predicting the small change Δ is easier than the full state. |
| Prediction | 1a gives a smooth curve, close to copy_state but not clearly better. |
| Surprise | Still worse than copy_state → the inputs lack motion info. |
| Change | WM branch only; actor and trimmed data as in C (trimmed E8). |

**Results** (3 seeds, trimmed val, 17,692 pairs; same keep ranges, so identical statistics and comparable normalised losses):

| | Trimmed E8 (absolute head) | **1a (skip)** | Trivial baseline |
|---|---|---|---|
| `next_state_mse` | 0.0036 ± 0.0015 (23× copy) | **0.000160 ± 0.000002 (1.03× copy)** | copy_state 0.000156 |
| actor position ÷ stand-still | 1.001 ± 0.001 | **1.152 ± 0.008** | 1 |
| actor rotation ÷ stand-still | 1.006 ± 0.002 | **1.141 ± 0.028** | 1 |
| actor Huber | 0.780 ± 0.001 | 0.878 ± 0.019 | stand-still 0.779 |
| `next_image_mse` (checkpoint) | 0.00314 ± 0.00003 | 0.00351 ± 0.00019 | copy_frame ≈ 0.0006¹ |
| best epoch | 1 / 1 / 1 | 1 / 1 / 1 | |

¹ From `baselines_canonical_trimmed` (18,457 one-step trimmed pairs; almost the same set as the chunk pairs, not identical).

**What it means:**

1. **The state head stays at copy in every epoch (1.02–1.10×), never below.** Train goes below its own copy level (0.000157): 0.000156 → 0.000130 (−17%) = memorisation. The val rise is small (+2–10% over copy) because the head only outputs the small Δ; it is about half the train drop or less.
2. **~94% of the copy error is `endo360_joint_pos`** (the needle driver). The kuka joints barely move per frame.
3. **The actor got 15% worse** (1.152 / 1.141). With 1a its train loss falls already in epoch 1 (0.72 vs 0.76) and val rises at once (0.86–0.90 vs 0.78), like E9 (WM off). *Interpretation:* the old absolute head's large initial error dominated the gradients reaching the shared encoder in epoch 1, so the actor memorised more slowly. 1a removes that, like E9. So the old "WM = mild regulariser" was a **delay of memorisation**, not useful structure.
4. **Every head is at or below its trivial baseline:** actor vs stand-still, state vs copy_state, image 4–6× worse than copy_frame (≈ 0.0006). Train loss falls in every head, so capacity isn't the limit: **the bottleneck is input information.**

**Note:** 1a and E7 differ in loss (MSE vs scaled Huber), initialisation, actor (chunk) and data (trim), so 1a doesn't prove that the loss scale alone caused E7's failure.

**Verdict:** 1a met its success criterion (stable curve, no rise), and my prediction was right.

### Decision

- **Keep trimming as the default for STAR-IL** (cleaner data, a lower seed spread, no bias from the removed fast phases).
- **Keep the 1a state head** (starts at copy_state, honest reference line, no initial gradient shock).
- I follow Michael's roadmap order: step 1 = the world model (1a done), history = step 4.

### Next steps

- [x] Trimmed E8, 3 seeds: 1.001 / 1.006, below the 1.016 / 1.008 target, but only because it reached stand-still.
- [x] Commit the projection script, the keep-ranges file and the trimming code (`29c0fb8`).
- [x] Step 1a: Δstate with a skip connection, 3 seeds (`2bde5ef`).
- [ ] Check hypothesis b: mean predicted offset of E8 (and trimmed E8) separately on visible and removed val pairs.
- [ ] Send the open questions to Michael.

---

## 2026-11-16

### Today in five lines

- New tool: `--val-every N` (commit `58b7a93`) validates every N batches instead of once per epoch. Epoch 1 is proven bitwise identical to a normal run.
- Run 1a-val500 (trim-skip, seed 0, `--val-every 500`): the best check is at **batch 500 (0.11 epochs), ≈ stand-still**.
- At that point the actor equals an input-free rule, "always predict the mean training offset" (0.7787 vs 0.7785).
- From batch ~1,000, train goes below stand-still and val goes above it at the same moment: memorisation.
- Early stopping can't fix the actor: the bottleneck is the input information.

### The tool: `--val-every N`

**Why:** every run so far had "best = epoch 1", which is the earliest point measured. What happens inside epoch 1 was invisible.

**How (in simple words):**
- The training data becomes an endless reshuffled stream (`.repeat()` after `.batch()`, so each pass keeps its own smaller last batch). Keras treats N batches as one "epoch" (`steps_per_epoch=N`), so checkpointing, early stopping and logging run every N batches. Validation is always the full val split.
- `--epochs`, `--patience` and `--vis-every` stay in real epochs and are converted to checks with ceil(x × batches per epoch / N). At N = 500 (4,582 batches per epoch): 100 epochs = 917 checks, patience 10 = 92 checks.
- New in every run: `batches_seen` / `epochs_seen` columns (a real x-axis), the stand-still reference line `val_action_output_loss_standstill` (0.7795 on trimmed val, equal to `chunk_baselines.json` to 8e-9), and `best_batch` / `best_epoch_equiv` in `config.json`. `best_epoch` keeps its meaning (index of the best check), so old code still works.

**The shuffle finding:**

| | epoch 1 | epoch 2 | epoch 3 |
|---|---|---|---|
| normal Keras epochs (`shuffle_order: keras_epochs`) | shuffle #1 | #3 | #5 |
| `--val-every` (`shuffle_order: repeat`) | #1 | #2 | #3 |

- Normal Keras (3.15, `epoch_iterator.py`) creates an extra iterator between epochs, and creating an iterator already draws the next reshuffle. So every second shuffle is silently skipped.
- Test (`scripts/check_val_every_weights.py`, deterministic smokes, `--val-every 11` vs none): **all 86 weight arrays are bitwise identical after epoch 1**, despite the extra mid-epoch validation. After epoch 2 they differ, because of the data order, not the validation. Later epochs therefore use a different, equally random order. This is recorded in `config.json` as `shuffle_order` (old runs: `keras_epochs`).
- **Lesson:** `scripts/check_repeat_batches.py` passed, but it compared against plain tf.data passes, not against Keras. Only the test against the real training found the difference.

**Cost:** at N = 500, 16 s training + 16 s validation per check (≈ 2× the run time).

### Run 1a-val500

Same as 1a seed 0 (simple_cnn, latent 512, canonical quaternions, chunk 16, trimmed, `--state-skip`, WM on) + `--val-every 500 --seed 0`. Same `norm_stats.json` as 1a seed 0.

**My five lines:**

| | | Outcome |
|---|---|---|
| Question | Inside epoch 1, is there a moment where the actor beats stand-still? | Formally at batch 500 (−0.1%), but not a real win (see below). |
| Hypothesis | The general part is learned in the first few hundred batches, then memorisation starts. | **Confirmed, refined:** the general part is the **mean training offset**, not 0. Memorisation starts by batch ~1,000. |
| Prediction | Best around batch 500–1,500, still ≈ stand-still. | **Confirmed** (best at 500). |
| Surprise | Clearly below stand-still at some check. | **Not observed.** |
| Change | Evaluation schedule only. | **Holds** (epoch 1 bitwise identical). |

**The curve** (action loss, Huber in target units; val stand-still 0.7795, train stand-still 0.7629):

| batch | epochs | train action loss² | val action loss | val − stand-still |
|---|---|---|---|---|
| 0¹ | 0 | – | 0.7799 | +0.0005 |
| **500** | **0.11** | 0.7755 | **0.7785** | **−0.0010** |
| 1,000 | 0.22 | 0.7559 | 0.7806 | +0.0011 |
| 1,500 | 0.33 | 0.7444 | 0.7826 | +0.0031 |
| 2,000 | 0.44 | 0.7372 | 0.7925 | +0.013 |
| 3,000 | 0.65 | 0.7106 | 0.8210 | +0.042 |
| 4,500 | 0.98 | 0.6599 | 0.8986 | +0.119 |
| 9,500 | 2.07 | 0.4849 | 1.0164 | +0.237 |
| 46,500 | 10.15 | 0.2646 | 1.1031 | +0.324 |

¹ Not a logged check: an untrained model built with seed 0, evaluated afterwards on the same val pairs (its outputs are ≈ 0, |pred| 0.031).
² Mean over the last 500 batches (Keras resets the training metrics at every check).

**Run facts:** 93 checks (1 + 92 patience), stopped at 46,500 batches (10.15 epochs), 49.7 min.

- **Val is lowest at the first check and rises almost monotonically.** There is no plateau. By the end of epoch 1 it is 12% above stand-still.
- **This explains the old "best = epoch 1".** The 1a seeds had val 0.858–0.896 at epoch 1. This run has 0.8986 at batch 4,500, inside that band (not bitwise comparable: the normal runs were not `--deterministic`). The real minimum was more than 4,000 batches earlier.

### Is the batch-500 advantage real?

Best weights vs stand-still, per pair, on all 17,692 trimmed val pairs (51 episodes):

| Test | Result |
|---|---|
| mean difference (model − stand-still) | −0.0008 (−0.1%) |
| pairs where the model is better | 48.1% |
| episodes where the model is better | 34 / 51 (sign test p = 0.024) |
| 95% bootstrap CI over episodes | [−0.0025, +0.0009]: **includes 0** |
| position error, mean of 16 steps | 2.766 mm vs 2.764 mm stand-still |
| rotation error, mean of 16 steps | 0.557° vs 0.557° |

The sign is consistent per episode, but the size is tiny: not significant once the differences are weighted by size, and gone in physical units. Two caveats:
- **Selection bias:** the best of 93 checks, chosen on the same val set it is measured on. This makes the result optimistic.
- **The logged val loss is batch-weighted, not exact:** the logged val loss of the best check is 0.77849, and re-evaluating the same weights per pair gives 0.77867 (1a seed 0: 0.8792 vs 0.8794). This ≈ 2e-4 gap is not noise. Keras logs the val loss as the unweighted mean of the batch means (our batch size is `None` in the tf.data graph), so the last, smaller batch (28 of 17,692 pairs) is over-weighted. The tests above use the exact per-pair values; the checkpoint was chosen on the logged one. Since step 1b every run also logs the exact value as `val_action_output_huber` (checked: 0.778667 = per-pair to 7e-8). The conclusions don't change.
  *(Corrected 2026-11-16: first written as "numerical noise of the same order". Found when the new per-dimension state metrics did not average to the logged state loss.)*

### What the actor learned

- **At batch 500 it ignores its inputs.** The prediction spread across pairs is 0.059 (target 2.25), and the correlation with the target is 0.026. The input-free rule "always predict the mean training offset" scores the same (0.7785 vs 0.7787 for the model).
- **From batch ~1,000 its predictions depend on the input.** Train loss goes below the best-constant level (≈ 0.76: stand-still 0.7629, mean offset 0.7628, median offset 0.7624 on train). A model that ignores its inputs can't do that. *This is a deduction, not measured directly.* The moment is approximate, because the train loss is averaged over the last 500 batches.
- **At the same moment val gets worse**, so what it learns from the inputs doesn't generalise.
- **Careful wording for conclusions:** "In this setup no generalising use of the inputs is visible." Not "the model never uses its inputs": a small generalising part could be hidden under larger memorisation.

### World model

- **State:** stays at copy level (≈ 0.00016, ratio ≈ 1.0), as in 1a.
- **Image:** val falls from 0.0189 to 0.0023, but copy_frame on trimmed val is ≈ 0.0006³. So it is ≈ 4× worse than copying the frame: it learns to **redraw the scene**, not the dynamics.
- The WM can't provide motion information that isn't in a single snapshot.

³ From `baselines_canonical_trimmed` (0.000607, one-step trimmed pairs; almost the same set as the chunk pairs, not identical).

### What it means

- **The earlier trim-skip runs looked 10–15% worse than stand-still only because they were measured late** (epoch 1). Measured early, the actor ties stand-still.
- **Early stopping can't fix this:** no point on the curve beats the mean-offset rule.
- **The best-checkpoint row of this run in `results.csv` (action Huber 0.7787) is "≈ train-mean offset", not a learned policy.**
- **For 1b and 1c the actor metric won't be informative.** Judge the WM state curve against copy_state, and the image against copy_frame.

### Next steps

- [x] `--val-every N`, commit `58b7a93`, epoch-1 proof.
- [x] Run 1a-val500.
- [ ] Decide: add a "train-mean offset" reference line (labels only) now or with 1b.
- [ ] Step 1b: deeper state head (1–2 more Dense layers), with `--val-every 1000`.
- [ ] Step 1c: depthwise convs, WM branch only.
- [ ] Nice to have: save weights at a few checks and measure prediction spread and correlation on train and val (direct proof of when the inputs start to be used).
- [ ] Skipped: `--val-every 50` diagnostic (batch 0 and 1,000 are both ≈ stand-still, so it can't change the conclusion).

---

## 2026-11-17

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

### Today in five lines

- Step 1b (deeper state head, K = 2 and 3, seed 0, `--val-every 1000`): **0 of 47 checks below copy_state**; more depth only adds a little memorisation. [M]
- The per-joint metrics show that **endo360 (the needle driver) is 94% of the state copy error** (93.5% in radians): the WM state metric mostly measures one joint. [M]
- endo360 is not commanded by the action, changes on 16% of frames in encoder steps of 0.0006 rad, and contains one-frame glitches (4 events in val = 26% of its copy error). [M]
- The actor controls only the KUKA arm; the arm is smooth and predictable with history (constant velocity 7–14× better than copy). [M]
- Next: evaluate KUKA and endo360 separately; ask Michael whether the WM should keep, balance or exclude endo360.

### Step 1b: code (implemented 2026-11-16)

**Commit 1 (`4f9fdac`): measurements only, no model change**

| What was modified | Why | What it does |
|---|---|---|
| `val_action_output_loss_trainmean` reference line | 11-16: the actor at its best equals "always predict the mean training offset" | The input-free bar "average training offset" (0.7785 on trimmed val), logged next to stand-still |
| Per-joint state metrics, each with its own `_copy` line | The aggregate state loss can hide which joint drives it | One val MSE column per state dimension, and the copy_state value of the same dimension |

**Commit 2 (`c578b50`): `--state-layers K`**

| What was modified | Why | What it does |
|---|---|---|
| K − 1 extra `Dense(128, relu)` layers before `state_change` | Test Michael's hypothesis "one hidden layer is too simple" | Deeper state head; `state_change` stays zero-initialised and the skip stays, so the untrained model is still copy_state (checked: difference 0.0) |
| Own seeds for the new layers, `GlorotUniform(seed = seed + 1000 + i)` | Keras draws initial weights from one global sequence in creation order: new layers would shift the decoder's initialisation | Every other layer starts bitwise identical to K = 1 (checked: 0.0 on all 28 shared weight arrays) |
| `cfg.get("state_layers", 1)`, `cfg.get("seed", 0)` | Old runs have neither key | Old runs stay loadable; +16,512 parameters per extra layer (128 × 128 + 128) |

**Commit 3 (`7eaf2b8`): exact actor metric**

| What was modified | Why | What it does |
|---|---|---|
| `val_action_output_huber` | Keras logs the val loss as the mean of batch means, because `tf.numpy_function` hides the batch size: the last batch of 28 pairs counts 32/28 too much (≈ 0.03%) | Exact per-pair Huber, logged at every check. `MONITOR` unchanged (`val_action_output_loss`) |

### Step 1b: my five lines and outcomes

| | | Outcome |
|---|---|---|
| Question | Does a deeper state head let the WM beat copy_state on val? | **No.** 0 / 47 checks below copy, K = 2 and 3, overall and on endo360. [M] |
| Hypothesis | (Michael) one hidden layer is too simple for s(t) → s(t+1). | **Not supported.** [M] |
| Prediction | Val stays at copy; train goes lower than in 1a. | **Confirmed.** The train ordering is small and from one seed: suggestive, not established. [M] |
| Surprise | Val below copy at some check by more than the noise. | **Not observed.** Best checks 1.003 (K = 3) and 1.004 (K = 2), both at batch 1,000. [M] |
| Change | State head only. | **Holds:** encoder, actor and decoder start bitwise identical to K = 1. [M] |

### Step 1b: results

Seed 0, trimmed val, `--val-every 1000`; 47 checks per run (≈ 43 min). [M]

| batch | val state ÷ copy, K = 1 / 2 / 3 | train state ÷ train copy, K = 1 / 2 / 3 |
|---|---|---|
| 1,000 | 1.005 / 1.004 / **1.003** | 0.87 / 0.97 / 0.97 |
| 5,000 | 1.016 / 1.015 / 1.011 | 0.99 / 0.98 / 0.98 |
| 10,000 | 1.026 / 1.017 / 1.036 | 0.83 / 0.94 / 0.94 |
| 30,000 | 1.045 / 1.053 / 1.069 | 0.77 / 0.83 / 0.81 |
| 46,000 | 1.052 / 1.046 / 1.072 | 0.71 / 0.75 / 0.73 |
| **last ~5 epochs, mean** | **1.051 / 1.060 / 1.072** | **0.84 / 0.82 / 0.80** |

K = 1 is run 1a-val500 (checks every 500 batches, the same batch counts read off). Its values come from the batch-weighted logged loss (≈ 1e-3 relative offset); K = 2 and 3 from the exact per-dimension metrics.

- **The untrained head is exactly copy (1.000); every check after that is worse.** Training only moves the head away from copy, at every depth. [M]
- **More depth = a bit more memorisation:** train goes further below copy (0.84 → 0.80), val rises a bit more (1.051 → 1.072). The differences are about the size of the check-to-check jitter (±0.01–0.02), one seed each. [M; the trend itself is H]
- **Per joint:** `kuka_joint_pos[1]` dips below its copy line in 19% of the K = 2 checks (min 0.963), but its median is 1.025 and it carries 1.5% of the error: noise, not a signal. [M]
- **Actor:** best at the first check (batch 1,000). Exact Huber 0.7813 (K = 2) / 0.7805 (K = 3), just above stand-still (0.7795) and train-mean (0.7785). Then it memorises as in 1a. The state-head depth doesn't change the actor. [M]
- **Image:** 0.0076 → 0.0023, still ≈ 4× worse than copy_frame (0.0006). [M]

### endo360: three data checks

`scripts/look_endo360.py` (tables only, train + val, 460 episodes, never test; ≈ 6 s). Every check is reported on all frames and on the kept frames (`star_il_tool_visible.csv`); the two agree to within a few %. Check 3 uses the exact val pairs of the runs (17,692; the normalised copy MSE per joint matches `config.json` exactly). Outputs: `outputs/analysis/endo360_checks/`.

**Check 1: what are the large jumps?**
- *Question:* the top 1% of val pairs carry 69% of the endo360 error. Real fast movements, or an artefact?
- *Decision rule (written before looking):* |Δ| ≈ 2π or ±π flips → wrap-around; a jump followed within 1–3 frames by an opposite jump of similar size → glitch; neither, and the value stays → real movement.

| | all | kept | run pairs (val) |
|---|---|---|---|
| \|Δ\| p50 / p99 / p99.9 / max (rad) | 0 / 0.020 / 0.052 / 0.126 | 0 / 0.020 / 0.056 / 0.126 | 0 / 0.021 / 0.048 / 0.126 |
| count > 0.1 / > 0.5 / > 1 / > 3 rad (train + val; val) | 66 / 0 / 0 / 0 | 66 / 0 / 0 / 0 | 8 / 0 / 0 / 0 |
| top 1% share of Σ Δ² | 0.70 | 0.71 | **0.69** |

- *Result:* **glitch branch.** [M]
  - No wrap-around: the largest |Δ| is 0.126 rad (0.04 π), and all values lie within ±0.396 rad.
  - The 66 deltas > 0.1 rad are **30 one-frame out-and-back spikes (26 train, 4 val) plus 6 unpaired deltas, in 36 episodes**. Each spike jumps 0.11–0.126 rad toward zero for one frame and comes back (e.g. episode 437: 0.116 → −0.010 → 0.108).
  - Their size is 173–208 encoder ticks (not one fixed count). All are inside the kept windows.
  - They are ≈ 0.2% of all endo360 changes, but the **8 val spike deltas (4 events) carry 25.7% of the val endo360 copy error**.
- "Recording error" is **[H]**: the frame strips (`check1d_*.png`) show no visible tool change, but only at thumbnail size, so they're not conclusive.
- Per episode (median): range 0.17 rad, net change ≈ 0, path ÷ range 2.4. The joint goes back and forth. [M]

**Check 2: is the staircase a slower sampling rate (sample-and-hold)?**
- *Decision rule:* one dominant regular gap between change frames while KUKA changes on almost every frame → sample-and-hold; irregular gaps → the joint really stops and starts.

| gap between change frames (kept) | 1 | 2 | 3 | 4 | 5 | 6–15 | > 15 |
|---|---|---|---|---|---|---|---|
| count | **15,715** | 3,923 | 1,808 | 907 | 622 | 1,978 | 2,435 |

| share of pairs that change (kept) | endo360 | KUKA joints | action dims |
|---|---|---|---|
| | **16%** | 87–99.7% | 99.8–99.9% |

- *Result:* **sample-and-hold not supported.** [M]
  - The most common gap is 1 frame (63% of gaps ≤ 15), and the counts fall off steadily: the sensor reports changes on consecutive frames at 30 Hz.
  - 100% of the non-zero |Δ| are integer multiples of **0.0006059 rad** (0.035°, encoder ticks). The most common step is 1 tick, then 8, 7 and 2.
- It fits neither branch cleanly: the gaps are irregular, but mostly short. **[H]:** slow motion below one tick per frame (< 0.018 rad/s ≈ 1°/s) shows up as irregular single ticks.

**Check 3: is "endo360 = 94% of the error" real, or a normalisation effect?**
- *Decision rule:* endo360 still ≳ 80% of the copy error in radians → real; much smaller → normalisation effect.

| val run pairs (n = 17,692) | share, rad² | share, normalised | RMSE (°/frame) | train std (rad) |
|---|---|---|---|---|
| endo360 | **93.5%** | **94.0%** | 0.27 | 0.140 |
| each KUKA joint | 0.05–1.7% | 0.02–2.7% | 0.006–0.037 | 0.110–0.962 |
| endo360, top 1% pairs removed | 81.9% | 82.8% | 0.15 | |

- *Result:* **real.** [M] endo360's std is in the same range as the KUKA stds (only joint 6, 0.96 rad, is an outlier), so normalisation barely changes the shares. Each endo360 step (0.004–0.05 rad) is 10–40× larger than a KUKA joint's per-frame change.

### What it means

- **The state is two problems.** [M for the properties; H that endo360 is unpredictable from the inputs]
  - The KUKA arm: smooth, commanded (the action is its pose), predictable with history.
  - endo360: rare tick steps, not commanded, back and forth, plus glitches.
- **The WM's state loss and metric are 82–94% endo360,** a joint the actor doesn't control. [M] This hides what the WM does on the arm, and probably pulls its state effort away from it. [H]
- **1a and 1b weren't failing "on the state" in general,** but mostly on one joint that may be unpredictable by construction. [H]
- **Whether the WM can beat copy on the KUKA joints is still open:** KUKA ratio over the checks 1.01–1.34. [M] Two hypotheses [H]: endo360 dominates the loss, or the per-frame KUKA change is tiny compared with the absolute values the network sees.
- **This doesn't change what the actor must learn, but it changes how the WM must be trained and evaluated.**

### Corrections

- "The needle driver moves in sparse, unpredictable bursts": this was **my interpretation of measured statistics** (83% still, top 1% = 69%, lag-1 correlation −0.04), not from a paper. Measured today: rare tick steps going back and forth, plus one-frame glitches that make up a large share of the "bursts".
- "Sample-and-hold staircase" [H, 11-17] → **not supported** (check 2).
- "The large jumps are wrap-arounds" [H] → **no:** one-frame glitches (check 1).
- "94% is a normalisation artefact" [H] → **no:** 93.5% in radians (check 3).
- `instruction.text` is "suture throw" in every frame [M, 8,635 pairs, train episodes 0–19]: no usable subtask labels, although the README mentions subtask-specific instructions.

### Next steps

- [x] 1b, K = 2 and 3, seed 0.
- [x] endo360 checks 1–3.
- [x] Are all glitches the same number of encoder ticks? No: 173–208 ticks. [M]
- [ ] Split the state evaluation: KUKA (vs copy and constant velocity) and endo360 (vs copy), always reported separately.
- [ ] Report endo360 with and without the glitch pairs.
- [ ] Look at the glitch frame strips at full size.
- [ ] Ask Michael: keep, balance or exclude endo360 in the WM state target? Repair the glitches? 1c as planned, or history earlier?
- [ ] Decide whether to commit `scripts/look_endo360.py` as the evidence for the checks.

---

## 2026-11-19

- Analysis scripts moved to `scripts/analysis/`; commands in earlier entries refer to the old paths.
- `check_wm_off_gradient` had been failing since E7 (`build_model` gained a `stats` argument in `6dd76b3`); fixed by passing `stats=None`. Re-run with today's code: same result as for E6 (weights 1, 0, 0: largest gradient difference 0.0 over 28 variables; control 1, 1, 0.1: 24 of 28 differ).
- `dataset_root` bug, since 2026-10-16: the four oldest STAR-IL runs (`star-il-simplecnn-latent512-seed0` = E1 and `…-canonq-seed0/1/2`) saved an absolute `dataset_root`, every other run and `baselines.json` a relative one, and `Path` equality compares the spelling. Effects: the E1 `--eval-only` table never showed the baseline columns, and reloading one of those runs rebuilt the val frame cache (and the next relative run rebuilt it back). No metric was wrong. Fix: `run_config.dataset_root` returns the repo-relative path for an absolute path inside the repo; E1 now shows its baselines, its 37 re-evaluated metrics are identical, and E1 → 1c → E1 rebuilds nothing.
- `check_orientation_error` and `look_static_vs_moving` had also been failing since E7 (same `build_model` signature change, `6dd76b3`); fixed by passing the run's own statistics (`build_model(cfg, stats)`; E7 runs need them). Quick runs on E1 / the E1-E2-E6 runs: `look_static_vs_moving` identical to its 10-27 quick-test CSVs; `check_orientation_error` within about 1e-4 relative of its 10-20 quick-test file (older script version and code, not the fix). E1's full `check_orientation_error.json` (10-21) predates `pos_err_raw`, so `compare_runs` needs it re-run.

---

## 2026-11-20

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

### Today in five lines

- **History inputs h(t) = [Δs(t), Δa(t−1)] move the actor from ≈ 1.00× to 0.556× stand-still** [0.548, 0.566], 3 seeds. Without history, five step-1 runs (1a / 1b / 1c, 11-16 to 11-18) all had their best check at the first check, at stand-still. [M]
- **The actor uses almost only Δs(t), the last state change.** Zeroing Δs → 0.916×; zeroing Δa → 0.611×; zeroing both → 1.019× (= stand-still). [M]
- It beats constant velocity on the commands (1.185× stand-still) by far: the history is used as an input, not copied as a rule. [M]
- **The WM state head beats copy_state for the first time:** 159 of 160 checks below copy (without history: 0 of 281). KUKA 0.14–0.19× copy, but still worse than constant velocity (0.107×). [M]
- The actor still memorises from ≈ 1.5 epochs on (best check 7–8 of 53; train/val gap 0.73 at the end). Next: does the image add anything once the history is there? → experiment B (11-23).

### Code (three commits + one refactor)

| Commit | What was modified | Why | What it does |
|---|---|---|---|
| `8e07a35` | `CheckMonitor`, `timeline_callback` → `models/callbacks.py` | Refactor (train.py keeps no callbacks) | Unchanged; `CheckMonitor` gets the monitored name as an argument. History columns identical to the earlier smoke run |
| `82c1b15` | `val_action_output_loss_constvel` reference line | The bar for "uses the last command change": the rule offset_i = (i+1)·(a(t−1) − a(t−2)) | Logged next to stand-still and train-mean, through the same `chunk_baselines` functions as `chunk_baselines.json` (so they always agree). **0.9239 = 1.185× stand-still:** extrapolating the last command change is *worse* than standing still |
| `fda6107` | `--history` (data.py D3, `swm.py`, pipeline, train) | 1a–1c: without history, neither branch got past "nothing changes" | h(t) = [s_n(t) − s_n(t−1), a_n(t−1) − a_n(t−2)], normalised units, each dim ÷ its train std (`history_scale` in `norm_stats.json`), **no mean subtracted**, so 0 still means "no change" |
| `5e58cba` | `scripts/analysis/look_history_ablation.py` | Which half of h(t) do the trained models use? | Eval-only: the best weights with Δs, Δa or both zeroed, through the same `evaluate()`; "full" reproduces `val_metrics.json` within 1e-4 relative (GPU) |

Design choices in `--history` [M: from the code]:
- **Both branches** get h(t), appended *last* to the actor's and the WM's concat. No new layer: the first actor Dense, the first state-head Dense and the latent Dense get 15 more input rows. Since Glorot's limit depends on fan-in, these three kernels start different from 1a; every other weight starts identical.
- **The fallback is 0 ("change unknown"), with each change following the rule of its own reference line:**
  - Δs uses `prev_in_window`, the rule of constant-velocity state.
  - Δa uses `chunk_anchors`, the rule of constant-velocity Huber.
  - Fallbacks: Δs 0 / 0 pairs (train / val), Δa 305 / 45 (the t = 1 pairs, where a(t−2) is not in the episode).
- The scale is the std over the *real* changes only (fallback zeros excluded), ddof = 0 like `compute_norm_stats`. Parameters: 71,989,115 (1a: 71,975,675; +13,440 = 15 rows × (512 + 256 + 128)).

### My five lines and outcomes

My exact pre-run wording was not recorded. These lines are **reconstructed on 11-23 from the evidence that existed before the runs**: the probes in `docs/experiment-comparison.md` §5 (D2 and the chunk probe, fitted on train, scored on val) and the design in `fda6107`. Read the "Prediction" row with that in mind.

| | | Outcome |
|---|---|---|
| Question | Does one step of history (the last state change and the last command change) let the network get past "nothing changes", in the actor and in the WM? | **Yes, in both branches.** [M] |
| Hypothesis | (from the probes) Without history the targets are not learnable from one frame + one state; with one step of history they are, and they generalise. Chunk probe: every no-history probe ≈ stand-still or worse; s(t) + Δa → −33%. D2: the last state change makes Δstate predictable (0.42× f = 0) | **Supported.** Without history, 5 of 5 runs are at stand-still at their best check; with history 0.556×. [M] |
| Prediction | Actor clearly below stand-still, about the probe's level (0.68× stand-still on its val pairs), **mostly through Δa** (Δa alone was the strongest single probe input, −25%). WM state below copy_state for the first time | **Level: better than predicted** (0.556×). **WM: confirmed** (159 / 160 checks below copy). **Mechanism: wrong.** The actor relies on **Δs**, not Δa (zeroing Δs → 0.916×, zeroing Δa → 0.611×). The chunk probe never tested Δs as an actor input, so it could not have shown this. [M] |
| Surprise | The actor stays at stand-still even with history (the network can't use what a linear probe can) | **Not observed.** [M] |
| Change | h(t) to both branches, appended last; everything else as 1a (`--state-skip`, trimmed, chunk 16, `--val-every 1000`) | **Holds,** except that the three Dense kernels with 15 more input rows start differently (Glorot fan-in); every other weight starts as in 1a. [M: from the code] |

### Results

Trimmed val (17,692 pairs), `--val-every 1000`, best weights chosen by the actor loss. History: 3 seeds (`star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-val1000-seed{0,1,2}`, ≈ 50 min each). Without history: the step-1 runs, seed 0 each (1a `skip-val500`, 1b `sl2` / `sl3`, 1c `mix1` / `mix3`). [M]

| | without history (5 runs) | **with history** (3 seeds) |
|---|---|---|
| **best val ÷ stand-still** | 0.999–1.002 | **0.556** [0.548, 0.566] |
| best check | 1 (batch 500 / 1,000), every run | 7–8 of 53 (1.5–1.7 epochs) |
| step 1: mm / ° | 0.39 / 0.089 (= stand-still) | **0.112 / 0.032** |
| step 8: mm / ° | 2.72 / 0.54 | **1.49 / 0.40** |
| step 16: mm / ° | 4.86 / 0.99 | **3.05 / 0.79** |
| WM state ÷ copy, checks below copy | 1.000–1.008, **0 / 281** | 0.75–0.80, **159 / 160** |

The no-history arm is five different variants with one seed each, not three seeds of one configuration. But all five are at stand-still at their best check, so the gap of 0.44× stand-still is far beyond any seed spread. [M]

### Which half of h(t) does the actor use? (`look_history_ablation`)

Best weights of the 3 history seeds, nothing retrained; Huber ÷ the stand-still value of the same step; mean of 3 seeds (all three seeds within ±0.01). [M]

| val history input | total | step 1 | step 16 | mm (mean) | ° (mean) |
|---|---|---|---|---|---|
| full | **0.557** | 0.258 | 0.670 | 1.57 | 0.42 |
| Δs = 0 | 0.916 | 0.930 | 0.911 | 2.62 | 0.53 |
| Δa = 0 | 0.611 | 0.284 | 0.727 | 1.67 | 0.44 |
| both = 0 | 1.019 | 1.015 | 1.020 | 2.83 | 0.58 |
| *stand-still* | *1* | *1* | *1* | *2.76* | *0.56* |

- **Δs carries most of it:** without it the gain drops from 0.44 to 0.08. Without Δa it drops only to 0.39. [M]
- **Step 1 is almost entirely Δs** (0.26 → 0.93). The current joint velocity tells where the commanded pose goes next. [M; the reason is H]
- **Both zeroed = stand-still exactly.** The image + s(t) path adds nothing the actor can use on val. [M] This was the reason for experiment B (11-23).
- Caveat: zeroing is not removing. Δs = 0 also means "the robot stands still", which the model has seen in training. So a drop measures how much the model *relies* on the input, an upper bound on what it gets from it.

### World model with history

- **State, KUKA arm:** 0.14 / 0.18 / 0.19× copy (seeds 0 / 1 / 2), while constant velocity is 0.107×. The WM now uses the history, but it is still 1.3–1.8× worse than the plain rule "repeat the last change". [M]
- **State, endo360:** 0.79–0.84× copy, the first time below copy. endo360 is 82–94% of the state error (11-17), so it drives the overall 0.75–0.80. **[H]:** endo360 moves in runs of single ticks with gap 1 most often (11-17, check 2), so its last change partly predicts the next one.
- **Image:** 0.0032–0.0035, still ≈ 5.5× worse than copy_frame (0.00059). [M]
- These WM values are at the *actor's* best check (MONITOR), not at the WM's own best.

### What it means

- **1a–1c were not failing on the architecture, but on missing information.** With one frame and one state, neither branch could know the current velocity. With h(t) both branches use it, from the first checks on. [M for the curves; H for the general reading]
- **The actor's information is almost all in s(t) + Δs(t).** Neither the image nor Δa adds much on val. This is the E2 pattern again (10-21), now with relative chunks: the scene is not used. [M]
- **The actor learns more than the rule.** Constant velocity on the commands is *worse* than stand-still (1.185×), while the model reaches 0.556×. It uses Δs as an input, not as an extrapolation. [M]
- **The memorisation is unchanged.** Train goes on to 0.22× stand-still while val climbs back to 0.96×. Is it the image path that memorises? → experiment B. [H, tested 11-23]

### Next steps

- [x] Ablation of the two history halves (`look_history_ablation`, `5e58cba`).
- [ ] Experiment B: state-only actor + history (no image, no WM). Does the image add anything? (done 11-23)
- [ ] WM off with history, 3 seeds (done 11-23).
- [ ] KUKA WM vs constant velocity: why is the WM still worse than "repeat the last change", although it gets that change as an input?

---

## 2026-11-23

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

Reference ("history runs"): `star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-val1000-seed{0,1,2}` (11-20, `fda6107`): full model, chunk 16, trimmed, `--state-skip`, `--history`, `--val-every 1000`. Best val actor loss **0.556× stand-still**.

### Today in five lines

- **B (state-only actor + history): 0.501× stand-still** [0.5007, 0.5015] vs 0.556× [0.548, 0.566] for the full model: **−10%, the seed ranges don't overlap**, and B is better at every chunk step in mm and in degrees. [M]
- B barely memorises: train/val gap 0.05 at the end (full model: 0.73); best check after 26.7 epochs (full model: 1.6). [M]
- **WM off: 0.5564× vs 0.5564× with the WM on.** Same best check, same curves, same memorisation: the WM has no measurable effect on the actor. [M]
- Why: the WM losses are **≈ 0.1% of the total loss** (image 0.00023, state 0.00015, actor ≈ 0.46). In this setup "WM on" was effectively "WM off". [M for the losses; H that the encoder gradients are just as small]
- Both results **replicate E2 and E6 (10-21/22) in the new setup** (relative chunks, history, trimmed). The 10 % gap comes from the image path, not the WM. Information or capacity is still open.

### Code (two commits)

**Commit 1 (`c759cec`): refactor, no number changed**

| What was modified | Why | What it does |
|---|---|---|
| `prepare_stats`, `check_schedule`, `checks`, `DELTA_FLOOR_C`, `CHUNK_FLOOR_C` moved from `scripts/train.py` to `models/run_config.py` (section E) | B must use exactly the same statistics and `--val-every` schedule as train.py, without a copy | One source for the run statistics (keep ranges, quaternion reference, norm stats, Δ / chunk / history scales) and for the schedule. Checked: `check_eval_unchanged compare pre-refactor` UNCHANGED; smoke `norm_stats.json` byte-identical to an older smoke run |

**Commit 2 (`e6ee6b5`): state-only actor for B**

| What was modified | Why | What it does |
|---|---|---|
| `build_state_only_actor(..., action_chunk, history_dim)` | The history runs' actor, minus the image and the WM | concat(s(t), h(t)) → Dense(256, relu) → Dense(16·7) → Reshape((16, 7)), the same order and names as `swm.py`. **34,928 parameters** (full model: 71,989,115). Defaults = the old E2 graph (4,103 parameters; old E2 weights reload with difference 0.0) |
| `train_state_only.py`: `--chunk`, `--history`, `--keep-ranges`, `--val-every` | Same setup as train.py | Same statistics, pairs, targets, reference lines, exact per-pair Huber and final chunk metrics as train.py; frames never loaded |
| `AliasLogs` (new mode only) | A one-output Keras model logs `loss` / `huber`, without the `action_output_` prefix | Also logs `(val_)action_output_loss` / `_huber`, so the W&B panels are the same as train.py's. Old E2 columns unchanged |

Checks for B (GPU) [M]:
- `norm_stats.json` (including `history_scale` and `action_chunk`) is **byte-identical** to the history run's.
- The reference lines are bit-identical: stand-still 0.7795, train-mean 0.7785, constant velocity 0.9239.
- Pairs 146,609 / 17,692, Δa fallbacks 305 / 45.
- On CPU, stand-still and train-mean differ by 1 float32 ULP (6·10⁻⁸): the device changes the summation order of Keras' Huber. Reference lines must be compared on the same device.

`check_orientation_error` is skipped for chunk runs (not chunk-aware yet). So there is no episode bootstrap or paired test for today's comparisons yet: 3 seeds per arm, and the ranges do not overlap.

### B: my five lines and outcomes

| | | Outcome |
|---|---|---|
| Question | Does the image add anything to the actor once it has the history? | **No, it costs ≈ 10%.** [M] |
| Hypothesis | (from the history ablation) the image adds no usable information yet; in the full model it mostly adds memorisation capacity | **Supported, and stronger than expected:** without the image the actor is better, and the memorisation is almost gone. [M] Whether the cause is information or capacity is still open. |
| Prediction | ≈ the same level (≈ 0.556× stand-still), memorises later or less | **Level: wrong** (0.501×). **Memorisation: confirmed**, much later and much less. [M] |
| Surprise | Clearly worse (the image adds information, e.g. the task phase), or clearly better (the image hurts) | **"Clearly better" branch.** [M] |
| Change | No image, no WM; the actor head on s(t) + h(t) only; everything else as in the history runs | **Holds:** same statistics, pairs and reference lines (checked bitwise). [M] |

### B and WM off: results

3 seeds each, trimmed val (17,692 pairs), `--val-every 1000`; mean [min, max]. WM off = the history runs with `--w-next-state 0 --w-next-image 0` (`e6ee6b5`, only these two config keys differ). [M]

| | full, WM on | full, WM off | **B: state-only** |
|---|---|---|---|
| parameters | 72.0 M | 72.0 M | 34,928 |
| **best val ÷ stand-still** | 0.5564 [0.548, 0.566] | 0.5564 [0.550, 0.561] | **0.5011** [0.5007, 0.5015] |
| best val ÷ constant velocity | 0.470 | 0.470 | 0.423 |
| best check (epochs) | 7.3 (1.6) | 7.3 (1.6) | 122 (26.7) |
| train ÷ stand-still at the best check | 0.518 | 0.518 | 0.464 |
| train / val ÷ stand-still at the end | 0.218 / 0.960 | 0.214 / 0.952 | 0.460 / 0.505 |
| training time | ≈ 50 min | ≈ 48 min | ≈ 5 min |

Per chunk step (best weights):

| step | full WM on: mm / ° | full WM off: mm / ° | B: mm / ° | stand-still: mm / ° |
|---|---|---|---|---|
| 1 | 0.112 / 0.0323 | 0.113 / 0.0323 | **0.092 / 0.0171** | 0.390 / 0.089 |
| 8 | 1.490 / 0.396 | 1.491 / 0.397 | **1.394 / 0.366** | 2.711 / 0.539 |
| 16 | 3.052 / 0.793 | 3.045 / 0.793 | **2.924 / 0.741** | 4.837 / 0.982 |

Train vs val over training (seed means, ÷ stand-still):

| epochs seen | full, WM on: val / train | B: val / train |
|---|---|---|
| 0.44 | 0.611 / 0.608 | 0.589 / 0.589 |
| 1.53 | **0.561** / 0.522 | 0.541 / 0.526 |
| 4.58 | 0.745 / 0.386 | 0.519 / 0.496 |
| 10.0 | 0.949 / 0.244 | 0.508 / 0.484 |

- **B is ahead from the 2nd check on:** better at the same number of batches, not only because it trains longer. [M]
- **The largest gain is step-1 rotation (−47%).** Near t the action is mostly forward kinematics of s(t) plus the last command change. The image path adds noise there. [M; the reason is H]
- **At its best check the full model hasn't even fitted train as well as B** (0.518 vs 0.464). Val turns up before the full model has learned what s(t) + h(t) already give. This looks like a shortcut (memorising episodes by their look), not like late overfitting of a converged model. [H]
- **WM on = WM off at every check:** check 1 agrees to 4 decimals in the seed mean, and the per-seed curves differ only in the 3rd–4th decimal. So the WM gradient does reach the encoder (no `stop_gradient`, `swm.py` C), but its effect is negligible. [M]

### Why the WM does nothing: the loss magnitudes

| loss term (val, at the best check) | value × weight | share of the total |
|---|---|---|
| actor Huber | ≈ 0.46 × 1.0 | ≈ 99.9% |
| next image MSE | ≈ 0.0023 × 0.1 | ≈ 0.05% |
| next state MSE | ≈ 0.00015 × 1.0 | ≈ 0.03% |

- The weights 1.0 / 1.0 / 0.1 come from the Open-X reference. Here the loss *magnitudes* differ by three orders, so the weights don't balance anything. [M]
- What the WM learns: image 0.011 → 0.0023, still ≈ 4× worse than copy_frame (0.00059). State 0.00014–0.00016 ≈ copy_state (0.000156). [M]
- With the WM off, its heads stay at their start values: image 0.102; state exactly copy_state, since the state skip is zero-initialised. [M]
- Loss share ≠ gradient share on the encoder: the gradient also depends on how steep each loss is. "The WM gradient on the encoder is negligible" is still **[H]** (consistent with the identical curves, not measured).

### What it means

- **Replication.** E2 (10-21: state-only better, train/val gap ×7 vs ×2) and E6 (10-22: WM off = WM on) hold in the new setup too. That setup has relative chunks, history and trimming, plus a check every 1,000 batches. [M]
- **E2's explanation no longer covers it.** In October: "the target is an absolute pose ≈ FK(angles), so the image isn't needed". The relative chunks were meant to force the actor to use the scene (10-21, next steps). With relative chunks + history, **the image still adds no usable information**; it costs ≈ 10% and drives the memorisation. [M]
- **Three explanations for B's lead:**
  1. Information: the image enables a shortcut, memorising episodes by their look. [H]
  2. The WM shapes the encoder against the actor: **ruled out** by WM off. [M]
  3. Capacity and optimisation: 72 M vs 35 k parameters with the same Adam 3e-4. [H]
- **For the thesis.** The product is encoder + actor, and right now the encoder makes it worse than no encoder. The premise "the WM as an auxiliary task shapes the encoder" **has not been tested yet**: at these loss scales the WM barely acts. E6 = E1 was not "the WM doesn't help", but "the WM wasn't really on". [M for the scales; the conclusion follows from them]

### Corrections

- 10-22, E6: "expected, because the image isn't needed (E2), so a loss that shapes the image encoder can't help". This is incomplete. A WM loss ≈ 0.1% of the total can't shape anything, whatever the task. [M]
- 10-22, E7 motivation: "copy is almost perfect, so the WM had nothing to learn" was half of it. The other half is that the absolute loss is tiny next to the actor loss, so even a WM that learns has almost no weight. [M]

### Next steps

- [x] B: state-only + history, 3 seeds.
- [x] WM off with history, 3 seeds.
- [ ] Gradient norms on the encoder: ‖∇L_actor‖ vs ‖∇L_image‖ vs ‖∇L_state‖, on the saved best weights, about 20 val batches (`look_*`). This turns the [H] above into [M].
- [ ] History model with a zero / constant image: the same 72 M capacity without image information. Separates explanation 1 from 3.
- [ ] A WM that actually acts: balance the WM losses to the actor (e.g. normalise by copy_frame / copy_state, or larger weights). Does it shrink the 0.73 memorisation gap? Design options to be written up before any code.
- [ ] Step (1), paused: `check_orientation_error` for chunk runs, so that `compare_runs` gives the episode bootstrap CI and the paired test for B vs history.
- [ ] Ask Michael: is "state-only + history = 0.50× stand-still" the bar the encoder must beat from now on?

---

## 2026-11-24

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

### Today in five lines

- **The image term's push on the encoder oscillates with the weights:** on a FIXED set of batches, ‖g_image‖ swings 43× within 100 steps (CV 0.69, period ≈ 4–5 steps). It does the same with the WM weights frozen, so it is **intrinsic**, not caused by the controller. [M]
- So the first version of check e (one frozen weight state, 20 batches) measured one point of an oscillating quantity: image push 0.10 / state 0.17, against ≈ 0.3 in the controller's own windows. [M]
- Ruled out as causes (tests 1–2): the code path (identical norms), TF32 (0.1 %), the checkpoint (the val image loss matches history.csv), the training batches and staleness. [M]
- **New check e = a replay window** from the best checkpoint (weights + Adam state), 100 steps with the controller active. With N = 10: image 0.237, state 0.210 → **PASS** (band 0.2–0.45). [M]
- The period ≈ 5 is a factor of N = 10, so the controller may sample one phase (+18 %, ≈ 1 SE: suspected, not established). Screening will use N = 7; an N = 7 controller run tests it.

### Background (11-23, not yet in the diary)

**Encoder gradient shares** (`look_encoder_gradients`, 3 WM-on history seeds, 20 val + 20 train batches, Σ over the batches; mean [min, max]). [M]

| | untrained, val | best, val | best, train |
|---|---|---|---|
| 1.0·‖g_state‖ / ‖g_a‖ | 0 (state_change zero-initialised) | 0.0017 [0.0005, 0.0031] | 0.0013 |
| 0.1·‖g_image‖ / ‖g_a‖ | 0.00006 | 0.0036 [0.0018, 0.0070] | 0.0023 |
| ‖g − g_a‖ / ‖g_a‖ (the WM's bend of the update) | 0.00006 | 0.0051 | 0.0025 |
| cos(g_a, g_state) | undefined | +0.32 | **+0.80** [0.67, 0.92] |
| cos(g_a, g_image) | +0.25 | +0.16 | −0.04 [−0.65, +0.44] |

- The WM changes the encoder's update by ≤ 0.5 % (0.006 % at the start): **"WM on" was effectively "WM off"** (11-23, WM off = WM on). [M]
- The state push points with the actor; the image push has no consistent direction. [M]
- The image share drifts ≈ 50× between the start and the best check, so no fixed weight can balance it. [M]

### Experiment (c): my five lines (written before any screening run)

| | |
|---|---|
| Question | Does a world model whose push on the shared encoder is held at a chosen share (ρ) of the actor's push make the actor better and memorise less? |
| Hypothesis | The WM had no effect only because it was too weak (≤ 0.5 % of the push). The KUKA state task uses the same information as the actor (cos +0.80), so a stronger state push should steer the encoder towards motion features and slow memorisation. The image's effect is uncertain |
| Prediction | ρ = 0.3 brings the actor below 0.548× stand-still and moves the best check later; state-only helps more than image-only; ρ = 1.0 starts to hurt |
| Surprise | No ρ changes the actor, or the image-only run helps the most |
| Change | WM losses ÷ train copy references (state = KUKA only); WM weights adapted every N steps to hold each term's push at ρ; the rest as in the history runs |

Success criteria (D2): best val ÷ stand-still **< 0.548** (outside both history ranges), ideally ≤ 0.501 (state-only); a later best check and a smaller train/val gap. Screening: ρ = 0.1 / 0.3 / 1.0 (both terms), ρ = 0.3 image only, ρ = 0.3 state only; seed 0, `--epochs 40`.

### Code so far

| Commit | What | Checks |
|---|---|---|
| `21454b0` | `--wm-balance` flags; train copy references in `norm_stats.json` (copy_frame 6.12·10⁻⁴, KUKA copy_state 1.37·10⁻⁵) | existing norm-stats keys identical to the history run; check_eval_unchanged UNCHANGED |
| `687e0c1` | `models/balance.py`: the balancing `train_step` (closed form w_k = ρ·EMA‖g_a‖ / EMA‖g_k‖, β 0.9, cap 10⁴); the controller is still blocked by a guard | level 1 bitwise (0.0); level 2a step-0 gradient 1.0·10⁻⁷; smoke runs; UNCHANGED |

**Level 2b of the equivalence check had a wrong bound.** 20 steps through the split path vs the plain model differ by max |Δw| 1.2·10⁻³, but **a control (the plain model with its loss × (1 + 2⁻²³), ≈ 1 ulp per gradient) differs by 1.1·10⁻³**. Adam turns any rounding change into differences of up to ≈ lr, so no fixed bound like 10⁻⁶ can be met. New criterion: ≤ 2× the control, plus the step-0 gradient comparison (≤ 10⁻⁵). [M]

**Level 1 now allows 1 ulp in the logged loss.** In the rerun the weights were again bit-identical after 20 steps (0.0), but the logged loss differed by 1 float32 ulp (5.96·10⁻⁸) at 2 of 20 steps, while plain vs plain was identical. The loss *value* is a separate forward-pass sum whose order can vary between graph builds, and it doesn't feed the gradient (backprop starts from ∂L/∂L = 1). So the weights are the strict test, and the logged losses must agree within 1 ulp. Rerun: level 1 0.0 / ≤ 1 ulp, 2a 1.0·10⁻⁷, 2b 1.14× the control → **pass**. [M]

**Two design corrections before coding:**
- **(5a)** A term without a measurement keeps its raw history-run weight. Normalised 1.0 would be raw ≈ 73,000 for the state, pushing up to ~400× the actor and inflating Adam's second moment.
- **Every step is measured while a term is uninitialised.** The state's gradient is exactly 0 at step 0, so the state initialises at step 1.

### Why check e failed, and the oscillation

Controller run: `smoke-wm-balance-controller-rho03` (20 episodes, ρ = 0.3, N = 10, ≈ 2,000 steps); its best check is 2 (step 500). [M]

| Test | Question | Result |
|---|---|---|
| 0 | Is the controller consistent with itself? | Windows of 20 measurements: image 0.19–0.36, state 0.21–0.32 → yes; check e's 0.10 / 0.17 lies outside that noise |
| 1a | Is the checkpoint the one the controller trained? | Val image loss 0.0319 vs 0.0321 in history.csv → yes |
| 1b | Code path, TF32? | Both paths give identical norms on one batch; TF32 changes them by 0.1 % → neither |
| 1b′ | Which norm differs? | At the checkpoint, ‖g_a‖ matches the training-time distribution (0.94×), but **‖g_image‖ is 2.4× smaller** (median 21 vs 51) |
| 2a | Graph (`tf.cond` in `train_step`) vs eager? | ≤ 0.5 % per batch → no |
| 2b | The real training batches (stream rebuilt, batches 500–519)? | ‖g_image‖ 22.4 = check e's 21.5 → no. Alignment: batch 500 reproduces the trace (31.33 vs 31.41) |
| 2c | Staleness (batches just trained on vs seen an epoch ago)? | 23.1 vs 22.4 vs 21.5 random → no |
| **3** | **Do the norms change with the weights?** | Resumed from θ₅₀₀ (Adam restored, 58 variables, iterations 500), 100 steps on the real stream; norms after each step on a fixed set of 10 batches → **yes** |

Test 3 in detail: 101 weight states, the fixed batch set, (a) WM weights frozen, (b) controller active. [M]

| | (a) frozen: range, max/min, CV | (b) controller: range, max/min, CV | autocorrelation < 0 at lag; first peak |
|---|---|---|---|
| ‖g_a‖ | 0.13–0.24, 1.8×, 0.12 | 0.13–0.24, 1.8×, 0.12 | 8; ~15–29 |
| **‖g_image‖** | **5.5–235, 43×, 0.69** | **6.0–226, 38×, 0.66** | **3; 4–5** |
| ‖g_state‖ | 0.57–1.66, 2.9×, 0.24 | 0.54–2.21, 4.1×, 0.33 | 4–7; — |
| time-mean push image / state | 0.226 / 0.143 | 0.235 / 0.210 | |

- **The oscillation is intrinsic:** it is the same size with the WM weights frozen. [M]
- **It is fast:** period ≈ 4–5 steps. β = 0.9 (≈ 100 steps ≈ 20 periods) is fine for the mean. [M]
- **The replay is faithful:** the replayed controller measurements match the original trace (step 500 exactly; later within a few %). [M]
- **EMA lag:** at θ₅₀₀, w_state was ≈ 1.6× below its target; the controller raised it 0.028 → 0.045 within 100 steps. [M]
- **Possible aliasing:** the steps the controller samples (step % 10 = 0) read ‖g_image‖ ≈ 18 % above the all-steps mean (65.9 vs 55.8; ≈ 1 SE). It would make the controller under-push the image. [H]
- **[H]:** a gradient norm swinging 40× within 5 steps under Adam suggests the decoder–encoder pair runs at the edge of stability. This is also a candidate cause of the image head staying ≈ 4× worse than copy_frame. Whether it happens without balancing is not measured yet: the history runs logged no trace.

### New check e (`check_wm_balance_push`, replay window)

- **How it works:** resume at the best checkpoint (weights, Adam and controller state, all verified), then 100 steps on the real training stream with the controller active (alignment verified against the trace), and eager norms on 10 fixed train batches before every step.
- **PASS statistic:** the ratio of time means, mean_t(w·‖g_k‖) / mean_t(‖g_a‖), in **0.2–0.45 (ρ × [0.67, 1.5], fixed before the data)**. The time mean of the per-step push is reported too.
- **The band's margin:** per-step CV 0.63 and decorrelation within ≈ 3 steps give ≈ 30 effective samples per window, so SE ≈ 12 % and 2 SE ≈ 25 %, plus EMA lag and aliasing.

| run | N | image: ratio of time means / time-mean push | state | verdict |
|---|---|---|---|---|
| smoke-wm-balance-controller-rho03 | 10 | 0.237 / 0.234 | 0.210 / 0.212 | **PASS** (near the lower edge) [M] |

### N = 7 vs N = 10: aliasing not confirmed

Controller run `smoke-wm-balance-controller-rho03-n7` (the same as the N = 10 run, `--wm-balance-every 7`), check e on its best checkpoint (step 500). [M]

| check e (ratio of time means / time-mean push) | N = 10 | N = 7 |
|---|---|---|
| image | 0.237 / 0.234 | 0.228 / 0.223 |
| state | 0.210 / 0.212 | **0.163** / 0.166 |
| w_state over the 100-step window | 0.028 → 0.044 (+56 %) | 0.058 → 0.081 (+41 %) |
| verdict | PASS | **FAIL** (state below 0.2) |

- **N = 7 does not move the push toward ρ:** image −4 % (within the ≈ 12 % SE), state −22 % (≈ 2 SE, lower). The +18 % phase effect at N = 10 (≈ 1 SE) was probably noise. [M]
- The two runs diverge from step 7 on (different measurement schedules): at step 500 their weights differ 3× (w_image 0.00075 vs 0.00232). One window per run cannot separate the schedule from the trajectory. [M]
- **The under-push in both runs is attributed to EMA lag while the weights climb [H].** Within the window w_state still rises 41–56 %; the EMA's time constant is N / (1 − β) = 70–100 steps. For N = 10, a drift of ≈ 0.5 %/step gives ≈ 40 % lag, i.e. ρ / 1.4 ≈ 0.21, the measured value; for N = 7 the fit is worse.
- **Expected smaller at full scale [H]:** these runs have 20 episodes (227 batches per epoch); a full run has 4,582, so each step changes the model ≈ 20× less.
- **Decision: screening with N = 10.** It passed check e, and it is the "every 10 steps" of my five lines.

### Pre-registration: check e on every screening run

- Each screening run gets check e (replay window, band 0.2–0.45 × ρ / 0.3) on its own best checkpoint.
- **A run outside the band is reported, but marked "controller not held", and does not count as evidence for or against ρ.**

### Next steps

- [x] Controller run with N = 7, then check e on it: FAIL (state 0.163); aliasing not confirmed; screening with N = 10.
- [ ] `pipeline.index_batches`, so check e can skip ≈ 100k batches by indices (7 s instead of ≈ 61 min per run); verify batch equality across epoch boundaries, the smoke run and check_eval_unchanged.
- [ ] Equivalence rerun with the new 2b criterion (≤ 2× the 1-ulp control).
- [ ] Remove the guard once check e passes, then check f (step time), then the 5 screening runs.
- [ ] Later: the image-gradient oscillation in a WM-on history-style run **without** balancing (a diagnostic trace flag).

## 2026-12-01

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

Runs (state-only actor, chunk 16, history, trimmed, `--val-every 1000`, seed 0, same val pairs: 17,692 in 51 episodes):
- **R0** = B (11-23), `star-il-stateonly-canonq-chunk16-trim-hist-val1000-seed0`: option-C offsets.
- **R1** = `...-abs-skip-seed0`: absolute z-scored chunk a_n(t+i); a_n(t−1) as an input; output = a_n(t−1) + zero-initialised change. Untrained = stand-still exactly (checked before training on all val pairs). Loss: Huber on a_n(t+i), z-units.
- **R2** = `...-abs-direct-seed0`: the same input and loss; a linear head outputs a_n(t+i) directly.

### Today in five lines

- **Absolute targets are worse than offsets: R1 0.662× stand-still vs R0 0.502× (+32 %)**, and R0 wins at every step, in mm (+4 %) and in degrees (+21 %). R0's three seeds span 0.5007–0.5015, so the gap is not seed noise (but R1 has one seed). [M]
- **The skip is needed: R2 is 1.55× stand-still**, worse than doing nothing on average and 5.1× at step 1. [M]
- **Nobody is a copycat.** R1 moves as much as R0 (position 0.88 vs 0.85 of the true move); the failure is the opposite, **too much motion at the first steps** (R1's rotation 1.29×, R2's 4.0× the true move at step 1). [M]
- **Why R1 loses: the z-unit loss ignores the first steps.** Steps 1–4 are 2.3 % of R1's loss (R0: 16.4 %); its step-16 loss is 216× its step-1 loss (R0: 5×). R1 ≈ R0 at step 16 (2.96 vs 2.92 mm), 4.7× worse at step 1. [M for the shares; H that this is the cause]
- **What it solves: the loss scale.** R1's actor loss ≈ 0.0018, against WM losses of 0.00015–0.00023 (11-23): ≈ 10× instead of ≈ 2,000–3,000×. [M, across runs]

### Results (`look_absolute_actor`, best weights, all predictors on the same val pairs)

| | × stand-still mean | step 1 | step 8 | step 16 | mm mean | deg mean | best check |
|---|---|---|---|---|---|---|---|
| **R0** offsets | **0.502** | **0.120** | **0.537** | **0.623** | **1.477** | **0.387** | 22.3 epochs |
| **R1** absolute, skip | 0.662 | 0.569 | 0.661 | 0.711 | 1.531 | 0.470 | 3.7 epochs |
| **R2** absolute, direct | 1.553 | 5.128 | 1.081 | 0.931 | 1.776 | 0.649 | 13.7 epochs |
| constant velocity | 1.185 | 0.968 | 1.183 | 1.418 | 2.452 | 0.761 | – |
| stand-still | 1 | 1 | 1 | 1 | 2.764 | 0.557 | – |

Per step in mm (position) [M]:

| step | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| R0 | 0.093 | 0.187 | 0.525 | 1.391 | 2.202 | 2.918 |
| R1 | 0.157 | 0.253 | 0.595 | 1.441 | 2.253 | 2.962 |
| R2 | 0.667 | 0.697 | 0.917 | 1.629 | 2.420 | 3.121 |
| stand-still | 0.390 | 0.757 | 1.456 | 2.711 | 3.819 | 4.837 |

- × stand-still = chunk Huber in option-C units ÷ stand-still's, on the same pairs (the diary's usual measure). The R1/R2 predictions are converted back to option-C offsets for it (`data.absolute_to_offsets`). mm and degrees do not depend on the loss units.
- Self-check: on the A100, R0 and R1 reproduce their saved `val_metrics.json` exactly and R2 within 1.5·10⁻⁵. On CPU they differ by up to 3.5·10⁻⁴ (R0) and 1.1·10⁻³ (R2) because of TF32 (training evaluates with TF32 matmuls). [M]

### Copycat check (`copycat/`: mean predicted move ÷ mean true move from a(t−1); 0 = stand-still, 1 = the true amount)

| | position mean | position step 1 | rotation mean | rotation step 1 | rotation step 16 |
|---|---|---|---|---|---|
| R0 | 0.85 | 0.98 | 0.67 | 0.99 | 0.65 |
| R1 | 0.88 | 1.02 | 0.88 | **1.29** | 0.84 |
| R2 | 0.94 | **1.97** | 1.15 | **4.02** | 0.99 |
| constant velocity | 1.19 | 1.00 | 1.34 | 1.00 | 1.42 |

- R1 starts at stand-still exactly and still learns to move as much as R0, so the zero-initialised skip does **not** trap it at stand-still. [M]
- The ratio ignores direction: it measures how much a predictor moves, not whether it moves the right way. So it is read next to × stand-still, not alone.
- R2's step-1 move (0.77 mm, 0.36°) is 2× / 4× the true one (0.39 mm, 0.09°), and its step-1 error (0.67 mm) is larger than the whole true step-1 move. [M]

### Two mechanisms

**(1) Without the skip, the network must rebuild a(t−1) itself (R2).** One step of motion is ≈ 1/1000 of the action spread (10-29), so any reconstruction error of a(t−1) becomes made-up motion, worst where the true move is smallest (step 1). [M for the numbers; H for the explanation]
- Supporting sign: R2 is the only run whose metrics move by 10⁻³ between TF32 and CPU, because its offsets are a difference of two nearly equal numbers. [M]
- R1 does not have this problem: a(t−1) passes through the skip exactly.

**(2) In z-units the loss weights the far steps and is plain MSE.** [M for the measurements; H that this causes the step-1 gap]
- Huber regime: in z-units only **0.01 %** of R1's errors exceed Huber's δ = 1 (RMS error 0.059), so the loss is effectively MSE. In option-C units **11.4 %** of R0's errors are in the linear part (RMS 1.9, max 170), so Huber's robustness to large errors is active there. [M]
- Step weights: an error's size in z-units grows with the step, and MSE squares it. Steps 1–4 are 2.3 % of R1's loss (R0: 16.4 %), steps 13–16 are 54.6 % (R0: 30.9 %), and its step-16/step-1 loss ratio is 216× (R0: 5×). Option C divides each step by its own typical move, so every step counts about equally. [M]
- This fits the step profile: R1 ≈ R0 at step 16, 4.7× worse at step 1.

### Training curves (val and train ÷ the run's own stand-still line)

| | best check | val ÷ ss at best | train/val gap at best | gap at the end |
|---|---|---|---|---|
| R0 | 102 (22.3 epochs) | 0.501 | 0.034 | 0.049 (check 148) |
| R1 | 17 (3.7 epochs) | 0.394 (z-units) | 0.046 | 0.097 (check 63) |
| R2 | 63 (13.7 epochs) | 0.429 (z-units) | 0.090 | 0.133 (check 109) |

- R1 reaches its best much earlier, and its gap doubles afterwards: **both absolute runs memorise more than R0.** The gaps are each in their own loss units, so only the trend is comparable. [M]
- Two candidate causes [H]: the absolute a(t−1) input, or the z-unit loss. (R0 already sees the absolute joint angles s(t).)
- R2 starts at 14× its stand-still line on train (a random absolute head) and needs ≈ 3 checks to reach stand-still. [M]

### Limits

- One seed each for R1 and R2.
- R1/R2's best check is chosen by their own z-unit loss, not by × stand-still; only the best weights are saved, so a better checkpoint in option-C units cannot be excluded.
- × stand-still is R0's own training loss and so favours R0; mm and degrees are neutral, and R0 wins there too (R1: +4 % / +21 %).

### Code

- `--absolute skip|direct` on `scripts/train_state_only.py` (`models/state_only.py`); conversions in `models/data.py`; `copycat_metrics` and `standstill_ratio` in `models/metrics.py`; z-unit reference lines in `models/references.py`; `scripts/analysis/look_absolute_actor.py` (R0/R1/R2 table + self-check).
- Checks: B smoke run byte-identical before/after on CPU (except `epoch_time_s`); check_eval_unchanged UNCHANGED; R1/R2 smoke runs; the untrained R1 equals stand-still exactly.
- Also today: the `--wm-balance` code (experiment (c), closed 11-26) and `look_encoder_gradients.py` were removed (`129aa08`); the entries above keep the record.

### Decisions

- **R2 dropped:** the skip is needed.
- **Next run: R1-C** = R1's architecture (a(t−1) input + skip, absolute output) trained with R0's loss: Huber on (â(t+i) − a(t−1)) / scale_i, the option-C offsets computed from the absolute output. The anchor cancels, so it is R0's loss with the a(t−1) input added. It isolates the input's effect (memorisation?), and if R1-C ≈ R0 it gives an absolute output at no cost.

### Next steps

- [x] R1-C, seed 0; same evaluation table (`look_absolute_actor`): see the addendum.
- [ ] Seeds 1–2 for R1-C and R1.
- [x] Short write-up for Michael: the R0/R1/R2 table, the two lessons, R1-C.

### Addendum: R1-C (`...-abs-skipoff-seed0`)

**R1-C** = R1's architecture (a_n(t−1) input + skip, zero-initialised head, absolute output), with the head in option-C units and ÷F before the skip (`--absolute skip-offset`), trained on R0's loss: Huber on (â(t+i) − a(t−1)) · F. a(t−1) cancels, so it is R0's loss and R0's head units with the a(t−1) input added. Checks: untrained = stand-still exactly; its untrained compiled loss = R0's stand-still line exactly (0.4957532 on the smoke split); the anchor cancels within 1.1·10⁻⁴ (float32 rounding, as in R0's own target). [M]

**In five lines**

- **R1-C = R0: 0.5006× stand-still**, against R0's seeds 0.5015 / 0.5012 / 0.5007; mm 1.478 (R0: 1.476–1.489), degrees 0.387 (R0: 0.386–0.387). **An absolute output costs nothing** with the skip and R0's loss. [M, one seed]
- **Same step profile as R0** (step 1: 0.117 vs 0.120; step 16: 0.621 vs 0.623) and the same copycat ratios (position 0.86 vs 0.85, rotation 0.70 vs 0.67). [M]
- **So R1's +32 % came entirely from the z-unit loss**, not from the absolute output or the a(t−1) input: R1 and R1-C differ only in the loss and the head's units. [M, by elimination]
- **R1's early memorisation came from the loss too:** R1-C's best check is at 19.6 epochs (R1: 3.7, R0: 22.3), gap at the best check 0.036 (R0: 0.034). A small trend remains: train ≈ 0.008 lower than R0 at every check, gap at check 136 0.057 vs 0.046. [M; H that a(t−1) adds a little memorisation, one seed]
- **R1-C does not fix the loss scale:** its loss is in R0's units (≈ 0.39), still ≈ 2,000–3,000× the WM losses. The units are a weighting: R1-C's loss = z-unit error × F per step and dim, i.e. "absolute target + per-step-weighted loss" = R0's loss. The WM scale must be handled by the loss weights, not by the action units. [M for the values; the rest is algebra]

| (all on the same 17,692 val pairs) | × stand-still | step 1 | step 16 | mm mean | deg mean | best check | gap at best |
|---|---|---|---|---|---|---|---|
| R0 offsets (seeds 0 / 1 / 2) | 0.5015 / 0.5012 / 0.5007 | 0.120 | 0.623 | 1.477 / 1.489 / 1.476 | 0.387 / 0.387 / 0.386 | 22.3 epochs | 0.034 |
| R1 absolute, skip, z-unit loss | 0.6623 | 0.569 | 0.711 | 1.531 | 0.470 | 3.7 epochs | 0.046 (z) |
| R2 absolute, direct, z-unit loss | 1.5529 | 5.128 | 0.931 | 1.776 | 0.649 | 13.7 epochs | 0.090 (z) |
| **R1-C** absolute, skip, R0's loss | **0.5006** | **0.117** | **0.621** | **1.478** | **0.387** | 19.6 epochs | 0.036 |

**Huber regime (the reason R1 and R1-C differ):** in z-units 0.01 % of R1's errors exceed Huber's δ = 1 (RMS 0.059): the loss is MSE, and steps 1–4 are 2.3 % of it. In option-C units 11.4 % of the errors are in Huber's linear part (RMS 1.9, max 170): Huber's robustness is active, and steps 1–4 are 16.4 % of the loss. [M]

**Limits:** one seed for R1-C (the R1-C − R0 difference, −0.0009, is the size of R0's seed spread, 0.0008: "equal", not "better"); the memorisation trend needs seeds 1–2; R1/R2's best check was chosen in z-units (R1-C's in R0's units, like R0).

**Decisions (evening):** experiment 3 = R1-C + L1 (`--loss l1`); experiment 4 = the rotation (4a per-dimension chunk scale, 4b 6D rotation), plan first.

- [ ] Seeds 1–2 for R1-C and R1.
- [x] Experiment 3: R1-C + L1, seed 0: see the addendum below.
- [ ] Experiment 4: plan (4a, 4b).

### Addendum: experiment 3, R1-C + L1 (`...-abs-skipoff-l1-seed0`)

**R1-C + L1** = R1-C with L1 instead of Huber (`--loss l1`, default `huber`): mean |(â(t+i) − a(t−1)) · F − offset_C|, the same target, head and units as R1-C. The reference lines are recomputed in L1 units (`loss=` in `models/references.py`). Checks: untrained = stand-still exactly; its untrained compiled loss = the L1 stand-still line exactly (0.7374309 on the smoke split); B smoke and R1-C smoke byte-identical; check_eval_unchanged UNCHANGED. Run: 185 checks, best check 139 (30.3 epochs), 7.0 min. [M]

**In five lines**

- **L1 is the best actor so far, by a small margin:** mm 1.453 vs R1-C 1.478 and R0 1.476–1.489 (−1.6 %), degrees 0.384 vs 0.387 (−0.8 %), and on Huber × stand-still too, R1-C's own training loss (0.4989 vs 0.5006; R0's seeds 0.5007–0.5015). [M, one seed]
- **The gain is largest at step 1:** 0.086 mm vs 0.096 (R1-C) and 0.093 (R0), −11 %; it shrinks with the step (step 16: 2.872 vs 2.907 mm, −1.2 %). [M]
- **It is more than val-set noise in position, borderline in rotation** (paired bootstrap over the 51 val episodes, table below). The gain in mm (0.024) is 1.8× the spread of R0's three seeds (0.013): likely real, not yet shown across seeds. [M]
- **L1 moves less but errs less:** copycat position 0.84 vs 0.86 (R1-C), rotation 0.66 vs 0.70. Consistent with L1 predicting the median move and Huber, mostly quadratic, the mean, which the rare large moves pull outward (11.4 % of the option-C errors are in Huber's linear part). [M for the ratios; H for the mechanism]
- **L1 memorises less:** best check later (30.3 epochs vs 19.6 and 22.3) and a smaller train/val gap (0.032 at the best check, 0.037 at the end; R1-C 0.036 / 0.057). Its val loss was still falling slowly at the end. [M, each gap in its own loss units]

| (all on the same 17,692 val pairs) | × stand-still (Huber) | step 1 | step 16 | L1, option-C | mm mean | mm step 1 | deg mean | best check |
|---|---|---|---|---|---|---|---|---|
| R0 offsets (seeds 0 / 1 / 2) | 0.5015 / 0.5012 / 0.5007 | 0.120 | 0.623 | 0.611 | 1.477 / 1.489 / 1.476 | 0.093 | 0.387 / 0.387 / 0.386 | 22.3 epochs |
| R1-C (Huber) | 0.5006 | 0.117 | 0.621 | 0.614 | 1.478 | 0.096 | 0.387 | 19.6 epochs |
| **R1-C + L1** | **0.4989** | **0.115** | **0.619** | **0.601** | **1.453** | **0.086** | **0.384** | 30.3 epochs |
| stand-still | 1 | 1 | 1 | 1.053 | 2.764 | 0.390 | 0.557 | – |

- **L1, option-C** = mean |predicted − true offset| in option-C units (1 ≈ one typical move at that step), over all pairs, steps and dims. Stand-still's value (1.053) is the mean size of the true move. L1 ÷ stand-still: R0 0.580, R1-C 0.583, L1 0.571 (the "val ÷ ss" of the L1 run's curves). [M]
- The two ÷ stand-still ratios (Huber 0.50, L1 0.57) measure the same predictions with different rulers: Huber shrinks small errors (½e²), so stand-still, whose errors are mostly large, looks worse under Huber. Compare runs within a column, never across. mm and degrees favour neither loss.
- `look_absolute_actor` on GPU, `--out outputs/analysis/absolute_actor_l1`: all three runs reproduce their `val_metrics.json` exactly. [M]

**Paired bootstrap over the 51 val episodes** (per-episode mean error, 10,000 resamples of episodes, the same resample for both runs; covers val sampling, not training seeds) [M]:

| difference | mm | 95 % CI | episodes better | deg | 95 % CI |
|---|---|---|---|---|---|
| **L1 − R1-C** | **−0.024 (−1.6 %)** | [−0.036, −0.013] | 71 % | −0.003 (−0.8 %) | [−0.006, −0.0001] |
| L1 − R0 | −0.024 (−1.6 %) | [−0.035, −0.012] | 69 % | −0.003 (−0.7 %) | [−0.006, +0.0003] |
| R1-C − R0 (control) | +0.001 (+0.1 %) | [−0.012, +0.015] | 51 % | +0.000 | [−0.004, +0.004] |

- The control row behaves as expected: two runs that should be equal give a CI around 0 and 51 % of episodes.

**What it adds to the loss story:** z-unit Huber (= MSE, R1) < option-C Huber (R0, R1-C) < option-C L1. On these heavy-tailed targets, **the less the loss behaves like MSE, the better**; L1 is Huber with δ → 0. [M for the order; H for the reading]

**Limits:** one seed (the bootstrap does not cover seed noise); L1's best check is chosen by its L1 val loss, while the comparison also uses Huber, mm and degrees (conservative for L1); the smaller gap may also come from the later best check, not only from the loss.

- [ ] Seeds 1–2 for R1-C + L1 (then `scripts/compare_runs.py` over R0, R1-C, R1-C + L1).
- [ ] Decide whether the actor of the full model (with the WM) moves to L1.

### Addendum: Phase 2, the R1-C + L1 head in the image model (`...-skip-hist-wmoff-abs-skipoff-l1-val1000-seed0`)

**Question:** with the best state-only head (R1-C + L1), does the image now help? Run = the old image + state + history run with the WM off (`--w-next-state 0 --w-next-image 0`, as `...-skip-hist-wmoff-val1000-seed0..2`), plus `--absolute skip-offset --loss l1`: the only differences from the old WM-off runs are the head and the loss. a(t−1) enters the actor MLP and the skip (option A: the exact port, so the comparison with the state-only bar changes one thing, the image). Checks before the run: untrained actor = a_n(t−1) exactly; untrained compiled loss = the L1 stand-still line exactly (smoke split); defaults: check_eval_unchanged UNCHANGED, B smoke identical (commit `9940a33`). [M]

**In five lines**

- **The new head helps the image model:** 1.514 mm vs 1.563–1.579 (old head, WM off, 3 seeds; −3.4 % vs their mean, outside their range), degrees 0.403 vs 0.415–0.421, 0.545× vs 0.550–0.561× stand-still. [M, one seed]
- **But image + state is still worse than state only:** 1.514 vs 1.453 mm (+4.2 %), 0.403 vs 0.384° (+5 %), 0.545 vs 0.499× stand-still. **Decision rule → Phase 3** (augmentation → fewer image features → pretrained encoder). [M]
- **The gap is largest at step 1:** 0.252 vs 0.115× stand-still (0.104 vs 0.086 mm), where a(t−1) and Δa(t−1) almost give the answer; at step 16 0.657 vs 0.619. [M]
- **Memorisation, unchanged by the head:** best check 8 = 1.75 epochs (old head: 1.5–1.75; state-only: 30.3). Train L1 falls all the way (0.833 → 0.367 at the stop, check 54), val rises from 0.643 to 0.931 (above its check-1 value, 0.762). [M]
- **The image model moves less:** copycat position 0.80 vs 0.84 (state-only), rotation 0.56 vs 0.66. [M]

| (all on the same 17,692 val pairs) | × stand-still | step 1 | step 16 | mm mean | mm step 1 | mm step 16 | deg mean | best check |
|---|---|---|---|---|---|---|---|---|
| **state-only R1-C + L1** (the bar) | **0.4989** | **0.115** | **0.619** | **1.453** | **0.086** | **2.872** | **0.384** | 30.3 epochs |
| image R1-C + L1, WM off | 0.5449 | 0.252 | 0.657 | 1.514 | 0.104 | 2.959 | 0.403 | 1.75 epochs |
| image, old head, WM off (seeds 0 / 1 / 2) | 0.559 / 0.550 / 0.561 | 0.24–0.27 | 0.66–0.67 | 1.572 / 1.563 / 1.579 | 0.111–0.114 | 3.03–3.06 | 0.415–0.421 | 1.5–1.75 epochs |
| image, old head, WM on (seed 0) | 0.5550 | 0.257 | 0.669 | 1.579 | 0.113 | 3.051 | 0.417 | 1.53 epochs |

Curve (L1 units, stand-still line 1.053; one check = 1,000 batches, one epoch = 4,582 batches) [M]:

| check | 1 | 4 | **8 (best)** | 12 | 16 | 21 | 26 | 31 | 41 | 54 (stop) |
|---|---|---|---|---|---|---|---|---|---|---|
| train L1 | 0.833 | 0.673 | 0.622 | 0.594 | 0.577 | 0.539 | 0.500 | 0.471 | 0.416 | 0.367 |
| val L1 | 0.762 | 0.671 | **0.643** | 0.645 | 0.679 | 0.745 | 0.784 | 0.806 | 0.889 | 0.931 |

**Reading:** the head fixes what the actor optimises (the same gain direction as in state-only), not the overfitting. Same head, same loss: state-only does not memorise (gap 0.037 at the end), the image model does (gap 0.56), so the image input is what lets the network memorise the training episodes. [M for the gaps; H for the mechanism] The step-1 gap fits this: the image model uses a(t−1) and Δa(t−1) less well than state-only, as if image features that recognise the episode take over. [H]

**Limits:** one seed of the new run (the old head has three); the best check is chosen by the L1 val loss (option-C Huber at its best: check 12, 0.536× stand-still, so the choice of checkpoint matters little).

**Next (Phase 3 / M1):** `--augment` (commit `4819e3a`): random zoom 1–1/0.95, rotation ±5°, UMI colour jitter with hue 0.02, training frames t and t+1 with the same parameters, val untouched; `scripts/analysis/look_augmentation.py` (checks + PNGs). Pipeline cost 26 → 73 ms per batch (smoke: +31 % time per check).

- [x] Phase 3 run: this run + `--augment`, seed 0. Watch: the best check (later than 8?), the train/val gap, mm at step 1 (0.104 → toward 0.086?). See the addendum below.

### Addendum: Phase 3 / M1, augmentation (`...-skip-hist-wmoff-abs-skipoff-l1-aug-val1000-seed0`)

**Run** = the Phase 2 run + `--augment`, nothing else changed. Code = commit **`4819e3a`**: W&B and `config.json` record `75e418c+uncommitted`, but `75e418c` changed only `CLAUDE.md`. The five augmentation files were last modified at 14:54–15:01, the run started at 15:10:51, and they were committed unchanged in `4819e3a` (15:12:54). No tracked `.py` file has changed since then (`4819e3a..HEAD` = this diary only). 77 checks (early stop), best check 31, 108.9 min. [M]

**In five lines**

- **The image now ties state-only (+2 %, one seed):** 0.508× vs 0.499× stand-still (+1.9 %), 1.464 vs 1.453 mm (+0.8 %), 0.388 vs 0.384° (+1.0 %). It ties but does not beat the bar, so the image still adds nothing measurable. [M, one seed]
- **Augmentation beats no augmentation on every val metric:** 0.508× vs 0.545×, 1.464 vs 1.514 mm (−3.3 %), 0.388 vs 0.403° (−3.7 %). [M, one seed each]
- **Most of the memorisation is gone:** best check 31 = 6.8 epochs (no aug: 8 = 1.75 epochs). From check 12 on, val L1 stays within 0.609–0.631 (no aug: 0.643 → 0.931). Train/val gap at check 54 is 0.059 (no aug: 0.564). A slow drift remains: the gap is 0.090 at the stop (check 77). [M]
- **The gain is largest at step 1:** 0.134× vs 0.252× stand-still (state-only 0.115×). mm at step 1 is 0.092 vs 0.104 (state-only 0.086), two-thirds of the way to the bar. At step 16: 0.629× vs 0.657× (state-only 0.619×). This fits the 12-01 reading that the frames' episode-recognising features crowded out a(t−1) and Δa(t−1). [M for the numbers; H for the reading]
- **It moves more:** copycat position 0.82 vs 0.79 (no aug), rotation 0.61 vs 0.56 (state-only: 0.84 / 0.66). [M]

**Success signals (3 of 4)** [M]:

| signal | target | result | |
|---|---|---|---|
| 1. later best check | > check 8 | check 31 (6.8 epochs) | ✓ |
| 2. smaller train/val gap | < 0.564 (check 54) | 0.059 at check 54; 0.090 at the stop | ✓ |
| 3. mm at step 1 toward the bar | 0.104 → 0.086 | 0.092 | ✓ |
| 4. beat state-only (decision rule, Phase 2) | < 0.499×, < 1.453 mm | 0.508×, 1.464 mm | ✗ (tie) |

| (all on the same 17,692 val pairs) | × stand-still | step 1 | step 16 | mm mean | mm step 1 | mm step 16 | deg mean | best check |
|---|---|---|---|---|---|---|---|---|
| **state-only R1-C + L1** (the bar) | **0.4989** | **0.115** | **0.619** | **1.453** | **0.086** | **2.872** | **0.384** | 30.3 epochs |
| **image R1-C + L1, WM off, `--augment`** | **0.5083** | **0.134** | **0.629** | **1.464** | **0.092** | **2.874** | **0.388** | 6.8 epochs |
| image R1-C + L1, WM off (Phase 2) | 0.5449 | 0.252 | 0.657 | 1.514 | 0.104 | 2.959 | 0.403 | 1.75 epochs |

Curve (L1 units, stand-still line 1.053; one check = 1,000 batches) [M]:

| check | 1 | 4 | 8 | 12 | 21 | **31 (best)** | 41 | 54 | 61 | 77 (stop) |
|---|---|---|---|---|---|---|---|---|---|---|
| train L1 | 0.835 | 0.677 | 0.630 | 0.608 | 0.595 | 0.580 | 0.568 | 0.560 | 0.552 | 0.541 |
| val L1 | 0.767 | 0.673 | 0.640 | 0.625 | 0.616 | **0.609** | 0.613 | 0.618 | 0.621 | 0.631 |
| no aug, val L1 | 0.762 | 0.671 | **0.643** | 0.645 | 0.745 | 0.806 | 0.889 | 0.931 (stop) | – | – |

- Cost: 1.41 min per check vs 1.05 (+34 %, the pipeline's TF ops). With the later stop, the run took 2× as long in total (109 vs 57 min). [M]
- WM metrics = the copy lines exactly (`next_state_mse` = `next_state_mse_copy` = 1.56·10⁻⁴), as expected with both WM weights at 0: the heads are untrained and nothing leaks into the actor. [M]

**Limits:** one seed, and the tie with state-only (+1.9 %) is in the range where R0's seed spread and the paired bootstrap matter. The best check was chosen by L1 val. The option-C Huber val minimum is at check 50 (0.505×), close to the saved 0.508×, so the checkpoint choice matters little. The val drift after check 31 says some memorisation is left.

**Decision:** `--augment` is the baseline for every image-model run from now on.

**Next:** two runs from this baseline, one change each, plan first:
- [x] (a) M2: pooled encoder map as the actor's image input instead of the 50,176 flat features; WM branch unchanged; behind a flag, off by default. See 2026-12-02.
- [ ] (b) WM on: this run with `next_state 1.0, next_image 0.1` (the history-run weights).
- [ ] Seeds 1–2 for this baseline before a claim on "ties / beats state-only".

## 2026-12-02

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

### Phase 3 / M2: pooled image features for the actor (`...-skip-hist-wmoff-abs-skipoff-l1-aug-actavg-val1000-seed0`)

**Run** = the M1 baseline (`...-skip-hist-wmoff-abs-skipoff-l1-aug-val1000-seed0`: image + state + history, R1-C + L1, WM off, `--augment`) + `--actor-img avg`, nothing else changed. The actor reads the global average of the 14×14×256 `simple_cnn` map (256 features) instead of the 50,176 flat features. The WM branch keeps the flat map (unused here, WM off). Started 2026-12-02 09:09, GPU 2.

**Why:** after M1 the image ties state-only (0.508× vs 0.499× stand-still, one seed), but val still drifts upward after check 31 (gap 0.090 at the stop). The actor's first Dense has 12.8M weights on the image, one per (position, channel), against ≈ 7k on state + history: the capacity to recognise the training episodes by their appearance. [M for the sizes; H for the link to memorisation]

**My five lines** (written before the run)

| | |
|---|---|
| Question | Does giving the actor 256 pooled image features instead of 50,176 flat ones reduce memorisation and close the gap to state-only? |
| Hypothesis | The remaining memorisation comes from the actor's 12.8M position-indexed image weights. Pooled features can describe what is in the scene but can hardly identify the episode |
| Prediction | Later best check and smaller gap than the baseline (gap 0.090 at the stop); level ≤ 0.508×, possibly ≤ 0.499× (beats state-only) |
| Surprise | Worse, mainly at step 1: *where* things are in the frame matters and averaging throws it away (next: spatial softmax) |
| Change | The actor's image input = `GlobalAveragePooling2D` of the encoder map; encoder, WM branch, augmentation, head, loss and seed as in the baseline |

**Alternatives considered:** (A) global average pooling, 256 features, no weights (**chosen**: the extreme, one-variable version of the question); (B) spatial softmax, 512 keypoint coordinates, keeps *where* (the follow-up if A loses at step 1); (C) 1×1 conv to 32 channels + flatten, 6,272 features, still position-indexed; (D) small conv + GAP, two changes at once.

**Code** (`--actor-img {flat,avg}`, default `flat` = every earlier run; `run_actor_img` reads older configs as `flat`; `avg` needs `simple_cnn`): in `swm.py` section C, `Reshape((14, 14, 256), name="actor_map")` → `GlobalAveragePooling2D(name="actor_gap")`. Explicit names, so Keras's auto-names of the other layers do not shift.

**Checks before the run** [M]:
- `check_eval_unchanged compare pre-refactor` (flag off): UNCHANGED, 51 keys, 0 differences.
- Full-option smoke runs: flag off, and flag on with history, R1-C, L1 and `--augment`: both exit 0.
- Parameters −12,779,520 exactly (72.07M → 59.29M) = 50,176·256 − 256·256.
- Initial weights with the flag on vs off: identical in 14 of the 15 layers with weights (encoder, WM, decoder, chunk head); the actor's first Dense differs only in shape. M2 starts from the same encoder and WM as the baseline.
- Untrained actor = a_n(t−1) exactly (max |diff| 0).

**Success signals** (the four of M1, against the M1 baseline):

| signal | target |
|---|---|
| 1. later best check | > check 31 (6.8 epochs) |
| 2. smaller train/val gap | < 0.090 at the stop; < 0.029 at the best check |
| 3. mm at step 1 toward the bar | 0.092 → 0.086 |
| 4. beat state-only | < 0.499× stand-still, < 1.453 mm |

**Evaluation:** the M1 table (× stand-still, step 1, step 16, mm mean / step 1 / step 16, degrees, best check), the curve and the copycat ratios, against the M1 baseline and the state-only bar.

- [x] M2 run, seed 0: results. See the results below.
- [ ] (b) WM on from the M1 baseline: five lines, then the run. → moved to Phase C (roadmap below), from the M2 baseline.

### Results: Phase 3 / M2 (`...-skip-hist-wmoff-abs-skipoff-l1-aug-actavg-val1000-seed0`)

**Run:** code = commit **`e4d4d9f`** (`config.json`: `e4d4d9f`, no `+uncommitted`). No tracked `.py` file has changed since (`e4d4d9f..HEAD` = this diary only). Started 09:09:27, 192 checks (early stop), best check 146, 225.4 min. [M]

**In five lines**

- **The image actor reaches the state-only level (one seed):** 1.442 vs 1.453 mm (−0.8 %), 0.493× vs 0.499× stand-still (−1.2 %), 0.380 vs 0.384° (−1.2 %). All three are just below the bar, but **"better than state-only" is not yet established**: the margin is one seed, and the image model's seed spread is unknown. [M, one seed]
- **Much less memorisation:** best check 146 = 31.9 epochs (M1: 31 = 6.8 epochs), about as late as state-only (30.3). At matched checks the train/val gap is about half of M1's or less: 0.017 vs 0.029 (check 31), 0.025 vs 0.059 (check 54), 0.033 vs 0.090 (check 77, M1's stop). A slow drift remains: the gap is 0.045 at the stop (check 192). [M]
- **Pooling beats flat features on every val metric:** 0.493× vs 0.508×, 1.442 vs 1.464 mm, 0.380 vs 0.388° (M1). [M, one seed each]
- **Step 1 improves, so the predicted surprise did not happen:** 0.106× vs 0.134× stand-still (state-only 0.115×), 0.0860 mm (M1 0.092, state-only 0.086). Averaging away *where* things are does not hurt step 1, so spatial softmax (alternative B) is not needed as a follow-up. At step 16: 0.612× (M1 0.629×, state-only 0.619×). [M]
- **It moves like state-only:** copycat position 0.85 (M1 0.82, state-only 0.84), rotation 0.67 (M1 0.61, state-only 0.66). [M]

**Success signals (4 of 4, signal 2 with a remark)** [M]:

| signal | target | result | |
|---|---|---|---|
| 1. later best check | > check 31 (6.8 epochs) | check 146 (31.9 epochs) | ✓ |
| 2. smaller train/val gap | < 0.090 at the stop; < 0.029 at the best check | 0.045 at the stop; 0.035 at the best check (115 checks later than M1's best; at check 31 it is 0.017) | ✓ (see remark) |
| 3. mm at step 1 toward the bar | 0.092 → 0.086 | 0.0860 | ✓ |
| 4. beat state-only | < 0.499×, < 1.453 mm | 0.493×, 1.442 mm | ✓ (one seed, not established) |

Remark on signal 2: the gap grows with training, so the gap at the best check is not comparable when the best checks are 115 checks apart. At equal checks M2's gap is smaller throughout.

| (all on the same 17,692 val pairs) | × stand-still | step 1 | step 16 | mm mean | mm step 1 | mm step 16 | deg mean | best check |
|---|---|---|---|---|---|---|---|---|
| **state-only R1-C + L1** (the bar) | **0.4989** | **0.115** | **0.619** | **1.453** | **0.086** | **2.872** | **0.384** | 30.3 epochs |
| **image, `--augment`, `--actor-img avg` (M2)** | **0.4930** | **0.106** | **0.612** | **1.442** | **0.086** | **2.839** | **0.380** | 31.9 epochs |
| image, `--augment` (M1) | 0.5083 | 0.134 | 0.629 | 1.464 | 0.092 | 2.874 | 0.388 | 6.8 epochs |
| image, no augmentation (Phase 2) | 0.5449 | 0.252 | 0.657 | 1.514 | 0.104 | 2.959 | 0.403 | 1.75 epochs |

Curve (L1 units, stand-still line 1.053; one check = 1,000 batches) [M]:

| check | 1 | 4 | 8 | 12 | 21 | 31 | 54 | 77 | 97 | **146 (best)** | 192 (stop) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train L1 | 0.815 | 0.673 | 0.629 | 0.609 | 0.600 | 0.589 | 0.576 | 0.565 | 0.560 | 0.559 | 0.559 |
| val L1 | 0.750 | 0.669 | 0.638 | 0.624 | 0.614 | 0.607 | 0.601 | 0.598 | 0.597 | **0.595** | 0.604 |
| M1, val L1 | 0.767 | 0.673 | 0.640 | 0.625 | 0.616 | **0.609** | 0.618 | 0.631 (stop) | – | – | – |

- **Train frames are augmented, val frames are clean.** The train L1 in `history.csv` is measured on augmented frames t (and t+1), val on unaugmented ones. That is why the gap is negative at check 1 (−0.066). The gaps above are comparable between M1 and M2, since both use `--augment`, but not with the no-augmentation run (Phase 2), whose train frames are clean. [M for the setup; H for the size of the effect]
- Cost: 1.17 min per check vs 1.41 (M1), −17 %, plausibly the smaller first actor Dense (GPU not controlled). The later stop made the run 2.1× as long in total (225 vs 109 min). [M]
- WM metrics = the copy lines exactly (`next_state_mse` = `next_state_mse_copy` = 1.56·10⁻⁴), as expected with both WM weights at 0. [M]

**Reading:** the 12.8M position-indexed weights of the actor's first Dense were what let the image model memorise the training episodes. With pooling, the actor can still see *what* is in view but not the per-position "fingerprint" of an episode. [M for the effect of removing them; H for the mechanism] The image now adds no measurable harm and possibly a small gain over state + history.

**Limits:** one seed, and the −1.2 % margin over state-only is within what an unknown image-model seed spread could cover (R0's state-only spread is 0.0008 in Huber, the margin here is 0.0046; the image model's spread is likely larger). The best check was chosen by L1 val. The option-C Huber val minimum is at check 171 (0.3841 vs the saved 0.3843), so the checkpoint choice matters little. The drift after check 146 says some memorisation is left.

**Decisions (2026-12-02, after the meeting with Michael):**
- **M2 (`--augment` + `--actor-img avg`) is the new image baseline for Phase B.**
- Seeds 1–2 for M2: not now, but in Phase D, because the actor head will change in Phase A.
- No new image work until Phase B (B2: M2 pooling vs M3, a pretrained encoder).

**Roadmap (after the meeting with Michael):**
- **Phase A, data representation, on the state-only actor:** A1 6D orientation (actor target/output, separate position + orientation outputs, skip); A2 normalisation from the histograms (position, rotation; a common scale for the state); A3 bounded output (tanh × factor on the delta, before the skip); A4 separate input paths for position / orientation; plus timelines of positions and orientations.
- **Phase B, back to the full model (with augmentation):** B1 port the best representation, WM off; B2 the image fix that won (M2 or M3); B3 separate KUKA / endo360 state paths (+ a bounded output).
- **Phase C, the world model:** WM on vs off → loss balancing (fixed × factor, controller, latent FLARE-style WM).
- **Phase D, thesis:** seeds for the final configurations, encoder ablation, more datasets.

### Phase A1: 6D orientation on the state-only actor (plan, decided 2026-12-02)

**Concept:** the action's quaternion (`kuka_pose.ori`, 4 numbers) becomes the 6D representation (Zhou et al. 2019): the first two columns of the rotation matrix R. It is continuous and has no double cover (q and −q give the same R), and Gram–Schmidt (GS) maps any 6 numbers back to a valid R. The action becomes 9-D: `[x y z | r6]`.

**Decisions:**

| | decision | alternative not chosen |
|---|---|---|
| D1 where | **in the data layer** (flag, default off): one representation change, three places. The anchor a(t−1), the history's Δa and the chunk target all become 6D | conversion inside the model and the loss (quaternion ↔ 6D in TF, at every place that touches actions) |
| D2 skip | **additive in 6D**: r̂(t+i) = r6(t−1) + Δ̂, zero-initialised, untrained = stand-still exactly | multiplicative R(t−1)·ΔR̂: exact geometry, but a new loss and no anchor cancellation |
| D3 GS | **L1 on the raw 6D offsets; GS only for evaluation**. The loss stays linear in (â − a), so a(t−1) cancels as in R1-C | loss on GS(r̂): nonlinear, the anchor no longer cancels |
| D4 outputs | **two outputs, `action_pos` and `action_rot`, weights 1:1** (option C scales each group to ≈ 1) | one output, split only in the loss (no separate logs) |
| D5 comparison | **physical units**: mm, degrees, and × stand-still in mm and degrees per step, against the state-only bar (1.453 mm, 0.384°). Option-C Huber changes units with 6D, so it is not comparable with R1-C | × stand-still in option-C Huber (not comparable) |

**Steps** (one at a time, each explained before coding, smoke run after each):
- [x] 0. Timelines of position and orientation along val episodes (`look_pose_timelines.py`; val 409–411, R1-C L1's quaternion reference and keep ranges). The round-trip overlay moves to step 1, because it needs the conversion code. [M]
  - The orientation barely changes within an episode: at most 3.2°, 2.6° and 10.8° from the first kept frame. Two quaternion components carry the level (x ≈ −0.8…−0.9, y ≈ 0.4…0.6), while z and w stay near 0.
  - No sign switch within an episode. 409 and 411 are stored on the other side throughout (100 % of kept rows), and canonicalisation flips them as a whole.
  - Motion is concentrated in the approach and retreat. The middle (≈ frames 120–250) is almost static. In 409 the keep range cuts most of the retreat; in 411 it keeps part of it.
  - Rotation per frame is spiky: single frames up to 1–2°, with neighbours near 0. |Δp| alternates frame to frame (≈ 1.0 ↔ 1.5 mm in the approach). [M for the shape; H: teleoperation / recording rate jitter, not real motion; to check before reading per-step errors]
- [x] 1. `models/rotation.py` (quaternion ↔ R ↔ 6D, Gram–Schmidt, the angle via atan2; NumPy, float64) and `scripts/analysis/check_rotation.py` (exit 1 on failure). On 1,730 kept action rows (train episodes 0–4, file signs) [M]:
  - GS(6D(R)) = R to 1.1·10⁻¹⁵. The round trip q → 6D → GS → q is within 3.0·10⁻⁶°, the precision floor of the arccos in `quaternion_angle_deg`. The same holds for 10,000 random q, which exercise all four Shepperd branches (≈ 2,500 each; the data use almost only the |x| branch).
  - `rotation_angle_deg` = `quaternion_angle_deg` on consecutive frames within 1.7·10⁻⁶°.
  - 6D(q) = 6D(−q) exactly (0), so there is no double cover.
  - GS of noisy (σ 0.1) and of fully random 6D: RᵀR = I to 7·10⁻¹⁴, det R = 1 to 9·10⁻¹⁶.
  - Timelines: the round trip (black dotted) lies on the canonical quaternion. New panel: the 6 components. c1y and c2x sit near −1 and barely move, while c1x, c1z, c2y and c2z carry the changes (val 411). [M] This previews the per-component histogram check: a component near ±1 changes only to second order (cos), the others to first order (sin). [H for the size of the imbalance in the offsets]
- [x] 2. Data layer: `--rot6d` on `train_state_only.py` (needs `--chunk`; default off; saved in `config.json`, read by `run_config.run_rot6d`, older runs = off). It is an explicit `rot6d=False` keyword, passed by hand like `quat_ref`, through `load_table` → `load_kept_table`, `compute_norm_stats`, `compute_chunk_scale`, `compute_history_scale`, `load_split`, `prepare_stats` and `feature_names` / `feature_dims`, plus `chunk_baseline_metrics` and `build_model`. `compute_delta_scale` is not changed (state only). The conversion happens only in `load_table`, after canonicalisation. `action_groups` is unchanged: its prefix rule already makes `kuka_pose.ori.c1x … c2z` one group. Checks in `load_split`: names = array width = stats width; 6D names exactly when on, and no quaternion left. [M]
  - Checks [M]: 6D columns = `rotation.quat_to_6d` to 3·10⁻⁸ (float32); positions identical; both mismatches (6D stats with the flag off, quaternion stats with it on) raise. State-only smoke runs (chunk 16, history, R1-C, L1, keep ranges, `--val-every 50`) exit 0 with the flag on and off. With it on, the untrained R1-C is still a_n(t−1) exactly, `action_dim` 9, parameters +9,248 = 4 × 256 (anchor + Δa, 2 wider each) + 32 × 257 (head). `check_eval_unchanged compare pre-refactor` (flag off): **UNCHANGED** (E7 39 keys, E8 51, 1c 51; 0 differences).
  - Not wired yet: `train.py` (B1) and the analysis scripts that rebuild runs. A 6D state-only run given to one of them stops at the stats-width check.
- [x] 3. Metrics (`models/metrics.py`): 6D groups → degrees in `chunk_metrics` and `chunk_motion` (copycat), via `rotation_6d_angle_deg` = the angle between GS(pred) and GS(true), under the quaternion's key (`chunk/kuka_pose.ori_deg/…`, `copycat/kuka_pose.ori_*`). New `standstill_ratio_physical`: `ratio_standstill/kuka_pose_mm/…` and `ratio_standstill/kuka_pose.ori_deg/…` = the model ÷ stand-still per step, called in `train_state_only.py` next to `standstill_ratio`. `train.py` / `evaluate()` are not changed (B1).
  - **Comparison rule for A1:** the tables use only the mm and degree keys (`ratio_standstill/*_mm`, `*_deg`, `chunk/*_mm`, `chunk/*_deg`). The old `ratio_standstill/step_XX` (Huber, option-C units) is still written, but for `--rot6d` runs it is in 6D option-C units: **not comparable** with quaternion runs, left empty in the A1 analysis table. The bar (R1-C L1) gets its physical ratios from its saved `val_metrics.json` ÷ `chunk_baselines.json`, without retraining.
  - Checks (`check_rot6d_metrics.py`; val 409–411, 890 pairs, stats from train 0–19) [M]: stand-still mm identical between quaternion and 6D (0), degrees within 3.8·10⁻⁸° (0.4330° both); perfect 6D predictor 0 mm, 0°; every true rotation turned by 1° about the tool's x axis → 1° within 3.4·10⁻¹⁰; `standstill_ratio_physical` of stand-still to itself = 1 exactly. State-only smoke with `--rot6d` (chunk 16, history, R1-C, L1, keep ranges, `--val-every 50`) exits 0, with no `_raw` key left. `check_eval_unchanged compare pre-refactor` (commit `9071a39`, clean tree): **UNCHANGED** (E7 39, E8 51, 1c 51 keys; 0 differences).
  - **Gram–Schmidt is not symmetric:** it keeps column 1's direction and adjusts column 2, so a prediction's degrees depend slightly on which column is off. The symmetric alternative is the SVD projection (nearest orthonormal pair). On the smoke run, angle(GS(pred), SVD(pred)) is 4.9·10⁻³° mean and 5.8·10⁻²° max, with the predicted columns 89.96–90.12° apart. That is small, but the smoke model is still close to stand-still, so the print is to be repeated on the A1 run. [M]
  - **Constant velocity is not representation-free:** it extrapolates linearly in 6D instead of in quaternion space, so its degree numbers differ slightly between the representations. Stand-still is the same physical prediction in both, which is why D5 uses it as the shared reference.
- [x] 4. ~~Two heads~~ → **no new model code in A1** (decided 12-02, from the two findings below): A1 = R1-C + L1 + `--rot6d`, with the existing single head on 9 dims. Confirmed on the current code (smoke `smoke-a1-metrics`): 45,968 parameters = 36,720 (the bar) + 9,248 (anchor, Δa and head 2 wider); untrained prediction = a_n(t−1) exactly on all 573 val pairs. [M]
  - **Finding 1, weight share ≠ effective share.** Stand-still L1 per element (60 train episodes, option C): position 0.725; rotation 1.289 (quaternion) vs 0.822 (6D). So R1-C's position share of the loss at the start was 0.30, not its weight share 3/7 = 0.43. In 6D: one 9-dim output (3:6) → 0.31; 1:1 by group → 0.47; 3:4 → 0.40. The 6D option closest to R1-C is the plain mean over the 9 numbers, not 1:1. [M; the shares are at the start only (stand-still) and move during training]
  - **Finding 2, split heads = one head on a shared hidden layer.** Two zero-initialised Dense layers (k×3, k×6) on the same hidden vector are exactly one Dense(k×9) with its columns in two blocks: same parameters, same initial values, same gradients (Adam is per parameter). FixedScale per head = F sliced. In A1 a split would only change the model through a loss weighting. The split comes in A4, with separate hidden paths, where it changes the model. [reasoning; not run]
  - **Decisions:** W = (a), the plain mean over the 9 numbers (one loss, no group weights: the closest to R1-C, the pure representation test). H = no split heads in A1.
- [x] Before training: histograms of the 6D rotation offsets **per component** at steps 1, 8 and 16, under the shared group scale (`look_rot6d_offsets.py`; whole train split, 409 episodes, 146,609 windows, tables only; scale from `compute_chunk_scale(rot6d=True)`). [M]
  - **The near-constant pair is not global.** Share of kept rows with |component| > 0.9: c1y 48 %, c2x 51 %, c1x 7.8 %, c2y 8.1 %, c1z and c2z 0 %. Which components sit near ±1 depends on the episode's orientation. So a per-component rule cannot separate them, and a per-dimension scale would mix near and free rows.
  - **The second-order effect is real but moderate:** split by the component's own anchor level (|a(t−1)| > 0.9 vs ≤ 0.9), median |target| at step 1 is 0.056 vs 0.241 (c1x), 0.073 vs 0.166 (c1y), 0.064 vs 0.156 (c2x), 0.036 vs 0.192 (c2y): 2–5× smaller near ±1, not the ~100× the small-angle estimate gave (the rotations are not small enough, or not about the right axes, for θ²/2). [M for the numbers; H for the reason]
  - **Balance among the components on their free rows** (the A2 question): median |target| max/min = 2.40 (step 1), 2.53 (step 8), 2.29 (step 16) over all six. The largest is c1z (1.55–1.65 × the mean of the six), then c2z (1.08–1.32), and the smallest are c2x and c1y (0.65–0.75). Position x/y/z under its own group scale: medians 0.36 / 0.31 / 0.47 at step 1, max/min 1.5–2.0. [M]
  - **c1z has a heavy tail that the others do not:** std 10.6 vs median 0.37 at step 1, p95 13.5 (others' p95 ≤ 3.2). At step 1 its histogram is bimodal, with side lobes at ≈ ±10 group units (≈ 4.4·10⁻³ raw) and ≈ 2,000 windows beyond ±23 on each side. At steps 8 and 16 it is a smooth heavy tail (std 5.1–5.3). [M] Reading: the per-frame orientation spikes of the timelines (step 0) are rotations that move mainly c1z. [H; to check on the timelines' 6D panel] std-based comparisons are dominated by this tail (informative max/min std 9.5 at step 1, median-based 3.3), so the medians are the measure for A2.
  - **For A1 (rule of 12-02):** the shared group scale stays; a per-dimension scale would be a separate A2 run. Inputs for A2: the ≈ 2.4× spread on free rows, the near/free mixing within each component, and the c1z tail.

### Phase A1: the run (`star-il-stateonly-canonq-chunk16-trim-hist-val1000-abs-skipoff-l1-rot6d-seed0`)

**Run** = the state-only bar (`...-hist-val1000-abs-skipoff-l1-seed0`: R1-C + L1, chunk 16, history, keep ranges, `--val-every 1000`, canonical quaternion, seed 0) + `--rot6d`, nothing else changed.

**My five lines** (written before the run)

| | |
|---|---|
| Question | Does 6D improve the state-only actor over the quaternion (R1-C + L1)? |
| Hypothesis | 6D is continuous, sign-free and better balanced (rotation 0.82 vs 1.29 per element under the group scale), so it is easier to learn. |
| Prediction | Degrees < 0.384; mm ≈ 1.453 (the position share of the loss stays ≈ 30 %). |
| Surprise | Degrees worse (the c1z tail, or the near/free mixing of the components). |
| Change | `--rot6d` only. |

**Evaluation** (comparison rule of step 3: mm and degree keys only; `ratio_standstill/step_XX` left empty for this run):
- [x] The A1 table vs the bar. See the results below.
- [x] The GS-vs-SVD print on this run. See the results below.

### Results: Phase A1 (`...-abs-skipoff-l1-rot6d-seed0`)

**Run:** `config.json` records `9071a39+uncommitted`; the uncommitted part was the diary only (no tracked `.py` changed since `9071a39`). 45,968 parameters (the expected +9,248), 185 checks (early stop), best check 139 = 30.3 epochs, 9.1 min. Stand-still on the same 17,692 val pairs is identical in both runs (2.7643 mm, 0.5565°), so the pairs are the same. [M]

**In five lines**

- **6D ≈ quaternion overall (one seed):** 0.3828° vs 0.384° (−0.3 %), 1.463 vs 1.453 mm (+0.7 %). Both differences are within R0's seed range (3 seeds of `...-val1000-seed0/1/2`: 0.3859–0.3871°, 0.3 %; 1.4755–1.4890 mm, 0.9 %). The prediction holds formally (degrees < 0.384, mm ≈ 1.453), but neither is a measurable change. [M]
- **One clear gain: rotation at step 1,** 0.0128° vs 0.0162° (−21 %), × stand-still 0.144 vs 0.183. R0's seed range at step 1 is 0.0169–0.0174° (3 %), so this is well outside the noise. From step 2 on: −0.2 … −1.3 %. [M for the numbers; the reason is open, see the timelines]
- **Position slightly worse at every step** (+0.4 … +1.6 %, step 1 0.0876 vs 0.0862 mm), each within or at the edge of R0's seed range (step 1: 1.5 %). [M] Consistent with the unchanged position share of the loss (finding 1). [H]
- **The same motion:** copycat position 0.841 vs 0.840, rotation 0.654 vs 0.659. 6D does not make the actor move more. [M]
- **Same curve shape:** best check 139 and stop 185 in both runs, the same checks as the bar (same seed, same batch order; the logged loss is in other units: stand-still line 0.799 vs 1.053, so not comparable). [M]

| (17,692 val pairs) | deg mean | deg step 1 | deg step 16 | mm mean | mm step 1 | mm step 16 | × ss deg mean / step 1 / step 16 | × ss mm mean / step 1 / step 16 | copycat pos / rot | best check |
|---|---|---|---|---|---|---|---|---|---|---|
| **state-only R1-C + L1** (the bar) | 0.3840 | 0.0162 | 0.7344 | **1.4533** | **0.0862** | **2.8722** | 0.690 / 0.183 / 0.748 | **0.526 / 0.221 / 0.594** | 0.840 / 0.659 | 30.3 epochs |
| **A1: + `--rot6d`** | **0.3828** | **0.0128** | **0.7320** | 1.4628 | 0.0876 | 2.8921 | **0.688 / 0.144 / 0.745** | 0.529 / 0.225 / 0.598 | 0.841 / 0.654 | 30.3 epochs |
| R0 seeds 0 / 1 / 2 (noise reference) | 0.3866 / 0.3871 / 0.3859 | 0.0171 / 0.0169 / 0.0174 | | 1.4768 / 1.4890 / 1.4755 | 0.0927 / 0.0925 / 0.0913 | | | | | |

`ratio_standstill/step_XX` (Huber, option C) is left empty: in 6D units for A1, not comparable (rule of step 3).

- Constant velocity, as expected, differs between the representations: 0.7612° (quaternion) vs 0.7487° (6D), with identical mm (2.4522). [M]
- **GS vs SVD on A1's predictions:** mean 8.5·10⁻³°, max 0.77° (17,692 pairs × 16 steps); the predicted columns are 90.000° apart on average (88.4–91.4°). The choice of projection is negligible on average (2 % of the mean error), and matters only for a few outlying predictions. [M]

**Reading:** for the state-only actor, the quaternion was not a bottleneck. With canonical signs and option C, 6D gives the same mm and degrees, except a clear gain at step 1 in rotation. [M] The hypothesis "easier to learn" holds only for the first step. Since the rotations within an episode are small (≤ 11°) and canonicalisation already removed the sign problem, the continuity advantage of 6D has little to act on. [H]

**Limits:** one seed (R1-C + L1 has only seed 0; the noise reference is R0's three seeds, another head). The step-1 gain is outside that range; the rest is not.

**Decision (12-02):** 6D ≈ quaternion overall; −21 % on rotation at step 1 (0.003° absolute, partly jitter). **`--rot6d` is kept**, for clarity and debugging. **A2 is not needed**: it was conditional on a disappointing orientation result.

**Next:** the pose timelines with the bar's and A1's predictions (GT vs predicted at steps 1 and 16; one look at whether c1z's jumps are the orientation spikes, no deep dive); then the A3 plan (a bounded output).

**Prediction timelines** (`look_pose_timelines.py --runs <bar> <A1> --labels bar A1`, val 409–411; figures `outputs/analysis/pose_timelines/val_ep*_pred.png`) [M]:
- The bar and A1 give almost the same trajectories at step 16: they overlap in position and orientation, with the same lags and overshoots. The step-16 error is largest in the approach and the retreat (up to ≈ 10 mm, ≈ 5°) and smallest in the static middle (< 1 mm, ≈ 0.1°).
- The step-1 rotation gain is visible mainly in the **static middle**, where A1's step-1 error drops to ≈ 10⁻³° vs the bar's ≈ 3–5·10⁻³°; on the spikes both are similar. Per episode the step-1 gain is mixed: 409 0.0183 vs 0.0176° (worse), 410 0.0071 vs 0.0090°, 411 0.0140 vs 0.0153° (better). [M, visual for the phase]
- **c1z's jumps are the orientation spikes:** on the top 5 % of per-frame rotations (47 of 935 kept frames, ≥ 0.29°), c1z is the 6D component that moves most on 100 % of them, and |Δc1z| correlates 0.99 with the rotation per frame. [M, 3 val episodes] So the c1z tail of the histograms is the per-frame jitter (whether real motion or a recording artefact is still [H]).


### Phase A3: bounded output (plan, decided 2026-12-02)

**Concept:** R1-C's head computes the change Δ̂_C = Dense(h) in option-C units, then ÷F, then + a_n(t−1). A3 bounds the change **before** ÷F and the skip: Δ̂_C = c·tanh(z/c). Option C scales every step and group to ≈ 1, so one c means "c × the step's typical move" at every step.

**Decisions:**
- **Form c·tanh(z/c)**, not c·tanh(z). For |z| ≪ c it is ≈ z, i.e. A1's head (A1 is the c → ∞ limit). c·tanh(z) would multiply the head's effective step size by c: a second change. At init z = 0 → 0: untrained = stand-still exactly.
- **Factor (a): one c = 20**, above the real motions at every step. Option-C |target| on the train split (146,609 windows, A1's stats) [M]:

| | p50 | p99 | p99.9 | max |
|---|---|---|---|---|
| position, step 1 / 8 / 16 | 0.36 / 0.35 / 0.33 | 4.5 / 4.4 / 4.6 | 7.5 / 6.4 / 6.7 | 25 / 17 / 10 |
| rotation without c1z, step 1 / 8 / 16 | 0.17 / 0.17 / 0.18 | 5.1 / 4.5 / 4.6 | 16 / 12 / 12 | 85 / 30 / 31 |
| c1z (the jitter), step 1 / 8 / 16 | 0.37 / 0.41 / 0.40 | 45 / 23 / 22 | 124 / 40 / 34 | 284 / 61 / 48 |

  Share above c = 20: position 0, rotation without c1z 0.03 %, c1z 1.8 % (all dims 0.22 %). At z = 6 (position's p99.9), tanh(z/c) is still 96 % linear. Not chosen: c ≈ 300 (never binds on train: nothing to test); c per dim and step (144 numbers, closer to per-dim tuning).

**My five lines** (written before the run)

| | |
|---|---|
| Question | Does a bounded change (c·tanh(z/c), c = 20) improve or stabilise the 6D state-only actor? |
| Hypothesis | The bound removes rare extreme predictions (e.g. the 0.77° GS/SVD outliers, overshoots) without touching typical motions. |
| Prediction | Means ≈ A1 (±0.5 %); fewer extreme errors (lower p99 of the per-pair error); c1z spikes slightly under-predicted. |
| Surprise | Worse step-1 rotation: the bound clips c1z jitter the actor was using. |
| Change | `--bound 20` only (vs A1: R1-C + L1 + `--rot6d`). |

**Evaluation:** the A1 table (mm, degrees, × stand-still in mm and degrees per step, copycat) vs A1 and the bar, plus the share of predicted changes above 0.9·c (saturation) and the p99 of the per-pair errors.

**Code** (`--bound c` on `train_state_only.py`, default off = R1-C / A1 unchanged; needs `--absolute skip-offset`): `models/state_only.Bound(c)` = c·tanh(x/c), a fixed layer (no weights) named `change_bound`, between the head's `action_change` reshape and `FixedScale`. `build_from_config` reads `cfg.get("bound")` (older runs: None). The training script prints the share of train targets beyond c, checks that every predicted val change is ≤ c, and writes `bound/max_abs_change` and `bound/share_above_0.9c` into `val_metrics.json`; `results.csv` gets `bound`.

**Checks before the run** [M]:
- `check_bound.py` (A1's shapes and F, random inputs, the same weights in both models): untrained bounded actor = a_n(t−1) exactly. Linear region (max |z| = 1): |bounded − unbounded| = 8.36·10⁻⁴ = the tanh expansion z³/(3c²) = 8.3·10⁻⁴. Head scaled to max |z| = 400: max |Δ| = 20.0001 ≤ c (tanh rounds to 1 in float32, + the round trip through ÷F).
- State-only smoke runs (chunk 16, history, R1-C, L1, `--rot6d`, keep ranges, `--val-every 50`), with and without `--bound 20`: both exit 0, 45,968 parameters each, untrained = a_n(t−1) exactly. With the bound: 0.39 % of the (2-episode) train targets beyond c; max predicted change 1.28, so the bounded and unbounded smoke models give the same 0.2895°. `--bound` with `--absolute skip` is refused.
- `check_eval_unchanged compare pre-refactor` (flag off): **UNCHANGED** (E7 39, E8 51, 1c 51 keys; 0 differences).

### Results: Phase A3 (`...-abs-skipoff-l1-rot6d-bound20-seed0`)

**Run:** `config.json` records `93fe7a6+uncommitted`. Started 16:09:52; the A3 code files were last modified at 15:48 and committed unchanged in **`55a0a96`** (16:10:46); no tracked `.py` changed since. 45,968 parameters, 168 checks (early stop), best check 122 = 26.6 epochs, 6.7 min. [M]

Table: `look_phase_a.py --runs <bar> <A1> <A3> --labels bar A1 A3` (each run rebuilt, its own val pairs, the same 17,692 for all three; recomputed means = saved means to < 10⁻⁴ relative; `outputs/analysis/phase_a/bar_A1_A3.json`). [M]

| (17,692 val pairs) | bar | A1 | **A3** |
|---|---|---|---|
| deg mean / step 1 / step 16 | 0.3840 / 0.0162 / 0.7344 | 0.3828 / **0.0128** / 0.7320 | 0.3860 / **0.0329** / 0.7362 |
| deg step 1 p99 / p99.9 / max | 0.155 / 0.876 / 4.62 | 0.100 / 0.620 / 3.11 | **0.694 / 2.26 / 6.78** |
| deg all steps p99 / p99.9 / max | 4.24 / 8.03 / 14.1 | 4.27 / 8.18 / 13.5 | 4.35 / 8.03 / 13.6 |
| mm mean / step 1 / step 16 | 1.4533 / 0.0862 / 2.8722 | 1.4628 / 0.0876 / 2.8921 | 1.4642 / 0.0869 / 2.8901 |
| mm all steps p99 / p99.9 / max | 8.51 / 15.6 / 28.8 | 8.55 / 16.1 / 28.9 | 8.47 / 15.7 / 28.8 |
| × stand-still deg mean / step 1 | 0.690 / 0.183 | 0.688 / 0.144 | 0.694 / **0.371** |
| × stand-still mm mean / step 1 | 0.526 / 0.221 | 0.529 / 0.225 | 0.530 / 0.223 |
| copycat pos / rot | 0.840 / 0.659 | 0.841 / 0.654 | 0.828 / 0.633 |
| max \|predicted change\| (option C) | 226 | 281 | 20.0 (bound) |
| share of changes > 0.9 c | – | – | 0.056 % |

**In five lines**

- **The surprise line came true:** rotation at step 1 is 2.6× worse than A1 (0.0329 vs 0.0128°, × stand-still 0.371 vs 0.144), and its tail 7× (p99 0.69 vs 0.10°). [M]
- **No gain in the tails:** the all-step p99/p99.9/max of mm and degrees are within ±2 % of A1, and the max error is not reduced (13.6 vs 13.5°, 28.8 vs 28.9 mm). The prediction "fewer extreme errors" does not hold. [M]
- **Means otherwise ≈ A1:** mm 1.464 vs 1.463, degrees at step 16 0.736 vs 0.732; the actor moves a bit less (copycat rotation 0.633 vs 0.654). [M]
- **Why: the large changes A1 predicts are real and predictable.** A1's changes > 20 (0.068 % of all) are 1,694 of 1,736 in c1z, mostly at step 1 (699). At step 1, A1's c1z change correlates 0.99 with the true one; on the 685 val pairs with |true| > 20, A1 predicts > 20 on 98 % of them (median 31.6 vs 31.8 true). Not from Δa(t−1) (corr −0.05). [M]
- **The c1z spikes follow the tool joint:** a linear fit of the true c1z step-1 change on Δs(t) (+ Δs·s) has R² 0.96 (train) / 0.97 (val), and on the val spikes the change of state dim 7, `endo360_joint_pos[0]` (the needle driver), correlates 0.99 with it. [M] So the "jitter" of steps 0–A1 is the KUKA orientation command moving together with the tool joint in the same frame (real tool motion, or the endo360 glitches of 11-17 copied into the command). It is not unpredictable noise, and the bound at c = 20 clips exactly this information. [H for the mechanism]

**Correction to earlier entries:** "c1z = jitter" (A1 histograms, timelines) should read "c1z = the per-frame orientation spikes, which follow `endo360_joint_pos` and are predictable from Δs(t)".

**Limits:** one seed; the R² is of a simple linear fit (enough to show the link, not a model of it).

**Decision (A3):** tested, negative: the cap on the CHANGE cut correct predictions. `--bound` stays in the code, off by default; not used further.

## 2026-12-03

### Phase N1: shared per-group min/max normalisation (plan, decided 2026-12-03)

**Run** = A1 (R1-C + L1 + `--rot6d`, chunk 16, history, keep ranges, `--val-every 1000`, canonical quaternion, seed 0) + `--norm group-minmax`, nothing else changed. Not on A3 (dropped).

**My five lines** (written before the run)

| | |
|---|---|
| Question | Does a shared per-group min/max for the state and anchor inputs (Michael) change the 6D state-only actor? |
| Hypothesis | Only the scale of s(t) and a(t−1) changes (target, loss and history are identical), so the effect on the actor is small; it should matter more for the WM state target later. |
| Prediction | mm and degrees ≈ A1 (±1 %); similar convergence. |
| Surprise | A clear change: worse (compressed joints / endo360 lose resolution) or better (a common range per group helps). |
| Change | `--norm group-minmax` only (vs A1). |

**Evaluation:** the A1 table (mm, degrees, × stand-still in mm and degrees per step, copycat, best check) vs A1.

**Code** (`--norm {zscore, group-minmax}` on `train.py` and `train_state_only.py`; default zscore; saved in `config.json` and `results.csv`, read by `run_config.run_norm`, older runs = zscore). `norm_stats.json` stores per dim an `offset` and a `divisor` (plus mean, std, min, max and the groups); `normalise` / `unnormalise` use them everywhere. zscore: offset = mean, divisor = std. group-minmax: offset = the dim's (min+max)/2, divisor = one value per group = max over its dims of (max−min)/2 × 1.1 (train, kept rows). Groups from `state_groups` (KUKA joints 7, endo360 1) and `action_groups` (position 3, 6D orientation 6). `chunk_factor` F = divisor / scale and `state_delta_factor` k = scale / divisor. Old stats files (mean/std only) are read as zscore (`with_zscore_fallback`); `build_model` refuses a stats/config norm mismatch; the baselines table is joined only for the same norm.

**Why the target and history stay identical:** target = (a_n(t+i) − a_n(t−1)) · F = ((a(t+i) − a(t−1)) / D) · (D / scale) = o_i / scale: the offset cancels in the difference, the divisor against F. h(t) = Δx_n / std(Δx_n) = Δx_raw / std(Δx_raw): the stored `history_scale` numbers change, h(t) does not. N1 therefore changes only the inputs s_n(t) (8) and a_n(t−1) (9).

**Checks before the run** [M]:
- `check_norm.py` (A1's options, stats through `prepare_stats`): zscore through the new code = A1's saved `norm_stats.json` bit for bit (mean/std, chunk scale, history scale). unnormalise(normalise(x)) = x within 2.1·10⁻⁷ relative, both norms. Actor target zscore vs group-minmax: max |diff| 6.6·10⁻⁴ (step 1; 9·10⁻⁵ at step 8), 0.61 × the float32 rounding bound (F is largest at step 1); h(t): 1.2·10⁻³ (max |h| 47), 0.46 × the bound.
- `plot_normalisation.py` (`outputs/figures/normalisation/`): **no range is set by a glitch**: the endo360 group has 32 glitch rows (`glitch_frames`) in the kept train rows, and its divisor is identical without them (0.41386). Divisor from min/max ÷ from p0.1/p99.9: joints 1.00, endo360 1.08, position 1.09, 6D 1.00. Val outside [−1, 1]: only endo360, 0.10 % (one val episode held slightly below the train minimum, about 200 rows at −1.00, not a glitch). **Squeeze:** joint 6 (range 3.48 rad) sets the KUKA divisor, so joints 0–5 have p0.1..p99.9 half-ranges 0.18–0.32 (joint 4: 0.177); in the 6D group c2z 0.27 and c1z 0.58; position 0.65–0.83. Decision: Michael's min/max as defined, no percentile variant.
- `train.py` full-option smoke with `--norm group-minmax` (+ `--eval-only`) exits 0. State-only A1 smoke with `--norm group-minmax`: exit 0, 45,968 parameters (= A1), untrained = a_n(t−1) exactly on 573 val pairs.
- `check_eval_unchanged compare pre-refactor` (flag off): **UNCHANGED** (E7 39, E8 51, 1c 51 keys; 0 differences).

### Results: Phase N1 (`...-abs-skipoff-l1-rot6d-gminmax-seed0`)

`look_phase_a.py --runs <A1> <N1> --labels A1 N1` (each run rebuilt on its own val pairs, 17,692, the same for both; recomputed means = `val_metrics.json`, rel diff 0) → `outputs/analysis/phase_a/A1_N1.json`. [M]

| (17,692 val pairs) | A1 (zscore) | **N1 (group-minmax)** | N1 vs A1 |
|---|---|---|---|
| mm mean / step 1 / step 16 | 1.4628 / 0.0876 / 2.8921 | **1.4431 / 0.0850 / 2.8528** | −1.3 % / −3.0 % / −1.4 % |
| deg mean / step 1 / step 16 | 0.3828 / 0.0128 / 0.7320 | **0.3787 / 0.0123 / 0.7237** | −1.1 % / −3.9 % / −1.1 % |
| × stand-still mm mean / step 1 / step 16 | 0.529 / 0.225 / 0.598 | 0.522 / 0.218 / 0.590 | −1.3 % / −2.9 % / −1.4 % |
| × stand-still deg mean / step 1 / step 16 | 0.688 / 0.144 / 0.745 | 0.681 / 0.139 / 0.737 | −1.1 % / −3.5 % / −1.1 % |
| mm all steps p99 / p99.9 / max | 8.55 / 16.07 / 28.90 | 8.54 / 16.07 / 29.15 | ≈ |
| deg all steps p99 / p99.9 / max | 4.27 / 8.18 / 13.55 | 4.26 / 8.12 / 13.42 | ≈ |
| deg step 1 p99 / p99.9 / max | 0.100 / 0.620 / 3.11 | 0.106 / 0.623 / 3.11 | ≈ |
| copycat pos / rot | 0.841 / 0.654 | 0.829 / 0.654 | |
| best check (epochs) | 139 (30.3) | 171 (37.3) | later |

**In five lines**

- N1 is at least as good as A1 and probably slightly better (−1.3 % mm, −1.1 % deg, −3 to −4 % at step 1). [M]
- The differences exceed R0's 3-seed spread (0.9 % mm, 0.3 % deg), but it is one seed each. [M]
- No sign of the "compressed joints" surprise: nothing got worse, the tails are unchanged. [M]
- Best check later (37 vs 30 epochs): weak evidence (the early-stopping check is noisy). [M]
- The prediction (±1 %) is just missed on the means, in N1's favour; the hypothesis (a small effect on the actor) holds. [M]

**Decision (12-03):** N1 (`--norm group-minmax`) is **adopted as the new base**. No extra seeds now: seeds only for the final configurations (Phase D).

### Phase A3b: Michael's tanh, done properly (plan, decided 2026-12-03)

**Run** = N1 (A1 + `--norm group-minmax`, the new base) + `--tanh-output`, seed 0, nothing else changed.

**Why not A3 again, and why not tanh(a + Δ):** A3 capped the CHANGE and cut correct predictions. tanh(a_n(t−1) + Δ) would shrink the pose at Δ = 0 (0.9 → 0.716, ~16 mm off) and break stand-still. A3b puts the skip INSIDE the tanh: â(t+i) = tanh(atanh(a_n(t−1)) + Δ_i), so Δ = 0 gives back a_n(t−1), and every output is bounded.

**My five lines** (written before the run)

| | |
|---|---|
| Question | Does a tanh on the final absolute output (skip inside the tanh) keep N1's accuracy while bounding every output? |
| Hypothesis | Yes: the outputs now live in a fixed range and the skip is kept, so nothing correct is cut (unlike A3). |
| Prediction | mm and degrees ≈ N1 (±2 %); every output in (−1, 1). |
| Surprise | Worse near the edges of the range (the same Δ moves the output by a factor 1 − a², 17 % at 0.91). |
| Change | â = tanh(atanh(a_n(t−1)) + Δ) instead of a_n(t−1) + Δ (vs N1). |

**Evaluation:** `look_phase_a.py` A1 / N1 / A3b: mm, degrees, × stand-still in mm and degrees per step, p99 per-pair error, copycat, best check, and the share of outputs with |â| > 0.95 (near the edges).

**Code** (`--tanh-output` on `train_state_only.py`, default off = R1-C / N1 unchanged; refused unless `--absolute skip-offset` and `--norm group-minmax`, refused with `--bound`). A flag rather than a new `--absolute` value: the run stays `skip-offset`, so the inputs, target a_n(t+i), loss (L1 on (â − a)·F, R0's option-C loss) and evaluation (`absolute_to_offsets`) are R1-C's unchanged. `models/state_only.TanhSkip`: a fixed layer (no weights) that replaces R1-C's `Add`, â = tanh(atanh(clip(a, ±(1 − 1e-6))) + Δ), Δ = the zero-initialised option-C head ÷ F (`FixedScale`, as R1-C). `build_from_config` reads `cfg.get("tanh_output", False)`. The training script prints the % of targets outside (−1, 1) on train and val (saved in `config.json`), checks untrained = a_n(t−1) within 1e-6, stops if any val |â| > 1, and writes `tanh/max_abs_output`, `tanh/share_above_0.95` (+ the targets' share) into `val_metrics.json`; `results.csv` gets `tanh_output`. `look_phase_a.py` shows max |â| and the share > 0.95 for every group-minmax run. `--bound` (A3) stays in the code, off by default. float32: |â| ≤ 1 always; strictly < 1 only while |atanh(a) + Δ| < ~9.

**Checks before the run** [M]:
- `check_tanh_output.py` (N1's stats, shapes and F; N1's real val inputs, 17,692 pairs): untrained A3b = a_n(t−1) within 1.2·10⁻⁷. Small change (max |Δ| = 10⁻³): â − a = (1 − a²)Δ within 2·10⁻⁴ of max |Δ| (the edge factor; at the largest val anchor, |a| = 0.882, it is 0.223). Head scaled to max |Δ| = 100: every |â| ≤ 1 (0.6 % of the outputs round to exactly ±1 in float32).
- Targets a_n(t+i) outside (−1, 1): **0 %** on train and val (max |a| 0.909 train, 0.882 val); above 0.95: 0 % on both. So outputs above 0.95 would be overshoot, not fit.
- State-only smoke (N1's flags + `--tanh-output`): exit 0, 45,968 parameters (= N1), untrained = a_n(t−1) within 1.8·10⁻⁷ on 573 val pairs, max |â| 0.68. `--tanh-output` with zscore, and with `--bound`, is refused. `train.py` full-option smoke: exit 0. `look_phase_a.py` reads the A3b smoke run (rel diff 0).
- `check_eval_unchanged compare pre-refactor` (flag off): **UNCHANGED** (E7 39, E8 51, 1c 51 keys; 0 differences).


## 2026-12-10

### Phase A5: longer motion history, K = 4, 8, 16 (plan, decided 2026-12-10)

**Runs** = N1 (the base: R1-C + L1 + `--rot6d` + `--norm group-minmax` + `--history`, seed 0) + `--history-steps K` for K = 4, 8, 16, nothing else changed.

**My five lines** (written before the runs)

| | |
|---|---|
| Question | Does a longer motion history (K = 4, 8, 16) improve the state-only actor? |
| Hypothesis | The trend (speeding up / slowing down) helps predict the start and stop of motions, and averages the jitter. |
| Prediction | Step 1 ≈ unchanged; lower mm and ° at steps 8–16, mostly in the approach/retreat. |
| Surprise | Worse or equal (copycat: the model repeats its last motion; or one step already holds all the useful information). |
| Change | `--history-steps K` only (vs N1, same seed 0). |

**What the input is.** The history becomes the K most recent one-step changes, lag by lag: [Δs(t), Δa(t−1)] | [Δs(t−1), Δa(t−2)] | … | [Δs(t−K+1), Δa(t−K)]. That is 17K numbers with `--rot6d`. Every block is divided by the **same** history scale as today (the per-dim std of the real lag-1 changes over the train pairs), so there are no new statistics. The first block is exactly today's h(t). The actor is unchanged apart from a wider input: Dense 256 ReLU → zero-init Dense 16×9 → ÷F → + a(t−1). Parameters: 45,968 + 256·17·(K − 1), i.e. 59,024 / 76,432 / 111,248.

**The boundary rule (today's K = 1 rule, at every lag).**
- Δs(t−j+1) = s(t−j+1) − s(t−j) is used only when both frames are inside t's **keep window**. This is the rule of the constant-velocity state line (`prev_in_window`).
- Δa(t−j) = a(t−j) − a(t−j−1) is used only when both frames are inside t's **episode** (`prev2_in_episode`), so it may read real frames before the keep window.
- Otherwise the change is 0, meaning "unknown". These zeros are not in the history scale, which comes from the real lag-1 changes only. A history never reads another episode's rows.
- So Δs and Δa stop at different places. In chunk runs, pairs start at t = lo + 1, so lag 1 never falls back for Δs (N1: 0 Δs, 305 Δa train fallbacks). At depth, the first pairs after the window start get Δs zeros while their Δa lags are real (on 2 episodes: 2 more Δs zeros and 1 more Δa zero per lag).

**Known confound.** For K > 1 the first Dense kernel has a different shape, so the seed-0 initialisation is not N1's. "Same seed" does not mean the same initial weights.

**Evaluation:** `look_phase_a.py` N1 / K4 / K8 / K16 on the same 17,692 val pairs:
- mm and degrees (mean, steps 1, 8, 16), × stand-still in mm and degrees, the p99 tails, copycat (position, rotation), the best check and the train/val gap;
- **START/STOP quadrants:** past motion |pos a(t−1) − pos a(t−17)| vs future motion (the true step-16 move), each split at its val median (3.03 mm both), giving still→still 7,288, START 1,558, STOP 1,558 and moving→moving 7,288 pairs.
- N1's quadrant numbers already show where the hypothesis has room. At STOP and still→still, N1 is no better than stand-still at step 16 (× ss mm 1.02 and 1.03). At START it is clearly better (0.67), and at moving→moving 0.50. If the hypothesis holds, the STOP ratio at step 16 should fall the most.

**Checks before the runs** [M]:
- K = 1 unchanged, verified three ways:
  - the new code gives N1's train/val history arrays and its CPU val predictions bit for bit (dumped before the change);
  - `check_eval_unchanged compare pre-refactor`: **UNCHANGED** (E7 39, E8 51, 1c 51 keys; 0 differences);
  - N1 re-evaluated with the new code on a GPU (as it was evaluated): all **72/72** keys of `val_metrics.json` exactly equal. On CPU the largest difference is 1.5·10⁻⁴ relative (TF32 vs float32).
- `check_history_steps.py` (first 2 train + 2 val episodes, with N1's keep ranges and without any; K = 4 and 16), all OK:
  - every lag = a hand-written per-pair loop bit for bit;
  - block 0 = the K = 1 array;
  - other episodes set to NaN change nothing;
  - Δa lags read 136 real pre-window frames at K = 16.
- State-only smoke (N1's flags + `--history-steps 4`): exit 0, history_input (P, 68), **59,024** parameters (as predicted), untrained = a_n(t−1) exactly on all 573 val pairs. `train.py` full-option smoke: exit 0.
- Memory of the history array (full split, float32): K = 16 → 189 MB train + 22 MB val (K = 4: 47 + 5.5 MB; K = 8: 95 + 11 MB).

### Results: Phase A5 (`...-abs-skipoff-l1-rot6d-gminmax-histk{4,8,16}-seed0`)

`look_phase_a.py --runs <N1> <K4> <K8> <K16> --labels N1 K4 K8 K16` (each run rebuilt on its own val pairs, 17,692, the same for all four; recomputed means = `val_metrics.json`, rel diff 0) → `outputs/analysis/phase_a/N1_K4_K8_K16.json`. [M]

| (17,692 val pairs) | N1 (K = 1) | **K = 4** | K = 8 | K = 16 |
|---|---|---|---|---|
| parameters | 45,968 | **59,024** | 76,432 | 111,248 |
| mm mean / step 1 / step 8 / step 16 | 1.4431 / 0.0850 / 1.3586 / 2.8528 | **1.4046 / 0.0720 / 1.3166 / 2.8033** | 1.3899 / 0.0722 / 1.2999 / 2.7699 | 1.4012 / 0.0790 / 1.3135 / 2.7887 |
| vs N1 | | −2.7 / −15.3 / −3.1 / −1.7 % | −3.7 / −15.1 / −4.3 / −2.9 % | −2.9 / −7.1 / −3.3 / −2.2 % |
| deg mean / step 1 / step 8 / step 16 | 0.3787 / 0.0123 / 0.3605 / 0.7237 | **0.3667 / 0.0115 / 0.3472 / 0.7031** | 0.3657 / 0.0120 / 0.3460 / 0.7029 | 0.3707 / 0.0134 / 0.3518 / 0.7105 |
| vs N1 | | −3.2 / −6.5 / −3.7 / −2.8 % | −3.4 / −2.4 / −4.0 / −2.9 % | −2.1 / +8.9 / −2.4 / −1.8 % |
| × stand-still mm mean / step 1 / step 16 | 0.522 / 0.218 / 0.590 | 0.508 / 0.185 / 0.580 | 0.503 / 0.185 / 0.573 | 0.507 / 0.203 / 0.577 |
| × stand-still deg mean / step 1 / step 16 | 0.681 / 0.139 / 0.737 | 0.659 / 0.130 / 0.716 | 0.657 / 0.136 / 0.716 | 0.666 / 0.152 / 0.723 |
| mm all steps p99 / p99.9 / max | 8.54 / 16.07 / 29.15 | 8.35 / 15.74 / 29.75 | 8.23 / 15.26 / 29.59 | 8.34 / 15.64 / 30.84 |
| deg all steps p99 / p99.9 / max | 4.26 / 8.12 / 13.42 | 4.17 / 7.94 / 14.02 | 4.06 / 7.76 / 13.64 | 4.15 / 7.66 / 13.95 |
| copycat pos / rot | 0.829 / 0.654 | 0.855 / 0.672 | 0.866 / 0.697 | 0.865 / 0.701 |
| train / val loss at the best check (val ÷ train) | 0.421 / 0.432 (1.026) | 0.399 / 0.416 (1.045) | 0.387 / 0.416 (1.075) | 0.392 / 0.424 (1.081) |
| best check (epochs) | 171 (37.3) | 165 (36.0) | 194 (42.3) | 197 (43.0) |

**START/STOP quadrants** (past motion |pos a(t−1) − pos a(t−17)| vs the true step-16 move, both split at the val median, 3.03 mm). Mean error vs N1, mm / deg; × stand-still deg at step 16 in brackets:

| Quadrant (pairs) | N1 | K = 4 | K = 8 | K = 16 |
|---|---|---|---|---|
| still→still (7,288) | 0.576 mm / 0.081° (1.07) | +0.1 / −2.5 % (1.04) | −1.7 / −3.3 % (1.03) | −1.0 / −2.8 % (1.02) |
| START (1,558) | 2.009 mm / 0.370° (0.77) | −0.6 / −2.0 % (0.75) | −1.8 / −1.6 % (0.76) | −1.7 / −0.4 % (0.77) |
| STOP (1,558) | 1.083 mm / 0.208° (0.81) | −0.6 / **+2.0 %** (0.81) | −1.3 / **+4.7 %** (0.84) | −0.4 / **+10.2 %** (0.88) |
| moving→moving (7,288) | 2.266 mm / 0.715° (0.71) | **−4.0 / −3.7 %** (0.68) | **−4.8 / −4.2 %** (0.68) | **−3.9 / −3.0 %** (0.69) |

Δs zeros per lag (train): exactly 409·(j − 1) at lag j, i.e. j − 1 pairs per episode at the keep-window start (4 % of the pairs at lag 16). Δa: as N1 at every lag. [M]

**In five lines**

- A longer history helps a little: −2 to −4 % in mm and degrees, the tails slightly lower, all above R0's 3-seed spread (0.9 % mm, 0.3 % deg); one seed each, and for K > 1 seed 0 does not give N1's initial weights. [M]
- The prediction is wrong on WHERE: step 1 gains most (−15 % mm at K = 4 and 8, ten times R0's step-1 spread of 1.5 %), steps 8–16 only −2 to −4 %. The history sharpens the next command more than the 16-step forecast. [M] Consistent with "averages the jitter". [H]
- The start/stop hypothesis is not supported: START −0.6 to −1.8 % mm; at STOP, rotation gets WORSE with K (+2, +5, +10 %). The gain is in moving→moving (−4 to −5 %). [M]
- The models move more (copycat 0.83 → 0.87 pos, 0.65 → 0.70 rot; 0 = stand-still, 1 = moves like the truth): good when the motion goes on, bad when it stops. This is the pre-registered surprise ("the model repeats its last motion"), but only at stops. [M] The mechanism (a trend extrapolated past the stop) is a guess. [H]
- No gain from K = 4 to 8 beyond noise (1.0 % mm, 0.3 % deg ≈ R0's spread). K = 16 is worse than 8 everywhere and has the largest val/train ratio (1.08): more history, more overfitting. [M]

**Decision (12-10):** K = 4 (`--history-steps 4`, run `...-gminmax-histk4-seed0`) is **adopted as the new base**. It has almost all of K = 8's gain (the difference is within noise), the smallest STOP worsening (+2 % deg), the smallest increase in overfitting, and 59k instead of 76k parameters. No extra seeds now: seeds only for the final configurations (Phase D). Open point: rotation at motion stops is the weak spot that a longer history makes worse.

### Phase A4: separate position/orientation paths (plan, decided 2026-12-10)

**Runs** = K4 (the base: N1 + `--history-steps 4`; 85 inputs = state 8 + a_n(t−1) 9 + history 68; 59,024 parameters; 1.404 mm / 0.367°), seed 0, plus:
- **split:** `--split-paths`;
- **wide:** `--hidden 352`, the capacity control.

Nothing else is changed.

**My five lines** (written before the runs)

| | |
|---|---|
| Question | Do position and orientation compete for the shared hidden layer? |
| Hypothesis | They need different features (position from the KUKA motion, rotation from the endo360 joint), so separate paths help. |
| Prediction | split < wide: rotation improves most; position ≈ unchanged. |
| Surprise | split ≈ wide (only capacity), or split worse (the tasks help each other). |
| Change | `--split-paths` (vs K4); control `--hidden H`. |

**The split model.**
- One path per action group, from the run's own `action_chunk.groups`: position [0, 1, 2] and 6D orientation [3 … 8].
- Each path is Dense(256, ReLU) on all 85 inputs, then a zero-initialised Dense(16 × d_g), reshaped to (16, d_g).
- The changes are joined in group order. This is the original dim order: the builder checks that the groups are contiguous and in order. Then comes R1-C's single ÷F and + a_n(t−1), so `action_output` keeps its name and shape (16, 9).
- Joining before the single ÷F and skip gives the same numbers as doing them per group: element (i, d) = a_n(t−1)_d + Δ_id / F_id. Decided 12-10.

**Loss** unchanged: L1 on (â − a)·F, the mean over 16 × 9. It still picks the best check.

**New metrics** (every skip-offset state-only run, train and val, in `history.csv`):
- `loss_kuka_pose` (L_pos) and `loss_kuka_pose_ori` (L_rot): the same L1 option-C loss on one group's dims, logged as metrics only (no gradient).
- ⅓ L_pos + ⅔ L_rot = the action loss.

**The capacity confound and its control.**
- Splitting doubles the hidden layer: split has 2·(85·256 + 256) + (256·48 + 48) + (256·96 + 96) = **81,040** parameters vs K4's 59,024. A gain from the split alone could therefore just be capacity.
- The control is the shared model at the width with the closest count. Its count is 230·H + 144, so **H = 352 → 81,104** (+64; H = 351: −166).
- My first estimate (72,336 / H = 339) had forgotten the state and the anchor in the input (68 instead of 85 inputs). [M]
- How to read it:
  - split < wide → separating the paths helps;
  - split ≈ wide < K4 → it was capacity;
  - split > wide → sharing helps.

**Different initial weights.** Both new models have new weight shapes, so seed 0 does not give K4's initialisation. Differences of ~1 % between single runs are within what initialisation alone can do. (R0's 3-seed spread: 0.9 % mm, 0.3 % deg.)

**Evaluation:** `look_phase_a.py` K4 / split / wide on the same 17,692 val pairs:
- mm and degrees (mean, steps 1, 8, 16), × stand-still, tails, copycat, the train/val gap, the best check, and the four START/STOP groups;
- the final L_pos, L_rot and full loss, recomputed from the best weights on the full train and val pairs (also for K4, which has no such columns in its `history.csv`).

**Checks before the runs** [M]:
- Flags off:
  - `check_eval_unchanged compare pre-refactor` → **UNCHANGED**;
  - the K4 run re-evaluated with the new code on a GPU: all **72/72** keys of `val_metrics.json` exactly equal.
- `check_split_paths.py` (K4's stats, F, groups and the 17,692 real val inputs), all OK:
  - the untrained split model gives a_n(t−1) exactly, with output (16, 9);
  - a bias in path 0 moves exactly dims [0, 1, 2], and one in path 1 exactly [3 … 8];
  - independence (random weights everywhere): noise on one path's weights leaves the other group's outputs bit-identical and changes its own;
  - parameters: K4 59,024 (= saved), split 81,040, wide H = 352 81,104;
  - ⅓ L_pos + ⅔ L_rot = the full L1 within 5·10⁻⁸ relative.
- State-only smoke (K4's flags + `--split-paths`):
  - exit 0, 81,040 parameters, untrained = a_n(t−1) exactly on all 573 val pairs;
  - in `history.csv`, ⅓ L_pos + ⅔ L_rot = the logged action loss (train: 0 difference; val: 1·10⁻⁷ relative);
  - `look_phase_a.py` reads it, and its recomputed val L_pos / L_rot / loss equal the logged ones.
- `train.py` full-option smoke: exit 0.

### Results: Phase A4 (`...-gminmax-histk4-split-seed0`, `...-gminmax-histk4-h352-seed0`)

`look_phase_a.py --runs <K4> <split> <wide> --labels K4 split wide` (each run rebuilt on its own val pairs, 17,692, the same for all three; recomputed means = `val_metrics.json`, rel diff 0) → `outputs/analysis/phase_a/K4_split_wide.json`. [M]

| (17,692 val pairs) | **K4 (base)** | split (2 × 256) | wide (H = 352) | split vs wide |
|---|---|---|---|---|
| parameters | 59,024 | 81,040 | 81,104 | |
| mm mean / step 1 / step 8 / step 16 | **1.4046 / 0.0720 / 1.3166 / 2.8033** | 1.3807 / 0.0621 / 1.2934 / 2.7671 | 1.3924 / 0.0657 / 1.3023 / 2.7895 | |
| vs K4 | | −1.7 / −13.8 / −1.8 / −1.3 % | −0.9 / −8.8 / −1.1 / −0.5 % | −0.8 / −5.5 / −0.7 / −0.8 % |
| deg mean / step 1 / step 8 / step 16 | **0.3667 / 0.0115 / 0.3472 / 0.7031** | 0.3652 / 0.0110 / 0.3463 / 0.6999 | 0.3623 / 0.0107 / 0.3433 / 0.6945 | |
| vs K4 | | −0.4 / −4.3 / −0.3 / −0.5 % | −1.2 / −7.0 / −1.1 / −1.2 % | +0.8 / +2.8 / +0.9 / +0.8 % |
| × stand-still mm mean / step 1 / step 16 | 0.508 / 0.185 / 0.580 | 0.500 / 0.160 / 0.572 | 0.504 / 0.169 / 0.577 | |
| × stand-still deg mean / step 1 / step 16 | 0.659 / 0.130 / 0.716 | 0.656 / 0.125 / 0.712 | 0.651 / 0.121 / 0.707 | |
| mm step 1 p99 / p99.9 | 0.473 / 1.268 | 0.397 / 1.083 | 0.422 / 1.162 | |
| mm all steps p99 / p99.9 / max | 8.35 / 15.74 / 29.75 | 8.26 / 15.78 / 29.54 | 8.23 / 15.57 / 29.32 | |
| deg all steps p99 / p99.9 / max | 4.17 / 7.94 / 14.02 | 4.08 / 7.89 / 13.96 | 4.01 / 7.81 / 13.61 | |
| copycat pos / rot | 0.855 / 0.672 | 0.856 / 0.679 | 0.860 / 0.695 | |
| final train L_pos / L_rot / all | 0.3148 / 0.4364 / 0.3959 | 0.2965 / 0.4250 / 0.3821 (−5.8 / −2.6 / −3.5 %) | 0.3049 / 0.4198 / 0.3815 (−3.1 / −3.8 / −3.6 %) | |
| final val L_pos / L_rot / all | 0.3231 / 0.4631 / 0.4164 | 0.3155 / 0.4613 / 0.4127 (−2.4 / −0.4 / −0.9 %) | 0.3192 / 0.4575 / 0.4114 (−1.2 / −1.2 / −1.2 %) | |
| val ÷ train loss at the best check | 1.045 | 1.074 | 1.065 | |
| best check (epochs) | 165 (36.0) | 268 (58.5) | 313 (68.3) | |

**START/STOP quadrants** (A5's masks). Mean error vs K4, mm / deg:

| Quadrant (pairs) | K4 | split | wide |
|---|---|---|---|
| still→still (7,288) | 0.576 mm / 0.079° | −2.1 / −0.6 % | +0.1 / −2.7 % |
| START (1,558) | 1.998 mm / 0.363° | −2.3 / +0.6 % | −2.3 / −0.1 % |
| STOP (1,558) | 1.077 mm / 0.212° | −1.8 / −1.4 % | −1.3 / −0.6 % |
| moving→moving (7,288) | 2.176 mm / 0.688° | −1.5 / −0.4 % | −0.8 / −1.2 % |

**In five lines**

- The prediction is reversed. Against wide (same capacity), split is better on position (−0.8 % mm, −5.5 % at step 1, final val L_pos −2.4 vs −1.2 %) and worse on rotation (+0.8 % deg, +2.8 % at step 1, final val L_rot −0.4 vs −1.2 %). [M]
- On the training objective it is capacity: the full val loss is −0.9 % (split) and −1.2 % (wide) vs K4. That is the pre-registered surprise "split ≈ wide". [M]
- Position and orientation do compete, but position is the side that loses: with its own 256 units it fits much better (train L_pos −5.8 %). [M] Rotation carries ⅔ of the loss (6 of 9 dims), so the shared features may favour it. [H] The hypothesis (rotation needs its own features from the endo360 joint) is not supported: rotation gains more from a wider shared layer than from its own path. [M]
- The mean gains vs K4 (0.4–1.7 %) are about one to two times R0's seed spread (0.9 % mm, 0.3 % deg), and split vs wide (0.8 %) is at the noise level in mm. Only the step-1 position gain (−14 % / −9 %) is clearly outside noise, and it is small in absolute terms (0.072 → 0.062 mm). Both new models start from different initial weights. [M]
- The cost: +37 % parameters, the best check at 58–68 epochs instead of 36, and more overfitting (val ÷ train 1.07 / 1.065 vs 1.045). [M]

**Decision (12-10):** **K4 stays the base.** The gains on the means are near noise, they cost +37 % parameters and about twice the training, and Phase B will change the actor's input and capacity anyway (image features). A4 is recorded as an answered question: rotation does not need its own path, position benefits from its own capacity, and on the total loss it is a capacity effect. `--split-paths` stays in the code, off by default. No extra seeds: seeds only for the final configurations (Phase D). Open lead: position's step-1 error responds to dedicated capacity (or a larger share of the loss).

### Phase B1: Phase A setup on the image model (plan, decided 2026-12-10)

**Run** = M2 (`...-wmoff-abs-skipoff-l1-aug-actavg-val1000-seed0`: image + state + history, R1-C + L1, WM off through weights 0, `--augment`, `--actor-img avg`, `--state-skip`) + `--rot6d --norm group-minmax --history-steps 4` (Phase A's K4 setup), seed 0. Compared with M2 (the old setup) and K4 (the state-only actor).

**My five lines** (written before the run)

| | |
|---|---|
| Question | With the Phase A setup, does the image add information to the actor? |
| Hypothesis | The image shows the scene (tissue, needle, phase), so it helps where kinematics cannot, especially at stops. |
| Prediction | B1 < K4 in mm and deg, with the largest gain in the STOP group. |
| Surprise | B1 ≈ K4 (the from-scratch encoder still adds nothing → B2), or B1 > K4 (more memorisation with more inputs). |
| Change | M2 + `--rot6d --norm group-minmax --history-steps 4` (WM off). |

**What was missing in the full model, and is now fixed** (`scripts/train.py`, `models/evaluation.py`, `models/run_config.py`):
- `train.py` had no `--rot6d` and no `--history-steps`. Both are now flags, as in `train_state_only.py`: `--rot6d` needs `--chunk`, `--history-steps` needs `--history`. They are passed to `prepare_stats`, both `load_split` calls and the eval-only loads. Older runs read rot6d off and K = 1.
- `evaluate()` used the quaternion action names for every run, which would have measured a 6D run with the wrong names. It now takes `rot6d`. The same goes for both `chunk_baseline_metrics` calls.
- `config.json` recorded `action_dim` without rot6d. Fixed: 9 with 6D.
- `results.csv` gets `rot6d` and `history_steps`.
- Skip-offset runs now log `action_output_loss_kuka_pose` / `..._ori` (L_pos, L_rot) as metrics in `history.csv`, as in state-only A4.

These already worked unchanged:
- the WM state target (joint angles: rot6d does not touch it; group-minmax only renormalises it);
- `--state-skip`, the glitch thresholds and copy_state / copy_frame;
- the timeline and the augmentation;
- the WM's action input (9-D through `build_model`).

**Evaluation parity.** `look_phase_a.py` now rebuilds `train.py` runs: frames from the cache, `build_model`, and `evaluate()`'s exact prediction loop with the run's batch size. For state-only runs it uses `train_state_only.py`'s batch of 1024. Every saved `chunk/*` and `copycat/*` key is recomputed and compared, so M2, B1 and K4 are measured by the same code on the same 17,692 val pairs.
- L_pos is comparable across all three: position is the same, and option C does not depend on the norm.
- **L_rot of M2 is in quaternion units, so it is not comparable** with B1 and K4.

**Confounds.**
- B1 vs K4 differs in more than the image: the CNN's capacity (59.3 M parameters vs 59 k), the augmentation, and the unused WM branch.
- B1 vs M2 differs in three settings at once (each one tested on the state-only actor in Phase A).
- One seed, with new initial weights.
- **Parameters:** 59,268,891, which is M2 + 57,504.
  - The actor gets 55 more input rows (anchor +2, history +53), +14,080, and a wider head (16 × 9 instead of 16 × 7), +8,224.
  - The WM branch (weight 0) gets +35,200 for the same 55 extra rows: the action input +2 and the history +53.

**Checks before the run** [M]:
- Flags off:
  - `check_eval_unchanged compare pre-refactor` → **UNCHANGED** (39 / 51 / 51 keys, 0 differences);
  - M2 re-evaluated (`--eval-only`, GPU): **85/86** keys exactly equal, the last (`next_image_mse`) within 1.6·10⁻¹³ (summation order).
- `look_phase_a`:
  - on M2: **51/51** saved `chunk/*` / `copycat/*` keys exactly reproduced, in 5 min including the 146,609 train pairs through the CNN;
  - on K4: **51/51** exactly reproduced, with the numbers of the A5 table.
- B1 smoke (`smoke-b1`: M2's flags + the three, 2 episodes):
  - exit 0, untrained actor = a_n(t−1) exactly (first val batch);
  - inputs: image (224, 224, 3), state 8, language 512, action 9, anchor 9, history 68; action_output (16, 9); `chunk/kuka_pose.ori_deg` keys (6D names); 59,268,891 parameters;
  - in `history.csv`, ⅓ L_pos + ⅔ L_rot = the total loss within 6·10⁻⁸ (train 5·10⁻⁷). The per-output `val_action_output_loss` differs from both by 0.37 % on these 573 pairs, because Keras logs it as a mean of batch means and the last batch is smaller. On the full val split (553 batches) that effect is negligible;
  - `look_phase_a` on the smoke run: 51/51 keys exactly reproduced.
- **Eval-only on `smoke-b1`:** ~10⁻⁷ differences from `val_metrics.json`, and two eval-only runs differ from each other by the same size. With `TF_DETERMINISTIC_OPS=1` two runs are bit-identical. So this is GPU non-determinism (the convolution algorithm chosen per process), not the code path.
- CLAUDE.md full-option `train.py` smoke: exit 0.

### Results: Phase B1 (`...-wmoff-abs-skipoff-l1-aug-actavg-rot6d-gminmax-histk4-val1000-seed0`)

`look_phase_a.py --runs <M2> <B1> <K4> --labels M2 B1 K4` (each run rebuilt on its own val pairs, 17,692, the same for all three) → `outputs/analysis/phase_a/M2_B1_K4.json`. [M]

**Reproduction note.**
- K4 reproduced **51/51** saved `chunk/*` / `copycat/*` keys exactly.
- M2 and B1 reproduced **0/51** exactly, but within 8·10⁻⁷ and 1.4·10⁻⁶ relative. The analysis ran without a pinned GPU, so this is GPU non-determinism (cuDNN algorithm choice per process), as measured before the run (12-10). Earlier, on a pinned GPU, M2 gave 51/51.
- The recomputed means equal the saved ones (rel diff 0.0000). These differences are far below every effect discussed below. [M]

| (17,692 val pairs) | M2 (old setup) | **B1** | K4 (state-only) | B1 vs K4 | B1 vs M2 |
|---|---|---|---|---|---|
| mm mean / step 1 / step 8 / step 16 | 1.4415 / 0.0860 / 1.3600 / 2.8386 | **1.3934 / 0.0706 / 1.3067 / 2.7718** | 1.4046 / 0.0720 / 1.3166 / 2.8033 | −0.8 / −1.9 / −0.8 / −1.1 % | −3.3 / −17.9 / −3.9 / −2.4 % |
| deg mean / step 1 / step 8 / step 16 | 0.3795 / 0.0151 / 0.3600 / 0.7260 | **0.3659 / 0.0119 / 0.3469 / 0.7024** | 0.3667 / 0.0115 / 0.3472 / 0.7031 | −0.2 / +3.5 / −0.1 / −0.1 % | −3.6 / −21.2 / −3.6 / −3.3 % |
| × stand-still mm mean / step 1 / step 16 | 0.522 / 0.221 / 0.587 | 0.504 / 0.181 / 0.573 | 0.508 / 0.185 / 0.580 | | |
| × stand-still deg mean / step 1 / step 16 | 0.682 / 0.170 / 0.739 | 0.658 / 0.134 / 0.715 | 0.659 / 0.130 / 0.716 | | |
| mm all steps p99 / p99.9 / max | 8.49 / 15.84 / 29.36 | 8.19 / 15.64 / 30.07 | 8.35 / 15.74 / 29.75 | | |
| mm step 16 p99.9 | 21.14 | 20.50 | 22.57 | −9 % | |
| deg all steps p99 / p99.9 / max | 4.20 / 7.94 / 13.40 | 4.10 / 7.83 / 13.79 | 4.17 / 7.94 / 14.02 | | |
| deg step 1 p99.9 / max | 0.882 / 4.45 | 0.642 / 3.35 | 0.623 / 3.05 | worse | much better |
| copycat pos / rot | 0.848 / 0.669 | 0.833 / 0.675 | 0.855 / 0.672 | | |
| final val L_pos / L_rot / all | 0.3362 / 0.7891* / 0.5950* | 0.3202 / 0.4645 / 0.4164 | 0.3231 / 0.4631 / 0.4164 | −0.9 / +0.3 / **0.0 %** | L_pos −4.8 % |
| train / val loss at the best check (val ÷ train) | 0.560 / 0.595 (1.063)* | 0.401 / 0.416 (1.038) | 0.399 / 0.416 (1.045) | | |
| best check (epochs) | 146 (31.9) | 122 (26.6) | 165 (36.0) | | |

\* M2 is a quaternion run. Its L_rot, total loss and train/val losses are in quaternion option-C units and are not comparable with B1 / K4. Its L_pos is comparable: position is the same in both, and option C does not depend on the norm.

**START/STOP groups** (A5's masks). B1 vs K4, mm / deg; × stand-still mm at step 16:

| Quadrant (pairs) | mean | step 16 | × ss mm step 16 (K4 → B1) |
|---|---|---|---|
| still→still (7,288) | −0.5 / −1.6 % | −1.7 / −1.8 % | 1.030 → 1.012 |
| START (1,558) | −0.2 / +0.3 % | +0.2 / +0.7 % | 0.667 → 0.668 |
| **STOP** (1,558) | **−2.2** / +0.8 % | **−3.7** / +1.0 % | **1.033 → 0.995** |
| moving→moving (7,288) | −0.8 / −0.2 % | −1.0 / −0.1 % | 0.489 → 0.484 |

**In five lines**

- **The hypothesis is not supported overall.** With the Phase A setup, the image adds nothing measurable. The final val loss is identical (0.4164 vs 0.4164), and the means are within R0's seed spread (−0.8 % mm vs 0.9 %, −0.2 % deg vs 0.3 %); rotation at step 1 is even 3.5 % worse. [M]
- **The prediction holds only for position at STOP, as a one-seed hint.** STOP is where B1 gains most (−2.2 % mm mean, −3.7 % at step 16), and B1 is the first model below stand-still there at step 16 (× ss 0.995 vs 1.033). Rotation at STOP is slightly worse, and it is one subgroup of 1,558 pairs with one seed. [M]
- **The outcome is the pre-registered surprise "B1 ≈ K4 → B2".** The "more memorisation" branch is ruled out: B1 overfits slightly less (val ÷ train 1.038 vs 1.045) and peaks earlier (27 vs 36 epochs). [M]
- **The Phase A setup transfers to the image model:** B1 vs M2 −3.3 % mm, −3.6 % deg, −18 % / −21 % at step 1, much smaller step-1 rotation tails (max 4.45 → 3.35°), L_pos −4.8 %. [M]
- **Observation, M2 ≈ N1 and B1 ≈ K4.** M2 (1.4415 mm / 0.3795°) sits on N1 (1.4431 / 0.3787), and B1 sits on K4. N1 differs from M2 in rot6d and the norm, so the pairing is approximate. At both setups, the image model lands on the state-only actor of a similar setup: the from-scratch CNN trained by imitation alone adds no information over the state. [M] One reason may be that 409 demonstrations are too few for imitation alone to learn useful visual features. [H]

**Decision (12-11):** B1 answers the question negatively for a from-scratch encoder. **Next: B2 = B1's exact setup with a pretrained, frozen Keras Applications encoder (ResNet50 first)**, WM still off, augmentation kept, the backbone's global average pooling for the actor. It tests whether the from-scratch encoder was the bottleneck. The WM question stays separate (Phase C). No seeds yet.

### Phase B2: pretrained frozen encoder (plan, decided 2026-12-11)

**Run** = B1's exact setup (Phase A's K4 actor setup + image, R1-C + L1, WM off through weights 0, `--augment`, `--state-skip`, seed 0) with the from-scratch CNN replaced by **ResNet50, ImageNet weights, frozen** (`--encoder resnet50 --freeze-encoder`). Compared with B1 and K4.

**My five lines** (written before the run)

| | |
|---|---|
| Question | With good generic visual features, does the image add information to the actor? |
| Hypothesis | B1's encoder learned nothing beyond the state because 409 episodes of imitation are too few; ImageNet features already encode the scene. |
| Prediction | B2 < K4 in mm and deg, with the largest gain at STOP. |
| Surprise | B2 ≈ K4 (the endoscope scene isn't captured by ImageNet features, or the actor can't use them) or B2 > K4 (more overfitting on 2048 features). |
| Change | B1 + `--encoder resnet50 --freeze-encoder` (`--actor-img avg` dropped: see below). |

**The encoder.**
- **Code:** one line in `models/encoders.py` registers ResNet50; the existing `keras_application` does the rest.
- **Preprocessing (inside the encoder):** the pipeline still gives frames in [0, 1], and augmentation acts there, as in B1. Then `Rescaling(255)` → ResNet50's `preprocess_input` ("caffe" mode: RGB → BGR, minus the ImageNet channel means 103.9 / 116.8 / 123.7, no std division), the preprocessing the weights were trained with.
- **BatchNorm frozen three ways:** `backbone.trainable = False`, every BN layer non-trainable, and the backbone called with `training=False`. So BN always uses ImageNet's moving statistics and never updates them.
- **Features:** the 7×7×2048 map is average-pooled to **2048** features (`pooling="avg"`).
- **`actor_img: flat` in B2's `config.json` means these 2048 pooled backbone features.** `--actor-img avg` (M2's pooling of the CNN map) is refused for backbones, because they are already pooled. So "flat" here is a global-average-pooled vector, not a flattened map.

| | K4 | B1 | **B2** |
|---|---|---|---|
| actor input | 85 | 853 (256 img + 512 lang + 85) | **2645** (2048 img + 512 lang + 85) |
| actor parameters (Dense 256 + R1-C head) | 59,024 | 255,632 | **714,384** (677,376 + 37,008) |
| model total / trainable | 59,024 / 59,024 | 59,268,891 / 59,268,891 | **52,125,019 / 28,537,307** |
| encoder | — | simple_cnn, trained | ResNet50, 23,587,712 frozen (0 trainable) |

Of B2's 28.5 M trainable parameters, about 27.8 M are the WM branch at weight 0: no gradient, never changed. Only the actor (714 k) learns.

**Raw features (decided 12-11, option a).** The pooled features enter the actor unnormalised.
- **Stop rule:** if the val features had std > 10 or max > 50, I would stop before launching, and the fix would be a fixed standardisation from train statistics, recorded as a second change.
- **Measured** (`check_frozen_backbone.py`, 573 val frames of the smoke): mean 0.639, std 0.818, max 9.81, 4.8 % exact zeros, no feature always 0. Per-feature std min / median / max 0.0035 / 0.196 / 2.24; per-feature mean up to 6.5.
- **Rule: pass.** The features are non-negative (after ReLU), on a scale close to the state inputs. [M]

**No feature caching.** Augmentation is kept, so every training batch goes through ResNet50.

**Confounds.**
- The actor's capacity: 714 k vs B1's 256 k parameters, 12× K4.
- A smaller Glorot initialisation of the actor's hidden layer (fan_in 2645).
- One seed.

**Checks before the run** [M]:
- `check_eval_unchanged compare pre-refactor` → **UNCHANGED**.
- B2 smoke (`smoke-b2`: B1's flags without `--actor-img avg`, + `--encoder resnet50 --freeze-encoder`; 2 episodes):
  - exit 0, untrained actor = a_n(t−1) exactly;
  - 52,125,019 parameters (28,537,307 trainable), as predicted from the in-memory build;
  - the ImageNet weights downloaded (Keras's public storage, notop file).
- `check_frozen_backbone.py --run smoke-b2`, all OK:
  - the `preprocess_input` layer = `preprocess_input(frames × 255)` bit for bit (range −123.7 … 151.1);
  - 0 trainable backbone variables;
  - all **318** backbone variables (106 BN moving mean / variance) in `best.weights.h5` bit-identical to ImageNet after training.
- `look_phase_a` on the smoke run: saved keys reproduced within 4·10⁻⁵ relative. Two runs of the same analysis differ from each other by the same amount (every reported number within 1.5·10⁻⁴; largest on single-pair tails). So ResNet's evaluation on the GPU is not bit-reproducible (TF32 non-determinism over ~50 convolutions), but the noise is far below the effects compared.
- CLAUDE.md full-option `train.py` smoke: exit 0.
- **Time per batch.** Steady state (200 training batches, batch 32, augmentation on, same GPU, B1's smoke model vs B2's): B2 130–149 ms vs B1 134 ms. Smoke checks of 1000 batches: B2 172.7 s vs B1 144.3 s (1.2×). Both were measured under heavy machine load (load average ~76). The bottleneck is the CPU input pipeline (augmentation), not the frozen ResNet. Expected: B2 ≈ 1.0–1.2× B1, i.e. ~70–80 s per check at B1's conditions (B1: 66.5 s median, 168 checks, 194 min).

### Phase B3a: fine-tuned encoder (plan, decided 2026-12-11)

B2 + one change: the ResNet50 backbone trains, starting from ImageNet, with its own learning rate = 0.1 × lr (3·10⁻⁵ vs 3·10⁻⁴; ACT uses 1·10⁻⁵ vs 1·10⁻⁴, the same 1/10). BatchNorm stays frozen. Same data, flags, augmentation, WM off, seed 0, global average pooling. Run `star-il-resnet50-ft01-latent512-canonq-chunk16-trim-skip-hist-wmoff-abs-skipoff-l1-aug-rot6d-gminmax-histk4-val1000-seed0`.

**In five lines**
- **Question:** does adapting the pretrained encoder help the actor?
- **Hypothesis:** the domain gap (ImageNet vs endoscope) is why frozen features don't help.
- **Prediction:** B3a < B2 and B3a < K4 in mm / deg, most at STOP.
- **Surprise:** B3a ≈ B2 (the encoder is not the bottleneck, e.g. pooling loses position → B3b spatial), or B3a > K4 (overfitting from ~24 M trainable parameters on 409 episodes).
- **Change:** B2 + backbone trainable (BN frozen), backbone LR = 0.1 × LR (`--backbone-lr-ratio 0.1`, no `--freeze-encoder`).

**BatchNorm stays frozen (as ACT's FrozenBatchNorm2d).** Keras BN has two separate switches, and the encoder sets both:
- `layer.trainable = False` (every BN layer, in `keras_application`): gamma and beta are not trainable variables, so they get no update; and since TF 2.0 a non-trainable BN also runs in inference mode (batch statistics are used only `if training and self.trainable`);
- `backbone(x, training=False)`: the moving mean and variance are used and never updated.
Inference-mode BN is the fixed affine map γ·(x − μ)/√(σ² + ε) + β, as FrozenBatchNorm2d. This already held before B3a: without `--freeze-encoder` exactly the 106 conv kernels and biases train (23,481,472 parameters), no BN variable (106,240 parameters). Pitfall: setting `backbone.trainable = True` after the BN loop would re-enable gamma and beta.

**The backbone learning rate.**
- Not by scaling the gradients: Adam divides each update by the gradient's running size, so a gradient × 0.1 gives the same step. The learning rate itself must differ.
- Keras 3's `MultiOptimizer` (two Adams: backbone at 0.1 × lr, the rest at lr), in `run_config.make_optimizer`; `--backbone-lr-ratio 1.0` (the default, every older run) builds the single Adam as before (`check_eval_unchanged`: UNCHANGED).
- The backbone variables are selected by identity, not by Keras' path regex: their paths carry no backbone prefix (`conv1_conv/kernel`).

**Checks (smoke `smoke-b3a`, 2 episodes, GPU 0), all pass.**
- Smoke: exit 0; untrained actor = a_n(t−1) exactly; 52,125,019 parameters, 52,018,779 trainable (B2: 28,537,307); config `backbone_lr_ratio: 0.1`, label `ft-x0.1`. The flag is refused with `--freeze-encoder`, with `simple_cnn` and when ≤ 0.
- `check_frozen_backbone.py` (fine-tuned mode): preprocessing bit-exact; the trainable backbone variables are exactly the 106 conv kernels and biases, all 106 changed from ImageNet; all 212 BN variables (gamma, beta, moving mean / variance) bit-identical.
- `check_fine_tune.py` (new; model A = MultiOptimizer vs model B = one Adam, same weights and batches, deterministic ops):
  - step 1: the backbone moves by exactly 0 in both. The zero-initialised R1-C change layer passes no gradient upstream on the first step (∂L/∂h = Wᵀ·… = 0), so the encoder starts learning on step 2;
  - step 2 (gradients bit-identical in A and B, learning rates 3·10⁻⁵ / 3·10⁻⁴): every one of the 23,481,472 backbone updates satisfies |dA − 0.1·dB| ≤ the float32 storage and Adam rounding; median ratio 0.1000000 (largest update 0.1000033); actor updates A = B bit for bit;
  - after 3 steps: the 16 WM-only variables (27,822,923 parameters) bit-identical (loss weights 0 → zero gradient → Adam update 0), every backbone and actor variable changed, all BN variables unchanged. So B3a trains only actor + backbone.
  - A first version compared dA / dB element by element and failed: an update below one rounding step of its weight reads as 0 or 2 ulps, and weights that start at 0 (the conv biases) are dominated by Adam's own float32 rounding. The test is now the explicit bound.
- `look_phase_a` reproduces the smoke run's saved keys within 4.4·10⁻⁵ (the GPU noise seen in B2); `--eval-only` reproduces its `val_metrics.json` bit for bit (86 of 86 keys).
- CLAUDE.md full-option smoke: exit 0.

**Cost (measured, batch 32, augmentation on, 2 episodes, machine load average ~120).**

| | time per batch | peak GPU memory |
|---|---|---|
| B2 frozen | 170–179 ms | 1.02 GiB |
| fine-tuned, one Adam | 159–179 ms | 3.16 GiB |
| fine-tuned, two Adams ×0.1 | 182 ms | 3.15 GiB |

The run stays CPU-bound (augmentation), so it should take about as long as B2. Memory triples (activations kept for the backward pass, Adam moments for 23.5 M more weights) and still fits; batch 32 unchanged.

**Observation to watch [H].** After the smoke run's 100 steps at 3·10⁻⁵, the pooled features on the same 573 val frames changed a lot: mean 0.64 → 0.089, zeros 4.8 % → 44.6 %, 54 of 2048 features always 0 (B2 smoke: none). Even a small backbone learning rate moves ImageNet's features quickly, here on only 2 episodes. In the real run this could be useful adaptation or a collapse of the features. `check_frozen_backbone` on the finished run gives the same statistics for comparison.

**Confounds.**
- One seed.
- +23.5 M trainable parameters (52.0 M in total, of which 27.8 M are the unused WM branch).
- The per-group learning rate is a second difference from "plain" fine-tuning, but it is fixed by design (ACT's 1/10), not tuned.
- B2 does not run alongside: it was stopped before B3a's launch (below).

**B2's status at B3a's start: stopped by the pre-set rule (12-11).**
- The stop rule (set at check ~20): stop at check 60 if `val_action_output_loss` is still > 0.44. At check 60 it was 0.4474, so the run was stopped manually after 62 checks (≈ 77 min, 74.6 s per check median, 09:09–10:31). There is no `val_metrics.json` or end-of-run config fields; `val_metrics_reeval.json` is the `--eval-only` of its best weights.
- Best check 59: val loss 0.4464, vs B1 0.4239 at the same check (B1's final best 0.4163 at check 122; K4 0.4164).
- Re-evaluated best weights: 1.4436 mm / 0.3807° (B1 1.3934 / 0.3659, K4 1.4046 / 0.3667, M2 1.4415 / 0.3795), × stand-still 0.4602.
- Reading: with frozen ImageNet features the actor is behind both the from-scratch encoder and the state-only actor at the same point of training. The weights are not converged (stopped by rule), so this is "not better within 60 checks", not a final B2 number, and it has not been run through `look_phase_a` (START/STOP groups, tails).
- For B3a this makes B1 / K4 the reference to beat. B2 is the frozen-features reference at an earlier stopping point, not a converged one.

### Results: Phase B2 (`star-il-resnet50-frozen-...-val1000-seed0`)

**Stop rule (pre-registered, at check ~20):** stop at check 60 if `val_action_output_loss` is still > 0.44. At check 60 it was 0.4474 (best 0.4464 at check 59, train 0.4158, val / train 1.073), so the run was stopped after 62 checks (Ctrl-C: no `val_metrics.json`; `--eval-only` gave `val_metrics_reeval.json` from the best weights; `look_phase_a` reads stopped runs from that file and their best check from `history.csv`). The weights are not converged: B2's numbers are "not better within 60 checks", not a final B2.

`look_phase_a.py --runs <B1> <B2> <B3a> <K4>` → `outputs/analysis/phase_a/B1_B2_B3a_K4.json` (17,692 val pairs; saved keys reproduced within 1·10⁻⁵ for the image runs, exactly for K4). Changes vs K4.

| | B1 | B2 | B3a | K4 |
|---|---|---|---|---|
| mm mean | 1.3934 (−0.8 %) | 1.4436 (+2.8 %) | 1.4307 (+1.9 %) | 1.4046 |
| mm step 1 / 8 / 16 | 0.071 / 1.307 / 2.772 | 0.102 (+42 %) / 1.360 / 2.832 | 0.090 (+25 %) / 1.349 / 2.816 | 0.072 / 1.317 / 2.803 |
| deg mean | 0.3659 (−0.2 %) | 0.3807 (+3.8 %) | 0.3830 (+4.4 %) | 0.3667 |
| deg step 1 / 8 / 16 | 0.0119 / 0.347 / 0.702 | 0.0179 (+56 %) / 0.362 / 0.725 | 0.0194 (+69 %) / 0.363 / 0.732 | 0.0115 / 0.347 / 0.703 |
| deg step 1 p99 | 0.111 | 0.133 | 0.230 (2.2×) | 0.106 |
| × stand-still mm / deg | 0.504 / 0.658 | 0.522 / 0.684 | 0.518 / 0.688 | 0.508 / 0.659 |
| copycat pos / rot | 0.833 / 0.675 | 0.803 / 0.640 | 0.812 / 0.626 | 0.855 / 0.672 |
| final val L_pos / L_rot | 0.320 / 0.465 | 0.340 (+5 %) / 0.500 (+8 %) | 0.334 (+3 %) / 0.499 (+8 %) | 0.323 / 0.463 |
| val loss @best (val / train) | 0.4163 (1.038) | 0.4464 (1.073) | 0.4437 (1.054) | 0.4164 (1.045) |
| best check (epochs) / checks run | 122 (26.6) / 168 | 59 (12.9) / 62 stopped | 10 (2.2) / 20 stopped | 165 (36.0) / 211 |

START / STOP groups (mean error, change vs K4):

| group | B1 mm / deg | B2 mm / deg | B3a mm / deg |
|---|---|---|---|
| still → still | −0.5 % / −1.6 % | +1.9 % / +8.1 % | +0.1 % / +3.3 % |
| START | −0.2 % / +0.3 % | +4.2 % / +5.7 % | +0.9 % / +3.4 % |
| STOP | −2.2 % / +0.8 % | −0.7 % / +3.6 % | −1.6 % / +2.1 % |
| moving → moving | −0.8 % / −0.2 % | +3.1 % / +3.1 % | +2.9 % / +4.9 % |

**Features (`check_frozen_backbone`):** B2's backbone is bit-identical to ImageNet (318 variables); its pooled features on 573 val frames: mean 0.64, std 0.82, max 9.8, 4.8 % zeros, no feature always 0.

**Image use (`check_image_use.py`, new; full val pairs, best weights; loss = L1 option C per pair).** Frame t replaced by (b) a frame of a different val episode (fixed seed) or (c) the mean of 4,000 train frames; state, a(t−1) and history unchanged. "Image share" = Σ over the image rows of the first actor Dense layer of mean |w| × the input's std on val, ÷ the same over all inputs except the (zero) language: a rough proxy of how much of the hidden layer's input comes from the image (it ignores correlations and cancellation).

| | (a) real loss | (b) other episode | (c) mean frame | reading (1 %) | image share |
|---|---|---|---|---|---|
| B1 | 0.4164 | +2.4 % (mm +3.1 %, deg +1.6 %) | +2.6 % (mm +2.2 %, deg +1.8 %) | used (a little) | 7 % (256 features) |
| B2 | 0.4465 | +13.7 % (mm +10.6 %, deg +10.5 %) | +34.2 % (mm +23.0 %, deg +34.3 %) | used (heavily) | 74 % (2048 features) |
| B3a | 0.4438 | +13.4 % (mm +11.6 %, deg +11.8 %) | +6.1 % (mm +6.5 %, deg +4.4 %) | used; other ≫ mean | 33 % (2048 features) |

(a) reproduces each run's saved numbers. Caveat for (c) with ResNet: the mean frame is a blurred image that ImageNet features have never seen, so B2's +34 % partly measures how far out of distribution the frozen features go, not only "no scene".

**In five lines (B2)**
- **Question:** with good generic visual features, does the image add information to the actor?
- **Hypothesis: not supported.** ImageNet features did not help: B2 is worse than K4 and B1 (mm +2.8 %, deg +3.8 % vs K4).
- **Prediction: wrong.** B2 > K4 in mm and deg; at STOP only position is slightly better (−0.7 % mm, within noise) and rotation worse (+3.6 %).
- **Surprise: "B2 > K4 (more overfitting on 2048 features)".** The actor relies heavily on the features (74 % of its hidden layer's input; +14 % loss with another episode's frame), but val / train is the highest (1.073) and step 1 is 42–56 % worse: the 2048 global appearance features give the actor an easy route that fits train and does not transfer.
- **Change:** B1 + `--encoder resnet50 --freeze-encoder` (one seed, stopped at check 62 by the pre-registered rule; not converged).

### Results: Phase B3a (`star-il-resnet50-ft01-...-val1000-seed0`)

**Stop rule (added during the run, not pre-registered):** stop when the run memorises: val best ≈ 0.4437 at check 10 (2.2 epochs), then rising (0.446–0.456 over checks 11–20) while train kept falling (0.421 → 0.377 at check 20, below K4's best val 0.416). Stopped after 20 checks (val / train 1.20 at the last check). Final metrics from `--eval-only` of the best weights (check 10). Tables: above.

**Features (`check_frozen_backbone`, fine-tuned mode, best weights):** convolutions changed (106 of 106), BN bit-identical (212 of 212). Pooled features on 573 val frames: mean 0.0096 (ImageNet 0.64), std 0.081, max 4.0, **90.8 % zeros** (ImageNet 4.8 %), **739 of 2048 features always 0** (ImageNet 0). On 4,096 val pairs, 7.6 % of the image inputs have std 0.

Adapted or collapsed? **Adapted into sparse, episode-specific features, not switched off.**
- Not switched off: removing the scene (mean frame) costs +6.1 % loss, so the remaining ~10 % non-zero features carry information the actor uses.
- Episode-specific: a frame of the wrong episode costs twice as much (+13.4 %) as no scene. A confident but wrong scene is worse than a neutral one: the actor reads the image partly as "which demonstration is this", the signature of memorisation, and the val curve agrees (best after 2.2 epochs, then rising).

**In five lines (B3a)**
- **Question:** does adapting the pretrained encoder help the actor?
- **Hypothesis: not supported** at backbone LR 0.1 × lr on 409 episodes: B3a is worse than K4 (mm +1.9 %, deg +4.4 %) and about equal to B2 (mm −0.9 %, deg +0.6 %).
- **Prediction: wrong.** B3a > K4; STOP position −1.6 % (within noise), STOP rotation +2.1 %.
- **Surprise: "B3a > K4 (overfitting from ~24 M trainable parameters on 409 episodes)",** and fast: best after 2.2 epochs; the step-1 rotation tail doubles (p99 0.23° vs 0.11°).
- **Change:** B2 + backbone trainable (BN frozen), backbone LR = 0.1 × lr (one seed, stopped at check 20 by a rule added during the run).

### Phase B so far (12-11)

- **B1 = K4:** the from-scratch CNN (256 pooled features) is used a little (+2.4–2.6 % loss without the real frame, 7 % of the actor's input) and adds nothing measurable over the state-only actor: what it sees, the kinematics already tell.
- **B2 > K4 (overfitting):** frozen ImageNet features dominate the actor's input (74 %) and fit train better than they transfer (val / train 1.073).
- **B3a > K4 (faster memorisation):** fine-tuning turns the features sparse and episode-specific within ~2 epochs; the wrong episode's frame hurts twice as much as no scene.
- Rotation suffers most with ResNet (final val L_rot +8 % for both), and so does step 1 (+25–69 %): the image disturbs the short-horizon prediction the kinematics already do well.
- So far no encoder makes the image add information over K4. With imitation alone, a richer image representation mostly adds a way to recognise the demonstration.

### Phase C1: world model on, image head only (plan, decided 2026-12-11)

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

C1 = B1 (simple_cnn, `--actor-img avg`, the Phase A setup, augmentation, seed 0) + `--w-next-image 1.0`. That is the only difference: the next-state weight stays 0, as in B1. B1 is the WM-off reference; K4 is the state-only bar.

**Run:** `star-il-simplecnn-latent512-canonq-chunk16-trim-skip-hist-wimg1-abs-skipoff-l1-aug-actavg-rot6d-gminmax-histk4-val1000-seed0`

#### C0: measured before choosing the weights (`look_wm_scales.py` → `outputs/analysis/wm_scales/c0.json`)

B1's model with every head on, on 40 train / 8 val episodes (14,839 / 2,728 pairs), two loops of 500 steps:
- **fresh:** B1's start. The actor trains the encoder; each WM head trains only its own layers.
- **b1:** B1's best weights, with only the WM heads training.

"Push" = ‖∂L_k/∂(encoder weights)‖. [M]

| head (units) | start | fresh, 500 steps | b1, 500 steps | copy | constant velocity |
|---|---|---|---|---|---|
| actor (L1, option C) | 0.740 | 0.538 | 0.379 (fixed) | stand-still 0.740 | 0.731 |
| next state (MSE, group-minmax) | 1.12·10⁻⁵ | 1.12·10⁻⁵ | 1.12·10⁻⁵ | **1.12·10⁻⁵** | 1.66·10⁻⁵ |
| next image (MSE, [0, 1]) | 0.111 | 0.027 | 0.027 | 6.6·10⁻⁴ | 1.2·10⁻³ |

| image push ÷ actor push | per training batch, median [p10, p90] | over 20 fixed val batches |
|---|---|---|
| fresh, steps 2–10 | 0.004 | |
| fresh, steps 11–100 | 0.13 [0.008, 0.59] | |
| fresh, steps 401–500 | 0.084 [0.026, 0.27] | 0.61 |
| b1, steps 401–500 | 0.17 [0.09, 0.38] | 1.25 |

- **The state target is endo360 noise under group-minmax:** 99.7 % of B1's full-val next-state loss is the single endo360 dim (copy 1.34·10⁻⁴ vs 6·10⁻⁸ per KUKA dim). For KUKA, constant velocity beats copy by 10×, and the WM gets Δs(t) in its history input. [M]
- **The state head learns nothing beyond copy in 500 steps,** and its push is 2·10⁻⁵ of the actor's (exactly 0 after the fresh loop; dead hidden units are a guess [H]). A push-matched weight would be ≈ 5·10³–5·10⁴, on noise. [M]
- **The image head learns fast** (0.111 → 0.027), but it is still 40× worse than copy_frame. [M]
- **The image share grows with training** (0.004 → 0.08 → 0.17 per batch), and it is 4–7× larger on the averaged gradient than per batch: the actor's gradients cancel more across batches. Adam's momentum averages ≈ 10 batches, so the share that steers lies between the two. [M; the "between" is H]
- **cos(actor, image) on the encoder: −0.28 (fresh) and −0.18 (b1; −0.60 with the decoder untrained).** The image pushes slightly against the actor. [M]
- **On step 1 the encoder's update is 100 % image** for any image weight > 0: the zero-initialised actor and state heads give exactly 0 push, and Adam makes the first step full size. [M for the 0 push]

**Decisions (12-11):**
- **Image weight 1.0** (10× the Open-X default). From C0 this gives a push of ≈ 0.08–0.17 per batch and 0.6–1.25 on the average. The default 0.1 would give ≤ 0.1, which is November's "WM not really on" again.
- **State weight 0.** The head ≈ copy with ≈ 0 push, so training it adds nothing. It returns later with a new target (KUKA only, or a future-state chunk).
- **Fixed weights first, adaptive second.** The November controller (removed in `129aa08`) would drive w_state to its cap on a noise target. It would also start at 0, because the zero-initialised actor gives ‖g_a‖ = 0 at step 1.

#### What is different from November

- **Then:** with Huber the WM was ≈ 0.1 % of the loss and ≤ 0.5 % of the encoder's push. "WM on = WM off" (11-23). The experiment (c) screens with the push held at ρ = 0.1, 0.3 and 1.0 × the actor's (11-26) did not beat 0.548 × stand-still.
- **Now:**
  - the Phase A actor setup (L1 option C, R1-C, rot6d, group-minmax, K = 4);
  - augmentation on frame t and the target t+1;
  - `check_image_use`, which tells scene use from episode memorisation;
  - C0's measured shares;
  - the finding that the state target is endo360 noise.

#### My five lines (written before the run)

| | |
|---|---|
| Question | Does the WM's next-image prediction make the shared encoder useful to the actor? |
| Hypothesis | Predicting the next frame forces the encoder to represent the scene's dynamics, not the episode's look, so the actor can use the image beyond kinematics. |
| Prediction | C1 < B1 and < K4 in mm and degrees, also in the STOP group. `check_image_use`: the "other episode" penalty no larger than the "mean frame" penalty, and the image share of the actor's input does not collapse. |
| Surprise | C1 ≈ B1 (the WM learns but the actor doesn't use it), or C1 > B1 (the image push, at cos −0.2 to −0.3, bends the encoder away from the actor). |
| Change | B1 + `--w-next-image 1.0` (the state weight stays 0). |

**Stop rule (pre-registered):**
- at check 60, val_action_output_loss > 0.44 → stop (B2's rule; B1 was at ≈ 0.424 there);
- also stop on B3a's memorisation signs: val rising for 10 checks while train falls below K4's best val (0.416).

**Decision tree after C1:**
- **(green) The actor improves:** strengthen the WM. Next: future-state chunk → latent prediction → more image steps.
- **(orange) The WM learns, the actor is the same, and image use shifts to scene information:** history dropout, then 2 frames.
- **(purple) The WM learns, the actor is the same, and the image is still an episode ID:** cropping and augmentation, regularisation, latent prediction.
- **(red A) The actor gets worse:** the WM dominates the encoder. Rebalance: a lower image weight, or adaptive.
- **(red B) The WM barely beats its copy baseline:** the target is too easy. Next: future-state chunk, k-step image targets. The state head is already here (C0), which is why it is off in C1.

**After the run:**
- `look_phase_a` (B1 / C1 / K4);
- `check_image_use` on C1, which now also reports the WM's next-image MSE with (b) and (c);
- `look_wm_scales --run <C1> --steps 0`: C1's actual image ÷ actor push and cosine at its best check.

#### Checks before launch (all passed) [M]

| check | result |
|---|---|
| `check_eval_unchanged compare pre-refactor` | UNCHANGED |
| smoke `smoke-c1` (B1's flags + `--w-next-image 1.0`, 2 episodes) | exit 0; untrained actor = a_n(t−1) exactly; val image MSE 0.11 → 0.081 in 50 batches; val next-state loss = copy |
| the state head is not trained | `state_change` kernel and bias exactly 0 in the best weights (as in B1) |
| the image head trains and pushes | the decoder moved; image push on the encoder 0.025 vs actor 0.036 (`look_wm_scales --run smoke-c1 --steps 0`) |
| cost (`smoke-c1` vs B1's config, 200 steady batches, same GPU) | 161 vs 166 ms per batch, peak 1.55 GiB both. With the weight at 0, B1 already ran the decoder forward and backward. Expected time ≈ B1's (≈ 69 s per check) |
| `look_phase_a`, `check_image_use` on `smoke-c1` | run; keys reproduced within 3.2·10⁻⁶ |
| CLAUDE.md full-option smoke | exit 0 |

**Confounds:** one seed. B1 is the only WM-off reference at this setup.

### Phase C2: future-state heads (plan, decided 2026-12-11; weights still open)

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

#### The data: at which horizon is there motion that copy and extrapolation can't predict? (`look_state_horizons.py` → `outputs/analysis/state_horizons/train.json`)

Train split's state table only: 146,609 pairs, B1's group-minmax stats and keep ranges. Noise per dim is median |second difference| / (0.6745 √6); the floor N = √(2 Σ σ²) is the size of ‖s(t+i) − s(t)‖ from noise alone. [M]

**KUKA joints (7 dims): smooth, almost noise-free** (N = 5·10⁻⁵ rad, quantum 4·10⁻⁷).

| horizon i | median move (rad) | SNR = move ÷ N | constant velocity ÷ N | MSE: constant velocity ÷ copy |
|---|---|---|---|---|
| 1 | 4.7·10⁻⁴ | 9.5 | 3.1 | 0.09 |
| 2 | 9.4·10⁻⁴ | 19 | 7.7 | 0.10 |
| 4 | 1.8·10⁻³ | 37 | 18 | 0.14 |
| 8 | 3.5·10⁻³ | 71 | 47 | 0.26 |
| 16 | 6.7·10⁻³ | 136 | 114 | 0.46 |

**endo360 (1 dim): a quantised needle-driver joint** (quantum 6.06·10⁻⁴ rad), still in 84 % of the steps. It is not in the action (the 9-D KUKA pose).

| horizon i | pairs that move | move when it moves: median / p90 (rad) | MSE: constant velocity ÷ copy | copy MSE from the top 1 % of pairs |
|---|---|---|---|---|
| 1 | 16 % | 4.2·10⁻³ / 1.5·10⁻² | 2.1 | 71 % |
| 4 | 32 % | 4.8·10⁻³ / 2.8·10⁻² | 3.8 | 44 % |
| 8 | 42 % | 4.8·10⁻³ / 4.4·10⁻² | 5.0 | 36 % |
| 16 | 56 % | 2.4·10⁻³ / 6.6·10⁻² | 6.6 | 30 % |

- **KUKA:** at i = 1–2, constant velocity from Δs(t) removes ≈ 90 % of the MSE, and the WM gets Δs(t) as an input. That is why C0's one-step target had nothing to learn. From i ≈ 4 there is motion that extrapolation can't predict; at i = 16 it leaves 46 % of the copy MSE (≈ 114 noise units). [M]
- **endo360:** copy is the best rule at every horizon; it moves in bursts. Its future can come only from the scene or the history, never from a(t). [M; that the scene helps is H]

#### Decisions (12-11, all the recommended options)

1. The WM's action input stays a(t) (not the true future chunk, which would make KUKA ≈ IK of the given poses).
2. Two heads: KUKA and endo360.
3. L1 on the option-C-style offsets (ŝ − s)·F_s, the same as the actor (`STATE_CHUNK_LOSS`).
4. F_s by the actor's chunk rule, max(median, 0.25 × mean). For endo360 the floor sets the scale at every step; `check_state_chunk` lists which steps.
5. All 16 steps.
6. At the episode end the last state is repeated (val pairs unchanged: 0 clamped pairs at k = 16 in the smoke's 2 episodes; the hand check covers the clamp).
7. The weights are chosen after measuring each head's push (C2-0).
8. The base is decided after C1.

#### Code (`NEW (C2):` markers)

| file | change |
|---|---|
| `data.py` | `compute_state_chunk_scale`, `state_chunk_factor`, `state_chunk_outputs` / `future_output_name`, `state_chunk_targets` (clamp), `load_split(state_chunk=)`, `get_pairs` adds one target per group |
| `swm.py` | section E: one head per group (Dense(128, relu) → zero-initialised Dense(k·d_g) → ÷F_s → + s_n(t) of the group), built after the decoder with named, seeded layers; the one-step state head stays |
| `run_config.py` | `run_state_chunk`, the heads' L1 losses and weights in `loss_weights`, `prepare_stats(state_chunk=)` |
| `train.py` | `--state-chunk k`, `--w-state-groups g=w,...` (every group once, ≥ 0, refused alone); the untrained heads checked = s_n(t) before training; copy / constant-velocity lines in the logs |
| `pipeline.py` | the target keys from `get_pairs` (were three fixed ones) |
| `evaluation.py`, `visualization.py` | outputs read by name / position, so extra outputs don't break them |
| `metrics.py` | `state_chunk_metrics`: per group and horizon, model / copy / constant velocity in L1 and raw units, on moving pairs too |
| `look_wm_scales.py` | any set of heads; `--state-chunk k` adds the heads to B1's model (C2-0) |
| new `check_state_chunk.py` | scale, targets, untrained copy, head independence, loss |

#### Checks [M]

| check | result |
|---|---|
| `check_eval_unchanged compare pre-refactor` (after every edit) | UNCHANGED |
| `check_state_chunk --run smoke-c2b` | ALL OK: scale = the hand recomputation exactly; 538 target rows = the hand loop, none from another episode; untrained = s_n(t) exactly; noise on one head leaves every other output bit-identical; compiled loss = metrics L1 (rel 2·10⁻⁸) |
| smoke `smoke-c2b` (C1's flags + `--state-chunk 16 --w-state-groups kuka_joint_pos=0.3,endo360_joint_pos=0.3`) | exit 0; untrained heads = s_n(t) and actor = a_n(t−1) exactly; per-head losses and their lines logged |
| `--eval-only` on `smoke-c2b` | largest difference 1.2·10⁻¹¹ |
| `look_phase_a`, `check_image_use` on `smoke-c2b` | run |
| CLAUDE.md full-option smoke; six misuse cases of the flags | exit 0; all refused before a folder is made |

#### C2-0 (`look_wm_scales --state-chunk 16` → `outputs/analysis/wm_scales/c2-0.json`): the heads' hidden ReLUs die

Same protocol as C0 (40 / 8 episodes, 500 steps). [M]

| head | fresh: val loss start → end | b1: val loss start → end | copy / constant velocity | b1, steps 401–500: push ÷ actor per batch |
|---|---|---|---|---|
| KUKA (L1) | 0.398 → 0.398 | 0.398 → **0.298** | 0.398 / 0.214 | 2.2 [1.3, 3.5]; cos with the actor +0.37 |
| endo360 (L1) | 4.305 → 4.305 | 4.305 → 4.305 | 4.31 / 5.93 | 0 |

- In fresh mode both heads' push falls to **exactly 0** after ≈ 10 steps, and in b1 mode the endo360 head's does too.
- Active hidden units (out of 128) in a 100-step fresh loop: endo360 127 → 29 → 1 → 0 at steps 0 / 5 / 20 / 100; KUKA 127 → 122 → 70 → 5. The old one-step state head ends at 0 / 128. This turns C0's "state push exactly 0" [H: dead units] into **[M]**.
- The hidden layers read ≈ 50,773 inputs (mostly the flat encoder map). With Adam each weight moves by ≈ lr per step, so a pre-activation can move by roughly fan-in × lr × |x| in one step, far more than its initial size (≈ 0.03). One push in the wrong direction switches every unit off for good. [H for the mechanism; the deaths are M]
- The decoder's `latent` loses half its units (508 → 241 of 512) but keeps learning. [M]

**Open decision before C2:**
- a fix for the dead units: the heads read the pooled encoder features (256, the actor's `avg`) instead of the flat map, or LeakyReLU, or a smaller learning rate for the heads;
- then C2-0 again, then the weights.

### Results: Phase C1 (`...-wimg1-abs-skipoff-l1-aug-actavg-rot6d-gminmax-histk4-val1000-seed0`)

Tags: **[M]** = measured on my files, **[H]** = hypothesis (not tested).

**Analyses:**
- `look_phase_a.py --runs <B1> <C1> <K4>` → `outputs/analysis/phase_a/B1_C1_K4.json`. The same 17,692 val pairs; B1 and C1 reproduce their saved keys within 3·10⁻⁶, K4 exactly.
- `check_image_use.py --run <C1>`.
- `look_wm_scales.py --run <C1> --steps 0` → `outputs/analysis/wm_scales/C1.json`.

C1 ran to the end: 210 checks, best at check 164 (35.8 epochs), 221 min. The stop rule did not fire: check 60 was 0.4220 < 0.44. [M]

#### The actor [M]

Changes vs B1 / vs K4; R0's 3-seed spread is ≈ 0.9 % in mm and 0.3 % in degrees.

| | B1 | C1 | K4 | C1 vs B1 | C1 vs K4 |
|---|---|---|---|---|---|
| mm mean | 1.3934 | 1.3887 | 1.4046 | −0.3 % | −1.1 % |
| mm step 1 / 8 / 16 | 0.0706 / 1.307 / 2.772 | 0.0701 / 1.304 / 2.766 | 0.0720 / 1.317 / 2.803 | −0.7 / −0.2 / −0.2 % | |
| mm p99 / p99.9, all steps | 8.19 / 15.64 | 8.13 / 15.06 | 8.35 / 15.74 | −0.7 / −3.7 % | −2.6 / −4.3 % |
| deg mean | 0.3659 | 0.3654 | 0.3667 | −0.1 % | −0.4 % |
| deg step 1 / 8 / 16 | 0.0119 / 0.347 / 0.702 | 0.0119 / 0.347 / 0.700 | 0.0115 / 0.347 / 0.703 | 0 / 0 / −0.4 % | |
| deg p99, all steps | 4.10 | 4.01 | 4.17 | −2.2 % | −3.7 % |
| × stand-still mm / deg | 0.504 / 0.658 | 0.502 / 0.657 | 0.508 / 0.659 | | |
| copycat position / rotation | 0.833 / 0.675 | 0.845 / 0.701 | 0.855 / 0.672 | | |
| train / val loss at best | 0.401 / 0.416 | 0.388 / 0.416 | 0.399 / 0.416 | | |
| val ÷ train | 1.038 | 1.072 | 1.045 | | |
| final val L_pos / L_rot | 0.320 / 0.465 | 0.320 / 0.464 | 0.323 / 0.463 | | |
| best check (epochs) | 122 (26.6) | 164 (35.8) | 165 (36.0) | | |

START/STOP groups (median splits of past and future 16-step motion), C1 vs B1:

| group (pairs) | mm mean | deg mean | deg step 16 |
|---|---|---|---|
| still → still (7,288) | +1.0 % | +2.3 % | +3.7 % |
| START (1,558) | −1.3 % | +0.7 % | +0.2 % |
| STOP (1,558) | −0.0 % | **−2.2 %** (−1.5 % vs K4) | −2.5 % |
| moving → moving (7,288) | −0.5 % | −0.3 % | −0.8 % |

#### Does the actor use the image? (`check_image_use`, loss change when frame t is replaced) [M]

| | B1 (WM off) | C1 (WM on) |
|---|---|---|
| another val episode's frame | +2.4 % | **+8.8 %** (mm +12.0 %, deg +7.4 %) |
| the mean train frame | +2.6 % | **+7.3 %** (mm +9.3 %, deg +6.2 %) |
| reading (1 % threshold) | used, weakly | used (carries information) |
| image share of the actor's first Dense (Σ mean \|w\| × std over the rows) | 7 % | **17 %** |

- **The WM made the actor lean on the image:** without it the loss rises 7–9 % instead of 2–3 %, and the image's share of the input more than doubled. [M]
- **It looks like scene use, not an episode ID.** The wrong-episode penalty is only a little larger than the mean-frame penalty (ratio 1.2). For B3a's memorisation it was 13.4 vs 6.1 % (ratio 2.2). [M for the ratios; "scene" is H]
- **But it substitutes rather than adds:** the actor depends on the image more while its accuracy is unchanged. What it reads from the image, it could also get from the state and history. [H, consistent with the two measurements]

#### The world model [M]

| | value | copy frame | constant velocity |
|---|---|---|---|
| val next-image MSE at the best check | 0.00245 (B1, untrained: 0.102) | 0.00066 | 0.0012 |
| next-image MSE, another episode's frame / the mean frame | 0.0973 (+3,866 %) / 0.0638 (+2,500 %) | | |
| push on the encoder, image ÷ actor (over 20 fixed val batches) | 0.079 (C0 predicted 0.6–1.25) | | |
| cos(actor, image) on the encoder | −0.17 | | |
| next-state MSE (weight 0) | = copy (1.70·10⁻⁵) | | |

- **The image head learns but stays 3.7× worse than copying the frame** (2× worse than constant velocity), as in November (≈ 4×). Through the 512-unit bottleneck it does not reproduce the frame's detail. [M; the bottleneck as the cause is H]
- **Its push at the best check is ≈ 8× smaller than C0 predicted.** C0 measured after 500 steps, while the decoder was still improving fast; by check 164 its gradient has shrunk. [M for the numbers; the reason is H]
- C2-0 found that the decoder's `latent` layer loses about half its ReLU units early on (fresh loop: 508 → 241 of 512). Not measured in C1 itself. [M in C2-0; for C1, H]

#### In five lines

| | |
|---|---|
| Prediction (C1 < B1 and < K4 in mm and degrees, also at STOP) | **Not supported.** The means differ by ≤ 1 seed spread (mm −0.3 % vs B1, −1.1 % vs K4; deg −0.1 / −0.4 %). The STOP rotation (−2.2 %) and the tails (p99.9 mm −3.7 %) are one-seed hints. |
| Secondary (scene use; image share does not collapse) | **Holds.** The image share is 7 % → 17 %; penalty ratio 1.2 (no episode ID). |
| Surprise | **"C1 ≈ B1" in part:** the WM learns and the actor uses the image, but gains nothing from it. Not "C1 > B1": the negative cosine did not hurt the actor. |
| Decision tree | **Orange:** the WM learns, the actor is the same, and image use shifted to scene information. Pre-registered next: history dropout, then 2 frames. |
| Confounds | One seed. The best check is later than B1's (164 vs 122), with a larger train/val gap (1.072 vs 1.038). |

#### Decision

To be made: history dropout on C1 (the pre-registered orange step), C2 on C1 (after the dead-ReLU fix), or seeds 1 and 2 of C1 and B1.

### Phase C1b: does C1's image overlap the history? (2×2 eval test, plan, decided 2026-12-12)

An eval-only test of the C1 reading "the image replaces the history, it adds nothing", before choosing between history dropout and C2. No training. Runs: B1, C1 (image) and K4 (state-only, history only). Best weights, the same 17,692 val pairs.

For each image run, four conditions (`check_image_use.py --zero-history`):

| | real frame | mean train frame |
|---|---|---|
| **real history** | (a) baseline | (c) as in C1's results |
| **history = 0** | (d) new | (e) new |

K4: only (a) and (d). Per condition: the actor loss (option C, per pair), mm and degrees; for (a) and (d) also per START/STOP group.

Two numbers per run:
- **history penalty** = d/a − 1: what the actor loses without the motion history;
- **image penalty without history** = e/d − 1, against the image penalty with history, c/a − 1.

| | |
|---|---|
| Question | Does C1's image carry motion information that overlaps the history? |
| Hypothesis | The WM put motion information into the encoder's features, so C1's actor can partly fall back on the image when the history is missing. |
| Prediction (overlap) | C1's image penalty is clearly larger without history (e/d − 1 > c/a − 1 = +7.3 %), and C1's history penalty is smaller than B1's (by ≥ 1 point). |
| Surprise | No overlap: C1's image penalty is about the same with or without history, and C1 and B1 lose the same from zeroing it. |
| Change | None in training: the history input set to 0 at evaluation. |

**Limits, stated in advance:**
1. History = 0 is an in-distribution input: in these units it means "no motion in the last 4 steps", seen at window starts. The test asks "what if the robot had been still?", so STOP-like predictions get more likely; hence the START/STOP groups.
2. A negative result is weak: the actor never trained without history, so it may not use the image's motion information even if it is there. A smaller history penalty in C1 is evidence of overlap; an equal one does not prove there is none (only history dropout in training can settle that).

**What follows:** overlap → history dropout on C1 is likely to work, it goes first. No overlap → C2 moves up.

### Results: Phase C1b (2×2 frame × history, eval only)

`check_image_use.py --zero-history` on B1, C1 and K4 (run in parallel on three GPUs) → `outputs/analysis/history_overlap/<run>.json`. Trust: (a) equals each run's saved numbers (C1 loss 0.4158, mm 1.3887); C1's (c) reproduces the saved +7.32 % (the same mean frame); groups 7288 / 1558 / 1558 / 7288 as in `look_phase_a`. [M]

| | B1 (WM off) | C1 (WM on) | K4 (state-only) |
|---|---|---|---|
| (a) real frame, real history: loss / mm / deg | 0.4164 / 1.393 / 0.366 | 0.4158 / 1.389 / 0.365 | 0.4164 / 1.405 / 0.367 |
| (c) mean frame, real history | 0.4272 / 1.424 / 0.372 | 0.4462 / 1.518 / 0.388 | – |
| (d) real frame, history = 0 | 0.8005 / 2.781 / 0.556 | 0.8033 / 2.784 / 0.558 | 0.8006 / 2.780 / 0.556 |
| (e) mean frame, history = 0 | 0.8052 / 2.790 / 0.558 | 0.8149 / 2.820 / 0.567 | – |
| **history penalty** d/a − 1 (loss / mm / deg) | +92.3 / +99.6 / +51.8 % | **+93.2 / +100.5 / +52.8 %** | +92.3 / +97.9 / +51.8 % |
| **image penalty with history** c/a − 1 | +2.6 / +2.2 / +1.8 % | +7.3 / +9.3 / +6.2 % | – |
| **image penalty without history** e/d − 1 | +0.6 / +0.3 / +0.5 % | **+1.4 / +1.3 / +1.6 %** | – |

History penalty per group, (a) → (d), mm / deg (the three runs agree within 2 points):

| group | B1 | C1 | K4 |
|---|---|---|---|
| still → still | +19.6 / +9.8 % | +20.4 / +10.8 % | +18.7 / +9.1 % |
| START | +66.4 / +43.9 % | +68.5 / +43.0 % | +66.9 / +44.2 % |
| STOP | +30.4 / +36.6 % | +30.0 / +39.8 % | +27.4 / +38.1 % |
| moving → moving | +134.6 / +58.5 % | +135.8 / +59.6 % | +132.5 / +58.4 % |

- **Without history, all three models land at the same point: stand-still.** (d) is 2.78 mm / 0.556° for B1, C1 and K4, and stand-still on these pairs is 2.76 mm / 0.557° (from × stand-still in `look_phase_a`), i.e. ≈ 1.00–1.01 × stand-still. With zero history, the image does not tell any actor that the robot is moving. [M]
- **The image matters less, not more, once the history is gone:** C1's image penalty drops from +7.3 % to +1.4 % (B1: +2.6 → +0.6 %). The image's effect works *together* with the history (it adjusts the motion the history describes), it does not stand in for it. [M for the numbers; "adjusts" is H]
- **C1 loses slightly more than B1 from zeroing the history** (+93.2 vs +92.3 %), the opposite of the predicted smaller penalty. [M]

#### In five lines

| | |
|---|---|
| Prediction (overlap: image penalty larger without history; C1's history penalty ≥ 1 point smaller than B1's) | **Not supported, reversed:** image penalty +7.3 → +1.4 %; C1's history penalty +0.9 points *larger*. |
| Surprise | **"No overlap"**, and stronger than pre-registered: the image's contribution depends on the history being there. |
| Hypothesis (the WM put motion information into the encoder) | Not supported in a form the trained actor can use: without history C1 ≈ B1 ≈ K4 ≈ stand-still. One frame cannot show velocity; what C1's image adds is a correction of the history's motion. [H] |
| Limit (pre-registered) | The actor never trained without history, so motion information in the features it could learn to use is not ruled out; only training (history dropout) can show it. |
| What follows (pre-registered) | No overlap → **C2 moves up**. History dropout stays possible, but its premise (a usable motion signal in one frame) is weakened. |

#### Decision

To be made: C2 first (after the dead-ReLU fix), or history dropout first (code built and checked, see "Phase C1-drop").

### Phase C1-drop: history dropout on the actor (plan, code built 2026-12-12; launch on hold)

The orange step of the C1 decision tree. Code: `--history-dropout p` (`train.py`, `run_history_dropout`), the weight-free layer `HistoryDropout` (`swm.py`) on the **actor's copy** of `history_input` only. In training, on a share p of pairs the whole history vector (68 numbers) becomes 0, with no 1/(1−p) rescale, so 0 keeps meaning "no motion" (as in C1b). The WM keeps the real history; a(t−1) is never dropped; evaluation never drops. Own seed (init_seed + 4000). Decisions: actor only, whole vector, p = 0.3, two runs (C1 + drop and the control B1 + drop).

`check_history_dropout.py` on C1 (p = 0.3 vs C1's p = 0), ALL OK [M]:
- parameter counts identical to C1: 59,268,891 total, all trainable, 0 non-trainable, 28 weight variables. The SeedGenerator's state is not a model weight: not in `model.weights`, not in `best.weights.h5`;
- initial weights bit-identical to C1 (no initialisation confound, unlike A4 / A5);
- C1's `best.weights.h5` loads into both models; with `training=False` the outputs are bit-identical (so `--eval-only`, `check_image_use` and `look_phase_a` rebuild such a run as before);
- `training=True`: each row exactly its input or exactly 0; zeroed share 0.305 (p = 0.3, 3,200 rows); masks differ per batch; two builds with the same seed draw the same masks (each training call takes one draw);
- WM outputs bit-identical with `training=True`; the actor output differs on 33 % of rows;
- untrained actor = a_n(t−1) exactly, also with `training=True`.

| | |
|---|---|
| Question | If the actor sometimes trains without its motion history, does it use the WM-shaped image and become more accurate? |
| Hypothesis | C1's image holds motion or phase information the actor ignores while the history is there. |
| Prediction | C1+drop < C1 and < B1+drop in mm and deg (most at START / STOP). **Interaction** (C1+drop − C1) − (B1+drop − B1) < 0 in mm and in deg: the WM's image helps beyond dropout's regularising effect. In C1b's 2×2, C1+drop's history penalty d/a smaller than B1+drop's. |
| Surprise | Interaction ≈ 0 (C1+drop ≈ B1+drop: no usable motion information in the image), or both worse than C1 / B1 (dropout only hurts the history path). |
| Change | `--history-dropout 0.3` (vs C1; control vs B1). |

Confounds: one seed; R0's seed spread (≈ 0.9 % mm, 0.3 % deg) applies to each of the four terms of the interaction, so |interaction| must clearly exceed it. **On hold:** C1b found no overlap (the image's effect depends on the history), which weakens the premise; see the C1b decision.

### Phase C2: dead-ReLU fix, C2-0 again, weights (decided 2026-12-12)

**Fix (`swm.py` section E):** each future-state head's hidden Dense(128) reads `future_features` = [pooled image (256, the actor's `avg` tensor) | s(t) | a(t) | history] = 341 numbers, instead of the WM features (≈ 50,800, mostly the flat map). The rest of the head is unchanged (zero-initialised change ÷ F_s + s(t)); the new layers are named and weightless, so nothing else is renamed or re-initialised. Checks: `check_eval_unchanged` UNCHANGED; C2 smoke (C1's flags + both heads) exit 0, untrained heads = s_n(t) and actor = a_n(t−1) exactly; `check_state_chunk` ALL OK; CLAUDE.md smoke exit 0. [M]

**C2-0 again** (`look_wm_scales --run <C1> --state-chunk 16 --label c2-0-fix`; 40 / 8 episodes, 500 steps; modes fresh and from C1's best weights; only the actor moves the encoder) → `outputs/analysis/wm_scales/c2-0-fix.json`. `look_wm_scales` now counts live ReLU units (> 0 for at least one pair of a fixed val batch) at steps 0 / 5 / 20 / 100 / 500. [M]

| live units (of 128) | 0 | 5 | 20 | 100 | 500 |
|---|---|---|---|---|---|
| KUKA head, fresh / from C1 | 114 / 115 | 113 / 114 | 112 / 112 | 121 / 102 | **124 / 99** |
| endo360 head, fresh / from C1 | 115 / 114 | 115 / 114 | 115 / 113 | 106 / 115 | **117 / 122** |
| before the fix (fresh, endo360 / KUKA) | 127 / 127 | 29 / 122 | 1 / 70 | 0 / 5 | – |
| decoder `latent` (of 512), fresh / from C1 | 457 / 157 | 454 / 157 | 362 / 157 | 236 / 155 | 112 / 158 |

| val L1 | copy | constant velocity | fresh, end | from C1, end |
|---|---|---|---|---|
| KUKA head | 0.398 | 0.214 | 0.222 | 0.223 |
| endo360 head | 4.305 | 5.93 | **4.07** (−5.4 %) | **4.02** (−6.6 %) |

| push ÷ actor at weight 1 | fresh: val mean / per batch (401–500) | from C1: val mean / per batch | cos with the actor (fresh / C1) |
|---|---|---|---|
| KUKA | 0.93 / 1.66 | 0.54 / 0.20 | +0.25 / +0.09 |
| endo360 | 13.4 / 6.1 | 2.6 / 0.85 | −0.03 / +0.01 |
| image (weight 1.0) | 0.45 / 0.10 | 0.09 / 0.03 | −0.31 / −0.10 |

- **The fix works:** the heads keep ≥ 99 of 128 units and both learn; endo360 beats copy (no simple rule does), KUKA reaches about constant velocity in 500 steps. [M]
- **endo360 at weight 1 would dominate the encoder** (3–13× the actor's push); its loss stays high (noisy, quantised, bursty), so its gradient will not shrink as the image head's did in C1. [M for the push; the "will not shrink" is H]
- The decoder's `latent` loses most of its units in the fresh loop (457 → 112), by the same mechanism (it reads the same ≈ 50,800 features). Not the C2 question; a possible reason the image head stays at ≈ 3.7× copy. [M for the counts; the reason is H]

**Weights (decision):** KUKA 0.5, endo360 0.05: each head's push between ≈ 0.1 and 0.7 × the actor's in both measurements (KUKA 0.47 fresh / 0.27 from C1; endo360 0.67 / 0.13). Image weight 1.0 and state weight 0, as C1 (decision 8: C1 was orange, so C2 = C1 + the heads).

| | |
|---|---|
| Question | Does predicting the 16-step future state (KUKA and endo360) through the shared encoder make the encoder useful to the actor? |
| Hypothesis | endo360's future cannot be copied or extrapolated, and KUKA's needs the start and stop of motions: to predict them, the encoder must represent the task phase, which the actor can use at START / STOP. |
| Prediction | C2 < C1 and < K4 in mm and deg, most at START and STOP. The heads beat their lines on val (endo360 < copy 4.31; KUKA < constant velocity 0.214). In the C1b 2×2, C2's image penalty without history > C1's (+1.4 %): the image carries phase information of its own. |
| Surprise | Heads learn, actor ≈ C1 (the phase information does not reach the actor); endo360 ≈ copy (target too noisy); actor worse than C1 (red A: the heads dominate the encoder). |
| Change | C1 + `--state-chunk 16 --w-state-groups kuka_joint_pos=0.5,endo360_joint_pos=0.05`. |

Stop rule as C1: at check 60, `val_action_output_loss` > 0.44 → stop; and the memorisation signs (val rising for 10 checks while train falls below K4's best val, 0.416). Confounds: one seed; the heads' hidden layers are new weights (seeded, the rest of the initial weights as C1). Runs in parallel with C1-drop (C1 + drop, B1 + drop): three runs share the CPU (augmentation), so each may be slower than C1's 221 min.
