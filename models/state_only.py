"""State-only actor (E2): the actor branch of swm.py without the image (and the zero language).

Question it answers: does the image encoder add information over the robot state?
On STAR-IL the state is the joint angles and the action the end-effector pose, so
state -> action is close to forward kinematics and needs no image at all.

NEW (B): the same actor head as the history runs, minus the image: optional action chunk
(E8) and history input [Δs(t), Δa(t-1)] / scale (data.py D3). Defaults give the old E2 model.
NEW (absolute): --absolute skip | direct, the chunk as absolute z-scored actions a_n(t+i).
NEW (A4): --split-paths, one hidden path per action group (position / orientation), joined
before R1-C's ÷F and skip.
"""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

HIDDEN = 256   # same width as the actor head in swm.py (section C)
ABSOLUTE = ("skip", "direct", "skip-offset")   # NEW (absolute): R1, R2, R1-C
Z_LOSS = ("skip", "direct")   # trained on the z-scored absolute chunk; skip-offset: on R0's offsets
TANH_CLIP = 1e-6   # NEW (A3b): a_n(t-1) clipped to |a| <= 1 - TANH_CLIP before atanh


class FixedScale(layers.Layer):
    """NEW (absolute, R1-C): x / F with a FIXED (k, action_dim) array F (no weights): turns a
    change in option-C units into z-units (data.chunk_factor: offset_C = Δa_n * F)."""
    def __init__(self, factor, **kwargs):
        super().__init__(**kwargs)
        self.factor = np.asarray(factor, np.float32)

    def call(self, x):
        return x / self.factor


class Bound(layers.Layer):
    """NEW (A3): c * tanh(x / c), a FIXED bound (no weights) on the predicted change in option-C
    units: |output| <= c (= c only where tanh rounds to 1 in float32), and output ~ x for |x| << c (the unbounded head is the c -> inf limit,
    so typical motions pass unchanged and the head's step size is not scaled). 0 -> 0, so the
    zero-initialised head stays stand-still exactly."""
    def __init__(self, c, **kwargs):
        super().__init__(**kwargs)
        self.c = float(c)

    def call(self, x):
        return self.c * keras.ops.tanh(x / self.c)


class TanhSkip(layers.Layer):
    """NEW (A3b): the skip INSIDE a tanh, a FIXED layer (no weights) on the final absolute output:
    â = tanh(atanh(a_n(t-1)) + Δ). Needs actions in (-1, 1) (--norm group-minmax); a_n(t-1) is
    clipped to |a| <= 1 - TANH_CLIP first (safety). Δ = 0 -> â = a_n(t-1) (to float32 rounding),
    so the zero-initialised head is stand-still; dâ/dΔ = 1 - â² (the step shrinks near the edges).
    |â| <= 1 always; strictly < 1 while |atanh(a) + Δ| < ~9 (float32 tanh rounds to 1 beyond)."""
    def call(self, inputs):
        anchor, delta = inputs
        a = keras.ops.clip(anchor, -1.0 + TANH_CLIP, 1.0 - TANH_CLIP)
        return keras.ops.tanh(keras.ops.arctanh(a) + delta)


def offset_loss(factor, base=keras.losses.huber):
    """NEW (absolute, R1-C): R0's loss on an absolute prediction. y_true = a_n(t+i), y_pred =
    â_n(t+i), both z-units; base on (â - a) * F = base on (Δ̂_C - offset_C): a(t-1) cancels.
    The difference is taken BEFORE scaling (two near-equal z-values, then x F). base = an
    element-wise Keras loss with a mean over the last axis (keras.losses.huber: R0's Huber();
    NEW (experiment 3) keras.losses.mae: L1), so the compiled loss = R0's."""
    F = np.asarray(factor, np.float32)
    def loss(y_true, y_pred):
        d = (y_pred - y_true) * F
        return base(keras.ops.zeros_like(d), d)
    loss.__name__ = f"offset_{base.__name__}"
    return loss


def offset_group_loss(factor, dims, base=keras.losses.huber):
    """NEW (A4): offset_loss on the dims of ONE action group only: base on ((â - a) * F)[..., dims],
    the mean over 16 x len(dims). Used as a metric (no gradient): with groups of sizes d_g,
    sum_g (d_g / D) * group loss = offset_loss over all D dims."""
    F = np.asarray(factor, np.float32)
    idx = np.asarray(dims)
    def loss(y_true, y_pred):
        d = keras.ops.take((y_pred - y_true) * F, idx, axis=-1)
        return base(keras.ops.zeros_like(d), d)
    return loss


def check_split_groups(groups, action_dim):
    """NEW (A4): the groups must be contiguous and in order (0..D-1 when concatenated), so that
    joining the paths in group order gives the original dim order."""
    flat = [i for g in groups for i in g]
    if flat != list(range(action_dim)):
        raise ValueError(f"--split-paths needs contiguous groups in dim order, got {groups}")


def build_state_only_actor(state_dim, action_dim, hidden=HIDDEN, action_chunk=None,
                           history_dim=0, absolute=None, chunk_factor=None, bound=None,
                           tanh_output=False, split_groups=None):
    # NEW (B): action_chunk = k -> k offsets from a(t-1), shape (k, action_dim), as swm.py (E8);
    #   history_dim = len(h(t)) = K * (state_dim + action_dim) -> one more Input, appended LAST to
    #   the actor's concat (the order of swm.py). 0 / None: the old E2 graph, unchanged.
    # NEW (absolute): a_n(t-1) is one more Input ("anchor_input"), in the concat after the state
    #   and before h(t), for both options (so R1 and R2 differ ONLY in the skip below):
    #   "skip"   (R1): a_n(t+i) = a_n(t-1) + Δ̂_i, the last Dense zero-initialised (kernel AND
    #                  bias), so the untrained model is stand-still exactly;
    #   "direct" (R2): the last Dense outputs a_n(t+i) itself (default init, as the offset head).
    #   "skip-offset" (R1-C): as "skip", but the zero-initialised Dense outputs the change in
    #                  option-C units (R0's head) and FixedScale divides it by chunk_factor F
    #                  (required) before the skip: a_n(t+i) = a_n(t-1) + Δ̂_C / F. Trained on
    #                  R0's loss, Huber((â - a) * F) = Huber(Δ̂_C - offset_C): same units as R0.
    #   None: the graphs above, unchanged.
    # NEW (A3) bound = c (needs "skip-offset"): the change in option-C units goes through
    #   Bound(c) = c * tanh(z / c) BEFORE FixedScale and the skip. None: R1-C's head, unchanged.
    # NEW (A3b) tanh_output (needs "skip-offset", not with bound): the skip inside a tanh on the
    #   final output, TanhSkip: â = tanh(atanh(a_n(t-1)) + Δ̂_C / F) instead of a_n(t-1) + Δ̂_C / F.
    #   The head, FixedScale, the loss and the target are R1-C's. False: R1-C, unchanged.
    # NEW (A4) split_groups = the action groups (needs "skip-offset", not with bound / tanh_output):
    #   one path per group g, Dense(hidden, relu) on ALL inputs -> zero-initialised
    #   Dense(k * d_g) -> (k, d_g); the paths' changes are joined in group order (= the original
    #   dim order, checked) to (k, action_dim), then R1-C's ÷F and + a_n(t-1) once, exactly as
    #   the shared head (element (i, d) = a_n(t-1)_d + Δ_id / F_id either way). None: unchanged.
    if history_dim < 0:
        raise ValueError(f"history_dim must be >= 0, got {history_dim}")
    if absolute is not None and (absolute not in ABSOLUTE or action_chunk is None):
        raise ValueError(f"absolute must be one of {ABSOLUTE} and needs action_chunk, "
                         f"got {absolute!r} with action_chunk={action_chunk}")
    if absolute == "skip-offset" and chunk_factor is None:
        raise ValueError("absolute='skip-offset' needs chunk_factor (data.chunk_factor(stats))")
    if bound is not None and (absolute != "skip-offset" or not bound > 0):   # NEW (A3)
        raise ValueError(f"bound needs absolute='skip-offset' (option-C units) and c > 0, "
                         f"got bound={bound!r}, absolute={absolute!r}")
    if tanh_output and (absolute != "skip-offset" or bound is not None):   # NEW (A3b)
        raise ValueError(f"tanh_output needs absolute='skip-offset' and no bound, "
                         f"got absolute={absolute!r}, bound={bound!r}")
    if split_groups is not None:   # NEW (A4)
        if absolute != "skip-offset" or bound is not None or tanh_output:
            raise ValueError(f"split_groups needs absolute='skip-offset' and no bound / tanh_output, "
                             f"got absolute={absolute!r}, bound={bound!r}, tanh_output={tanh_output}")
        check_split_groups(split_groups, action_dim)
    state_input = keras.Input(shape=(state_dim,), name="state_input")
    anchor = ([keras.Input(shape=(action_dim,), name="anchor_input")]      # NEW (absolute)
              if absolute else [])
    history = ([keras.Input(shape=(history_dim,), name="history_input")]   # NEW (B)
               if history_dim > 0 else [])

    # the actor head of swm.py section C, fed with the state only (+ a(t-1)) (+ h(t))
    extra = anchor + history
    x = layers.Concatenate()([state_input] + extra) if extra else state_input
    if split_groups is not None:   # NEW (A4): one hidden path per action group, then R1-C's skip
        changes = []
        for g, dims in enumerate(split_groups):
            h = layers.Dense(hidden, activation="relu", name=f"path{g}_hidden")(x)
            c = layers.Dense(action_chunk * len(dims), kernel_initializer="zeros",
                             bias_initializer="zeros", name=f"path{g}_change")(h)
            changes.append(layers.Reshape((action_chunk, len(dims)), name=f"path{g}_reshape")(c))
        delta = layers.Concatenate(axis=-1, name="action_change")(changes)   # (k, D), dim order
        delta = FixedScale(chunk_factor, name="offset_to_z")(delta)
        repeated = layers.RepeatVector(action_chunk, name="anchor_repeat")(anchor[0])
        action_output = layers.Add(name="action_output")([repeated, delta])
        return keras.Model(inputs=[state_input] + extra, outputs=action_output,
                           name="state_only_actor")
    a_x = layers.Dense(hidden, activation="relu")(x)
    if action_chunk is None:
        action_output = layers.Dense(action_dim, name="action_output")(a_x)
    elif absolute in ("skip", "skip-offset"):
        # NEW (absolute, R1 / R1-C): Δ̂ = zero-initialised Dense; a(t-1) repeated k times and added
        a_x = layers.Dense(action_chunk * action_dim, kernel_initializer="zeros",
                           bias_initializer="zeros", name="action_chunk")(a_x)
        delta = layers.Reshape((action_chunk, action_dim), name="action_change")(a_x)
        if bound is not None:   # NEW (A3): |change| < c, in option-C units
            delta = Bound(bound, name="change_bound")(delta)
        if absolute == "skip-offset":   # R1-C: option-C units -> z-units
            delta = FixedScale(chunk_factor, name="offset_to_z")(delta)
        repeated = layers.RepeatVector(action_chunk, name="anchor_repeat")(anchor[0])
        if tanh_output:   # NEW (A3b): the skip inside the tanh
            action_output = TanhSkip(name="action_output")([repeated, delta])
        else:
            action_output = layers.Add(name="action_output")([repeated, delta])
    else:
        # NEW (B): one Dense for the whole chunk, then (k, action_dim); same names as swm.py.
        # R2 ("direct") uses exactly this head: only its input (a(t-1)) and target differ
        a_x = layers.Dense(action_chunk * action_dim, name="action_chunk")(a_x)
        action_output = layers.Reshape((action_chunk, action_dim), name="action_output")(a_x)

    inputs = [state_input] + extra if extra else state_input   # old E2: a single tensor
    return keras.Model(inputs=inputs, outputs=action_output, name="state_only_actor")


def build_from_config(cfg, state_dim, action_dim, chunk_factor=None, groups=None):
    """NEW (absolute): the state-only actor of a saved run, from its config.json (the same call
    as scripts/train_state_only.py). Runs saved before an option get its default (off).
    chunk_factor: data.chunk_factor of the run's own stats; used only by "skip-offset".
    NEW (A4) groups: stats["action_chunk"]["groups"] of the run's own stats; needed only by
    --split-paths runs (older runs: off)."""
    split = cfg.get("split_paths", False)
    if split and groups is None:
        raise ValueError("a --split-paths run needs groups (stats['action_chunk']['groups'])")
    return build_state_only_actor(
        state_dim, action_dim, cfg.get("hidden", HIDDEN), action_chunk=cfg.get("chunk"),
        # NEW (history steps): K lags of [Δs, Δa]; runs saved before the option: K = 1
        history_dim=(state_dim + action_dim) * cfg.get("history_steps", 1) if cfg.get("history", False) else 0,
        absolute=cfg.get("absolute"), chunk_factor=chunk_factor,
        bound=cfg.get("bound"),   # NEW (A3): runs saved before the option: None (unbounded)
        tanh_output=cfg.get("tanh_output", False),   # NEW (A3b): older runs: off (R1-C's Add)
        split_groups=groups if split else None)      # NEW (A4): older runs: off
