"""State-only actor (E2): the actor branch of swm.py without the image (and the zero language).

Question it answers: does the image encoder add information over the robot state?
On STAR-IL the state is the joint angles and the action the end-effector pose, so
state -> action is close to forward kinematics and needs no image at all.

NEW (B): the same actor head as the history runs, minus the image: optional action chunk
(E8) and history input [Δs(t), Δa(t-1)] / scale (data.py D3). Defaults give the old E2 model.
NEW (absolute): --absolute skip | direct, the chunk as absolute z-scored actions a_n(t+i).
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


def build_state_only_actor(state_dim, action_dim, hidden=HIDDEN, action_chunk=None,
                           history_dim=0, absolute=None, chunk_factor=None, bound=None,
                           tanh_output=False):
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
    state_input = keras.Input(shape=(state_dim,), name="state_input")
    anchor = ([keras.Input(shape=(action_dim,), name="anchor_input")]      # NEW (absolute)
              if absolute else [])
    history = ([keras.Input(shape=(history_dim,), name="history_input")]   # NEW (B)
               if history_dim > 0 else [])

    # the actor head of swm.py section C, fed with the state only (+ a(t-1)) (+ h(t))
    extra = anchor + history
    x = layers.Concatenate()([state_input] + extra) if extra else state_input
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


def build_from_config(cfg, state_dim, action_dim, chunk_factor=None):
    """NEW (absolute): the state-only actor of a saved run, from its config.json (the same call
    as scripts/train_state_only.py). Runs saved before an option get its default (off).
    chunk_factor: data.chunk_factor of the run's own stats; used only by "skip-offset"."""
    return build_state_only_actor(
        state_dim, action_dim, cfg.get("hidden", HIDDEN), action_chunk=cfg.get("chunk"),
        # NEW (history steps): K lags of [Δs, Δa]; runs saved before the option: K = 1
        history_dim=(state_dim + action_dim) * cfg.get("history_steps", 1) if cfg.get("history", False) else 0,
        absolute=cfg.get("absolute"), chunk_factor=chunk_factor,
        bound=cfg.get("bound"),   # NEW (A3): runs saved before the option: None (unbounded)
        tanh_output=cfg.get("tanh_output", False))   # NEW (A3b): older runs: off (R1-C's Add)
