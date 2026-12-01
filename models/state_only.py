"""State-only actor (E2): the actor branch of swm.py without the image (and the zero language).

Question it answers: does the image encoder add information over the robot state?
On STAR-IL the state is the joint angles and the action the end-effector pose, so
state -> action is close to forward kinematics and needs no image at all.

NEW (B): the same actor head as the history runs, minus the image: optional action chunk
(E8) and history input [Δs(t), Δa(t-1)] / scale (data.py D3). Defaults give the old E2 model.
NEW (absolute): --absolute skip | direct, the chunk as absolute z-scored actions a_n(t+i).
"""
from tensorflow import keras
from tensorflow.keras import layers

HIDDEN = 256   # same width as the actor head in swm.py (section C)
ABSOLUTE = ("skip", "direct")   # NEW (absolute): R1, R2


def build_state_only_actor(state_dim, action_dim, hidden=HIDDEN, action_chunk=None,
                           history_dim=0, absolute=None):
    # NEW (B): action_chunk = k -> k offsets from a(t-1), shape (k, action_dim), as swm.py (E8);
    #   history_dim = len(h(t)) = state_dim + action_dim -> one more Input, appended LAST to
    #   the actor's concat (the order of swm.py). 0 / None: the old E2 graph, unchanged.
    # NEW (absolute): a_n(t-1) is one more Input ("anchor_input"), in the concat after the state
    #   and before h(t), for both options (so R1 and R2 differ ONLY in the skip below):
    #   "skip"   (R1): a_n(t+i) = a_n(t-1) + Δ̂_i, the last Dense zero-initialised (kernel AND
    #                  bias), so the untrained model is stand-still exactly;
    #   "direct" (R2): the last Dense outputs a_n(t+i) itself (default init, as the offset head).
    #   None: the graphs above, unchanged.
    if history_dim < 0:
        raise ValueError(f"history_dim must be >= 0, got {history_dim}")
    if absolute is not None and (absolute not in ABSOLUTE or action_chunk is None):
        raise ValueError(f"absolute must be one of {ABSOLUTE} and needs action_chunk, "
                         f"got {absolute!r} with action_chunk={action_chunk}")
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
    elif absolute == "skip":
        # NEW (absolute, R1): Δ̂ = zero-initialised Dense; a(t-1) repeated k times and added
        a_x = layers.Dense(action_chunk * action_dim, kernel_initializer="zeros",
                           bias_initializer="zeros", name="action_chunk")(a_x)
        delta = layers.Reshape((action_chunk, action_dim), name="action_change")(a_x)
        repeated = layers.RepeatVector(action_chunk, name="anchor_repeat")(anchor[0])
        action_output = layers.Add(name="action_output")([repeated, delta])
    else:
        # NEW (B): one Dense for the whole chunk, then (k, action_dim); same names as swm.py.
        # R2 ("direct") uses exactly this head: only its input (a(t-1)) and target differ
        a_x = layers.Dense(action_chunk * action_dim, name="action_chunk")(a_x)
        action_output = layers.Reshape((action_chunk, action_dim), name="action_output")(a_x)

    inputs = [state_input] + extra if extra else state_input   # old E2: a single tensor
    return keras.Model(inputs=inputs, outputs=action_output, name="state_only_actor")


def build_from_config(cfg, state_dim, action_dim):
    """NEW (absolute): the state-only actor of a saved run, from its config.json (the same call
    as scripts/train_state_only.py). Runs saved before an option get its default (off)."""
    return build_state_only_actor(
        state_dim, action_dim, cfg.get("hidden", HIDDEN), action_chunk=cfg.get("chunk"),
        history_dim=state_dim + action_dim if cfg.get("history", False) else 0,
        absolute=cfg.get("absolute"))
