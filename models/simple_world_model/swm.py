"""Actor-world model adapted from Open-X to Open-H."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from models.encoders import build_encoder
from models.state_only import FixedScale   # NEW (Phase 2): the R1-C head's ÷F (no weights)

IMG_H, IMG_W = 224, 224
LANG_DIM = 512
LATENT_DIM = 512   # NEW: size of the bottleneck
WM_MIXER_KERNEL = 7   # NEW (1c): depthwise kernel of the WM ConvMixer blocks (7 x 7 of the 14 x 14 map)


class HistoryDropout(layers.Layer):
    """NEW (C1-drop): in training, per pair with probability `rate`, the WHOLE history vector
    becomes 0; otherwise it passes unchanged. No 1/(1-rate) rescale (unlike keras Dropout): 0 keeps
    its meaning "no motion in the last K steps", the same input as at window starts and in the
    C1b eval test. Not in training (evaluation, inference): the identity. No weights; its
    SeedGenerator state is not a model weight (not saved, not counted), and a rebuild with the
    same seed draws the same masks."""
    def __init__(self, rate, seed, **kwargs):
        super().__init__(**kwargs)
        self.rate = float(rate)
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, x, training=False):
        if not training:
            return x
        keep = keras.random.uniform((keras.ops.shape(x)[0], 1), seed=self.seed_generator) >= self.rate
        return x * keras.ops.cast(keep, x.dtype)

# CHANGED: state_dim / action_dim have no default; pass data.feature_dims(root)
def build_actor_world_model(state_dim, action_dim, img_h=IMG_H, img_w=IMG_W, lang_dim=LANG_DIM,
                            latent_dim=LATENT_DIM, encoder="simple_cnn",
                            freeze_encoder=False, unfreeze_last_n=0, delta_factor=None,
                            action_chunk=None, state_skip=False, state_layers=1, init_seed=0,
                            wm_mixer_blocks=0, history_dim=0, absolute=None, chunk_factor=None,
                            actor_img="flat", state_chunk=None, history_dropout=0.0):
    # NEW (E7): delta_factor = data.state_delta_factor(stats) -> the state head predicts the
    #   change f (in Δ/scale units) and next_state = state + delta_factor * f; None = original
    # NEW (E8): action_chunk = k -> the actor predicts k offsets from a(t-1), shape (k, action_dim)
    # NEW (1a): state_skip=True -> next_state = state + Dense(s_x), the Dense zero-initialised, so
    #   the untrained model is exactly copy_state; same loss (MSE) and targets as the original
    # NEW (1b): state_layers = K hidden Dense(128, relu) layers in the state head; 1 = original;
    #   init_seed (the run's --seed) seeds the K-1 extra layers' initialisers
    # NEW (1c): wm_mixer_blocks = D residual ConvMixer blocks on the encoder map, read by the WM
    #   branch only (both heads); 0 = original. Each block starts as the identity.
    # NEW (history): history_dim = len(h(t)) = state_dim + action_dim -> one more Input,
    #   history_input = [Δs(t), Δa(t-1)] / scale (data.py D3), appended LAST to the actor's and
    #   the WM's Concatenate; 0 = original. No new layer: the first Dense of the actor, the first
    #   Dense of the state head and the latent Dense get history_dim more input rows. Glorot's
    #   limit depends on fan_in, so those three kernels start different from 1a; every other
    #   weight starts identical (each initialiser draw takes one seed, whatever its shape).
    # NEW (Phase 2): absolute="skip-offset" -> the state-only R1-C actor head (state_only.py):
    #   anchor_input = a_n(t-1) is one more Input, in the ACTOR's concat after the language and
    #   before h(t) (the order of state_only.py); the zero-initialised Dense outputs the change in
    #   option-C units, FixedScale divides it by chunk_factor F (required), and a_n(t-1) is added
    #   back: action_output = a_n(t+i) = a_n(t-1) + Δ̂_C / F, so the untrained actor is exactly
    #   stand-still. Needs action_chunk. The WM branch is unchanged (action_input = a(t), no
    #   anchor). The zeros initialiser draws no seed, so the layers created after it (WM, decoder)
    #   start different from a run without the option. None = the graphs above, unchanged.
    # NEW (M2): actor_img="avg" -> the actor reads the global average of the encoder map (256 per
    #   image) instead of the 50,176 flat features; the WM branch keeps the flat map. No weights,
    #   so no draw from the initialiser sequence. "flat" = the graphs above, unchanged.
    if history_dim < 0:
        raise ValueError(f"history_dim must be >= 0, got {history_dim}")
    # NEW (C1-drop): history_dropout = p > 0 -> HistoryDropout(p) on the ACTOR's copy of the
    #   history only (the WM's Concatenate keeps the real history); a(t-1) is never dropped.
    #   0 = the graphs above, unchanged. Its own seed (init_seed + 4000): no draw from the
    #   global initialiser sequence, so every initial weight is as without it.
    if not 0.0 <= history_dropout < 1.0:
        raise ValueError(f"history_dropout must be in [0, 1), got {history_dropout}")
    if history_dropout > 0 and history_dim == 0:
        raise ValueError("history_dropout needs the history input (history_dim > 0)")
    # NEW (C2): state_chunk = {"factor": F_s (k, state_dim), "outputs": [(name, dims)]}
    #   (data.state_chunk_factor / state_chunk_outputs) -> one future-state head per state group,
    #   s_n(t+1..t+k), built like the R1-C actor head; None = no such head (every older run).
    #   The one-step state head stays as it is (its loss weight decides whether it trains).
    if actor_img not in ("flat", "avg"):
        raise ValueError(f"actor_img must be 'flat' or 'avg', got {actor_img!r}")
    if actor_img == "avg" and encoder != "simple_cnn":
        raise ValueError(f"actor_img='avg' needs the spatial map of simple_cnn, not {encoder!r}")
    if absolute not in (None, "skip-offset"):
        raise ValueError(f"absolute must be None or 'skip-offset', got {absolute!r}")
    if absolute and (action_chunk is None or chunk_factor is None):
        raise ValueError("absolute='skip-offset' needs action_chunk and chunk_factor "
                         "(data.chunk_factor(stats))")
    if state_skip and delta_factor is not None:
        raise ValueError("state_skip and delta_factor are two different state heads: choose one")
    if state_layers < 1:
        raise ValueError(f"state_layers must be >= 1, got {state_layers}")
    if wm_mixer_blocks < 0:
        raise ValueError(f"wm_mixer_blocks must be >= 0, got {wm_mixer_blocks}")
    if wm_mixer_blocks > 0 and encoder != "simple_cnn":
        # Keras Applications backbones return pooling="avg": no spatial map left (step 6)
        raise ValueError(f"wm_mixer_blocks needs the spatial map of simple_cnn, not {encoder!r}")
    # --- A: inputs ---
    image_input = keras.Input(shape=(img_h, img_w, 3), name="image_input")
    state_input = keras.Input(shape=(state_dim,), name="state_input")
    language_input = keras.Input(shape=(lang_dim,), name="language_input")
    action_input = keras.Input(shape=(action_dim,), name="action_input")
    anchor = ([keras.Input(shape=(action_dim,), name="anchor_input")]       # NEW (Phase 2)
              if absolute else [])
    history =([keras.Input(shape=(history_dim,), name="history_input")]   # NEW (history)
               if history_dim > 0 else [])

    # --- B: visual encoder (CHANGED: chosen by name; "simple_cnn" = the original 4 convs) ---
    encoded_img = build_encoder(encoder, image_input, freeze_encoder, unfreeze_last_n)
    feat_h, feat_w = img_h // 16, img_w // 16          # CHANGED: computed, not hard-coded 14
                                                       # (decoder start: 4 x2 upsamplings back to img size)

    # --- C: actor branch (sizes only) ---
    img_for_actor = encoded_img
    if actor_img == "avg":
        # NEW (M2): flat (feat_h * feat_w * C) -> map (feat_h, feat_w, C) -> mean over the positions (C)
        C = encoded_img.shape[-1] // (feat_h * feat_w)
        x = layers.Reshape((feat_h, feat_w, C), name="actor_map")(encoded_img)
        img_for_actor = layers.GlobalAveragePooling2D(name="actor_gap")(x)
    actor_history = history
    if history_dropout > 0:   # NEW (C1-drop): the actor's copy only
        actor_history = [HistoryDropout(history_dropout, seed=init_seed + 4000,
                                        name="actor_history_dropout")(history[0])]
    actor_features = layers.Concatenate()(
        [img_for_actor, state_input, language_input]
        + anchor + actor_history)   # NEW (Phase 2): + a_n(t-1); NEW (history): + h(t)
    a_x = layers.Dense(256, activation="relu")(actor_features)
    if action_chunk is None:
        action_output = layers.Dense(action_dim, name="action_output")(a_x)
    elif absolute:
        # NEW (Phase 2): the R1-C head, as state_only.py (same layer names): Δ̂_C zero-initialised,
        #   ÷F to z-units, + a_n(t-1) repeated k times
        a_x = layers.Dense(action_chunk * action_dim, kernel_initializer="zeros",
                           bias_initializer="zeros", name="action_chunk")(a_x)
        delta = layers.Reshape((action_chunk, action_dim), name="action_change")(a_x)
        delta = FixedScale(chunk_factor, name="offset_to_z")(delta)
        repeated = layers.RepeatVector(action_chunk, name="anchor_repeat")(anchor[0])
        action_output = layers.Add(name="action_output")([repeated, delta])
    else:
        # NEW (E8): one Dense for the whole chunk, then (k, action_dim); same name for the loss
        a_x = layers.Dense(action_chunk * action_dim, name="action_chunk")(a_x)
        action_output = layers.Reshape((action_chunk, action_dim), name="action_output")(a_x)

    # --- D: world-model branch ---
    wm_img = encoded_img
    if wm_mixer_blocks > 0:
        # NEW (1c): the flat encoder output back to its map (feat_h, feat_w, C), D blocks, flat again.
        #   Original ConvMixer: x = BN(gelu(Depthwise(x))) + x ; x = BN(gelu(Pointwise(x))).
        #   Here the residual wraps the WHOLE block, y = x + Pointwise(relu(Depthwise(x))), with
        #   Pointwise zero-initialised (kernel and bias): every block starts as y = x, so the
        #   untrained model equals the D = 0 model exactly (like 1a for the state). No
        #   normalisation and no activation after the addition, so nothing breaks that identity.
        #   Every new layer has an explicit name (Keras auto-names per class: an unnamed Reshape
        #   would rename the decoder's) and no draw from the global initialiser sequence
        #   (Depthwise: own seeded Glorot, as in 1b; biases and Pointwise: zeros).
        n_pos = feat_h * feat_w
        if encoded_img.shape[-1] % n_pos != 0:
            raise ValueError(f"encoder output {encoded_img.shape[-1]} is not a "
                             f"{feat_h} x {feat_w} x C map")
        C = encoded_img.shape[-1] // n_pos
        x = layers.Reshape((feat_h, feat_w, C), name="wm_map")(encoded_img)
        
        for i in range(wm_mixer_blocks):
            h = layers.DepthwiseConv2D(
                WM_MIXER_KERNEL, padding="same", activation="relu",
                depthwise_initializer=keras.initializers.GlorotUniform(seed=init_seed + 2000 + i),
                name=f"wm_mixer_dw_{i}")(x)                                   # 1. move: each channel, 7×7 neighbourhood
            h = layers.Conv2D(
                C, 1, kernel_initializer="zeros", bias_initializer="zeros",
                name=f"wm_mixer_pw_{i}")(h)                                   # 2. combine channels, starts at 0
            x = layers.Add(name=f"wm_mixer_add_{i}")([x, h])                  # 3. residual: x + correction
        wm_img = layers.Flatten(name="wm_flat")(x)
    
    wm_features = layers.Concatenate()(
        [wm_img, state_input, language_input, action_input]   # 1c: wm_img (actor: encoded_img)
        + history)                                             # NEW (history): + h(t)

    s_x = layers.Dense(128, activation="relu")(wm_features)
    # NEW (1b): deeper state head. Keras draws initial weights in layer-creation order from one
    #   global sequence, and these layers are created before the image decoder: with default
    #   initialisers they would shift the decoder's initial weights. Their own seeded Glorot
    #   (bias zeros, no randomness) keeps every other layer's init identical to K = 1.
    for i in range(1, state_layers):
        s_x = layers.Dense(128, activation="relu", name=f"state_hidden_{i}",
                           kernel_initializer=keras.initializers.GlorotUniform(
                               seed=init_seed + 1000 + i))(s_x)
    if state_skip:
        # NEW (1a): skip connection in normalised units; only this output layer starts at zero
        #   (bias is zero by default), so at initialisation next_state = state_input exactly
        delta = layers.Dense(state_dim, kernel_initializer="zeros", name="state_change")(s_x)
        next_state_output = layers.Add(name="next_state_output")([state_input, delta])
    elif delta_factor is None:
        next_state_output = layers.Dense(state_dim, name="next_state_output")(s_x)
    else:
        # NEW (E7): skip connection; delta_factor is a fixed constant, not trained
        f = layers.Dense(state_dim, name="state_delta")(s_x)
        k = np.asarray(delta_factor, dtype="float32")
        next_state_output = layers.Add(name="next_state_output")(
            [state_input, layers.Lambda(lambda x: x * k, name="delta_to_state")(f)])

    # latent_dim=None -> original decoder: the big Dense reads wm_features directly
    #   (~2.5 billion weights, ~40 GB GPU memory to train).
    # latent_dim=512  -> bottleneck z first (~52 million weights in this part).
    if latent_dim is None:
        dec_in = wm_features
    else:
        dec_in = layers.Dense(latent_dim, activation="relu", name="latent")(wm_features)

    dec = layers.Dense(feat_h * feat_w * 256, activation="relu")(dec_in)
    dec = layers.Reshape((feat_h, feat_w, 256))(dec)
    dec = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")(dec)
    dec = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(dec)
    dec = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(dec)
    next_image_output = layers.Conv2DTranspose(
        3, 3, strides=2, padding="same", activation="sigmoid",
        name="next_image_output")(dec)

    # --- E: NEW (C2) future-state heads, one per state group ---
    # Each: Dense(128, relu) on the heads' features -> zero-initialised Dense(k x d_g) (the change in
    # option-C units) -> (k, d_g) -> ÷F_s (FixedScale, no weights) -> + s_n(t) of the group
    # repeated k times. So the untrained head is copy (s_n(t) at every step) exactly.
    # Built AFTER the decoder, every layer named, the hidden Dense with its own seeded Glorot and
    # the rest zeros: no draw from the global initialiser sequence and no auto-name change, so
    # every other layer starts exactly as without the heads.
    future_outputs = []
    if state_chunk is not None:
        F_s = np.asarray(state_chunk["factor"], np.float32)
        k = F_s.shape[0]
        # NEW (C2, dead-ReLU fix): the heads read [pooled image | s(t) | a(t) | history], not the
        #   WM features (fan-in ~50,800, mostly the flat map: C2-0 found every hidden unit dead
        #   within ~100 steps). The pooled image is the actor's avg tensor when it exists, else
        #   the backbone's pooled output, else a named average of the encoder map. Named layers
        #   only: nothing else is renamed or re-initialised.
        if actor_img == "avg" or encoder != "simple_cnn":
            pooled = img_for_actor   # actor_avg: 256; a backbone: already pooled
        else:
            C = encoded_img.shape[-1] // (feat_h * feat_w)
            pooled = layers.GlobalAveragePooling2D(name="future_gap")(
                layers.Reshape((feat_h, feat_w, C), name="future_map")(encoded_img))
        future_features = layers.Concatenate(name="future_features")(
            [pooled, state_input, action_input] + history)
        for gi, (name, dims) in enumerate(state_chunk["outputs"]):
            if list(dims) != list(range(dims[0], dims[-1] + 1)):
                raise ValueError(f"state group {name}: dims {dims} are not contiguous")
            h = layers.Dense(128, activation="relu", name=f"{name}_hidden",
                             kernel_initializer=keras.initializers.GlorotUniform(
                                 seed=init_seed + 3000 + gi))(future_features)
            d = layers.Dense(k * len(dims), kernel_initializer="zeros", bias_initializer="zeros",
                             name=f"{name}_change")(h)
            d = layers.Reshape((k, len(dims)), name=f"{name}_change_steps")(d)
            d = FixedScale(F_s[:, dims], name=f"{name}_to_norm")(d)
            # s_n(t) of the group: named, weightless layers (state as a column, crop the group's
            #   rows, back to a vector), so no auto-named slicing layer appears
            s_g = layers.Reshape((len(dims),), name=f"{name}_anchor")(
                layers.Cropping1D((dims[0], state_dim - 1 - dims[-1]), name=f"{name}_crop")(
                    layers.Reshape((state_dim, 1), name=f"{name}_state_cols")(state_input)))
            repeated = layers.RepeatVector(k, name=f"{name}_anchor_repeat")(s_g)
            future_outputs.append(layers.Add(name=name)([repeated, d]))

    return keras.Model(
        inputs=[image_input, state_input, language_input, action_input] + anchor + history,
        outputs=[action_output, next_state_output, next_image_output] + future_outputs,
        name="actor_world_model")

