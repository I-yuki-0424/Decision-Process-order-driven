"""W2: small tokenised block-causal world model of the Craftax-Classic symbolic observation (TASK-20261223-046 E1;
design: docs/experiments/2026-12-22_phase1_recovery/REDESIGN_PROPOSAL.md section 3, report: ../2026-12-23_predictor_ab_oracle_limits/E1_W2.md).

One step = 83 tokens: 63 map cells, 12 inventory, 4 intrinsics, direction, light, sleep, action. Each layer: attention among all tokens
of the step, causal attention of each token position over the steps of the window (at most CTX, same episode only), MLP. Every token
predicts its own next value in parallel; reward and end are read from the action token plus the latch episode memory of model v3
(mem_log_step / mem_states / outputs_loss of src/pipeline/epa_dyna.py). No game knowledge: only the env's observation format is used.

Causality: the outputs for step t depend on observations and actions up to and including t of the running episode, and on the memory, which holds
transitions before t of the same episode. A step's own next observation, reward and end are targets only.

A sequence is a dict of integer arrays with leading axes (B, S): block (63,), mob (32,) packed bits, inv (12,), intr (4,), tail (6,) float
[direction one-hot, light, sleep] (the format of src/pipeline/epa_translog.py), act (), done (). Params are nested dicts of arrays.
"""
import jax
import jax.numpy as jnp
import optax

from src.model.epa_policies import N_ACT
from src.pipeline.epa_dyna import MAPD, NB, NCELL, NINT, NINV, NM, NV, REW_BINS, RH, _ap, _dense, mem_states, outputs_loss

CTX, DIM, HEADS, LAYERS, MEM = 16, 128, 4, 3, 64
NTOK = NCELL + NINV + NINT + 4        # 83
ACT_TOK = NTOK - 1
PARTS = ("block", "mob", "inv", "intr", "tail")


def _ln_init(d):
    return {"s": jnp.ones((d,)), "b": jnp.zeros((d,))}


def _ln(p, x):
    x = x - x.mean(-1, keepdims=True)
    return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5) * p["s"] + p["b"]


def init_token_model(key, dim=DIM, layers=LAYERS, mem_dim=MEM):
    k = iter(jax.random.split(key, 32 + 6 * layers))
    emb = lambda *shape: 0.5 * jax.random.normal(next(k), shape)
    out = (2.0 * 3 * layers) ** -0.5      # smaller residual outputs at the start
    attn = lambda: {"ln": _ln_init(dim), "qkv": _dense(next(k), dim, 3 * dim), "o": _dense(next(k), dim, dim, out)}
    gate = _dense(next(k), 128, mem_dim, 0.1)
    gate["b"] -= 6.0                      # as in init_model version 3: gates start almost closed
    return dict(
        emb=dict(block=emb(NB, dim), mob=emb(NM, dim), inv=emb(NV, dim), intr=emb(NV, dim), dir=emb(4, dim), light=_dense(next(k), 1, dim),
                 sleep=emb(2, dim), act=emb(N_ACT, dim), pos=emb(NTOK, dim), time=emb(CTX, dim)),
        layers=[dict(space=attn(), time=attn(), mlp=dict(ln=_ln_init(dim), i=_dense(next(k), dim, 4 * dim), o=_dense(next(k), 4 * dim, dim, out)))
                for _ in range(layers)],
        ln=_ln_init(dim),
        head=dict(map=_dense(next(k), dim, NB + NM, 0.1), inv=_dense(next(k), dim, NV, 0.1), intr=_dense(next(k), dim, NV, 0.1),
                  dir=_dense(next(k), dim, 4, 0.1), light=_dense(next(k), dim, 1, 0.1), sleep=_dense(next(k), dim, 1, 0.1)),
        rh={"in": _dense(next(k), dim + mem_dim, RH), "ev": _dense(next(k), RH, 1, 0.1), "val": _dense(next(k), RH, 2 * REW_BINS.shape[0], 0.1),
            "done": _dense(next(k), RH, 1, 0.1)},
        mem={"map": _dense(next(k), MAPD, 64), "in": _dense(next(k), 2 * 64 + 2 * 22 + N_ACT, 128), "gate": gate})


def unpack_mob(packed):
    return jnp.unpackbits(packed, axis=-1, count=NCELL * NM).reshape(packed.shape[:-1] + (NCELL, NM)).astype(jnp.float32)


def to_obs(o):
    """Integer parts -> the env's 1345-d float observation (counts as count / 10)."""
    lead = o["block"].shape[:-1]
    grid = jnp.concatenate([jax.nn.one_hot(o["block"], NB), unpack_mob(o["mob"])], -1).reshape(lead + (MAPD,))
    return jnp.concatenate([grid, o["inv"] / 10.0, o["intr"] / 10.0, o["tail"]], -1).astype(jnp.float32)


def targets(o):
    """Integer parts -> the target dict of epa_dyna._split_obs."""
    count = lambda x: jnp.minimum(x, NV - 1).astype(jnp.int32)
    return dict(block=o["block"].astype(jnp.int32), mob=unpack_mob(o["mob"]), inv=count(o["inv"]), intr=count(o["intr"]),
                dir=jnp.argmax(o["tail"][..., :4], -1), light=o["tail"][..., 4], sleep=o["tail"][..., 5])


def _attend(p, x, mask=None):
    """Self-attention over axis -2 of x (..., L, D); mask broadcastable to (..., 1, L, L), True = may read."""
    q, k, v = jnp.moveaxis(_ap(p["qkv"], _ln(p["ln"], x)).reshape(x.shape[:-1] + (3, HEADS, -1)), -3, 0)
    s = jnp.einsum("...qhd,...khd->...hqk", q, k) * q.shape[-1] ** -0.5
    if mask is not None:
        s = jnp.where(mask, s, -1e9)
    return _ap(p["o"], jnp.einsum("...hqk,...khd->...qhd", jax.nn.softmax(s), v).reshape(x.shape))


def token_forward(m, seq, mem):
    """seq (B, S <= CTX, ...), mem (B, S, M) memory units before each step -> outputs with leading axes (B, S), keys as in
    epa_dyna.model_forward: block, mob, inv, intr, dir, light, sleep, done, ev, val_logits, rew. Only PARTS, act and done of `seq` are read; done[t]
    only separates step t from the steps after it."""
    e, S = m["emb"], seq["act"].shape[1]
    t = targets(seq)
    one = lambda x: x[..., None, :]
    x = jnp.concatenate([e["block"][t["block"]] + t["mob"] @ e["mob"], e["inv"][t["inv"]], e["intr"][t["intr"]], one(e["dir"][t["dir"]]),
                         one(_ap(e["light"], t["light"][..., None])), one(e["sleep"][(t["sleep"] > 0.5).astype(jnp.int32)]),
                         one(e["act"][seq["act"].astype(jnp.int32)])], -2)
    x = x + e["pos"] + e["time"][CTX - S:, None]      # time index counted from the end of a full window
    ended = seq["done"].astype(jnp.int32)
    ep = jnp.cumsum(ended, 1) - ended                 # episode number of each step; the ending step still belongs to its episode
    mask = (ep[:, :, None] == ep[:, None, :]) & jnp.tril(jnp.ones((S, S), jnp.bool_))
    mask = mask[:, None, None]                        # (B, token, head, S, S)
    for q in m["layers"]:
        x = x + _attend(q["space"], x)
        x = x + jnp.swapaxes(_attend(q["time"], jnp.swapaxes(x, 1, 2), mask), 1, 2)
        x = x + _ap(q["mlp"]["o"], jax.nn.gelu(_ap(q["mlp"]["i"], _ln(q["mlp"]["ln"], x))))
    x = _ln(m["ln"], x)
    h, a, b = m["head"], NCELL, NCELL + NINV
    mp = _ap(h["map"], x[..., :a, :])
    c = b + NINT
    y = jax.nn.gelu(_ap(m["rh"]["in"], jnp.concatenate([x[..., ACT_TOK, :], mem], -1)))
    ev, vl = _ap(m["rh"]["ev"], y)[..., 0], _ap(m["rh"]["val"], y).reshape(y.shape[:-1] + (2, -1))
    val, pe = (jax.nn.softmax(vl) * REW_BINS).sum(-1), jax.nn.sigmoid(ev)
    return dict(block=mp[..., :NB], mob=mp[..., NB:], inv=_ap(h["inv"], x[..., a:b, :]), intr=_ap(h["intr"], x[..., b:c, :]),
                dir=_ap(h["dir"], x[..., c, :]), light=_ap(h["light"], x[..., c + 1, :])[..., 0], sleep=_ap(h["sleep"], x[..., c + 2, :])[..., 0],
                done=_ap(m["rh"]["done"], y)[..., 0], ev=ev, val_logits=vl, rew=(1.0 - pe) * val[..., 0] + pe * val[..., 1])


def param_count(m):
    return int(sum(x.size for x in jax.tree_util.tree_leaves(m)))


# ---- training and prediction on a window of consecutive rollouts ------------------------------------------------------
# win: dict of (W, N, ...) arrays in time order, PARTS of the observation before each step, "n_" + PARTS of the one after it, act, rew, done;
# valid (W,): False for steps before the start of the log (they come first). mem0 (N, M): log memory before the first step of the window.
def make_optimizer(lr=1e-3, warmup=200, clip=1.0):
    return optax.chain(optax.clip_by_global_norm(clip), optax.adam(lambda c: lr * jnp.minimum((c + 1) / warmup, 1.0)))


def window_memory(m, win, valid, mem0):
    """L (W + 1, N, M): log memory before every step of the window, and after the last one."""
    obs, nobs = (to_obs({k: win[pre + k] for k in PARTS}) for pre in ("", "n_"))
    return mem_states(m, obs, win["act"].astype(jnp.int32), nobs, win["done"], mem0, valid)


def window_memory_chunked(m, win, valid, mem0, chunk=16):
    """The same without gradients, `chunk` envs at a time (the float observations of a full window are 1.4 GB)."""
    N = mem0.shape[0]
    c = min(chunk, N)
    idx = jnp.arange(N).reshape(-1, c)
    L = jax.lax.map(lambda n: window_memory(m, {k: v[:, n] for k, v in win.items()}, valid, mem0[n]), idx)   # (N/c, W+1, c, M)
    return jnp.moveaxis(L, 0, 1).reshape(L.shape[1], N, -1)


def sequence_loss(m, win, valid, mem0, key, n_seq, n_envs):
    """n_seq sequences of CTX steps, n_seq / n_envs from each of n_envs env streams; the memory is recomputed over the window."""
    W, N = win["act"].shape
    ka, kb = jax.random.split(key)
    n = jax.random.permutation(ka, N)[:n_envs]
    t0 = jax.random.randint(kb, (n_envs, n_seq // n_envs), W - valid.sum(), W - CTX + 1)
    t = t0[..., None] + jnp.arange(CTX)                                  # (n_envs, sequences per env, CTX)
    L = window_memory(m, {k: v[:, n] for k, v in win.items()}, valid, mem0[n])
    mem = (1.0 - jnp.exp(L[t, jnp.arange(n_envs)[:, None, None]])).reshape(n_seq, CTX, -1)
    mb = {k: v[t, n[:, None, None]].reshape((n_seq, CTX) + v.shape[2:]) for k, v in win.items()}
    flat = lambda tree: {k: v.reshape((-1,) + v.shape[2:]) for k, v in tree.items()}
    p = flat(token_forward(m, mb, mem))
    return outputs_loss(p, flat(targets({k: mb["n_" + k] for k in PARTS})), mb["rew"].reshape(-1), mb["done"].reshape(-1))


def fit(m, opt_state, win, valid, mem0, keys, opt, n_seq=64, n_envs=32):
    """One optimiser step per key -> (params, optimiser state, losses)."""
    def step(c, k):
        m, o = c
        loss, g = jax.value_and_grad(sequence_loss)(m, win, valid, mem0, k, n_seq, n_envs)
        upd, o = opt.update(g, o, m)
        return (optax.apply_updates(m, upd), o), loss

    (m, opt_state), losses = jax.lax.scan(step, (m, opt_state), keys)
    return m, opt_state, losses


def predict_last(m, win, valid, mem0, T, stride=4):
    """Most likely next values and expected reward for the last T steps of the window, (T, N, ...). Each step is read from a window of CTX steps
    of the same env that ends at most stride - 1 steps after it, so it sees CTX - stride + 1 to CTX steps including itself."""
    W, N = win["act"].shape
    mem = 1.0 - jnp.exp(window_memory_chunked(m, win, valid, mem0)[:-1])
    seen = {k: win[k] for k in PARTS + ("act",)} | {"done": win["done"] | ~valid[:, None]}   # steps that do not exist are cut off like an old episode

    def block(end):
        cut = lambda x: jnp.swapaxes(jax.lax.dynamic_slice_in_dim(x, end - CTX, CTX, 0), 0, 1)
        p = token_forward(m, {k: cut(v) for k, v in seen.items()}, cut(mem))
        out = dict(rew=p["rew"], inv=jnp.argmax(p["inv"], -1), intr=jnp.argmax(p["intr"], -1), block=jnp.argmax(p["block"], -1), done=jax.nn.sigmoid(p["done"]))
        return {k: jnp.swapaxes(v[:, -stride:], 0, 1) for k, v in out.items()}

    out = jax.lax.map(block, jnp.arange(W - T + stride, W + 1, stride))
    return {k: v.reshape((T,) + v.shape[2:]) for k, v in out.items()}
