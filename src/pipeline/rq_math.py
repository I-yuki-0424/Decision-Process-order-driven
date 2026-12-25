"""Pure functions of the off-policy recurrent Q-learner RQ (TASK-047). No craftax import.

Every rule is fixed in docs/experiments/2026-12-26_offpolicy_recurrent/README.md. Sequence arrays are time-major: (T, ...).
"Collection c" counts from 1.
"""
import jax
import jax.numpy as jnp

from src.pipeline.epa_translog import MAPD, NB, NCELL, NCOUNT, NINV, NINT, NM, NTAIL, OBS_DIM, TILE


# ----------------------------------------------------------------------------------------------------------------------
# Targets and masks
# ----------------------------------------------------------------------------------------------------------------------
def _ahead(x, j, fill):
    """x[t + j], and `fill` where t + j is past the end of the sequence."""
    return jnp.concatenate([x[j:], jnp.full((min(j, x.shape[0]),) + x.shape[1:], fill, x.dtype)])


def double_q_value(q_online, q_target):
    """Value of the next state: the action is the argmax of the online network, its value comes from the target network."""
    a = jnp.argmax(q_online, -1)
    return jnp.take_along_axis(q_target, a[..., None], -1)[..., 0]


def n_step_double_q(rew, done, q_online, q_target, gamma, n):
    """(target, valid), both shaped like rew = (T, ...). q_* (T, ..., A) are the Q values AT the observation of step t.

    target[t] = sum_{j<n} gamma^j r[t+j] + gamma^n v[t+n]. The sum includes the reward of the first `done` step and stops
    there, without bootstrap: the observation after it belongs to the next episode (auto-reset).
    valid[t] is False where the window leaves the sequence before a `done` closes it; such a target must not be used."""
    v = double_q_value(q_online, q_target)
    not_done = 1.0 - done.astype(v.dtype)
    alive, ret = jnp.ones_like(v), jnp.zeros_like(v)
    for j in range(n):
        ret = ret + gamma ** j * alive * _ahead(rew.astype(v.dtype), j, 0.0)
        alive = alive * _ahead(not_done, j, 1.0)
    ret = ret + gamma ** n * alive * _ahead(v, n, 0.0)
    inside = (jnp.arange(rew.shape[0]) + n < rew.shape[0]).reshape((-1,) + (1,) * (rew.ndim - 1))
    return ret, inside | (alive == 0.0)


def trained_mask(burn_in, seq_len, tail):
    """(burn_in + seq_len + tail,) bool: True on the trained steps; burn-in and tail steps carry no loss."""
    t = jnp.arange(burn_in + seq_len + tail)
    return (t >= burn_in) & (t < burn_in + seq_len)


def num_windows(filled, window, stride):
    """Number of valid windows per env stream of length `filled`: starts 0, stride, 2 stride, ... with start + window <= filled."""
    return jnp.maximum((filled - window) // stride + 1, 0)


# ----------------------------------------------------------------------------------------------------------------------
# Schedules (functions of the collection index c) and the action rule
# ----------------------------------------------------------------------------------------------------------------------
def temperature(c, n_collections, learn_start, start, final, frac):
    """`start` at the first collection that acts on Q (learn_start + 1), geometric to `final` at round(frac * n_collections)."""
    c0, c1 = learn_start + 1, round(frac * n_collections)
    x = min(max((c - c0) / max(c1 - c0, 1), 0.0), 1.0)
    return final if x == 1.0 else start * (final / start) ** x


def learning_rate(c, n_collections, lr, lr_final, decay_from):
    """Constant up to round(decay_from * n_collections), then linear in c to `lr_final` at the last collection."""
    c0 = round(decay_from * n_collections)
    x = min(max((c - c0) / max(n_collections - c0, 1), 0.0), 1.0)
    return lr + (lr_final - lr) * x


def action_logits(q, temp, uniform=False):
    """Logits of the behaviour policy: softmax(Q / temp), or uniformly random actions before learning starts."""
    return jnp.where(uniform, jnp.zeros_like(q), q / temp)


# ----------------------------------------------------------------------------------------------------------------------
# Observation storage: the format of epa_translog.py on the device (135 bytes instead of 5380)
# ----------------------------------------------------------------------------------------------------------------------
def new_table():
    """count -> float32 observation value; NaN = count not seen."""
    return jnp.full((NCOUNT,), jnp.nan, jnp.float32)


def pack_obs(obs, table):
    """float32 (..., 1345) -> (parts, table with new counts added, number of floats that would not decode exactly).
    A count keeps the first value seen, so a second value for it shows up in the last output. The caller must stop if that is not 0."""
    lead = obs.shape[:-1]
    grid = obs[..., :MAPD].reshape(lead + (NCELL, TILE))
    counted = obs[..., MAPD:MAPD + NINV + NINT]
    count = jnp.clip(jnp.rint(counted * 10.0), 0, NCOUNT - 1).astype(jnp.uint8)
    seen = new_table().at[count.reshape(-1)].set(counted.reshape(-1))
    table = jnp.where(jnp.isnan(table), seen, table)
    parts = dict(block=jnp.argmax(grid[..., :NB], -1).astype(jnp.uint8),
                 mob=jnp.packbits(grid[..., NB:].reshape(lead + (NCELL * NM,)) > 0.5, axis=-1),
                 count=count, tail=obs[..., -NTAIL:])
    return parts, table, (unpack_obs(parts, table) != obs).sum()


def unpack_obs(parts, table):
    """Inverse of pack_obs: float32 (..., 1345)."""
    lead = parts["block"].shape[:-1]
    block = jax.nn.one_hot(parts["block"], NB, dtype=jnp.float32)
    mob = jnp.unpackbits(parts["mob"], axis=-1, count=NCELL * NM).reshape(lead + (NCELL, NM)).astype(jnp.float32)
    grid = jnp.concatenate([block, mob], -1).reshape(lead + (MAPD,))
    out = jnp.concatenate([grid, table[parts["count"]], parts["tail"]], -1)
    assert out.shape[-1] == OBS_DIM
    return out
