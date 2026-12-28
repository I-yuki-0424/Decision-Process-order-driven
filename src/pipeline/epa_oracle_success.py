"""Phase 5 pre-check C1, arm P1: the simulator's true success of every action as a bounded, learned score adjustment.

Specification (fixed before any run): docs/experiments/2026-12-28_phase5_prechecks/README.md, section 4.

ORACLE UPPER-BOUND CONTROL. It branches the simulator at decision time, in training and in evaluation, with the random
key of the real step. That breaks roadmap rule P3 on purpose: never EP-A, never gate evidence.

    logits = actor_logits + awake * mask[a] * bound * tanh(GAIN * s[a]) * (2 * success[a] - 1)

s = params["pi"]["succ_scale"] (17 numbers, start 0). `success` and `awake` are stored in the rollout and reused by the
PPO loss. The critic, the GRU state and the transition-prediction head never see them.
"""
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import DIRECTIONS

from src.environment.craftax_env_adapter import masked_achievements
from src.model.epa_policies import N_ACT, GRUArm
from src.pipeline.epa_harness import _ENV, _PARAMS, PPOConfig, Trainer, env_step

BOUND, GAIN = 3.0, 4.0
# no-op (0), the 4 moves (1-4) and sleep (6) get no adjustment: the label has no meaning for them
ADJ_MASK = jnp.array([a == 5 or a >= 7 for a in range(N_ACT)], jnp.float32)
INTRINSICS = ("player_health", "player_food", "player_drink", "player_energy")
EVAL_CHUNK = 250
N_BASE = 9   # curve columns of Trainer; appended here: success rate (17), matching labels, compared labels, adjustment (17)


# ----------------------------------------------------------------------------------------------------------------------
# Branches and label
# ----------------------------------------------------------------------------------------------------------------------
def success_label(before, after):
    """Generic success of one step (single env): an inventory count or an intrinsic rose, or the class of the cell in
    front (position and direction BEFORE the step) changed. A cell outside the map never counts."""
    rose = [y > x for x, y in zip(jax.tree_util.tree_leaves(before.inventory), jax.tree_util.tree_leaves(after.inventory))]
    rose += [getattr(after, k) > getattr(before, k) for k in INTRINSICS]
    c = before.player_position + DIRECTIONS[before.player_direction]
    inside = ((c >= 0) & (c < jnp.array(before.map.shape))).all()
    changed = inside & (before.map[c[0], c[1]] != after.map[c[0], c[1]])
    return jnp.stack(rose + [changed]).any()


def branch_state(key, state, act):
    """State after one step of `act` (single env) without the auto-reset. `key` is the key that env.step gets for the real
    step; its first half is what step_env gets there."""
    return _ENV.step_env(jax.random.split(key)[0], state, act, _PARAMS)[1]


def success_bits(keys, states):
    """(N, 17) float 0/1: the true success of every action for N envs, with the keys of the real step."""
    def one(key, state):
        return jax.vmap(lambda a: success_label(state, branch_state(key, state, a)))(jnp.arange(N_ACT))

    return jax.vmap(one)(keys, states).astype(jnp.float32)


def scale_strength(scale, bound):
    """(17,) signed size of the adjustment of each action; its absolute value is below `bound`."""
    return ADJ_MASK * bound * jnp.tanh(GAIN * scale)


def adjustment(scale, succ, awake, bound):
    """Score adjustment (..., 17) from the stored bits succ (..., 17) and awake (...)."""
    return awake[..., None] * scale_strength(scale, bound) * (2.0 * succ - 1.0)


# ----------------------------------------------------------------------------------------------------------------------
# Arm and trainer
# ----------------------------------------------------------------------------------------------------------------------
class OracleSuccessArm(GRUArm):
    """The given GRUArm plus the 17 scales. step() returns the UNadjusted logits; the trainer and evaluator adjust them."""

    def __init__(self, base: GRUArm):
        self.__dict__.update(base.__dict__)

    def init(self, key):
        params = super().init(key)
        return {**params, "pi": {**params["pi"], "succ_scale": jnp.zeros((N_ACT,))}}

    def param_counts(self, params):
        total, deployed = super().param_counts(params)   # total counts every leaf, so the scales are already in it
        return total, deployed + params["pi"]["succ_scale"].size


def make_oracle_eval_chunk(arm, bound, chunk=EVAL_CHUNK):
    """make_eval_chunk with the adjustment. Also returns, over ticks of first episodes only, the successful branches per
    action and the number of ticks."""
    @jax.jit
    def eval_chunk(params, carry, env_st, obs, ach, alive, length, key):
        def body(c, k):
            (carry, env_st, obs, ach, alive, length), n_succ, n_tick = c
            k1, k2 = jax.random.split(k)
            step_keys = jax.random.split(k2, obs.shape[0])
            succ, awake = success_bits(step_keys, env_st), 1.0 - env_st.is_sleeping.astype(jnp.float32)
            logits, _, caux = arm.step(params, carry, obs)
            a = jax.random.categorical(k1, logits + adjustment(params["pi"]["succ_scale"], succ, awake, bound))
            nobs, env_st2, _, d = env_step(step_keys, env_st, a)
            n_succ, n_tick = n_succ + (succ * alive[:, None]).sum(0), n_tick + alive.sum()
            ach = jnp.maximum(ach, masked_achievements(env_st2.achievements, d[:, None], alive[:, None]))
            length = length + alive.astype(jnp.int32)
            alive = alive & ~d
            return ((arm.advance(caux, obs, a, d), env_st2, nobs, ach, alive, length), n_succ, n_tick), None

        c0 = ((carry, env_st, obs, ach, alive, length), jnp.zeros((N_ACT,)), jnp.zeros((), jnp.int32))
        return jax.lax.scan(body, c0, jax.random.split(key, chunk))[0]

    return eval_chunk


class OracleSuccessTrainer(Trainer):
    name_suffix = "+oracle_succ"

    def __init__(self, arm: GRUArm, cfg: PPOConfig, bound: float = BOUND):
        if type(arm) is not GRUArm:
            raise ValueError("OracleSuccessTrainer needs a plain GRUArm")
        super().__init__(OracleSuccessArm(arm), cfg)
        self.bound = float(bound)
        self.aux_steps_total = N_ACT * self.env_steps_total   # branched training steps
        self._eval_chunk = make_oracle_eval_chunk(self.arm, self.bound)
        self.eval_fn = self._counting_eval
        self._curve = None

    # -- rollout -------------------------------------------------------------------------------------------------------
    def _rollout(self, params, st, key):
        """Trainer._rollout with the adjusted logits; the key splits and the real step are the same."""
        arm, N = self.arm, self.cfg.num_envs

        def body(c, k):
            env_st, obs, carry, ep_ret = c
            k1, k2 = jax.random.split(k)
            step_keys = jax.random.split(k2, N)
            succ, awake = success_bits(step_keys, env_st), 1.0 - env_st.is_sleeping.astype(jnp.float32)
            logits, value, caux = arm.step(params, carry, obs)
            logits = logits + adjustment(params["pi"]["succ_scale"], succ, awake, self.bound)
            a = jax.random.categorical(k1, logits)
            logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
            nobs, env_st2, r, d = env_step(step_keys, env_st, a)
            real = jax.vmap(success_label)(env_st, env_st2).astype(jnp.float32)   # meaningful only where ~d (no reset)
            match = (real == jnp.take_along_axis(succ, a[:, None], 1)[:, 0]) & ~d
            ep2 = ep_ret + r
            rt = r if self.cfg.rew_small == 1.0 else jnp.where(jnp.abs(r) >= 0.5, r, self.cfg.rew_small * r)
            tr = dict(obs=obs, carry=carry, act=a, logp=logp, val=value, rew=rt, done=d, nobs=nobs,
                      fin_ret=jnp.where(d, ep2, 0.0), succ=succ, awake=awake)
            return (env_st2, nobs, arm.advance(caux, obs, a, d), jnp.where(d, 0.0, ep2)), (tr, match)

        (env_st, obs, carry, ep_ret), (traj, match) = jax.lax.scan(
            body, (st["env"], st["obs"], st["carry"], st["ep_ret"]), jax.random.split(key, self.cfg.num_steps))
        _, last_v, _ = arm.step(params, carry, obs)
        # Handed to _update within the same trace: Trainer._update has no slot for extra statistics.
        self._extra = jnp.concatenate([traj["succ"].mean((0, 1)), jnp.stack([match.sum(), (~traj["done"]).sum()]).astype(jnp.float32)])
        return env_st, obs, carry, ep_ret, traj, last_v

    # -- loss ----------------------------------------------------------------------------------------------------------
    def _loss_rec(self, params, mb, ent_coef=None):
        adj = adjustment(params["pi"]["succ_scale"], mb["succ"], mb["awake"], self.bound)
        return super()._loss_rec(params, dict(mb, adjust=adj), ent_coef)

    def _ppo_terms(self, logits, value, mb, ent_coef=None):
        return super()._ppo_terms(logits + mb["adjust"], value, mb, ent_coef)

    def _update(self, st):
        st, stats = super()._update(st)
        extra, self._extra = self._extra, None
        return st, jnp.concatenate([stats, extra, scale_strength(st["params"]["pi"]["succ_scale"], self.bound)])

    def train(self, seed: int, log_every: int = 0, log_fn=print):
        params, curve, seconds = super().train(seed, log_every, log_fn)
        self._curve = curve   # of the latest run, read by run_fields
        return params, curve, seconds

    # -- evaluation ----------------------------------------------------------------------------------------------------
    def _counting_eval(self, params, carry, env_st, obs, *rest):
        out, n_succ, n_tick = self._eval_chunk(params, carry, env_st, obs, *rest)
        self._ev_succ += np.asarray(n_succ, np.float64)
        self._ev_ticks += int(n_tick)
        self._ev_branches += N_ACT * obs.shape[0] * EVAL_CHUNK
        return out

    def evaluate(self, params, seed: int, n_envs: int = 256):
        """Trainer.evaluate plus "precheck": eval_branch_steps counts every tick run, eval_succ_rate only first episodes."""
        self._ev_succ, self._ev_ticks, self._ev_branches = np.zeros(N_ACT), 0, 0
        out = super().evaluate(params, seed, n_envs)
        out["precheck"] = {"eval_branch_steps": self._ev_branches,
                           "eval_succ_rate": [float(x) for x in self._ev_succ / max(self._ev_ticks, 1)]}
        return out

    # -- record --------------------------------------------------------------------------------------------------------
    def run_fields(self, params) -> dict:
        """Extra per-seed record fields. The training statistics are those of the latest train() call: call this before
        training the next seed. branch_match must be exactly 1.0, otherwise the run is a defect."""
        scale = params["pi"]["succ_scale"]
        out = {"succ_bound": self.bound, "succ_gain": GAIN, "succ_scale_final": [float(x) for x in scale],
               "succ_adjust_final": [float(x) for x in scale_strength(scale, self.bound)]}
        if self._curve is not None and len(self._curve):
            c = self._curve[:, N_BASE:].astype(np.float64)
            bins = np.array_split(np.arange(len(c)), min(10, len(c)))
            compared = c[:, N_ACT + 1].sum()
            out["succ_rate"] = [float(x) for x in c[:, :N_ACT].mean(0)]
            out["branch_match"] = float(c[:, N_ACT].sum() / compared) if compared else None
            out["succ_adjust_curve"] = [[float(x) for x in c[b, N_ACT + 2:].mean(0)] for b in bins]
        return out
