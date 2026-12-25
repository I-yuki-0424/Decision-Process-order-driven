"""RQ: off-policy recurrent Q-learner for G1.2 (TASK-047). Baseline learner, no part of the proposed architecture.

Every rule and value is pre-registered in docs/experiments/2026-12-26_offpolicy_recurrent/README.md (sections 2 and 3).
Collection c = 1..n_updates: collect num_envs x num_steps real transitions; if due, reset; `opt_steps_per_phase` optimiser
steps on replayed sequences; if due, recompute the stored GRU states. The buffer holds only what the policy saw and did
(observation, action, reward, done) plus GRU states: no simulator state and no achievement vector.

Window of W = burn_in + seq_len + nstep steps, starting at a multiple of seq_stride of one env's continuous stream:
  burn-in   both networks run from the stored state, no gradient, no loss
  trained   Q loss and auxiliary loss
  tail      rewards and bootstrap observations of the n-step targets, no loss
The GRU state is zeroed after every `done` in all three parts, in acting and in the refresh.
"""
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.model.epa_policies import N_ACT, GRUArm, n_params, tp_head, tp_loss
from src.pipeline import epa_harness as eh
from src.pipeline import rq_math as rm


class RQConfig(NamedTuple):
    """Defaults = the pre-registered values; the three stage-1 factors (utd, reset_at, tp_coef) default to Q1."""
    total_steps: int = 1_000_000
    num_envs: int = 64
    num_steps: int = 64
    seq_len: int = 32
    burn_in: int = 16
    seq_stride: int = 16           # windows start at multiples of this; one GRU state is stored per seq_stride steps
    nstep: int = 5
    gamma: float = 0.97
    value_transform: str = "none"
    target_ema: float = 0.005      # per optimiser step
    weight_decay: float = 0.1      # weight matrices only
    adam_eps: float = 1e-5
    max_grad_norm: float = 10.0
    lr: float = 3e-4
    lr_final: float = 3e-5
    lr_decay_from: float = 0.75    # fraction of the collections
    batch_seqs: int = 64
    learn_start: int = 5           # collections that act uniformly at random; learning starts after the last of them
    temp_start: float = 0.05
    temp_final: float = 0.01       # also the evaluation temperature
    temp_frac: float = 0.5         # fraction of the collections at which temp_final is reached
    reset_shrink: float = 0.5      # torso after a reset = shrink x current + (1 - shrink) x new initialisation
    tp_hidden: int = 128
    refresh_every: int = 8         # collections
    utd: int = 128                 # trained transitions per newly collected real transition, in every learning phase
    reset_at: tuple = (49, 98, 147)   # collections; () = no resets
    tp_coef: float = 1.0           # 0 = no auxiliary


HEADS = ("actor", "tp")   # subtrees of params["pi"] that a reset draws anew; "actor" is the Q head
CURVE_COLS = ("loss", "q_loss", "entropy", "aux_loss", "fin_ret", "n_done", "max_q", "temperature", "grad_norm", "lr")
# entropy and max_q: acting policy during collection. fin_ret / n_done sit where eh.curve_summary reads them.
# loss, q_loss, aux_loss, grad_norm, lr: NaN for collections without optimiser steps.


class RQArm(GRUArm):
    """GRUArm(ln, skip) whose actor head is the Q head and which has no critic parameters. `step` returns Q / temp_final as
    logits, so the shared evaluator (jax.random.categorical) applies the registered sampled rule."""

    def __init__(self, cfg: RQConfig, width=256):
        super().__init__(width, ln=True, skip=True, tp_coef=cfg.tp_coef, tp_hidden=cfg.tp_hidden)
        self.temp_final = cfg.temp_final
        self.name = (f"gru{width}+ln+skip+rq_u{cfg.utd}" + ("+reset" if cfg.reset_at else "")
                     + (f"+tp{cfg.tp_coef:g}" if cfg.tp_coef else ""))

    def init(self, key):
        pi = dict(super().init(key)["pi"])
        del pi["critic"]
        pi["ln"] = {k: v for k, v in pi["ln"].items() if k != "critic"}
        return {"pi": pi}

    def q_step(self, params, h, obs):
        """(Q (N, 17), next GRU state, head features). The forward is GRUArm._core; its critic gets a constant zero layer."""
        pi, hin = params["pi"], 2 * self.width
        null = dict(critic=[{"w": jnp.zeros((hin, 1)), "b": jnp.zeros((1,))}],
                    ln=dict(pi["ln"], critic=[{"g": jnp.zeros((hin,)), "b": jnp.zeros((hin,))}]))
        q, _, h2, feat = self._core({"pi": {**pi, **null}}, h, obs)
        return q, h2, feat

    def step(self, params, h, obs):
        q, h2, _ = self.q_step(params, h, obs)
        return rm.action_logits(q, self.temp_final), jnp.zeros(q.shape[:-1]), h2


def deployed(params):
    """Torso and Q head (what acts, and what the target network copies)."""
    return {"pi": {k: v for k, v in params["pi"].items() if k != "tp"}}


def reset_params(params, fresh, shrink):
    """Heads (with their LayerNorms) from `fresh`; torso = shrink x current + (1 - shrink) x fresh."""
    mix = lambda a, b: jax.tree_util.tree_map(lambda x, y: shrink * x + (1.0 - shrink) * y, a, b)
    cur, new = params["pi"], fresh["pi"]
    out = {k: new[k] if k in HEADS else mix(cur[k], new[k]) for k in cur if k != "ln"}
    out["ln"] = {k: new["ln"][k] if k in HEADS else mix(cur["ln"][k], new["ln"][k]) for k in cur["ln"]}
    return {"pi": out}


class RQTrainer:
    """Same surface as epa_harness.Trainer: train(seed, log_every) -> (params, curve, seconds), evaluate(params, seed, n_envs).
    After train(): env_steps_measured, optimizer_steps, trained_transitions and trained_per_env_step hold what was executed."""

    def __init__(self, cfg: RQConfig, width: int = 256):
        self.cfg, self.arm = cfg, RQArm(cfg, width)
        N, T = cfg.num_envs, cfg.num_steps
        self.window = cfg.burn_in + cfg.seq_len + cfg.nstep
        self.steps_per_update = N * T
        self.n_updates = cfg.total_steps // self.steps_per_update
        self.env_steps_total = self.n_updates * self.steps_per_update
        per_step = cfg.batch_seqs * cfg.seq_len
        self.opt_steps_per_phase = cfg.utd * self.steps_per_update // per_step
        if cfg.value_transform != "none":
            raise ValueError("only value_transform='none' is registered")
        if (cfg.utd * self.steps_per_update) % per_step or self.opt_steps_per_phase < 1:
            raise ValueError("utd * num_envs * num_steps must be a positive multiple of batch_seqs * seq_len")
        if T % cfg.seq_stride:
            raise ValueError("num_steps must be a multiple of seq_stride")
        if cfg.learn_start * T < self.window or cfg.learn_start >= self.n_updates:
            raise ValueError("learn_start must leave one full window before it and one collection after it")
        if any(not cfg.learn_start <= c <= self.n_updates for c in cfg.reset_at):
            raise ValueError("resets must fall on collections that train")
        self.opt = optax.chain(   # the learning rate is applied by hand: it follows the collection index, not the step count
            optax.clip_by_global_norm(cfg.max_grad_norm), optax.scale_by_adam(b1=0.9, b2=0.999, eps=cfg.adam_eps),
            optax.add_decayed_weights(cfg.weight_decay, mask=lambda p: jax.tree_util.tree_map(lambda x: x.ndim >= 2, p)))
        shapes = jax.eval_shape(self.arm.init, jax.random.PRNGKey(0))
        self.params_total, self.params_deployed = self.arm.param_counts(shapes)
        self.params_target_copy = n_params(deployed(shapes))
        self.optimizer_steps = self.trained_transitions = self.env_steps_measured = 0
        self.trained_per_env_step = 0.0
        self.collect = jax.jit(self._collect, donate_argnums=(1,))
        self.learn = jax.jit(self._learn)
        self.refresh = jax.jit(self._refresh, donate_argnums=(1,))
        self.eval_fn = eh.make_eval_chunk(self.arm, 250)

    # -- state ---------------------------------------------------------------------------------------------------------
    def init_buffer(self):
        """All transitions of the run, axes (stream step, env). 135 bytes per observation."""
        cfg, L = self.cfg, self.n_updates * self.cfg.num_steps
        lead = (L, cfg.num_envs)
        parts, _, _ = jax.eval_shape(rm.pack_obs, jax.ShapeDtypeStruct(lead + (rm.OBS_DIM,), jnp.float32), rm.new_table())
        return dict(obs={k: jnp.zeros(v.shape, v.dtype) for k, v in parts.items()}, act=jnp.zeros(lead, jnp.uint8),
                    rew=jnp.zeros(lead, jnp.float32), done=jnp.zeros(lead, jnp.bool_), table=rm.new_table(),
                    h=jnp.zeros((L // cfg.seq_stride, cfg.num_envs, self.arm.width), jnp.float32))

    def init(self, key):
        """(learner, actor, buffer). `learner` = everything the optimiser touches; `actor` = live env and GRU state."""
        k1, k2, _ = jax.random.split(key, 3)
        N = self.cfg.num_envs
        obs, env_st = eh.env_reset(jax.random.split(k2, N))
        learner = self.new_learner(self.arm.init(k1))
        learner.update(n_opt=jnp.zeros((), jnp.int32), n_trained=jnp.zeros((), jnp.int32))
        return learner, dict(env=env_st, obs=obs, h=self.arm.init_carry(N), ep_ret=jnp.zeros((N,))), self.init_buffer()

    def new_learner(self, params):
        """Target = copy of `params`, optimiser moments and step count zero."""
        return dict(params=params, target=deployed(params), opt=self.opt.init(params))

    def reset(self, learner, key):
        """Uses only the current parameters and a key: independent of the replay content. Counters go on."""
        return {**learner, **self.new_learner(reset_params(learner["params"], self.arm.init(key), self.cfg.reset_shrink))}

    # -- collection ----------------------------------------------------------------------------------------------------
    def _collect(self, params, buf, actor, c, temp, uniform, key):
        """Collection c (1-based). Returns buffer, actor and [fin_ret, n_done, entropy, max_q, floats that do not decode]."""
        cfg, arm = self.cfg, self.arm

        def body(s, k):
            env_st, obs, h, ep_ret = s
            k1, k2 = jax.random.split(k)
            q, h2, _ = arm.q_step(params, h, obs)
            logits = rm.action_logits(q, temp, uniform)
            a = jax.random.categorical(k1, logits)
            nobs, env_st2, r, d = eh.env_step(jax.random.split(k2, cfg.num_envs), env_st, a)
            lp, ep2 = jax.nn.log_softmax(logits), ep_ret + r
            out = dict(obs=obs, act=a.astype(jnp.uint8), rew=r, done=d, h=h, fin=jnp.where(d, ep2, 0.0),
                       ent=-(jnp.exp(lp) * lp).sum(-1), mq=q.max(-1))
            return (env_st2, nobs, arm.advance(h2, obs, a, d), jnp.where(d, 0.0, ep2)), out

        (env_st, obs, h, ep_ret), tr = jax.lax.scan(body, (actor["env"], actor["obs"], actor["h"], actor["ep_ret"]),
                                                    jax.random.split(key, cfg.num_steps))
        parts, table, bad = rm.pack_obs(tr["obs"], buf["table"])
        t0 = (c - 1) * cfg.num_steps
        put = lambda b, x, i: jax.lax.dynamic_update_slice_in_dim(b, x, i, 0)
        buf = dict(obs={k: put(buf["obs"][k], v, t0) for k, v in parts.items()}, table=table,
                   h=put(buf["h"], tr["h"][::cfg.seq_stride], t0 // cfg.seq_stride),
                   **{k: put(buf[k], tr[k], t0) for k in ("act", "rew", "done")})
        stats = jnp.stack([tr["fin"].sum(), tr["done"].sum().astype(jnp.float32), tr["ent"].mean(), tr["mq"].mean()])
        return buf, dict(env=env_st, obs=obs, h=h, ep_ret=ep_ret), stats, bad

    # -- replay --------------------------------------------------------------------------------------------------------
    def sample(self, buf, filled, key):
        """batch_seqs windows, uniform with replacement over all valid (start, env) pairs. Leading axes (window, batch)."""
        cfg = self.cfg
        k1, k2 = jax.random.split(key)
        w = jax.random.randint(k1, (cfg.batch_seqs,), 0, rm.num_windows(filled, self.window, cfg.seq_stride))
        env = jax.random.randint(k2, (cfg.batch_seqs,), 0, cfg.num_envs)
        t = w * cfg.seq_stride + jnp.arange(self.window)[:, None]
        return dict(obs=rm.unpack_obs({k: v[t, env] for k, v in buf["obs"].items()}, buf["table"]),
                    act=buf["act"][t, env].astype(jnp.int32), rew=buf["rew"][t, env], done=buf["done"][t, env], h=buf["h"][w, env])

    def unroll(self, params, h, mb, a, b):
        """Steps a..b-1 of the window from state h: (state after them, Q, head features)."""
        def body(h, x):
            obs, act, done = x
            q, h2, feat = self.arm.q_step(params, h, obs)
            return self.arm.advance(h2, obs, act, done), (q, feat)

        h, (q, feat) = jax.lax.scan(body, h, (mb["obs"][a:b], mb["act"][a:b], mb["done"][a:b]))
        return h, q, feat

    def loss(self, params, target, mb):
        """Total loss and (q_loss, aux_loss, number of trained transitions) of one batch of windows."""
        cfg, sg = self.cfg, jax.lax.stop_gradient
        b, e, W = cfg.burn_in, cfg.burn_in + cfg.seq_len, self.window
        h, q_burn, _ = self.unroll(sg(params), mb["h"], mb, 0, b)
        h, q, feat = self.unroll(params, sg(h), mb, b, e)
        _, q_tail, _ = self.unroll(sg(params), sg(h), mb, e, W)
        _, q_tgt, _ = self.unroll(target, mb["h"], mb, 0, W)
        y, valid = rm.n_step_double_q(mb["rew"], mb["done"], sg(jnp.concatenate([q_burn, q, q_tail])), sg(q_tgt), cfg.gamma, cfg.nstep)
        w = (rm.trained_mask(b, cfg.seq_len, cfg.nstep)[:, None] & valid)[b:e]
        qa = jnp.take_along_axis(q, mb["act"][b:e, :, None], -1)[..., 0]
        q_loss = (0.5 * (qa - sg(y[b:e])) ** 2 * w).sum() / jnp.maximum(w.sum(), 1)
        aux = jnp.zeros(())
        if cfg.tp_coef:
            pred = tp_head(params["pi"]["tp"], feat, mb["act"][b:e])
            aux = tp_loss(pred, mb["obs"][b:e], mb["obs"][b + 1:e + 1], mb["rew"][b:e], mb["done"][b:e])
        return q_loss + cfg.tp_coef * aux, (q_loss, aux, w.sum())

    def apply_gradients(self, learner, g, lr):
        """One AdamW step, then the EMA of the target network."""
        upd, opt = self.opt.update(g, learner["opt"], learner["params"])
        params = jax.tree_util.tree_map(lambda p, u: p - lr * u, learner["params"], upd)
        tau = self.cfg.target_ema
        target = jax.tree_util.tree_map(lambda t, p: (1.0 - tau) * t + tau * p, learner["target"], deployed(params))
        return {**learner, "params": params, "target": target, "opt": opt}

    def _learn(self, learner, buf, filled, lr, key):
        """One phase: opt_steps_per_phase optimiser steps. Returns the learner and the means of [loss, q_loss, aux_loss, grad_norm]."""
        def body(s, k):
            (l, (ql, aux, n)), g = jax.value_and_grad(self.loss, has_aux=True)(s["params"], s["target"], self.sample(buf, filled, k))
            s = self.apply_gradients(s, g, lr)
            return {**s, "n_opt": s["n_opt"] + 1, "n_trained": s["n_trained"] + n}, jnp.stack([l, ql, aux, optax.global_norm(g)])

        learner, m = jax.lax.scan(body, learner, jax.random.split(key, self.opt_steps_per_phase))
        return learner, m.mean(0)

    def _refresh(self, params, buf, c):
        """Forward sweep of the online network over the c stored collections: new stored states and new live acting state."""
        cfg, arm, T = self.cfg, self.arm, self.cfg.num_steps

        def block(i, s):
            h, hs = s
            cut = lambda x: jax.lax.dynamic_slice_in_dim(x, i * T, T, 0)

            def body(h, x):
                parts, done = x
                _, h2, _ = arm.q_step(params, h, rm.unpack_obs(parts, buf["table"]))
                return arm.advance(h2, None, None, done), h

            h, before = jax.lax.scan(body, h, (jax.tree_util.tree_map(cut, buf["obs"]), cut(buf["done"])))
            return h, jax.lax.dynamic_update_slice_in_dim(hs, before[::cfg.seq_stride], i * T // cfg.seq_stride, 0)

        h, hs = jax.lax.fori_loop(0, c, block, (arm.init_carry(cfg.num_envs), buf["h"]))
        return {**buf, "h": hs}, h

    # -- driver --------------------------------------------------------------------------------------------------------
    def train(self, seed: int, log_every: int = 0, log_fn=print):
        cfg, n = self.cfg, self.n_updates
        base = jax.random.PRNGKey(seed)
        k_col, k_learn, k_reset = jax.random.split(jax.random.fold_in(base, 0x59), 3)
        learner, actor, buf = self.init(base)
        curve, t0, filled = [], time.time(), 0
        for c in range(1, n + 1):
            temp = rm.temperature(c, n, cfg.learn_start, cfg.temp_start, cfg.temp_final, cfg.temp_frac)
            buf, actor, s, bad = self.collect(learner["params"], buf, actor, c, temp, c <= cfg.learn_start, jax.random.fold_in(k_col, c))
            filled += cfg.num_steps
            if int(bad):
                raise ValueError(f"collection {c}: {int(bad)} observation values do not decode exactly")
            m, lr = jnp.full((4,), jnp.nan), float("nan")
            if c >= cfg.learn_start:
                if c in cfg.reset_at:
                    learner = self.reset(learner, jax.random.fold_in(k_reset, c))
                lr = rm.learning_rate(c, n, cfg.lr, cfg.lr_final, cfg.lr_decay_from)
                learner, m = self.learn(learner, buf, filled, lr, jax.random.fold_in(k_learn, c))
                if c % cfg.refresh_every == 0 or c in cfg.reset_at:
                    buf, h = self.refresh(learner["params"], buf, c)
                    actor = dict(actor, h=h)
            s, m = np.asarray(s), np.asarray(m)
            curve.append([m[0], m[1], s[2], m[2], s[0], s[1], s[3], temp if c > cfg.learn_start else np.nan, m[3], lr])
            if log_every and (c % log_every == 0 or c == n):
                log_fn(f"  collection {c}/{n} steps={c * self.steps_per_update} ep_return={s[0] / max(s[1], 1):.2f} "
                       f"episodes={int(s[1])} ent={s[2]:.3f} max_q={s[3]:.3f} q_loss={m[1]:.4f} aux={m[2]:.3f} "
                       f"gnorm={m[3]:.2f} t={time.time() - t0:.0f}s")
        self.optimizer_steps, self.trained_transitions = int(learner["n_opt"]), int(learner["n_trained"])
        self.env_steps_measured = filled * cfg.num_envs
        self.trained_per_env_step = self.trained_transitions / self.env_steps_measured
        return learner["params"], np.asarray(curve, np.float32), time.time() - t0

    evaluate = eh.Trainer.evaluate   # the shared evaluator, unchanged: it needs only self.arm and self.eval_fn


def rq_diag_summary(curve: np.ndarray, n_points: int = 10) -> dict:
    """Binned diagnostics (training return: eh.curve_summary). Learner values average over the collections that trained, None if
    a bin has none; a diverged run stays visible as NaN."""
    trained = np.isfinite(curve[:, CURVE_COLS.index("lr")])
    out = {}
    for k in ("q_loss", "aux_loss", "grad_norm", "max_q", "entropy"):
        use = np.ones(len(curve), bool) if k in ("max_q", "entropy") else trained
        bins = np.array_split(np.arange(len(curve)), min(n_points, len(curve)))
        out[k] = [float(curve[b[use[b]], CURVE_COLS.index(k)].mean()) if use[b].any() else None for b in bins]
    return out
