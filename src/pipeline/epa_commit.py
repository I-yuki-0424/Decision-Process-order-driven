"""Phase 5 pre-check C2, arms P2 and P4: commits of k actions with random acceptance.

Specification: docs/experiments/2026-12-28_phase5_prechecks/README.md, section 5 (pre-registered; do not change one without the other).
At a decision the agent proposes a1..ak from ONE observation and ONE recurrent state. A coin that depends on nothing
(p = 1/(k+1)) accepts the whole proposal; otherwise only a1 is executed. While a commit runs the policy reads no observation
and its recurrent state stays as it was. The env is stepped one tick at a time, so rewards, episode ends, achievements and
env steps are seen and counted at every tick. PPO learns over decisions, not ticks.

GRUArm, Trainer and the evaluation loop (evaluate_first_episodes) are used unchanged. With accept_p = 0 the agent is P0.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.model.epa_policies import N_ACT, GRUArm, _ap, _ortho, n_params, tp_loss
from src.pipeline.epa_harness import (PPOConfig, Trainer, _vn_stats, env_step, evaluate_first_episodes, masked_achievements,
                                      summarize_achievements)

HEAD_HIDDEN = 128
COIN_STREAM = 100   # the coin uses fold_in(k1, 100), action j uses fold_in(k1, j), action 1 uses k1 itself (as P0)


class CommitCarry(NamedTuple):
    h: jnp.ndarray         # (N, W) recurrent state
    pending: jnp.ndarray   # (N, k) proposed actions of the current commit
    pos: jnp.ndarray       # (N,) index of the next pending action
    left: jnp.ndarray      # (N,) committed actions still to execute; 0 = this tick is a decision
    accepted: jnp.ndarray  # (N,) the current commit was accepted (statistics only)


class CommitGRUArm(GRUArm):
    """A GRUArm plus the autoregressive head for actions 2..k. Every parameter of `base` keeps its init."""

    def __init__(self, base: GRUArm, k: int):
        if type(base) is not GRUArm or base.ev_coef or base.lp_coef:
            raise ValueError("commits are defined for a plain GRUArm without the ev / lp auxiliaries")
        if k < 2:
            raise ValueError("commit length k must be >= 2")
        self.__dict__.update(base.__dict__)
        self.k = k
        self.feat_dim = (2 if self.skip else 1) * self.width

    def init(self, key):
        out = super().init(key)
        kh, ko = jax.random.split(jax.random.fold_in(key, 0x80))
        out["pi"]["commit"] = {"h": _ortho(kh, self.feat_dim + (N_ACT + 1) * (self.k - 1), HEAD_HIDDEN, jnp.sqrt(2.0)),
                               "o": _ortho(ko, HEAD_HIDDEN, N_ACT, 0.01)}
        return out

    def head_context(self, params, hh):
        """W_h hh: computed once per decision, shared by j = 2..k."""
        return hh @ params["pi"]["commit"]["h"]["w"][:self.feat_dim]

    def head_logits(self, params, ctx, acts, j):
        """Logits of action j (2..k) given the proposed actions acts[..., :j-1]; later entries of `acts` are never read."""
        p, m = params["pi"]["commit"], self.k - 1
        slots = jax.nn.one_hot(acts[..., :m], N_ACT) * (jnp.arange(m) < j - 1)[:, None]
        which = jnp.broadcast_to(jax.nn.one_hot(j - 2, m), acts.shape[:-1] + (m,))
        u = jnp.concatenate([slots.reshape(acts.shape[:-1] + (m * N_ACT,)), which], -1)
        return _ap(p["o"], jnp.tanh(ctx + u @ p["h"]["w"][self.feat_dim:] + p["h"]["b"]))

    def param_counts(self, params):
        total, dep = super().param_counts(params)
        return total, dep + n_params(params["pi"]["commit"])

    def acting_macs(self, params):
        """(multiply-adds per decision, those of P0): matrix products used to act; critic and transition head excluded."""
        pi = params["pi"]
        base = sum(p["w"].size for p in [pi["embed"], pi["gru"]["wi"], pi["gru"]["wh"]] + list(pi["actor"]))
        ctx = self.feat_dim * HEAD_HIDDEN
        per_action = pi["commit"]["h"]["w"].size - ctx + pi["commit"]["o"]["w"].size
        return int(base + ctx + (self.k - 1) * per_action), int(base)


def _logp_ent(logits, act):
    lp = jax.nn.log_softmax(logits)
    return jnp.take_along_axis(lp, act[..., None], -1)[..., 0], -(jnp.exp(lp) * lp).sum(-1)


def _wmean(x, w):
    return (x * w).sum() / jnp.maximum(w.sum(), 1.0)


class CommitTrainer(Trainer):
    """Trainer whose unit of learning is the decision. `self.arm` is the CommitGRUArm built from `arm`: use
    `tr.arm.param_counts`, not that of the arm passed in, or the head is missing from params_deployed.

    Curve columns 0-8 are those of Trainer (losses, entropy, KL and clip share are means over included decisions, the entropy
    is the joint one of the executed actions); 9 = share of ticks under an accepted commit, 10 = decisions per env step,
    11 = decisions left out of the loss per env step."""
    aux_steps_total = 0

    def __init__(self, arm: GRUArm, cfg: PPOConfig, k: int, accept_p=None):
        if cfg.adv_norm != "batch":
            raise ValueError("commit arms are pre-registered with adv_norm='batch' only")
        self.k = int(k)
        self.accept_p = 1.0 / (self.k + 1) if accept_p is None else float(accept_p)
        if not 0.0 <= self.accept_p <= 1.0:
            raise ValueError("accept_p must be in [0, 1]")
        super().__init__(CommitGRUArm(arm, self.k), cfg)
        self.name_suffix = f"+commit{self.k}rand"   # arm name of the pre-registration, section 1
        self.eval_fn = self._make_eval_chunk(250)

    # -- acting --------------------------------------------------------------------------------------------------------
    def init_commit(self, n) -> CommitCarry:
        z = jnp.zeros((n,), jnp.int32)
        return CommitCarry(self.arm.init_carry(n), jnp.zeros((n, self.k), jnp.int32), z, z, z.astype(jnp.bool_))

    def init(self, key):
        return dict(super().init(key), carry=self.init_commit(self.cfg.num_envs))

    def _act(self, params, c: CommitCarry, obs, k1):
        """One tick before the env step: (executed action, carry with that action consumed, decision record). The network
        runs for every env; its outputs are used only where `dec` is set."""
        arm, k = self.arm, self.k
        dec = c.left == 0
        logits, value, h2, hh = arm._core(params, c.h, obs)
        a1 = jax.random.categorical(k1, logits)
        acts = jnp.zeros((obs.shape[0], k), a1.dtype).at[:, 0].set(a1)
        lps = [_logp_ent(logits, a1)[0]]
        ctx = arm.head_context(params, hh)
        for j in range(2, k + 1):
            lj = arm.head_logits(params, ctx, acts, j)
            aj = jax.random.categorical(jax.random.fold_in(k1, j), lj)
            acts = acts.at[:, j - 1].set(aj)
            lps.append(_logp_ent(lj, aj)[0])
        coin = jax.random.uniform(jax.random.fold_in(k1, COIN_STREAM), dec.shape) < self.accept_p
        planned = jnp.where(coin, k, 1)
        pending = jnp.where(dec[:, None], acts, c.pending)
        pos = jnp.where(dec, 0, c.pos)
        a = jnp.take_along_axis(pending, pos[:, None], 1)[:, 0]
        nxt = CommitCarry(jnp.where(dec[:, None], h2, c.h), pending, pos + 1, jnp.where(dec, planned, c.left) - 1,
                          jnp.where(dec, coin, c.accepted))
        return a, nxt, dict(dec=dec, planned=planned, acts=acts, lps=jnp.stack(lps, -1), val=value, acc=nxt.accepted)

    def _end(self, c: CommitCarry, done):
        """Episode end: the rest of the commit is dropped and the recurrent state is zeroed."""
        return c._replace(h=self.arm.advance(c.h, None, None, done), left=jnp.where(done, 0, c.left))

    def _rollout(self, params, st, key):
        cfg, N, T = self.cfg, self.cfg.num_envs, self.cfg.num_steps

        def body(s, x):
            env_st, obs, c, ep_ret = s
            k, t = x
            k1, k2 = jax.random.split(k)
            a, c, rec = self._act(params, c, obs, k1)
            nobs, env_st, r, d = env_step(jax.random.split(k2, N), env_st, a)
            c = self._end(c, d)
            ep2 = ep_ret + r
            rt = r if cfg.rew_small == 1.0 else jnp.where(jnp.abs(r) >= 0.5, r, cfg.rew_small * r)
            tr = dict(rec, obs=obs, act=a, rew=rt, done=d, nobs=nobs, fin_ret=jnp.where(d, ep2, 0.0), last=c.left == 0,
                      inc=rec["dec"] & (t + rec["planned"] <= T))   # planned length, also if the episode ends earlier
            return (env_st, nobs, c, jnp.where(d, 0.0, ep2)), tr

        (env_st, obs, c, ep_ret), traj = jax.lax.scan(
            body, (st["env"], st["obs"], st["carry"], st["ep_ret"]), (jax.random.split(key, T), jnp.arange(T)))
        _, last_v, _ = self.arm.step(params, c.h, obs)   # used only where the next decision is the first tick after the rollout
        return env_st, obs, c, ep_ret, traj, last_v

    # -- decisions -----------------------------------------------------------------------------------------------------
    def _gae(self, traj, last_v):
        """(advantage, return target, executed length n) per tick; meaningful where traj["inc"] is set (advantage 0 elsewhere).
        traj["last"]: this tick is the last executed one of its commit."""
        cfg = self.cfg

        def body(s, x):
            R, n, D, adv_n, v_n = s
            r, d, last, dec, inc, v = x
            R = r + jnp.where(last, 0.0, cfg.gamma * R)
            n = jnp.where(last, 1, n + 1)
            D = jnp.where(last, d, D)
            boot = (1.0 - D.astype(jnp.float32)) * cfg.gamma ** n.astype(jnp.float32)
            adv = jnp.where(inc, R + boot * v_n - v + boot * cfg.lam * adv_n, 0.0)
            return (R, n, D, jnp.where(dec, adv, adv_n), jnp.where(dec, v, v_n)), (adv, n)

        z = jnp.zeros_like(last_v)
        _, (adv, n) = jax.lax.scan(body, (z, z.astype(jnp.int32), z.astype(jnp.bool_), z, last_v),
                                   (traj["rew"], traj["done"], traj["last"], traj["dec"], traj["inc"], traj["val"]), reverse=True)
        return adv, adv + traj["val"], n

    def _executed(self, n):
        return (jnp.arange(self.k) < n[..., None]).astype(jnp.float32)

    # -- loss ----------------------------------------------------------------------------------------------------------
    def _forward_rec(self, params, mb):
        """Recompute (value, transition prediction, per-action logp (..., k), per-action entropy) at every tick; the recurrent
        state is replaced at decision ticks only."""
        arm = self.arm

        def body(h, x):
            obs, acts, dec, done = x
            logits, value, h2, pred, hh = arm.step_aux(params, h, obs, acts[:, 0])
            ctx = arm.head_context(params, hh)
            out = [_logp_ent(logits, acts[:, 0])] + [_logp_ent(arm.head_logits(params, ctx, acts, j), acts[:, j - 1])
                                                    for j in range(2, self.k + 1)]
            lps, ents = (jnp.stack(z, -1) for z in zip(*out))
            return arm.advance(jnp.where(dec[:, None], h2, h), obs, None, done), (value, pred, lps, ents)

        return jax.lax.scan(jax.checkpoint(body) if self.cfg.remat else body, mb["h0"][0],
                            (mb["obs"], mb["acts"], mb["dec"], mb["done"]))[1]

    def _loss_rec(self, params, mb, ent_coef=None):
        cfg = self.cfg
        ent_coef = cfg.ent if ent_coef is None else ent_coef
        value, pred, lps, ents = self._forward_rec(params, mb)
        w, ex = mb["inc"].astype(jnp.float32), self._executed(mb["n"])
        dlogp = (lps * ex).sum(-1) - mb["logp"]
        dlogp = jnp.where(mb["inc"], dlogp, 0.0)   # ticks without an included decision must not overflow exp()
        ratio = jnp.exp(dlogp)
        pg = -_wmean(jnp.minimum(ratio * mb["adv"], jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb["adv"]), w)
        vc = mb["val"] + jnp.clip(value - mb["val"], -cfg.clip, cfg.clip)
        vl = 0.5 * _wmean(jnp.maximum((value - mb["ret"]) ** 2, (vc - mb["ret"]) ** 2), w)
        ent = _wmean((ents * ex).sum(-1), w)
        kl = _wmean((ratio - 1.0) - dlogp, w)
        clipfrac = _wmean((jnp.abs(ratio - 1.0) > cfg.clip).astype(jnp.float32), w)
        wl = jnp.zeros(())
        if self.arm.tp_coef:   # the first action's transition; tp_loss drops every tick marked as done
            wl = self.arm.tp_coef * tp_loss(pred, mb["obs"], mb["nobs"], mb["rew"], mb["done"] | ~mb["inc"])
        return pg + cfg.vf * vl - ent_coef * ent + wl, jnp.stack([pg, vl, ent, wl, kl, clipfrac])

    def _make_batch(self, st, traj, last_v):
        """Rollout -> (PPO batch, new value-normalisation state); all statistics over included decisions."""
        cfg, vn, w = self.cfg, st["vn"], traj["inc"].astype(jnp.float32)
        val = traj["val"]
        if cfg.value_norm:
            mu, sd = _vn_stats(vn)
            val, last_v = val * sd + mu, last_v * sd + mu
        adv, ret, n = self._gae(dict(traj, val=val), last_v)
        if cfg.value_norm:
            vn = cfg.value_norm * vn + (1.0 - cfg.value_norm) * jnp.stack([_wmean(ret, w), _wmean(ret ** 2, w), jnp.ones(())])
            mu, sd = _vn_stats(vn)
            val, ret = (val - mu) / sd, (ret - mu) / sd
        m = _wmean(adv, w)
        adv = (adv - m) / (jnp.sqrt(_wmean((adv - m) ** 2, w)) + 1e-8)
        batch = {k: traj[k] for k in ("obs", "nobs", "acts", "dec", "inc", "done", "rew")}
        batch.update(adv=adv, ret=ret, val=val, n=n, logp=(traj["lps"] * self._executed(n)).sum(-1), h0=st["carry"].h[None])
        return batch, vn

    def _update(self, st):
        cfg, nmb, N = self.cfg, self.cfg.minibatches, self.cfg.num_envs
        key, kr, ku = jax.random.split(st["key"], 3)
        env_st, obs, carry, ep_ret, traj, last_v = self._rollout(st["params"], st, kr)
        batch, vn = self._make_batch(st, traj, last_v)
        ent_coef = None
        if cfg.ent_final >= 0:
            ent_coef = cfg.ent + (cfg.ent_final - cfg.ent) * st["u"].astype(jnp.float32) / max(self.n_updates - 1, 1)

        def epoch(po, kk):
            perm = jax.random.permutation(kk, N)
            mbs = jax.tree_util.tree_map(
                lambda x: x[:, perm].reshape((x.shape[0], nmb, N // nmb) + x.shape[2:]).swapaxes(0, 1), batch)

            def mb_step(c, mb):
                p, o = c
                (_, aux), g = jax.value_and_grad(self._loss_rec, has_aux=True)(p, mb, ent_coef)
                upd, o = self.opt.update(g, o, p)
                return (optax.apply_updates(p, upd), o), jnp.concatenate([aux, optax.global_norm(g)[None]])

            return jax.lax.scan(mb_step, po, mbs)

        (params, opt), aux = jax.lax.scan(epoch, (st["params"], st["opt"]), jax.random.split(ku, cfg.epochs))
        m = aux.mean((0, 1))
        share = lambda x: x.astype(jnp.float32).mean()
        stats = jnp.concatenate([m[:4], jnp.stack([traj["fin_ret"].sum(), traj["done"].sum().astype(jnp.float32)]), m[4:],
                                 jnp.stack([share(traj["acc"]), share(traj["dec"]), share(traj["dec"] & ~traj["inc"])])])
        return dict(params=params, opt=opt, env=env_st, obs=obs, carry=carry, ep_ret=ep_ret, key=key, vn=vn, u=st["u"] + 1), stats

    # -- evaluation ----------------------------------------------------------------------------------------------------
    def _make_eval_chunk(self, chunk):
        @jax.jit
        def eval_chunk(params, carry, count, env_st, obs, ach, alive, length, key):
            def body(s, k):
                c, count, env_st, obs, ach, alive, length = s
                k1, k2 = jax.random.split(k)
                a, c, rec = self._act(params, c, obs, k1)
                nobs, env_st, _, d = env_step(jax.random.split(k2, obs.shape[0]), env_st, a)
                ach = jnp.maximum(ach, masked_achievements(env_st.achievements, d[:, None], alive[:, None]))   # at EVERY tick
                count = count + (jnp.stack([rec["dec"], rec["acc"]], -1) & alive[:, None])
                length = length + alive.astype(jnp.int32)
                return (self._end(c, d), count, env_st, nobs, ach, alive & ~d, length), None

            return jax.lax.scan(body, (carry, count, env_st, obs, ach, alive, length), jax.random.split(key, chunk))[0]

        return eval_chunk

    def evaluate(self, params, seed: int, n_envs: int = 256):
        """Keys of Trainer.evaluate plus "precheck", measured on the ticks of the first episodes. In the pre-registered field
        names: f = commit_f, macs_ratio_to_control = acting_macs_rel."""
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 0xE7A1)   # as Trainer.evaluate
        kept = dict(count=jnp.zeros((n_envs, 2), jnp.int32))   # (decisions, ticks under an accepted commit) per env

        def eval_fn(params, carry, *rest):
            commit = carry if isinstance(carry, CommitCarry) else self.init_commit(n_envs)   # the loop starts with the arm's bare h
            commit, kept["count"], *out = self.eval_fn(params, commit, kept["count"], *rest)
            return (commit, *out)

        ach, length, censored = evaluate_first_episodes(self.arm, params, key, n_envs, eval_fn=eval_fn)
        out = summarize_achievements(ach)
        out.update(eval_episodes=int(n_envs), eval_censored=censored, eval_mean_length=float(length.mean()))
        decisions, committed = (int(x) for x in np.asarray(kept["count"]).sum(0))
        ticks = int(length.sum())
        macs, macs0 = self.arm.acting_macs(params)
        out["precheck"] = dict(f=committed / ticks, decisions=decisions, env_steps=ticks, decisions_per_env_step=decisions / ticks,
                               macs_per_env_step=decisions * macs / ticks, macs_ratio_to_control=decisions * macs / (ticks * macs0))
        return out

    # -- record fields -------------------------------------------------------------------------------------------------
    def run_fields(self, params) -> dict:
        macs, macs0 = self.arm.acting_macs(params)
        return dict(commit_k=self.k, commit_accept=self.accept_p, commit_head_params=n_params(params["pi"]["commit"]),
                    macs_per_decision=macs, macs_per_decision_control=macs0)

    def train_fields(self, curve) -> dict:
        """Pre-registered per-seed training fields, from the curve returned by train()."""
        return dict(train_commit_f=float(curve[:, 9].mean()),
                    train_decisions_left_out=float(curve[:, 11].sum() / curve[:, 10].sum()))
