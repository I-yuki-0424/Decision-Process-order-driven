"""Diagnosis of the commit share of the G5.2 screening arms (TASK-20261230-052): CommitCheckTrainer plus probes, same training.

Definitions: docs/experiments/2026-12-30_phase5_g52_screening/DIAGNOSIS.md. After every update five thresholds are computed, each
`quantile_threshold` at p of the check's predictions with the parameters AFTER the update; the next real rollout counts how many of
its decisions have an acting-time prediction below each of them. Probe rollouts take EXTRA env steps (`probe_steps_total`): a run
of this class is a diagnosis, never a result. The training key chain is not touched.
"""
import jax
import jax.numpy as jnp
import numpy as np

from src.pipeline.epa_commit_check import CommitCheckTrainer, quantile_threshold

PROBES = ("A", "B", "C", "E")             # carried to the next rollout; O is computed from that rollout itself
KEY_B, KEY_C, KEY_E = 0xD1A6B, 0xD1A6C, 0xD1A6E   # fold_in constants on st["key"]
BASE_COLS = 23                            # curve columns of CommitCheckTrainer
N_LEVELS = 31                             # levels p/2 .. 2p, the range of the planned feedback rule
# columns after BASE_COLS. below_*: decisions of THIS rollout under the threshold computed after the PREVIOUS update
COLS = ("decisions",) + tuple("below_" + x for x in PROBES + ("O",)) + tuple("thr_" + x for x in PROBES + ("O",)) + (
    "level_for_p",       # share of the previous update's sample A below O: the level that would have given the share p here
    "accept_mismatch",   # threshold decisions whose acceptance is not (prediction < A)
    "a_check")           # |A recomputed by the probe scan - theta of the trainer|, this update


class CommitDiagTrainer(CommitCheckTrainer):
    @property
    def probe_steps_total(self):
        return 2 * self.env_steps_total   # C and E: one extra rollout each per update

    @property
    def levels(self):
        return jnp.linspace(0.5 * self.accept_p, min(2.0 * self.accept_p, 1.0), N_LEVELS)

    def init(self, key):
        shape = (self.cfg.num_steps, self.cfg.num_envs)
        return dict(super().init(key), dg=dict(thr=jnp.zeros((len(PROBES),)), grid=jnp.zeros((N_LEVELS,)),
                                               pred=jnp.zeros(shape), dec=jnp.ones(shape, jnp.bool_)))

    def _act(self, params, c, sh, obs, k1, rule):
        a, nxt, sh, rec = super()._act(params, c, sh, obs, k1, rule)
        return a, nxt, sh, dict(rec, pred=sh.pred)   # at a decision: the new prediction

    def _rollout(self, params, st, key):
        out = super()._rollout(params, st, key)
        self._last = out
        return out

    def _predictions(self, params, st, traj, key):
        """The check's predictions along the stored states: (stored proposals, proposals drawn again from `params`)."""
        arm = self.arm

        def body(h, x):
            obs, acts, dec, done, told, kk = x
            logits, _, h2, hh = arm._core(arm.tell(params, told), h, obs)
            new = jnp.zeros_like(acts).at[:, 0].set(jax.random.categorical(kk, logits))
            ctx = arm.head_context(params, hh)
            for j in range(2, self.k + 1):
                new = new.at[:, j - 1].set(jax.random.categorical(jax.random.fold_in(kk, j), arm.head_logits(params, ctx, new, j)))
            return arm.advance(jnp.where(dec[:, None], h2, h), obs, None, done), (arm.check(params, hh, acts), arm.check(params, hh, new))

        return jax.lax.scan(body, st["carry"].h, (traj["obs"], traj["acts"], traj["dec"], traj["done"], traj["told"],
                                                  jax.random.split(key, self.cfg.num_steps)))[1]

    def _update(self, st):
        core = {x: v for x, v in st.items() if x != "dg"}
        new, stats = super()._update(core)
        traj, self._last = self._last[4], None
        prev, p, dec, pred = st["dg"], self.accept_p, traj["dec"], traj["pred"]
        n = lambda x: x.sum().astype(jnp.float32)
        below = lambda theta: n(dec & (pred < theta))

        # this rollout against the thresholds of the previous update
        o = quantile_threshold(pred, dec, p)
        thr = dec & ~traj["by_coin"]
        counts = [n(dec)] + [below(prev["thr"][i]) for i in range(len(PROBES))] + [below(o)]
        level = n(prev["dec"] & (prev["pred"] < o)) / jnp.maximum(n(prev["dec"]), 1.0)
        mismatch = n(thr & (traj["acc"] != (pred < st["theta"])))
        grid_below = jax.vmap(below)(prev["grid"])

        # thresholds for the next rollout, parameters after the update
        params, key, theta = new["params"], st["key"], new["theta"]
        pred_a, pred_b = self._predictions(params, st, traj, jax.random.fold_in(key, KEY_B))

        def probe(start, const):   # acting theta and rule of the NEXT rollout; only the start state differs between C and E
            s = dict(new, **{x: start[x] for x in ("env", "obs", "carry", "ep_ret")})
            t = CommitCheckTrainer._rollout(self, params, s, jax.random.fold_in(key, const))[4]
            return quantile_threshold(t["pred"], t["dec"], p)

        nxt = jnp.stack([theta, quantile_threshold(pred_b, dec, p), probe(st, KEY_C), probe(new, KEY_E)])
        grid = jax.vmap(lambda a: quantile_threshold(pred_a, dec, a))(self.levels)
        extra = jnp.stack(counts + [*prev["thr"], o, level, mismatch, jnp.abs(quantile_threshold(pred_a, dec, p) - theta)])
        return dict(new, dg=dict(thr=nxt, grid=grid, pred=pred_a, dec=dec)), jnp.concatenate([stats, extra, grid_below])

    def split_curve(self, curve):
        """(columns of CommitCheckTrainer, {name: per-update values}, counts below the threshold at each level (updates, levels))."""
        curve = np.asarray(curve)
        end = BASE_COLS + len(COLS)
        return curve[:, :BASE_COLS], {c: curve[:, BASE_COLS + i] for i, c in enumerate(COLS)}, curve[:, end:]
