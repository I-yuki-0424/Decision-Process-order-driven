"""Tests for the commit arms P2 / P4 (needs craftax; run in the dpod-cpu-venv container).

  python -m unittest tests.test_epa_commit

The hand cases replace the env by a scripted one: rewards, episode ends and unlocked achievements are tables over
(env, tick), the observation is a fixed function of (env, tick), and the state counts the executed env steps.
"""
import unittest
from typing import Any, NamedTuple
from unittest import mock

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from src.model.epa_policies import CNNGRUArm, GRUArm, OBS_DIM
    from src.pipeline import epa_commit as ec, epa_harness as eh
    HAVE = True
except ImportError:   # pragma: no cover - host without craftax
    HAVE = False

ARM = dict(width=16, ln=True, skip=True, tp_coef=1.0, tp_hidden=16)


class FakeState(NamedTuple):
    t: Any
    achievements: Any


class FakeEnv:
    """done / unlock: sets of (env, tick) / (env, tick, achievement)."""

    def __init__(self, n, done=(), unlock=(), ticks=64):
        self.n = n
        self.rew = jnp.asarray(np.random.RandomState(0).normal(size=(n, ticks)), jnp.float32)   # script input, not a score
        d, u = np.zeros((n, ticks), bool), np.zeros((n, ticks, 22), np.float32)
        for i, t in done:
            d[i, t] = True
        for i, t, a in unlock:
            u[i, t, a] = 1.0
        self.done, self.unlock, self.ticks = jnp.asarray(d), jnp.asarray(u), ticks

    def obs(self, t):
        return jnp.sin(jnp.arange(OBS_DIM) * 0.37 * (t[:, None] + 1) + jnp.arange(self.n)[:, None])

    def reset(self, keys):
        t = jnp.zeros((self.n,), jnp.int32)
        return self.obs(t), FakeState(t, jnp.zeros((self.n, 22)))

    def step(self, keys, st, act):
        i, t = jnp.arange(self.n), jnp.minimum(st.t, self.ticks - 1)
        d = self.done[i, t]
        ach = jnp.maximum(st.achievements, self.unlock[i, t]) * (1.0 - d[:, None])   # auto-reset on done, as the real env
        return self.obs(st.t + 1), FakeState(st.t + 1, ach), self.rew[i, t], d

    def patch(self):
        return mock.patch.multiple(eh, env_reset=self.reset, env_step=self.step), mock.patch.object(ec, "env_step", self.step)


def config(n=4, t=8, **kw):
    base = dict(total_steps=n * t * 4, num_envs=n, num_steps=t, epochs=2, minibatches=2, gamma=0.97, lam=0.625, vf=1.0,
                max_grad_norm=0.5, value_norm=0.99, adv_norm="batch", warmup=0.05)
    return eh.PPOConfig(**dict(base, **kw))


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class CommitCase(unittest.TestCase):
    def use(self, env):
        for p in env.patch():
            p.start()
            self.addCleanup(p.stop)
        return env

    def rollout(self, tr, st, seed=1):
        return jax.jit(tr._rollout)(st["params"], st, jax.random.PRNGKey(seed))

    def close(self, a, b, rtol=1e-4, atol=1e-6):
        jax.tree_util.tree_map(lambda x, y: np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol), a, b)


class TestEqualsControl(CommitCase):
    """accept_p = 0 is P0."""

    def check(self, k):
        cfg = config()
        p0, tr = eh.Trainer(GRUArm(**ARM), cfg), ec.CommitTrainer(GRUArm(**ARM), cfg, k, accept_p=0)
        s0, s1 = p0.init(jax.random.PRNGKey(3)), tr.init(jax.random.PRNGKey(3))
        shared = lambda params: {n: v for n, v in params["pi"].items() if n != "commit"}
        jax.tree_util.tree_map(np.testing.assert_array_equal, s0["params"]["pi"], shared(s1["params"]))   # same init
        env0, obs0, h0, _, t0, v0 = self.rollout(p0, s0)
        env1, obs1, c1, _, t1, v1 = self.rollout(tr, s1)
        for name in ("act", "rew", "done", "obs", "nobs"):
            np.testing.assert_array_equal(t0[name], t1[name], err_msg=name)
        jax.tree_util.tree_map(np.testing.assert_array_equal, env0, env1)
        np.testing.assert_array_equal(obs0, obs1)
        self.assertTrue(bool(t1["dec"].all() and t1["inc"].all()))
        self.close((h0, t0["val"], t0["logp"], v0), (c1.h, t1["val"], t1["lps"][..., 0], v1))

        # loss and gradients of P0's parameters on one batch
        batch, _ = tr._make_batch(s1, t1, v1)
        adv, ret = p0._gae(t0, v0)   # first update: the value statistics are still (0, 1) here
        mu, sd = eh._vn_stats(eh._vn_update(s0["vn"], ret, cfg.value_norm))
        b0 = dict(t0, adv=(adv - adv.mean()) / (adv.std() + 1e-8), ret=(ret - mu) / sd, val=(t0["val"] - mu) / sd, carry=t0["carry"][0:1])
        self.close((b0["adv"], b0["ret"]), (batch["adv"], batch["ret"]), atol=1e-5)
        (l0, _), g0 = jax.jit(jax.value_and_grad(p0._loss_rec, has_aux=True))(s0["params"], b0)
        (l1, _), g1 = jax.jit(jax.value_and_grad(tr._loss_rec, has_aux=True))(s1["params"], batch)
        self.close(l0, l1)
        self.close(g0["pi"], shared(g1), atol=1e-5)
        self.assertEqual(max(float(jnp.abs(x).max()) for x in jax.tree_util.tree_leaves(g1["pi"]["commit"])), 0.0)

        # one full update
        n0, c0 = p0.update(s0)
        n1, c1 = tr.update(s1)
        self.assertGreater(float(jnp.abs(n0["params"]["pi"]["actor"][1]["w"] - s0["params"]["pi"]["actor"][1]["w"]).max()), 1e-5)
        self.close(n0["params"]["pi"], shared(n1["params"]), rtol=1e-3, atol=2e-5)
        self.close(c0, c1[:9], rtol=1e-3, atol=1e-4)
        self.close(c1[9:], np.array([0.0, 1.0, 0.0]))

    def test_real_env(self):
        self.check(2)

    def test_episode_ends(self):
        self.use(FakeEnv(4, done={(0, 2), (0, 3), (2, 7)}))
        self.check(4)


class TestActing(CommitCase):
    def test_commit_stops_at_episode_end(self):
        env = self.use(FakeEnv(2, done={(0, 1)}))
        tr = ec.CommitTrainer(GRUArm(**ARM), config(2, 6), 4, accept_p=1)
        st = tr.init(jax.random.PRNGKey(0))
        env_st, obs, c, _, traj, _ = self.rollout(tr, st)
        dec = np.asarray(traj["dec"]).T.astype(int).tolist()
        self.assertEqual(dec, [[1, 0, 1, 0, 0, 0], [1, 0, 0, 0, 1, 0]])
        # env 0 decides at tick 2 from a zero state: value equal to the network on (0, obs at tick 2)
        fresh = tr.arm.step(st["params"], jnp.zeros((2, 16)), traj["obs"][2])[1]
        self.assertAlmostEqual(float(traj["val"][2, 0]), float(fresh[0]), places=5)
        # env 1 decides at tick 4 from the state of its decision at tick 0, not from a zero state
        h1 = tr.arm.step(st["params"], jnp.zeros((2, 16)), traj["obs"][0])[2]
        kept = tr.arm.step(st["params"], h1, traj["obs"][4])[1]
        self.assertAlmostEqual(float(traj["val"][4, 1]), float(kept[1]), places=5)
        self.assertGreater(abs(float(kept[1]) - float(tr.arm.step(st["params"], h1 * 0, traj["obs"][4])[1][1])), 1e-5)
        # executed actions are the proposals of the last decision
        acts, act = np.asarray(traj["acts"]), np.asarray(traj["act"])
        self.assertEqual(act[:2, 0].tolist(), acts[0, 0, :2].tolist())
        self.assertEqual(act[2:, 0].tolist(), acts[2, 0].tolist())
        self.assertEqual(act[:4, 1].tolist(), acts[0, 1].tolist())
        # planned length decides the inclusion; the commit of env 1 at tick 4 crosses the boundary and carries over
        self.assertEqual(np.asarray(traj["inc"]).T.astype(int).tolist(), [[1, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]])
        self.assertEqual(np.asarray(c.left).tolist(), [0, 2])
        nxt = self.rollout(tr, dict(st, env=env_st, obs=obs, carry=c), 2)
        self.assertEqual(np.asarray(nxt[4]["dec"]).T.astype(int).tolist(), [[1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0]])
        self.assertEqual(np.asarray(nxt[4]["act"])[:2, 1].tolist(), acts[4, 1, 2:].tolist())
        self.assertEqual(np.asarray(nxt[0].t).tolist(), [12, 12])   # one env step per env and tick
        self.assertEqual(env.n, 2)

    def test_open_loop(self):
        """Inside a commit a changed observation changes nothing; at a decision it does."""
        self.use(FakeEnv(8))
        tr = ec.CommitTrainer(GRUArm(**ARM), config(8), 4, accept_p=1)
        params = tr.init(jax.random.PRNGKey(0))["params"]
        o1, o2 = jax.random.normal(jax.random.PRNGKey(1), (2, 8, OBS_DIM))
        _, c, _ = tr._act(params, tr.init_commit(8), o1, jax.random.PRNGKey(2))
        a1, n1, _ = tr._act(params, c, o1, jax.random.PRNGKey(3))
        a2, n2, _ = tr._act(params, c, o2, jax.random.PRNGKey(4))
        np.testing.assert_array_equal(a1, a2)
        jax.tree_util.tree_map(np.testing.assert_array_equal, n1, n2)
        self.assertFalse(np.allclose(tr._act(params, c._replace(left=c.left * 0), o2, jax.random.PRNGKey(4))[1].h, n1.h))

    def test_later_actions_condition_on_earlier_only(self):
        arm = ec.CommitGRUArm(GRUArm(**ARM), 4)
        p = arm.init(jax.random.PRNGKey(0))
        ctx = arm.head_context(p, jnp.ones((1, 32)))
        f = lambda a, j: np.asarray(arm.head_logits(p, ctx, jnp.array([a]), j))
        np.testing.assert_array_equal(f([1, 2, 3, 4], 3), f([1, 2, 9, 9], 3))
        self.assertFalse(np.allclose(f([1, 2, 3, 4], 3), f([1, 5, 3, 4], 3), atol=1e-7))
        self.assertFalse(np.allclose(f([1, 2, 3, 4], 2), f([1, 2, 3, 4], 3), atol=1e-7))

    def test_random_acceptance_share(self):
        self.use(FakeEnv(256))
        for k, per_step in ((2, 0.75), (4, 0.625)):
            tr = ec.CommitTrainer(GRUArm(**ARM), config(256, 64), k)
            self.assertAlmostEqual(tr.accept_p, 1 / (k + 1))
            traj = self.rollout(tr, tr.init(jax.random.PRNGKey(0)))[4]
            self.assertAlmostEqual(float(traj["acc"].mean()), 0.5, delta=0.04)
            self.assertAlmostEqual(float(traj["dec"].mean()), per_step, delta=0.03)


class TestLearning(CommitCase):
    def test_gae_hand_case(self):
        """k = 2, T = 6. Env 0: commit 0-1, single 2, commit 3-4 whose first tick ends the episode, single 4, commit across the
        boundary at 5. Env 1: single 0, commits 1-2 and 3-4, single 5."""
        tr = ec.CommitTrainer(GRUArm(**ARM), config(2, 6), 2)
        g, lam = 0.97, 0.625
        b = lambda rows: jnp.asarray(np.array(rows, bool).T)
        rew = np.array([[1, 2, 3, 4, 5, 6], [1, -1, 2, -2, 3, -3]], np.float32)
        val = np.array([[.1, 9, .2, .3, .4, .5], [.6, .7, 9, .8, 9, .9]], np.float32)   # 9: ticks without a decision
        traj = dict(rew=jnp.asarray(rew.T), val=jnp.asarray(val.T), done=b([[0, 0, 0, 1, 0, 0], [0] * 6]),
                    dec=b([[1, 0, 1, 1, 1, 1], [1, 1, 0, 1, 0, 1]]), inc=b([[1, 0, 1, 1, 1, 0], [1, 1, 0, 1, 0, 1]]),
                    last=b([[0, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 1]]))
        adv, ret, n = tr._gae(traj, jnp.array([7.0, 1.5]))
        e4 = 5 + g * .5 - .4                      # next decision (tick 5) is left out: its value, advantage 0
        e3 = 4 - .3                               # episode end inside the commit: no bootstrap
        e2 = 3 + g * .3 - .2 + g * lam * e3
        e0 = 1 + g * 2 + g ** 2 * .2 - .1 + g ** 2 * lam * e2
        f5 = -3 + g * 1.5 - .9                    # next decision is the tick after the rollout: last value
        f3 = -2 + g * 3 + g ** 2 * .9 - .8 + g ** 2 * lam * f5
        f1 = -1 + g * 2 + g ** 2 * .8 - .7 + g ** 2 * lam * f3
        f0 = 1 + g * .7 - .6 + g * lam * f1
        want = np.array([[e0, 0, e2, e3, e4, 0], [f0, f1, 0, f3, 0, f5]])
        np.testing.assert_allclose(np.asarray(adv).T, want, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(ret - traj["val"]).T, want, rtol=1e-4, atol=1e-5)
        self.assertEqual(np.asarray(n).T[0, [0, 2, 3, 4]].tolist(), [2, 1, 1, 1])
        self.assertEqual(np.asarray(n).T[1, [0, 1, 3, 5]].tolist(), [1, 2, 2, 1])

    def test_loss_recomputes_logp_and_ignores_left_out_ticks(self):
        self.use(FakeEnv(16, done={(0, 1), (3, 4), (5, 6), (7, 0)}))
        tr = ec.CommitTrainer(GRUArm(**ARM), config(16, 8), 4, accept_p=0.5)
        st = tr.init(jax.random.PRNGKey(0))
        env_st, obs, c, _, _, _ = self.rollout(tr, st)
        self.assertTrue(bool((c.left > 0).any()))
        st = dict(st, env=env_st, obs=obs, carry=c)   # second rollout: starts inside running commits, h0 != 0
        *_, traj, last_v = self.rollout(tr, st, 2)
        batch, _ = tr._make_batch(st, traj, last_v)
        value, _, lps, _ = tr._forward_rec(st["params"], batch)
        dec, inc = np.asarray(batch["dec"]), np.asarray(batch["inc"])
        self.assertTrue((dec & ~inc).any() and (~dec).any() and (np.asarray(batch["n"])[inc] > 1).any())
        np.testing.assert_allclose(np.asarray((lps * tr._executed(batch["n"])).sum(-1))[inc], np.asarray(batch["logp"])[inc], atol=1e-5)
        np.testing.assert_allclose(np.asarray(value)[dec], np.asarray(traj["val"])[dec], atol=1e-5)
        self.assertAlmostEqual(float(batch["adv"][inc].mean()), 0.0, places=4)
        self.assertAlmostEqual(float(batch["adv"][inc].std()), 1.0, places=3)
        loss = jax.jit(lambda b: tr._loss_rec(st["params"], b)[0])
        out = jnp.asarray(~inc)
        noisy = dict(batch, **{k: jnp.where(out, 50.0, batch[k]) for k in ("adv", "ret", "val", "logp", "rew")})
        self.assertAlmostEqual(float(loss(batch)), float(loss(noisy)), places=5)
        # the later actions of an accepted commit do train the head
        g = jax.grad(lambda p: tr._loss_rec(p, batch)[0])(st["params"])["pi"]["commit"]
        self.assertGreater(float(jnp.abs(g["o"]["w"]).max()), 1e-6)

    def test_update_statistics(self):
        self.use(FakeEnv(4, done={(1, 2)}))
        tr = ec.CommitTrainer(GRUArm(**ARM), config(4, 6), 4, accept_p=1)
        params, curve, _ = tr.train(0)
        self.assertTrue(np.isfinite(curve).all() and all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(params)))
        self.assertEqual(curve.shape, (tr.n_updates, 12))
        # first update: decisions at ticks 0, 4 (three envs, the second left out) and 0, 3 (env 1, the second left out)
        np.testing.assert_allclose(curve[0, 9:], [1.0, 8 / 24, 4 / 24], rtol=1e-5)
        self.assertEqual(curve[0, 5], 1.0)
        self.assertAlmostEqual(tr.train_fields(curve[:1])["train_decisions_left_out"], 0.5, places=5)


class TestEvaluation(CommitCase):
    def test_achievements_inside_a_commit(self):
        """Env 0: unlocked at step 2 of a commit whose step 3 ends the episode. Env 1: unlocked on the ending tick itself, not
        visible for any arm (section 5.5). Env 2: unlocked in the next life. Env 3: unlocked in the last commit, step 1."""
        self.use(FakeEnv(4, done={(0, 2), (1, 2), (2, 2), (3, 5)}, unlock={(0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6)}))
        for p in (0, 1):
            tr = ec.CommitTrainer(GRUArm(**ARM), config(), 4, accept_p=p)
            rates = np.array(tr.evaluate(tr.init(jax.random.PRNGKey(0))["params"], 5, n_envs=4)["achievement_rates_pct"])
            self.assertEqual(np.flatnonzero(rates).tolist(), [3, 6])

    def test_counters_hand_case(self):
        """Episodes of 6 and 3 ticks, k = 4, always accepted: decisions at ticks 0, 4 and 0."""
        self.use(FakeEnv(2, done={(0, 5), (1, 2)}))
        arm = GRUArm(**ARM)
        tr = ec.CommitTrainer(arm, config(2), 4, accept_p=1)
        params = tr.init(jax.random.PRNGKey(0))["params"]
        p0 = 1345 * 16 + 16 * 48 + 16 * 48 + 32 * 16 + 16 * 17
        full = p0 + 32 * 128 + 3 * (54 * 128 + 128 * 17)
        out = tr.evaluate(params, 5, n_envs=2)
        pre = out["precheck"]
        self.assertEqual((pre["f"], pre["decisions"], pre["env_steps"]), (1.0, 3, 9))
        self.assertAlmostEqual(pre["decisions_per_env_step"], 3 / 9)
        self.assertAlmostEqual(pre["macs_per_env_step"], 3 * full / 9)
        self.assertAlmostEqual(pre["macs_ratio_to_control"], 3 * full / (9 * p0))
        self.assertEqual(out["eval_mean_length"], 4.5)
        pre = ec.CommitTrainer(arm, config(2), 4, accept_p=0).evaluate(params, 5, n_envs=2)["precheck"]
        self.assertEqual((pre["f"], pre["decisions"], pre["env_steps"]), (0.0, 9, 9))

    def test_same_scores_as_control_without_acceptance(self):
        """Real env, first 250 ticks: identical achievements, lengths and states as the control's evaluator."""
        arm = GRUArm(**ARM)
        p0, tr = eh.Trainer(arm, config()), ec.CommitTrainer(arm, config(), 2, accept_p=0)
        params = tr.init(jax.random.PRNGKey(0))["params"]
        obs, env_st = eh.env_reset(jax.random.split(jax.random.PRNGKey(1), 4))
        rest = (env_st, obs, jnp.zeros((4, 22)), jnp.ones((4,), bool), jnp.zeros((4,), jnp.int32), jax.random.PRNGKey(2))
        a = p0.eval_fn(params, arm.init_carry(4), *rest)
        b = tr.eval_fn(params, tr.init_commit(4), jnp.zeros((4, 2), jnp.int32), *rest)
        for x, y in zip(a[3:], b[4:]):
            np.testing.assert_array_equal(x, y)
        self.assertGreater(float(a[3].sum()), 0.0)


class TestBudgetAndSize(CommitCase):
    def test_pre_registered_sizes(self):
        cfg = eh.PPOConfig(total_steps=1_000_000, num_envs=64, num_steps=64, epochs=4, minibatches=8, lr=1e-3, gamma=0.97, lam=0.625,
                           vf=1.0, max_grad_norm=0.5, value_norm=0.99, adv_norm="batch", warmup=0.05)
        arm = GRUArm(256, ln=True, skip=True, tp_coef=1.0)
        self.assertEqual(arm.param_counts(jax.eval_shape(arm.init, jax.random.PRNGKey(0))), (1254358, 879763))
        for k, counts, macs in ((2, (1324519, 949924), 872960 + 70016), (4, (1329127, 954532), 872960 + 92800)):
            tr = ec.CommitTrainer(arm, cfg, k)
            shapes = jax.eval_shape(tr.arm.init, jax.random.PRNGKey(0))
            self.assertEqual((tr.n_updates, tr.steps_per_update, tr.env_steps_total, tr.aux_steps_total), (244, 4096, 999424, 0))
            self.assertEqual(tr.arm.param_counts(shapes), counts)
            self.assertEqual(tr.arm.acting_macs(shapes), (macs, 872960))
            self.assertEqual(tr.arm.name + tr.name_suffix, f"gru256+ln+skip+tp1+commit{k}rand")
            self.assertEqual(tr.run_fields(shapes)["commit_k"], k)

    def test_env_steps_executed(self):
        """The env itself counts the steps of a training run."""
        self.use(FakeEnv(4))
        tr = ec.CommitTrainer(GRUArm(**ARM), config(), 4)
        st = tr.init(jax.random.PRNGKey(0))
        for _ in range(tr.n_updates):
            st, _ = tr.update(st)
        self.assertEqual(int(st["env"].t.sum()), tr.env_steps_total)

    def test_refuses_other_arms(self):
        for bad in (CNNGRUArm(16, 4, 4), GRUArm(16, ev_coef=1.0)):
            with self.assertRaises(ValueError):
                ec.CommitTrainer(bad, config(), 2)
        with self.assertRaises(ValueError):
            ec.CommitTrainer(GRUArm(16), config(adv_norm="minibatch"), 2)


if __name__ == "__main__":
    unittest.main()
