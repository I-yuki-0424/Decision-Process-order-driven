"""Tests for the G5.2 screening arms R2, R4, L2, L4 (needs craftax; run in the dpod-cpu-venv container).

  python -m unittest tests.test_epa_commit_check

Numbers in the class docstrings are those of the pre-registration, section 7. The scripted env is that of test_epa_commit.
"""
import unittest
from unittest import mock

import numpy as np

from tests import test_epa_commit as base

HAVE, ARM, config = base.HAVE, base.ARM, base.config
if HAVE:
    import jax
    import jax.numpy as jnp
    import optax
    from src.model.epa_policies import N_ACT, GRUArm, OBS_DIM
    from src.pipeline import epa_commit as ec, epa_commit_check as cc, epa_harness as eh

NEW = ("commit", "told")


def trainer(cfg, k, check="random", **kw):
    return cc.CommitCheckTrainer(GRUArm(**ARM), cfg, k, check, **kw)


def leaves_max(tree):
    return max(float(jnp.abs(x).max()) for x in jax.tree_util.tree_leaves(tree))


class Case(base.CommitCase):
    def use(self, env):
        super().use(env)
        p = mock.patch.object(cc, "env_step", env.step)
        p.start()
        self.addCleanup(p.stop)
        return env

    def start(self, tr, seed=0, **over):
        """Initial state with a visible told input and a head that is not uniform."""
        st = tr.init(jax.random.PRNGKey(seed))
        pi = dict(st["params"]["pi"])
        pi["told"] = 0.5 * jax.random.normal(jax.random.PRNGKey(7), pi["told"].shape)
        pi["commit"] = dict(pi["commit"], o=jax.tree_util.tree_map(lambda x: 100.0 * x, pi["commit"]["o"]))
        pi["actor"] = [pi["actor"][0], jax.tree_util.tree_map(lambda x: 100.0 * x, pi["actor"][1])]
        return dict(st, params=dict(st["params"], pi=pi), **over)

    def median_theta(self, tr, st):
        """A threshold that accepts about half of the proposals of the first tick."""
        *_, rec = tr._act(st["params"], st["carry"], tr.init_shadow(tr.cfg.num_envs), st["obs"], jax.random.PRNGKey(0), cc._rule(True, 0, 0, 0))
        g = tr.arm.check(st["params"], self.features(tr, st), rec["acts"])
        return jnp.median(g)

    def features(self, tr, st):
        return tr.arm._core(tr.arm.tell(st["params"], st["carry"].told), st["carry"].h, st["obs"])[3]


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestEqualsControl(Case):
    """No. 1: acceptance 0 is P0, with the told input and the check present."""

    def check_equal(self, k, kind):
        cfg = config()
        p0, tr = eh.Trainer(GRUArm(**ARM), cfg), trainer(cfg, k, kind, accept_p=0)
        s0, s1 = p0.init(jax.random.PRNGKey(3)), tr.init(jax.random.PRNGKey(3))
        shared = lambda params: {n: v for n, v in params["pi"].items() if n not in NEW}
        jax.tree_util.tree_map(np.testing.assert_array_equal, s0["params"]["pi"], shared(s1["params"]))
        env0, obs0, h0, _, t0, v0 = self.rollout(p0, s0)
        env1, obs1, c1, _, t1, v1 = self.rollout(tr, s1)
        for name in ("act", "rew", "done", "obs", "nobs"):
            np.testing.assert_array_equal(t0[name], t1[name], err_msg=name)
        jax.tree_util.tree_map(np.testing.assert_array_equal, env0, env1)
        np.testing.assert_array_equal(obs0, obs1)
        self.assertTrue(bool(t1["dec"].all() and t1["inc"].all() and (t1["told"] == N_ACT).all()) and not bool(t1["lab"].any()))
        self.close((h0, t0["val"], t0["logp"], v0), (c1.h, t1["val"], t1["lps"][..., 0], v1))

        batch, _ = tr._make_batch(s1, t1, v1)
        adv, ret = p0._gae(t0, v0)
        mu, sd = eh._vn_stats(eh._vn_update(s0["vn"], ret, cfg.value_norm))
        b0 = dict(t0, adv=(adv - adv.mean()) / (adv.std() + 1e-8), ret=(ret - mu) / sd, val=(t0["val"] - mu) / sd, carry=t0["carry"][0:1])
        (l0, _), g0 = jax.jit(jax.value_and_grad(p0._loss_rec, has_aux=True))(s0["params"], b0)
        (l1, _), g1 = jax.jit(jax.value_and_grad(tr._loss_rec, has_aux=True))(s1["params"], batch)   # no label: no check loss
        self.close(l0, l1)
        self.close(g0["pi"], shared(g1), atol=1e-5)
        self.assertEqual(leaves_max([g1["pi"][n] for n in NEW]), 0.0)

        n0, c0 = p0.update(s0)
        n1, c1 = tr.update(s1)
        self.close(n0["params"]["pi"], shared(n1["params"]), rtol=1e-3, atol=2e-5)
        self.close(c0, c1[:9], rtol=1e-3, atol=1e-4)
        self.assertEqual(leaves_max(n1["params"]["pi"]["told"]), 0.0)

    def test_real_env(self):
        self.check_equal(2, "random")

    def test_episode_ends(self):
        self.use(base.FakeEnv(4, done={(0, 2), (0, 3), (2, 7)}))
        self.check_equal(4, "learned")


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestActing(Case):
    def test_open_loop(self):
        """No. 2: inside an accepted commit another observation changes neither action, h, prediction nor acceptance, only
        the harm."""
        self.use(base.FakeEnv(8))
        tr = trainer(config(8), 4, "learned")
        st = self.start(tr)
        rule = cc._rule(False, 0, 0, self.median_theta(tr, st))
        o1, o2 = jax.random.normal(jax.random.PRNGKey(1), (2, 8, OBS_DIM))
        _, c, sh, _ = tr._act(st["params"], st["carry"], tr.init_shadow(8), st["obs"], jax.random.PRNGKey(0), rule)
        acc = np.asarray(c.accepted)
        self.assertTrue(acc.any() and (~acc).any())
        a1, n1, s1, _ = tr._act(st["params"], c, sh, o1, jax.random.PRNGKey(3), rule)
        a2, n2, s2, _ = tr._act(st["params"], c, sh, o2, jax.random.PRNGKey(4), rule)
        for x, y in zip((a1, s1.pred, *n1), (a2, s2.pred, *n2)):
            np.testing.assert_array_equal(np.asarray(x)[acc], np.asarray(y)[acc])
        self.assertGreater(float(jnp.abs(s1.harm - s2.harm)[acc].min()), 1e-6)
        self.assertFalse(np.allclose(n1.h[~acc], n2.h[~acc]))   # a rejected env looks

    def test_threshold_and_evaluation_rule(self):
        """No. 10: which decisions are coin decisions; a threshold decision accepts exactly if g < theta."""
        self.use(base.FakeEnv(64))
        for kind, u, coin_share in (("random", 50, 1.0), ("learned", 11, 1.0), ("learned", 12, 0.1)):
            tr = trainer(config(64, 32), 2, kind)
            st = self.start(tr, u=jnp.asarray(u))
            st["theta"] = self.median_theta(tr, st)
            traj = self.rollout(tr, st)[4]
            dec, by_coin = np.asarray(traj["dec"]), np.asarray(traj["by_coin"])
            self.assertAlmostEqual(by_coin[dec].mean(), coin_share, delta=0.04 if coin_share < 1 else 0)
            if coin_share < 1:
                g = tr._forward_all(st["params"], tr._make_batch(st, traj, jnp.zeros(64))[0])[4]
                thr = dec & ~by_coin & (np.abs(np.asarray(g) - float(st["theta"])) > 1e-6)
                np.testing.assert_array_equal(np.asarray(traj["acc"])[thr], (np.asarray(g) < float(st["theta"]))[thr])
                self.assertTrue(0.05 < np.asarray(traj["acc"])[thr].mean() < 0.95)

    def test_no_coin_in_the_evaluation_of_l(self):
        self.use(base.FakeEnv(4, done={(i, 7) for i in range(4)}))
        tr = trainer(config(), 2, "learned", coin_share=1.0)
        params = tr.init(jax.random.PRNGKey(0))["params"]
        for theta, f in ((-1e6, 0.0), (1e6, 1.0)):
            out = tr.evaluate(dict(params, thr={"theta": jnp.float32(theta)}), 5, n_envs=4)
            self.assertEqual(out["precheck"]["f"], f)
            self.assertEqual(out["eval_accept0"]["commit_f"], 0.0)
        self.assertEqual(out["eval_harm_commits"], 16)

    def test_told(self):
        """No. 3: env 0 dies at the 2nd tick of a commit, env 1 at the 4th (= last) of one, env 2 never. k = 4."""
        self.use(base.FakeEnv(3, done={(0, 1), (1, 3)}, ticks=12))
        tr = trainer(config(3, 10, minibatches=1), 4, accept_p=1)
        st = self.start(tr)
        _, _, c, _, traj, _ = self.rollout(tr, st)
        dec, told, acts = (np.asarray(traj[x]) for x in ("dec", "told", "acts"))
        self.assertEqual([np.flatnonzero(d).tolist() for d in dec.T], [[0, 2, 6], [0, 4, 8], [0, 4, 8]])
        none = [N_ACT] * 4
        self.assertEqual([told[t, 0].tolist() for t in (0, 2, 6)], [none, none, acts[2, 0].tolist()])
        self.assertEqual([told[t, 1].tolist() for t in (0, 4, 8)], [none, none, acts[4, 1].tolist()])
        self.assertEqual([told[t, 2].tolist() for t in (0, 4, 8)], [none, acts[0, 2].tolist(), acts[4, 2].tolist()])
        # the value at a told decision is that of the network with those actions, and differs from "none"
        h = tr.arm.step(st["params"], jnp.zeros((3, 16)), traj["obs"][0])[2]
        v = lambda x: float(tr.arm.step(tr.arm.tell(st["params"], jnp.asarray(x)), h, traj["obs"][4])[1][2])
        self.assertAlmostEqual(float(traj["val"][4, 2]), v(told[4]), places=5)
        self.assertGreater(abs(v(told[4]) - v(np.full((3, 4), N_ACT))), 1e-4)
        # after a rejection: none, although the decision before it was told something
        c = c._replace(left=c.left * 0, told=jnp.zeros((3, 4), jnp.int32))
        _, c, *_ = tr._act(st["params"], c, tr.init_shadow(3), st["obs"], jax.random.PRNGKey(0), cc._rule(True, 0, 0, 0))
        self.assertTrue(bool((tr._end(c, jnp.zeros(3, bool)).told == N_ACT).all()))


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestLearning(Case):
    def test_labels(self):
        """No. 4: which commits have a label, and its value against a plain loop with an explicit shadow state."""
        self.use(base.FakeEnv(12, done={(0, 1), (1, 2), (2, 5), (3, 8), (4, 1), (4, 5), (5, 2), (5, 6), (6, 3), (6, 7), (7, 0), (7, 4)}))
        for k in (2, 4):
            tr = trainer(config(12, 11), k, accept_p=0.6)
            st = self.start(tr)
            env_st, obs, c, *_ = self.rollout(tr, st)
            st = dict(st, env=env_st._replace(t=env_st.t * 0), obs=obs, carry=c)   # starts inside running commits
            params, traj = st["params"], self.rollout(tr, st, 2)[4]
            tj = {n: np.asarray(v) for n, v in traj.items()}
            step = jax.jit(lambda told, h, o: tr.arm._core(tr.arm.tell(params, told), h, o))
            none, T, n = jnp.full((12, k), N_ACT), 11, 0
            h, seen = c.h, dict(cut=0, cross=0, full=0, ended_by_last=0)
            for t in range(T):
                _, _, h2, hh = step(traj["told"][t], h, traj["obs"][t])
                for i in np.flatnonzero(tj["dec"][t]):
                    accepted, died = tj["acc"][t, i], tj["done"][t:t + k - 1, i].any()
                    full = bool(accepted and t + k <= T and not died)
                    self.assertEqual(bool(tj["lab"][t, i]), full)
                    seen["cut"] += bool(accepted and died)
                    seen["cross"] += bool(accepted and t + k > T)
                    seen["full"] += full
                    if full:
                        seen["ended_by_last"] += bool(tj["done"][t + k - 1, i])
                        s, harm, ctx = h2, 0.0, tr.arm.head_context(params, hh)
                        for j in range(2, k + 1):
                            look, _, s, _ = step(none, s, traj["obs"][t + j - 1])
                            p = np.asarray(jax.nn.softmax(look))[i].astype(float)
                            q = np.asarray(jax.nn.softmax(tr.arm.head_logits(params, ctx, traj["acts"][t], j)))[i].astype(float)
                            harm += sum(a * np.log(a / b) for a, b in zip(p, q))
                        self.assertGreater(harm, 1e-3)
                        np.testing.assert_allclose(tj["harm"][t, i], harm, rtol=2e-3)
                h = jnp.where(traj["dec"][t][:, None], h2, h) * (1.0 - traj["done"][t][:, None])
            self.assertFalse(tj["lab"][~tj["dec"]].any())
            self.assertGreater(min(seen.values()), 0, seen)

    def second_rollout(self, k, kind, coin_share=0.5):
        """A rollout that starts inside running commits, with told decisions, episode ends and, for L, both kinds of decision."""
        self.use(base.FakeEnv(16, done={(0, 1), (3, 4), (5, 6), (7, 0), (2, 10)}))
        tr = trainer(config(16, 8), k, kind, coin_share=coin_share, f=0.8)   # f = 0.8: enough accepted coins
        st = self.start(tr, u=jnp.asarray(20))
        st["theta"] = self.median_theta(tr, st)
        env_st, obs, c, *_ = self.rollout(tr, st)
        self.assertTrue(bool((c.left > 0).any() and ((c.left == 0) & (c.told < N_ACT).all(1)).any()))
        st = dict(st, env=env_st, obs=obs, carry=c)
        *_, traj, last_v = self.rollout(tr, st, 2)
        return tr, st, traj, tr._make_batch(st, traj, last_v)[0]

    def test_loss_recomputes_logp(self):
        """No. 6, and the actions counted by section 5.1."""
        for k, kind in ((2, "random"), (4, "learned")):
            tr, st, traj, batch = self.second_rollout(k, kind)
            value, _, lps, _, _ = tr._forward_all(st["params"], batch)
            dec, inc, thr = np.asarray(traj["dec"]), np.asarray(traj["inc"]), ~np.asarray(traj["by_coin"])
            self.assertTrue((dec & ~inc).any() and (inc & (np.asarray(traj["told"]) < N_ACT).all(-1)).any())
            np.testing.assert_allclose(np.asarray((lps * tr._executed(batch["n"])).sum(-1))[inc], np.asarray(batch["logp"])[inc], atol=1e-5)
            np.testing.assert_allclose(np.asarray(value)[dec], np.asarray(traj["val"])[dec], atol=1e-5)
            self.assertLess(abs(float(tr._loss_rec(st["params"], batch)[1][4])), 1e-6)
            n = np.asarray(batch["n"])
            self.assertEqual(bool((inc & thr).any()), kind == "learned")
            self.assertTrue((n[inc & thr] == k).all())
            self.assertTrue((n[inc & ~thr & ~np.asarray(traj["acc"])] == 1).all())
            g = jax.grad(lambda p: tr._loss_rec(p, batch)[0])(st["params"])["pi"]
            self.assertGreater(min(leaves_max(g["told"]), leaves_max(g["commit"])), 1e-6)

    def test_rejected_proposals_in_the_loss(self):
        """No. 7."""
        tr, st, traj, batch = self.second_rollout(4, "learned")
        tr.chk_coef = 0.0
        rej = batch["inc"] & ~traj["acc"]
        ppo = lambda b: float(tr._loss_rec(st["params"], b)[0])
        for kind, same in ((traj["by_coin"], True), (~traj["by_coin"], False)):
            where = rej & kind
            self.assertTrue(bool(where.any()))
            other = batch["acts"].at[..., 1:].set((batch["acts"][..., 1:] + 3) % N_ACT)
            changed = dict(batch, acts=jnp.where(where[..., None], other, batch["acts"]))
            self.assertEqual(abs(ppo(changed) - ppo(batch)) < 1e-6, same)

    def test_check_loss_is_separate(self):
        """No. 5: without the check's loss every pi parameter gets the same update; the check itself learns."""
        tr, st, _, batch = self.second_rollout(2, "learned")
        self.assertGreater(int(batch["lab"].sum()), 0)

        def one(coef):
            tr.chk_coef = coef
            g = jax.grad(lambda p: tr._loss_rec(p, batch)[0])(st["params"])
            upd, _ = tr.opt.update(g, st["opt"], st["params"])
            return g, optax.apply_updates(st["params"], upd)

        (g1, p1), (g0, p0) = one(1.0), one(0.0)
        self.close((g1["pi"], p1["pi"]), (g0["pi"], p0["pi"]), rtol=1e-6, atol=1e-9)
        self.assertEqual(leaves_max(g0["chk"]), 0.0)
        self.assertGreater(leaves_max(g1["chk"]), 1e-4)
        only = jax.grad(lambda p: ((tr._forward_all(p, batch)[4] - batch["harm"]) ** 2 * batch["lab"]).sum())(st["params"])
        self.assertEqual(leaves_max(only["pi"]), 0.0)
        # the check's parameters move in a real update
        tr.chk_coef = 1.0
        new, stats = tr.update(dict(st, u=jnp.asarray(20)))
        self.assertTrue(np.isfinite(np.asarray(stats)).all())
        self.assertGreater(leaves_max(jax.tree_util.tree_map(jnp.subtract, new["params"]["chk"], st["params"]["chk"])), 0.0)

    def test_inclusion_at_the_end_of_a_rollout(self):
        """No. 8, k = 4, T = 8. Inclusion is decided only by the kind of decision, its acceptance and its tick; GAE equals a plain loop."""
        tr, st, traj, _ = self.second_rollout(4, "learned")
        tj = {n: np.asarray(v) for n, v in traj.items()}
        T, k, cases = 8, 4, set()
        for t, i in zip(*np.nonzero(tj["dec"])):
            coin, acc = bool(tj["by_coin"][t, i]), bool(tj["acc"][t, i])
            self.assertEqual(bool(tj["inc"][t, i]), t + (1 if coin and not acc else k) <= T)
            if t + k > T:
                cases.add((coin, acc))
        self.assertEqual(len(cases), 4)
        last_v = jnp.arange(16.0)
        adv, _, _ = tr._gae(traj, last_v)
        g, lam = 0.97, 0.625
        for i in range(16):
            nxt_adv, nxt_v = 0.0, float(last_v[i])
            for t in reversed(np.flatnonzero(tj["dec"][:, i])):
                end = t
                while end < T - 1 and not tj["last"][end, i]:
                    end += 1
                R = sum(g ** (u - t) * tj["rew"][u, i] for u in range(t, end + 1))
                boot = 0.0 if tj["done"][end, i] else g ** (end + 1 - t)
                want = R + boot * nxt_v - tj["val"][t, i] + boot * lam * nxt_adv if tj["inc"][t, i] else 0.0
                self.assertAlmostEqual(float(adv[t, i]), want, places=4)
                nxt_adv, nxt_v = want, tj["val"][t, i]


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestThreshold(Case):
    def test_quantile_rule(self):
        """No. 9, first part."""
        rs = np.random.RandomState(0)
        pred, dec = jnp.asarray(rs.normal(size=(40, 25)), jnp.float32), jnp.asarray(rs.rand(40, 25) < 0.7)
        for p in (0.0, 0.213115, 0.351351, 1.0):
            theta = cc.quantile_threshold(pred, dec, p)
            self.assertEqual(int(((pred < theta) & dec).sum()), round(p * int(dec.sum())))
        self.assertAlmostEqual(float(cc.quantile_threshold(jnp.array([[4.0, 1.0, -9.0, 2.0]]), jnp.array([[True, True, False, True]]), 1 / 3)), 1.5)
        self.assertAlmostEqual(cc.accept_prob(0.52, 2), 0.351351, places=6)
        self.assertAlmostEqual(cc.accept_prob(0.52, 4), 0.213115, places=6)

    def test_short_real_run(self):
        """No. 9 and 10 on the real env: f near its target after the coin phase, the frozen threshold, the recorded fields."""
        n, t, updates = 32, 32, 30
        tr = trainer(config(n, t, total_steps=n * t * updates, epochs=2), 2, "learned")
        params, curve, _ = tr.train(0)
        self.assertEqual(curve.shape, (updates, 23))
        self.assertTrue(np.isfinite(curve).all())
        self.assertTrue((curve[:12, cc.C_THR] == 0).all() and (curve[12:, cc.C_THR] > 0).all())
        f = tr.train_fields(curve)
        self.assertAlmostEqual(f["train_thr_f"], 0.52, delta=0.05)
        self.assertAlmostEqual(f["train_commit_f_post"], 0.52, delta=0.05)
        self.assertAlmostEqual(f["train_coin_share"], 0.1, delta=0.02)
        self.assertGreater(f["chk_labels_total"], 1000)
        self.assertTrue(0.0 <= f["chk_cut_share"] < 0.1)
        self.assertEqual({len(f[x]) for x in ("chk_threshold_curve", "chk_level_curve", "chk_loss_curve", "chk_grad_norm_curve", "head_entropy_curve")}, {10})
        self.assertAlmostEqual(float(params["thr"]["theta"]), float(curve[-1, cc.C_THETA]), places=6)   # round(0.04 x 30) = 1
        self.assertAlmostEqual(tr.run_fields(params)["chk_threshold"], float(params["thr"]["theta"]))
        self.assertEqual(f["chk_level"], float(curve[-1, cc.C_LEVEL]))

    def test_final_threshold_is_the_mean_of_the_last_ten(self):
        tr = trainer(config(total_steps=4 * 8 * 244), 2, "learned")
        curve = np.random.RandomState(0).normal(size=(244, 23)).astype(np.float32)   # made-up columns, not a score
        with mock.patch.object(eh.Trainer, "train", lambda *a: ({"pi": 0, "chk": 0}, curve, 0.0)):
            params = tr.train(0)[0]
        self.assertAlmostEqual(float(params["thr"]["theta"]), float(curve[-10:, cc.C_THETA].mean()), places=6)


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestLevel(Case):
    """Amendment 2: the quantile level follows the share of decisions below the theta in force."""

    OTHER = [i for i in range(23) if i not in (cc.C_THETA, cc.C_LEVEL)] if HAVE else []

    def test_constants(self):
        tr = trainer(config(), 2, "learned")
        self.assertEqual((tr.level_gain, cc.LEVEL_GAIN, cc.LEVEL_MIN, cc.LEVEL_MAX), (0.25, 0.25, 0.5, 2.0))

    def test_update_equals_a_plain_loop(self):
        """Made-up predictions: 1st update, free steps, upper and lower bound; ticks without a decision do not count."""
        tr, rs = trainer(config(), 4, "learned"), np.random.RandomState(0)
        p = tr.accept_p
        level, want, seen = tr.init(jax.random.PRNGKey(0))["level"], None, set()
        for u, theta in enumerate([9.0, 0.0, -0.5] + 8 * [-9.0] + [0.3] + 8 * [9.0]):
            pred, dec = rs.normal(size=(8, 4)).astype(np.float32), rs.rand(8, 4) < 0.6
            level = tr._next_level(dict(u=jnp.asarray(u), theta=jnp.float32(theta), level=level), dict(pred=jnp.asarray(pred), dec=jnp.asarray(dec)))
            if u == 0:
                want = p
            else:
                below = [pred[t, i] < theta for t in range(8) for i in range(4) if dec[t, i]]
                want = want + 0.25 * (p - sum(below) / len(below))
                seen.add("low" if want < p / 2 else "high" if want > 2 * p else "free")
                want = max(p / 2, min(2 * p, want))
            self.assertAlmostEqual(float(level), want, places=6)
        self.assertEqual(seen, {"low", "high", "free"})

    def test_real_updates(self):
        """What _update records, against its own rollout repeated outside it; b counts the coin phase and coin decisions."""
        self.use(base.FakeEnv(16, done={(0, 1), (3, 4), (5, 6)}))
        tr = trainer(config(16, 8), 2, "learned", coin_updates=2, coin_share=0.5)
        st, want, p = self.start(tr), None, tr.accept_p
        for u in range(5):
            traj = self.rollout_of_update(tr, st)
            dec, pred, theta = np.asarray(traj["dec"]), np.asarray(traj["pred"]), float(st["theta"])
            thr = dec & ~np.asarray(traj["by_coin"])
            self.assertEqual(bool(thr.any()), u >= 2)
            np.testing.assert_array_equal(np.asarray(traj["acc"])[thr], (pred < theta)[thr])
            b = (pred[dec] < theta).mean()
            want = p if u == 0 else max(p / 2, min(2 * p, want + 0.25 * (p - b)))
            old, (st, stats) = st, tr.update(st)
            self.assertAlmostEqual(float(stats[cc.C_LEVEL]), want, places=5)
            self.assertEqual((float(stats[cc.C_LEVEL]), float(stats[cc.C_THETA])), (float(st["level"]), float(st["theta"])))
            # theta is the quantile at that level of the predictions with the new parameters
            g = tr._forward_all(st["params"], dict(traj, h0=old["carry"].h[None]))[4]
            self.assertAlmostEqual(float(st["theta"]), float(cc.quantile_threshold(g, traj["dec"], st["level"])), places=5)

    def rollout_of_update(self, tr, st):
        return jax.jit(tr._rollout)(st["params"], st, jax.random.split(st["key"], 3)[1])[4]

    def test_steady_bias_is_removed(self):
        """The sample the quantile is taken from lies 0.3 below the next one, as in DIAGNOSIS.md (made-up predictions)."""
        def share(gain, k):
            tr, rs = trainer(config(), k, "learned"), np.random.RandomState(1)
            tr.level_gain = gain
            dec, st, out = jnp.ones((64, 64), bool), dict(theta=jnp.zeros(()), level=jnp.float32(tr.accept_p)), []
            for u in range(120):
                pred = jnp.asarray(rs.normal(size=(64, 64)), jnp.float32)
                out.append(float((pred < st["theta"]).mean()))
                level = tr._next_level(dict(st, u=jnp.asarray(u)), dict(pred=pred, dec=dec))
                st = dict(theta=cc.quantile_threshold(pred - 0.3, dec, level), level=level)
            return np.mean(out[40:]) - tr.accept_p

        for k in (2, 4):
            self.assertLess(share(0.0, k), -0.05)
            self.assertAlmostEqual(share(0.25, k), 0.0, delta=0.003)

    def both_gains(self, kind, updates, **kw):
        out = []
        for gain in (0.0, 0.25):
            tr = trainer(config(16, 8, total_steps=16 * 8 * 6), 2, kind, **kw)
            tr.level_gain = gain
            st, rows = tr.init(jax.random.PRNGKey(4)), []
            for _ in range(updates):
                st, stats = tr.update(st)
                rows.append(np.asarray(stats))
            out.append((tr, st, np.stack(rows)))
        (_, s0, c0), (_, s1, c1) = out
        np.testing.assert_array_equal(c0[:, self.OTHER], c1[:, self.OTHER])
        same = lambda s: {n: v for n, v in s.items() if n not in ("theta", "level")}
        jax.tree_util.tree_map(np.testing.assert_array_equal, same(s0), same(s1))   # parameters, Adam, env, carry, key
        self.assertTrue((c0[:, cc.C_LEVEL] == np.float32(out[0][0].accept_p)).all())
        self.assertNotEqual(float(s0["level"]), float(s1["level"]))
        self.assertNotEqual(float(s0["theta"]), float(s1["theta"]))
        return out

    def test_r_trains_as_before(self):
        self.both_gains("random", 6)

    def test_no_random_stream_changes(self):
        """L: identical through the coin phase; the first threshold rollout still draws the same coins and proposals."""
        (t0, s0, _), (t1, s1, _) = self.both_gains("learned", 4, coin_updates=4, coin_share=0.5)
        a, b = self.rollout_of_update(t0, s0), self.rollout_of_update(t1, s1)
        for name in ("by_coin", "acts", "pred"):
            np.testing.assert_array_equal(a[name][0], b[name][0])
        np.testing.assert_array_equal(a["by_coin"], b["by_coin"])
        self.assertTrue(bool((a["dec"] & ~a["by_coin"]).any()))


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestEvaluation(Case):
    def test_harm_statistics_are_first_episode_commits(self):
        """k = 4, always accepted. Env 0 ends at tick 5: one complete commit. Env 1 at tick 7: two, the last ended by its 4th
        action. The second evaluation equals P0's evaluator."""
        self.use(base.FakeEnv(2, done={(0, 5), (1, 7)}, unlock={(0, 1, 3), (1, 6, 4)}))
        tr = trainer(config(2, minibatches=1), 4, accept_p=1)
        params = dict(self.start(tr)["params"], thr={"theta": jnp.float32(0.0)})
        out = tr.evaluate(params, 5, n_envs=2)
        self.assertEqual((out["eval_harm_commits"], out["precheck"]["decisions"], out["precheck"]["env_steps"]), (3, 4, 14))
        self.assertGreater(out["eval_harm_actual_mean"], 0.0)
        self.assertTrue(-1.0 <= out["eval_harm_rank_corr"] <= 1.0)
        p0 = eh.Trainer(GRUArm(**ARM), config(2, minibatches=1)).evaluate(params, 5, n_envs=2)
        for name in ("reward_pct", "score_pct", "achievement_rates_pct", "eval_mean_length", "eval_censored"):
            self.assertEqual(out["eval_accept0"][name], p0[name])
        self.assertEqual(out["eval_accept0"]["commit_f"], 0.0)

    def test_rank_correlation(self):
        self.assertAlmostEqual(cc.rank_corr(np.array([1.0, 2, 2, 3]), np.array([1.0, 5, 7, 30])), 4.5 / np.sqrt(4.5 * 5))
        self.assertIsNone(cc.rank_corr(np.array([1.0, 1]), np.array([1.0, 2])))


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestBudgetAndSize(Case):
    """No. 11 and 12."""

    def test_pre_registered_sizes(self):
        cfg = eh.PPOConfig(total_steps=1_000_000, num_envs=64, num_steps=64, epochs=4, minibatches=8, lr=1e-3, gamma=0.97, lam=0.625,
                           vf=1.0, max_grad_norm=0.5, value_norm=0.99, adv_norm="batch", warmup=0.05)
        arm = GRUArm(256, ln=True, skip=True, tp_coef=1.0)
        sizes = {2: ((1368297, 993702), 986688, 0.90), 4: ((1383785, 1009190), 1020352, 0.75)}
        for k, (counts, macs, limit) in sizes.items():
            for kind, name in (("random", "rand"), ("learned", "learned")):
                tr = cc.CommitCheckTrainer(arm, cfg, k, kind)
                shapes = jax.eval_shape(tr.arm.init, jax.random.PRNGKey(0))
                shapes["thr"] = {"theta": jnp.zeros(())}
                self.assertEqual((tr.n_updates, tr.env_steps_total, tr.aux_steps_total), (244, 999424, 0))
                self.assertEqual(tr.arm.param_counts(shapes), counts)
                self.assertEqual(tr.arm.acting_macs(shapes), (macs, 872960))
                self.assertLess(macs / 872960 * (1 - 0.52 * (k - 1) / k), limit)
                self.assertEqual(tr.arm.name + tr.name_suffix, f"gru256+ln+skip+tp1+commit{k}chk_{name}")
                self.assertEqual(tr.config_fields(), dict(commit_k=k, commit_accept=0.52 / (k - 0.52 * (k - 1)), commit_check=kind,
                                                          commit_f_target=0.52, commit_coin_updates=12, commit_coin_share=0.1))

    def test_initial_parameters_shared(self):
        key = jax.random.PRNGKey(1)
        old, new = ec.CommitGRUArm(GRUArm(**ARM), 4).init(key), cc.CheckGRUArm(GRUArm(**ARM), 4).init(key)
        self.assertEqual(leaves_max(new["pi"].pop("told")), 0.0)
        jax.tree_util.tree_map(np.testing.assert_array_equal, old["pi"], new["pi"])

    def test_env_steps_executed(self):
        self.use(base.FakeEnv(4))
        tr = trainer(config(), 4, "learned", coin_updates=1)
        st = tr.init(jax.random.PRNGKey(0))
        for _ in range(tr.n_updates):
            st, _ = tr.update(st)
        self.assertEqual(int(st["env"].t.sum()), tr.env_steps_total)

    def test_refusals(self):
        for kw in (dict(check="oracle"), dict(check="learned", coin_updates=0), dict(check="random", f=1.5)):
            with self.assertRaises(ValueError):
                cc.CommitCheckTrainer(GRUArm(**ARM), config(), 2, **kw)
        with self.assertRaises(ValueError):
            cc.CommitCheckTrainer(GRUArm(16), config(), 2, "random")


if __name__ == "__main__":
    unittest.main()
