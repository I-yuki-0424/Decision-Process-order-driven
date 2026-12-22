"""Tests for the replay learner of TASK-20261025-028 (needs craftax).

  python -m unittest tests.test_epa_replay
"""
import unittest

import numpy as np

try:
    import jax
    from src.model.epa_policies import GRUArm, MLPArm
    from src.pipeline import epa_harness as eh
    from src.pipeline.epa_replay import ReplayTrainer
    HAVE = True
except ImportError:   # pragma: no cover - host without craftax
    HAVE = False

CFG = dict(total_steps=3 * 8 * 8, num_envs=8, num_steps=8, minibatches=2, epochs=2, value_norm=0.99, adv_norm="batch", warmup=0.05)


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestReplay(unittest.TestCase):
    def test_k1_equals_plain_ppo(self):
        """K = 1: same rollout, ratio 1, V-trace GAE = GAE, same minibatches -> same parameters after two updates."""
        arm = GRUArm(16, ln=True, skip=True, tp_coef=1.0)
        cfg = eh.PPOConfig(**CFG)
        base, rep = eh.Trainer(arm, cfg), ReplayTrainer(arm, cfg, replay_k=1)
        sb, sr = base.init(jax.random.PRNGKey(3)), rep.init(jax.random.PRNGKey(3))
        for _ in range(2):
            sb, _ = base.update(sb)
            sr, _ = rep.update(sr)
        for x, y in zip(jax.tree_util.tree_leaves(sb["params"]), jax.tree_util.tree_leaves(sr["params"])):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=2e-4, atol=2e-5)

    def test_k2_buffer_and_finite_update(self):
        arm = GRUArm(16, ln=True, skip=True, tp_coef=1.0)
        rep = ReplayTrainer(arm, eh.PPOConfig(**CFG), replay_k=2)
        self.assertEqual(rep.cfg.minibatches, 4)   # same envs per minibatch, twice as many minibatches
        st = rep.init(jax.random.PRNGKey(0))
        st, s1 = rep.update(st)
        np.testing.assert_array_equal(np.asarray(st["rb"]["obs"][0]), np.asarray(st["rb"]["obs"][1]))   # first update fills both slots
        first = np.asarray(st["rb"]["obs"][0])
        st, s2 = rep.update(st)
        np.testing.assert_array_equal(np.asarray(st["rb"]["obs"][1]), first)   # the old rollout moved to slot 1
        self.assertFalse(np.array_equal(np.asarray(st["rb"]["obs"][0]), first))
        for leaf in jax.tree_util.tree_leaves(st["params"]):
            self.assertTrue(np.isfinite(np.asarray(leaf)).all())
        self.assertTrue(np.isfinite(np.asarray(s2)).all())

    def _run(self, tr, n=2):
        st = tr.init(jax.random.PRNGKey(5))
        for _ in range(n):
            st, s = tr.update(st)
        return st, np.asarray(s)

    def test_default_bit_identical_to_task028(self):
        """equal_steps off: exactly the TASK-028 learner (its constructor is copied here; the update code is shared)."""
        class Task028(ReplayTrainer):
            def __init__(self, arm, cfg, replay_k, rho_bar=1.0):
                self.replay_k, self.rho_bar, self.base_minibatches = replay_k, rho_bar, cfg.minibatches
                eh.Trainer.__init__(self, arm, cfg._replace(minibatches=cfg.minibatches * replay_k))

        arm, cfg = GRUArm(16, ln=True, skip=True, tp_coef=1.0), eh.PPOConfig(**CFG)
        old, new = Task028(arm, cfg, 2), ReplayTrainer(arm, cfg, replay_k=2)
        self.assertEqual(old.cfg._asdict(), new.cfg._asdict())   # no new key in the recorded config either
        (so, a), (sn, b) = self._run(old), self._run(new)
        np.testing.assert_array_equal(a, b)
        for x, y in zip(jax.tree_util.tree_leaves(so), jax.tree_util.tree_leaves(sn)):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_equal_steps_keeps_the_optimiser_step_count(self):
        arm, cfg = GRUArm(16, ln=True, skip=True, tp_coef=1.0), eh.PPOConfig(**CFG)
        counts = {}
        for name, tr in dict(plain=eh.Trainer(arm, cfg), eq=ReplayTrainer(arm, cfg, replay_k=2, equal_steps=True),
                             more=ReplayTrainer(arm, cfg, replay_k=2)).items():
            st, s = self._run(tr)
            self.assertTrue(np.isfinite(s).all())
            counts[name] = {int(x) for x in jax.tree_util.tree_leaves(st["opt"]) if np.asarray(x).dtype == np.int32 and np.ndim(x) == 0}
        per_update = cfg.epochs * cfg.minibatches
        self.assertEqual(counts["plain"], {2 * per_update})
        self.assertEqual(counts["eq"], counts["plain"])
        self.assertEqual(counts["more"], {2 * 2 * per_update})
        rec = ReplayTrainer(arm, cfg, replay_k=2, equal_steps=True).cfg._asdict()
        self.assertEqual(rec, dict(cfg._asdict(), replay_equal_steps=True))

    def test_equal_steps_k1_is_the_default(self):
        arm, cfg = GRUArm(16, ln=True, skip=True, tp_coef=1.0), eh.PPOConfig(**CFG)
        (sa, _), (sb, _) = self._run(ReplayTrainer(arm, cfg, 1)), self._run(ReplayTrainer(arm, cfg, 1, equal_steps=True))
        for x, y in zip(jax.tree_util.tree_leaves(sa["params"]), jax.tree_util.tree_leaves(sb["params"])):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_rejects_flat_arms(self):
        with self.assertRaises(ValueError):
            ReplayTrainer(MLPArm(), eh.PPOConfig(**CFG), replay_k=2)


if __name__ == "__main__":
    unittest.main()
