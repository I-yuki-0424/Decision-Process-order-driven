"""TASK-20261223-046 E1: integer transition log (src/pipeline/epa_translog.py, scripts/run_translog.py)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts.run_translog import TranslogTrainer, train_and_log  # noqa: E402
from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, Trainer  # noqa: E402
from src.pipeline.epa_translog import LogWriter, TransLog, decode_obs, encode_obs, new_table  # noqa: E402

KEYS = ("obs", "nobs", "act", "rew", "done")


class TestTransLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """A short run of the real env with the real arm; long enough (384 steps x 16 envs) for episodes to end."""
        cls.arm = ARM_BUILDERS["ppo_gru"](ln=True, skip=True, tp_coef=1.0)
        cls.cfg = PPOConfig(total_steps=3 * 16 * 128, num_envs=16, num_steps=128, epochs=1, minibatches=4, value_norm=0.99,
                            adv_norm="batch", warmup=0.05)
        cls.tr = TranslogTrainer(cls.arm, cls.cfg)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "s0")
        cls.rolls = []

        class Keep(LogWriter):   # the writer under test, also keeping the original float rollouts for comparison
            def put(self, u, roll):
                cls.rolls.append({k: np.array(v) for k, v in roll.items()})
                super().put(u, roll)

        w = Keep(cls.path, cls.tr.n_updates, cls.cfg.num_steps, cls.cfg.num_envs)
        cls.st, _ = train_and_log(cls.tr, 7, w, log_every=0)
        w.close(dict(seed=7))
        cls.log = TransLog(cls.path, verify=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_exact(self, got, want):
        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
        np.testing.assert_array_equal(got, want)

    def test_rollouts_decode_exactly(self):
        self.assertGreater(sum(int(r["done"].sum()) for r in self.rolls), 0, "no episode ended: the check would miss that case")
        for u, orig in enumerate(self.rolls):
            back = self.log.rollout(u)
            for k in KEYS:
                self.assert_exact(back[k], orig[k])
            np.testing.assert_array_equal(self.log.achievements_measurement_only(u), orig["ach"] > 0.5)
            self.assertNotIn("ach", back)

    def test_chunks_cover_the_log_in_order(self):
        chunks = list(self.log.iter_chunks(updates=[1, 2], rows=1000))
        for k in KEYS:
            want = np.concatenate([self.rolls[u][k].reshape((-1,) + self.rolls[u][k].shape[2:]) for u in (1, 2)])
            self.assert_exact(np.concatenate([c[k] for c in chunks]), want)

    def test_training_matches_plain_trainer(self):
        base = Trainer(self.arm, self.cfg)
        st = base.init(jax.random.PRNGKey(7))
        for _ in range(base.n_updates):
            st, _ = base.update(st)
        for a, b in zip(jax.tree_util.tree_leaves(st["params"]), jax.tree_util.tree_leaves(self.st["params"])):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)

    def test_inexact_observation_is_refused(self):
        obs = np.array(self.rolls[0]["obs"][0])
        table = new_table()
        parts = encode_obs(obs, table)
        np.testing.assert_array_equal(decode_obs(parts, table), obs)
        np.testing.assert_array_equal(table[~np.isnan(table)], self.log.table[np.flatnonzero(~np.isnan(table))])
        bad = obs.copy()
        bad[0, 1323] += 0.01   # an inventory value that is no tenth
        with self.assertRaises(ValueError):
            encode_obs(bad, table)   # a second value for a known count
        with self.assertRaises(ValueError):
            encode_obs(bad, new_table())

    def test_table_follows_the_data(self):
        """Another compilation of `/ 10` (true division in float32) is stored and decoded exactly."""
        obs = np.array(self.rolls[0]["obs"][0])
        obs[..., 1323:1339] = np.rint(obs[..., 1323:1339] * 10) / np.float32(10)
        table = new_table()
        np.testing.assert_array_equal(decode_obs(encode_obs(obs, table), table), obs)

    def test_incomplete_log_gets_no_manifest(self):
        w = LogWriter(os.path.join(self.tmp.name, "part"), 2, self.cfg.num_steps, self.cfg.num_envs)
        w.put(0, self.rolls[0])
        with self.assertRaises(ValueError):
            w.close({})
        with self.assertRaises(FileExistsError):
            LogWriter(self.path, 1, 1, 1)


if __name__ == "__main__":
    unittest.main()
