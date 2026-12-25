"""Hand-computed checks of src/pipeline/rq_math.py (TASK-047). Needs jax, not craftax."""
import sys
import unittest

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.pipeline import rq_math as rm  # noqa: E402

REW = jnp.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])


def targets(done, v, n=2, gamma=0.5):
    """Single sequence, one action, so that the Q value is the state value v."""
    q = jnp.asarray(v, jnp.float32)[:, None]
    y, ok = rm.n_step_double_q(REW, jnp.asarray(done, bool), q, q, gamma, n)
    return np.asarray(y), np.asarray(ok)


class TestTargets(unittest.TestCase):
    def test_no_done(self):
        y, ok = targets([0] * 6, [100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
        # t=0: 1 + 0.5*2 + 0.25*300 = 77; t=1: 2 + 0.5*4 + 0.25*400 = 104; t=2: 4 + 4 + 125; t=3: 8 + 8 + 150
        np.testing.assert_allclose(y[:4], [77.0, 104.0, 133.0, 166.0])
        np.testing.assert_array_equal(ok, [True, True, True, True, False, False])   # t=4 needs the value at step 6

    def test_done_inside_window(self):
        y, ok = targets([0, 0, 1, 0, 0, 0], [100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
        # t=0: window is steps 0, 1 and the value at 2 (same episode): 77
        # t=1: 2 + 0.5*4, the episode ended at step 2: no bootstrap; t=2: 4 only, the reward of step 3 is another episode's
        np.testing.assert_allclose(y[:4], [77.0, 4.0, 4.0, 166.0])
        np.testing.assert_array_equal(ok, [True, True, True, True, False, False])

    def test_done_at_sequence_end(self):
        y, ok = targets([0, 0, 0, 0, 0, 1], [100.0] * 6)
        np.testing.assert_allclose(y[3:], [8 + 8 + 25.0, 16 + 16.0, 32.0])   # closed by the done: valid without a value
        self.assertTrue(ok.all())

    def test_three_steps_and_two_dones(self):
        y, _ = targets([1, 0, 1, 0, 0, 0], [0.0, 0.0, 0.0, 0.0, 80.0, 160.0], n=3)
        np.testing.assert_allclose(y[:3], [1.0, 2 + 2.0, 4.0])

    def test_double_q_split(self):
        online = jnp.array([[1.0, 5.0, 2.0], [7.0, 0.0, 0.0]])
        target = jnp.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
        np.testing.assert_array_equal(rm.double_q_value(online, target), [20.0, 40.0])   # not 30 / 60 (max), not 5 / 7 (online value)
        y, _ = rm.n_step_double_q(jnp.array([3.0, 0.0]), jnp.zeros(2, bool), online, target, 0.5, 1)
        self.assertEqual(float(y[0]), 3.0 + 0.5 * 40.0)

    def test_batch_axis(self):
        done = jnp.array([[0, 0], [0, 1], [0, 0], [0, 0]], bool)
        v = jnp.full((4, 2, 1), 100.0)
        y, _ = rm.n_step_double_q(jnp.ones((4, 2)), done, v, v, 0.5, 2)
        np.testing.assert_allclose(y[0], [1.5 + 25.0, 1.5])


class TestMasksAndSchedules(unittest.TestCase):
    def test_trained_mask(self):
        np.testing.assert_array_equal(rm.trained_mask(2, 3, 1), [False, False, True, True, True, False])

    def test_registered_windows_are_all_valid(self):
        done = jnp.zeros((53, 1), bool)
        q = jnp.zeros((53, 1, 17))
        _, ok = rm.n_step_double_q(jnp.zeros((53, 1)), done, q, q, 0.97, 5)
        self.assertTrue(bool(ok[16:48].all()))
        self.assertEqual(int((rm.trained_mask(16, 32, 5)[:, None] & ok).sum()), 32)

    def test_num_windows(self):
        self.assertEqual([int(rm.num_windows(x, 53, 16)) for x in (52, 53, 68, 69, 64, 128)], [0, 1, 1, 2, 1, 5])
        self.assertEqual(int(rm.num_windows(15616, 53, 16)), 973)   # last trained step 972*16 + 47 = 15599 = 15616 - 17

    def test_temperature(self):
        t = lambda c, n=244: rm.temperature(c, n, 5, 0.05, 0.01, 0.5)
        self.assertEqual((t(6), t(122), t(244)), (0.05, 0.01, 0.01))
        self.assertAlmostEqual(t(64), (0.05 * 0.01) ** 0.5)   # geometric middle of 6 and 122
        self.assertGreater(t(121), 0.01)
        self.assertEqual(t(12, 24), 0.01)   # smoke
        self.assertGreater(t(11, 24), 0.01)

    def test_learning_rate(self):
        lr = lambda c, n=244: rm.learning_rate(c, n, 3e-4, 3e-5, 0.75)
        self.assertEqual((lr(5), lr(183)), (3e-4, 3e-4))
        self.assertAlmostEqual(lr(184), 3e-4 - 2.7e-4 / 61, places=12)
        self.assertAlmostEqual(lr(244), 3e-5, places=12)
        self.assertEqual(lr(18, 24), 3e-4)
        self.assertLess(lr(19, 24), 3e-4)

    def test_action_rule(self):
        q = jnp.array([1.0, 1.0 + 0.01 * np.log(3.0)])
        np.testing.assert_allclose(jax.nn.softmax(rm.action_logits(q, 0.01)), [0.25, 0.75], atol=1e-4)
        np.testing.assert_allclose(jax.nn.softmax(rm.action_logits(q, 0.01, True)), [0.5, 0.5])


class TestPacking(unittest.TestCase):
    def obs(self, value):
        x = np.zeros((2, rm.OBS_DIM), np.float32)
        x[:, np.arange(63) * 21 + 3] = 1.0
        x[1, 5 * 21 + 18] = 1.0                 # a mob flag
        x[:, rm.MAPD + 2] = value
        x[:, -2] = 0.123456789
        return jnp.asarray(x)

    def test_round_trip_and_size(self):
        x = self.obs(np.float32(0.69970703))    # the float16 product the renderer returns for 7
        parts, table, bad = rm.pack_obs(x, rm.new_table())
        self.assertEqual(int(bad), 0)
        np.testing.assert_array_equal(rm.unpack_obs(parts, table), x)
        self.assertEqual(sum(v[0].nbytes for v in parts.values()), 135)
        self.assertEqual(int(parts["count"][0, 2]), 7)

    def test_second_value_for_a_count_is_reported(self):
        _, table, _ = rm.pack_obs(self.obs(np.float32(0.69970703)), rm.new_table())
        _, table2, bad = rm.pack_obs(self.obs(np.float32(0.7)), table)
        self.assertEqual(int(bad), 2)
        np.testing.assert_array_equal(table2, table)

    def test_non_binary_map_value_is_reported(self):
        x = self.obs(np.float32(0.1)).at[0, 3].set(0.5)
        self.assertEqual(int(rm.pack_obs(x, rm.new_table())[2]), 1)


if __name__ == "__main__":
    unittest.main()
