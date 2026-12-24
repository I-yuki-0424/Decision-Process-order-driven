"""W2, the tokenised block-causal world model (src/model/token_world_model.py): causality, episode mask, training."""
import sys
import unittest

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.model import token_world_model as tw  # noqa: E402

W, N, T = 48, 4, 16


def observations(rng, *lead):
    return dict(block=rng.integers(0, 17, lead + (63,), np.uint8), mob=rng.integers(0, 256, lead + (32,), np.uint8),
                inv=rng.integers(0, 10, lead + (12,), np.uint8), intr=rng.integers(0, 10, lead + (4,), np.uint8),
                tail=np.concatenate([np.eye(4, dtype=np.float32)[rng.integers(0, 4, lead)], rng.random(lead + (1,), np.float32),
                                     rng.integers(0, 2, lead + (1,)).astype(np.float32)], -1))


def stream(seed, ends=()):
    """Window of W steps of N envs; nobs[t] = obs[t + 1]. `ends` = steps at which every env's episode ends."""
    rng = np.random.default_rng(seed)
    o = observations(rng, W + 1, N)
    win = {k: v[:-1].copy() for k, v in o.items()} | {"n_" + k: v[1:].copy() for k, v in o.items()}
    done = np.zeros((W, N), bool)
    done[list(ends)] = True
    return win | dict(act=rng.integers(0, 17, (W, N), np.uint8), rew=rng.integers(0, 2, (W, N)).astype(np.float32), done=done)


def mixed(a, b, take_b):
    """Window a with the rows `take_b` (W,) of b, observations before and after the step, action and reward; the ends of a are kept."""
    return {k: (v if k == "done" else np.where(take_b.reshape((W,) + (1,) * (v.ndim - 1)), b[k], v)) for k, v in a.items()}


class TestTokenWorldModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tw.init_token_model(jax.random.PRNGKey(0))
        # gates far from closed and larger heads, so that a leak through the memory or a head would be visible
        cls.m["mem"]["gate"]["b"] += 4.0
        for q in list(cls.m["head"].values()) + [cls.m["rh"][k] for k in ("ev", "val", "done")]:
            q["w"] *= 10.0
        cls.fwd = staticmethod(jax.jit(tw.token_forward))
        cls.pred = staticmethod(jax.jit(lambda m, win: tw.predict_last(m, win, jnp.ones((W,), bool), jnp.zeros((N, tw.MEM)), T)))

        def raw(m, win):   # every output of the last 16 steps, with the memory built from the whole window
            mem = 1 - jnp.exp(tw.window_memory(m, win, jnp.ones((W,), bool), jnp.zeros((N, tw.MEM)))[:-1])
            seq = {k: jnp.swapaxes(win[k][-16:], 0, 1) for k in tw.PARTS + ("act", "done")}
            return tw.token_forward(m, seq, jnp.swapaxes(mem[-16:], 0, 1))
        cls.raw = staticmethod(jax.jit(raw))

    def same(self, p, q, sl, msg):
        for k in p:
            np.testing.assert_allclose(np.asarray(p[k])[sl], np.asarray(q[k])[sl], atol=5e-4, err_msg=f"{msg}: {k}")

    def differ(self, p, q, sl):
        for k in p:
            self.assertGreater(float(np.abs(np.asarray(p[k], np.float32)[sl] - np.asarray(q[k], np.float32)[sl]).max()), 5e-3, k)

    def test_size_and_shapes(self):
        self.assertEqual(tw.NTOK, 83)
        self.assertTrue(0.9e6 < tw.param_count(self.m) < 1.1e6, tw.param_count(self.m))
        p = self.raw(self.m, stream(0))
        self.assertEqual(p["block"].shape, (N, 16, 63, 17))
        self.assertEqual(p["inv"].shape, (N, 16, 12, 10))
        self.assertEqual(p["rew"].shape, (N, 16))

    def test_future_does_not_change_outputs(self):
        a, b = stream(1), stream(2)
        t = 7                                  # position in the last 16 steps
        s = W - 16 + t
        q = mixed(a, b, np.arange(W) > s)      # observation, action, result of step t + 1 and later
        for k in tw.PARTS:                     # and the result of step t itself: next observation
            q["n_" + k][s] = b["n_" + k][s]
        q["rew"][s:] = 1 - a["rew"][s:]
        q["done"][s:] = True                   # and the ends from t on
        p0, p1 = self.raw(self.m, a), self.raw(self.m, q)
        self.same(p0, p1, np.s_[:, :t + 1], "future leaks")
        self.differ(p0, p1, np.s_[:, t + 1:])  # positive control

    def test_current_and_past_steps_are_read(self):
        a, b = stream(1), stream(2)
        for s in (W - 1, W - 6, 3):            # own step; attention context and memory; memory only
            p0, p1 = self.raw(self.m, a), self.raw(self.m, mixed(a, b, np.arange(W) == s))
            if s == 3:
                self.assertGreater(float(jnp.abs(p0["ev"][:, -1] - p1["ev"][:, -1]).max()), 1e-5)
                self.same({"b": p0["block"]}, {"b": p1["block"]}, np.s_[:], "the map head reads the memory")
            else:
                self.differ(p0, p1, np.s_[:, -1:])

    def test_action_reaches_every_head_of_its_step(self):
        a = stream(1)
        q = dict(a, act=a["act"].copy())
        q["act"][W - 1] = (a["act"][W - 1] + 1) % 17
        p0, p1 = self.raw(self.m, a), self.raw(self.m, q)
        self.differ(p0, p1, np.s_[:, -1:])
        self.same(p0, p1, np.s_[:, :-1], "action leaks backwards")

    def test_nothing_crosses_an_episode_end(self):
        e = W - 9                              # the episode ends with this step
        a, b = stream(3, ends=[e]), stream(4)
        q = mixed(a, b, np.arange(W) <= e)     # everything up to and including the ending step
        p0, p1 = self.raw(self.m, a), self.raw(self.m, q)
        i = e - (W - 16)
        self.same(p0, p1, np.s_[:, i + 1:], "old episode leaks")
        self.differ(p0, p1, np.s_[:, :i + 1])
        c, d = dict(a, done=np.zeros((W, N), bool)), dict(q, done=np.zeros((W, N), bool))
        self.differ(self.raw(self.m, c), self.raw(self.m, d), np.s_[:, i + 1:])   # without the end it does

    def test_scoring_path(self):
        """predict_last: rows are in time order, future rows and the targets have no influence, missing steps are ignored."""
        a, b = stream(5), stream(6)
        s = W - T + 5
        q = mixed(a, b, np.arange(W) > s)
        q["rew"] = 1 - a["rew"]
        for k in tw.PARTS:
            q["n_" + k][s] = b["n_" + k][s]
        p0, p1 = self.pred(self.m, a), self.pred(self.m, q)
        for k in p0:
            np.testing.assert_allclose(p0[k][:6], p1[k][:6], atol=5e-4, err_msg=k)
        self.assertGreater(float(np.abs(np.asarray(p0["rew"][6:] - p1["rew"][6:])).max()), 1e-3)
        last = self.raw(self.m, a)
        np.testing.assert_allclose(p0["rew"][-4:], np.swapaxes(last["rew"], 0, 1)[-4:], atol=5e-4)
        np.testing.assert_array_equal(p0["block"][-4:], np.swapaxes(np.argmax(last["block"], -1), 0, 1)[-4:])
        valid = jnp.arange(W) >= W - T
        f = jax.jit(lambda win: tw.predict_last(self.m, win, valid, jnp.zeros((N, tw.MEM)), T))
        p, r = f(a), f(mixed(a, b, np.arange(W) < W - T))
        for k in p:
            np.testing.assert_allclose(p[k], r[k], atol=5e-4, err_msg=k)

    def test_learns(self):
        win = stream(7, ends=[20])
        for k in ("block", "inv"):             # constant values: learnable
            win[k][:], win["n_" + k][:] = 3, 3
        m, opt = tw.init_token_model(jax.random.PRNGKey(1)), tw.make_optimizer(warmup=5)
        m2, _, losses = jax.jit(lambda *x: tw.fit(*x, opt, n_seq=4, n_envs=2))(
            m, opt.init(m), win, jnp.arange(W) >= 16, jnp.zeros((N, tw.MEM)), jax.random.split(jax.random.PRNGKey(2), 20))
        self.assertTrue(np.isfinite(np.asarray(losses)).all())
        self.assertLess(float(losses[-3:].mean()), 0.7 * float(losses[0]))
        moved = jax.tree_util.tree_map(lambda x, y: float(jnp.abs(x - y).max()), m, m2)
        self.assertGreater(min(jax.tree_util.tree_leaves(moved)), 0.0)   # every parameter gets a gradient, the memory included


if __name__ == "__main__":
    unittest.main()
