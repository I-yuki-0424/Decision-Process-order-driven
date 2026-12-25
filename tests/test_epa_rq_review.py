"""Independent review of the RQ learner (TASK-047 r4). Expected values come from the README of
docs/experiments/2026-12-26_offpolicy_recurrent and from plain Python/numpy loops, not from tests/test_epa_rq.py. The learner's
own collect / sample / learn / refresh / train code runs on a small memory chain that replaces Craftax only inside these tests."""
import math
import sys
import unittest
from typing import NamedTuple
from unittest import mock

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.pipeline import epa_harness as eh  # noqa: E402
from src.pipeline import rq_math as rm  # noqa: E402
from src.pipeline.epa_rq import CURVE_COLS, RQConfig, RQTrainer, deployed  # noqa: E402

leaves = jax.tree_util.tree_leaves


# ----------------------------------------------------------------------------------------------------------------------
# Memory chain with a known optimal Q. Five steps; the cue (0 or 1) is visible only at position 0. Position 1: action 5 pays 0.2.
# Position 4: the action equal to the cue pays 1, then the episode ends and the env auto-resets (the next observation is new).
# ----------------------------------------------------------------------------------------------------------------------
LEN, BONUS = 5, 0.2


class Chain(NamedTuple):
    cue: jnp.ndarray
    pos: jnp.ndarray
    achievements: jnp.ndarray   # marks the actions taken, so that the shared evaluator reports action frequencies


def chain_obs(cue, pos):
    block = jnp.zeros(pos.shape + (63,), jnp.int32).at[..., 0].set(jnp.where(pos == 0, 3 + cue, 1)).at[..., 1].set(pos)
    grid = jnp.concatenate([jax.nn.one_hot(block, 17), jnp.zeros(pos.shape + (63, 4))], -1)
    return jnp.concatenate([grid.reshape(pos.shape + (1323,)), jnp.zeros(pos.shape + (22,))], -1).astype(jnp.float32)


def chain_reset(keys):
    cue = jax.vmap(lambda k: jax.random.randint(k, (), 0, 2))(keys)
    s = Chain(cue, jnp.zeros_like(cue), jnp.zeros(cue.shape + (22,)))
    return chain_obs(s.cue, s.pos), s


def chain_reward(cue, pos, act):
    return jnp.where((pos == LEN - 1) & (act == cue), 1.0, 0.0) + jnp.where((pos == 1) & (act == 5), BONUS, 0.0)


def chain_step(keys, s, act):
    r, done = chain_reward(s.cue, s.pos, act), s.pos == LEN - 1
    _, new = chain_reset(keys)
    ach = jnp.maximum(s.achievements, jax.nn.one_hot(act, 22))
    s2 = Chain(jnp.where(done, new.cue, s.cue), jnp.where(done, 0, s.pos + 1), jnp.where(done[:, None], 0.0, ach))
    return chain_obs(s2.cue, s2.pos), s2, r.astype(jnp.float32), done


def chain_q(gamma, policy_mean):
    """(cue, position, action) table. policy_mean False: optimal Q. True: value of uniformly random behaviour after the action."""
    q = np.zeros((2, LEN, 17))
    for cue in range(2):
        for pos in reversed(range(LEN)):
            for a in range(17):
                nxt = 0.0 if pos == LEN - 1 else (q[cue, pos + 1].mean() if policy_mean else q[cue, pos + 1].max())
                q[cue, pos, a] = float(chain_reward(cue, pos, a)) + gamma * nxt
    return q


def learned_q(tr, params):
    cue, h, out = jnp.arange(2), tr.arm.init_carry(2), []
    for pos in range(LEN):
        q, h, _ = tr.arm.q_step(params, h, chain_obs(cue, jnp.full((2,), pos)))
        out.append(np.asarray(q))
    return np.stack(out, 1)


TOY = RQConfig(total_steps=20 * 32 * 16, num_envs=32, num_steps=16, seq_len=8, burn_in=4, seq_stride=4, nstep=5, batch_seqs=32, learn_start=2,
               utd=100, reset_at=(), refresh_every=2, tp_hidden=16, lr=3e-3, lr_final=3e-4, target_ema=0.02)


class ChainCase(unittest.TestCase):
    def setUp(self):
        for name, f in (("env_reset", chain_reset), ("env_step", chain_step)):
            p = mock.patch.object(eh, name, f)
            p.start()
            self.addCleanup(p.stop)

    def collected(self, tr, n, uniform=True, temp=0.05, seed=0):
        learner, actor, buf = tr.init(jax.random.PRNGKey(seed))
        for c in range(1, n + 1):
            buf, actor, _, bad = tr.collect(learner["params"], buf, actor, c, temp, uniform, jax.random.PRNGKey(100 + c))
            self.assertEqual(int(bad), 0)
        return learner, actor, buf


# ----------------------------------------------------------------------------------------------------------------------
# (1) targets
# ----------------------------------------------------------------------------------------------------------------------
class TestTargets(unittest.TestCase):
    def test_against_a_slow_loop(self):
        rng = np.random.default_rng(0)
        for trial in range(60):
            T, B, A, n, g = int(rng.integers(1, 14)), 3, 4, int(rng.integers(1, 7)), float(rng.choice([0.97, 0.5, 1.0]))
            r, d = rng.normal(size=(T, B)).astype(np.float32), rng.random((T, B)) < rng.choice([0.0, 0.15, 0.6])
            qo, qt = (rng.normal(size=(T, B, A)).astype(np.float32) for _ in range(2))
            y, valid = rm.n_step_double_q(jnp.asarray(r), jnp.asarray(d), jnp.asarray(qo), jnp.asarray(qt), g, n)
            for t in range(T):
                for b in range(B):
                    want, ok, s, k = 0.0, True, t, 0
                    while True:
                        if s >= T:          # left the sequence without a done (also no bootstrap observation)
                            ok = False
                            break
                        if k == n:
                            want += g ** n * float(qt[s, b, max(range(A), key=lambda a: qo[s, b, a])])
                            break
                        want += g ** k * float(r[s, b])
                        if d[s, b]:
                            break
                        s, k = s + 1, k + 1
                    self.assertEqual(bool(valid[t, b]), ok, (trial, t, b))
                    if ok:
                        self.assertAlmostEqual(float(y[t, b]), want, places=4)


# ----------------------------------------------------------------------------------------------------------------------
# (2) states, (3) episode ends, (7) acting rule, (9) stored content
# ----------------------------------------------------------------------------------------------------------------------
class TestStatesAndEpisodeEnds(ChainCase):
    def stream_q(self, tr, params, buf, steps):
        """Q at every stored step from the first one on, one step at a time, state cleared by hand after each done."""
        obs, h, out = rm.unpack_obs({k: v[:steps] for k, v in buf["obs"].items()}, buf["table"]), jnp.zeros((32, 16)), []
        for t in range(steps):
            q, h, _ = tr.arm.q_step(params, h, obs[t])
            h = jnp.where(buf["done"][t][:, None], 0.0, h)
            out.append(np.asarray(q))
        return np.stack(out)

    def windows(self, tr, buf, filled, key):
        """The sampled batch and its (start, env), found by sampling a copy of the buffer whose rewards are step numbers."""
        L, N = buf["rew"].shape
        tag = tr.sample({**buf, "rew": jnp.arange(L * N, dtype=jnp.float32).reshape(L, N)}, filled, key)["rew"]
        return tr.sample(buf, filled, key), np.asarray(tag[0], int) // N, np.asarray(tag[0], int) % N

    def test_windows_continue_the_stream(self):
        """Same parameters: stored state + unroll = recomputation from the first step of the stream, also across episode ends. Other
        parameters: the stored state is stale until the refresh."""
        tr = RQTrainer(TOY, width=16)
        learner, actor, buf = self.collected(tr, 4)
        other = tr.arm.init(jax.random.PRNGKey(77))
        fresh, live = tr.refresh(other, jax.tree_util.tree_map(jnp.copy, buf), 4)
        err = {}
        for name, p, b in (("stored", learner["params"], buf), ("refreshed", other, fresh), ("stale", other, buf)):
            want = self.stream_q(tr, p, b, 64)
            mb, t0, env = self.windows(tr, b, 64, jax.random.PRNGKey(5))
            self.assertTrue(np.asarray(mb["done"]).any() and (t0 % LEN != 0).any())
            _, q, _ = tr.unroll(p, mb["h"], mb, 0, tr.window)
            err[name] = max(np.abs(np.asarray(q[:, i]) - want[t0[i]:t0[i] + tr.window, env[i]]).max() for i in range(32))
        self.assertLess(err["stored"], 1e-5)
        self.assertLess(err["refreshed"], 1e-5)
        self.assertGreater(err["stale"], 1e-4)
        q_live, _, _ = tr.arm.q_step(other, live, actor["obs"])      # the live state continues the same stream
        h, obs = jnp.zeros((32, 16)), rm.unpack_obs({k: v[:64] for k, v in buf["obs"].items()}, buf["table"])
        for t in range(64):
            h = jnp.where(buf["done"][t][:, None], 0.0, tr.arm.q_step(other, h, obs[t])[1])
        np.testing.assert_allclose(q_live, tr.arm.q_step(other, h, actor["obs"])[0], atol=1e-5)

    def test_nothing_of_the_next_episode_is_used(self):
        """A done at trained step d. Everything after it is replaced: the loss of steps <= d must not move (Q target and auxiliary)."""
        tr = RQTrainer(TOY, width=16)
        learner, _, buf = self.collected(tr, 4)
        p, tgt, e = learner["params"], deployed(tr.arm.init(jax.random.PRNGKey(3))), TOY.burn_in + TOY.seq_len
        mb = tr.sample(buf, 64, jax.random.PRNGKey(1))
        k = jax.random.PRNGKey(2)
        junk = dict(obs=jax.random.uniform(k, mb["obs"].shape), rew=jax.random.normal(k, mb["rew"].shape) * 9.0, act=(mb["act"] + 3) % 17)
        f = jax.jit(tr.loss)
        for d in (e - 1, e - 2, e - 4):
            cut = {**mb, "done": jnp.zeros_like(mb["done"]).at[d].set(True)}
            swap = {**cut, **{n: cut[n].at[d + 1:].set(v[d + 1:]) for n, v in junk.items()}}
            grads = []
            for m in (cut, swap):
                def head(delta, m=m):   # later steps keep their own loss; the gradient at observations <= d sees only steps <= d
                    return f(p, tgt, {**m, "obs": m["obs"].at[TOY.burn_in:d + 1].add(delta)})[0]
                grads.append(jax.grad(head)(jnp.zeros((d + 1 - TOY.burn_in,) + mb["obs"].shape[1:])))
            # the auxiliary mean is taken over the live steps, whose number is the same in both batches
            np.testing.assert_allclose(grads[0], grads[1], atol=1e-6)
            if d == e - 1:
                self.assertEqual(float(f(p, tgt, cut)[0]), float(f(p, tgt, swap)[0]))
        live = {**mb, "done": jnp.zeros_like(mb["done"])}                # control: without the done both terms do move
        a, b = (f(p, tgt, m)[1] for m in (live, {**live, "obs": live["obs"].at[e:].set(junk["obs"][e:])}))
        self.assertNotEqual(float(a[0]), float(b[0]))
        self.assertNotEqual(float(a[1]), float(b[1]))

    def test_buffer_is_the_executed_stream(self):
        tr = RQTrainer(TOY, width=16)
        _, _, buf = self.collected(tr, 3, uniform=False)
        obs = np.asarray(rm.unpack_obs(buf["obs"], buf["table"])[:48]).copy()
        grid = obs[..., :1323].reshape(48, 32, 63, 21)[..., :17].argmax(-1)
        act, pos = np.asarray(buf["act"][:48], int), np.arange(48) % LEN
        np.testing.assert_array_equal(grid[:, :, 1], np.repeat(pos[:, None], 32, 1))
        np.testing.assert_array_equal(buf["done"][:48], np.repeat((pos == LEN - 1)[:, None], 32, 1))
        for t in range(48):
            if t - pos[t] + LEN <= 48:
                cue = grid[t - pos[t], :, 0] - 3
                np.testing.assert_allclose(buf["rew"][t], chain_reward(cue, pos[t], act[t]), atol=1e-7)
        self.assertEqual(set(buf), {"obs", "act", "rew", "done", "table", "h"})
        for k in ("act", "rew", "done", "h"):                            # nothing is written past the collected part
            self.assertFalse(np.asarray(buf[k][(12 if k == "h" else 48):]).any())

    def test_acting_and_evaluation_draw_from_the_same_softmax(self):
        """Q = 0.01 log 4 for action 0 and 0 for the others: probability 4/20 and 1/20 at the final temperature. A greedy path would give
        1 and 0, temperature 0.05 would give 0.076."""
        tr = RQTrainer(TOY._replace(total_steps=20 * 512 * 16, num_envs=512, batch_seqs=512), width=16)
        learner, actor, buf = tr.init(jax.random.PRNGKey(0))
        p = learner["params"]
        last = p["pi"]["actor"][-1]
        last["w"], last["b"] = jnp.zeros_like(last["w"]), jnp.zeros(17).at[0].set(0.01 * math.log(4.0))
        buf, actor, s, _ = tr.collect(p, buf, actor, 1, TOY.temp_final, False, jax.random.PRNGKey(1))
        a = np.asarray(buf["act"][:16]).ravel()
        self.assertAlmostEqual((a == 0).mean(), 0.2, delta=0.02)
        self.assertAlmostEqual((a == 7).mean(), 0.05, delta=0.012)
        self.assertAlmostEqual(float(s[2]), -(0.2 * math.log(0.2) + 0.8 * math.log(0.05)), places=4)
        _, _, s, _ = tr.collect(p, buf, actor, 2, TOY.temp_final, True, jax.random.PRNGKey(1))   # random collections ignore Q
        self.assertAlmostEqual(float(s[2]), math.log(17), places=4)
        rates = tr.evaluate(p, 0, n_envs=4096)["achievement_rates_pct"]          # "taken in the 4 steps before the last one"
        self.assertAlmostEqual(rates[0], 100 * (1 - 0.8 ** 4), delta=3.0)
        for x in rates[1:17]:
            self.assertAlmostEqual(x, 100 * (1 - 0.95 ** 4), delta=3.0)


# ----------------------------------------------------------------------------------------------------------------------
# (4) sampling
# ----------------------------------------------------------------------------------------------------------------------
class TestSampling(unittest.TestCase):
    def test_windows_of_the_registered_shape(self):
        tr = RQTrainer(RQConfig(total_steps=8 * 4096, reset_at=()), width=4)
        L, N, filled = 512, 64, 320
        buf = {**tr.init_buffer(), "rew": jnp.arange(L * N, dtype=jnp.float32).reshape(L, N)}
        buf["h"] = jnp.broadcast_to(jnp.arange(L // 16 * N, dtype=jnp.float32).reshape(-1, N, 1), buf["h"].shape)
        f = jax.jit(jax.vmap(lambda k: (lambda m: (m["rew"], m["h"][:, 0]))(tr.sample(buf, filled, k))))
        tag, h = f(jax.random.split(jax.random.PRNGKey(0), 1000))
        tag, h = np.asarray(tag, int).transpose(0, 2, 1).reshape(-1, 53), np.asarray(h, int).ravel()
        t, env = tag // N, tag % N
        self.assertTrue((env == env[:, :1]).all() and (np.diff(t, axis=1) == 1).all())      # one env, one unbroken time range
        self.assertTrue((t[:, 0] % 16 == 0).all() and t.min() == 0 and t.max() < filled)
        np.testing.assert_array_equal(h, t[:, 0] // 16 * N + env[:, 0])                      # the state of exactly this window
        starts = [s for s in range(0, L, 16) if s + 53 <= filled]
        count = np.zeros((len(starts), N), int)
        np.add.at(count, (t[:, 0] // 16, env[:, 0]), 1)
        mean = 64000 / count.size
        self.assertGreater(count.min(), 0)                                                   # every valid window is reachable
        self.assertLess(((count - mean) ** 2 / mean).sum(), count.size + 5 * math.sqrt(2 * count.size))   # chi-square: uniform
        trained = np.zeros(L, int)
        for s in starts:
            trained[s + 16:s + 48] += 1
        self.assertEqual((trained[:16].max(), trained[304:].max(), set(trained[32:288])), (0, 0, {2}))
        self.assertTrue((trained[16:304] > 0).all())

    def test_untrained_part_of_the_full_run(self):
        L = 244 * 64
        n = int(rm.num_windows(L, 53, 16))
        self.assertEqual(n, sum(1 for s in range(0, L, 16) if s + 53 <= L))
        first, last = 16, (n - 1) * 16 + 48
        self.assertEqual((first + L - last) * 64, 2048)


# ----------------------------------------------------------------------------------------------------------------------
# (5) counts, (6) order, schedules, optimiser, (8) copies
# ----------------------------------------------------------------------------------------------------------------------
class TestCountsAndOrder(unittest.TestCase):
    def test_registered_run_step_by_step(self):
        """The real driver with recording stand-ins for the heavy calls: README "Order inside a collection" and both schedules."""
        for utd, resets in ((128, (49, 98, 147)), (32, ()), (8, ())):
            tr, log = RQTrainer(RQConfig(utd=utd, reset_at=resets), width=4), []
            tr.init = lambda key: (dict(params="p0", n_opt=0, n_trained=0), dict(h="acting"), "buf")

            def collect(params, buf, actor, c, temp, uniform, key):
                log.append(("collect", c, temp, uniform, params, actor["h"]))
                return buf, dict(h="acting"), jnp.zeros(4), 0

            def reset(learner, key):
                log.append(("reset",))
                return {**learner, "params": "reset"}

            def learn(learner, buf, filled, lr, key):
                log.append(("learn", filled, lr, learner["params"]))
                k = tr.opt_steps_per_phase
                return {**learner, "params": f"p{filled}", "n_opt": learner["n_opt"] + k, "n_trained": learner["n_trained"] + k * 2048}, jnp.zeros(4)

            def refresh(params, buf, c):
                log.append(("refresh", c, params))
                return buf, "swept"

            tr.collect, tr.reset, tr.learn, tr.refresh = collect, reset, learn, refresh
            tr.train(0)
            want, params, live = [], "p0", "acting"
            for c in range(1, 245):
                x = min(max((c - 6) / (122 - 6), 0.0), 1.0)
                want.append(("collect", c, 0.05 * (0.01 / 0.05) ** x, c <= 5, params, live))
                live = "acting"
                if c >= 5:
                    if c in resets:
                        want.append(("reset",))
                        params = "reset"
                    want.append(("learn", 64 * c, 3e-4 if c <= 183 else 3e-4 - 2.7e-4 * (c - 183) / 61, params))
                    params = f"p{64 * c}"
                    if c % 8 == 0 or c in resets:
                        want.append(("refresh", c, params))
                        live = "swept"
            self.assertEqual(len(log), len(want))
            for a, b in zip(log, want):
                self.assertEqual([x for x in a if not isinstance(x, float)], [x for x in b if not isinstance(x, float)])
                np.testing.assert_allclose([x for x in a if isinstance(x, float)], [x for x in b if isinstance(x, float)], rtol=1e-9)
            self.assertEqual((tr.env_steps_measured, tr.optimizer_steps, tr.trained_transitions),
                             (999_424, 480 * utd, 240 * utd * 4096))
            self.assertAlmostEqual(tr.trained_per_env_step, utd * 240 / 244, places=9)

    def test_one_phase_holds_2u_steps_of_2048(self):
        """Length of the compiled optimiser loop, and the loss's own count of trained transitions, at the registered sizes."""
        for utd in (8, 32, 128):
            tr = RQTrainer(RQConfig(utd=utd), width=4)
            shapes = jax.eval_shape(lambda k: tr.new_learner(tr.arm.init(k)), jax.random.PRNGKey(0))
            i32 = jax.ShapeDtypeStruct((), jnp.int32)
            jaxpr = jax.make_jaxpr(tr._learn)({**shapes, "n_opt": i32, "n_trained": i32}, jax.eval_shape(tr.init_buffer), 320, 3e-4, jax.random.PRNGKey(0))
            self.assertIn(2 * utd, [e.params["length"] for e in jaxpr.jaxpr.eqns if e.primitive.name == "scan"])
        p = tr.arm.init(jax.random.PRNGKey(0))
        mb = dict(obs=jnp.zeros((53, 64, 1345)), act=jnp.zeros((53, 64), jnp.int32), rew=jnp.zeros((53, 64)),
                  done=jax.random.uniform(jax.random.PRNGKey(1), (53, 64)) < 0.1, h=jnp.zeros((64, 4)))
        self.assertEqual(int(tr.loss(p, deployed(p), mb)[1][2]), 2048)

    def test_optimiser_against_numpy(self):
        """Six steps, a reset after the third: clipping, AdamW with the per-call learning rate, then the target EMA."""
        tr = RQTrainer(RQConfig(), width=4)
        s, rng = tr.new_learner(tr.arm.init(jax.random.PRNGKey(0))), np.random.default_rng(1)
        s.update(n_opt=jnp.zeros((), jnp.int32), n_trained=jnp.zeros((), jnp.int32))
        step = jax.jit(tr.apply_gradients)
        tree = jax.tree_util.tree_structure(s["params"])
        flat = lambda t: [np.asarray(x, np.float64) for x in leaves(t)]

        def start(s):
            tgt = jax.tree_util.tree_map(np.asarray, s["target"])
            for a, b in zip(leaves(tgt), leaves(deployed(s["params"])), strict=True):
                np.testing.assert_array_equal(a, b)
            p = flat(s["params"])
            return p, [0 * x for x in p], [0 * x for x in p], [x.copy() for x in p], 0

        p, m, v, tgt, k = start(s)
        for i in range(6):
            if i == 3:
                s = tr.reset(s, jax.random.PRNGKey(8))
                p, m, v, tgt, k = start(s)
            lr = 3e-4 * (i + 1)
            g = [rng.normal(size=x.shape) * (1e-2 if i % 2 else 5.0) for x in p]
            s = step(s, jax.tree_util.tree_unflatten(tree, [jnp.asarray(x, jnp.float32) for x in g]), lr)
            norm, k = math.sqrt(sum((x ** 2).sum() for x in g)), k + 1
            for j, x in enumerate(g):
                x = x * min(1.0, 10.0 / norm)
                m[j], v[j] = 0.9 * m[j] + 0.1 * x, 0.999 * v[j] + 0.001 * x ** 2
                step_j = m[j] / (1 - 0.9 ** k) / (np.sqrt(v[j] / (1 - 0.999 ** k)) + 1e-5)
                p[j] = p[j] - lr * (step_j + (0.1 * p[j] if p[j].ndim == 2 else 0.0))
                tgt[j] = 0.995 * tgt[j] + 0.005 * p[j]
            for a, b in zip(flat(s["params"]), p, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-6)
            ref = deployed(jax.tree_util.tree_unflatten(tree, tgt))
            for a, b in zip(flat(s["target"]), flat(ref), strict=True):
                np.testing.assert_allclose(a, b, atol=2e-6)

    def test_parameter_counts_by_hand(self):
        w, o, a, t = 256, 1345, 17, 128
        torso = (o * w + w) + 2 * (w * 3 * w + 3 * w) + 2 * o + 2 * w
        head = (2 * w * w + w) + (w * a + a) + 2 * (2 * w) + 2 * w
        aux = (2 * w + a) * t + t + t * (o + 1) + o + 1
        for tp in (1.0, 0.0):
            tr = RQTrainer(RQConfig(tp_coef=tp))
            p = tr.arm.init(jax.random.PRNGKey(0))
            self.assertEqual(sum(x.size for x in leaves(p)), torso + head + (aux if tp else 0))
            self.assertEqual((tr.params_total, tr.params_target_copy), (torso + head + (aux if tp else 0), torso + head))


# ----------------------------------------------------------------------------------------------------------------------
# (10) learning on the chain
# ----------------------------------------------------------------------------------------------------------------------
class TestLearnsTheChain(ChainCase):
    def fit(self, nstep):
        """Uniformly random data, then 14 phases (2800 optimiser steps) of the real learner. The cue is ignored for the first
        600-800 steps: a plateau that a plain regression on whole episodes shows too (REVIEW.md, point 10)."""
        tr = RQTrainer(TOY._replace(nstep=nstep), width=32)
        learner, _, buf = self.collected(tr, 20)
        for i in range(14):
            learner, _ = tr.learn(learner, buf, 320, 1e-3 if i < 10 else 1e-4, jax.random.PRNGKey(i))
            buf, _ = tr.refresh(learner["params"], buf, 20)
        return learned_q(tr, learner["params"])

    def test_one_step_targets_give_the_optimal_q(self):
        q = self.fit(1)
        self.assertLess(np.abs(q - chain_q(0.97, False)).max(), 0.12)
        self.assertEqual([int(q[c, LEN - 1].argmax()) for c in (0, 1)], [0, 1])   # needs the cue of four steps earlier

    def test_five_step_targets_give_the_uncorrected_value(self):
        """n = 5 covers the whole chain, so on random data the fixed point is the return of random behaviour (README: known bias)."""
        q, want = self.fit(5), chain_q(0.97, True)
        self.assertLess(np.abs(q - want).max(), 0.2)          # the realised returns alone differ from `want` by up to 0.08
        self.assertLess(np.abs(q - want).mean(), 0.04)
        self.assertGreater(np.abs(want - chain_q(0.97, False)).max(), 0.8)   # so the two fixed points cannot be confused
        self.assertEqual([int(q[c, LEN - 1].argmax()) for c in (0, 1)], [0, 1])

    def test_whole_run_with_registered_n_and_a_reset(self):
        tr = RQTrainer(TOY._replace(total_steps=40 * 512, utd=16, reset_at=(15,), lr=1e-3), width=32)
        params, curve, _ = tr.train(0)
        ret = curve[:, CURVE_COLS.index("fin_ret")] / curve[:, CURVE_COLS.index("n_done")]
        self.assertLess(ret[:2].mean(), 0.2)                  # random: (1 + 0.2) / 17
        self.assertGreater(ret[-5:].mean(), 1.0)              # optimum 1.2
        self.assertEqual([int(x) for x in learned_q(tr, params)[:, LEN - 1].argmax(-1)], [0, 1])


if __name__ == "__main__":
    unittest.main()
