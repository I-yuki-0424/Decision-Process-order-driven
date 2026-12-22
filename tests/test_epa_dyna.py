"""TASK-20261125-041: Dyna-style PPO (src/pipeline/epa_dyna.py)."""
import sys
import unittest

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_dyna import DynaTrainer, _split_obs, init_model, model_forward, model_loss, model_sample  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, env_reset, env_step  # noqa: E402

CFG = PPOConfig(total_steps=2 * 16 * 8, num_envs=16, num_steps=8, epochs=1, minibatches=4, value_norm=0.99, adv_norm="batch", warmup=0.05)
SMALL = dict(im_envs=16, im_h=4, im_epochs=1, im_minibatches=4, im_start=0.0, buf_k=2, wm_steps=2, wm_batch=32)


def real_batch(n=64, seed=0):
    k = jax.random.PRNGKey(seed)
    obs, st = env_reset(jax.random.split(k, n))
    act = jax.random.randint(jax.random.fold_in(k, 1), (n,), 0, 17)
    nobs, _, rew, done = env_step(jax.random.split(jax.random.fold_in(k, 2), n), st, act)
    return obs, act, nobs, rew, done


class TestModel(unittest.TestCase):
    def test_observation_format_round_trip(self):
        obs, *_ = real_batch()
        t = _split_obs(obs)   # the env's own observation decodes to valid classes
        self.assertEqual(t["block"].shape, (64, 63))
        self.assertTrue(bool((t["inv"] >= 0).all() & (t["inv"] <= 9).all()))
        self.assertTrue(np.allclose(np.asarray(obs[:, 1339:1343]).sum(-1), 1.0))   # direction one-hot

    def test_sample_has_env_format(self):
        m = init_model(jax.random.PRNGKey(0), c=16, hidden=32)
        obs, act, *_ = real_batch()
        nobs, r, d = model_sample(m, obs, act, jax.random.PRNGKey(1))
        self.assertEqual(nobs.shape, obs.shape)
        grid = np.asarray(nobs[:, :1323]).reshape(64, 63, 21)
        self.assertTrue(np.allclose(grid[..., :17].sum(-1), 1.0))   # one block class per cell
        self.assertEqual(r.shape, (64,))
        self.assertEqual(d.dtype, jnp.bool_)

    def test_model_learns_executed_transitions(self):
        m = init_model(jax.random.PRNGKey(0), c=16, hidden=64)
        data = real_batch(128)
        opt = optax.adam(3e-3)
        o = opt.init(m)
        l0 = float(model_loss(m, *data))
        @jax.jit
        def step(m, o):
            loss, g = jax.value_and_grad(model_loss)(m, *data)
            upd, o = opt.update(g, o, m)
            return optax.apply_updates(m, upd), o, loss

        for _ in range(60):
            m, o, l1 = step(m, o)
        self.assertLess(float(l1), 0.5 * l0)


class TestModelV2(unittest.TestCase):
    def test_v1_unchanged_by_v2_option(self):   # S1 results stay reproducible: v1 has no rew2 head and the same keys as before
        m = init_model(jax.random.PRNGKey(0), c=16, hidden=32)
        self.assertNotIn("rew2", m)

    def test_twohot_reward_is_exact_on_support(self):
        from src.pipeline.epa_dyna import REW_BINS, _twohot
        r = jnp.array([0.0, 1.0, -0.1, 0.9, 0.05])
        self.assertTrue(np.allclose((_twohot(r) * REW_BINS).sum(-1), r, atol=1e-5))

    def test_v2_learns_and_samples(self):
        m = init_model(jax.random.PRNGKey(0), c=16, hidden=64, version=2)
        data = real_batch(128)
        nobs, r, d = model_sample(m, data[0], data[1], jax.random.PRNGKey(2))
        self.assertEqual(r.shape, (128,))
        self.assertTrue(np.isfinite(float(model_loss(m, *data))))


class TestTrainer(unittest.TestCase):
    def _run(self, model):
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        tr = DynaTrainer(arm, CFG, model=model, wm_c=8, wm_hidden=16, **SMALL)
        params, curve, _ = tr.train(5)
        self.assertEqual(curve.shape, (tr.n_updates, 22))
        self.assertTrue(np.isfinite(curve).all())
        self.assertTrue((curve[:, 11] >= 0).all() and (curve[:, 11] <= 1).all())   # imagined done fraction
        return tr, params

    def test_learned_counts_model_params(self):
        tr, _ = self._run("learned")
        self.assertGreater(tr.model_params, 0)
        self.assertEqual(tr.im_steps_total, tr.n_updates * 16 * 4)

    def test_learned_conditioned_on_agent_state(self):   # L4
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        tr = DynaTrainer(arm, CFG, model="learned", wm_c=8, wm_hidden=16, wm_version=2, wm_cond=True, **SMALL)
        self.assertEqual(tr.cond_dim, 32)
        _, curve, _ = tr.train(6)
        self.assertTrue(np.isfinite(curve).all())

    def test_oracle_runs_and_has_no_model(self):
        tr, _ = self._run("oracle")
        self.assertEqual(tr.model_params, 0)

    def test_hybrid_factorial_runs(self):
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        kw = dict(SMALL, im_h=1, im_envs=64)
        tr = DynaTrainer(arm, CFG, model="hybrid", wm_c=8, wm_hidden=16, wm_version=2, hybrid_obs="model", hybrid_rew="sim", **kw)
        _, curve, _ = tr.train(7)
        self.assertTrue(np.isfinite(curve).all())
        with self.assertRaises(ValueError):
            DynaTrainer(arm, CFG, model="hybrid", im_h=4)

    def test_rejects_bad_settings(self):
        arm = ARM_BUILDERS["ppo_gru"](width=32)
        with self.assertRaises(ValueError):
            DynaTrainer(arm, CFG, model="perfect")
        with self.assertRaises(ValueError):
            DynaTrainer(ARM_BUILDERS["ppo_mlp"](), CFG)


class TestModelV3(unittest.TestCase):
    """Event reward head with episode memory (docs/experiments/2026-12-22_reward_memory)."""

    def _traj(self, S=12, n=4, seed=0):
        k = jax.random.PRNGKey(seed)
        obs, st = env_reset(jax.random.split(k, n))
        out = []
        for t in range(S):
            kt = jax.random.fold_in(k, 10 + t)
            act = jax.random.randint(kt, (n,), 0, 17)
            nobs, st, _, _ = env_step(jax.random.split(kt, n), st, act)
            out.append((obs, act, nobs))
            obs = nobs
        obs, act, nobs = (jnp.stack(x) for x in zip(*out))
        done = jnp.zeros((S, n), jnp.bool_).at[5, 1].set(True)   # env 1 ends an episode at step 5
        return obs, act, nobs, done

    def _model(self, bias=0.0):
        m = init_model(jax.random.PRNGKey(0), c=16, hidden=32, version=3, mem_dim=8)
        m["mem"]["gate"]["b"] += 6.0 + bias   # open gates, so that every step visibly changes the memory
        return m

    def test_memory_matches_the_step_recursion_and_resets(self):
        from src.pipeline.epa_dyna import mem_log_step, mem_states
        m, (obs, act, nobs, done) = self._model(), self._traj()
        L0 = -0.3 * jnp.ones((4, 8))
        L = mem_states(m, obs, act, nobs, done, L0)
        h = 1.0 - jnp.exp(L0)
        for t in range(act.shape[0]):   # m' = m + u (1 - m), cleared on termination
            self.assertTrue(np.allclose(1.0 - jnp.exp(L[t]), h, atol=1e-4), t)
            u = 1.0 - jnp.exp(mem_log_step(m, obs[t], act[t], nobs[t]))
            h = jnp.where(done[t][:, None], 0.0, h + u * (1.0 - h))
        self.assertTrue(np.allclose(1.0 - jnp.exp(L[-1]), h, atol=1e-4))
        self.assertTrue(np.allclose(L[6, 1], 0.0, atol=1e-5))

    def test_memory_is_causal(self):   # changing step t (action and result) must not change the memory read AT step t or earlier
        from src.pipeline.epa_dyna import mem_states
        m, (obs, act, nobs, done) = self._model(), self._traj()
        L0 = jnp.zeros((4, 8))
        a = mem_states(m, obs, act, nobs, done, L0)
        b = mem_states(m, obs, act.at[7].set((act[7] + 1) % 17), nobs.at[7].set(0.0), done, L0)
        self.assertTrue(np.array_equal(a[:8], b[:8]))
        self.assertFalse(np.allclose(a[8], b[8]))

    def test_event_logit_is_calibrated_under_positive_weighting(self):   # constant input, 1 event in 8: P(event) must be 1/8, not 10x the odds
        m = init_model(jax.random.PRNGKey(0), c=8, hidden=16, version=3)
        obs, act, nobs, _, done = (x[:1].repeat(64, 0) for x in real_batch())
        rew = (jnp.arange(64) % 8 == 0).astype(jnp.float32)
        opt = optax.adam(3e-3)
        o = opt.init(m)

        @jax.jit
        def step(m, o):
            upd, o = opt.update(jax.grad(model_loss)(m, obs, act, nobs, rew, done), o, m)
            return optax.apply_updates(m, upd), o

        for _ in range(400):
            m, o = step(m, o)
        p = model_forward(m, obs, act)
        self.assertAlmostEqual(float(jax.nn.sigmoid(p["ev"])[0]), 0.125, delta=0.02)
        self.assertAlmostEqual(float(p["rew"][0]), 0.125, delta=0.03)

    def _trainer(self, model="learned", cls=DynaTrainer, **kw):
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        cfg = CFG._replace(total_steps=4 * 16 * 8)   # 4 updates: the 2-rollout buffer fills and wraps
        return cls(arm, cfg, model=model, wm_c=8, wm_hidden=16, **{**SMALL, **kw})

    def test_v3_trains_with_and_without_memory(self):
        for mem in (0, 8):
            tr = self._trainer(wm_version=3, wm_mem=mem)
            self.assertFalse(tr.sim)   # the learned arm never touches the simulator in imagination
            _, curve, _ = tr.train(8)
            self.assertEqual(curve.shape, (4, 22))
            self.assertTrue(np.isfinite(curve).all())
            shapes = jax.eval_shape(tr.init, jax.random.PRNGKey(0))["wm"]
            self.assertEqual(tr.model_params, sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(shapes)))
            self.assertEqual("mem" in shapes, mem > 0)

    def test_v3_hybrid_acceptance_cell_runs(self):
        tr = self._trainer("hybrid", wm_version=3, wm_mem=8, im_h=1, im_envs=64, hybrid_obs="sim", hybrid_rew="model")
        self.assertEqual(tr.hybrid_rew, "modelv3mem8")   # own arm name, never mixed with the v2 cell
        _, curve, _ = tr.train(9)
        self.assertTrue(np.isfinite(curve).all())

    def test_window_start_state_follows_the_buffer(self):   # with fixed model parameters the windowed memory equals one uninterrupted pass
        from src.pipeline.epa_dyna import mem_states
        tr = self._trainer(wm_version=3, wm_mem=8, wm_lr=0.0)
        st = tr.init(jax.random.PRNGKey(3))
        st["wm"]["mem"]["gate"]["b"] += 3.0
        seen = []
        for u in range(4):
            st, _ = tr.update(st)
            seen.append(jax.tree_util.tree_map(np.asarray, {k: st["wb"][k][u % 2] for k in ("obs", "act", "nobs", "done")}))
        full = [jnp.concatenate([s[k] for s in seen]) for k in ("obs", "act", "nobs", "done")]
        L = mem_states(st["wm"], *full, jnp.zeros((16, 8)))
        self.assertTrue(np.allclose(st["mem0"], L[3 * 8], atol=1e-4))   # the next window starts with rollout 3

    def test_v1_and_v2_are_bit_identical_to_task041(self):
        """Same initial state and the same lowered XLA program. Trained values are not compared: on the GPU one compiled program
        already differs from itself between two runs (up to 7e-5 in the curve); on the CPU they were equal bit for bit."""
        from tests import epa_dyna_v2_reference as ref
        for model, kw in (("learned", dict(wm_version=1)), ("learned", dict(wm_version=2)), ("learned", dict(wm_version=2, wm_cond=True)),
                          ("hybrid", dict(wm_version=2, im_h=1, im_envs=64, hybrid_obs="sim", hybrid_rew="model"))):
            new, old = (self._trainer(model, cls, **kw) for cls in (DynaTrainer, ref.DynaTrainer))
            sa, sb = (t.init(jax.random.PRNGKey(4)) for t in (new, old))
            self.assertEqual(jax.tree_util.tree_structure(sa), jax.tree_util.tree_structure(sb))
            for x, y in zip(jax.tree_util.tree_leaves(sa), jax.tree_util.tree_leaves(sb)):
                self.assertTrue(np.array_equal(x, y), (model, kw))
            self.assertTrue(new.update.lower(sa).as_text() == old.update.lower(sb).as_text(), (model, kw))


class TestRewardHeadDiag(unittest.TestCase):
    def test_all_heads_are_scored_on_the_same_rollouts(self):
        from scripts.run_reward_head_diag import HEADS, HeadDiagTrainer, reduce_head
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        tr = HeadDiagTrainer(arm, CFG, wm_c=8, wm_hidden=16, buf_k=2, wm_steps=2, wm_batch=32)
        st = tr.init(jax.random.PRNGKey(0))
        logs = []
        for _ in range(2):
            st, (_, out) = tr.update(st)
            logs.append(jax.device_get(out))
        r = {k: reduce_head([x[k] for x in logs]) for k in HEADS}
        self.assertEqual({v["steps"] for v in r.values()}, {2.0 * 16 * 8})
        self.assertEqual(len({v["events"] for v in r.values()}), 1)
        self.assertTrue(all(np.isfinite(v["mse_ratio"]) for v in r.values()))


if __name__ == "__main__":
    unittest.main()
