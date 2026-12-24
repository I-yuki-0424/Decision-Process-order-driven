"""TASK-20261125-041: Dyna-style PPO (src/pipeline/epa_dyna.py)."""
import sys
import unittest

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_dyna import DynaTrainer, _split_obs, init_model, mix_obs, model_forward, model_loss, model_sample  # noqa: E402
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

    def test_mixed_observation_sources(self):   # E5: every part of nobs, and done, from the intended source
        obs, act, nobs_s, _, _ = real_batch()
        d_s = jnp.arange(obs.shape[0]) % 2 == 0   # sources made to differ everywhere done is concerned
        m = init_model(jax.random.PRNGKey(0), c=8, hidden=16, version=2)
        nobs_m, _, _ = model_sample(m, obs, act, jax.random.PRNGKey(1))
        d_m = ~d_s
        parts = dict(map=slice(0, 1323), inventory=slice(1323, 1335), intrinsics=slice(1335, 1339), direction=slice(1339, 1343),
                     light=slice(1343, 1344), sleeping=slice(1344, 1345))
        self.assertEqual(nobs_s.shape[-1], 1345)
        for k in ("map", "inventory", "light"):   # the comparison can fail: the two sources differ
            self.assertFalse(np.array_equal(nobs_s[:, parts[k]], nobs_m[:, parts[k]]), k)
        for opt, from_sim in (("simvec", set(parts) - {"map"}), ("simmap", {"map"})):
            nobs, d = mix_obs(opt, (nobs_s, d_s), (nobs_m, d_m))
            self.assertEqual(nobs.shape, nobs_s.shape)
            for k, sl in parts.items():
                np.testing.assert_array_equal(nobs[:, sl], (nobs_s if k in from_sim else nobs_m)[:, sl], err_msg=f"{opt} {k}")
            np.testing.assert_array_equal(d, d_s if opt == "simvec" else d_m)
        for opt, want in (("sim", nobs_s), ("model", nobs_m)):
            self.assertIs(mix_obs(opt, (nobs_s, d_s), (nobs_m, d_m))[0], want)

    def test_mixed_factorial_runs(self):
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        kw = dict(SMALL, im_h=1, im_envs=64)
        for opt in ("simvec", "simmap"):
            tr = DynaTrainer(arm, CFG, model="hybrid", wm_c=8, wm_hidden=16, wm_version=2, hybrid_obs=opt, hybrid_rew="sim", **kw)
            _, curve, _ = tr.train(7)
            self.assertEqual(tr.hybrid_obs, opt)
            self.assertTrue(np.isfinite(curve).all(), opt)

    def test_rejects_bad_settings(self):
        arm = ARM_BUILDERS["ppo_gru"](width=32)
        with self.assertRaises(ValueError):
            DynaTrainer(arm, CFG, model="hybrid", im_h=1, hybrid_obs="simfoo")
        with self.assertRaises(ValueError):
            DynaTrainer(arm, CFG, model="hybrid", im_h=1, hybrid_rew="simvec")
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


def world(pos=(30, 30), blocks=(), zombies=(), cows=(), skeletons=(), arrows=(), **fields):
    """One hand-built EnvState (batch of 1): all grass, no mobs except the given ones. blocks: ((row, col), BlockType value)."""
    _, st = env_reset(jax.random.split(jax.random.PRNGKey(0), 1))
    m, mm = np.full(st.map.shape, 2), np.zeros(st.mob_map.shape, bool)
    for (r, c), v in blocks:
        m[0, r, c] = v

    def mobs(old, cells, on_map=True):
        q, k = np.zeros(old.position.shape, np.int32), np.zeros(old.mask.shape, bool)
        for i, (r, c) in enumerate(cells):
            q[0, i], k[0, i] = (r, c), True
            mm[0, r, c] |= on_map
        return old.replace(position=jnp.array(q, old.position.dtype), mask=jnp.array(k))

    z, w, sk, ar = mobs(st.zombies, zombies), mobs(st.cows, cows), mobs(st.skeletons, skeletons), mobs(st.arrows, arrows, False)
    st = st.replace(map=jnp.array(m, st.map.dtype), mob_map=jnp.array(mm), player_position=jnp.array([pos], st.player_position.dtype),
                    zombies=z, cows=w, skeletons=sk, arrows=ar)
    return st.replace(**{k: jnp.full_like(getattr(st, k), v) for k, v in fields.items()})


def render(st):
    from craftax.craftax_classic.renderer import render_craftax_symbolic
    return jax.vmap(render_craftax_symbolic)(st).astype(jnp.float32)


def cells(pos):
    return {(pos[0] + r, pos[1] + c) for r in range(-3, 4) for c in range(-4, 5)}


NOOP, LEFT, RIGHT, UP, DOWN = range(5)


class TestGateRules(unittest.TestCase):
    """E3 discard rule (docs/experiments/2026-12-23_predictor_ab_oracle_limits/E3_RULE.md)."""

    def _rules(self, st, act, gate="adj", seen=None):
        from src.pipeline.epa_dyna import gate_rules, seen_init, seen_reveal
        seen = seen_init(st) if seen is None else seen
        a, b = gate_rules(render(st), jnp.array([act]), seen_reveal(seen, st.player_position), gate)
        return bool(a[0]), bool(b[0])

    def _step(self, st, seen, act):
        from src.pipeline.epa_dyna import seen_step
        _, st2, _, d = env_step(jax.random.split(jax.random.PRNGKey(3), 1), st, jnp.array([act]))
        return st2, seen_step(seen, st2, d), bool(d[0])

    def test_unseen_and_seen_terrain(self):
        from src.pipeline.epa_dyna import seen_init
        st = world()
        for act in (LEFT, RIGHT, UP, DOWN):
            self.assertEqual(self._rules(st, act), (True, False), act)
        for act in (NOOP, 5, 6, 16):
            self.assertEqual(self._rules(st, act), (False, False), act)
        st2, seen, _ = self._step(st, seen_init(st), LEFT)
        self.assertEqual(st2.player_position[0].tolist(), [30, 29])
        self.assertFalse(self._rules(st2, RIGHT, seen=seen)[0])   # back into seen terrain
        self.assertTrue(self._rules(st2, LEFT, seen=seen)[0])
        self.assertTrue(self._rules(st2, UP, seen=seen)[0])

    def test_blocked_moves_reveal_nothing(self):
        for v, blocked in ((4, True), (3, True), (5, True), (11, True), (16, True), (14, False), (7, False), (13, False)):
            self.assertEqual(self._rules(world(blocks=(((30, 29), v),)), LEFT)[0], not blocked, v)   # lava (14) can be entered
        self.assertFalse(self._rules(world(cows=[(30, 29)]), LEFT)[0])
        self.assertFalse(self._rules(world(is_sleeping=True), LEFT)[0])
        self.assertFalse(self._rules(world(pos=(30, 0)), LEFT)[0])    # the world border blocks
        self.assertTrue(self._rules(world(pos=(30, 1)), LEFT)[0])     # one more column of border cells comes into view
        self.assertTrue(self._rules(world(arrows=[(30, 29)]), LEFT)[0])   # an arrow does not block

    def test_hostile_mobs(self):
        for kind in ("zombies", "skeletons", "arrows"):
            for r in (-1, 0, 1):
                for c in (-1, 0, 1):
                    self.assertEqual(self._rules(world(**{kind: [(30 + r, 30 + c)]}), NOOP), (False, True), (kind, r, c))
            far = world(**{kind: [(30, 28)]})   # in view, two cells to the left
            self.assertFalse(self._rules(far, NOOP)[1])
            self.assertTrue(self._rules(far, LEFT)[1])        # walking towards it
            self.assertFalse(self._rules(far, RIGHT)[1])
            self.assertTrue(self._rules(far, NOOP, "view")[1])
            self.assertTrue(self._rules(world(**{kind: [(27, 26)]}), NOOP, "view")[1])    # view corner
            self.assertFalse(self._rules(world(**{kind: [(26, 30)]}), NOOP, "view")[1])   # outside the view
        blocked = world(zombies=[(30, 28)], blocks=(((30, 29), 4),))
        self.assertFalse(self._rules(blocked, LEFT)[1])   # a blocked move leads nowhere

    def test_cow_is_not_hostile(self):
        for gate in ("adj", "view"):
            self.assertEqual(self._rules(world(cows=[(30, 31)]), NOOP, gate), (False, False))

    def test_memory_is_cleared_at_episode_end(self):
        from src.pipeline.epa_dyna import seen_add, seen_init
        st = world(timestep=9999)   # the next step reaches the episode limit
        seen = seen_add(seen_init(st), jnp.array([[10, 10]]))
        st2, seen2, done = self._step(st, seen, LEFT)
        self.assertTrue(done)
        self.assertEqual(int(seen2.sum()), 63)
        self.assertTrue(np.array_equal(seen2, seen_init(st2)))

    def test_rollouts_match_brute_force(self):
        """Two consecutive real rollouts with episode ends: the stored booleans equal a set of cells kept by hand, and rule (a), decided from the
        observation, equals 'the simulator really moved the agent and its new view holds an unseen cell' on every step that did not end an episode."""
        from src.pipeline.epa_dyna import gate_rules
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        cfg = CFG._replace(num_steps=64, total_steps=2 * 16 * 64)
        tr = DynaTrainer(arm, cfg, model="oracle", im_gate="adj", **dict(SMALL, im_h=1, im_envs=64))
        st = tr.init(jax.random.PRNGKey(11))
        st["env"] = st["env"].replace(timestep=st["env"].timestep.at[:6].set(jnp.array([9995, 9980, 9960, 9940, 9930, 9900])),
                                      is_sleeping=st["env"].is_sleeping.at[6:9].set(True), player_energy=st["env"].player_energy.at[6:9].set(3))
        sets = [cells(p) for p in np.asarray(st["env"].player_position)]
        n_end = n_a = n_step = 0
        for k in range(2):
            env, obs, carry, ep_ret, traj, _ = tr._rollout(st["params"], st, jax.random.PRNGKey(20 + k))
            reveal, seen = (np.asarray(x) for x in tr._gate)
            self.assertNotIn("reveal", traj)
            pos = np.concatenate([np.asarray(tr._traj_env.player_position), np.asarray(env.player_position)[None]])
            done = np.asarray(traj["done"])
            for t in range(64):
                ra = np.asarray(gate_rules(traj["obs"][t], traj["act"][t], jnp.asarray(reveal[t]), "adj")[0])
                for n in range(16):
                    p, q = pos[t, n], pos[t + 1, n]
                    for i, (r, c) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
                        if 0 <= p[0] + r < 64 and 0 <= p[1] + c < 64:
                            self.assertEqual(bool(reveal[t, n, i]), not cells((p[0] + r, p[1] + c)) <= sets[n])
                    if done[t, n]:
                        sets[n], n_end = cells(q), n_end + 1
                    else:
                        self.assertEqual(bool(ra[n]), not cells(q) <= sets[n], (k, t, n))
                        sets[n] |= cells(q)
                        n_a, n_step = n_a + int(ra[n]), n_step + 1
            self.assertEqual(seen.sum((1, 2)).tolist(), [len(x) for x in sets])
            st = dict(st, env=env, obs=obs, carry=carry, ep_ret=ep_ret, seen=tr._gate[1])
        self.assertGreaterEqual(n_end, 6)
        self.assertTrue(0 < n_a < n_step)


class TestGateLoss(unittest.TestCase):
    def _setup(self, adv_norm, gate="adj"):
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        tr = DynaTrainer(arm, CFG._replace(adv_norm=adv_norm), model="oracle", im_gate=gate, **dict(SMALL, im_h=1, im_envs=64))
        params = arm.init(jax.random.PRNGKey(1))
        obs, act, *_ = real_batch(64)
        k = jax.random.split(jax.random.PRNGKey(2), 4)
        carry = jax.tree_util.tree_map(lambda x: 0.3 * jax.random.normal(k[0], jnp.shape(x)), arm.init_carry(64))
        logits, value, _ = arm.step(params, carry, obs)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[:, None], 1)[:, 0]
        mb = dict(obs=obs, carry=carry, act=act, logp=logp + 0.3 * jax.random.normal(k[1], (64,)), val=value + 0.3 * jax.random.normal(k[2], (64,)),
                  adv=jax.random.normal(k[3], (64,)), ret=value + 0.5)
        return tr, params, mb

    def _close(self, x, y):
        for a, b in zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y), strict=True):
            self.assertTrue(np.allclose(a, b, rtol=1e-4, atol=1e-6), float(jnp.abs(a - b).max()))

    def test_unit_weights_equal_the_unweighted_loss(self):
        from src.pipeline.epa_dyna import wstandardize
        for norm in ("batch", "minibatch"):
            tr, params, mb = self._setup(norm)
            ref = self._setup(norm, "")[0]
            vg = lambda t, b: jax.value_and_grad(t._loss_im, has_aux=True)(params, b)
            new, old = vg(tr, dict(mb, w=jnp.ones((64,)))), vg(ref, mb)
            self.assertGreater(float(optax.global_norm(old[1])), 1e-3)
            self._close(new, old)
        x = mb["adv"]
        self._close(wstandardize(x, jnp.ones((64,))), (x - x.mean()) / (x.std() + 1e-8))

    def test_discarded_rows_have_no_influence(self):
        """Weight-0 rows with corrupted targets give the unweighted loss and gradient of the kept rows alone."""
        w = (jnp.arange(64) % 3 != 0).astype(jnp.float32)
        keep = np.flatnonzero(np.asarray(w))
        for norm in ("batch", "minibatch"):
            tr, params, mb = self._setup(norm)
            ref = self._setup(norm, "")[0]
            bad = {k: jnp.where(w > 0, mb[k], 7.0) for k in ("adv", "ret", "val", "logp")}
            sub = jax.tree_util.tree_map(lambda x: x[keep], mb)
            self._close(jax.value_and_grad(tr._loss_im, has_aux=True)(params, dict(mb, w=w, **bad)),
                        jax.value_and_grad(ref._loss_im, has_aux=True)(params, sub))

    def test_empty_minibatch_is_finite(self):
        from src.pipeline.epa_dyna import wstandardize
        for norm in ("batch", "minibatch"):
            tr, params, mb = self._setup(norm)
            (loss, _), g = jax.value_and_grad(tr._loss_im, has_aux=True)(params, dict(mb, w=jnp.zeros((64,))))
            self.assertEqual((float(loss), float(optax.global_norm(g))), (0.0, 0.0))
        self.assertTrue(np.isfinite(wstandardize(mb["adv"], jnp.zeros((64,)))).all())

    def test_gated_training_runs_and_reports_shares(self):
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        for gate in ("adj", "view"):
            tr = DynaTrainer(arm, CFG, model="oracle", im_gate=gate, **dict(SMALL, im_h=1, im_envs=64))
            _, curve, _ = tr.train(5)
            self.assertEqual(curve.shape, (tr.n_updates, 26))
            self.assertTrue(np.isfinite(curve).all())
            a, b, both, kept = curve[:, 22:].T
            self.assertTrue(np.allclose(a + b - both + kept, 1.0, atol=1e-6))
            self.assertTrue((a > 0).all() and (kept > 0).all())

    def test_rejects_bad_settings(self):
        arm = ARM_BUILDERS["ppo_gru"](width=32)
        for kw in (dict(model="oracle", im_h=1, im_gate="near"), dict(model="oracle", im_h=4, im_gate="adj"),
                   dict(model="learned", im_h=1, im_gate="adj"), dict(model="hybrid", im_h=1, im_gate="view")):
            with self.assertRaises(ValueError):
                DynaTrainer(arm, CFG, **kw)


class TestGateUnchanged(unittest.TestCase):
    def test_without_gate_the_program_is_the_one_before_the_option(self):
        """im_gate="": same initial state and same lowered XLA program as the module at bd750e9, for every mode."""
        from tests import epa_dyna_pregate_reference as ref
        arm = ARM_BUILDERS["ppo_gru"](width=32, ln=True, skip=True, tp_coef=1.0)
        h1 = dict(im_h=1, im_envs=64)
        for model, kw in (("oracle", {}), ("oracle", h1), ("learned", dict(wm_version=1)), ("learned", dict(wm_version=2, wm_cond=True)),
                          ("learned", dict(wm_version=3, wm_mem=8)), ("hybrid", dict(h1, wm_version=2, hybrid_obs="sim", hybrid_rew="model")),
                          ("hybrid", dict(h1, wm_version=3, wm_mem=8, hybrid_obs="model", hybrid_rew="sim"))):
            new, old = (c(arm, CFG, model=model, wm_c=8, wm_hidden=16, **{**SMALL, **kw}) for c in (DynaTrainer, ref.DynaTrainer))
            sa, sb = (t.init(jax.random.PRNGKey(4)) for t in (new, old))
            self.assertEqual(jax.tree_util.tree_structure(sa), jax.tree_util.tree_structure(sb))
            for x, y in zip(jax.tree_util.tree_leaves(sa), jax.tree_util.tree_leaves(sb)):
                self.assertTrue(np.array_equal(x, y), (model, kw))
            self.assertTrue(new.update.lower(sa).as_text() == old.update.lower(sb).as_text(), (model, kw))
        gated = DynaTrainer(arm, CFG, model="oracle", im_gate="adj", **{**SMALL, **h1})   # the comparison can fail
        plain = DynaTrainer(arm, CFG, model="oracle", **{**SMALL, **h1})
        k = jax.random.PRNGKey(4)
        self.assertFalse(gated.update.lower(gated.init(k)).as_text() == plain.update.lower(plain.init(k)).as_text())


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
