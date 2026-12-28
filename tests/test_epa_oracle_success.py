"""Tests of arm P1 of the Phase 5 pre-checks (needs craftax; CPU is enough).

  python -m unittest tests.test_epa_oracle_success
"""
import unittest

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from craftax.craftax_classic.constants import Action, BlockType
    from src.model.epa_policies import GRUArm, MLPArm, N_ACT
    from src.pipeline import epa_harness as eh
    from src.pipeline import epa_oracle_success as eo
    HAVE = True
except ImportError:   # pragma: no cover - host without craftax
    HAVE = False

N, T = 4, 8
MASKED = [0, 1, 2, 3, 4, 6]


def tree_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


@unittest.skipUnless(HAVE, "craftax/jax not importable")
class TestOracleSuccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = eh.PPOConfig(total_steps=2 * N * T, num_envs=N, num_steps=T, epochs=2, minibatches=2, value_norm=0.99, adv_norm="batch")
        arm = GRUArm(16, ln=True, skip=True, tp_coef=1.0, tp_hidden=16)
        cls.base, cls.tr = eh.Trainer(arm, cls.cfg), eo.OracleSuccessTrainer(arm, cls.cfg, bound=3.0)
        cls.key = jax.random.PRNGKey(5)
        cls.st0, cls.st1 = cls.base.init(jax.random.PRNGKey(3)), cls.tr.init(jax.random.PRNGKey(3))
        # env 0 hits the episode limit inside the rollout (one auto-reset), env 1 sleeps at the start
        env = cls.st1["env"]
        env = env.replace(timestep=env.timestep.at[0].set(eh.EPISODE_LIMIT - 4),
                          is_sleeping=env.is_sleeping.at[1].set(True), player_energy=env.player_energy.at[1].set(3))
        cls.st0, cls.st1 = dict(cls.st0, env=env), dict(cls.st1, env=env)
        cls.scale = jnp.linspace(-0.6, 0.9, N_ACT)
        cls.params = cls.with_scale(cls.st1["params"], cls.scale)
        roll = jax.jit(lambda p, st, k: cls.tr._rollout(p, st, k))
        cls.out0 = jax.jit(cls.base._rollout)(cls.st0["params"], cls.st0, cls.key)
        cls.out_zero = roll(cls.st1["params"], cls.st1, cls.key)
        cls.out_scaled = roll(cls.params, cls.st1, cls.key)
        cls.tr._extra = None

    @staticmethod
    def with_scale(params, scale):
        return {**params, "pi": {**params["pi"], "succ_scale": scale}}

    # (1)
    def test_zero_scale_equals_plain_trainer(self):
        pi = dict(self.st1["params"]["pi"])
        np.testing.assert_array_equal(np.asarray(pi.pop("succ_scale")), np.zeros(N_ACT))
        self.assertTrue(tree_equal(pi, self.st0["params"]["pi"]))   # the scales change no other init
        t0, t1 = self.out0[4], self.out_zero[4]
        for k in t0:
            np.testing.assert_array_equal(np.asarray(t0[k]), np.asarray(t1[k]), err_msg=k)
        self.assertTrue(tree_equal(self.out0[0], self.out_zero[0]))
        np.testing.assert_array_equal(np.asarray(self.out0[5]), np.asarray(self.out_zero[5]))
        # logits: equal at s = 0 and different at s != 0 on the same bits
        l0 = self.base.arm.step(self.st0["params"], t0["carry"][2], t0["obs"][2])[0]
        l1 = self.tr.arm.step(self.st1["params"], t1["carry"][2], t1["obs"][2])[0]
        bits = (t1["succ"][2], t1["awake"][2], 3.0)
        np.testing.assert_array_equal(np.asarray(l0), np.asarray(l1 + eo.adjustment(jnp.zeros(N_ACT), *bits)))
        self.assertGreater(float(jnp.abs(eo.adjustment(self.scale, *bits)).max()), 0.5)

    # (2) + (3)
    def test_branches_leave_the_real_trajectory_unchanged(self):
        traj = self.out_scaled[4]
        self.assertFalse(np.array_equal(np.asarray(traj["logp"]), np.asarray(self.out0[4]["logp"])))   # the scales do act
        step, branch = jax.jit(eh.env_step), jax.jit(jax.vmap(eo.branch_state))
        label = jax.jit(jax.vmap(eo.success_label))
        env, compared, ended = self.st1["env"], 0, 0
        for t, k in enumerate(jax.random.split(self.key, T)):
            keys = jax.random.split(jax.random.split(k)[1], N)
            act = traj["act"][t]
            nobs, env2, rew, done = step(keys, env, act)
            np.testing.assert_array_equal(np.asarray(nobs), np.asarray(traj["nobs"][t]))
            np.testing.assert_array_equal(np.asarray(rew), np.asarray(traj["rew"][t]))
            np.testing.assert_array_equal(np.asarray(done), np.asarray(traj["done"][t]))
            br = branch(keys, env, act)
            lab = np.asarray(label(env, br))
            for i in range(N):
                pick = lambda tree: jax.tree_util.tree_map(lambda x: x[i], tree)
                same = tree_equal(pick(br), pick(env2))
                self.assertEqual(same, not bool(done[i]))   # equal while the episode goes on, not reset when it ends
                self.assertEqual(float(lab[i]), float(traj["succ"][t, i, act[i]]))
                compared, ended = compared + same, ended + (not same)
            env = env2
        self.assertTrue(tree_equal(env, self.out_scaled[0]))
        self.assertGreater(compared, 0)
        self.assertGreater(ended, 0)

    # (4)
    def test_label_on_constructed_states(self):
        base = jax.tree_util.tree_map(lambda x: x[2], self.st0["env"])
        pos, none = jnp.array([30, 30]), lambda m: m.replace(mask=jnp.zeros_like(m.mask))
        base = base.replace(player_position=pos, player_direction=jnp.asarray(4, base.player_direction.dtype), map=base.map.at[25:36, 25:36].set(BlockType.PATH.value),
                            mob_map=jnp.zeros_like(base.mob_map), zombies=none(base.zombies), cows=none(base.cows), skeletons=none(base.skeletons), arrows=none(base.arrows))
        front = (31, 30)   # direction 4 = down = +1 row

        def state(cell=None, table=False, **inv):
            m = base.map if cell is None else base.map.at[front].set(cell.value)
            m = m.at[30, 31].set(BlockType.CRAFTING_TABLE.value) if table else m
            return base.replace(map=m, inventory=base.inventory.replace(**{k: jnp.asarray(v, base.inventory.wood.dtype) for k, v in inv.items()}))

        A, B = Action, BlockType
        cases = [("wood", state(B.TREE), A.DO, 1), ("nothing in front", state(), A.DO, 0),
                 ("stone with pickaxe", state(B.STONE, wood_pickaxe=1), A.DO, 1), ("stone without", state(B.STONE), A.DO, 0),
                 ("stone at the cap: the cell changes", state(B.STONE, wood_pickaxe=1, stone=9), A.DO, 1),
                 ("drink", state(B.WATER).replace(player_drink=jnp.asarray(5, base.player_drink.dtype)), A.DO, 1),
                 ("drink at full count", state(B.WATER), A.DO, 0),
                 ("place stone", state(stone=1), A.PLACE_STONE, 1), ("no stone to place", state(), A.PLACE_STONE, 0),
                 ("pickaxe at table", state(table=True, wood=5), A.MAKE_WOOD_PICKAXE, 1),
                 ("pickaxe without table", state(wood=5), A.MAKE_WOOD_PICKAXE, 0),
                 ("pickaxe without wood", state(table=True), A.MAKE_WOOD_PICKAXE, 0),
                 ("no-op", state(B.TREE), A.NOOP, 0)]
        bits = jax.jit(eo.success_bits)
        for name, s, act, want in cases:
            got = bits(self.key[None], jax.tree_util.tree_map(lambda x: x[None], s))[0, act.value]
            self.assertEqual(float(got), want, name)

    def test_label_ignores_a_cell_outside_the_map(self):
        s = jax.tree_util.tree_map(lambda x: x[2], self.st0["env"])
        s = s.replace(player_position=jnp.array([0, 5]), player_direction=jnp.asarray(3, s.player_direction.dtype))   # front = (-1, 5)
        for cell in ((-1, 5), (0, 5)):   # what a wrapped or a clamped index would read
            other = s.replace(map=s.map.at[cell].set(s.map[cell] + 1))
            self.assertFalse(bool(eo.success_label(s, other)))
        inside = s.replace(player_position=jnp.array([1, 5]))   # front = (0, 5)
        self.assertTrue(bool(eo.success_label(inside, inside.replace(map=s.map.at[0, 5].set(s.map[0, 5] + 1)))))

    # (5)
    def test_adjustment_bound_mask_and_sleep(self):
        succ = jax.random.bernoulli(self.key, 0.5, (64, N_ACT)).astype(jnp.float32)
        adj = np.asarray(eo.adjustment(jnp.linspace(-50.0, 50.0, N_ACT), succ, jnp.ones(64), 3.0))
        self.assertLessEqual(np.abs(adj).max(), 3.0)
        self.assertGreater(np.abs(adj).max(), 2.9)
        up = np.asarray(eo.adjustment(jnp.full(N_ACT, 0.1), succ, jnp.ones(64), 3.0))
        free = [a for a in range(N_ACT) if a not in MASKED]
        self.assertTrue((up[:, MASKED] == 0).all())
        np.testing.assert_allclose(up[:, free], 3.0 * np.tanh(0.4) * (2 * np.asarray(succ)[:, free] - 1), rtol=1e-5)
        self.assertTrue((np.asarray(eo.adjustment(jnp.ones(N_ACT), succ, jnp.zeros(64), 3.0)) == 0).all())
        self.assertEqual(float(self.out_scaled[4]["awake"][0, 1]), 0.0)   # env 1 was put to sleep
        self.assertEqual(float(self.out_scaled[4]["awake"][0, 2]), 1.0)

    def _batch(self, out):
        traj = out[4]
        adv, ret = self.tr._gae(traj, out[5])
        return dict(traj, adv=(adv - adv.mean()) / (adv.std() + 1e-8), ret=ret, carry=traj["carry"][:1])

    def test_scale_gradient_at_zero_and_stored_logp(self):
        loss = jax.jit(jax.value_and_grad(lambda p, mb: self.tr._loss_rec(p, mb), has_aux=True))
        _, g = loss(self.st1["params"], self._batch(self.out_zero))
        g = np.asarray(g["pi"]["succ_scale"])
        self.assertTrue(np.isfinite(g).all())
        self.assertGreater(np.abs(g).max(), 1e-6)
        self.assertTrue((g[MASKED] == 0).all())
        # the loss rebuilds the acting logits from the stored bits: the ratio is 1, so KL and clip share are 0
        mb = self._batch(self.out_scaled)
        (_, aux), _ = loss(self.params, mb)
        self.assertAlmostEqual(float(aux[4]), 0.0, places=5)
        self.assertEqual(float(aux[5]), 0.0)
        (_, aux), _ = loss(self.params, dict(mb, succ=1.0 - mb["succ"]))   # wrong bits must show
        self.assertGreater(float(aux[4]), 1e-3)

    # (6) and the interface of the runner
    def test_train_evaluate_and_record_fields(self):
        self.assertEqual(self.tr.env_steps_total, 2 * N * T)
        self.assertEqual(self.tr.aux_steps_total, 17 * 2 * N * T)
        self.assertIn("oracle", self.tr.name_suffix)
        params, curve, _ = self.tr.train(11)
        self.assertEqual(curve.shape, (2, 9 + 17 + 2 + 17))
        self.assertTrue(np.isfinite(curve).all())
        _, base_curve, _ = self.base.train(11)
        np.testing.assert_allclose(curve[0, 4:6], base_curve[0, 4:6])   # same first rollout, same columns
        f = self.tr.run_fields(params)
        self.assertEqual(f["branch_match"], 1.0)
        self.assertEqual(f["succ_bound"], 3.0)
        self.assertGreater(np.abs(f["succ_scale_final"]).max(), 0.0)
        np.testing.assert_allclose(f["succ_adjust_curve"][-1], f["succ_adjust_final"], rtol=1e-5)
        self.assertEqual((len(f["succ_rate"]), len(f["succ_adjust_curve"])), (17, 2))
        chunks, inner = [], self.tr._eval_chunk
        self.tr._eval_chunk = lambda *a: chunks.append(1) or inner(*a)
        try:
            ev = self.tr.evaluate(params, 12, n_envs=2)
        finally:
            self.tr._eval_chunk = inner
        self.assertEqual(ev["precheck"]["eval_branch_steps"], 17 * 2 * 250 * len(chunks))
        rate = np.array(ev["precheck"]["eval_succ_rate"])
        self.assertTrue(((rate >= 0) & (rate <= 1)).all() and rate.max() > 0)
        # scales at 0: the evaluator gives the result of the plain one
        zero = self.with_scale(params, jnp.zeros(N_ACT))
        ev0, ev1 = self.base.evaluate(zero, 12, n_envs=2), self.tr.evaluate(zero, 12, n_envs=2)
        ev1.pop("precheck")
        self.assertEqual(ev0, ev1)

    def test_parameter_counts_of_the_registered_size(self):
        arm = GRUArm(ln=True, skip=True, tp_coef=1.0)
        for a, want in ((arm, (1_254_358, 879_763)), (eo.OracleSuccessArm(arm), (1_254_375, 879_780))):
            self.assertEqual(a.param_counts(jax.eval_shape(a.init, self.key)), want)
        with self.assertRaises(ValueError):
            eo.OracleSuccessTrainer(MLPArm(16, 1), self.cfg)


if __name__ == "__main__":
    unittest.main()
