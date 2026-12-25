"""Checks of the RQ learner (src/pipeline/epa_rq.py, TASK-047) and its run script on the real environment. Needs craftax. Tiny updates only."""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import aggregate_rq  # noqa: E402
import result_schema  # noqa: E402
import run_epa_mini  # noqa: E402
import run_epa_rq  # noqa: E402
from src.model.epa_policies import GRUArm  # noqa: E402
from src.pipeline import epa_harness as eh  # noqa: E402
from src.pipeline import rq_math as rm  # noqa: E402
from src.pipeline.epa_rq import CURVE_COLS, RQArm, RQConfig, RQTrainer, deployed, reset_params, rq_diag_summary  # noqa: E402

# 5 collections of 4 x 16 steps, windows of 8 + 8 + 2; utd 2 = 128 trained transitions = 4 optimiser steps of 4 x 8 per phase
TINY = RQConfig(total_steps=5 * 64 + 7, num_envs=4, num_steps=16, seq_len=8, burn_in=8, seq_stride=8, nstep=2, batch_seqs=4,
                learn_start=2, utd=2, reset_at=(4,), refresh_every=3, tp_hidden=8)
W = 18
leaves = jax.tree_util.tree_leaves


def all_equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(leaves(a), leaves(b), strict=True))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = RQTrainer(TINY, width=16)
        cls.params = cls.tr.arm.init(jax.random.PRNGKey(1))
        # a head with visible Q differences; the registered init scale 0.01 makes them tiny
        cls.params["pi"]["actor"][-1]["w"] = cls.params["pi"]["actor"][-1]["w"] * 100.0
        cls.target = deployed(cls.tr.arm.init(jax.random.PRNGKey(2)))

    def batch(self, done_at=()):
        k = jax.random.split(jax.random.PRNGKey(3), 4)
        done = jnp.zeros((W, 4), bool)
        for t in done_at:
            done = done.at[t].set(True)
        return dict(obs=jax.random.uniform(k[0], (W, 4, 1345)), act=jax.random.randint(k[1], (W, 4), 0, 17),
                    rew=jax.random.normal(k[2], (W, 4)), done=done, h=jax.random.normal(k[3], (4, 16)))

    def value(self, mb, params=None):
        return self.tr.loss(self.params if params is None else params, self.target, mb)


class TestLoss(Base):
    def test_loss_equals_a_plain_loop(self):
        """Independent recomputation with python loops: own state per network, state cleared after done, double-Q target."""
        mb = self.batch(done_at=(5, 11))
        q = {}
        for name, p in (("online", self.params), ("target", self.target)):
            h, out = mb["h"], []
            for t in range(W):
                x, h, _ = self.tr.arm.q_step(p, h, mb["obs"][t])
                h = jnp.zeros_like(h) if t in (5, 11) else h
                out.append(np.asarray(x))
            q[name] = out
        errs = []
        for t in range(8, 16):
            for i in range(4):
                y, g, ended = 0.0, 1.0, False
                for j in range(2):
                    if not ended:
                        y += g * float(mb["rew"][t + j, i])
                        ended = t + j in (5, 11)
                    g *= TINY.gamma
                if not ended:
                    y += g * q["target"][t + 2][i][int(np.argmax(q["online"][t + 2][i]))]
                errs.append(0.5 * (q["online"][t][i][int(mb["act"][t, i])] - y) ** 2)
        _, (q_loss, _, n) = self.value(mb)
        self.assertAlmostEqual(float(q_loss), float(np.mean(errs)), places=4)
        self.assertEqual(int(n), 32)

    def test_burn_in_has_no_loss_and_no_gradient(self):
        mb = self.batch()
        base = self.value(mb)[0]
        self.assertEqual(float(base), float(self.value(dict(mb, rew=mb["rew"].at[:8].add(50.0)))[0]))
        self.assertNotEqual(float(base), float(self.value(dict(mb, rew=mb["rew"].at[8].add(50.0)))[0]))
        self.assertNotEqual(float(base), float(self.value(dict(mb, rew=mb["rew"].at[16].add(50.0)))[0]))   # tail reward: in a target
        self.assertEqual(float(base), float(self.value(dict(mb, rew=mb["rew"].at[17].add(50.0)))[0]))      # last step: only its value
        g = jax.grad(lambda o, h: self.value(dict(mb, obs=o, h=h))[0], argnums=(0, 1))(mb["obs"], mb["h"])
        self.assertTrue((np.asarray(g[0][:8]) == 0).all())
        self.assertTrue((np.asarray(g[1]) == 0).all())
        self.assertGreater(float(jnp.abs(g[0][8:16]).sum()), 0.0)

    def test_parameter_gradient_is_that_of_the_trained_steps(self):
        """Replacing the burnt-in online state by the same numbers as a constant leaves the parameter gradient unchanged."""
        mb = self.batch()
        no_burn = RQTrainer(TINY._replace(burn_in=0), width=16)
        h_on, _, _ = self.tr.unroll(self.params, mb["h"], mb, 0, 8)
        cut = {**{k: v[8:] for k, v in mb.items() if k != "h"}, "h": h_on}
        # same target network state in both: use a target equal to the online network
        tgt = deployed(self.params)
        g1 = jax.grad(lambda p: self.tr.loss(p, tgt, mb)[0])(self.params)
        g2 = jax.grad(lambda p: no_burn.loss(p, tgt, cut)[0])(self.params)
        for x, y in zip(leaves(g1), leaves(g2), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-5, rtol=1e-4)

    def test_no_gradient_into_the_target_network(self):
        g = jax.grad(lambda t: self.tr.loss(self.params, t, self.batch())[0])(self.target)
        self.assertTrue(all((np.asarray(x) == 0).all() for x in leaves(g)))

    def test_carry_cleared_after_done(self):
        """Nothing before a done reaches the steps after it, in burn-in and in the trained part."""
        for d, start in ((3, 0), (10, 0)):
            mb = self.batch(done_at=(d,))
            other = dict(mb, obs=mb["obs"].at[:d + 1].set(0.3), h=mb["h"] + 1.0)
            q1, q2 = (np.asarray(self.tr.unroll(self.params, x["h"], x, start, W)[1]) for x in (mb, other))
            np.testing.assert_array_equal(q1[d + 1:], q2[d + 1:])
            self.assertFalse(np.array_equal(q1[d], q2[d]))
            q3 = self.tr.unroll(self.params, jnp.zeros((4, 16)), mb, d + 1, W)[1]
            np.testing.assert_allclose(q1[d + 1:], q3, atol=1e-6)
        mb = self.batch()   # control: without a done the past does matter
        q1 = self.tr.unroll(self.params, mb["h"], mb, 0, W)[1]
        q2 = self.tr.unroll(self.params, mb["h"] + 1.0, mb, 0, W)[1]
        self.assertFalse(np.array_equal(q1[5], q2[5]))

    def test_q_is_causal(self):
        mb = self.batch()
        q1 = self.tr.unroll(self.params, mb["h"], mb, 0, W)[1]
        q2 = self.tr.unroll(self.params, mb["h"], dict(mb, obs=mb["obs"].at[9:].set(0.0)), 0, W)[1]
        np.testing.assert_array_equal(q1[:9], q2[:9])

    def test_auxiliary_uses_the_trained_steps_only(self):
        mb = self.batch()
        aux = lambda m: float(self.value(m)[1][1])
        self.assertEqual(aux(mb), aux(dict(mb, obs=mb["obs"].at[17].set(0.0), rew=mb["rew"].at[:8].set(9.0).at[16:].set(9.0))))
        self.assertNotEqual(aux(mb), aux(dict(mb, obs=mb["obs"].at[16].set(0.0))))   # next observation of the last trained step


class TestParametersAndOptimiser(Base):
    def test_registered_counts(self):
        for tp, total in ((1.0, 1_121_237), (0.0, 879_763)):
            tr = RQTrainer(RQConfig(tp_coef=tp))
            self.assertEqual((tr.params_total, tr.params_deployed, tr.params_target_copy), (total, 879_763, 879_763))
        self.assertEqual((tr.env_steps_total, tr.n_updates, tr.window), (999_424, 244, 53))
        self.assertEqual([RQTrainer(RQConfig(utd=u)).opt_steps_per_phase for u in (8, 32, 128)], [16, 64, 256])
        self.assertEqual(RQArm(RQConfig()).name, "gru256+ln+skip+rq_u128+reset+tp1")
        self.assertEqual(RQArm(RQConfig(utd=32, reset_at=(), tp_coef=0.0)).name, "gru256+ln+skip+rq_u32")

    def test_forward_is_the_gru_arm(self):
        key, obs, h = jax.random.PRNGKey(5), jax.random.uniform(jax.random.PRNGKey(6), (3, 1345)), jnp.ones((3, 16))
        gru = GRUArm(16, ln=True, skip=True, tp_coef=1.0, tp_hidden=8)
        logits, _, h2 = gru.step(gru.init(key), h, obs)
        p = self.tr.arm.init(key)
        self.assertNotIn("critic", p["pi"])
        self.assertNotIn("critic", p["pi"]["ln"])
        q, h2q, _ = self.tr.arm.q_step(p, h, obs)
        np.testing.assert_array_equal(q, logits)
        np.testing.assert_array_equal(h2q, h2)

    def test_first_step_decay_and_ema(self):
        """Zero gradient: Adam moves nothing, so weight matrices shrink by lr x 0.1 and everything else stays; then the EMA."""
        s = self.tr.new_learner(self.params)
        z = jax.tree_util.tree_map(jnp.zeros_like, self.params)
        new = self.tr.apply_gradients(s, z, 0.5)
        for old, p in zip(leaves(self.params), leaves(new["params"]), strict=True):
            np.testing.assert_allclose(p, old * 0.95 if old.ndim == 2 else old, rtol=1e-6)
        w, wt = self.params["pi"]["embed"]["w"], new["target"]["pi"]["embed"]["w"]
        np.testing.assert_allclose(wt, w * (0.995 + 0.005 * 0.95), rtol=1e-6)

    def test_reset_changes_the_registered_parts_only(self):
        cur, fresh = self.params, self.tr.arm.init(jax.random.PRNGKey(9))
        s = {**self.tr.new_learner(cur), "target": self.target, "n_opt": jnp.asarray(7), "n_trained": jnp.asarray(224)}
        s = self.tr.apply_gradients(s, jax.tree_util.tree_map(jnp.ones_like, cur), 0.0)   # moments not zero
        self.assertGreater(sum(float(jnp.abs(x).sum()) for x in leaves(s["opt"])), 0.0)
        r = self.tr.reset(s, jax.random.PRNGKey(9))
        p, c, f = r["params"]["pi"], cur["pi"], fresh["pi"]
        for k in ("actor", "tp"):
            self.assertTrue(all_equal(p[k], f[k]))
        self.assertTrue(all_equal(p["ln"]["actor"], f["ln"]["actor"]))
        half = lambda a, b: jax.tree_util.tree_map(lambda x, y: 0.5 * x + 0.5 * y, a, b)
        for k in ("embed", "gru"):
            self.assertTrue(all_equal(p[k], half(c[k], f[k])))
        for k in ("in", "gru_in"):
            self.assertTrue(all_equal(p["ln"][k], half(c["ln"][k], f["ln"][k])))
        self.assertTrue(all_equal(r["target"], deployed(r["params"])))
        self.assertTrue(all((np.asarray(x) == 0).all() for x in leaves(r["opt"])))
        self.assertEqual((int(r["n_opt"]), int(r["n_trained"])), (7, 224))
        self.assertTrue(all_equal(reset_params(cur, fresh, 1.0)["pi"]["gru"], c["gru"]))


class TestRealRun(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lines = []
        cls.out, cls.curve, _ = cls.tr.train(0, log_every=2, log_fn=cls.lines.append)

    def test_steps_counted(self):
        tr = self.tr
        self.assertEqual((tr.n_updates, tr.env_steps_total, tr.env_steps_measured), (5, 320, 320))
        self.assertEqual((tr.optimizer_steps, tr.trained_transitions), (4 * 4, 4 * 128))   # phases 2, 3, 4, 5
        self.assertEqual(tr.trained_per_env_step, 512 / 320)

    def test_curve(self):
        c = self.curve
        self.assertEqual(c.shape, (5, len(CURVE_COLS)))
        self.assertTrue(np.isnan(c[0, 1]) and np.isfinite(c[1:, [0, 1, 3, 8, 9]]).all())
        np.testing.assert_allclose(c[:2, CURVE_COLS.index("entropy")], np.log(17), rtol=1e-5)   # uniform collections
        self.assertEqual(len(eh.curve_summary(c)), 5)
        self.assertIsNone(rq_diag_summary(c)["q_loss"][0])
        self.assertEqual(len(self.lines), 3)

    def test_training_changed_the_parameters_and_is_repeatable(self):
        self.assertTrue(all(np.isfinite(x).all() for x in leaves(self.out)))
        again, _, _ = self.tr.train(0)
        self.assertTrue(all_equal(self.out, again))
        other, _, _ = self.tr.train(1)
        self.assertFalse(all_equal(self.out, other))

    def test_buffer_holds_the_real_stream(self):
        """Replays the collection with separate env calls: stored observations decode exactly, stored states are the acting states."""
        tr, cfg = self.tr, TINY
        _, actor, buf = tr.init(jax.random.PRNGKey(4))
        start, act_states = actor, []
        for c in (1, 2, 3):
            buf, actor, _, bad = tr.collect(self.params, buf, actor, c, 0.05, False, jax.random.PRNGKey(c))
            self.assertEqual(int(bad), 0)
            act_states.append(actor["h"])
        obs, env_st, h, step = start["obs"], start["env"], start["h"], jax.jit(eh.env_step)
        back = rm.unpack_obs(buf["obs"], buf["table"])
        for t in range(3 * cfg.num_steps):
            if t % cfg.num_steps == 0:
                keys = jax.random.split(jax.random.PRNGKey(1 + t // cfg.num_steps), cfg.num_steps)
            np.testing.assert_array_equal(back[t], obs)
            if t % cfg.seq_stride == 0:
                np.testing.assert_allclose(buf["h"][t // cfg.seq_stride], h, atol=1e-5)
            _, h, _ = tr.arm.q_step(self.params, h, obs)
            a = buf["act"][t].astype(jnp.int32)
            obs, env_st, r, d = step(jax.random.split(jax.random.split(keys[t % cfg.num_steps])[1], cfg.num_envs), env_st, a)
            np.testing.assert_array_equal(buf["done"][t], d)
            np.testing.assert_allclose(buf["rew"][t], r, atol=1e-6)
            h = tr.arm.advance(h, obs, a, d)
        np.testing.assert_allclose(act_states[-1], h, atol=1e-5)
        self.assertEqual(set(buf), {"obs", "act", "rew", "done", "table", "h"})   # no simulator state, no achievements

        # refresh with the same parameters reproduces the acting states; with others it replaces them, and a done clears them
        want = np.asarray(buf["h"])
        buf = {**buf, "h": jnp.full_like(buf["h"], 9.0)}
        buf, live = tr.refresh(self.params, buf, 3)
        np.testing.assert_allclose(buf["h"][:6], want[:6], atol=1e-5)
        np.testing.assert_allclose(live, h, atol=1e-5)
        self.assertTrue((np.asarray(buf["h"][6:]) == 9.0).all())   # not collected yet
        buf, _ = tr.refresh(self.params, {**buf, "done": buf["done"].at[7].set(True)}, 3)
        self.assertTrue((np.asarray(buf["h"][1]) == 0.0).all())

        # windows: aligned, inside the filled stream, and exactly the stored steps
        mb = tr.sample(buf, 48, jax.random.PRNGKey(0))
        self.assertEqual(mb["obs"].shape, (W, 4, 1345))
        for i in range(4):
            hits = [(s, e) for s in (0, 8, 16, 24) for e in range(4) if np.array_equal(mb["obs"][:, i], back[s:s + W, e])
                    and np.array_equal(mb["act"][:, i], buf["act"][s:s + W, e]) and np.array_equal(mb["h"][i], buf["h"][s // 8, e])]
            self.assertTrue(hits)

    def test_real_observations_with_episode_ends_pack_exactly(self):
        """600 random steps in 16 real envs: long enough for deaths, inventory changes and darkness."""
        def body(s, k):
            obs, st = s
            k1, k2 = jax.random.split(k)
            nobs, st, _, d = eh.env_step(jax.random.split(k2, 16), st, jax.random.randint(k1, (16,), 0, 17))
            return (nobs, st), (obs, d)

        _, (obs, done) = jax.jit(lambda k: jax.lax.scan(body, eh.env_reset(jax.random.split(k, 16)), jax.random.split(k, 600)))(
            jax.random.PRNGKey(11))
        self.assertGreater(int(done.sum()), 0)
        parts, table, bad = rm.pack_obs(obs, rm.new_table())
        self.assertEqual(int(bad), 0)
        np.testing.assert_array_equal(rm.unpack_obs(parts, table), obs)
        self.assertGreater(int((~jnp.isnan(table)).sum()), 5)

    def test_evaluation_uses_the_final_temperature(self):
        obs, h = jax.random.uniform(jax.random.PRNGKey(6), (3, 1345)), jnp.ones((3, 16))
        q, h2, _ = self.tr.arm.q_step(self.params, h, obs)
        logits, _, carry = self.tr.arm.step(self.params, h, obs)
        np.testing.assert_allclose(logits, q / 0.01, rtol=1e-6)
        np.testing.assert_array_equal(carry, h2)

        seen = []
        class Spy(RQArm):   # the shared evaluator must call exactly this rule
            def step(self, params, h, obs):
                seen.append(self.temp_final)
                return super().step(params, h, obs)

        eh.evaluate_first_episodes(Spy(TINY, 16), self.params, jax.random.PRNGKey(0), n_envs=2, chunk=2, max_steps=2)
        self.assertEqual(set(seen), {0.01})

    def test_evaluate_reports_the_shared_fields(self):
        out = self.tr.evaluate(self.out, 0, n_envs=4)
        self.assertEqual((out["eval_episodes"], len(out["achievement_rates_pct"])), (4, 22))
        self.assertTrue(np.isfinite([out["reward_pct"], out["score_pct"]]).all())


class TestConfig(unittest.TestCase):
    def test_bad_settings_are_refused(self):
        for bad in (dict(value_transform="h"), dict(utd=3, batch_seqs=5), dict(seq_stride=5), dict(learn_start=1), dict(reset_at=(1,))):
            with self.assertRaises(ValueError, msg=str(bad)):
                RQTrainer(TINY._replace(**bad), width=16)


class TestRunScript(unittest.TestCase):
    """scripts/run_epa_rq.py end to end with the tiny settings above (Q5: U=8, no resets, auxiliary), 4 evaluation envs."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = os.path.join(cls.tmp.name, "Q5__s7590.json")
        with mock.patch.object(run_epa_rq, "BASE", TINY), mock.patch.object(run_epa_rq, "WIDTH", 16):
            run_epa_rq.main(["--config", "Q5", "--steps", str(TINY.total_steps), "--seeds", "7590", "--role", "diag",
                             "--protocol", "diag-rq-smoke", "--eval-envs", "4", "--out", cls.out])
        cls.rec = result_schema.load_result(cls.out)

    def test_result_file_is_schema_complete(self):
        d, r = self.rec, self.rec["per_seed"][0]
        self.assertEqual(result_schema.validate(d), [])
        self.assertEqual((d["arm"], d["arm_key"], d["gate_id"], d["gate_eligible"], d["seed_convention"]),
                         ("gru16+ln+skip+rq_u8+tp1", "rq_gru", None, False, "mlflow_v11"))
        self.assertEqual((d["env_steps_total"], d["optimizer_steps"], d["update_to_data_ratio"]),
                         (320, 4 * 16, d["trained_transitions"] / 320))
        self.assertGreater(d["params_target_copy"], 0)
        self.assertLessEqual(len(r["learning_curve_return"]), 50)
        self.assertTrue(np.isfinite([r["reward_pct"], r["score_pct"], r["random_reward_pct"], r["random_score_pct"]]).all())

    def test_every_parameter_has_an_official_name(self):
        try:
            import mlflow_ingest
        except ImportError:
            self.skipTest("yaml not installed")
        sch = mlflow_ingest.Schema()
        sch.params({**self.rec["config"], **self.rec["arm_kwargs"], "reset_at": [1]}, "phase1")
        self.assertEqual(dict(sch.unknown), {})

    def test_configs_are_the_readme_table_and_are_registered_names(self):
        self.assertEqual(run_epa_rq.CONFIGS, aggregate_rq.CONFIGS)
        with open("docs/experiments/MODEL_REGISTRY.yaml", encoding="utf-8") as f:
            registry = f.read()
        for name, spec in aggregate_rq.CONFIGS.items():
            cfg = run_epa_rq.config_of(name, 1_000_000)
            label = aggregate_rq.label(*spec)
            self.assertEqual(RQArm(cfg).name, label)
            self.assertIn(f'arms: ["{label}"]', registry)

    def test_gate_id_is_refused_outside_final_ep_a(self):
        common = ["--seeds", "7590", "--gate-id", "G1.2", "--out", os.path.join(self.tmp.name, "x.json")]
        for script, first in ((run_epa_rq, ["--config", "Q1"]), (run_epa_mini, ["--arm", "ppo_gru"])):
            for extra in (["--role", "tune", "--protocol", "EP-A"], ["--role", "diag", "--protocol", "EP-A"]):
                argv = first + common + extra
                with mock.patch.object(sys, "argv", ["x"] + argv), self.assertRaisesRegex(SystemExit, "--gate-id"):
                    script.main() if script is run_epa_mini else script.main(argv)
            argv = first + ["--seeds", "1", "--gate-id", "G1.2", "--role", "final", "--protocol", "EP-A-tuning", "--out", "x.json"]
            with mock.patch.object(sys, "argv", ["x"] + argv), self.assertRaisesRegex(SystemExit, "--gate-id"):
                script.main() if script is run_epa_mini else script.main(argv)


if __name__ == "__main__":
    unittest.main()
