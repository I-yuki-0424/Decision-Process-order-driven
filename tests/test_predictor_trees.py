"""E1 tree arms (src/pipeline/predictor_trees.py): causal features and prequential fit ranges. The fit tests need xgboost."""
import importlib.util
import sys
import unittest

sys.path.insert(0, ".")
import numpy as np  # noqa: E402

from src.pipeline import predictor_scoring as ps  # noqa: E402
from src.pipeline import predictor_trees as pt  # noqa: E402
from src.pipeline.epa_translog import NB, NCELL, NINT, NINV, NM  # noqa: E402

T, N = 40, 3
HAS_XGB = importlib.util.find_spec("xgboost") is not None


class Log:
    """In-memory stand-in for a TransLog: rollouts of 8 steps over N envs, T steps in total."""
    num_steps, num_envs, n_updates = 8, N, T // 8

    def __init__(self, data):
        lead = (self.n_updates, self.num_steps, N)
        self.arr = {k: v.reshape(lead + v.shape[1:]) for k, v in data.items()}


def data(seed=0, dones=((15, 0), (22, 1))):
    rng = np.random.default_rng(seed)
    n = T * N
    tail = np.zeros((n, 6), np.float32)
    tail[np.arange(n), rng.integers(0, 4, n)] = 1
    tail[:, 4] = rng.random(n)
    done = np.zeros(n, bool)
    for t, e in dones:
        done[t * N + e] = True
    return dict(obs_block=rng.integers(0, NB, (n, NCELL)).astype(np.uint8),
                obs_mob=np.packbits(rng.random((n, NCELL * NM)) < 0.05, axis=-1),
                obs_inv=rng.integers(0, 3, (n, NINV)).astype(np.uint8), obs_intr=rng.integers(4, 7, (n, NINT)).astype(np.uint8),
                obs_tail=tail, nobs_block=rng.integers(0, NB, (n, NCELL)).astype(np.uint8),
                nobs_mob=np.packbits(rng.random((n, NCELL * NM)) < 0.05, axis=-1),
                nobs_inv=rng.integers(0, 3, (n, NINV)).astype(np.uint8), nobs_intr=rng.integers(4, 7, (n, NINT)).astype(np.uint8),
                nobs_tail=tail.copy(), act=rng.integers(0, pt.N_ACT, n).astype(np.uint8), rew=rng.random(n).astype(np.float32),
                done=done)


def matrices(d):
    log = Log(d)
    truth = ps.truth_from_log(log, range(log.n_updates))
    return pt.build_matrices(log, truth, ("X0", "X1"), chunk=2), truth


def dense(m, rows):
    """Values with "not stored" kept apart from a stored 0."""
    m = m[rows]
    out = np.full(m.shape, -1, np.int16)
    out[np.repeat(np.arange(m.shape[0]), np.diff(m.indptr)), m.indices] = m.data
    return out


class Features(unittest.TestCase):
    def test_step_t_does_not_depend_on_later_steps(self):
        d = data()
        x, _ = matrices(d)
        for t in (0, 9, 15, 16, 30):
            e = {k: v.copy() for k, v in d.items()}
            other = data(seed=1, dones=((t, 2), (t + 3, 0)))
            for k in e:                                        # nobs / rew / done of step t are already "later"
                cut = t * N if k.startswith(("nobs", "rew", "done")) else (t + 1) * N
                e[k][cut:] = other[k][cut:]
            y, _ = matrices(e)
            for arm in ("X0", "X1"):
                np.testing.assert_array_equal(dense(x[arm], slice(0, (t + 1) * N)), dense(y[arm], slice(0, (t + 1) * N)),
                                              err_msg=f"{arm} t={t}")

    def test_latches_start_empty_accumulate_and_clear_at_episode_end(self):
        n_env = 2
        inv0 = np.zeros((5 * n_env, NINV), int)
        inv1 = inv0.copy()
        intr = np.full((5 * n_env, NINT), 5)
        intr1 = intr.copy()
        act = np.zeros(5 * n_env, int)
        done = np.zeros(5 * n_env, bool)
        inv1[0 * n_env, 2] = 1                                 # env 0, step 0: coal +1 after action 5
        act[0 * n_env] = 5
        intr1[1 * n_env, 1] = 4                                # env 0, step 1: food -1 (no inventory change)
        done[2 * n_env] = True                                 # env 0, step 2 ends the episode
        inv1[2 * n_env, 0] = 7                                 # its "next observation" is the next episode's: not latched
        out = pt.latch_features(inv0, intr, inv1, intr1, act, done, n_env).reshape(5, n_env, pt.NLATCH)
        coal_inc, food_dec, after_do = 2, pt.NSLOT + NINV + 1, 2 * pt.NSLOT + 5
        self.assertEqual(out[0].sum(), 0)
        self.assertEqual(sorted(np.flatnonzero(out[1, 0])), [coal_inc, after_do])
        self.assertEqual(sorted(np.flatnonzero(out[2, 0])), [coal_inc, food_dec, after_do])
        self.assertEqual(out[3:, 0].sum(), 0)                  # cleared at the episode end
        self.assertEqual(out[:, 1].sum(), 0)                   # the other env is not touched

    def test_latch_carries_over_the_rollout_boundary(self):
        d = data(dones=())
        x, _ = matrices(d)
        self.assertGreater(x["X1"][8 * N:9 * N, -pt.NLATCH:].sum(), 0)   # first step of rollout 1

    def test_columns_and_front_cell(self):
        d = data()
        x, _ = matrices(d)
        self.assertEqual(x["X0"].shape, (T * N, 1362))
        self.assertEqual(x["X1"].shape, (T * N, len(pt.feature_names())))
        full = dense(x["X1"], slice(None))
        np.testing.assert_array_equal(full[:, :pt.NBASE], dense(x["X0"], slice(None)))
        binary = pt.binary_columns()
        self.assertFalse((full[:, binary] == 0).any())         # zeros of 0/1 columns are not stored
        self.assertFalse((full[:, ~binary] == -1).any())       # zeros of the others are
        for i in (0, 7, 100):
            cell = ps.FRONT[d["obs_tail"][i, :4].argmax()]
            front = np.flatnonzero(full[i, pt.NBASE:pt.NBASE + NB] == 1)
            self.assertEqual(front.tolist(), [d["obs_block"][i, cell]])
            counts = full[i, pt.NBASE + NB + NM:pt.NBASE + 2 * NB + NM]
            np.testing.assert_array_equal(counts, np.bincount(d["obs_block"][i], minlength=NB))


class Plan(unittest.TestCase):
    def test_fit_range_never_overlaps_scored_range(self):
        for at in (pt.REFIT_AT, (50_000, 100_000, 200_000, 400_000, 700_000, 800_000, 900_000)):
            steps = pt.plan(at)
            self.assertEqual(steps[0][0], 12)
            self.assertEqual(steps[-1][1], ps.N_UPDATES)
            for (r, hi), nxt in zip(steps, steps[1:] + [(ps.N_UPDATES, None)]):
                self.assertLess(r, hi)                         # fit [0, r), scored [r, hi)
                self.assertEqual(hi, nxt[0])                   # every rollout from the first point on is scored once
            points = {r for r, _ in steps}
            self.assertTrue({ps.rollout_of(c) for c in ps.CURVE_AT} <= points)
        for bad in ((), (100_000, 50_000), (50_000, 999_424)):
            with self.assertRaises(ValueError):
                pt.plan(bad)


@unittest.skipUnless(HAS_XGB, "xgboost is installed on the PC only")
class Fit(unittest.TestCase):
    PARAMS = dict(max_depth=3, eta=0.3, max_bin=256, seed=0)

    def setUp(self):
        d = data()
        d["nobs_inv"] = d["obs_inv"].copy()
        d["nobs_inv"][:, 0] += (d["act"] < 8).astype(np.uint8)  # wood +1 is a function of the action
        self.x, self.truth = matrices(d)
        self.y = pt.targets(self.truth)

    def fit(self, y, rows):
        return pt.fit(self.x["X1"][:rows], {k: (v[:rows], w[:rows]) for k, (v, w) in y.items()}, 30, self.PARAMS, 1)

    def test_learns_a_rule_and_later_targets_do_not_matter(self):
        rows = 3 * 8 * N
        models = self.fit(self.y, rows)
        p = pt.predict(models, self.x["X1"][:rows], 1)
        live = ~self.truth["done"][:rows]
        np.testing.assert_array_equal(p["inv"][live, 0], (self.truth["inv1"] - self.truth["inv0"])[:rows][live, 0])
        rng = np.random.default_rng(3)
        changed = {}
        for k, (v, w) in self.y.items():
            v = v.copy()
            v[rows:] = v[rng.integers(0, len(v), len(v) - rows)]
            changed[k] = (v, w)
        q = pt.predict(self.fit(changed, rows), self.x["X1"], 1)
        p = pt.predict(models, self.x["X1"], 1)
        for k in p:
            np.testing.assert_array_equal(p[k], q[k], err_msg=k)

    def test_score_and_size(self):
        models = self.fit(self.y, 2 * 8 * N)
        scored = pt.score_rollouts(models, self.x["X1"], self.truth, 2, Log.n_updates, 8 * N, 1)
        self.assertEqual(sorted(scored), [2, 3, 4])
        self.assertEqual(ps.pool(scored.values())["steps"], 3 * 8 * N)
        size = pt.tree_size(models)
        self.assertEqual(size["tree_values"], 2 * size["splits"] + size["leaves"])
        self.assertEqual(size["leaves"], size["splits"] + size["trees"])   # binary trees
        self.assertIn("inv_wood", pt.importance(models, pt.feature_names()))


if __name__ == "__main__":
    unittest.main()
