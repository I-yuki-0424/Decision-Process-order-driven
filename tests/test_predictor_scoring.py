"""E1 event rule and scorer (src/pipeline/predictor_scoring.py)."""
import glob
import json
import sys
import unittest

sys.path.insert(0, ".")
import numpy as np  # noqa: E402

from src.pipeline import predictor_scoring as ps  # noqa: E402
from src.pipeline.epa_translog import MAPD, NB, NCELL, NINV, OBS_DIM, TILE  # noqa: E402

C, A = ps.CLASSES.index, ps.ACTIONS.index


def obs_row(front, inv=(), intr=(5, 5, 5, 5), direction=2, asleep=0, mob=None):
    x = np.zeros(OBS_DIM, np.float32)
    g = x[:MAPD].reshape(NCELL, TILE)
    g[:, C("grass")] = 1
    cell = ps.FRONT[direction]
    g[cell, :NB] = 0
    g[cell, front] = 1
    if mob is not None:
        g[cell, NB + mob] = 1
    for k, v in dict(inv).items():
        x[MAPD + ps.INV.index(k)] = v / 10
    x[MAPD + NINV:MAPD + NINV + 4] = np.array(intr) / 10
    x[-6 + direction] = 1
    x[-1] = asleep
    return x


# (action, observation before, observation after, reward, done, event or None, success or None = not scored)
CASES = [
    ("do", obs_row(C("tree")), obs_row(C("grass"), dict(wood=1)), 1.0, 0, "collect_wood", True),
    ("do", obs_row(C("stone")), obs_row(C("stone")), 0.0, 0, "collect_stone", False),
    ("do", obs_row(C("stone"), dict(stone=9, wood_pickaxe=1)), obs_row(C("path"), dict(stone=9, wood_pickaxe=1)), 0.0, 0, "collect_stone", True),
    ("do", obs_row(C("water")), obs_row(C("water"), intr=(5, 5, 6, 5)), 1.0, 0, "drink_water", True),
    ("do", obs_row(C("water"), intr=(5, 5, 9, 5)), obs_row(C("water"), intr=(5, 5, 9, 5)), 0.0, 0, "drink_water", None),
    ("do", obs_row(C("ripe_plant"), intr=(5, 9, 5, 5)), obs_row(C("plant"), intr=(5, 9, 5, 5)), 1.0, 0, "eat_ripe_plant", True),
    ("do", obs_row(C("grass")), obs_row(C("grass"), dict(sapling=1)), 1.0, 0, None, None),
    ("place_stone", obs_row(C("water"), dict(stone=2)), obs_row(C("stone"), dict(stone=1)), 0.0, 0, "place_stone", True),
    ("place_stone", obs_row(C("stone"), dict(stone=2)), obs_row(C("stone"), dict(stone=2)), 0.0, 0, "place_stone", False),
    ("place_table", obs_row(C("grass"), dict(wood=5), mob=1), obs_row(C("grass"), dict(wood=5), mob=1), 0.0, 0, "place_table", False),
    ("place_plant", obs_row(C("grass"), dict(sapling=1)), obs_row(C("plant")), 1.0, 0, "place_plant", True),
    ("make_wood_pickaxe", obs_row(C("table"), dict(wood=1)), obs_row(C("table"), dict(wood_pickaxe=1)), 1.0, 0, "make_wood_pickaxe", True),
    ("make_wood_pickaxe", obs_row(C("grass"), dict(wood=1)), obs_row(C("grass"), dict(wood=1)), -0.1, 0, "make_wood_pickaxe", False),
    ("make_iron_sword", obs_row(C("grass")), obs_row(C("grass")), 0.0, 0, "make_iron_sword", False),
    ("do", obs_row(C("tree"), asleep=1), obs_row(C("tree"), asleep=1), 0.0, 0, "collect_wood", None),
    ("do", obs_row(C("tree")), obs_row(C("grass")), -0.1, 1, "collect_wood", None),
    ("left", obs_row(C("tree")), obs_row(C("water"), direction=0), 0.0, 0, None, None),
]


def truth(cases=CASES):
    act, o, o2, r, d = (list(x) for x in list(zip(*cases))[:5])
    return ps.truth_from_obs(np.stack(o), np.array([A(a) for a in act]), np.array(r, np.float32), np.array(d, bool), np.stack(o2))


def perfect(t):
    return t["rew"], t["inv1"], t["intr1"], t["front1"]


def no_change(t):
    return np.zeros(len(t["act"])), t["inv0"], t["intr0"], t["front0"]


def part(t, i):
    return {k: v[i] for k, v in t.items()}


class TestPredictorScoring(unittest.TestCase):
    def test_event_rule(self):
        t = truth()
        ev = ps.candidates(t)
        self.assertEqual([ps.EVENT_NAMES[e] if e >= 0 else None for e in ev], [c[5] for c in CASES])
        ok = ps.succeeded(t, ev, t["inv1"], t["intr1"], t["front1"])
        for i, c in enumerate(CASES):
            if c[6] is not None:
                self.assertEqual(bool(ok[i]), c[6], c[0])
        s = ps.score_block(t, *perfect(t))
        self.assertEqual(int(s["ev_n"].sum()), sum(c[6] is not None for c in CASES))
        self.assertEqual([int(s[k].sum()) for k in ("ev_out_ended", "ev_out_asleep", "ev_out_cap")], [1, 1, 1])
        self.assertEqual(t["front1"][-1], C("water"))     # after a turn: the cell faced in the next observation

    def test_true_next_values_are_perfect(self):
        t = truth()
        f = ps.finalise(ps.score_block(t, *perfect(t)))
        self.assertEqual((f["success_accuracy"], f["reward_mse_ratio"], f["inv_intr_exact"], f["front_accuracy"]), (1.0, 0.0, 1.0, 1.0))
        self.assertEqual((f["success_recall"], f["success_precision"], f["failure_recall"], f["balanced_accuracy"]), (1.0,) * 4)
        self.assertTrue(f["flags"]["sufficient"] and f["flags"]["accuracy_0998_reached"])

    def test_no_change_fails_validity(self):
        base = truth()
        # 1000 failed attempts per case: "nothing changes" then passes the accuracy line, and only the added condition catches it
        i = np.concatenate([np.arange(len(CASES)), np.full(1000, 1)])
        t = part(base, i)
        r, inv, intr, front = no_change(t)
        f = ps.finalise(ps.score_block(t, t["rew"], inv, intr, front))
        self.assertGreaterEqual(f["success_accuracy"], 0.95)
        self.assertEqual((f["success_recall"], f["failure_recall"]), (0.0, 1.0))
        self.assertEqual(f["success_accuracy"], f["pooled"]["always_fails"])
        self.assertTrue(f["flags"]["owner_line_met"])
        self.assertFalse(f["flags"]["validity_condition_met"] or f["flags"]["sufficient"])
        self.assertEqual(ps.finalise(ps.score_block(t, r, inv, intr, front))["reward_mse_ratio"], 1.0)

    def test_pooling_equals_scoring_together(self):
        t = part(truth(), np.arange(400) % len(CASES))
        rng = np.random.default_rng(0)   # arbitrary wrong predictions, only to compare the two ways of summing
        pred = (rng.normal(size=400), t["inv1"] + (rng.random((400, 12)) < 0.05), t["intr1"], np.where(rng.random(400) < 0.3, 2, t["front1"]))
        whole = ps.finalise(ps.score_block(t, *pred))
        a, b = (ps.score_block(part(t, s), *(p[s] for p in pred)) for s in (slice(0, 150), slice(150, 400)))
        two = ps.finalise(ps.pool([a, b]))
        self.assertLess(whole["success_accuracy"], 1.0)
        self.assertEqual(json.dumps(whole["per_type"]), json.dumps(two["per_type"]))
        for k, v in whole.items():
            if isinstance(v, (int, float)):
                self.assertAlmostEqual(v, two[k], places=12, msg=k)

    def test_deltas_and_input_checks(self):
        t = truth()
        a = ps.score_block(t, *perfect(t))
        b = ps.score_block(t, t["rew"], t["inv1"] - t["inv0"], t["intr1"] - t["intr0"], t["front1"], deltas=True)
        self.assertEqual(json.dumps(ps.finalise(a)), json.dumps(ps.finalise(b)))
        with self.assertRaises(ValueError):   # count / 10 instead of counts
            ps.score_block(t, t["rew"], t["inv1"] / 10, t["intr1"], t["front1"])

    def test_decision_uses_the_mean_of_the_seeds(self):
        f = lambda acc, rec: dict(success_accuracy=acc, reward_mse_ratio=0.1, inv_intr_exact=0.9, success_recall=rec)
        d = ps.decide([f(0.94, 1.0), f(0.97, 0.8)])
        self.assertTrue(d["owner_line_met"])
        self.assertFalse(d["validity_condition_met"] or d["sufficient"])
        self.assertFalse(ps.decide([f(float("nan"), 1.0)])["owner_line_met"])

    def test_summary_and_record(self):
        s = ps.score_block(truth(), *perfect(truth()))
        self.assertEqual((ps.N_UPDATES - ps.HEADLINE_FROM) * ps.STEPS_PER_UPDATE, 299_008)
        with self.assertRaises(ValueError):
            ps.summarise({u: s for u in range(200)})
        summary = ps.summarise({u: s for u in range(20, ps.N_UPDATES)})
        self.assertIsNone(summary["curve"][0]["score"])
        self.assertEqual(summary["curve"][1]["score"]["success_accuracy"], 1.0)
        try:
            from src.pipeline.epa_harness import run_provenance
        except ImportError:
            self.skipTest("jax / craftax not installed")
        from scripts.result_schema import validate
        policy = dict(protocol="diag-translog", arm_key="ppo_gru", arm_kwargs={}, config={}, env_steps_total=10, params_total=100,
                      params_deployed=60, per_seed=[dict(seed=7400, reward_pct=s["steps"], score_pct=s["steps"])],
                      translog=dict(manifest_sha256="ab", manifest=dict(git_commit="cd")))
        rec = json.loads(json.dumps(ps.predictor_record("X1", policy, summary, dict(params=7), run_provenance(), tree=True)))
        self.assertEqual(validate(rec), [])
        self.assertEqual((rec["arm"], rec["role"], rec["protocol"], rec["gate_eligible"], rec["gate_id"]),
                         ("gru256+ln+skip+tp1+predab_X1_diag", "diag", "diag-predictor-ab", False, None))
        self.assertEqual((rec["params_total"], rec["params_deployed"], rec["predictor"]["tree_values"]), (107, 60, 7))
        self.assertEqual((rec["reward_pct_is"], rec["log_sha256"]), ("logging policy, not the predictor", "ab"))

    def test_log_reader_gives_the_same_truth(self):
        paths = glob.glob("/root/dpod/out/t046/translog/s7400")
        if not paths:
            self.skipTest("the E1 log is only on the PC")
        from src.pipeline.epa_translog import TransLog
        log = TransLog(paths[0])
        a = ps.truth_from_log(log, [200, 243])
        chunks = list(log.iter_chunks(updates=[200, 243], rows=3000))
        c = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
        b = ps.truth_from_obs(c["obs"], c["act"], c["rew"], c["done"], c["nobs"])
        self.assertEqual(set(a), set(b))
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)


if __name__ == "__main__":
    unittest.main()
