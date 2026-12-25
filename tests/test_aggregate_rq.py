"""scripts/aggregate_rq.py on fixtures built here in a temporary directory (nothing is written into results/)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import aggregate_rq as agg  # noqa: E402
from result_schema import FIELDS  # noqa: E402


def record(stage, arm, seed, reward, score):
    protocol, role, gate = agg.LABELS[stage]
    if arm == "C0":
        name, key, config = agg.CONTROL_ARM, agg.CONTROL_KEY, dict(epochs=4)
    else:
        name, key, config = agg.label(*agg.CONFIGS[arm]), agg.RQ_KEY, dict(utd=agg.CONFIGS[arm][0])
    d = dict.fromkeys(FIELDS, "x")
    d.update(schema_version=2, gate_id=gate, protocol=protocol, role=role, arm=name, arm_key=key, config=config, arm_kwargs={},
             env_steps_total=999424, seeds=[seed], params_total=1, params_deployed=1, gate_eligible=role == "final",
             provenance=dict(git_dirty=False, device="Tesla T4", packages=dict(craftax="1.7.0"), code_sha256="control" if arm == "C0" else "rqcode"),
             per_seed=[dict(seed=seed, test_seed=seed + agg.TEST_OFFSET[stage], reward_pct=reward, score_pct=score, eval_episodes=256,
                            achievement_rates_pct=[reward] * 22, wall_seconds=2.0, train_seconds=1.0)])
    return d


class AggregateRQ(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def path(self, stage, arm, seed):
        return os.path.join(self.dir, "results", stage, f"{arm}__s{seed}.json")

    def build(self, stage, scores):
        """scores: {arm: (rewards per seed or one value, score)}; C0 is added."""
        os.makedirs(os.path.join(self.dir, "results", stage), exist_ok=True)
        for arm, (reward, score) in dict({"C0": (48.0, 15.0)}, **scores).items():
            rewards = reward if isinstance(reward, list) else [reward] * len(agg.SEEDS[stage])
            for s, r in zip(agg.SEEDS[stage], rewards):
                with open(self.path(stage, arm, s), "w") as h:
                    json.dump(record(stage, arm, s, r, score), h)

    def edit(self, stage, arm, seed, change):
        with open(self.path(stage, arm, seed)) as h:
            d = json.load(h)
        change(d)
        with open(self.path(stage, arm, seed), "w") as h:
            json.dump(d, h)

    def run_main(self, stage, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = agg.main(["--stage", stage, "--dir", self.dir, *extra])
        return rc, out.getvalue()

    def expect(self, stage, word, *extra):
        rc, text = self.run_main(stage, *extra)
        self.assertEqual(rc, 0, text)
        self.assertIn(f"**Verdict: {word}**", text)
        return text

    def refused(self, stage, reason, *extra):
        rc, text = self.run_main(stage, *extra)
        self.assertEqual(rc, 1, text)
        self.assertIn("**Verdict: refused**", text)
        self.assertIn(reason, text)
        for word in ("CONTINUE", "NO-GO", "Verdict: GO", "G1.2 PASS", "G1.2 FAIL"):
            self.assertNotIn(word, text)

    def s1(self, **change):
        scores = {a: (40.0, 10.0) for a in agg.CONFIGS}
        scores.update(change)
        self.build("S1", scores)

    def test_s1_continue_at_the_line_and_names_the_best(self):
        self.s1(Q2=(54.0, 17.0), Q3=(53.0, 30.0))
        self.assertIn("Best configuration: Q2 ", self.expect("S1", "CONTINUE"))

    def test_s1_no_go_below_reward_line(self):
        self.s1(Q2=(53.999999, 17.0))
        self.expect("S1", "NO-GO")

    def test_s1_no_go_on_score_line_without_second_best(self):
        self.s1(Q2=(60.0, 16.77), Q3=(55.0, 20.0))
        self.assertIn("Best configuration: Q2 ", self.expect("S1", "NO-GO"))

    def test_s1_tie_break(self):
        self.s1(Q1=(55.0, 18.0), Q5=(55.0, 18.0), Q6=(55.0, 18.0))
        self.assertIn("Best configuration: Q5 ", self.expect("S1", "CONTINUE"))

    def test_s1_dropped(self):
        self.build("S1", {a: (55.0, 18.0) for a in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")})
        self.assertIn("Dropped by amendment: Q7, Q8.", self.expect("S1", "CONTINUE", "--dropped", "Q7,Q8"))
        self.refused("S1", "Q7__s7500: missing")
        self.refused("S1", "only from the end", "--dropped", "Q7")

    def test_s2_both_sides(self):
        for rewards, score, word in (([55.0, 58.0, 56.0, 57.0], 16.78, "GO"), ([56.4] * 4, 30.0, "NO-GO"), ([60.0] * 4, 16.77, "NO-GO")):
            self.build("S2", {"Q2": (rewards, score)})
            self.expect("S2", word)

    def test_final_uses_two_se(self):
        rewards = [55.0, 57.0] * 5   # mean 56, SE 1/3: mean - 2 SE = 55.33
        self.build("FINAL", {"Q1": (rewards, 18.0)})
        self.expect("FINAL", "G1.2 FAIL")
        self.build("FINAL", {"Q1": ([r + 0.5 for r in rewards], 18.0)})
        self.expect("FINAL", "G1.2 PASS")
        self.build("FINAL", {"Q1": ([r + 0.5 for r in rewards], 16.77)})
        self.expect("FINAL", "G1.2 FAIL")

    def test_missing_seed(self):
        for stage, arm in (("S1", "Q4"), ("S2", "C0"), ("FINAL", "Q1")):
            self.build(stage, {a: (60.0, 20.0) for a in (agg.CONFIGS if stage == "S1" else ["Q1"])})
            seed = agg.SEEDS[stage][-1]
            os.remove(self.path(stage, arm, seed))
            self.refused(stage, f"{arm}__s{seed}: missing")

    def test_mixed_lane_and_other_rules(self):
        cases = (
            ("device is not Tesla T4", lambda d: d["provenance"].update(device="NVIDIA GeForce RTX 3060 Ti")),
            ("craftax versions differ", lambda d: d["provenance"]["packages"].update(craftax="1.4.0")),
            ("code_sha256 differs between the RQ files", lambda d: d["provenance"].update(code_sha256="other")),
            ("tree was dirty", lambda d: d["provenance"].update(git_dirty=True)),
            ("env_steps_total is not", lambda d: d.update(env_steps_total=1000000)),
            ("eval_episodes is not", lambda d: d["per_seed"][0].update(eval_episodes=128)),
            ("protocol is not", lambda d: d.update(protocol="EP-A")),
            ("role is not", lambda d: d.update(role="diag")),
            ("gate_id is not", lambda d: d.update(gate_id="G1.2")),
            ("test seed is not", lambda d: d["per_seed"][0].update(test_seed=1)),
            ("do not fit Q1", lambda d: d["config"].update(utd=8)),
        )
        for reason, change in cases:
            with self.subTest(reason):
                self.build("S2", {"Q1": (60.0, 20.0)})
                self.edit("S2", "Q1", 7511, change)
                self.refused("S2", reason)

    def test_check_compares_the_committed_tables(self):
        self.build("S2", {"Q1": (60.0, 20.0)})
        text = self.expect("S2", "GO")
        self.assertEqual(self.run_main("S2", "--check")[0], 1)
        with open(os.path.join(self.dir, "TABLES_S2.md"), "w", encoding="utf-8") as h:
            h.write(text)
        self.assertEqual(self.run_main("S2", "--check")[0], 0)


if __name__ == "__main__":
    unittest.main()
