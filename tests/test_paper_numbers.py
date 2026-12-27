"""Number generation and number check of the interim paper (scripts/paper/). Standard library only; no TeX, no matplotlib."""
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import build_numbers as bn  # noqa: E402
import check_numbers as cn  # noqa: E402

BLOCK_J = "docs/experiments/2026-10-22_sample_efficiency/results/finalJ"
FACTS = {"protocol": "EP-A", "seeds": "172-181", "n": 10, "statistic": bn.SPREAD, "evidence": bn.GATE}
SEL = {"sources": f"{BLOCK_J}/G4TP1__s*.json", "arm": "gru256+ln+skip+tp1", "seeds": "172-181"}
LP = {"sources": f"{BLOCK_J}/G_lp1__s*.json", "arm": "gru256+ln+skip+tp1+lp1k3", "seeds": "172-181"}
HEAD = "| id | result files | role | evidence level | verdict | failing item or note |\n|---|---|---|---|---|---|\n"


class PaperCase(unittest.TestCase):
    """Each test works on a small tree: block J, the guidance, and a paper with the one section 03_gates."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paper = self.root / bn.PAPER
        shutil.copytree(ROOT / BLOCK_J, self.root / BLOCK_J)
        for f in (bn.GUIDANCE, bn.ADAPTER):
            (self.root / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, self.root / f)
        for d in ("numbers", "sections", "evidence"):
            (self.paper / d).mkdir(parents=True)
        shutil.copy(ROOT / bn.PAPER / "numbers" / "allow.json", self.paper / "numbers")
        self.arms({"J": ["dpReward", "dpScore"], "L": ["dpDiff"], "R": ["dpDevReproX", "dpOther"]})
        self.spec = {"selections": {"J": dict(SEL)}, "macros": [
            {"name": "dpReward", "select": "J", "statistic": "mean_se", "field": "reward_pct", "format": ".2f"},
            {"name": "dpScore", "select": "J", "statistic": "mean_se", "field": "score_pct", "format": ".2f"}],
            "tables": [{"name": "Main", "caption": "Block J.", "facts": dict(FACTS), "rows": [{"label": "GRU-TP", "select": "J"}],
                        "columns": [{"head": "Reward", "statistic": "mean", "field": "reward_pct", "format": ".2f"}]}]}
        self.section("Reward \\dpReward{} and score \\dpScore{}.\n\\input{generated/tables/Main}\n")
        self.conformance(f"| J | `{BLOCK_J}/*.json` | final | gate block | pass | |\n")
        self.generate()

    def section(self, text):
        (self.paper / "sections" / "03_gates.tex").write_text(text, encoding="utf-8")

    def conformance(self, rows):
        (self.paper / "evidence" / "CONFORMANCE.md").write_text("# Conformance\n\n" + HEAD + rows, encoding="utf-8")

    def arms(self, bound):
        self.bound = bound

    def write_spec(self):
        known = {n: p for n, p in self.bound.items() if n in self.spec["selections"]}
        (self.paper / "numbers" / "arms.json").write_text(json.dumps(known), encoding="utf-8")
        (self.paper / "numbers" / "03_gates.json").write_text(json.dumps(self.spec), encoding="utf-8")

    def generate(self):
        self.write_spec()
        built = bn.Builder(self.root).build()
        bn.write(built, self.paper / "generated")
        return built

    def value(self, **spec):
        self.spec["macros"] = [{"name": "dpX", **spec}]
        self.spec["tables"] = []
        self.write_spec()
        return bn.Builder(self.root).macro("dpX").text

    def assertFails(self, pattern):
        errors, conf = cn.check(self.root)
        self.assertRegex("\n".join(errors + conf), pattern)

    def edit_result(self, seed, change):
        path = self.root / BLOCK_J / f"G4TP1__s{seed}.json"
        d = json.loads(path.read_text(encoding="utf-8"))
        change(d)
        path.write_text(json.dumps(d), encoding="utf-8")


class TestBuild(PaperCase):
    def test_block_j_reproduces_the_reported_values(self):
        tex = self.generate()["numbers.tex"]
        self.assertIn(r"{\dpReward}{49.33 $\pm$ 0.35}", tex)
        self.assertIn(r"{\dpScore}{19.01 $\pm$ 0.46}", tex)

    def test_statistics(self):
        self.assertEqual(self.value(select="J", statistic="n"), "10")
        self.assertEqual(self.value(select="J", statistic="seeds"), "172--181")
        self.assertEqual(self.value(select="J", statistic="params"), "1,254,358")
        self.assertEqual(self.value(select="J", statistic="value", field="config.lr", format="g"), "0.001")
        rows = [json.loads(p.read_text())["per_seed"][0] for p in sorted((self.root / BLOCK_J).glob("G4TP1__s*.json"))]
        eat_plant = sum(r["achievement_rates_pct"][11] for r in rows) / 10
        self.assertEqual(self.value(select="J", statistic="rate", achievement="eat_plant", format=".3f"), f"{eat_plant:.3f}")
        self.assertEqual(self.value(select="J", statistic="wall_time", divide=60, format=".2f"),
                         f"{sum(r['wall_seconds'] for r in rows) / 600:.2f}")
        self.assertEqual(self.value(ref="MFRL_best", attr="reward_pct"), "55.49")
        self.assertEqual(self.value(gate="G1.0", pattern=r"reward_pct at least ([0-9.]+[0-9])"), "42.7")

    def test_paired_difference_and_negative_sign(self):
        self.spec["selections"]["LP"] = dict(LP)
        gain = dict(statistic="diff_paired_mean", field="reward_pct", format=".2f")
        self.assertEqual(self.value(select="LP", select_b="J", **gain), "0.28")
        self.assertEqual(self.value(select="J", select_b="LP", **gain), r"\ensuremath{-}0.28")
        self.assertEqual(self.value(select="LP", select_b="J", **{**gain, "statistic": "diff_paired_se"}), "0.60")

    def test_derived_from_unrounded_values(self):
        self.spec["macros"] = [
            {"name": "dpA", "ref": "MFRL_best", "attr": "params"},
            {"name": "dpB", "select": "J", "statistic": "params"},
            {"name": "dpC", "derive": {"op": "div", "args": ["dpA", "dpB"]}, "format": ".1f"}]
        self.write_spec()
        self.assertEqual(bn.Builder(self.root).macro("dpC").text, f"{55.6e6 / 1254358:.1f}")

    def test_mixed_configurations_are_refused(self):
        # G_lp1 and G_rs0_lp1 carry the same arm name but another reward coefficient
        self.spec["selections"]["J"] = {**LP, "sources": [f"{BLOCK_J}/G_lp1__s*.json", f"{BLOCK_J}/G_rs0_lp1__s*.json"]}
        self.write_spec()
        with self.assertRaisesRegex(bn.SpecError, "differs from"):
            bn.Builder(self.root).build()

    def test_output_is_byte_identical_and_lists_sources(self):
        one, two = self.generate(), bn.Builder(self.root).build()
        self.assertEqual(one, two)
        files = json.loads(one["sources.json"])["03_gates"]["macros"]["dpReward"]["files"]
        self.assertEqual(files, [f"{BLOCK_J}/G4TP1__s{s}.json" for s in range(172, 182)])

    def test_sources_outside_the_plain_copies_are_refused(self):
        self.spec["selections"]["J"]["sources"] = "output/phase1/*.json"
        self.write_spec()
        self.assertFails("not under docs/experiments/")

    def test_lfs_pointer_and_invalid_file_are_refused(self):
        path = self.root / BLOCK_J / "G4TP1__s172.json"
        keep = path.read_bytes()
        path.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
        self.assertFails("LFS pointer")
        path.write_bytes(keep)
        self.edit_result(172, lambda d: d.pop("tuning_budget"))
        self.assertFails("schema fields missing: tuning_budget")


class TestCheck(PaperCase):
    def test_clean_paper_passes(self):
        self.assertEqual(cn.check(self.root), ([], []))

    def test_typed_numbers(self):
        for text in ("reward 49.33", "$.35$", "49{,}33", "12\\%", "1,254,358 parameters", "lr 1e-3", "\\texttt{49.33}", "x\n\n0.5 cm"):
            with self.subTest(text):
                self.section(text)
                self.assertFails(r"03_gates.tex:\d+: typed number")

    def test_exempt_numbers(self):
        self.section("\\includegraphics[width=0.95\\textwidth]{}\\vspace{2.5cm} \\texttt{2502.01591} \\texttt{jax==0.4.30} "
                     "\\texttt{v0.4} G1.2 \\ref{sec:1.2} 10 runs % 49.33 in a comment\n".replace("\\includegraphics", "\\rule"))
        self.assertEqual(cn.check(self.root), ([], []))

    def test_typed_number_in_a_spec_label(self):
        self.spec["tables"][0]["caption"] = "Reward 49.33."
        self.generate()
        self.assertFails("numbers/03_gates.json:1: typed number '49.33'")

    def test_allow_needs_a_reason_and_must_be_narrow(self):
        self.section("discount 0.97")
        path = self.paper / "numbers" / "allow.json"
        entry = {"text": "discount 0.97", "file": "sections/03_gates.tex"}
        path.write_text(json.dumps([{**entry, "reason": "quoted from X"}]))
        self.assertEqual(cn.check(self.root), ([], []))
        path.write_text(json.dumps([entry]))
        self.assertFails("no reason")
        path.write_text(json.dumps([{"regex": r"\d+\.\d+", "reason": "all"}]))
        self.assertFails("would exempt any plain number")

    def test_typed_counts(self):
        for text in ("61 percent", "forty-nine points", "Ten fresh\ntraining seeds", "$10$ seeds", "3~points", "one hundred seeds"):
            with self.subTest(text):
                self.section(f"about {text} here")
                self.assertFails(r"03_gates.tex:1: typed count")
        self.section("\\dpReward{} points, 10 runs, seeds 172--181, the two arms on these seeds")
        self.assertEqual(cn.check(self.root), ([], []))

    def test_allowed_count_is_the_whole_phrase_in_its_file(self):
        entry = {"text": "two seeds", "file": "sections/03_gates.tex", "reason": "design"}
        (self.paper / "numbers" / "allow.json").write_text(json.dumps([entry]))
        self.section("on two\nseeds")
        self.assertEqual(cn.check(self.root), ([], []))
        self.section("on forty-two seeds")
        self.assertFails("typed count 'forty-two seeds'")

    def test_macro_must_take_the_arm_of_its_name(self):
        self.spec["selections"]["L"] = dict(LP)
        self.spec["macros"].append({"name": "dpLReward", "select": "L", "statistic": "mean", "field": "reward_pct", "format": ".2f"})
        self.generate()
        self.conformance(f"| J | `{BLOCK_J}/*.json` | final | gate block | pass | |\n")
        self.assertEqual(cn.check(self.root), ([], []))
        self.spec["macros"][-1]["select"] = "J"
        self.generate()
        self.assertFails("dpLReward takes J, but its name gives L")
        self.spec["macros"][-1] = {**self.spec["macros"][0], "name": "dpFree"}
        self.generate()
        self.assertFails("dpFree takes J, but its name gives no selection")
        self.spec["macros"].pop()
        self.spec["macros"][0]["select"] = "L"
        self.generate()
        self.assertFails("dpReward takes L, but its name gives J")

    def test_selection_must_name_its_arm(self):
        del self.spec["selections"]["J"]["arm"]
        self.generate()
        self.assertFails("selection J: no `arm`")

    def test_undefined_macro_table_and_figure(self):
        self.section("\\dpMissing{} \\input{generated/tables/Nope} \\includegraphics{figures/Nope.pdf} \\dpReward is")
        self.assertFails(r"undefined macro \\dpMissing")
        self.assertFails("unknown generated/tables/Nope")
        self.assertFails("figure Nope is not declared")
        self.assertFails(r"write \\dpReward\{\} before a space")

    def test_stale_files(self):
        path = self.paper / "generated" / "numbers.tex"
        path.write_text(path.read_text().replace("49.33", "55.50"))
        self.assertFails("generated/numbers.tex is stale")
        self.generate()
        (self.paper / "generated" / "tables" / "Old.tex").write_text("x")
        self.assertFails("Old.tex is no longer produced")

    def test_changed_result_file_makes_generated_stale(self):
        self.edit_result(175, lambda d: d["per_seed"][0].update(reward_pct=60.0))
        self.assertFails("generated/numbers.tex is stale")

    def test_incomplete_seed_block(self):
        (self.root / BLOCK_J / "G4TP1__s177.json").unlink()
        self.assertFails("incomplete seed block, missing seeds 177")

    def test_silently_dropped_seed(self):
        self.spec["selections"]["J"]["seeds"] = "172-180"
        self.write_spec()
        self.assertFails("files hold seeds 181")

    def test_source_without_pass_verdict(self):
        self.conformance(f"| J | `{BLOCK_J}/G4TP1__s17*.json`, `{BLOCK_J}/G_lp1__s*.json` | final | gate block | pass | |\n")
        self.assertFails("G4TP1__s180.json has no `pass` row")
        self.conformance(f"| J | `{BLOCK_J}/*.json` | final | gate block | fail | dirty tree |\n")
        self.assertFails("G4TP1__s172.json has a `fail` row")

    def test_failing_comparison_blocks_the_combination_only(self):
        ok = f"| J | `{BLOCK_J}/G4TP1__s*.json` | final | gate block | pass | |\n| L | `{BLOCK_J}/G_lp1__s*.json` | final | gate block | pass | |\n"
        cmp_row = f"| cmp-x | `{BLOCK_J}/G4TP1__s*.json`, `{BLOCK_J}/G_lp1__s*.json` | final | gate block | %s | |\n"
        self.spec["selections"]["L"] = dict(LP)
        self.conformance(ok + cmp_row % "fail")
        self.generate()
        self.assertEqual(cn.check(self.root), ([], []))
        self.spec["macros"].append({"name": "dpDiff", "select": "L", "select_b": "J", "statistic": "diff_paired_mean",
                                    "field": "reward_pct", "format": ".2f"})
        self.generate()
        self.assertFails("dpDiff combines files of the failing row cmp-x")
        self.conformance(ok + cmp_row % "pass")
        self.assertEqual(cn.check(self.root), ([], []))

    def test_source_exemption_is_for_reproductions_only(self):
        path = self.paper / "numbers" / "allow.json"
        path.write_text(json.dumps([{"source": f"{BLOCK_J}/*.json", "reason": "x"}]), encoding="utf-8")
        self.assertFails("only for the reruns under results/REPRO/")
        repro = self.root / "docs/experiments/x/results/REPRO"
        repro.mkdir(parents=True)
        shutil.copy(self.root / BLOCK_J / "G4TP1__s172.json", repro / "REPRO__s172.json")
        self.spec["selections"]["R"] = {"sources": "docs/experiments/x/results/REPRO/*.json", "arm": SEL["arm"], "seeds": "172"}
        macro = {"name": "dpDevReproX", "select": "R", "statistic": "mean", "field": "reward_pct", "format": ".2f"}
        self.spec["macros"].append(macro)
        self.generate()
        path.write_text("[]", encoding="utf-8")
        self.assertFails("REPRO__s172.json has no `pass` row")
        path.write_text(json.dumps([{"source": "docs/experiments/x/results/REPRO/*.json", "reason": "x"}]), encoding="utf-8")
        self.assertEqual(cn.check(self.root), ([], []))
        macro["name"] = "dpOther"
        self.generate()
        self.assertFails("REPRO__s172.json has no `pass` row")

    def test_at_position(self):
        self.assertEqual(self.value(select="J", statistic="at_position", position=2, field="reward_pct", format=".2f"),
                         self.value(select="J", statistic="at_seed", seed=173, field="reward_pct", format=".2f"))
        self.assertEqual(self.value(select="J", statistic="at_position", position=11, field="reward_pct", format=".2f"), "--")

    def test_missing_conformance_file(self):
        (self.paper / "evidence" / "CONFORMANCE.md").unlink()
        errors, conf = cn.check(self.root)
        self.assertEqual(errors, [])
        self.assertRegex(conf[0], "CONFORMANCE.md does not exist.*make draft")

    def test_table_facts(self):
        for change, pattern in (({"evidence": None}, "no evidence level"), ({"protocol": None}, "missing caption facts: protocol"),
                                ({"n": 9}, "facts.n says"), ({"evidence": bn.TUNING}, "does not fit"),
                                ({"evidence": "strong"}, "is not one of")):
            with self.subTest(change):
                self.spec["tables"][0]["facts"] = {**FACTS, **change}
                self.write_spec()
                self.assertFails(pattern)


class TestCommittedPaper(unittest.TestCase):
    def test_swapped_gate_arm_is_refused(self):
        specs = bn.Builder().specs
        self.assertEqual(cn.arm_problems(specs, ROOT / bn.PAPER), [])
        next(m for m in specs["03_gates"]["macros"] if m["name"] == "dpGatesZTwoRewardMean")["select"] = "GatesZThree"
        table = next(t for t in specs["03_gates"]["tables"] if t["name"] == "GatesZDiff")
        table["rows"][2]["select"] = "GatesZTwo"
        problems = "\n".join(cn.arm_problems(specs, ROOT / bn.PAPER))
        self.assertIn("dpGatesZTwoRewardMean takes GatesZThree, but its name gives GatesZTwo", problems)
        self.assertIn("GatesZDiff: label Z3 stands on GatesZTwo", problems)

    def test_committed_paper_is_consistent(self):
        errors, _ = cn.check()   # conformance is the business of `make`; it may legitimately be pending
        self.assertEqual(errors, [])

    def test_sections_are_all_included(self):
        paper = ROOT / bn.PAPER
        included = re.findall(r"\\input\{sections/(\w+)\}", (paper / "main.tex").read_text(encoding="utf-8"))
        self.assertEqual(included, sorted(p.stem for p in (paper / "sections").glob("*.tex")))
        for name in included:
            self.assertTrue((paper / "numbers" / f"{name}.json").is_file(), name)


if __name__ == "__main__":
    unittest.main()
