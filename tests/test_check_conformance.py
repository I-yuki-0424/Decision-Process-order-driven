"""Block Z seeds outside block Z (scripts/paper/check_conformance.py): only a genuine reproduction rerun is accepted. No network."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import check_conformance as cc  # noqa: E402

RESULTS = f"{cc.T048}/results"
RERUN = f"{RESULTS}/REPRO/repro-x/REPRO__Z1__s192.json"
HEAD = "| " + " | ".join(cc.HEADER) + " |\n|---|---|---|---|---|---|\n"


class ForeignSeeds(unittest.TestCase):
    """Each test works on a small tree: one real block Z file, its real rerun, a conformance table and a manifest."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(cc._foreign.clear)
        os.chdir(tmp.name)
        cc._foreign.clear()
        self.original = json.loads((ROOT / RESULTS / "Z/Z1__s192.json").read_text(encoding="utf-8"))
        rerun = ROOT / RESULTS / "REPRO/repro-f9158af-1227-004747/REPRO__Z1__s192.json"
        self.rerun = json.loads(rerun.read_text(encoding="utf-8"))
        self.put(f"{RESULTS}/Z/Z1__s192.json", self.original)
        self.put(RERUN, self.rerun)
        self.table(f"{RESULTS}/Z/Z1__s*.json")
        self.manifest(f"{RESULTS}/Z/Z1__s192.json")

    def put(self, path, content):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")

    def table(self, *patterns):
        self.put(f"{cc.EVIDENCE}/CONFORMANCE.md", HEAD + "".join(f"| r{i} | `{p}` | final | gate block | pass | |\n" for i, p in enumerate(patterns)))

    def manifest(self, *paths):
        self.put(f"{cc.EVIDENCE}/MANIFEST.csv", "run_id,result_path\n" + "".join(f"r{i},{p}\n" for i, p in enumerate(paths)))

    def assert_reported(self, path, reason):
        found = cc.foreign_z_seeds()
        self.assertEqual(len(found), 1, found)
        self.assertTrue(found[0].startswith(path + " ("), found)
        self.assertIn(reason, found[0])

    def test_genuine_rerun_is_accepted(self):
        self.rerun["per_seed"][0]["reward_pct"] += 1.0
        self.rerun["reward_pct_mean"] += 1.0
        self.put(RERUN, self.rerun)
        self.assertEqual(cc.foreign_z_seeds(), [])

    def test_file_elsewhere_by_name(self):
        path = "docs/experiments/other/results/A__s193.json"
        self.put(path, {})
        self.assert_reported(path, "not a reproduction rerun")

    def test_file_elsewhere_by_content(self):
        path = "output/phase1/other/run.json"
        self.put(path, self.rerun)
        self.assert_reported(path, "not a reproduction rerun")

    def test_other_name_inside_repro(self):
        path = f"{RESULTS}/REPRO/repro-x/Z1__s192.json"
        self.put(path, self.rerun)
        self.assert_reported(path, "not a reproduction rerun")

    def test_changed_setting_or_commit(self):
        for key, value in (("config", {**self.rerun["config"], "lr": 0.5}), ("git_commit", "0" * 40), ("extra", None)):
            with self.subTest(key):
                cc._foreign.clear()
                self.put(RERUN, {**self.rerun, key: value})
                self.assert_reported(RERUN, f"differs from the original in {key}")

    def test_missing_field(self):
        del self.rerun["tuning_budget"]
        self.put(RERUN, self.rerun)
        self.assert_reported(RERUN, "tuning_budget")

    def test_other_seed_in_per_seed(self):
        for key in ("seed", "test_seed"):
            with self.subTest(key):
                cc._foreign.clear()
                changed = copy.deepcopy(self.rerun)
                changed["per_seed"][0][key] += 1
                self.put(RERUN, changed)
                self.assert_reported(RERUN, "seeds in per_seed")

    def test_no_original(self):
        path = f"{RESULTS}/REPRO/repro-x/REPRO__Z1__s193.json"
        self.put(path, self.rerun)
        self.assert_reported(path, "no original")

    def test_covered_by_a_conformance_row(self):
        self.table(f"{RESULTS}/Z/Z1__s*.json", f"{RESULTS}/REPRO/*/REPRO__Z1__s*.json")
        self.assert_reported(RERUN, "covered by")

    def test_covered_by_a_manifest_row(self):
        self.manifest(RERUN)
        self.assert_reported(RERUN, "covered by")


if __name__ == "__main__":
    unittest.main()
