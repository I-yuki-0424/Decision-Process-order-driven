"""One fixture per stored result shape (tests/fixtures/result_schema/, trimmed copies of real files). Standard library only."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import result_schema as rs  # noqa: E402

FIX = os.path.join(HERE, "fixtures", "result_schema")


def stored(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


def load(name):
    return rs.load_result(os.path.join(FIX, name))


class TestResultSchema(unittest.TestCase):
    def test_every_run_shape_has_every_field_and_keeps_stored_values(self):
        for name in ("run_task020.json", "run_task026.json", "run_task041.json", "run_v2.json"):
            with self.subTest(name):
                d, raw = load(name), stored(name)
                self.assertEqual(d["kind"], "run")
                self.assertEqual(set(rs.FIELDS) - set(d), set())
                for k, v in raw.items():   # compared as JSON text: single-seed files store NaN as the SE
                    self.assertEqual(json.dumps(d[k]), json.dumps(v), k)
                    self.assertEqual(json.dumps(d.raw[k]), json.dumps(v), k)

    def test_schema_version(self):
        self.assertEqual([load(n)["schema_version"] for n in ("run_task041.json", "run_v2.json")], [1, 2])

    def test_v2_and_task041_are_complete(self):
        self.assertEqual(rs.validate(load("run_v2.json")), [])
        self.assertEqual(rs.validate(stored("run_v2.json")), [])
        self.assertEqual(rs.validate(load("run_task041.json")), [])
        self.assertEqual(rs.validate(stored("run_task041.json")), ["schema_version"])

    def test_task026_fills_gate_eligible_only(self):
        d = load("run_task026.json")
        self.assertIs(d["gate_eligible"], False)
        self.assertNotIn("gate_eligible", d.raw)
        self.assertEqual(rs.validate(d), [])
        self.assertEqual(rs.validate(stored("run_task026.json")), ["schema_version", "gate_eligible"])

    def test_older_run_keeps_absent_values_none(self):
        d = load("run_task020.json")
        self.assertIs(d["gate_eligible"], True)   # EP-A final
        absent = [k for k in ("evaluator_commit", "provenance", "seed_convention") if k not in d.raw]
        self.assertIn("evaluator_commit", absent)
        self.assertIn("provenance", absent)
        for k in absent:
            self.assertIsNone(d[k], k)
        self.assertEqual(rs.validate(d), [k for k in rs.FIELDS if k in absent])

    def test_gate_eligible_rule(self):
        self.assertIs(rs.gate_eligible("EP-A", "final"), True)
        for protocol, role in (("EP-A", "tune"), ("EP-A", "diag"), ("EP-A-tuning", "final"), ("EP-A-mini", "final"),
                               ("EP-A-P5-contested-reward-coefficient", "final"), ("diag-4M", "final"),
                               ("oracle-upper-bound", "final"), (None, None)):
            self.assertIs(rs.gate_eligible(protocol, role), False, (protocol, role))

    def test_stored_gate_eligible_wins(self):
        self.assertIs(rs.normalise(dict(stored("run_task020.json"), gate_eligible=False))["gate_eligible"], False)

    def test_failure(self):
        d = load("failure.json")
        self.assertEqual((d["kind"], d["schema_version"], d["gate_eligible"]), ("failure", 1, False))
        self.assertIsNone(d["steps_completed"])
        self.assertIsNone(d["per_seed"])
        self.assertEqual(rs.validate(d), [])
        self.assertEqual(rs.validate(stored("failure.json")), [])
        broken = stored("failure.json")
        del broken["steps_completed"], broken["end_reason"], broken["model_id"]
        self.assertEqual(rs.validate(rs.normalise(dict(broken, model_id="m", end_reason="oom"))), ["steps_completed"])
        self.assertIs(rs.normalise(dict(stored("failure.json"), protocol="EP-A", role="final"))["gate_eligible"], False)

    def test_legacy(self):
        d = load("legacy.json")
        self.assertEqual((d["kind"], d["schema_version"], d["gate_eligible"]), ("legacy", 1, False))
        self.assertIsNone(d["per_seed"])
        self.assertEqual(d.raw, stored("legacy.json"))
        self.assertIn("per_seed", rs.validate(d))
        self.assertIn("gate_id", rs.validate(d))
        self.assertEqual(rs.normalise([1]).raw, [1])
        self.assertEqual(rs.normalise([1])["kind"], "legacy")

    def test_lfs_pointer_is_reported_not_raised(self):
        d = load("lfs_pointer.json")
        self.assertEqual(d["kind"], "lfs_pointer")
        self.assertIsNone(d.raw)
        self.assertIsNone(d["gate_eligible"])
        self.assertIsNone(d["schema_version"])
        self.assertEqual(rs.validate(d), list(rs.FIELDS))

    def test_unreadable_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, blob in enumerate((b"{not json", b"\xff\xfe\x00")):
                path = os.path.join(tmp, f"{i}.json")
                with open(path, "wb") as f:
                    f.write(blob)
                with self.assertRaises(ValueError):
                    rs.load_result(path)


if __name__ == "__main__":
    unittest.main()
