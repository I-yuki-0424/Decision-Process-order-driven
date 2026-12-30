"""The probes of epa_commit_diag.py change nothing in the training (needs craftax; run in the dpod-cpu-venv container).

  python -m unittest tests.test_epa_commit_diag

The probes were written for the threshold rule before Amendment 2, so both trainers run with level gain 0, which is that rule.
"""
import unittest

import numpy as np

from tests import test_epa_commit as base

if base.HAVE:
    import jax
    from src.model.epa_policies import GRUArm
    from src.pipeline.epa_commit_check import CommitCheckTrainer
    from src.pipeline.epa_commit_diag import PROBES, CommitDiagTrainer


@unittest.skipUnless(base.HAVE, "craftax/jax not importable")
class TestProbes(unittest.TestCase):
    def test_training_is_unchanged(self):
        def make(cls):
            tr = cls(GRUArm(**base.ARM), base.config(), 2, "learned", coin_updates=2, coin_share=0.25)
            tr.level_gain = 0.0
            return tr

        tr = make(CommitDiagTrainer)
        p0, c0, _ = make(CommitCheckTrainer).train(3)
        p1, c1, _ = tr.train(3)
        jax.tree_util.tree_map(np.testing.assert_array_equal, p0, p1)
        old, cols, grid = tr.split_curve(c1)
        np.testing.assert_array_equal(c0, old)

        np.testing.assert_allclose(cols["a_check"], 0.0, atol=1e-6)            # A is the acting theta
        np.testing.assert_array_equal(cols["thr_A"][1:], old[:-1, 12])
        self.assertEqual(cols["accept_mismatch"].sum(), 0)
        dec = cols["decisions"]
        np.testing.assert_array_equal(dec, np.round(old[:, 10] * tr.steps_per_update))
        np.testing.assert_array_equal(cols["below_O"], np.round(np.float32(tr.accept_p) * dec))   # O: the share is p up to rounding
        self.assertEqual(len(set(np.stack([cols["thr_" + x] for x in PROBES])[:, -1])), len(PROBES))
        self.assertTrue((np.diff(grid[1:], axis=1) >= 0).all())


if __name__ == "__main__":
    unittest.main()
