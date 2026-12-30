"""Small deterministic checks for each evaluation adapter."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from camera import ate_mm
from planning import summarize
from retargeting import score

HERE = Path(__file__).resolve().parent


class Metrics(unittest.TestCase):
    def test_monocular_scale_rotation_translation(self):
        rng = np.random.default_rng(45)
        a = rng.normal(size=(50, 3))
        b = 2 * a[:, [2, 0, 1]] + [2., -3., 4.]
        self.assertLess(ate_mm(a, b), 1e-8)
        b[3] += .01
        self.assertGreater(ate_mm(a, b), 1)
        with self.assertRaises(ValueError):
            ate_mm(a, b[1:])

    def test_height_failure_and_root_translation(self):
        d = {k: np.zeros((3, 12, 3)) for k in ("human30", "reference30", "execution30",
                                               "reference50", "execution50")}
        d.update(root_execution=np.ones((3, 3)) * .1, root_reference=np.zeros((3, 3)),
                 root_angle_error=np.zeros(3), max_penetration=np.array([.01, .011, 0]))
        d["execution50"] += .1
        self.assertEqual(score(d)["track_mm"], 0.)
        self.assertAlmostEqual(score(d)["penetration_percent"], 100/3)
        self.assertTrue(score(d)["complete"])
        d["execution50"][0, 4, 2] += .16
        self.assertFalse(score(d)["complete"])
        self.assertGreater(score(d)["track_mm"], 0.)

    def test_planner_deadline_and_pairing(self):
        rows = [dict(request=str(i), search=s, timing=t, plan_ms=200, full_ms=201,
                     validated=str(i)) for i in (0, 1) for s in ("VAMP", "Ours")
                for t in ("TOPPRA", "Direct")]
        self.assertEqual([r[2:5] for r in summarize(rows)], [(2, 1, 0)] * 4)
        with self.assertRaises(ValueError):
            list(summarize(rows[1:]))

    def test_track_export(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "seq.npz"
            dest = Path(folder) / "seq.txt"
            np.savez(file, boxes=np.tile([4, 6, 34, 80, .98], (12, 1)),
                     features=np.tile([1., 0.], (12, 1)), offsets=np.arange(13))
            for name in ("box_online", "box_offline", "appearance_online", "appearance_offline"):
                subprocess.run([sys.executable, str(HERE / "tracking.py"), name, file, dest],
                               check=True, capture_output=True)
                rows = np.loadtxt(dest, delimiter=",", ndmin=2)
                self.assertEqual(rows.shape, (12, 10))
                np.testing.assert_array_equal(rows[:, 0], np.arange(1, 13))
                np.testing.assert_allclose(rows[0, 2:6], [5, 7, 30, 74])


if __name__ == "__main__":
    unittest.main()
