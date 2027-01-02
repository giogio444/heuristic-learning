"""Tests for prediction-only diagnostics; no external imagery or truth."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from camera_quality import diagnose


def sequence(n=40):
    t = np.linspace(0, 1, n)
    c = np.column_stack((t, .03 * np.sin(t * 2 * np.pi), .01 * np.sin(t * np.pi)))
    return c, np.repeat(np.eye(3)[None], n, axis=0), np.full(n, 20)


class QualityTests(unittest.TestCase):
    def test_normal_gauge_invariance(self):
        c, r, s = sequence()
        base = diagnose(c, r, s, 30)
        q = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        for factor in (1e-120, 1., 1e120):
            result = diagnose((c @ q.T + 3) * factor, q @ r, s, 30)
            self.assertTrue(all(e["count"] == 0 for e in result["events"].values()))
            np.testing.assert_allclose([f["translation_step_ratio"] for f in result["frames"][1:]],
                                       [f["translation_step_ratio"] for f in base["frames"][1:]])
        c[10:15] = c[10]
        s[:] = 1
        self.assertEqual(diagnose(c, r, s, 30)["supported_frame_fraction"], 1.)

    def test_zero_ranges_keep_last_frame(self):
        c, r, s = sequence(10)
        s[[0, 1, 4, 8, 9]] = 0
        c[8] += 100
        result = diagnose(c, r, s)
        self.assertEqual([f["frame"] for f in result["frames"]], list(range(10)))
        self.assertEqual(result["events"]["zero_support"]["intervals"],
                         [{"start": 0, "end": 1, "length": 2}, {"start": 4, "end": 4, "length": 1}, {"start": 8, "end": 9, "length": 2}])
        self.assertEqual(result["events"]["jump_touching_unsupported_frame"]["count"], 2)

    def test_invalid_and_stationary(self):
        c, r, s = sequence(8)
        c[:] = 0
        self.assertIsNone(diagnose(c, r, s)["normalized_step"])
        c[4] = np.nan; r[5] = 2 * np.eye(3); s[2] = -1
        report = diagnose(c, r, s)
        self.assertEqual(report["invalid_frame_count"], 3)
        self.assertEqual(len(report["frames"]), 8)
        json.dumps(report, allow_nan=False)
        report = diagnose(c, r, s, 1)
        self.assertEqual(report["supported_frames"], 0)
        self.assertEqual(report["reference_supported_moving_edges"], 0)

    def test_runaway_and_motion_warnings(self):
        c, r, s = sequence(20)
        c *= 1e-100
        c[-1] = [1e100, 0, 0]
        r[-1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        report = diagnose(c, r, s)
        self.assertEqual(report["events"]["translation_jump"]["count"], 1)
        self.assertEqual(report["events"]["rotation_jump"]["count"], 1)
        self.assertEqual(report["events"]["jump_touching_unsupported_frame"]["count"], 0)
        self.assertEqual(report["invalid_frame_count"], 0)
        s[-1] = 0
        self.assertEqual(diagnose(c, r, s)["events"]["jump_touching_unsupported_frame"]["count"], 1)

    def test_low_support_and_unreferenced_motion(self):
        c, r, s = sequence(20)
        c[:10] = 0; s[10:] = 1; c[10:, 0] = np.arange(1, 11)
        report = diagnose(c, r, s)
        self.assertEqual(report["events"]["low_support"]["count"], 10)
        self.assertEqual(report["reference_supported_moving_edges"], 0)
        self.assertEqual(report["events"]["motion_without_reference"]["count"], 10)
        self.assertEqual(report["invalid_frame_count"], 0)
        self.assertGreater(diagnose(c, r, s, min_support=1)["reference_supported_moving_edges"], 0)

    def test_extreme_dynamic_range_and_constant_offset(self):
        c, r, s = sequence(12)
        c[:, 0] = 1e200; c[:, 1] = np.arange(len(c)) * 1e-200; c[:, 2] = 0
        c[-1, 2] = 1e200; s[-1] = 0
        report = diagnose(c, r, s)
        self.assertEqual(report["reference_supported_moving_edges"], 10)
        self.assertEqual(report["events"]["translation_jump"]["count"], 1)
        self.assertEqual(report["events"]["jump_touching_weak_support"]["count"], 1)
        self.assertIsNone(report["frames"][-1]["translation_step_ratio"])
        self.assertIn("translation_jump", report["frames"][-1]["flags"])

    def test_single_frame_and_wrong_shape(self):
        c, r, s = sequence(1)
        self.assertIsNone(diagnose(c, r, s)["frames"][0]["rotation_step_deg"])
        with self.assertRaises(ValueError):
            diagnose(c, r, [1, 2])

    def test_median_includes_tiny_nonzero_steps(self):
        c, r, s = sequence(6)
        c[:] = 0
        c[:, 0] = [0., 1e-16, 1., 2., 4., 10.]
        report = diagnose(c, r, s)
        self.assertEqual(report["reference_supported_moving_edges"], 5)
        last = report["frames"][-1]
        self.assertAlmostEqual(last["translation_step_ratio"], 6.)
        self.assertIn("translation_jump", last["flags"])

    def test_cli_damaged_archive(self):
        script = Path(__file__).with_name("camera_quality.py")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "damaged.npz"
            for payload in (b"", b"PK\x03\x04"):
                with self.subTest(payload=payload):
                    path.write_bytes(payload)
                    result = subprocess.run([sys.executable, str(script), str(path), "--fail-on-invalid"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(result.stdout)
                    self.assertIn("Invalid prediction", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_cli_optional_exit_status(self):
        c, r, s = sequence(12)
        s[-1] = 0
        script = Path(__file__).with_name("camera_quality.py")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prediction.npz"
            np.savez(path, center=c, rotation=r, support=s)
            cmd = [sys.executable, str(script), str(path)]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(len(json.loads(result.stdout)["frames"]), 12)
            result = subprocess.run(cmd + ["--fail-on-invalid", "--summary-only"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("frames", json.loads(result.stdout))
            np.savez(path, center=c)
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
