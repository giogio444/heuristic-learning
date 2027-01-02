"""Model-free regression for synchronized robot replay scoring."""

import unittest
import tempfile
import warnings
from pathlib import Path
import numpy as np
from retargeting import score


def replay(n, m, seed=94):
    rng = np.random.default_rng(seed)
    data = {key: rng.normal(size=(n, 12, 3)) for key in ("human30", "reference30", "execution30")}
    data.update({key: rng.normal(size=(m, 12, 3)) for key in ("reference50", "execution50")})
    data.update(
        root_reference=rng.normal(size=(m, 3)),
        root_execution=rng.normal(size=(m, 3)),
        root_angle_error=rng.normal(size=m),
        max_penetration=rng.random(m) / 20,
    )
    return data


def reference(data):
    def hip(x):
        return x - x[:, :2].mean(axis=1, keepdims=True)

    def mean(x, y):
        return float(1000 * np.linalg.norm(x - y, axis=2).mean())

    h, r, s = (data[k] for k in ("human30", "reference30", "execution30"))
    t, a, p, q = (
        data[k] for k in ("reference50", "execution50", "root_reference", "root_execution")
    )
    vertical = a[:, [4, 5, 10, 11], 2] - t[:, [4, 5, 10, 11], 2]
    return dict(
        retarget_mm=mean(hip(r), hip(h)),
        track_mm=mean(t - p[:, None], a - q[:, None]),
        imitation_mm=mean(hip(s), hip(h)),
        complete=bool(
            max(np.abs(vertical).max(), np.abs((q - p)[:, 2]).max()) <= 0.25
            and np.abs(data["root_angle_error"]).max() <= 1.0
        ),
        penetration_percent=float(100 * np.mean(data["max_penetration"] > 0.01)),
    )


class RetargetingChunks(unittest.TestCase):
    def test_frame_block_boundaries(self):
        for n, m in [(1, 2), (4095, 4096), (4096, 4097), (4097, 4095), (8193, 8201)]:
            with self.subTest(n=n, m=m):
                data = replay(n, m)
                actual = score(data)
                expected = reference(data)
                self.assertEqual(actual["complete"], expected["complete"])
                for key in actual.keys() - {"complete"}:
                    self.assertEqual(actual[key].hex(), expected[key].hex(), key)

    def test_late_failure_and_invalid_input(self):
        data = {
            k: np.zeros((4097, 12, 3))
            for k in ("human30", "reference30", "execution30", "reference50", "execution50")
        }
        data.update(
            root_reference=np.zeros((4097, 3)),
            root_execution=np.zeros((4097, 3)),
            root_angle_error=np.zeros(4097),
            max_penetration=np.zeros(4097),
        )
        self.assertTrue(score(data)["complete"])
        data["execution50"][-1, 4, 2] = 0.26
        data["max_penetration"][-1] = 0.02
        got = score(data)
        self.assertFalse(got["complete"])
        self.assertEqual(got, reference(data))
        data["execution50"][-1, 4, 2] = np.nan
        with self.assertRaises(ValueError):
            score(data)
        data["execution50"] = data["execution50"][:-1]
        with self.assertRaises(ValueError):
            score(data)

    def test_lazy_npz_input(self):
        data = replay(4097, 4102, seed=112)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replay.npz"
            np.savez(path, **data)
            with np.load(path, allow_pickle=False) as loaded:
                self.assertEqual(score(loaded), reference(data))

    def test_fortran_and_mixed_layouts(self):
        for seed in (739634, 739736, 740042):
            raw = replay(4097, 8193, seed=seed)
            for keys in (raw.keys(), ("root_reference", "root_execution")):
                with self.subTest(seed=seed, keys=keys):
                    data = {
                        k: np.asfortranarray(v, dtype=np.float32) if k in keys else v
                        for k, v in raw.items()
                    }
                    expected = reference({k: np.asarray(v, dtype=float) for k, v in data.items()})
                    actual = score(data)
                    for key in actual.keys() - {"complete"}:
                        self.assertEqual(actual[key].hex(), expected[key].hex(), key)
                    self.assertEqual(actual["complete"], expected["complete"])

    def test_validation_precedence(self):
        data = replay(5, 6)
        data["reference30"] = data["reference30"][:-1]
        data["max_penetration"][-1] = np.nan
        with self.assertRaisesRegex(ValueError, "max_penetration must have finite samples"):
            score(data)
        data["max_penetration"][-1] = 0
        with self.assertRaisesRegex(ValueError, "Mismatched 30 Hz inputs"):
            score(data)

    def test_strict_error_order(self):
        data = replay(4097, 4098)
        data["reference30"][0, 2, 0] = 1e308
        data["max_penetration"][-1] = np.nan
        with np.errstate(over="raise"):
            with self.assertRaisesRegex(ValueError, "max_penetration must have finite samples"):
                score(data)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "max_penetration must have finite samples"):
                score(data)
        data["max_penetration"][-1] = 0
        with np.errstate(over="raise"):
            with self.assertRaises(FloatingPointError):
                score(data)
        # The original root subtraction sees horizontal overflow even when
        # the vertical-coordinate completion criterion would not require it.
        data = replay(4097, 4098)
        data["root_reference"][0, 0] = 1e308
        data["root_execution"][0, 0] = -1e308
        with np.errstate(over="raise"):
            with self.assertRaisesRegex(FloatingPointError, "subtract"):
                score(data)

    def test_noncontiguous_float32_inputs(self):
        raw = replay(8200, 8200)
        data = {k: v[::2].astype(np.float32)[::-1] for k, v in raw.items()}
        expected = reference({k: v.astype(float) for k, v in data.items()})
        self.assertEqual(score(data), expected)


if __name__ == "__main__":
    unittest.main()
