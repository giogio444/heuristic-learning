"""Generated non-planar texture, no validation/test imagery. Compare array outputs."""
from pathlib import Path
import argparse
import numpy as np
import cv2
import sys

cv2.setNumThreads(1)


def sample():
    rng = np.random.default_rng(20)
    patches = rng.integers(0, 256, (6, 8, 46, 46), dtype=np.uint8)
    depth = rng.uniform(2, 7, (6, 8))
    video = np.full((33, 480, 640), 95, dtype=np.uint8)
    for t, frame in enumerate(video):
        for i, j in np.ndindex(depth.shape):
            x = 18 + j * 80 + round((t - 16) * 7.0 / depth[i, j])
            y = 18 + i * 80 + round(10 * np.sin(t * .15) / depth[i, j])
            a, b = max(x, 0), min(x + 46, 640)
            if b > a:
                frame[y:y+46, a:b] = patches[i, j, :, a-x:b-x]
    return video


def estimate(frames, compact):
    cv2.setRNGSeed(0)
    if compact:
        from hz604 import recover
    else:
        from sparse import recover
    K = np.array([[500., 0., 319.5], [0., 500., 239.5], [0., 0., 1.]])
    return recover(frames, K, gap=4)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--compact", action="store_true")
    opts = args.parse_args()
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root / "hz604"), str(root.parent / "compact")]
    frames = sample()
    expected = estimate(frames, False)
    assert expected["center"].shape == (len(frames), 3)
    assert np.isfinite(expected["center"]).all() and len(expected["points"]) > 0
    print(len(frames), "poses", len(expected["points"]), "points")
    if opts.compact:
        actual = estimate(frames, True)
        assert expected.keys() == actual.keys()
        for k in expected:
            np.testing.assert_array_equal(expected[k], actual[k], err_msg=k)
        print("All fields match")
