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


def estimate(frames, recover):
    cv2.setRNGSeed(0)
    K = np.array([[500., 0., 319.5], [0., 500., 239.5], [0., 0., 1.]])
    return recover(frames, K, gap=4)


def check_sparse_stitch():
    """Check visibility and depth reuse on both sides of the sparse crossover."""
    from stitch import stitch
    from tracks import Tracks

    rng = np.random.default_rng(325)
    for count in (256, 257, 4096):
        ids = rng.choice(count, 32, replace=False)
        xy = rng.normal(size=(21, len(ids), 2))
        t, j = np.nonzero(rng.random(xy.shape[:2]) > .2)
        tracks = Tracks.from_edges(t, ids[j], xy[t, j], (21, count))
        maps = []
        for i in (0, 4, 8, 12):
            r = np.repeat(np.eye(3)[None], 9, axis=0)
            c = rng.uniform(-.2, .2, (9, 3))
            points = rng.normal(size=(len(ids), 3))
            points[:, 2] += 3
            maps.append((i, r, c, rng.permutation(ids), points))
        expected = stitch(maps, tracks[:])
        for actual, ref in zip(stitch(maps, tracks), expected):
            np.testing.assert_array_equal(actual, ref)


def check_frozen_chunks(compact=False):
    """Compare chunked frozen normal blocks with one-batch accumulation."""
    if compact:
        from hz604 import _frozen_blocks, _jacobian
    else:
        from bundle import _frozen_blocks, _jacobian
    rng = np.random.default_rng(402)
    for n in (4095, 4096, 4097):
        t = rng.integers(5, size=n)
        q = rng.normal(size=(n, 3))
        q[:, 2] = np.abs(q[:, 2]) + 1
        v = q[:, :2] / q[:, 2:]
        f = np.array([500., 520.])
        w = rng.uniform(.01, 1, size=(n, 1, 1))
        rhs = rng.normal(size=(n, 2, 1))
        _, A = _jacobian(q, v, f, w)
        At = A.transpose(0, 2, 1)

        def collect(x):
            out = np.zeros((5, *x.shape[1:]))
            np.add.at(out, t, x)
            return out

        for count in (0, 1, 2):
            F = rng.normal(size=(n, 2, count)) if count else None
            normal, gradient, h = _frozen_blocks(t, 5, q, v, f, w, rhs, F)
            np.testing.assert_array_equal(normal, collect(At @ A))
            np.testing.assert_array_equal(gradient, collect(At @ rhs).ravel())
            if count:
                np.testing.assert_array_equal(h, collect(At @ F))
            else:
                assert h is None


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--compact", action="store_true")
    opts = args.parse_args()
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root / "hz604"), str(root.parent / "compact")]
    check_sparse_stitch()
    check_frozen_chunks()
    if opts.compact:
        check_frozen_chunks(True)
    frames = sample()
    from sparse import recover
    expected = estimate(frames, recover)
    assert expected["center"].shape == (len(frames), 3)
    assert np.isfinite(expected["center"]).all() and len(expected["points"]) > 0
    print(len(frames), "poses", len(expected["points"]), "points")
    if opts.compact:
        from runpy import run_path
        import hz604

        archived = root.parent / "evidence/release/compact/hz604.py"
        measured = run_path(str(archived))["recover"]
        for name, solver in (("compact", hz604.recover), ("paper", measured)):
            actual = estimate(frames, solver)
            assert expected.keys() == actual.keys()
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key], err_msg=f"{name}: {key}")
        print("All fields match across readable, compact and paper solvers")
