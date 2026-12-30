"""Recover monocular poses and score synchronized camera centers after one Sim(3) fit."""
import argparse
from pathlib import Path
import sys

import numpy as np


def ate_mm(pred, truth):
    """Umeyama least-squares alignment for row vectors. Ground truth is in meters."""
    pred, truth = (np.asarray(x, dtype=float) for x in (pred, truth))
    if pred.shape != truth.shape or pred.ndim != 2 or pred.shape[1] != 3 or len(pred) < 3:
        raise ValueError("Expected two matching (T,3) trajectories with at least three frames")
    if not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        raise ValueError("Non-finite camera center")
    x = pred - pred.mean(axis=0)
    y = truth - truth.mean(axis=0)
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1., 1., np.linalg.det(u @ vt)])
    if s[0] == 0:
        raise ValueError("Cannot recover a similarity scale")
    scale = (s @ sign) / np.sum(x * x)
    residual = scale * (x @ (u * sign) @ vt) - y
    return 1000 * np.sqrt(np.mean(np.sum(residual**2, axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with gray (T,H,W) and K (3,3)")
    parser.add_argument("output", type=Path, help="Output NPZ with c2w rotations and centers")
    parser.add_argument("--truth", type=Path, help="Optional (T,3) NPY in meters, same timestamps")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compact"))
    import cv2
    from hz604 import recover

    with np.load(args.input, allow_pickle=False) as data:
        gray, k = data["gray"], np.asarray(data["K"], float)
    if gray.dtype != np.uint8 or gray.ndim != 3 or k.shape != (3, 3):
        parser.error("Use rectified uint8 grayscale frames and the matching 3 x 3 K")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    result = recover(gray, k, gap=4)
    if result["center"].shape != (len(gray), 3) or not np.isfinite(result["center"]).all():
        raise ValueError("Incomplete trajectory")
    np.savez(args.output, **result)
    print(len(gray), "frames,", len(result["points"]), "3D points")
    if args.truth:
        truth = np.load(args.truth, allow_pickle=False)
        print(f"Sim(3) ATE: {ate_mm(result['center'], truth):.4f} mm")


if __name__ == "__main__":
    main()
