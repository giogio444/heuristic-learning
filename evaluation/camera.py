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

    def normalize(points):
        # Remove translation before taking a mean: even a constant array
        # can acquire a small, spurious residual through summation.
        with np.errstate(over="ignore"):
            delta = points - points[0]
        extent = np.max(np.abs(delta))
        if not np.isfinite(extent):
            extent = np.max(np.abs(points))
            delta = points
        if extent == 0:
            raise ValueError("Cannot recover a similarity scale")
        unit = delta / extent
        return unit - unit.mean(axis=0), extent

    # The predicted scale cancels in the fit. Only restore truth units.
    x, _ = normalize(pred)
    y, meters = normalize(truth)
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1., 1., np.linalg.det(u @ vt)])
    # Centering and the dot products can leave a rounding-sized covariance
    # even when two moving trajectories have exactly zero covariance. Reject
    # an unobservable scale, not a low matrix rank: straight motion is valid.
    tolerance = np.finfo(float).eps * max(x.shape) * np.linalg.norm(x) * np.linalg.norm(y)
    if s[0] <= tolerance:
        raise ValueError("Cannot recover a similarity scale")
    scale = (s @ sign) / np.sum(x * x)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot recover a similarity scale")
    residual = scale * (x @ (u * sign) @ vt) - y
    # Tiny transverse errors can survive normalization but vanish when squared.
    rms = np.hypot.reduce(residual.ravel()) / np.sqrt(len(residual))
    error = float(1000 * rms) * float(meters)
    if not np.isfinite(error):
        raise ValueError("Non-finite aligned error")
    return error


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
