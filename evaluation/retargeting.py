"""Score one simulation replay from sampled 3D landmarks and root motion."""
import argparse
import json
import numpy as np


def metric(a, b):
    return float(1000 * np.linalg.norm(a - b, axis=2).mean())


def _aligned_metric(a, b, root_a=None, root_b=None):
    """Compute aligned distances in bounded frame blocks, then one mean."""
    def distances(seg):
        x, y = a[seg], b[seg]
        if root_a is None:
            x = x - x[:, :2].mean(axis=1, keepdims=True)
            y = y - y[:, :2].mean(axis=1, keepdims=True)
        else:
            x = x - root_a[seg, None]
            y = y - root_b[seg, None]
        return np.linalg.norm(x - y, axis=2)

    block = 4096
    operands = (a, b) if root_a is None else (a, b, root_a, root_b)
    # Other layouts can change NumPy's reduction order; keep their original
    # single-array path to preserve the existing numeric result.
    if len(a) <= block or not all(x.flags.c_contiguous for x in operands):
        return float(1000 * distances(slice(None)).mean())
    errors = np.empty(a.shape[:2])
    for start in range(0, len(a), block):
        seg = slice(start, start + block)
        errors[seg] = distances(seg)
    # Preserve the original frame-major reduction, not a mean of block means.
    return float(1000 * errors.mean())


def score(data):
    def get(key, shape):
        x = np.asarray(data[key], dtype=float)
        if not len(x) or x.shape[1:] != shape or not np.isfinite(x).all():
            raise ValueError(f"{key} must have finite samples of shape {shape}")
        return x

    def points(key):
        return get(key, (12, 3))

    human, ref, sim = [points(k) for k in ("human30", "reference30", "execution30")]
    target, actual = [points(k) for k in ("reference50", "execution50")]
    p, q = get("root_reference", (3,)), get("root_execution", (3,))
    theta = get("root_angle_error", ())
    depth = get("max_penetration", ())
    if not (len(human) == len(ref) == len(sim)):
        raise ValueError("Mismatched 30 Hz inputs")
    if len({len(x) for x in (target, actual, p, q, theta, depth)}) != 1:
        raise ValueError("Mismatched 50 Hz inputs")

    vertical = actual[:, [4, 5, 10, 11], 2] - target[:, [4, 5, 10, 11], 2]
    worst = max(np.abs(vertical).max(), np.abs((q - p)[:, 2]).max())
    return {
        "retarget_mm": _aligned_metric(ref, human),
        "track_mm": _aligned_metric(target, actual, p, q),
        "imitation_mm": _aligned_metric(sim, human),
        "complete": bool(worst <= .25 and np.abs(theta).max() <= 1.0),
        "penetration_percent": float(100 * np.mean(depth > .01)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", help="NPZ, see pivot/README.md for schema")
    with np.load(parser.parse_args().replay, allow_pickle=False) as replay:
        print(json.dumps(score(replay), indent=2))
