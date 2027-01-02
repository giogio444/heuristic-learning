"""Inspect a camera prediction without ground truth or rerunning inference."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np


def _ranges(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [{"start": int(i), "end": int(j - 1), "length": int(j - i)} for i, j in edges.reshape(-1, 2)]


def _stats(values):
    values = values[np.isfinite(values)]
    return (dict(zip(("min", "median", "p95", "max"), map(float, np.percentile(values, [0, 50, 95, 100]))))
            if len(values) else None)


def _array(name, x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "iuf":
        raise ValueError(f"Expected real numeric {name} with shape {shape}")
    return x.astype(float)


def _logmedian(values):
    middle = len(values) // 2
    if len(values) % 2:
        return np.partition(values, middle)[middle]
    ordered = np.partition(values, (middle - 1, middle))
    return np.logaddexp(ordered[middle - 1], ordered[middle]) - np.log(2.)


def _steps(center, valid, supported):
    """Log norms preserve relative motion even across extreme dynamic ranges."""
    step = np.full(len(center), np.nan)
    edge = valid[1:] & valid[:-1]
    a, b = center[:-1][edge], center[1:][edge]
    # Scale each coordinate separately to preserve a tiny displacement along
    # one axis even when another axis has a huge constant offset.
    exponents = np.frexp(np.maximum(np.abs(a), np.abs(b)))[1]
    with np.errstate(divide="ignore", under="ignore"):
        log_components = np.log(np.abs(np.ldexp(b, -exponents) - np.ldexp(a, -exponents))) + exponents * np.log(2.)
    largest = log_components.max(axis=1)
    moving = np.isfinite(largest)
    d = np.full(len(largest), -np.inf)
    with np.errstate(under="ignore"):
        d[moving] = largest[moving] + .5 * np.log(np.exp(2 * (log_components[moving] - largest[moving, None])).sum(1))
    step[1:][edge] = d
    observed = np.r_[False, supported[1:] & supported[:-1]]
    # Stationary steps have log length -inf. Every positive step counts.
    reference = step[observed & np.isfinite(step)]
    ratio = np.full(len(step), np.nan)
    if len(reference):
        with np.errstate(over="ignore", under="ignore"):
            ratio = np.exp(step - _logmedian(reference))
    return ratio, len(reference), np.isfinite(step) & (not len(reference))


def _rotations(r):
    valid = np.isfinite(r).all(axis=(1, 2))
    with np.errstate(over="ignore", invalid="ignore"):
        rv = r[valid]
        error = np.linalg.norm(rv.transpose(0, 2, 1) @ rv - np.eye(3), axis=(1, 2))
        valid[valid] = (error <= 1e-5) & (np.abs(np.linalg.det(rv) - 1) <= 1e-5)
    edge = valid[1:] & valid[:-1]
    angle = np.full(len(r), np.nan)
    rel = r[:-1][edge].transpose(0, 2, 1) @ r[1:][edge]
    skew = np.column_stack((rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]))
    angle[1:][edge] = np.rad2deg(np.arctan2(np.linalg.norm(skew, axis=1) / 2, (np.trace(rel, axis1=1, axis2=2) - 1) / 2))
    return valid, angle


def diagnose(center, rotation, support, point_count=None, *, jump_multiple=5., rotation_degrees=45., min_support=6):
    """Keep every frame; motion jumps are warnings rather than accuracy estimates."""
    c = np.asarray(center)
    if c.ndim != 2 or not len(c) or c.shape[1] != 3:
        raise ValueError("Expected nonempty (T,3) center")
    n = len(c)
    c = _array("center", c, (n, 3))
    r = _array("rotation", rotation, (n, 3, 3))
    s = _array("support", support, (n,))
    if not (np.isfinite(jump_multiple) and jump_multiple > 0 and 0 < rotation_degrees <= 180):
        raise ValueError("Expected positive finite jump threshold and rotation threshold in (0,180]")
    if not isinstance(min_support, (int, np.integer)) or min_support < 1:
        raise ValueError("Expected positive integer minimum support")
    if point_count is not None and (not isinstance(point_count, (int, np.integer)) or point_count < 0):
        raise ValueError("Expected nonnegative reconstructed point count")
    valid_support = np.isfinite(s) & (s >= 0) & (s == np.floor(s))
    zero = valid_support & (s == 0)
    excess = valid_support & (s > point_count) if point_count is not None else np.zeros(n, bool)
    supported = valid_support & (s > 0) & ~excess
    adequate = supported & (s >= min_support)
    valid_center = np.isfinite(c).all(axis=1)
    valid_rotation, angle = _rotations(r)
    ratio, references, unscaled = _steps(c, valid_center, adequate)
    translation_jump = ratio > jump_multiple * (1 + 1e-12)
    rotation_jump = angle > rotation_degrees * (1 + 1e-12)
    weak_edge = np.r_[False, ~(adequate[1:] & adequate[:-1])]
    unsupported_edge = np.r_[False, ~(supported[1:] & supported[:-1])]
    events = {"zero_support": zero, "low_support": supported & ~adequate,
              "invalid_support": ~valid_support, "support_exceeds_points": excess,
              "nonfinite_center": ~valid_center, "invalid_rotation": ~valid_rotation,
              "translation_jump": translation_jump, "rotation_jump": rotation_jump, "motion_without_reference": unscaled,
              "jump_touching_unsupported_frame": (translation_jump | rotation_jump) & unsupported_edge,
              "jump_touching_weak_support": (translation_jump | rotation_jump) & weak_edge}
    invalid = ~valid_support | excess | ~valid_center | ~valid_rotation
    def number(v):
        return float(v) if np.isfinite(v) else None
    return {
        "frame_count": n, "point_count": point_count, "supported_frames": int(supported.sum()),
        "supported_frame_fraction": float(supported.mean()), "adequately_supported_frames": int(adequate.sum()),
        "support_counts": _stats(s[valid_support]),
        "support_per_reconstructed_point": _stats(s[valid_support] / point_count) if point_count else None,
        "thresholds": {"translation_multiple": jump_multiple, "rotation_degrees": rotation_degrees, "min_support": min_support},
        "reference_supported_moving_edges": references, "normalized_step": _stats(ratio),
        "rotation_step_degrees": _stats(angle), "invalid_frame_count": int(invalid.sum()),
        "events": {k: {"count": int(v.sum()), "intervals": _ranges(v)} for k, v in events.items()},
        "frames": [{"frame": i, "support": int(s[i]) if valid_support[i] else None,
                    "translation_step_ratio": number(ratio[i]), "rotation_step_deg": number(angle[i]),
                    "flags": [k for k, mask in events.items() if mask[i]]} for i in range(n)],
    }


def from_npz(path, **kwargs):
    with np.load(path, allow_pickle=False) as data:
        n = None
        if "points" in data.files:
            points = data["points"]
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError("Expected (N,3) points")
            n = len(points)
        return diagnose(data["center"], data["rotation"], data["support"], n, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prediction", type=Path)
    p.add_argument("--jump-multiple", type=float, default=5.)
    p.add_argument("--rotation-degrees", type=float, default=45.)
    p.add_argument("--min-support", type=int, default=6, help="Low-support warning and median-reference threshold, not a failure cutoff")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--fail-on-invalid", action="store_true", help="Exit 1 for invalid frames or zero support, not motion warnings")
    args = p.parse_args()
    try:
        result = from_npz(args.prediction, jump_multiple=args.jump_multiple, rotation_degrees=args.rotation_degrees, min_support=args.min_support)
        failed = result["invalid_frame_count"] or result["events"]["zero_support"]["count"]
        if args.summary_only:
            result.pop("frames")
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(bool(args.fail_on_invalid and failed))
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError) as e:
        print(f"Invalid prediction: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
