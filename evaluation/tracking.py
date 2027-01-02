"""Run a frozen association model on one sequence. Export MOTChallenge results."""
import argparse
from pathlib import Path
import sys

import numpy as np

MODES = ("box_online", "box_offline", "appearance_online", "appearance_offline")


def associate(mode, boxes, features=None):
    if not any(len(b) for b in boxes):
        return np.empty((0, 6))
    if mode == "box_offline":
        from box_offline import track
        return track(boxes)
    if mode == "appearance_offline":
        from appearance_offline import track
        return track(zip(boxes, features), boxes="consensus")
    if mode == "appearance_online":
        from centerline import Centerline
        tracker = Centerline(confirm_appearance=True)
    else:
        from gap_return import GapReturn
        tracker = GapReturn()
    rows = []
    for t, b in enumerate(boxes):
        values = tracker.step(b, None if features is None else features[t])
        if len(values):
            rows.append(np.column_stack((np.full(len(values), t), values)))
    return np.vstack(rows) if rows else np.empty((0, 6))


# Keep temporary Python row objects and feature norm products bounded on long clips.
_EXPORT_ROWS = 4096
_FEATURE_ELEMENTS = 1 << 20


def _ordered_rows(tracks):
    """Yield Python rows in the same order as sorted(tracks.tolist())."""
    n = len(tracks)
    # The normal case is finite, but preserve the previous sort semantics for
    # non-finite output rather than relying on NumPy's different NaN ordering.
    if n <= _EXPORT_ROWS or not all(
        np.isfinite(tracks[i:i + _EXPORT_ROWS]).all() for i in range(0, n, _EXPORT_ROWS)
    ):
        yield from sorted(tracks.tolist())
        return
    times = tracks[:, 0]
    ordered = np.all(times[:-1] <= times[1:])
    start = 0
    while start < n:
        # Tracker outputs are normally ordered by frame. Complete each frame
        # before sorting a block; a single frame may span several write batches.
        stop = min(start + _EXPORT_ROWS, n) if ordered else n
        if ordered and stop < n:
            stop = np.searchsorted(times, times[stop - 1], side="right")
        block = tracks[start:stop]
        order = np.lexsort(block[:, ::-1].T)
        for i in range(0, len(block), _EXPORT_ROWS):
            # Convert only the write batch to Python scalars, matching the
            # previous formatting (including rounding and signed zero).
            yield from block[order[i:i + _EXPORT_ROWS]].tolist()
        start = stop


def _normalized_features(x):
    """Apply the existing per-row norm test without a full-size product."""
    # A one-row tail can change the reduction order for column-major inputs
    # and flip the decision at the normalization tolerance.
    if not x.flags.c_contiguous:
        return np.allclose(np.linalg.norm(x, axis=1), 1., atol=.002)
    rows = max(1, _FEATURE_ELEMENTS // x.shape[1])
    return all(np.allclose(np.linalg.norm(x[i:i + rows], axis=1), 1., atol=.002)
               for i in range(0, len(x), rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("input", type=Path, help="NPZ with boxes, offsets and optional features")
    parser.add_argument("output", type=Path, help="MOTChallenge text file")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compact"))
    with np.load(args.input, allow_pickle=False) as data:
        boxes, ix = np.asarray(data["boxes"], float), data["offsets"]
        if boxes.ndim != 2 or boxes.shape[1] != 5 or not np.isfinite(boxes).all():
            parser.error("Expected finite (N,5) detections")
        if np.any(boxes[:, 2:4] <= boxes[:, :2]):
            parser.error("Detector boxes must have positive width and height")
        if (ix.ndim != 1 or len(ix) < 2 or ix.dtype.kind not in "iu" or ix[0] != 0
                or ix[-1] != len(boxes) or np.any(ix[1:] < ix[:-1])):
            parser.error("Offsets must increase monotonically from 0 to N")
        frames = np.split(boxes, ix[1:-1])
        features = None
        if args.mode.startswith("appearance"):
            x = np.asarray(data["features"], dtype=np.float32)
            if x.ndim != 2 or x.shape[0] != len(boxes) or x.shape[1] == 0:
                parser.error("Expected one feature vector per detection")
            if not _normalized_features(x):
                parser.error("L2-normalize feature vectors first")
            features = np.split(x, ix[1:-1])
    tracks = associate(args.mode, frames, features)
    with args.output.open("w", encoding="ascii") as output:
        for t, x, y, r, b, identity in _ordered_rows(tracks):
            output.write(f"{int(t)+1},{int(identity)},{x+1:.6f},{y+1:.6f},"
                         f"{r-x:.6f},{b-y:.6f},1,-1,-1,-1\n")
    print(f"{len(frames)} frames, {len(tracks)} boxes")


if __name__ == "__main__":
    main()
