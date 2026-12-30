"""Offline direction selection for Weave. Both passes use exactly the same detections.

Each frame is (boxes, features). Boxes are [left, top, right, bottom, confidence].
Use one unit feature vector per box, no duplicate coordinates within a frame.
Returns [zero-based frame, left, top, right, bottom, id]. Requires centerline.py,
weave.py, NumPy and SciPy. The whole clip must be available before calling track.
"""
import numpy as np
from centerline import Centerline
from weave import _exchange, _join, _scatter_features


def _propose(boxes, features, offsets, order):
    tracker = Centerline()
    rows, original = [], []
    for t in order:
        left, right = offsets[t:t+2]
        observed = tracker.step(boxes[t], features[left:right])
        if not len(observed):
            continue
        same = (observed[:, None, :4] == boxes[t][None, :, :4]).all(2)
        if not np.all(same.sum(1) == 1):
            raise ValueError("Expected one detection per published box")
        rows.append(np.column_stack((np.full(len(observed), t), observed)))
        original.append(left + same.argmax(1))
    if not rows:
        return np.empty((0, 6)), np.empty(0, int)
    if order.step < 0:
        rows.reverse()
        original.reverse()
    idx = np.concatenate(original)
    e = features[idx]
    scatter = _scatter_features(e)

    def correct(p):
        while True:
            revised = _exchange(p, e, scatter)
            if revised is p:
                return p
            p = revised

    clean = correct(np.vstack(rows))
    joined = _join(clean, e)
    if np.array_equal(clean[:, 5], joined[:, 5]):
        return clean, idx
    return correct(joined), idx


def _coherence(ids, vectors):
    # Sum pairwise cosine similarities in each identity without forming a pair matrix.
    order = np.argsort(ids, kind="stable")
    first = np.r_[0, 1 + np.flatnonzero(np.diff(ids[order]))]
    sums = np.add.reduceat(vectors[order], first, axis=0, dtype=float)
    return (sums*sums).sum()


def track(frames):
    frames = list(frames)
    if not frames:
        return np.empty((0, 6))
    boxes = [np.asarray(d, float).reshape(-1, 5) for d, e in frames]
    features = [np.asarray(e, np.float32) for d, e in frames]
    if any(e.ndim != 2 or len(d) != len(e) or not e.shape[1] for d, e in zip(boxes, features)):
        raise ValueError("Expected one nonempty vector per detection")
    features = np.vstack(features)
    offsets = np.r_[0, np.cumsum([len(d) for d in boxes])]
    order = range(len(boxes))
    forward, a = _propose(boxes, features, offsets, order)
    reverse, b = _propose(boxes, features, offsets, order[::-1])
    # An extra detection in one pass must never decide the vote.
    common, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    if len(common):
        vectors = features[common]
        if _coherence(reverse[j, 5], vectors) > _coherence(forward[i, 5], vectors):
            return reverse
    return forward
