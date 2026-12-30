"""Whole-video identity selection, cross-checking and measurement recovery.

Call track(frames) with (xyxy_score, unit_features) pairs in time order.
Output rows [frame, x1, y1, x2, y2, id] use zero-based frame indices.
Requires two_pass.py, crosscheck.py, centerline.py and weave.py.
"""
import numpy as np
from two_pass import _propose, _coherence
from crosscheck import crosscheck


def _recover(main, other, left, right, score, keep_weak):
    # Shared observations link the two sets of track IDs without looking at labels.
    target = np.full(len(other), -1, int)
    target[right] = main[left, 5]
    offers = []
    for track in np.unique(other[:, 5]):
        rows = np.flatnonzero(other[:, 5] == track)
        known = rows[target[rows] >= 0]
        if not len(known):
            continue
        for i in rows[(target[rows] < 0) & (score[rows] >= .55)]:
            j = np.searchsorted(known, i)
            anchors = known[max(0, j-1):j+1]
            if target[anchors[0]] != target[anchors[-1]]:
                continue
            distance = np.abs(other[i, 0] - other[anchors, 0]).min()
            offers.append((distance, -score[i], i, target[anchors[0]]))

    main = main[keep_weak]
    used = set(zip(main[:, 0], main[:, 5]))
    extra = []
    for _, _, i, k in sorted(offers, key=lambda x: x[:2]):
        key = other[i, 0], k
        if key not in used:
            used.add(key)
            extra.append([*other[i, :5], k])
    if extra:
        main = np.vstack((main, extra))
        main = main[np.argsort(main[:, 0], kind="stable")]
    return main


def _smooth(p):
    order = np.lexsort((p[:, 0], p[:, 5]))
    consecutive = (np.diff(p[order, 0]) == 1) & (np.diff(p[order, 5]) == 0)
    mid = 1 + np.flatnonzero(consecutive[1:] & consecutive[:-1])
    boxes = p[order, 1:5]
    out = p.copy()
    out[order[mid], 1:5] += .25 * ((boxes[mid-1] + boxes[mid+1])*.5 - boxes[mid])
    return out


def track(frames, *, boxes="consensus"):
    """Use 'raw' for ID changes alone, 'smooth', 'union' or 'consensus' for box refinement."""
    if boxes not in ("raw", "smooth", "union", "consensus"):
        raise ValueError("Unknown box policy")
    pairs = list(frames)
    if not pairs:
        return np.empty((0, 6))
    d = [np.asarray(x, float).reshape(-1, 5) for x, _ in pairs]
    e = [np.asarray(x, np.float32) for _, x in pairs]
    if any(y.ndim != 2 or len(y) != len(x) or not y.shape[1] for x, y in zip(d, e)):
        raise ValueError("Expected one nonempty vector per detection")
    features = np.vstack(e)
    offsets = np.r_[0, np.cumsum([len(x) for x in d])]
    order = range(len(pairs))
    p, a = _propose(d, features, offsets, order)
    q, b = _propose(d, features, offsets, order[::-1])
    common, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    if len(common):
        f = features[common]
        if _coherence(q[j, 5], f) > _coherence(p[i, 5], f):
            p, q, a, b, i, j = q, p, b, a, j, i
    p = crosscheck(p, features[a], len(pairs))
    if boxes == "raw":
        return p
    if boxes in ("union", "consensus"):
        scores = np.concatenate([x[:, 4] for x in d])
        keep = np.ones(len(p), bool) if boxes == "union" else scores[a] >= .55
        keep[i] = True
        p = _recover(p, q, i, j, scores[b], keep)
    return _smooth(p)
