"""Offline tracking from boxes and confidence scores, with no appearance input.

Use track(frames) on a sequence of [left, top, right, bottom, score] arrays.
Pass empty arrays for empty frames. Output is [frame, left, top, right, bottom, id].
Requires departure.py, adaptive_segment.py, NumPy and SciPy.
"""
import numpy as np
from departure import Departure


def _scan(frames, offset, order):
    walker = Departure()
    rows, indices = [], []
    for t in order:
        d = frames[t]
        out = walker.step(d)
        if not len(out):
            continue
        match = (out[:, None, :4] == d[None, :, :4]).all(axis=2)
        if not np.all(match.sum(axis=1) == 1):
            raise ValueError("Use unique detection coordinates within each frame")
        rows.append(np.column_stack((np.full(len(out), t), out)))
        indices.append(offset[t] + match.argmax(axis=1))
    if not rows:
        return np.empty((0, 6)), np.empty(0, int)
    if order.step < 0:
        rows.reverse()
        indices.reverse()
    return np.vstack(rows), np.concatenate(indices)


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


def track(frames):
    """Keep forward identities. Use the reverse pass only to recover or verify boxes."""
    frames = [np.asarray(d, dtype=float).reshape(-1, 5) for d in frames]
    if not frames:
        return np.empty((0, 6))
    order = range(len(frames))
    offset = np.r_[0, np.cumsum([len(d) for d in frames])]
    p, a = _scan(frames, offset, order)
    q, b = _scan(frames, offset, order[::-1])
    _, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    confidence = np.concatenate([d[:, 4] for d in frames])
    keep = confidence[a] >= .55
    keep[i] = True
    return _smooth(_recover(p, q, i, j, confidence[b], keep))
