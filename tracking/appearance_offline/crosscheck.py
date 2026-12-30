"""Offline identity correction for already tracked boxes with matched features.

Use sorted rows [frame, x1, y1, x2, y2, id], starting at frame zero.
Keep one L2-normalized feature per row and give the original video length.
Coordinates, timestamps and row order remain unchanged. Requires weave.py.
"""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from weave import _scatter_features


def _votes(time, ids, vectors, frames):
    # Split at likely occlusions. Equal populations favour the earlier frame.
    free = np.ones(frames, bool)
    cuts = []
    for i in np.argsort(np.bincount(time, minlength=frames), kind="stable"):
        if free[i]:
            cuts.append(i)
            free[max(0, i-8):i+9] = False
    block = np.searchsorted(sorted(cuts), time, side="right")
    order = np.lexsort((time, ids, block))
    split = (np.diff(block[order]) != 0) | (np.diff(ids[order]) != 0)
    start = np.r_[0, 1+np.flatnonzero(split)]
    size = np.diff(np.r_[start, len(time)])
    use = size >= 6
    if not use.any():
        return
    row = order[start+size//2][use]
    pooled = np.add.reduceat(vectors[order], start, axis=0, dtype=float)[use]
    pooled /= np.maximum(1e-9, np.linalg.norm(pooled, axis=1, keepdims=True))

    # A match must be the best choice in both directions, with a positive margin.
    group = block[row]
    n = len(row)
    best = np.zeros((len(cuts)+1, n), int)
    gap = np.zeros_like(best, dtype=float)
    for k in np.unique(group):
        ix = np.flatnonzero(group == k)
        if len(ix) < 2:
            continue
        scores = pooled[ix] @ pooled.T
        best[k] = ix[scores.argmax(axis=0)]
        first, second = np.partition(scores, -2, axis=0)[-1:-3:-1]
        gap[k] = first-second
    k, j = np.nonzero(gap > 0)
    i = best[k, j]
    keep = (k+1 < group[j]) & (best[group[j], i] == j) & (gap[group[j], i] > 0)
    if not keep.any():
        return
    i, j = i[keep], j[keep]
    w = np.minimum(gap[group[i], j], gap[group[j], i])
    mass = np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)
    w /= np.maximum(mass[i], mass[j])

    # Give most weight to matches confirmed by many of the same other intervals.
    links = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    links = links + links.T
    common = np.asarray((links @ links)[i, j]).ravel()
    degree = links.getnnz(axis=1).astype(float)
    w *= common / np.sqrt(degree[i]*degree[j])
    return row[i], row[j], w


def crosscheck(rows, features, frames):
    result = np.array(rows, dtype=float, copy=True)
    e = np.asarray(features, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != 6 or e.ndim != 2 or len(e) != len(result):
        raise ValueError("Expected six columns and one descriptor per row")
    if not len(result):
        return result
    time, ids = result[:, [0, 5]].astype(int).T
    if time[0] < 0 or time[-1] >= frames or np.any(np.diff(time) < 0):
        raise ValueError("Expected sorted video frames")
    votes = _votes(time, ids, _scatter_features(e), frames)
    if votes is None:
        return result
    x, y, w = votes
    line = np.column_stack(((result[:, 1]+result[:, 3])/2, result[:, 2], result[:, 4]))
    height = line[:, 2]-line[:, 1]

    def distance(i, j):
        return np.abs(line[i]-line[j]) @ [2., 1., 1.] / np.maximum(1., height[i]+height[j])

    while True:
        paths = {k: np.flatnonzero(ids == k) for k in np.unique(ids)}
        offers = []
        for a, b in combinations(paths, 2):
            p, q = paths[a], paths[b]
            if min(len(p), len(q)) < 12:
                continue
            t, i, j = np.intersect1d(time[p], time[q], assume_unique=True, return_indices=True)
            ok = (i >= 6) & (j >= 6) & (i <= len(p)-6) & (j <= len(q)-6)
            ok &= distance(p[i], q[j]) < .55
            if not ok.any():
                continue
            t, i, j = t[ok], i[ok], j[ok]
            # A vote changes only for cuts between its two endpoints.
            side = (ids == a).astype(int) - (ids == b)
            value = -side[x]*side[y]*w
            diff = np.bincount(time[x]+1, value, minlength=frames+1)
            diff -= np.bincount(time[y]+1, value, minlength=frames+1)
            support = diff.cumsum()[t]
            jump = distance(p[i-1], q[j])+distance(q[j-1], p[i])
            jump -= distance(p[i-1], p[i])+distance(q[j-1], q[j])
            gain = np.where(support > 0, support - 2*jump, -np.inf)
            k = gain.argmax()
            if gain[k] > 1:
                offers.append((gain[k], t[k], a, b))
        if not offers:
            result[:, 5] = ids
            return result
        busy = set()
        for _, cut, a, b in sorted(offers, reverse=True):
            if a in busy or b in busy:
                continue
            chosen = (time >= cut) & ((ids == a) | (ids == b))
            ids[chosen] = a+b-ids[chosen]
            busy.update((a, b))
