"""Offline identity correction for already tracked boxes with matched features.

Use sorted rows [frame, x1, y1, x2, y2, id], starting at frame zero.
Keep one L2-normalized feature per row and give the original video length.
Coordinates, timestamps and row order remain unchanged. Requires weave.py.
"""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from weave import _scatter_features


def _mutual_votes(group, pooled):
    # A one-track window has no positive margin, so it cannot be either end
    # of a mutually verified vote. Keep only rows and columns that can vote.
    groups, counts = np.unique(group, return_counts=True)
    active = groups[counts >= 2]
    if len(active) < 2 or active[-1] <= active[0]+1:
        return
    columns = np.flatnonzero(np.isin(group, active, kind="sort"))
    target_groups = group[columns]
    target_index = np.searchsorted(active, target_groups)
    best = np.empty((len(active), len(columns)), int)
    gap = np.empty_like(best, dtype=float)
    for k in range(len(active)):
        ix = np.flatnonzero(target_index == k)
        # Keep the original matrix multiplication shape and order: narrowing
        # the dot product would risk changing its floating-point rounding.
        scores = pooled[columns[ix]] @ pooled.T
        best[k] = ix[scores.argmax(axis=0)[columns]]
        scores.partition(-2, axis=0)
        gap[k] = scores[-1, columns]-scores[-2, columns]

    # Visit the same (source group, target row) order as nonzero(gap > 0)
    # without materializing all positive margins as dense index arrays.
    left, right, weights = [], [], []
    for k, g in enumerate(active):
        c = np.flatnonzero((gap[k] > 0) & (g+1 < target_groups))
        i = best[k, c]
        back_k = target_index[c]
        reverse = gap[back_k, i]
        keep = (best[back_k, i] == c) & (reverse > 0)
        if keep.any():
            left.append(columns[i[keep]])
            right.append(columns[c[keep]])
            weights.append(np.minimum(gap[k, c[keep]], reverse[keep]))
    if left:
        return np.concatenate(left), np.concatenate(right), np.concatenate(weights)


def _common_neighbors(links, i, j):
    # Squaring a sparse graph can be dense, even a star with no triangles.
    # Keep the fast whole product for small two-hop work.
    degree = links.getnnz(axis=1)
    width = links.shape[1]
    if min(degree.astype(float) @ degree, width**2) <= (1 << 20):
        return np.asarray((links @ links)[i, j]).ravel()
    rows = np.flatnonzero(np.bincount(i, minlength=width))
    # The number of nonzeros in a two-hop row is bounded by both the graph
    # width and the sum of its neighbors' degrees. Make a product only for
    # bounded blocks of source rows and read the requested edge entries.
    upper = np.minimum(width, (links @ degree)[rows])
    prefix = np.r_[0, np.cumsum(upper, dtype=np.int64)]
    result = np.empty(len(i), dtype=float)
    start = 0
    while start < len(rows):
        stop = max(start+1, np.searchsorted(prefix, prefix[start]+(1 << 19), side="right")-1)
        q = np.flatnonzero((i >= rows[start]) & (i <= rows[stop-1]))
        product = links[rows[start:stop]] @ links
        result[q] = np.asarray(product[np.searchsorted(rows[start:stop], i[q]), j[q]]).ravel()
        del product
        start = stop
    return result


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
    votes = _mutual_votes(group, pooled)
    if votes is None:
        return
    i, j, w = votes
    mass = np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)
    w /= np.maximum(mass[i], mass[j])

    # Give most weight to matches confirmed by many of the same other intervals.
    links = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    links = links + links.T
    common = _common_neighbors(links, i, j)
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
