"""Track an entire clip, correct identity switches, then join disjoint paths.

Pass track() an iterable of (detections, features) pairs, including empty frames.
Detections are [x1,y1,x2,y2,confidence]. Each has an L2-normalized descriptor.
Returns [zero-based frame,x1,y1,x2,y2,id]. Requires centerline.py, NumPy, SciPy.
"""
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from centerline import Centerline


def _sum_features(vectors, order, start):
    # Each row lists one group's detections in their original summation order.
    # Multiply in channel blocks so we never reorder the full feature matrix.
    groups = csr_matrix((np.ones(len(order)), order, np.r_[start, len(order)]),
                        shape=(len(start), len(vectors)))
    return np.hstack([groups @ vectors[:, col:col+128] for col in range(0, vectors.shape[1], 128)])


def _scatter_features(features):
    # A few high-variance channels can dominate the whole-track residual.
    # Preserve the total spread so the motion penalty keeps the same units.
    variance = features.var(0)
    if not variance.any():
        return features
    weight = 1 / (variance + .25 * variance.mean())
    return features * np.sqrt(weight * (variance.sum() / (weight @ variance)))


def _exchange(pred, features, scatter=None):
    if scatter is None:
        scatter = features
    time, identities = pred[:, [0, 5]].astype(int).T
    lines = np.column_stack(((pred[:, 1]+pred[:, 3])/2, pred[:, 2], pred[:, 4]))
    paths = {k: np.flatnonzero(identities == k) for k in np.unique(identities)}
    paths = {k: x for k, x in paths.items() if len(x) >= 12}
    prefix = {k: np.vstack((np.zeros((1, features.shape[1]), np.float32),
                            np.cumsum(scatter[x], axis=0))) for k, x in paths.items()}

    def distance(x, y):
        h = lines[x, 2]-lines[x, 1] + lines[y, 2]-lines[y, 1]
        return (np.abs(lines[x]-lines[y]) @ [2., 1., 1.]) / np.maximum(1., h)

    def norm2(v):
        return (v*v).sum(-1)

    def contrast(x, i):
        def average(rows):
            weights = np.exp(-np.arange(len(rows))/24)
            return weights @ features[rows] / weights.sum()
        return average(x[:i][::-1][:120]), average(x[i:i+120])

    offers = []
    for a, b in combinations(paths, 2):
        x, y = paths[a], paths[b]
        _, i, j = np.intersect1d(time[x], time[y], assume_unique=True, return_indices=True)
        keep = (i >= 6) & (j >= 6) & (i <= len(x)-6) & (j <= len(y)-6)
        keep &= distance(x[i], y[j]) < .55
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        # Reduction in total squared appearance residual, without fitting centroids anew.
        s, r = prefix[a], prefix[b]
        p, q = s[i], r[j]
        gain = norm2(p+r[-1]-q)/(i+len(y)-j) + norm2(q+s[-1]-p)/(j+len(x)-i)
        gain -= norm2(s[-1])/len(x) + norm2(r[-1])/len(y)
        u, v = x[i-1], y[j-1]
        jump = distance(u, y[j])+distance(v, x[i])-distance(u, x[i])-distance(v, y[j])
        gain -= 4*jump
        k = gain.argmax()
        surplus = gain[k] - .003*(len(x)+len(y))
        if surplus <= 0:
            continue
        # The local contrast between the pair must also reverse at the proposed time.
        p, q = contrast(x, i[k])
        r, s = contrast(y, j[k])
        if (p-r) @ (s-q) > 0:
            offers.append((surplus, time[x[i[k]]], a, b))

    if not offers:
        return pred
    busy = set()
    result = pred.copy()
    for _, start, a, b in sorted(offers, reverse=True):
        if a in busy or b in busy:
            continue
        suffix = time >= start
        result[suffix & (identities == a), 5] = b
        result[suffix & (identities == b), 5] = a
        busy.update((a, b))
    return result


def _join(pred, features):
    ids, index = np.unique(pred[:, 5], return_inverse=True)
    if len(ids) < 2:
        return pred
    paths = [np.flatnonzero(index == i) for i in range(len(ids))]
    means = np.stack([features[x].mean(0) for x in paths])
    means /= np.maximum(1e-8, np.linalg.norm(means, axis=1, keepdims=True))
    similarity = means @ means.T
    typical = np.median(similarity[~np.eye(len(ids), dtype=bool)])
    line = np.column_stack(((pred[:, 1]+pred[:, 3])/2, pred[:, 2], pred[:, 4]))
    starts = [x[0] for x in paths]
    ends = [x[-1] for x in paths]
    gap = pred[starts, 0][None, :] - pred[ends, 0][:, None]
    first, last = line[starts], line[ends]
    h = first[:, 2]-first[:, 1]
    k = last[:, 2]-last[:, 1]
    travel = (np.abs(last[:, None]-first) @ [2., 1., 1.]) / np.maximum(1, h+k[:, None])
    proximity = np.exp(-travel/(.4+.05*np.maximum(gap, 0)))
    # Uniforms make a fixed similarity threshold unreliable. Compare with this clip.
    value = similarity - typical - .065 + .1*proximity
    size = np.bincount(index)
    eligible = (gap > 0) & (gap <= 300) & (np.minimum(size[:, None], size) >= 3)
    value = np.where(eligible, np.maximum(0, value), 0)
    i, j = linear_sum_assignment(-value)
    roots = ids.copy()
    # Every edge runs forward in time, so earlier paths already have their final ID.
    for a, b in sorted(zip(i, j), key=lambda pair: starts[pair[0]]):
        if value[a, b] > 0:
            roots[b] = roots[a]
    result = pred.copy()
    result[:, 5] = roots[index]
    return result


def track(frames, *, calibrate=False, recheck=False):
    """A2 uses both defaults. The latest development version enables both flags."""
    tracker = Centerline()
    rows, embeddings = [], []
    for t, (d, e) in enumerate(frames):
        d = np.asarray(d, dtype=float).reshape(-1, 5)
        e = np.asarray(e, dtype=np.float32)
        if e.ndim != 2 or not e.shape[1]:
            raise ValueError("Expected a nonempty feature dimension")
        selected = tracker.step(d, e)
        if not len(selected):
            continue
        # Centerline publishes measured coordinates. Keep their descriptors aligned.
        delta = np.abs(selected[:, None, :4]-d[:, :4]).max(2)
        rows.append(np.column_stack((np.full(len(selected), t), selected)))
        embeddings.append(e[delta.argmin(1)])
    if not rows:
        return np.empty((0, 6))
    pred, features = np.vstack(rows), np.vstack(embeddings)
    scatter = _scatter_features(features) if calibrate else features

    def untangle(paths):
        # Every exchange improves the sum of appearance and motion scores.
        while True:
            changed = _exchange(paths, features, scatter)
            if changed is paths:
                return paths
            paths = changed

    clean = untangle(pred)
    joined = _join(clean, features)
    # A newly joined path changes the evidence on both sides of an old crossing.
    if recheck and not np.array_equal(joined[:, 5], clean[:, 5]):
        return untangle(joined)
    return joined
