"""Align gauge by shared orientation and map depth on overlapping frames."""

import numpy as np
from geometry import norm


def polar(m):
    u, _, v = np.linalg.svd(m)
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def stitch(maps, p):
    T = maps[-1][0] + len(maps[-1][1])
    R, C, w = np.zeros((T, 3, 3)), np.zeros((T, 3)), np.zeros(T)
    # Only the previous window can overlap future frames. Keep earlier
    # depths at a shared pixel until a newer valid measurement replaces them.
    D = np.full((len(maps[0][1]), p.shape[1]), np.nan)
    scales, prev = [], 0
    for i, r, c, ids, X in maps:
        if i > prev:
            shift = i - prev
            D[:-shift] = D[shift:]
            D[-shift:] = np.nan
        prev = i
        depth = ((X - c[:, None]) @ r)[..., 2]
        seg = slice(i, i + len(r))
        # On long clips, select the local tracks before expanding sparse pixels.
        if hasattr(p, "subset") and p.shape[1] > 8 * len(ids):
            visible = np.isfinite(p.subset(rows=seg, cols=ids)[:][..., 0])
        else:
            visible = np.isfinite(p[seg][:, ids, 0])
        d = np.where(visible & (depth > 0), depth, np.nan)
        seen = w[seg] > 0
        if seen.any():
            old = polar(R[seg][seen])
            Q = polar((old @ r[seen].transpose(0, 2, 1)).sum(0))
            r, c = Q @ r, c @ Q.T
            a = C[seg][seen] / w[seg][seen, None]
            x, y = c[seen] - c[seen].mean(0), a - a.mean(0)
            scale = norm(y).sum() / max(1e-9, norm(x).sum())
            ratios = D[:, ids][seen] / d[seen]
            if np.isfinite(ratios).sum() > 20:
                scale = np.nanmedian(ratios)
            c = (c - c[seen].mean(0)) * scale + a.mean(0)
        else:
            scale = 1 / np.nanmedian(d)
            c = c * scale
        scales.append(scale)
        weight = np.hanning(len(r) + 2)[1:-1]
        R[seg] += weight[:, None, None] * r
        C[seg] += weight[:, None] * c
        w[seg] += weight
        D[:, ids] = np.where(np.isfinite(d), d * scale, D[:, ids])
    return polar(R), C / w[:, None], scales
