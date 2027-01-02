"""A causal tracker using only detections, NumPy, and SciPy.

Create one AdaptiveSegment per video. Pass [left, top, right, bottom, confidence] rows
to step once per frame, even on empty frames. The result contains the same
coordinates followed by an integer-valued identity. No past row is revised.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class AdaptiveSegment:
    def __init__(self):
        self.frame = self.count = 0
        self.ceiling = None
        self.line = self.speed = np.empty((0, 3))
        self.ids = self.age = self.hits = np.empty(0, int)

    def _project(self, z):
        # After a gap the next position can lie anywhere on a bounded segment.
        # The state itself stays at the last observation until a match is made.
        start = self.line[:, None]
        step = self.speed[:, None] * np.minimum(8, self.age + 1)[:, None, None]
        # A fresh track always takes the endpoint. For large match grids,
        # only project rows with a gap; keep the dense path for small grids
        # where gathering and scattering rows costs more than it saves.
        if len(start) * len(z) >= 1024:
            gap = self.age != 0
            if not gap.any():
                return np.broadcast_to(start + step, (len(start), len(z), 3))
            if np.count_nonzero(gap) * 2 < len(start):
                near = np.broadcast_to(start + step, (len(start), len(z), 3)).copy()
                a, b = start[gap], step[gap]
                t = ((z - a) * b).sum(2) / np.maximum(1, (b * b).sum(2))
                near[gap] = a + np.clip(t, 0, 1)[:, :, None] * b
                return near
        fraction = ((z - start) * step).sum(2) / np.maximum(1, (step * step).sum(2))
        fraction = np.where(self.age[:, None] == 0, 1, np.clip(fraction, 0, 1))
        return start + fraction[:, :, None] * step

    def _match(self, z, score):
        near = self._project(z)
        h = np.maximum(1, self.line[:, 2] - self.line[:, 1])[:, None]
        k = np.maximum(1, z[:, 2] - z[:, 1])
        gap = self.age[:, None]
        distance = (np.abs(near - z) @ [2., 1., 1.]) / (h + k)
        proximity = np.exp(-distance / (.4 + .045 * np.minimum(gap, 8)))
        value = proximity + 1.1 * score - .9675
        value -= .6 * np.abs(np.log(h / k))
        value += .22 * ((gap == 0) & (self.hits[:, None] >= 2))
        value -= .05 * np.minimum(gap, 4)
        weak = (score < .55) & ((gap > 0) | (distance > .4))
        value[(distance > 1.1 + .1 * gap) | (score < .1) | weak] = 0
        np.maximum(value, 0, out=value)
        i, j = linear_sum_assignment(-value)
        keep = value[i, j] > 0
        i, j = i[keep], j[keep]

        # Ambiguous measurements get less influence over future motion.
        wins = value[i, j]
        value[i, j] = 0
        rival = np.maximum(value.max(0, initial=0)[j], value.max(1, initial=0)[i])
        trust = np.clip((wins - rival) / .2, .2, 1) * np.minimum(1, score[j] / .6)
        return i, j, near[i, j], trust[:, None]

    def _start(self, z):
        n = len(z)
        ids = self.count + np.arange(1, n + 1)
        self.count += n
        self.ids = np.r_[self.ids, ids]
        self.age = np.r_[self.age, np.zeros(n, int)]
        self.hits = np.r_[self.hits, np.ones(n, int)]
        self.line = np.vstack((self.line, z))
        self.speed = np.vstack((self.speed, np.zeros_like(z)))
        return ids

    def step(self, boxes, features=None):
        if features is not None:
            raise ValueError("AdaptiveSegment accepts boxes only")
        d = np.asarray(boxes, dtype=float).reshape(-1, 5)
        self.frame += 1
        live = (self.age <= 30) & ((self.age == 0) | (self.hits >= 2))
        self.line, self.speed, self.ids, self.age, self.hits = [
            x[live] for x in (self.line, self.speed, self.ids, self.age, self.hits)]
        z = np.column_stack(((d[:, 0] + d[:, 2]) / 2, d[:, 1], d[:, 3]))
        i, j, near, trust = self._match(z, d[:, 4])
        correction = (z[j] - near) * trust
        self.line[i] = near + .7 * correction
        correction[:, 1:] = correction[:, 1:].mean(1, keepdims=True)
        self.speed[i] += .28 * correction / (1 + self.age[i, None])
        self.age += 1
        self.age[i] = 0
        self.hits[i] += 1
        out = np.column_stack((d[j, :4], self.ids[i]))
        # Measure score shortfall from one relative to a typical clear observation.
        # The average skips empty frames. A high threshold keeps duplicate births rare.
        if not len(d):
            return out
        peak = d[:, 4].max()
        if self.ceiling is None:
            self.ceiling = peak
        self.ceiling += (peak - self.ceiling) / 20
        threshold = min(.85, max(.55, 1 - 2.5 * (1 - self.ceiling)))
        new = d[:, 4] >= threshold
        new[j] = False
        if new.any():
            ids = self._start(z[new])
            if self.frame <= 2:
                out = np.vstack((out, np.column_stack((d[new, :4], ids))))
        return out
