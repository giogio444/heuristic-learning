"""Causal box-only crossing correction. One Departure instance per video.

Call step(boxes) like AdaptiveSegment. Published identities never change.
The method may exchange two labels at the frame when a pair separates.
"""
import numpy as np
from adaptive_segment import AdaptiveSegment


def prefers_exchange(x, y):
    # Exchanging labels negates a relative displacement or velocity.
    return ((x + y)**2).sum() < .4 * ((x - y)**2).sum()


class Departure(AdaptiveSegment):
    def __init__(self):
        super().__init__()
        self.pending = {}
        self.rest = {}

    def step(self, boxes, features=None):
        out = super().step(boxes, features)
        t = self.frame
        live = {k: i for i, k in enumerate(self.ids)}
        busy = set()
        for pair, (start, before, velocity, height) in list(self.pending.items()):
            a, b = pair
            dt = t - start
            if dt > 14 or a not in live or b not in live:
                del self.pending[pair]
                continue
            busy.update(pair)
            i, j = live[a], live[b]
            if dt < 3 or self.age[i] or self.age[j]:
                continue
            after = self.line[i] - self.line[j]
            if dt < 10 and np.abs(after) @ [2., 1., 1.] < .8 * height:
                continue
            speed = self.speed[i] - self.speed[j]
            if (prefers_exchange(before + dt * velocity, after)
                    and prefers_exchange(after - dt * speed, before)
                    and prefers_exchange(velocity, speed)):
                self.ids[i], self.ids[j] = b, a
                first, second = out[:, 4] == a, out[:, 4] == b
                out[first, 4], out[second, 4] = b, a
            self.rest[a] = self.rest[b] = t + 8
            del self.pending[pair]

        # At most one open encounter per identity. Expire old cooldowns.
        self.rest = {k: end for k, end in self.rest.items() if end >= t}
        free = np.flatnonzero((self.hits >= 5) & (self.age == 0))
        if len(free) < 2:
            return out
        z = self.line[free]
        h = np.maximum(1, z[:, 2] - z[:, 1])
        distance = (np.abs(z[:, None] - z) @ [2., 1., 1.]) / (h[:, None] + h)
        for p, q in zip(*np.nonzero(np.triu(distance < .32, 1))):
            i, j = free[p], free[q]
            a, b = self.ids[i], self.ids[j]
            if a in busy or b in busy or a in self.rest or b in self.rest:
                continue
            self.pending[a, b] = (t, z[p] - z[q], self.speed[i] - self.speed[j], .5 * (h[p] + h[q]))
            busy.update((a, b))
        return out
