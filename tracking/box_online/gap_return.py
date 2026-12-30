"""Online box tracking. Only reconsider identities at a missed detection."""
import numpy as np
from adaptive_segment import AdaptiveSegment


class GapReturn(AdaptiveSegment):
    def __init__(self):
        super().__init__()
        self.pairs = {}

    def step(self, boxes, features=None):
        # AdaptiveSegment builds new arrays each frame. Keep the pre-gap state.
        ids, line, speed, age = self.ids, self.line, self.speed, self.age
        out = super().step(boxes, features)
        lost = self.ids[self.age == 1]
        if not self.pairs and not lost.size:
            return out

        live = {k: i for i, k in enumerate(self.ids)}
        busy = set()
        for (a, b), (start, x, u) in list(self.pairs.items()):
            dt = self.frame - start
            if dt > 10 or a not in live or b not in live:
                del self.pairs[a, b]
                continue
            busy.update((a, b))
            i, j = live[a], live[b]
            if self.age[i] or self.age[j]:
                continue
            y = self.line[i] - self.line[j]
            v = self.speed[i] - self.speed[j]
            # The pair has separated on the original sides, but projecting
            # backwards puts them on opposite sides. Require a velocity reversal.
            reversed_motion = 4 * (u @ v) < -(u @ u + v @ v)
            if reversed_motion and y @ y >= x @ x and 0 < x @ y < dt * (x @ v):
                self.ids[i], self.ids[j] = b, a
                left, right = out[:, 4] == a, out[:, 4] == b
                out[left, 4], out[right, 4] = b, a
                del self.pairs[a, b]

        for a in lost:
            if a in busy:
                continue
            i = np.flatnonzero(ids == a)[0]
            distance = np.linalg.norm(line - line[i], axis=1)
            distance[age != 0] = distance[i] = np.inf
            j = distance.argmin()
            b = ids[j]
            if b in busy or distance[j] > .32 * (line[i, 2] - line[i, 1]):
                continue
            self.pairs[a, b] = (self.frame - 1, line[i] - line[j], speed[i] - speed[j])
            busy.update((a, b))
        return out
