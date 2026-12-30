"""Online identity tracking with one body line and one appearance vector per person.

Create a Centerline instance for each video. Call step(boxes, features) exactly
once per frame, including empty frames. Boxes have columns x1,y1,x2,y2,score.
Use L2-normalized descriptors with one row per box, or omit them for all frames.
Output columns are x1,y1,x2,y2,track_id. An output is never revised.

Set confirm_appearance=True to let a newborn prove it can follow the motion
before its stored appearance competes against established identities.
Dependencies: NumPy and SciPy. No detector, model weights or evaluation data.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class Centerline:
    def __init__(self, *, confirm_appearance=False):
        self.confirm_appearance = confirm_appearance
        self.frame = self.count = 0
        self.line = np.empty((0, 3))        # horizontal centre, top, bottom
        self.velocity = np.empty((0, 2))
        self.memory = None
        self.missed = self.ids = self.hits = np.empty(0, int)

    def _predict(self):
        alive = (self.missed <= 30) & ((self.missed == 0) | (self.hits >= 2))
        self.line, self.velocity, self.memory, self.missed, self.ids, self.hits = [
            field[alive] for field in (self.line, self.velocity, self.memory,
                                       self.missed, self.ids, self.hits)]
        self.velocity[self.missed > 0] *= .72
        self.line[:, 0] += self.velocity[:, 0]
        self.line[:, 1:] += self.velocity[:, 1:]

    def _associate(self, z, score, features):
        # Distances in body heights. Changes of arm span do not move the edges we use.
        h = np.maximum(1, self.line[:, 2] - self.line[:, 1])[:, None]
        k = np.maximum(1, z[:, 2] - z[:, 1])
        dx, top, bottom = np.abs(self.line[:, None] - z).transpose(2, 0, 1)
        distance = (2 * dx + top + bottom) / (h + k)
        age = self.missed[:, None]
        proximity = np.exp(-distance / (.4 + .045 * np.minimum(8, age)))
        appearance = 2.5 * (self.memory @ features.T - .65) if features.shape[1] else 0.
        # A one-frame memory can steal an established ID by matching a recent duplicate.
        if self.confirm_appearance and self.frame > 2 and features.shape[1]:
            appearance[self.hits == 1] = 0
        evidence = proximity + appearance - .6 * np.abs(np.log(h / k)) + 1.1 * score - .9675
        evidence += .22 * ((age == 0) & (self.hits[:, None] >= 2)) - .05 * np.minimum(age, 4)
        # Weak boxes can continue a nearby path but cannot revive a missing person.
        weak = (score < .55) & ((age > 0) | (distance > .4))
        evidence[(distance > 1.1 + .1 * age) | (score < .1) | weak] = 0
        np.maximum(evidence, 0, out=evidence)
        i, j = linear_sum_assignment(-evidence)
        chosen = evidence[i, j] > 0
        i, j = i[chosen], j[chosen]

        # A rival can be another observation of this path or another path for this box.
        wins = evidence[i, j]
        evidence[i, j] = 0
        rival = np.maximum(evidence.max(0, initial=0)[j], evidence.max(1, initial=0)[i])
        trust = np.clip((wins - rival) / .2, .2, 1) * np.minimum(1, score[j] / .6)
        trust *= np.clip(2 * proximity[i, j], .2, 1)
        return i, j, trust[:, None]

    def _start(self, z, features):
        n = len(z)
        ids = self.count + np.arange(1, n + 1)
        self.count += n
        self.ids = np.r_[self.ids, ids]
        self.missed = np.r_[self.missed, np.zeros(n, int)]
        self.hits = np.r_[self.hits, np.ones(n, int)]
        self.line = np.vstack((self.line, z))
        self.velocity = np.vstack((self.velocity, np.zeros((n, 2))))
        self.memory = np.vstack((self.memory, features))
        return ids

    def step(self, boxes, features=None):
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 5)
        if features is None:
            features = np.empty((len(boxes), 0), np.float32)
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or len(features) != len(boxes):
            raise ValueError("Expected a feature matrix with one row per box")
        if self.memory is None:
            self.memory = np.empty((0, features.shape[1]), np.float32)
        if self.memory.shape[1] != features.shape[1]:
            raise ValueError("Keep descriptor dimension fixed within a sequence")

        self.frame += 1
        self._predict()
        z = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1], boxes[:, 3]))
        i, j, w = self._associate(z, boxes[:, 4], features)
        delta = z[j] - self.line[i]
        shift = np.column_stack((delta[:, 0], delta[:, 1:].mean(1)))
        self.velocity[i] += .28 * w * shift / (self.missed[i, None] + 1)
        self.line[i] += .7 * w * delta
        self.memory[i] += .08 * w * features[j]
        self.memory[i] /= np.maximum(1e-8, np.linalg.norm(self.memory[i], axis=1, keepdims=True))
        self.missed += 1
        self.missed[i] = 0
        self.hits[i] += 1
        result = np.column_stack((boxes[j, :4], self.ids[i]))
        new = boxes[:, 4] >= .85
        new[j] = False
        if new.any():
            ids = self._start(z[new], features[new])
            # After start-up, require a second observation before publishing an ID.
            if self.frame <= 2:
                result = np.vstack((result, np.column_stack((boxes[new, :4], ids))))
        return result
