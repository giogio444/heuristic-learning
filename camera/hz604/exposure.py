"""Estimate shutter shear with observations one frame from each keyframe."""
import cv2
import numpy as np


def velocities(gray, keys):
    def selected(indices):
        frames = keys[indices]
        gap = np.median(np.diff(frames))

        def scan(t, xy, drift):
            bounds = np.searchsorted(t, np.arange(len(frames) + 1))
            for i, frame in enumerate(frames):
                region = slice(bounds[i], bounds[i + 1])
                if frame == 0 or frame == len(gray) - 1 or region.start == region.stop:
                    continue
                u = np.ascontiguousarray(xy[region], dtype=np.float32)

                def follow(other):
                    v, ok, e = cv2.calcOpticalFlowPyrLK(
                        gray[frame], gray[other], u, None, winSize=(15, 15), maxLevel=2
                    )
                    return v, (ok.ravel() == 1) & (e.ravel() < 22)

                a, left = follow(frame - 1)
                b, right = follow(frame + 1)
                valid = left & right
                row = (u[:, 1:] + .5) / gray.shape[1] - .5
                shift = .5 * gap * row * (b - a)
                drift[region][valid] = shift[valid]
            return drift

        return scan

    return selected
