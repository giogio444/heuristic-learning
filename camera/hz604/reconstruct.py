"""Calibrated and unknown-focal monocular SfM. Inputs never include a pose."""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from geometry import resect, grow, verify, norm, area
from bundle import adjust, row_flow
from stitch import stitch
from features import focal_from_tracks


@dataclass
class Map:
    rotation: np.ndarray
    center: np.ndarray
    points: np.ndarray
    tracks: np.ndarray
    calibration: np.ndarray
    interpolated: np.ndarray
    readout: float = 0.0

    def save(self, prefix, timestamps=None):
        if timestamps is None:
            timestamps = np.arange(len(self.center))
        q = Rotation.from_matrix(self.rotation).as_quat()
        np.savetxt(str(prefix) + ".txt", np.c_[timestamps, self.center, q], fmt="%.10g")
        np.savez_compressed(str(prefix) + ".npz", **vars(self))


def observed(p):
    ix = np.flatnonzero(np.diff(p.index.indptr) >= 8)
    if not len(ix) or ix[0] != 0 or ix[-1] != len(p) - 1:
        return np.arange(len(p))
    # Only interpolate when the two observed sides are geometrically linked.
    for i, j in zip(ix, ix[1:]):
        if j - i > 3 and (np.isfinite(p[[i,j]][:,:,0].sum(0)).sum() < 12 or j - i > 8):
            raise ValueError("unsupported gap")
    return ix


def fill(ix, R, C):
    t = np.arange(ix[-1] + 1)
    if len(t) == len(ix):
        return R, C
    return Slerp(ix, Rotation.from_matrix(R))(t).as_matrix(), np.stack(
        [np.interp(t, ix, x) for x in C.T], 1
    )


def select(p, K, pairs=None):
    best = None
    cv2.setRNGSeed(47)
    end = len(p) - 1
    for i, j in pairs or [
        (0, end),
        (end // 4, 3 * end // 4),
        (0, end // 2),
        (end // 2, end),
        (3 * end // 8, 5 * end // 8),
    ]:
        keep = norm(p[j] - p[i]) > 2
        if keep.sum() < 12:
            continue
        try:
            R, C, _, _ = grow(p, K, i, j, keep)
            ok, X = verify(p, K, R, C, 3)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
        if ok.sum() < 10:
            continue
        coverage = np.mean([area(frame[None], ok) for frame in p])
        jump = norm(np.diff(R, axis=0).reshape(-1, 9)).max()
        weight = np.sqrt(ok.sum())
        score = coverage * weight / (1 + (jump / 0.35) ** 2)
        if best is None or score > best[0]:
            best = score, R, C, ok, X[ok]
    return best


def baseline(p, K):
    """Estimate parallax left after fitting a pure rotation to each pair of rays."""
    m = np.linalg.inv(K)
    errors = []
    for i in range(0, len(p) - 8, 8):
        pts = p[[i, i + 8]]
        both = np.isfinite(pts[:, :, 0]).all(0)
        if both.sum() < 12:
            continue
        rays = np.concatenate((pts[:, both], np.ones((2, both.sum(), 1))), 2) @ m.T
        a, b = rays / norm(rays)[..., None]
        weight = np.ones(len(a))
        for radius in (8.0, 2.5, 2.5, 2.5):
            u, _, v = np.linalg.svd((a.T * weight) @ b)
            u[:, -1] *= np.linalg.det(u @ v)
            err = K[0, 0] * norm(a @ u @ v - b)
            weight = 1 / (1 + (err / radius) ** 2)
        errors.append(np.median(err))
    return np.median(errors) if errors else np.inf


def windows(p, K, height, clock):
    span = 16 if len(p) >= 33 and baseline(p, K) < 2.5 else 8
    length = min(len(p), 2 * span + 1)
    starts = (
        np.linspace(0, len(p) - length, 1 + int(np.ceil((len(p) - length) / span)))
        .round()
        .astype(int)
    )
    for i in starts:
        block = p[i : i + length]
        use = np.flatnonzero(np.isfinite(block[..., 0]).sum(0) >= 3)
        best = select(block[:, use], K)
        if best is None:
            # A stationary foreground can monopolize shared pixels at fixed offsets.
            # Only then try the remaining temporally separated pairs.
            times = np.linspace(0, length - 1, 5).round().astype(int)
            pairs = [(a, b) for a in times for b in times if 0 < b - a < length // 2]
            best = select(block[:, use], K, pairs)
            if best is None:
                raise ValueError(f"No supported world in window at frame {i}")
        _, R, C, ok, X = best
        ids = use[ok]
        R, C, X, _ = adjust(
            block[:, ids],
            K,
            R,
            C,
            X,
            height=height,
            strength=10.0,
            timestamps=clock[i : i + length],
        )
        yield i, R, C, ids, X


def repair(p, K, maps):
    """A neighbouring map can resect a weak block into its own reference frame."""

    def parallax(C, X):
        spread = np.mean(norm(C - C.mean(0)))
        depth = np.median(norm(X - C.mean(0)))
        return K[0, 0] * spread / max(depth, 1e-9)

    # Carry a reference across a run of windows, in either temporal direction.
    switched = False
    edges = [(a, a + 1) for a in range(len(maps) - 1)]
    for src, dst in edges + [(b, a) for a, b in reversed(edges)]:
        i, r, c, landmarks, xyz = maps[src]
        j, rotation, other, current, points = maps[dst]
        target = np.arange(j, j + len(r))
        off = target - i
        shared = (off >= 0) & (off < len(r))
        # Compare only shared exposure times, so acceleration alone is not a cut.
        small = parallax(c[off[shared]], xyz)
        large = parallax(other[shared], points)
        # Two rigid worlds can have similar parallax. On shared frames the
        # rotation between their coordinate systems must remain constant.
        gauge = r[off[shared]] @ rotation[shared].transpose(0, 2, 1)
        # Frobenius distance 0.2 is an angle of about eight degrees.
        conflict = np.linalg.norm(gauge[-1] - gauge[0]) > 0.2
        if large <= max(2.5, 3 * small) and not (conflict and len(landmarks) > len(current)):
            continue
        R, C = np.empty_like(r), np.empty_like(c)
        R[shared], C[shared] = r[off[shared]], c[off[shared]]
        try:
            R[~shared], C[~shared] = resect(p[target[~shared]], K, landmarks, xyz)
            ok, X = verify(p[target], K, R, C, 3)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
        if conflict and ok.sum() <= len(current):
            continue
        if ok[landmarks].sum() > max(12, len(np.intersect1d(current, landmarks))):
            maps[dst] = j, R, C, np.flatnonzero(ok), X[ok]
            switched |= bool(conflict)
    return maps, switched


def seed_map(p, K):
    """Use one connected map if camera-fixed observations dominate."""
    count = np.isfinite(p[..., 0]).sum(0)
    centre = np.nansum(p, 0) / count.clip(min=1)[:, None]
    spread = np.nansum((p - centre) ** 2, axis=(0, 2))
    moving = spread > count * 2.5**2
    if count[moving].sum() * 2 >= count.sum():
        return
    # Reconstruct from the most supported image pair at each time scale.
    ids = np.flatnonzero(moving)
    v = p[:, ids]
    pairs = []
    for gap in (8, 4, 2, 1):
        if gap < len(v):
            n = (norm(v[gap:] - v[:-gap]) > 2).sum(1)
            i = n.argmax()
            if n[i] >= 12:
                pairs.append((i, i + gap))
    if not pairs:
        return
    best = select(v, K, pairs)
    if best is None:
        return
    _, R, C, _, _ = best
    filtered = np.full_like(p, np.nan)
    filtered[:, ids] = v
    return filtered, R, C


def solve(p, width, height, calibration=None, scan=None):
    """Input is (frames, tracks, xy) with NaNs for missing pixels. Pose is camera to world."""
    if len(p) < 6:
        raise ValueError("Need at least six frames")
    ix = observed(p)
    if len(ix) != len(p):
        p = p.subset(rows=ix)
    unknown = calibration is None
    if unknown:
        f = focal_from_tracks(p, width, height)
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
    else:
        K = np.asarray(calibration, dtype=float).copy()
    switched = False
    try:
        maps = list(windows(p, K, height, ix))
    except ValueError:
        init = seed_map(p[:], K)
        if init is None:
            raise
        dense, R, C = init
        t,k=np.nonzero(np.isfinite(dense[...,0]))
        p=p.from_edges(t,k,dense[t,k],p.shape)
    else:
        maps, switched = repair(p, K, maps)
        R, C, _ = stitch(maps, p)
    ok, X = verify(p, K, R, C, 3, strict=True)
    if ok.sum() < 8:
        raise ValueError("Insufficient points for global adjustment")
    # Use the same iteration allowance to revisit landmarks after bootstrap.
    # Keep the existing graph and let shared track reliability handle outliers.
    R, C, X[ok], duration, lam = adjust(
        p.observations(ok),
        K,
        R,
        C,
        X[ok],
        steps=4,
        return_lam=True,
        grouped=True,
        strength=10.0,
        timestamps=ix,
        height=height,
    )
    result = adjust(
        p.observations(ok),
        K,
        R,
        C,
        X[ok],
        steps=8 if unknown else 6,
        lam=lam,
        calibrate=unknown,
        grouped=True,
        warm=duration,
        scan=None if scan is None else scan(ix),
        strength=10.0,
        timestamps=ix,
        height=height,
    )
    R, C, X = result[:3]
    if switched and not unknown:
        # Allow long tracks to constrain slow drift, then tighten the gate.
        for gate in (12.0, 5.0, 2.5):
            good, fresh = verify(p, K, R, C, 3, strict=True, gate=gate)
            if good.sum() < 8:
                break
            result = adjust(p.observations(good), K, R, C, fresh[good],
                            steps=10, grouped=True, strength=10., warm=result[-1],
                            lam=1e-7, scan=None if scan is None else scan(ix),
                            height=height, timestamps=ix)
            R, C, X = result[:3]
            ok = good
    if unknown:
        K[0, 0] = K[1, 1] = result[3]
    R, C = fill(ix, R, C)
    missing = np.ones(len(R), bool)
    missing[ix] = False
    return Map(R, C, X, np.flatnonzero(ok), K, missing, result[-1])
