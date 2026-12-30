"""Offline monocular pose from sparse keyframe maps and local image measurements."""

from pathlib import Path
import time
import numpy as np
import cv2
from features import sift
from reconstruct import solve, fill
from geometry import norm

from bundle import adjust


def project(X, K, R, C):
    q = ((X - C) @ R) @ K.T
    return q[:, :2] / np.maximum(q[:, 2:], 1e-8)


def track(gray, a, i, p, X, pred):
    ok = (
        np.isfinite(p[:, 0]) & (pred > 1).all(1) & (pred < np.array(gray[i].shape[::-1]) - 2).all(1)
    )
    if not ok.any():
        return np.empty(0, int), p[:0]
    # Track one landmark near the centre of each LK-sized patch.
    ids = np.flatnonzero(ok)
    cell = pred[ids] / 15
    order = norm(cell - np.floor(cell) - 0.5).argsort()
    grid = cell[order].astype(int)
    key = grid[:, 0] + (gray[i].shape[1] // 15 + 1) * grid[:, 1]
    selected = np.unique(key, return_index=True)[1]
    ok = ids[order[selected]]
    u = np.ascontiguousarray(p[ok], np.float32)
    v = np.ascontiguousarray(pred[ok], np.float32)
    kw = dict(winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    y, s, c = cv2.calcOpticalFlowPyrLK(gray[a], gray[i], u, v, **kw)
    z, b, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[a], y, u.copy(), **kw)
    good = (s & b).ravel().astype(bool) & (norm(z - u) < 1) & (c.ravel() < 22)
    return ok[good], y[good].astype(float)


def rescue(X, uv, K, R, C, span):
    # Only rescue large errors before the joint pose and structure update.
    if len(X) < 8 or np.median(norm(project(X, K, R, C) - uv)) <= 4:
        return R, C
    ok, w, t, inliers = cv2.solvePnPRansac(
        X,
        uv,
        K,
        None,
        iterationsCount=80,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or len(inliers) < 8:
        return R, C
    # Minimize reprojection error on the consensus before accepting a rescue.
    j = inliers.ravel()
    w, t = cv2.solvePnPRefineLM(X[j], uv[j], K, None, w, t)
    q = cv2.Rodrigues(w)[0].T
    h = -q @ t.ravel()
    # A rescue farther than half the anchor separation is less trustworthy
    # than leaving the pose to the joint optimizer.
    return (q, h) if norm(h - C) <= span else (R, C)


def recover(rgb, calibration=None, *, gap):
    """Estimate c2w rotations and camera centres from a calibrated or raw RGB sequence.
    Use gap=4 at full rate or gap=2 for the benchmark's half-rate input.
    A supplied K refers to the already rectified and cropped images.
    The returned structure is in arbitrary monocular units.
    """
    h, w = rgb[0].shape
    keys = np.unique(np.r_[np.arange(0, len(rgb), gap), len(rgb) - 1])
    start = time.monotonic()
    p = sift(rgb[keys], [])
    from patch import align
    p = align(p, rgb[keys])
    match = time.monotonic()
    from exposure import velocities
    model = solve(p, w, h, calibration, scan=velocities(rgb,keys))
    K = model.calibration
    solved = time.monotonic()
    R, C = fill(keys, model.rotation, model.center)
    X = model.points
    obs = p.subset(cols=model.tracks)
    gray = rgb
    # Rows stay in frame order, then landmark order. Store only visible pairs.
    rows = [None]*len(rgb)
    for j,i in enumerate(keys):
        measurements=obs[j][0]
        visible=np.flatnonzero(np.isfinite(measurements[:,0]))
        rows[i]=visible,measurements[visible]
    for j, (a, b) in enumerate(zip(keys, keys[1:])):
        if Path("STOP").exists():
            raise SystemExit(130)
        for i in range(a + 1, b):
            pred = project(X, K, R[i], C[i])
            pairs = [track(gray, k, i, obs[l][0], X, pred) for l, k in [(j, a), (j + 1, b)]]
            ids, y = map(np.concatenate, zip(*pairs))
            xyz = X[ids]
            # Write one observation per landmark even when it is visible from both anchors.
            visible,inv,count=np.unique(ids,return_inverse=True,return_counts=True)
            total=np.zeros((len(visible),2))
            np.add.at(total,inv,y)
            rows[i]=visible,total/count[:,None]
            # Readout is measured in keyframe intervals.
            drift = project(xyz, K, R[b], C[b]) - project(xyz, K, R[a], C[a])
            y -= model.readout * ((y[:, 1:] + 0.5) / h - 0.5) * drift
            R[i], C[i] = rescue(xyz, y, K, R[i], C[i], 0.5 * norm(C[b] - C[a]))
    sizes=[len(indices) for indices,_ in rows]
    t=np.repeat(np.arange(len(rows)),sizes)
    k,xy=map(np.concatenate,zip(*rows))
    full=t,k,xy
    del rows
    dt = np.median(np.diff(keys))
    R, C, X, readout = adjust(
        full,
        K,
        R,
        C,
        X,
        steps=2,
        strength=10.0,
        height=h,
        grouped=True,
        freeze=True,
        warm=dt * model.readout,
        readout_limit=1.0,
    )
    from bundle import row_flow

    centered = xy - readout * row_flow(
        full, t, k, K.diagonal()[:2], R, C, X, h, np.arange(len(R))
    )
    z = np.einsum("ni,nij->nj", X[k] - C[t], R[t])
    uv = z[:, :2] / np.maximum(z[:, 2:], 1e-8) * K.diagonal()[:2] + K[:2, 2]
    support = np.bincount(t[norm(uv - centered) < 3.0], minlength=len(rgb))
    print("stages", match - start, solved - match, time.monotonic() - solved, flush=True)
    return dict(
        rotation=R,
        center=C,
        points=X,
        keyframes=keys,
        support=support,
        calibration=K,
        tracks=model.tracks,
        readout=readout / dt,
    )
