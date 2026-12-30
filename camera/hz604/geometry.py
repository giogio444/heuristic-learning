"""Two-view bootstrap followed by resection. Every input is observable."""

import cv2
import numpy as np

cv2.setNumThreads(1)
norm = lambda x: np.linalg.norm(x, axis=-1)


def bootstrap(p, K, keep, far=50):
    ids = np.flatnonzero(keep & np.isfinite(p[[0, -1], :, 0]).all(0))
    if len(ids) < 10:
        raise ValueError("few-pairs")
    u, v = np.ascontiguousarray(p[[0, -1]][:, ids])
    E, m = cv2.findEssentialMat(
        u, v, K, method=cv2.RANSAC, prob=0.999, threshold=1.1, maxIters=1000
    )
    if E is None:
        raise ValueError("essential")
    _, r, t, m, _ = cv2.recoverPose(E[:3], u, v, K, distanceThresh=far, mask=m)
    P = K @ np.eye(3, 4)
    Q = K @ np.c_[r, t]
    h = cv2.triangulatePoints(P, Q, u.T, v.T)
    good = (m.ravel() > 0) & (np.abs(h[3]) > 1e-9)
    if good.sum() < 8:
        raise ValueError("cheirality")
    X = (h[:3, good] / h[3:, good]).T.copy()
    return ids[good], X


def resect(p, K, ids, X):
    rotations, centers = [], []
    for view in p[:, ids]:
        vis = np.isfinite(view[:, 0])
        if vis.sum() < 6:
            raise ValueError("few-pnp")
        ok, w, t, inl = cv2.solvePnPRansac(
            X[vis],
            view[vis],
            K,
            None,
            iterationsCount=120,
            reprojectionError=2.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inl is None or len(inl) < 6:
            raise ValueError("pnp")
        idx = np.flatnonzero(vis)[inl.ravel()]
        w, t = cv2.solvePnPRefineLM(X[idx], view[idx], K, None, w, t)
        R = cv2.Rodrigues(w)[0].T
        rotations.append(R)
        centers.append(-R @ t.ravel())
    return np.array(rotations), np.array(centers)


def verify(p, K, R, C, minimum=5, strict=False, gate=2.5):
    if hasattr(p, "edges"):
        t,k,u=p.edges()
    else:
        t, k = np.nonzero(np.isfinite(p[..., 0]))
        u = p[t, k]
    n = p.shape[1]

    def total(a):
        return np.column_stack([np.bincount(k, weights=y, minlength=n) for y in a.T])

    # Intersect rays by summing perpendicular projections onto each ray's normal plane.
    ray = np.c_[u, np.ones(len(u))] @ np.linalg.inv(K).T
    v = np.einsum("nij,nj->ni", R[t], ray)
    v /= norm(v)[:, None]
    A = np.eye(3) - v[:, :, None] * v[:, None, :]
    for _ in range(1 + int(strict)):
        rhs = total(np.einsum("nij,nj->ni", A, C[t]))
        M = total(A.reshape(-1, 9)).reshape(n, 3, 3)
        X = np.linalg.solve(M + 1e-9 * np.eye(3), rhs[..., None])[..., 0]
        q = np.einsum("ni,nij->nj", X[k] - C[t], R[t]) @ K.T
        front = q[:, 2] > 0
        err = norm(q[:, :2] / np.maximum(1e-10, q[:, 2:]) - u)
        close = err < gate
        if strict:
            A = A / (1 + (err[:, None, None] / 2.5) ** 2)
    count = np.bincount(k, minlength=n)
    keep = np.bincount(k[close], minlength=n) >= np.maximum(minimum, 0.65 * count)
    if strict:
        keep[k[~front]] = False
    return keep, X


def area(p, idx):
    pts = p[0, idx]
    pts = pts[np.isfinite(pts[:, 0])]
    return cv2.contourArea(cv2.convexHull(pts.astype(np.float32))) if len(pts) > 2 else 0.0


def advance(p, K, R, C, done):
    i, j = max(
        (
            (a, b)
            for a in np.flatnonzero(done)
            for b in [a - 1, a + 1]
            if 0 <= b < len(p) and not done[b]
        ),
        key=lambda ab: np.isfinite(p[list(ab), :, 0]).all(0).sum(),
    )
    mask = np.isfinite(p[[i, j], :, 0]).all(0)
    if mask.sum() < 8:
        raise ValueError("broken-tracks")
    rays = np.concatenate([p[[i, j]][:, mask], np.ones((2, mask.sum(), 1))], 2) @ np.linalg.inv(K).T
    a, b = rays / np.linalg.norm(rays, axis=2, keepdims=True)
    weight = np.ones(len(a))
    for radius in [20, 8, 3, 2]:
        U, _, V = np.linalg.svd((a.T * weight) @ b)
        U[:, -1] *= np.linalg.det(U @ V)
        Q = U @ V
        err = np.linalg.norm(a - b @ Q.T, axis=1) * K[0, 0]
        weight = 1 / (1 + (err / radius) ** 2)
    R[j], C[j] = R[i] @ Q, C[i]
    h = 2 * i - j
    if 0 <= h < len(p) and done[h]:
        C[j] += C[i] - C[h]
    done[j] = True


def grow(p, K, i, j, keep):
    ids, X = bootstrap(p[[i, j]], K, keep, 500)
    T = len(p)
    R, C = np.empty((T, 3, 3)), np.empty((T, 3))
    # Grow by the best supported views. Rebuild before enough tracks disappear.
    done = np.zeros(T, bool)
    while not done.all():
        support = np.isfinite(p[:, ids, 0]).sum(1)
        todo = np.flatnonzero(~done & (support >= 8))
        for t in todo:
            try:
                rot, pos = resect(p[[t]], K, ids, X)
                R[t], C[t], done[t] = rot[0], pos[0], True
            except (ValueError, cv2.error):
                pass
        if not done[todo].any() and done.sum() >= 3:
            advance(p, K, R, C, done)
        elif not done[todo].any() or done.sum() < 3:
            raise ValueError("lost")
        ok, points = verify(p[done], K, R[done], C[done], 2)
        ids = np.flatnonzero(ok)
        X = points[ok]
    return R, C, ok, points
