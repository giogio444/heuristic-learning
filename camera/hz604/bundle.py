"""Robust bundle adjustment, eliminating independent 3D points by Schur."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse as sp
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve


def skew(v):
    x, y, z = v.T
    o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3)


def _jacobian(q, v, f, w):
    J = np.empty((len(q), 2, 3))
    J[:, :, :2] = np.eye(2)
    J[:, :, 2] = -v
    J *= (f / np.maximum(q[:, 2:], 1e-6))[:, :, None] * w
    A = np.concatenate([J @ -skew(q), J], axis=2)
    return J, A


def _frozen_blocks(t, m, q, v, f, w, rhs, F):
    # Accumulate contiguous chunks in observation order without allocating
    # one normal block (6x6) per observation across the entire clip.
    normal = np.zeros((m, 6, 6))
    gradient = np.zeros((m, 6, 1))
    h = None if F is None else np.zeros((m, 6, F.shape[2]))
    for start in range(0, len(t), 4096):
        seg = slice(start, start + 4096)
        _, A = _jacobian(q[seg], v[seg], f, w[seg])
        At = A.transpose(0, 2, 1)
        np.add.at(normal, t[seg], At @ A)
        np.add.at(gradient, t[seg], At @ rhs[seg])
        if F is not None:
            np.add.at(h, t[seg], At @ F[seg])
    return normal, gradient.ravel(), h


def row_flow(p, t, k, f, R, C, X, height, clock):
    """Pixel velocity times normalized row, for one complete readout interval."""

    def project(i):
        xyz = np.einsum("ij,ijk->ik", X[k] - C[i], R[i])
        return xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-6) * f

    a, b = np.maximum(t - 1, 0), np.minimum(t + 1, len(R) - 1)
    flow = (project(b) - project(a)) / (clock[b] - clock[a])[:, None]
    xy = p[2] if isinstance(p,tuple) else p[t,k]
    row = (xy[:,1:] + 0.5) / height - 0.5
    return row * np.clip(flow, -height / 2, height / 2)


def adjust(
    p,
    K,
    R,
    C,
    X,
    steps=8,
    calibrate=False,
    strength=0.0,
    order=3,
    timestamps=None,
    height=None,
    grouped=False,
    warm=None,
    lam=1e-3,
    return_lam=False,
    readout_limit=0.5,
    freeze=False,
    scan=None,
):
    f = K.diagonal()[:2].copy()
    f0 = f.copy()
    if isinstance(p,tuple):
        t,k,xy=p
    else:
        t,k=np.nonzero(np.isfinite(p[...,0]))
        xy=p[t,k]
    u = xy - K[:2, 2]
    m, n = len(R), len(X)

    clock = np.arange(m) if timestamps is None else np.asarray(timestamps)
    if not np.all(np.diff(clock) > 0):
        raise ValueError("frame times must increase")
    clock = (clock - clock[0]) / np.median(np.diff(clock))

    def difference(degree):
        dt = (clock[degree:] - clock[:-degree]) / degree
        return sp.diags([-1 / dt, 1 / dt], [0, 1], shape=(m - degree, m - degree + 1))

    D = Delta = difference(1)
    for degree in range(2, order + 1):
        Delta = difference(degree) @ Delta
    speed = D @ C
    if strength and (speed[:-1] * speed[1:]).sum() <= 0:
        strength = 0.0

    def prior(c):
        scale = max(1e-12, np.linalg.norm(D @ c))
        return np.sqrt(strength * m) * (Delta @ c) / scale

    # Frozen optical velocity around the current shutter centre. Keep a single
    # readout fraction for the entire video, shared with the global log focal.
    rolling = height is not None
    count = int(calibrate) + int(rolling)
    theta = np.zeros(count)
    weights = np.array(([4.0] if calibrate else []) + ([25.0] if rolling else []))
    if rolling:
        drift = row_flow(p, t, k, f0, R, C, X, height, clock)
        if scan is not None:
            drift = scan(t, xy, drift)

    counts = np.bincount(k, minlength=n).clip(min=1)
    # A triangulated landmark consumes three scalar degrees of freedom.
    support = np.maximum(counts - 1.5, 0.5)

    def evaluate(R, C, X, param):
        q = np.einsum("ij,ijk->ik", X[k] - C[t], R[t])
        pred = q[:, :2] / np.maximum(q[:, 2:], 1e-6)
        residual = u - pred * f
        if rolling:
            residual -= param[-1] * drift
        loss = np.log1p((residual**2).sum(1) / radius2)
        total = weights @ np.square(param)
        if grouped:
            # Integrate a shared reliability for each landmark. Repeated
            # disagreement with the static world reduces all its influence.
            penalty = np.log1p(np.bincount(k, weights=loss, minlength=n) / support)
            total += support @ penalty
            loss += penalty[k]
        else:
            total += loss.sum()
        total += np.square(prior(C)).sum()
        return total, loss, q, pred, residual

    radius2 = 2.25
    if warm is not None:
        # After the coarse solve the median residual gives a robust subpixel noise estimate.
        theta[-1] = warm
        e = evaluate(R, C, X, theta)[-1]
        radius2 = np.clip(2 * np.median(np.sum(e**2, axis=1)), 0.25, 2.25)
    state = evaluate(R, C, X, theta)
    for _ in range(steps):
        total, loss, q, v, e = state
        w = np.exp(-0.5 * loss[:, None, None])
        rhs = e[..., None] * w

        def collect(index, num, x):
            out = np.zeros((num, *x.shape[1:]))
            np.add.at(out, index, x)
            return out

        def damp(H):
            ix = np.arange(H.shape[1])
            H[:, ix, ix] *= 1 + lam
            H[:, ix, ix] += 1e-8
            return H

        def diagonal(blocks):
            return bsr_matrix((blocks, np.arange(m), np.arange(m + 1)))

        F = None
        if count:
            cols = ([v * f] if calibrate else []) + ([drift] if rolling else [])
            F = np.stack(cols, axis=2) * w
        if freeze:
            normal, g, h = _frozen_blocks(t, m, q, v, f, w, rhs, F)
            S = diagonal(damp(normal))
            if count:
                h = h.reshape(6 * m, count)
        else:
            J, A = _jacobian(q, v, f, w)
            At = A.transpose(0, 2, 1)
            S = diagonal(damp(collect(t, m, At @ A)))
            g = collect(t, m, At @ rhs).ravel()
            B = J @ R[t].transpose(0, 2, 1)
            Bt = B.transpose(0, 2, 1)
            inv = np.linalg.inv(damp(collect(k, n, Bt @ B)))
            b = collect(k, n, Bt @ rhs)
            perm = np.lexsort((t, k))
            row = np.r_[0, np.bincount(k, minlength=n).cumsum()]

            def blocks(data):
                return bsr_matrix((data, t[perm], row), shape=(3 * n, 6 * m))

            cross = (Bt @ A)[perm]
            W = blocks(cross)
            left = blocks(inv[k[perm]] @ cross).T
            S = S - left @ W
            g -= left @ b.ravel()
        S = S.tocsc()
        if strength:
            # The scale-normalized time prior is banded plus two dense columns.
            T = diagonal(np.concatenate([np.zeros_like(R), R], axis=2))
            P = sp.kron(Delta, sp.eye(3)) @ T
            Q = sp.kron(D, sp.eye(3)) @ T
            x = (Delta @ C).ravel()
            y = (D @ C).ravel()
            scale = max(1e-24, y @ y)
            ratio = (x @ x) / scale
            alpha = radius2 * strength * m / scale
            u1, u2 = P.T @ x, Q.T @ y
            low = np.column_stack((u1, u2)) * np.sqrt(alpha / scale)
            border = np.array([[ratio, 1.0], [1.0, 0.0]])
            S = sp.bmat([[S + alpha * (P.T @ P), low], [low.T, border]], format="csc")
            g = np.r_[g + alpha * (u1 - ratio * u2), 0.0, 0.0]
        if count:
            if not freeze:
                h = collect(t, m, At @ F).reshape(6 * m, count)
            L = F.reshape(-1, count)
            H = L.T @ L
            H += np.diag(lam * H.diagonal() + radius2 * weights)
            grad = L.T @ rhs.ravel() - radius2 * weights * theta
            if not freeze:
                Bf = collect(k, n, Bt @ F)
                M = Bf.reshape(-1, count).T
                h -= left @ M.T
                H -= M @ (inv @ Bf).reshape(-1, count)
                grad -= M @ (inv @ b).ravel()
            if strength:
                h = np.pad(h, ((0, 2), (0, 0)))
            S = sp.bmat([[S, h], [h.T, H]], format="csc")
            g = np.r_[g, grad]
        # LM damping fixes the increment gauge. Do not privilege the first frame.
        d = spsolve(S, g, permc_spec="NATURAL")
        if np.linalg.norm(S @ d - g) > 1e-6 * (1 + np.linalg.norm(g)):
            raise ValueError("linear-residual")
        saved = f.copy()
        proposal = theta.copy()
        if count:
            proposal += np.clip(d[-count:], -0.25, 0.25)
            if rolling:
                proposal[-1] = np.clip(proposal[-1], -readout_limit, readout_limit)
            if calibrate:
                f = f0 * np.exp(proposal[0])
            if not freeze:
                b = b - Bf @ (proposal - theta)[:, None]
            d = d[:-count]
        if strength:
            d = d[:-2]
        dX = 0.0 if freeze else (inv @ (b - (W @ d).reshape(n, 3, 1)))[..., 0]
        w, v = np.split(d.reshape(m, 6), 2, axis=1)
        R1 = R @ Rotation.from_rotvec(-w).as_matrix()
        C1 = C - (R1 @ v[..., None])[..., 0]
        attempt = evaluate(R1, C1, X + dX, proposal)
        if attempt[0] < total:
            theta = proposal
            R, C, X, state = R1, C1, X + dX, attempt
            lam = max(1.0e-7, lam / 3)
            if total - attempt[0] < total * 1e-5:
                break
        else:
            f = saved
            lam *= 10
    values = (R, C, X)
    if calibrate:
        values += (float(f[0]),)
    result = values + ((float(theta[-1]),) if rolling else ())
    return result + (lam,) if return_lam else result
