"""RootSIFT tracks from RGB with one detection per view per track."""

import cv2, numpy as np

cv2.setNumThreads(1)


def sift(rgb, cam):
    detector = cv2.SIFT_create(nfeatures=850, contrastThreshold=0.016)
    feats = [detector.detectAndCompute(x, None) for x in rgb]
    if any(x is None or len(x) < 2 for _, x in feats):
        raise ValueError("no texture")
    pixels = [np.array([p.pt for p in f]) for f, _ in feats]
    desc = [np.sqrt(d / d.sum(1, keepdims=True)) for _, d in feats]

    # One integer indexes a SIFT observation within the entire sequence.
    stride = max(map(len, desc))
    del feats
    edges = []
    # Supply distant constraints without matching all frames quadratically.
    n = len(rgb)
    key = sorted(set(range(0, n, 8)) | {n - 1})
    pairs = [(i, i + g) for g in (1, 2, 4, 8, 12, 16) for i in range(n - g)]
    pairs.extend((i, j) for j in key for i in key if j - i > 16)
    for i, j in pairs:
        u, v, r = correspondences(desc[i], desc[j])
        edges.append((r, i*stride + u, j*stride + v))
    ratios, left, right = map(np.concatenate, zip(*edges))
    del edges, desc
    # Keep the original deterministic tie break by frame and feature index.
    order = np.lexsort((right, left, ratios))
    tracks = {}
    for i in order:
        a, b = int(left[i]), int(right[i])
        ix = tracks.get(a, {a//stride: a})
        jx = tracks.get(b, {b//stride: b})
        if ix is jx or ix.keys() & jx.keys():
            continue
        # Mark new observations in edge order before merging by size.
        tracks[a], tracks[b] = ix, jx
        if len(ix) < len(jx):
            ix, jx = jx, ix
        ix.update(jx)
        for k in jx.values():
            tracks[k] = ix
    good = [g for k,g in tracks.items() if len(g) >= 3 and k == min(g.values())]
    from tracks import Tracks
    rows = [(i, k, oid % stride) for k, g in enumerate(good) for i, oid in g.items()]
    t,k,j = np.asarray(rows).T
    xy = np.array([pixels[i][z] for i, z in zip(t,j)])
    return Tracks.from_edges(t,k,xy,(n,len(good)))


def focal_from_tracks(p, w, h):
    cv2.setRNGSeed(47)
    scale = float(max(w, h))
    mid = [(w-1)/2,(h-1)/2]
    costs = []
    fs = np.geomspace(0.45, 1.75, 81)
    calib = np.eye(3) * np.c_[fs, fs, np.ones_like(fs)][:, :, None]
    for gap in (4, 8, 16):
        for i in range(0, len(p) - gap, 4):
            v=(p[[i,i+gap]]-mid)/scale
            use=np.isfinite(v[:,:,0]).all(0)
            if use.sum() < 25:
                continue
            a, b = np.ascontiguousarray(v[:, use], dtype=np.float32)
            F, m = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5 / scale, 0.999, 1000)
            if F is None or F.shape != (3, 3) or m.sum() < 20:
                continue
            s = np.linalg.svd(calib @ F @ calib, compute_uv=False)
            costs.append((s[:, 0] - s[:, 1]) / (s[:, 0] + s[:, 1]))
    if not costs:
        return scale
    # Clip outlier pairs. Retain a weak image-size prior for weakly constrained motion.
    err = np.sqrt(np.array(costs) ** 2 + 0.005**2)
    return float(scale * fs[np.argmin(np.mean(np.minimum(err, 0.08), 0) + 0.01 * np.log(fs) ** 2)])


def correspondences(a, b):
    d = a @ b.T
    rows = np.arange(len(a))
    x = d.argmax(1)
    d[rows, x] = -np.inf
    y = d.argmax(1)
    one = np.linalg.norm(a - b[x], axis=1)
    two = np.linalg.norm(a - b[y], axis=1)
    ok = one < 0.75 * two
    return rows[ok], x[ok], one[ok] / two[ok]
