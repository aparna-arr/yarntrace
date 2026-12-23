"""Pulls a built piece (build3d.py) into the shape real yarn takes: fixed length, some thickness, a little stiff, stretched on a frame.

The build only has to get the crossings right. Stretched lace looks quite different from it: decrease columns pull together and the yarn overs open.
Yarn can't pass through yarn here, so the fabric stays the same one: passes() finds any slip, and it is taken back.
"""
import numpy as np
from scipy.spatial import cKDTree

CORE = .15                                                       # hard thickness of yarn in stitch widths, KNITTING.md: .13 to .24
LOOP, YO = 3.7, 1.8                                              # yarn in a stitch, and in a yarn over (a wrap without the pull through a loop: 1.4 to 1.8 fits seven photos of lace best), in stitch widths

def resample(X, T, f, step=.075, over=YO):
    """Even points along the string. -> X, T, rest length of each piece"""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; n = int(d[-1] / step); s = np.linspace(0, d[-1], n); Y = np.stack([np.interp(s, d, X[:, k]) for k in range(3)], 1); U = T[np.clip(np.searchsorted(d, s, 'right') - 1, 0, len(T) - 1)]
    long = np.bincount(U[:-1], np.linalg.norm(np.diff(Y, axis=0), axis=1), len(f['path'])); want = np.array([over if l[0] in ('yo', 'wrap') else LOOP for l in f['path']]); return Y, U, (want / long)[U[:-1]] * np.linalg.norm(np.diff(Y, axis=0), axis=1)

def relax(f, X, T, wide=1.25, tall=1.0, rounds=600, stiff=.12, watch=None, over=YO):
    """wide, tall: how far the frame is stretched against the build. Edge loops ride on the frame, all others are free. over: yarn in a yarn over. watch: called with the points before and after every round."""
    X, T, L0 = resample(X, T, f, over=over); L = f['path']; row = np.array([l[1] for l in L]); first = np.r_[True, row[1:] != row[:-1]]; last = np.r_[row[1:] != row[:-1], True]; side = (first | last)[T]; end = ((row == row.max()) | (row == -1))[T]
    c = X[:, :2].mean(0); X0 = X.copy(); X = X.copy(); V = np.zeros_like(X); was = 1, 1; skip = int(np.ceil(2.2 * CORE / .075)); have = np.linalg.norm(np.diff(X, axis=0), axis=1)
    for r in range(rounds):
        k = min(1, r / (.6 * rounds)); core = CORE * min(1, .3 + r / 60); goal = have + (L0 - have) * k; sx, sy = 1 + (wide - 1) * k, 1 + (tall - 1) * k
        X[:, :2] = c + (X[:, :2] - c) * [sx / was[0], sy / was[1]]; was = sx, sy; P = X.copy(); X = X + .9 * V                       # the whole piece is stretched, not only its frame: pull from the edges takes too long to reach the middle of a big one
        for _ in range(4):
            X[1:-1] += stiff * ((X[:-2] + X[2:]) / 2 - X[1:-1])
            for o in (0, 1):                                     # length
                a, b = X[o:-1:2], X[o + 1::2]; m = min(len(a), len(b)); a, b = a[:m], b[:m]; d = b - a; n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; e = d * (.5 * (1 - goal[o::2][:m, None] / n)); a += e; b -= e
            if _ % 2 == 0: ij = cKDTree(X).query_pairs(core, output_type='ndarray'); ij = ij[np.abs(ij[:, 0] - ij[:, 1]) > skip]
            if len(ij):                                          # thickness
                d = X[ij[:, 1]] - X[ij[:, 0]]; n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; e = d / n * np.maximum(0, core - n) * .4; np.add.at(X, ij[:, 1], e); np.add.at(X, ij[:, 0], -e)
            X[side, 0] += .3 * (c[0] + (X0[side, 0] - c[0]) * sx - X[side, 0]); X[end, 1] += .3 * (c[1] + (X0[end, 1] - c[1]) * sy - X[end, 1]); X[:, 2] *= .999
        V = np.clip(X - P, -.03, .03); X = P + V
        for _ in range(5):                                       # where two strands would go through each other both stay put
            hit = passes(P, X, .2)
            if not hit: break
            k = np.unique(np.clip(np.array(hit).reshape(-1, 1) + np.arange(-2, 4), 0, len(X) - 1)); X[k] = P[k]; V[k] = 0
        if watch: watch(P, X)
    return X, T

def passes(A, B, near=.35):
    """Pieces of string that went through each other between two positions of it."""
    at = []; m = (A[:-1] + A[1:]) / 2; ij = cKDTree(m).query_pairs(near, output_type='ndarray'); ij = ij[np.abs(ij[:, 0] - ij[:, 1]) > 2]; i, j = ij.T; vol = lambda X: np.einsum('ij,ij->i', np.cross(X[i + 1] - X[i], X[j + 1] - X[j]), X[j] - X[i]); u, v = vol(A), vol(B); k = np.flatnonzero(u * v < 0)
    for q in k:                                                  # coplanar somewhere in between: do they really meet?
        t = u[q] / (u[q] - v[q]); X = A[[i[q], i[q] + 1, j[q], j[q] + 1]] * (1 - t) + B[[i[q], i[q] + 1, j[q], j[q] + 1]] * t; s, *_ = np.linalg.lstsq(np.stack([X[1] - X[0], X[2] - X[3]], 1), X[2] - X[0], rcond=None); hit = np.linalg.norm(X[0] + s[0] * (X[1] - X[0]) - X[2] - s[1] * (X[3] - X[2])) < 1e-3
        if hit and (s >= 0).all() and (s <= 1).all(): at.append((int(i[q]), int(j[q])))
    return at
