"""One repeat of a pattern pulled tight, going on for ever in all directions.

In stretched lace the yarn is held by its neighbours alone and slides through them until it is evenly tight, so no loop has a length of its own: the strands take the shortest way round each other that the crossings allow.
A loop closes up against the side where more strands pull. That is why the bar across the hole of a yarn over mesh is two strands side by side: the yarn over, and the strand that leaves the stitch purled into it.
The crossings come from build3d.py; the spacing and the thickness of the yarn come from the photo.
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import stitches as st, build3d as b3

def repeat(wide, rows):
    """The middle repeat of a built piece. -> [strand of each row, from left to right: (n, 3)], how many stitches in from the start of the repeat, in the order they were worked, each point is, step to the next repeat, step to the next set of rows"""
    a, b = wide, len(rows); w, h = 5, max(3, -(-10 // b)); f = st.knit(a * w + 4, [f"k2, ({rows[r % b]}) x{w}, k2" if r % 2 == 0 else f"p2, ({rows[r % b]}) x{w}, p2" for r in range(b * h)]); X, T, S = b3.string(f); at = {}
    for i, l in enumerate(f['path']):
        if l[1] >= 0 and 2 <= l[2] < 2 + a * w: q, s = divmod(l[2] - 2, a); at[w - 1 - q if l[1] % 2 == 0 else q, l[1] // b, l[1] % b, s] = i          # right side rows run right to left
    m = {k: X[T == i].mean(0) for k, i in at.items()}; kx, ky = w // 2, h // 2; dx = np.mean([m[kx + 1, ky, r, s] - m[kx - 1, ky, r, s] for r in range(b) for s in range(a)], 0) / 2; dy = np.mean([m[kx, ky + 1, r, s] - m[kx, ky - 1, r, s] for r in range(b) for s in range(a)], 0) / 2; C, K = [], []
    for r in range(b): I = np.concatenate([np.flatnonzero(T == at[kx, ky, r, s]) for s in range(a)]); I = I if r % 2 else I[::-1]; C.append(X[I]); k = T[I] - min(at[kx, ky, r, s] for s in range(a)); K.append(k + np.concatenate([(np.arange(n) + .5) / n for n in np.bincount(k)[k[np.r_[True, k[1:] != k[:-1]]]]]) * (1 if r % 2 else -1) + (0 if r % 2 else 1))
    return C, K, dx * [1, 1, 0], dy * [1, 1, 0]

def even(X, a, step, K, wide):
    """The same strand with points evenly along it. a: where it starts again. K: see repeat(), wide: by how much it has grown there"""
    Y = np.r_[X, X[:1] + a]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]; n = max(12, int(round(d[-1] / step))); s = np.arange(n) * d[-1] / n; Z = np.stack([np.interp(s, d, Y[:, k]) for k in range(3)], 1)
    return Z, np.interp(s, d, np.r_[K, K[0] + wide])

def pull(C, K, dx, dy, A, B, thick=1., rounds=4000, step=.22, tight=None, watch=None):
    """C, K, dx, dy: from repeat(). A, B: the steps the photo shows, (x, y up), in the same units as thick. tight: how hard the yarn of each stitch of each row pulls, 1 if left out. Where as many strands pull up as down, that settles which loop ends up long: the loops worked together in a decrease were stretched on the needle, the new one was not. -> C, K, A, B, length of yarn in a repeat"""
    A, B = np.r_[A, 0.], np.r_[B, 0.]; M = np.linalg.inv(np.stack([dx[:2], dy[:2]])) @ np.stack([A[:2], B[:2]]); size = np.sqrt(abs(np.linalg.det(M))); C = [np.c_[X[:, :2] @ M, X[:, 2] * size] for X in C]; shift = [i * A + j * B for i in range(-2, 3) for j in range(-2, 3)]; lengths = []
    wide = [np.sign(k[-1] - k[0]) * round(abs(k[-1] - k[0])) for k in K]
    for r in range(rounds):
        if r % 5 == 0:
            E = [even(X, A, step * thick, k, w) for X, k, w in zip(C, K, wide)]; C, K = [e[0] for e in E], [e[1] for e in E]; n = [len(X) for X in C]; end = np.cumsum(n); start = end - n; row = np.repeat(np.arange(len(C)), n); no = np.concatenate([np.arange(k) for k in n]); pull_ = np.concatenate([np.ones(len(k)) if tight is None else np.asarray(tight[i], float)[np.floor(k).astype(int) % len(tight[i])] for i, k in enumerate(K)]); before = np.concatenate([np.r_[q[-1:], q[:-1]] for q in np.split(pull_, end[:-1])]); lengths.append(sum(np.linalg.norm(np.diff(np.r_[X, X[:1] + A], axis=0), axis=1).sum() for X in C))
            if r > 500 and lengths[-40] - lengths[-1] < 2e-3 * lengths[-1]: break
        X = np.concatenate(C); core = thick * min(1., .25 + r / 200); P = X.copy(); nxt = np.concatenate([np.r_[Y[1:], Y[:1] + A] for Y in C]); prv = np.concatenate([np.r_[Y[-1:] - A, Y[:-1]] for Y in C]); X = X + .2 * (pull_[:, None] * (nxt - X) + before[:, None] * (prv - X))
        if r % 5 == 0: lo, hi = X.min(0) - 3 * thick, X.max(0) + 3 * thick; I = np.concatenate([X + s for s in shift]); use = np.flatnonzero(((I > lo) & (I < hi)).all(1)); g0 = use % len(X); far = np.array([[i, j] for i in range(-2, 3) for j in range(-2, 3)])[use // len(X)]; away = np.array(shift)[use // len(X)]
        for _ in range(2):                                       # yarn has thickness
            I = X[g0] + away; M2 = cKDTree(X).sparse_distance_matrix(cKDTree(I), core, output_type='coo_matrix'); p, q = M2.row, M2.col; g = g0[q]; along = np.abs(no[g] + far[q, 0] * np.array(n)[row[g]] - no[p]) * step * thick; ok = ~((row[p] == row[g]) & (far[q, 1] == 0) & (along < 2.2 * thick)); p, q = p[ok], q[ok]
            if not len(p): break
            d = X[p] - I[q]; l = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; e = np.zeros_like(X); m = np.zeros(len(X)); np.add.at(e, p, d / l * (core - l) * .5); np.add.at(m, p, 1); X = X + e / np.maximum(m, 1)[:, None] * 1.4
        v = X - P; l = np.linalg.norm(v, axis=1, keepdims=True); X = P + v * np.minimum(1, .12 * core / (l + 1e-9)); X[:, 2] -= X[:, 2].mean(); C = [X[s:e] for s, e in zip(start, end)]          # too small a step for two strands to pass each other
        if watch: watch(r, C)
    return C, K, A, B, lengths

def sheet(C, A, B, w, h):
    """w x h repeats side by side. -> [(points of a whole row, row)]"""
    return [(np.concatenate([X + i * A + j * B for i in range(w)]), j * len(C) + r) for j in range(h) for r, X in enumerate(C)]

def hard(rows, much=1.4):
    """tight for pull(): decreases pull harder than the rest."""
    return [[much if st.ST[s][0] > 1 else 1. for s in st.parse(r)] for r in rows]

def tile(name, wide, rows, A, B, ratio, much=1.4):
    """One repeat pulled tight between the steps A, B of the photo, in the form lace.tiled() lays side by side. ratio: how many times as thick as the yarn a repeat is, by the root of its area. -> {(row, place): (stitch, points, hole)}, step across, step up, 0, 0; in stitch widths"""
    from lace import middle
    unit = np.sqrt(wide * len(rows) * b3.RHO); A, B = np.asarray(A, float), np.asarray(B, float); k = unit / np.sqrt(abs(A[0] * B[1] - A[1] * B[0])); A, B = A * k, B * k; thick = unit / ratio; C, K, dx, dy = repeat(wide, rows); C, K, *_ = pull(C, K, dx, dy, A / thick, B / thick, tight=hard(rows, much)); C = [X * thick for X in C]; b = len(rows); N = [st.parse(r) for r in rows]; P = {}
    for r in range(b):
        for s in range(wide): I = np.flatnonzero(np.floor(K[r]) == s); I = I if len(I) else np.abs(K[r] - s - .5).argmin()[None]; P[r, s] = C[r][I if r % 2 else I[::-1]]
    A, B = np.r_[A, 0], np.r_[B, 0]; L, X, T = [], [], []       # 3 x 3 repeats to see the holes
    for i in range(3):
        for j in range(3):
            for r in range(b):
                for s in range(wide): L.append((N[r][s], j * b + r, i * wide + s)); X.append(P[r, s] + i * A + j * B); T += [len(L) - 1] * len(X[-1])
    H = middle(dict(path=L), np.concatenate(X), np.array(T), thick * 1.2); return {(r, s): (N[r][s], P[r, s], H[N[r][s], b + r, wide + s] - (A + B)[:2] if (N[r][s], b + r, wide + s) in H else None) for r in range(b) for s in range(wide)}, A, B, 0, 0

def yarn(im, H):
    """Where the photo shows yarn: the ground is known at the holes H (x, y, radius), and two colours are told apart from there. -> mask, where that can be said: near the holes"""
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(float); yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]; inner, outer, zone = (np.zeros(im.shape[:2], bool) for _ in range(3))
    for x, y, r in H[:, :3]: d = (xx - x) ** 2 + (yy - y) ** 2; inner |= d < (.6 * r) ** 2; outer |= d < (1.5 * r) ** 2; zone |= d < (2.6 * r) ** 2
    a, b = lab[inner], lab[zone & ~outer]
    if len(a) < 50 or len(b) < 50: return None
    for _ in range(3):
        V = (np.cov(a.T) + np.cov(b.T)) / 2 + np.eye(3) * 4; w = np.linalg.solve(V, b.mean(0) - a.mean(0)); m = lab @ w > (np.median(a @ w) + np.median(b @ w)) / 2; b = lab[m & zone & ~inner]
        if len(b) < 10: return None
    k = np.ones((5, 5), np.uint8); return cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k) > 0, zone

HALF = .115                                                      # half the thickness of the yarn, in stitch widths

def settle(X, ok, m, zone, unit, rounds=45, wide=(1., .35)):
    """Moves the string onto the yarn of the photo, neighbours together: what lies over the ground goes to the nearest yarn, and yarn without a string pulls the nearest one. Only bends, so every crossing stays. X: (x, y in the photo, z); ok: points the holes pin down; m, zone: from yarn(); wide: how far around a pull reaches, first and last, in stitch widths"""
    from scipy.ndimage import distance_transform_edt as edt
    h, w = m.shape; half = HALF * unit; on = m | ~zone; out = edt(~on) - edt(on); gy, gx = np.gradient(cv2.GaussianBlur(out, (0, 0), 2)); X = X.copy(); I = np.flatnonzero(ok); yy, xx = np.nonzero(m & zone); P = np.c_[xx, yy][np.random.default_rng(0).permutation(len(xx))[:6000]].astype(float)
    if len(I) < 20 or not len(P): return X
    J = I[::max(1, int(.08 * unit / np.median(np.linalg.norm(np.diff(X[I, :2], axis=0), axis=1))))]
    for r in range(rounds):
        s = unit * wide[0] * (wide[1] / wide[0]) ** (r / rounds); x = X[J, :2]; q = np.clip(x.round().astype(int), 0, [w - 1, h - 1]); v = -np.c_[gx[q[:, 1], q[:, 0]], gy[q[:, 1], q[:, 0]]] * np.maximum(out[q[:, 1], q[:, 0]] + .6 * half, 0)[:, None] * ((x >= 0) & (x < [w, h])).all(1)[:, None]
        T = cKDTree(x); l, n = T.query(P); u = (l > half) & (l < 1.2 * unit); e = np.zeros_like(x); c = np.zeros(len(x)); np.add.at(e, n[u], (P[u] - x[n[u]]) * (1 - half / l[u])[:, None]); np.add.at(c, n[u], 1); v += e / np.maximum(c, 1)[:, None]
        cell = s / 4; lo = X[:, :2].min(0) - cell; size = tuple(int(q) for q in (X[:, :2].max(0) - lo) / cell + 2); g = ((x - lo) / cell).round().astype(int); g = g[:, 1] * size[0] + g[:, 0]; near = [cv2.GaussianBlur(np.bincount(g, k, size[0] * size[1]).reshape(size[1], size[0]).astype(np.float32), (21, 21), 4, borderType=cv2.BORDER_CONSTANT) * 2 * np.pi * 16 for k in (v[:, 0], v[:, 1], np.ones(len(x)))]          # what is pulled near each place, by distance
        a = ((X[:, :2] - lo) / cell).astype(np.float32); a = [np.concatenate([cv2.remap(k, q[:, :1], q[:, 1:], cv2.INTER_LINEAR)[:, 0] for q in np.array_split(a, len(a) // 30000 + 1)]) for k in near]; X[:, :2] += np.stack(a[:2], 1) / (a[2] + .5)[:, None]
    return X

def astray(X, ok, m, zone, unit):
    """-> (share of the string that lies over the ground, share of the yarn round about with no string on it)"""
    from scipy.ndimage import distance_transform_edt as edt
    h, w = m.shape; x = X[ok, :2]; x = x[((x >= 0) & (x < [w - 1, h - 1])).all(1)]; q = x.round().astype(int); q = q[zone[q[:, 1], q[:, 0]]]; yy, xx = np.nonzero(m & zone); near = cKDTree(x).query(np.c_[xx, yy][::37])[0]; near = near[near < unit]; return float((edt(~m)[q[:, 1], q[:, 0]] > .35 * HALF * unit).mean()), float((near > 1.3 * HALF * unit).mean())
