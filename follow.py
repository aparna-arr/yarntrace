"""Fits the known 3D build of knitting to a photo and so follows the yarn as one string. Knit side of plain fabric only.

Knitting is the starting point, not the picture: fabric3d.py holds the published build of a fabric as one string of loops, each pulled
through the loop below. The network only reports where it sees legs. Those pin the known fabric to the photo; the order of the string, which
strand is in front, and where it runs behind all come from the build. Two questions are then asked:
  Is it knitting?  The fitted string must still ravel, loop by loop, from the working end (fabric3d.ravel).
  Is it this photo?  Legs of the build should be seen where the fit puts them. Where they are not, the fabric is not plain there: a hole, a dropped
                     stitch, a decrease, a purl column. Those places are reported, not smoothed over.
Rows are assumed worked back and forth, so the yarn turns at the row ends. In the round it would spiral on instead; the photo can't tell.
"""
import numpy as np
from scipy.spatial import cKDTree
import fabric3d as f3, legnet

SURE = .3                                                        # nats per leg below which the photo can't tell
RHO = .72, .13                                                   # row height over stitch width: Munden's .76 for machine knits, .56 to .77 in hand knitting

def frame(F, pitch, sure=None, row=None, rho=True):
    """Leg centres in (along row, up column) coordinates, their leans, and the repeat: stitch width P and row height Q."""
    u, _ = legnet.column(F if sure is None or (np.array(sure) > .3).sum() < 6 else [f for f, s in zip(F, sure) if s > .3]); u = u if u[1] < 0 else -u
    if row is not None: u = np.array([row[1], -row[0]]) / np.hypot(*row)
    u = u if u[1] < 0 else -u; r = np.array([-u[1], u[0]]); E = np.stack([r, -u])          # row to the right, column down, as in the photo
    A = np.array([[f[0], f[-1]] for f in F]) @ E.T; A = np.where((A[:, 0, 1] > A[:, 1, 1])[:, None, None], A[:, ::-1], A); c = A.mean(1); lean = np.sign(A[:, 1, 0] - A[:, 0, 0]); T = cKDTree(c)
    ij = T.query_pairs(1.7 * pitch, output_type='ndarray'); ij = np.r_[ij, ij[:, ::-1]]; d = c[ij[:, 1]] - c[ij[:, 0]]; same = lean[ij[:, 0]] == lean[ij[:, 1]]
    def peak(v, lo, hi, w=None):                                 # commonest spacing
        x = np.linspace(lo, hi, 120); y = np.exp(-((x[:, None] - v[None]) / (.05 * pitch)) ** 2).sum(1) * (1 if w is None else np.exp(-((x / w - RHO[0]) / RHO[1]) ** 2 / 2)); return x[y.argmax()]
    near = lambda k, t: d[same & (np.abs(d[:, k]) < t) & (d[:, 1 - k] > 0)][:, 1 - k]
    W = pitch if row is None else np.hypot(*row); Q = peak(near(0, .2 * pitch), .35 * pitch, 1.25 * pitch, W if rho else None); P = peak(near(1, .25 * Q), .6 * pitch, 1.5 * pitch) if row is None else np.hypot(*row); return E, A, c, lean, P, Q

def place(c, lean, P, Q):
    """-> (row, half column) for each leg, or None. Neighbours vote for how they sit to each other; votes that close a square count more, and a vote that contradicts stronger ones is dropped."""
    n = len(c); e = {}
    for i, near in enumerate(cKDTree(c).query_ball_point(c, 1.25 * max(P / 2, Q))):
        for j in near:
            if j == i: continue
            d = c[j] - c[i]; s = np.array([[0, 1, P / 2, 0], [0, -1, -P / 2, 0]] if lean[i] != lean[j] else [[1, 0, 0, Q], [-1, 0, 0, -Q]]); m = np.hypot((d[0] - s[:, 2]) / P, (d[1] - s[:, 3]) / Q); k = m.argmin()
            if m[k] < .33: e[i, j] = (int(s[k, 0]), int(s[k, 1]), np.exp(-(m[k] / .18) ** 2))
    nb = {}
    for (i, j), (a, b, w) in e.items(): nb.setdefault(i, {}).setdefault((a, b), []).append(j)
    def square(i, j, a, b):                                      # i -> j -> up/over -> back to i
        t = 0
        for s in ((0, 1), (0, -1)) if a else ((1, 0), (-1, 0)):
            t += any(q in nb.get(j, {}).get(s, []) for p in nb.get(i, {}).get(s, []) for q in nb.get(p, {}).get((a, b), []))
        return t
    V = sorted(((w * (1 + square(i, j, a, b)), i, j, a, b) for (i, j), (a, b, w) in e.items() if i < j), reverse=True)
    G = {i: {i: (0, 0)} for i in range(n)}; of = list(range(n))
    for w, i, j, a, b in V:
        g, h = of[i], of[j]
        if g == h: continue
        x, y = G[g][i], G[h][j]; o = (x[0] + a - y[0], x[1] + b - y[1]); new = {k: (r + o[0], q + o[1]) for k, (r, q) in G[h].items()}
        if set(new.values()) & set(G[g].values()): continue
        G[g].update(new)
        for k in new: of[k] = g
        del G[h]
    best = max(G.values(), key=len); return [best.get(i) for i in range(n)]

def spot(idx, val, q, k=14, step=(1., 1.)):
    """Value expected at place q from the nearest placed legs: a plane through them, so stretched and slanting fabric is fine."""
    D = np.hypot(*((idx - q) * step).T); i = np.argsort(D)[:k]; w = np.exp(-(D[i] / 2.) ** 2) + 1e-3; X = np.c_[np.ones(len(i)), (idx[i] - q) * step]; R = np.diag([1e-6, .02, .02]); return np.linalg.solve(X.T @ (w[:, None] * X) + R, X.T @ (w[:, None] * val[i]) )[0], D[i[0]]

def spots(idx, val, q, own, k=14, step=(1., 1.)):
    """spot() for many places at once. own: for each place, a placed leg to leave out, or -1."""
    n = len(idx); k = min(k, n); d, i = cKDTree(idx * step).query(q * step, k=min(k + 1, n)); d, i = d.reshape(len(q), -1), i.reshape(len(q), -1); d = np.where(i == own[:, None], 1e9, d); o = np.argsort(d, 1, kind='stable')[:, :k]; d, i = np.take_along_axis(d, o, 1), np.take_along_axis(i, o, 1); w = np.where(d > 1e8, 0, np.exp(-(d / 2.) ** 2) + 1e-3)
    X = np.concatenate([np.ones((*i.shape, 1)), (idx[i] - q[:, None]) * step], -1); Y = X * w[..., None]; return np.linalg.solve(np.einsum('nki,nkj->nij', Y, X) + np.diag([1e-6, .02, .02]), np.einsum('nki,nkj->nij', Y, val[i]))[:, 0], d.min(1)

def settle(A, c, lean, at, P, Q, rounds=15):
    """Re-place every leg against what its neighbours expect, dropping misfits, and grow outwards: the build says where the next leg must be, so a faint piece found just there is taken."""
    s0 = next((q[1] % 2 for q, l in zip(at, lean) if q is not None and l > 0), None)
    if s0 is None: return at
    N = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    for _ in range(rounds):
        I = np.array([i for i, q in enumerate(at) if q is not None], int)
        if len(I) < 6: return at
        idx = np.array([at[i] for i in I], float); val = c[I] - idx[:, ::-1] * [P / 2, Q]; _, k = cKDTree(c[I]).query(c, k=min(4, len(I))); a = (idx[k][:, :, None] + N).reshape(len(c), -1, 2); who = np.repeat(np.arange(len(c)), a.shape[1]); a = a.reshape(-1, 2)
        ok = ((a[:, 1] % 2 == s0) == (lean[who] > 0)); M = np.unique(np.c_[who[ok], a[ok]], axis=0).astype(int); who, a = M[:, 0], M[:, 1:]; back = np.full(len(c), -1); back[I] = np.arange(len(I))
        e, far = spots(idx, val, a.astype(float), back[who], step=(1., .5)); r = c[who] - e - a[:, ::-1] * [P / 2, Q]; m = np.hypot(r[:, 0] / P, r[:, 1] / Q); m[far > 1.6] = 9; new, taken, done = [None] * len(c), set(), set()
        for x in np.lexsort((m, who)):                           # each leg's best place first
            if who[x] in done: continue
            done.add(who[x]); T = (tuple(a[x].tolist()), who[x], m[x]); taken.add(T) if m[x] < .3 else None
        full = set()
        for p, i, _ in sorted(taken, key=lambda t: t[2]):        # then each place's best leg
            if p not in full: full.add(p); new[i] = p
        if new == at: break
        at = new
    return at

def follow(F, pitch, size=None, sure=None, row=None, rho=True):
    """F: legs seen, as polylines. -> the fitted string: X (points x, y in the photo and z towards the viewer, in yarn order), T (loop number of each point), loops (row, column, its two legs: index in F, None if not seen, -1 if outside the photo). size: photo height, width. sure: how sure the network was of each leg; only sure ones start the fit. row: step from one stitch to the next, if already proposed. rho: expect the usual row height."""
    if len(F) < 6: return dict(X=np.zeros((0, 3)), T=np.zeros(0, int), loops=[], left_out=list(range(len(F))))
    E, A, c, lean, P, Q = frame(F, pitch, sure, row, rho); I = np.arange(len(F)) if sure is None or (np.array(sure) > .3).sum() < 6 else np.flatnonzero(np.array(sure) > .3); at = [None] * len(F)
    for i, q in zip(I, place(c[I], lean[I], P, Q)): at[i] = q
    for _ in range(3):                                           # the repeat is then measured on the fit itself
        at = settle(A, c, lean, at, P, Q); I = [i for i, q in enumerate(at) if q is not None]
        if len(I) < 6 or len({at[i][0] for i in I}) < 2: break
        idx = np.array([at[i] for i in I], float); m = np.linalg.lstsq(np.c_[idx, np.ones(len(I))], c[I], rcond=None)[0]; p, q = 2 * m[1, 0], m[0, 1]
        if p <= 0 or q <= 0 or max(abs(np.log(p / P)), abs(np.log(q / Q))) < .04: break
        P, Q = p, q
    I = [i for i in I if lean[i]]; out = dict(left_out=[i for i, q in enumerate(at) if q is None], P=P, Q=Q, across=E[0], down=E[1])
    if len(I) < 6 or len({lean[i] for i in I}) < 2: return dict(out, X=np.zeros((0, 3)), T=np.zeros(0, int), loops=[])
    s0 = next(at[i][1] % 2 for i in I if lean[i] > 0)            # a V starts with its \\ leg
    seen = {(at[i][0], (at[i][1] - s0) // 2, (at[i][1] - s0) % 2): i for i in I}; R = {}             # row, column, leg
    for r, k, _ in seen: R.setdefault(r, []).append(k)
    idx = np.array([[r, k + .25 + .5 * g] for r, k, g in seen], float); val = np.array([c[i] - [x * P, r * Q] for i, (r, x) in zip(seen.values(), idx)]); v = A[I][:, 1] - A[I][:, 0]; s = np.arccos(np.clip(-np.median(v[:, 1]) / Q / f3.TALL, -.95, 0)) / 2 / np.pi          # how far the legs lean is read off the photo
    g = f3.loop(lean=float(np.clip((s - .25 + np.median(np.abs(v[:, 0])) / P / 2) / -np.sin(4 * np.pi * s), .05, .33))); X, T, L = [], [], []
    rows = range(max(R), min(R) - 1, -1); tree = cKDTree(idx * [1, 1]); knots = {}
    def bend(r, x):                                              # fabric place -> photo, following the legs seen nearby
        key = (round(r * 2), round(x * 4))
        if key not in knots: knots[key] = spot(idx, val, np.array([key[0] / 2, key[1] / 4]), step=(1., 2.))[0]
        return knots[key]
    def put(r, x, z):                                            # smooth between knots
        a, b = np.floor(r * 2) / 2, np.floor(x * 4) / 4; u, v = (r - a) * 2, (x - b) * 4; d = (1 - u) * (1 - v) * bend(a, b) + u * (1 - v) * bend(a + .5, b) + (1 - u) * v * bend(a, b + .25) + u * v * bend(a + .5, b + .25); return [*((np.array([x * P, r * Q]) + d) @ E), z * P]
    for n, r in enumerate(rows):                                 # lowest row first, as worked
        near = min(R, key=lambda q: abs(q - r)); K = range(min(R[near]), max(R[near]) + 1)
        for k in K if n % 2 else reversed(K):
            half = [seen.get((r, k, h)) for h in (0, 1)]
            if size is not None:
                for h in (0, 1):
                    q = put(r, k + .25 + .5 * h, 0); half[h] = -1 if half[h] is None and not (.4 * P < q[0] < size[1] - .4 * P and .5 * Q < q[1] < size[0] - .5 * Q) else half[h]
            W = g + [k, 0, 0] if n % 2 else np.r_[g + [k, 0, 0], [[k + 1, *g[0, 1:]]]][:0:-1]; T += [len(L)] * len(W); L.append(dict(row=r, col=k, seen=half)); X += [put(r - y, x, z) for x, y, z in W]
        x = K[-1] + 1 if n % 2 else K[0]; X.append(put(r - g[0, 1], x, g[0, 2])); T.append(len(L) - 1)          # up to the edge of the last stitch
    return dict(out, X=np.array(X), T=np.array(T), loops=L, faint={i for i in seen.values() if sure is not None and sure[i] <= .3})

def check(R):
    """-> dict: ravels (or the loop that sticks), loops not properly pulled through, share of legs of the build that were seen, and the places where knitting doesn't match the photo."""
    if not R['loops']: return dict(ravels=False, bad={}, extra={}, seen=0., clear=0., unexplained=[], crossings=0)
    T, L = R['T'], R['loops']; ends = [i for i in range(len(T) - 1) if L[T[i]]['row'] != L[T[i + 1]]['row']]         # the turns lie outside the piece
    C = f3.crossings(R['X'], T, skip=ends); of = lambda p: int(T[int(p)]); H = f3.held(C, of); at = {(l['row'], l['col']): n for n, l in enumerate(L)}
    want = {(n, at[r + 1, k]) for (r, k), n in at.items() if (r + 1, k) in at}; bad = {k: v for k, v in H.items() if v != 'knit' and k in want} | {k: 'not pulled through' for k in want - set(H)}; extra = {k: v for k, v in H.items() if k not in want}
    miss = {(l['row'], l['col']) for l in L if sum(s is None for s in l['seen'])}; blank = [p for p in miss if sum((p[0] + a, p[1] + b) in miss for a in (-1, 0, 1) for b in (-1, 0, 1)) > 2]
    return dict(ravels=f3.ravel(C, of) is None, bad=bad, extra=extra, seen=np.mean([s is not None for l in L for s in l['seen'] if s != -1]) if L else 0., clear=np.mean([s is not None and s not in R['faint'] for l in L for s in l['seen'] if s != -1]), unexplained=sorted(blank), crossings=len(C))

def pool(net, im, sizes):
    """One set of legs for the whole photo, gathered at every plausible size, so that readings can be compared on the same evidence."""
    A = []
    for p in sizes: W = legnet.find(net, im, p, thr=.12); A += list(zip(W['strength'] + W['bar_strength'], W['fragments'] + W['bars']))
    F, S = [], []; C = np.zeros((len(A), 2)); N = np.zeros(len(A))          # middles and lengths of those kept
    for v, l in sorted(A, key=lambda x: -x[0]):
        u = l[-1] - l[0]; n = np.hypot(*u); c = (l[0] + l[-1]) / 2
        k = len(F); d = c - C[:k]
        if (np.hypot(d[:, 0], d[:, 1]) > .3 * np.minimum(n, N[:k])).all(): C[k], N[k] = c, n; F.append(l); S.append(v)
    return F, np.array(S)

def match(R, F, sure, size, D=.6, spread=.11, turn=np.radians(13)):
    """How much better knitting explains the legs seen than chance does, in nats. Every leg of the build should be seen (D of the time), and every leg seen should be one of the build:
    a reading that is too coarse pays for the legs it leaves over, one that is too fine for the places where nothing is seen."""
    if not R['loops']: return -1e9
    P, Q = R['P'], R['Q']; n = sure.sum(); area = size[0] * size[1]; G = np.zeros(len(F)); slots = 0; v = np.array([f[-1] - f[0] for f in F]); c = np.array([(f[0] + f[-1]) / 2 for f in F]); a = np.arctan2(v[:, 1], v[:, 0]); X = R['X'][:, :2]
    for k, l in enumerate(R['loops']):
        p = X[R['T'] == k][:24]; first = (p[-1] - p[0]) @ R['across'] > 0
        for h in (0, 1):
            if l['seen'][h] == -1: continue
            slots += 1; i = l['seen'][h]; q = (6, 18)[h if first else 1 - h]
            if i is None: continue
            t = p[q + 2] - p[q - 2]; d = c[i] - p[q]; x, y = d @ R['across'] / P, d @ R['down'] / Q; da = (a[i] - np.arctan2(t[1], t[0]) + np.pi / 2) % np.pi - np.pi / 2
            G[i] = D * np.exp(-(x * x + y * y) / 2 / spread ** 2 - da * da / 2 / turn ** 2) / (2 * np.pi * spread ** 2 * P * Q) * np.pi / turn / np.sqrt(2 * np.pi)
    rest = max(n - sure[G > 0].sum(), .02 * n) / area; return float((sure * np.log((rest + G) / (n / area))).sum() - D * slots * sure[sure > np.median(sure)].mean() - rest * area + n - ((Q / P - RHO[0]) / RHO[1]) ** 2 / 2)

def steps(im, F, sure, p):
    """Plausible steps from one stitch to the next: where the photo repeats itself (grid.selfmatch), where legs of the same lean repeat, and halves and doubles of those."""
    import grid
    c = np.array([(f[0] + f[-1]) / 2 for f in F]); v = np.array([f[-1] - f[0] for f in F]); a = np.arctan2(v[:, 1], v[:, 0]); C = [np.array([x, y], float) for _, x, y in grid.shifts(im, 12, 6)]; T = cKDTree(c)
    ij = T.query_pairs(1.6 * p, output_type='ndarray'); ij = ij[(np.abs((a[ij[:, 0]] - a[ij[:, 1]] + np.pi / 2) % np.pi - np.pi / 2) < .25)] if len(ij) else ij
    if len(ij):
        d = c[ij[:, 1]] - c[ij[:, 0]]; d[d[:, 0] < 0] *= -1; w = sure[ij].prod(1); H = np.exp(-((d[:, None] - d[None]) ** 2).sum(-1) / 2 / (.08 * p) ** 2) @ w if len(d) < 6000 else np.ones(len(d))
        for i in np.argsort(-H):
            if all(np.hypot(*(d[i] - x)) > .2 * p for x in C[12:]): C.append(d[i])
            if len(C) > 22: break
    out = []
    for s in C:
        for k in (1., .5, 2.):
            t = k * s * (1 if s[0] >= 0 else -1); n = np.hypot(*t)
            if not .45 * p < n < 2.2 * p or t[0] < .5 * n or any(np.hypot(*(t - x)) < .12 * n for _, x in out): continue   # rows run roughly across the photo
            u = np.array([t[1], -t[0]]) / n; e = np.abs(np.arctan2(v @ (t / n), v @ u)); e = np.minimum(e, np.pi - e); ok = e < .85; s_ = np.sign((v @ t) * (v @ u))
            hit = lambda q, same: sum(sure[i] * any(ok[j] and (s_[j] == s_[i]) == same for j in N) for i, N in enumerate(T.query_ball_point(c + q, .13 * n)) if ok[i])
            out.append(((hit(t, True) + hit(t / 2, False) + hit(-t / 2, False)) / 3 / sure.sum(), t))
    return [t for _, t in sorted(out, key=lambda x: -x[0])[:8]]

def trace(net, im, tried=None):
    """Many readings of stitch size and row direction are fitted; the one in which knitting explains the photo best wins. sure: nats per leg of the build; low means the photo can't tell."""
    import grid
    N, known, _ = legnet.sizes(net, im); N = [float(np.hypot(*legnet.trace(net, im, q, joins=False)['pitch'])) for q in (N if known else [None])]; p = N[0]; Z = N[:]
    for _, x, y in grid.shifts(im, 6, 6):
        n = np.hypot(x, y)
        if .5 * p < n < 2 * p and all(abs(np.log(n / z)) > .25 for z in Z): Z.append(n)
    F, sure = pool(net, im, Z); best, done = [], []
    for p, t in [(q, t) for q in N for t in [None, *steps(im, F, sure, q)]] if len(F) > 5 else []:
      for rho in (True, False):
        E, *_, P, Q = frame(F, p if t is None else float(np.hypot(*t)), sure, t, rho); q = np.array([*E[0] * 2, np.log(P), np.log(Q)])
        if any(np.abs(q - o).max() < .08 for o in done): continue
        done.append(q); R = follow(F, p if t is None else float(np.hypot(*t)), im.shape, sure, t, rho)
        if not R['loops']: continue
        m = match(R, F, sure, im.shape); n = sum(s != -1 for l in R['loops'] for s in l['seen']); best.append((m, m / max(n, 1), R))
        if tried is not None: tried.append((None if t is None else t.round().tolist(), round(R['P']), round(R['Q']), round(m), round(m / max(n, 1), 2), len(R['loops'])))
    if not best: return follow([], p)
    m, e, R = max(best, key=lambda b: b[0]); return dict(R, match=m, sure=e, F=F, strength=sure)

def draw(im, R, size=1000):
    """The string from blue (start) to red (working end). Pieces in front are thick, pieces behind thin; a leg nobody saw has a white dot."""
    import cv2
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); v = cv2.addWeighted(v, .7, v * 0, 0, 0); X, T = R['X'], R['T']; n = len(X); t = max(2, int(.07 * R.get('P', 1) * z)); q = np.round(X[:, :2] * z * 8).astype(int); lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_TURBO)[0]
    for front in (0, 1):
        for i in range(n - 1):
            if R['loops'][T[i]]['row'] != R['loops'][T[i + 1]]['row'] or (X[i, 2] + X[i + 1, 2] > 0) != front: continue
            col = tuple(int(x) for x in lut[int(20 + 215 * i / n)])
            if front: cv2.line(v, tuple(q[i]), tuple(q[i + 1]), (0, 0, 0), t + 2, cv2.LINE_AA, 3)
            cv2.line(v, tuple(q[i]), tuple(q[i + 1]), col, t if front else max(1, t // 3), cv2.LINE_AA, 3)
    for k, l in enumerate(R['loops']):
        P = X[T == k][:, :2] * z; P = P if (P[-1] - P[0]) @ R['across'] > 0 else P[::-1]
        for s, p in zip(l['seen'], (P[len(P) // 4], P[3 * len(P) // 4])):
            if s is None: cv2.circle(v, tuple(int(x) for x in p), t, (255, 255, 255), -1, cv2.LINE_AA)
    return v

if __name__ == '__main__':                                       # python3 follow.py weights.pth in.jpg out.jpg
    import sys, cv2, eval_legs
    im = cv2.imread(sys.argv[2]); R = trace(eval_legs.load(sys.argv[1]), im); cv2.imwrite(sys.argv[3], draw(im, R)); K = check(R)
    print(len(R['loops']), 'loops in', len({l['row'] for l in R['loops']}), 'rows on one string;', 'ravels' if K['ravels'] and not K['bad'] else 'does NOT ravel', '; legs seen where knitting puts them:', f"{K['clear']:.0%} clearly, {K['seen'] - K['clear']:.0%} faintly", '; does not match plain knitting at (row, column):', K['unexplained'] or 'nowhere')
