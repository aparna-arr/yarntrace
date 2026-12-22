"""Follows the yarn through lace, by way of its holes. Knitters anchor themselves on the holes and on the columns between them; so does this.

Every hole of a known lace pattern is a yarn over, at a known place in the build (build3d.py). The holes found in the photo are put on the grid
the pattern says they lie on, which fixes where each loop is. The legs seen then decide which pattern it is (which way its decreases lean).
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import stitches as st, build3d as b3

# patterns with one hole to a repeat: stitches wide, rows
KNOWN = {'yo, ssk': (2, ['yo, ssk', 'p2']), 'ssk, yo': (2, ['ssk, yo', 'p2']), 'k2tog, yo': (2, ['k2tog, yo', 'p2']), 'yo, k2tog': (2, ['yo, k2tog', 'p2']), 'yo, k2tog every row': (2, ['yo, k2tog'])}

def holes(im, lo=.03, hi=.3):
    """Where the ground shows: patches without yarn texture. Sizes are shares of the shorter side. -> [(x, y, radius)]"""
    s = 640 / min(im.shape[:2]); g = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); g = cv2.GaussianBlur(cv2.cvtColor(g, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1.); e = 0
    for d in ((1, 0), (0, 1)): e = e + (cv2.Sobel(g, cv2.CV_32F, *d) ** 2).sum(-1)
    e = np.log(cv2.GaussianBlur(e, (0, 0), 7) + 1); loc = cv2.GaussianBlur(e, (0, 0), 70); d = e - loc; t, _ = cv2.threshold(np.clip((d - d.min()) / np.ptp(d) * 255, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU); m = (d < d.min() + t / 255 * np.ptp(d)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))); n, _, S, C = cv2.connectedComponentsWithStats(m); out = []
    for k in range(1, n):
        r = np.sqrt(S[k, 4] / np.pi)
        if lo * 640 / 2 < r < hi * 640 / 2: out.append((*(C[k] / s), r / s))
    return np.array(out).reshape(-1, 3)

def net(H, size):
    """Puts the holes on a grid. -> [(score, {hole: (column, row)}, across step, up step)], best first"""
    c = H[:, :2]; n = len(c); D = c[None] - c[:, None]; I = ~np.eye(n, dtype=bool); d = D[I]; near = np.sort(np.hypot(*D.T) + np.diag([9e9] * n), 0)[0]; p = np.median(near); out = []
    def votes(v): v = v[np.hypot(*v.T) < 2.6 * p]; w = np.exp(-((v[:, None] - v[None]) ** 2).sum(-1) / 2 / (.13 * p) ** 2).sum(1); K = []; [K.append(v[i]) for i in np.argsort(-w) if all(np.hypot(*(v[i] - k)) > .35 * p for k in K) and len(K) < 7]; return K
    for t in votes(d[(d[:, 0] > 0) & (np.abs(d[:, 1]) < 1.3 * d[:, 0])]):
        for u in votes(d[(d[:, 1] < 0) & (np.abs(d[:, 0]) < 1.3 * -d[:, 1])]):
            if abs(t[0] * u[1] - t[1] * u[0]) < .45 * np.hypot(*t) * np.hypot(*u): continue
            best = {}
            for seed in range(n):                                # grow from each hole, expecting the next one where its placed neighbours point
                at = {seed: (0, 0)}; place = {(0, 0): seed}; todo = [seed]
                while todo:
                    i = todo.pop(0); a = at[i]
                    for q, v in (((1, 0), t), ((-1, 0), -t), ((0, 1), u), ((0, -1), -u)):
                        b = (a[0] + q[0], a[1] + q[1])
                        if b in place: continue
                        back = place.get((a[0] - q[0], a[1] - q[1])); v = v if back is None else (v + c[i] - c[back]) / 2; g = np.hypot(*(c - c[i] - v).T); j = int(g.argmin())
                        if g[j] < .33 * np.hypot(*v) and j not in at: at[j] = b; place[b] = j; todo.append(j)
                if len(at) > len(best): best = at
            if len(best) < 4: continue
            A = np.array(list(best.values()), float); X = np.c_[A, np.ones(len(A))]; m, *_ = np.linalg.lstsq(X, c[list(best)], rcond=None); res = np.sqrt(((X @ m - c[list(best)]) ** 2).sum(1).mean()) / p; cells = abs(np.linalg.det(m[:2])); skew = abs(np.linalg.det(m[:2])) / np.hypot(*m[0]) / np.hypot(*m[1]); fill = len(best) * cells / (size[0] * size[1])
            out.append((len(best) / n * np.exp(-(res / .35) ** 2) * min(1, fill / .5) * skew, best, m[0], m[1]))
    return sorted(out, key=lambda r: -r[0])

def middle(f, X, T, thick=.3, res=20):
    """The hole that belongs to each yarn over: the point furthest from any yarn, close to it. -> {loop: (x, y)}"""
    lo = X[:, :2].min(0) - 1; q = np.round((X[:, :2] - lo) * res).astype(int); m = np.full((q[:, 1].max() + res, q[:, 0].max() + res), 255, np.uint8); cv2.polylines(m, [q.reshape(-1, 1, 2)], False, 0, max(1, int(thick * res))); D = cv2.distanceTransform(m, cv2.DIST_L2, 5); out = {}
    for i, l in enumerate(f['path']):
        if l[0] != 'yo': continue
        x, y = ((X[T == i][:, :2].mean(0) - lo) * res).astype(int); r = int(.8 * res); y0, x0 = max(0, y - r), max(0, x - r); w = D[y0:y + r, x0:x + r]; k = np.unravel_index(w.argmax(), w.shape); out[l] = np.array([x0 + k[1], y0 + k[0]]) / res + lo
    return out

_made = {}
def made(name, w, h, wide=1.3, tall=1.4):
    """A piece of the pattern w repeats wide and h high, pulled into shape. -> f, X, T, holes"""
    if (name, w, h) not in _made:
        from relax import relax
        a, rows = KNOWN[name]; b = len(rows); f = st.knit(a * w + 4, [f"k2, ({rows[r % b]}) x{w}, k2" if r % 2 == 0 else f"p2, ({rows[r % b]}) x{w}, p2" for r in range(b * h)]); X, T, _ = b3.string(f); X, T = relax(f, X, T, wide, tall, rounds=600); _made[name, w, h] = f, X, T, middle(f, X, T)
    return _made[name, w, h]

def fit(im, F, sure, H, at, name, thick=.3, D=.6, spread=.17, ang=np.radians(20)):
    """Lays the pattern over the holes at grid places `at`. -> dict(score, X in the photo, T, f, ...). Score: nats by which the legs seen speak for it."""
    from follow import spots
    a, rows = KNOWN[name]; b = len(rows); ij = np.array(list(at.values())); lo = ij.min(0) - 1; w, h = ij.max(0) - lo + 2; f, X, T, M = made(name, int(w), int(h) + 1); S = np.zeros(len(X)); W = b3.seen(X, T, S, thick, longest=1.); Y = {}
    for r in sorted({l[1] for l in M}):
        for k, l in enumerate(sorted((l for l in M if l[1] == r), key=lambda l: M[l][0])): Y[k, r // b if b > 1 else r] = M[l] * [1, -1]
    P = np.array([Y[i - lo[0], j - lo[1]] for i, j in at.values()]); C = H[list(at), :2]; A, *_ = np.linalg.lstsq(np.c_[P, np.ones(len(P))], C, rcond=None); res = C - np.c_[P, np.ones(len(P))] @ A; step = 1 / np.array([a, b3.RHO * b])
    def warp(q): q = q * [1, -1]; e, _ = spots(P, res, q, np.full(len(q), -1), k=8, step=step); return np.c_[q, np.ones(len(q))] @ A + e
    unit = np.sqrt(abs(np.linalg.det(A[:2]))); c = np.array([(x[0] + x[-1]) / 2 for x in F]); v = np.array([x[-1] - x[0] for x in F]); an = np.arctan2(v[:, 1], v[:, 0]); mid = warp(np.array([(p[0] + p[-1])[:2] / 2 for p, _, _ in W])); e0, e1 = warp(np.array([p[0][:2] for p, _, _ in W])), warp(np.array([p[-1][:2] for p, _, _ in W])); d = e1 - e0; pa = np.arctan2(d[:, 1], d[:, 0]); area = im.shape[0] * im.shape[1]
    _, far = spots(P, res, np.array([(p[0] + p[-1])[:2] / 2 for p, _, _ in W]) * [1, -1], np.full(len(W), -1), k=1, step=step); inside = (far < .75) & (mid > 0).all(1) & (mid < im.shape[1::-1]).all(1); near = cKDTree(C).query(c)[0] < .75 * np.sqrt(abs(np.linalg.det(A[:2])) * a * b * b3.RHO)
    w = np.clip(np.hypot(*d.T) / unit / .8, .3, 1) * inside; r2 = ((c[:, None] - mid[None]) ** 2).sum(-1) / unit ** 2; t = (an[:, None] - pa[None] + np.pi / 2) % np.pi - np.pi / 2; G = (D * w * np.exp(-r2 / 2 / spread ** 2 - t * t / 2 / ang ** 2) / (2 * np.pi * spread ** 2 * unit ** 2) * np.pi / ang / np.sqrt(2 * np.pi)).sum(1)
    base = sure.sum() / area; s = sure[near] * np.log((.35 * base + G[near]) / base); slots = D * w.sum() * np.median(sure[sure > np.median(sure)]); return dict(score=float(s.sum()), slots=float(slots), legs=int(near.sum()), f=f, X=np.c_[warp(X[:, :2]), X[:, 2] * unit], T=T, inside=spots(P, res, X[:, :2] * [1, -1], np.full(len(X), -1), k=1, step=step)[1] < .75, unit=unit, name=name, pieces=[(warp(p[:, :2]), l, k) for (p, l, k), o in zip(W, inside) if o])

def draw(im, R, size=1000):
    """The string over the photo: blue where it starts, red where it ends, thick in front, thin behind. Only where holes pin it down."""
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); v = cv2.addWeighted(v, .7, v * 0, 0, 0); X, ok = R['X'], R['inside']; lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_TURBO)[0]; q = np.round(X[:, :2] * z * 8).astype(int); t = max(2, int(.08 * R['unit'] * z)); I = np.flatnonzero(ok[:-1] & ok[1:]); lo, hi = I.min(), I.max()
    J = I[::4]; N = {i: q[i:i + 6][ok[i:i + 6]] for i in J}     # short overlapping stretches, furthest first
    for i in sorted(J, key=lambda i: X[i:i + 6, 2].mean()):
        front = X[i:i + 6, 2].mean() > 0; w = t if front else max(2, int(.65 * t)); cv2.polylines(v, [N[i]], False, (0, 0, 0), w + 2, cv2.LINE_AA, 3)
        for k in (i - 4, i): cv2.polylines(v, [N[k]], False, tuple(int(x) for x in lut[int(20 + 215 * (k - lo) / (hi - lo + 1))]), w, cv2.LINE_AA, 3) if k in N else None
    return v

def trace(net_, im):
    """-> the best pattern fitted (see fit), with `lead`: nats by which it beats the best pattern whose decreases lean the other way, and `sure`: may the answer be given?
    None if too few holes lie on a grid. A photo turned on its side fits badly all round and comes out as not sure."""
    import follow
    H = holes(im); G = net(H, im.shape) if len(H) > 5 else []
    if not G or G[0][0] < .4 or len(G[0][1]) < 12: return None
    at = G[0][1]; F, sure = follow.pool(net_, im, [np.hypot(*G[0][2]) / 2]); R = sorted((fit(im, F, sure, H, at, m) for m in KNOWN), key=lambda r: r['slots'] - r['score']); net_score = lambda r: r['score'] - r['slots']; kind = lambda r: 'ssk' in r['name']
    other = max((net_score(r) for r in R if kind(r) != kind(R[0])), default=-1e9); lead = net_score(R[0]) - other; return dict(R[0], lead=lead, sure=lead >= 3 and net_score(R[0]) > -12, grid=G[0], holes=H, all=[(r['name'], round(net_score(r), 1)) for r in R])

if __name__ == '__main__':                                       # python3 lace.py weights.pth in.jpg out.jpg
    import sys, eval_legs
    im = cv2.imread(sys.argv[2]); R = trace(eval_legs.load(sys.argv[1]), im)
    if R is None: sys.exit("can't tell: the holes don't lie on a grid, or there are fewer than 12")
    cv2.imwrite(sys.argv[3], draw(im, R)); print(len(R['grid'][1]), 'holes on the grid;', 'pattern: ' + R['name'] if R['sure'] else "can't tell which way the decreases lean", R['all'])
