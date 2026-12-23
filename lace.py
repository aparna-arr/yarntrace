"""Follows the yarn through lace, by way of its holes. Knitters anchor themselves on the holes and on the columns between them; so does this.

Every hole of a known lace pattern is a yarn over, at a known place in the build (build3d.py). The holes found in the photo are put on the grid
the pattern says they lie on, which fixes where each loop is. The legs seen then decide which pattern it is (which way its decreases lean).
"""
import json, pathlib, numpy as np, cv2
from scipy.spatial import cKDTree
import stitches as st, build3d as b3

# patterns with one hole to a repeat: stitches wide, rows
KNOWN = {'yo, ssk': (2, ['yo, ssk', 'p2']), 'ssk, yo': (2, ['ssk, yo', 'p2']), 'k2tog, yo': (2, ['k2tog, yo', 'p2']), 'yo, k2tog': (2, ['yo, k2tog', 'p2']), 'yo, k2tog every row': (2, ['yo, k2tog'] * 2),
         'yo, k2tog moved over': (2, ['yo, k2tog', 'p2', 'k2tog, yo', 'p2']), 'yo, ssk moved over': (2, ['yo, ssk', 'p2', 'ssk, yo', 'p2']),
         'cdd, double yo': (3, ['cdd, yo, yo', 'k, p2', 'k3', 'p3', 'yo, yo, cdd', 'p, k, p', 'k3', 'p3']), 'k2tog, ssk, double yo': (4, ['yo, k2tog, ssk, yo', 'p3, k', 'k4', 'p4', 'ssk, yo, yo, k2tog', 'p, k, p2', 'k4', 'p4']),
         'ssk, k2tog, double yo': (4, ['yo, ssk, k2tog, yo', 'p3, k', 'k4', 'p4', 'k2tog, yo, yo, ssk', 'p, k, p2', 'k4', 'p4']),
         'cdd, 3 between': (6, ['k3, yo, cdd, yo', 'p6', 'yo, cdd, yo, k3', 'p6']), 'ssk, k2tog ladder': (4, ['ssk, yo, yo, k2tog', 'p, k, p2']), 'yo, k2tog and yo, p2tog': (2, ['yo, k2tog', 'yo, p2tog'])}          # the second mesh is TECHknitting's and Aelder's basic net: holes in brick order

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

def by_colour(im, lo=.02, hi=.3, kinds=2, which=None):
    """The same where the ground has a colour of its own: two colours are fitted to the photo, the rarer one is the ground. Works on light ground and in fuzzy yarn, where texture fails. kinds: how many colours to fit, which: the one to take, 0 the darkest. -> [(x, y, radius)]"""
    s = 640 / min(im.shape[:2]); L = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 2.); x = L[::4, ::4].reshape(-1, 3); cv2.setRNGSeed(0)
    lab = cv2.kmeans(x, kinds, None, (3, 60, .05), 5, cv2.KMEANS_PP_CENTERS)[1].ravel(); r = np.eye(kinds)[lab]
    def logp(x): d = [x - m for m in mu]; return np.stack([np.log(w[k] + 1e-9) - .5 * np.linalg.slogdet(V[k])[1] - .5 * ((d[k] @ np.linalg.inv(V[k])) * d[k]).sum(-1) for k in range(kinds)], -1)
    for _ in range(25):
        w = r.mean(0); mu = (r.T @ x) / (r.sum(0)[:, None] + 1e-9); V = [(r[:, k, None] * (x - mu[k])).T @ (x - mu[k]) / (r[:, k].sum() + 1e-9) + np.eye(3) * 4 for k in range(kinds)]; l = logp(x); r = np.exp(l - l.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    k = int(np.argmin(w)) if which is None else int(np.argsort(mu[:, 0])[which]); l = logp(L); m = cv2.morphologyEx((l.argmax(-1) == k).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))); n, _, S, C = cv2.connectedComponentsWithStats(m); r = np.sqrt(S[:, 4] / np.pi)
    return np.array([(*(C[i] / s), r[i] / s) for i in range(1, n) if lo * 320 < r[i] < hi * 320]).reshape(-1, 3)

def grounds(im, many=False):
    """The holes for each way of taking the ground: two colours, or three where shadows between the stitches are dark and the ground is light, or the other way round. many: six colours, for yarn of many colours, where one of three takes yarn in as well: only to be asked when the others don't fit, it also takes in small gaps."""
    S = [by_colour(im, kinds=6, which=k) for k in (0, 5)] if many else [by_colour(im)] + [by_colour(im, kinds=3, which=k) for k in (0, 2)]; return [h for h in S if len(h) > 5]

def net(H, size):
    """Puts the holes on a grid. -> [(score, {hole: (column, row)}, across step, up step)], best first"""
    c = H[:, :2]; n = len(c); D = c[None] - c[:, None]; I = ~np.eye(n, dtype=bool); d = D[I]; near = np.sort(np.hypot(*D.T) + np.diag([9e9] * n), 0)[0]; p = np.median(near); out = []
    def votes(v): v = v[np.hypot(*v.T) < 2.6 * p]; w = np.exp(-((v[:, None] - v[None]) ** 2).sum(-1) / 2 / (.13 * p) ** 2).sum(1); K = []; [K.append(v[i]) for i in np.argsort(-w) if all(np.hypot(*(v[i] - k)) > .35 * p for k in K) and len(K) < 7]; return K
    for t in votes(d[(d[:, 0] > 0) & (np.abs(d[:, 1]) < 1.3 * d[:, 0])]):
        for u in votes(d[(d[:, 1] < 0) & (np.abs(d[:, 0]) < 1.3 * -d[:, 1])]):
            if abs(t[0] * u[1] - t[1] * u[0]) < .45 * np.hypot(*t) * np.hypot(*u): continue
            best = {}; B = np.linalg.inv(np.stack([t, u])); step = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            for seed in sorted(range(n), key=lambda i: -H[i, 2])[:12]:                   # grow from each of the clearest holes, surest step first
                if seed in best: continue
                at = {seed: (0, 0)}; place = {(0, 0): seed}; took = 0
                def expect(b):                                   # where the holes already placed round about say this one is: the steps bend with the fabric
                    N = [(q, place[q]) for q in ((b[0] + x, b[1] + y) for x in range(-2, 3) for y in range(-2, 3)) if q in place]; q = np.array([k for k, _ in N], float) - b; w = np.exp(-(q ** 2).sum(1) / 3); r = c[[i for _, i in N]] - q @ np.stack([t, u])
                    X = np.c_[np.ones(len(q)), q] * w[:, None]; return np.linalg.solve(X.T @ X + np.diag([1e-6, .3, .3]), X.T @ (r * w[:, None]))[0]
                while True:
                    new = {}
                    for i, a in at.items():
                        for q in step:
                            b = (a[0] + q[0], a[1] + q[1])
                            if b in place or b in new: continue
                            g = np.hypot(*((c - expect(b)) @ B).T); j = int(np.where([k in at for k in range(n)], 9, g).argmin()); new[b] = g[j] if j not in at else 9, j
                    took = 0
                    for b, (g, j) in sorted(new.items(), key=lambda x: x[1][0]):
                        if g < (.25 if took else .33) and j not in at: at[j] = b; place[b] = j; took += 1
                    if not took: break
                if len(at) > len(best): best = at
            if len(best) < 4: continue
            A = np.array(list(best.values()), float); X = np.c_[A, np.ones(len(A))]; m, *_ = np.linalg.lstsq(X, c[list(best)], rcond=None); res = np.sqrt(((X @ m - c[list(best)]) ** 2).sum(1).mean()) / p; cells = abs(np.linalg.det(m[:2])); skew = abs(np.linalg.det(m[:2])) / np.hypot(*m[0]) / np.hypot(*m[1]); fill = len(best) * cells / (size[0] * size[1])
            out.append((len(best) / n * np.exp(-(res / .35) ** 2) * min(1, fill / .5) * skew, best, m[0], m[1]))
            if skew > .3 and (two := taking_turns(c, best, m[:2])): out.append((len(two) / n * np.exp(-(res / .35) ** 2) * min(1, len(two) * cells / 2 / (size[0] * size[1]) / .5) * skew, *rows_of(c, two), 'turns'))
    plain = max((r[0] for r in out if len(r) < 5), default=0); return sorted((r[:4] for r in out if len(r) < 5 or r[0] > 1.25 * plain), key=lambda r: -r[0])          # one steady grid if that will do

def taking_turns(c, at, m):
    """Rows of holes that take turns, each a third over from the last and back, are two grids in one. Finds the second: holes left over that all lie at the same place between the first. -> {hole: (column, row)} for both, or None"""
    on = list(at); left = [i for i in range(len(c)) if i not in at]; B = np.linalg.inv(m)
    if len(left) < .5 * len(on): return None
    near = [on[k] for k in cKDTree(c[on]).query(c[left])[1]]; f = np.array([at[j] for j in near]) + (c[left] - c[near]) @ B; g = f - np.floor(f); d = (g[:, None] - g[None] + .5) % 1 - .5; ok = np.hypot(*np.moveaxis(d, 2, 0)) < .2; k = int(ok.sum(1).argmax()); s = g[k] + d[ok[k], k].mean(0)
    if not .3 < s[1] < .7: return None
    two = {i: (a, 2 * b) for i, (a, b) in at.items()}; have = set(two.values())
    for i, a, e in sorted(zip(left, np.round(f - s).astype(int), np.hypot(*(f - s - np.round(f - s)).T)), key=lambda x: x[2]):
        q = (int(a[0]), 2 * int(a[1]) + 1)
        if e < .25 and q not in have: two[i] = q; have.add(q)
    return two if len(two) >= 1.5 * len(on) else None

def rows_of(c, at):
    """-> the same places counted along two steady steps, as in chart(), and those steps"""
    A = np.array(list(at.values()), float); odd = A[:, 1] % 2; m, *_ = np.linalg.lstsq(np.c_[A, np.ones(len(A)), odd], c[list(at)], rcond=None); n = int(round(-2 * m[3] @ m[0] / (m[0] @ m[0]))); return {i: (x + y // 2 * n, y) for i, (x, y) in at.items()}, m[0], m[1] - n * m[0] / 2

def big(H):
    """Only the big holes, where there are clearly two sizes: the small ones may be gaps between strands."""
    if len(H) < 9: return H
    o = np.argsort(H[:, 2]); r = np.log(H[o, 2]); k = min(range(1, len(r)), key=lambda k: r[:k].var() * k + r[k:].var() * (len(r) - k)); return H[o[k:]] if np.median(r[k:]) - np.median(r[:k]) > np.log(1.6) else H

def grids(im):
    """-> [(best grid, holes)] for each way of finding holes that sees one, best first"""
    S = [h for f in (holes, by_colour) for h in [f(im)] if len(h) > 5]; S += [b for h in S for b in [big(h)] if 5 < len(b) < len(h)]; return sorted(((g, h) for h in S for g in net(h, im.shape)[:1]), key=lambda x: -x[0][0])

def middle(f, X, T, thick=.3, res=20):
    """The hole that belongs to each yarn over: the point furthest from any yarn, close to it. Two yarn overs never share one: the nearer has it, the other takes the next best place. -> {loop: (x, y)}"""
    lo = X[:, :2].min(0) - 1; q = np.round((X[:, :2] - lo) * res).astype(int); m = np.full((q[:, 1].max() + res, q[:, 0].max() + res), 255, np.uint8); cv2.polylines(m, [q.reshape(-1, 1, 2)], False, 0, max(1, int(thick * res))); D = cv2.distanceTransform(m, cv2.DIST_L2, 5); out = {}; todo = []; own = {}
    for i, l in enumerate(f['path']):
        if l[0] != 'yo' or i and f['path'][i - 1][:2] == l[:2]: continue
        # two yarn overs side by side make one big hole
        two = f['path'][i + 1:i + 2] and f['path'][i + 1][:2] == l[:2]; todo.append((l, (X[(T == i) | (T == i + 1) & bool(two)][:, :2].mean(0) - lo) * res, int((1.2 if two else .8) * res)))
    at = {l: c for l, c, _ in todo}; size = {l: r for l, _, r in todo}
    while todo:
        l, c, r = todo.pop(); x, y = c.astype(int); y0, x0 = max(0, y - r), max(0, x - r); w = D[y0:y + r, x0:x + r].copy(); oy, ox = np.mgrid[y0:y0 + w.shape[0], x0:x0 + w.shape[1]]
        for p in own.get(l, []): w[np.hypot(ox - p[0], oy - p[1]) < .5 * res] = -1
        k = np.unravel_index(w.argmax(), w.shape); p = np.array([x0 + k[1], y0 + k[0]]); b = next((n for n, z in out.items() if np.hypot(*(z - p)) < .4 * res), None)
        if b is not None and w.max() > 0:
            lose = b if np.hypot(*(p - at[l])) < np.hypot(*(out[b] - at[b])) else l; own.setdefault(lose, []).append(p); todo.append((lose, at[lose], size[lose]))
            if lose is l: continue
            del out[b]
        out[l] = p
    return {l: out[l] / res + lo for l in f['path'] if l in out}

_made = {}; OVERS = 1.8, 1.4                                     # yarn in a yarn over, in stitch widths: knitters differ, and it changes how the lace hangs, so both are tried
def made(name, w, h, over=OVERS[0], wide=1., tall=1.2):
    """A piece of the pattern w repeats wide and h high, pulled into shape. -> f, X, T, holes"""
    if (name, w, h, over) not in _made:
        from relax import relax
        a, rows = KNOWN[name]; b = len(rows); f = st.knit(a * w + 4, [f"k2, ({rows[r % b]}) x{w}, k2" if r % 2 == 0 else f"p2, ({rows[r % b]}) x{w}, p2" for r in range(b * h)]); X, T, _ = b3.string(f); X, T = relax(f, X, T, wide, tall, rounds=600, over=over); _made[name, w, h, over] = f, X, T, middle(f, X, T)
    return _made[name, w, h, over]

_tile = {}; TILES = pathlib.Path(__file__).parent / 'examples' / 'lace_tiles.json'
def tiled(name, w, h, over=OVERS[0]):
    """The same, any size: one repeat from the middle of a small pulled piece, laid side by side. A big piece pulled at once crumples, and in the middle of real lace every repeat looks alike.
    -> path (what stitch each loop is), X, T, holes"""
    a, rows = KNOWN[name]; b = len(rows)
    if not _tile and TILES.exists():                             # pulling takes minutes, so the repeats are kept; `python3 lace.py tiles` makes them anew after a change to KNOWN, build3d.py or relax.py
        for n, t in json.loads(TILES.read_text()).items():
            n, o = n.rsplit(' @', 1)
            if KNOWN.get(n) == (t['wide'], t['rows']): _tile[n, float(o)] = {(r, s): (k, np.array(P), None if m is None else np.array(m)) for r, s, k, P, m in t['loops']}, np.array(t['across']), np.array(t['up']), *t['at']
    if (name, over) not in _tile:
        u, v = 5, max(3, -(-10 // b)); f, X, T, M = made(name, u, v, over); at = {}
        for i, l in enumerate(f['path']):
            if l[1] < 0 or not 2 <= l[2] < 2 + a * u: continue
            q, s = divmod(l[2] - 2, a); at[u - 1 - q if l[1] % 2 == 0 else q, l[1] // b, l[1] % b, s] = i           # right side rows run right to left
        mean = {k: X[T == i].mean(0) for k, i in at.items()}; inner = lambda k: 0 < k[0] < u - 1 and 1 < k[1] * b + k[2] < b * v - 2; step = lambda i, j: np.median([mean[k[0] + i, k[1] + j, *k[2:]] - mean[k] for k in mean if inner(k) and inner((k[0] + i, k[1] + j, *k[2:]))], 0); dx, dy = step(1, 0), step(0, 1); kx, ky = u // 2, v // 2
        _tile[name, over] = {(r, s): (f['path'][at[kx, ky, r, s]][0], X[T == at[kx, ky, r, s]] - kx * dx - ky * dy, M.get(f['path'][at[kx, ky, r, s]])) for r in range(b) for s in range(a)}, dx * [1, 1, 0], dy * [1, 1, 0], kx, ky
    C, dx, dy, kx, ky = _tile[name, over]; return lay(name, w, h, C, dx, dy, kx, ky)

def lay(name, w, h, C, dx, dy, kx=0, ky=0):
    """w x h repeats of a tile. -> as tiled()"""
    a, rows = KNOWN[name]; b = len(rows); L, X, T, M = [], [], [], {}
    for r in range(b * h):
        for n in range(a * w):
            q, s = divmod(n, a); q = w - 1 - q if r % 2 == 0 else q; kind, P, m = C[r % b, s]; l = (kind, r, n); d = q * dx + r // b * dy; X.append(P + d); T += [len(L)] * len(P); L.append(l)
            if m is not None: M[l] = m - (kx * dx + ky * dy)[:2] + d[:2]
    return dict(path=L), np.concatenate(X), np.array(T), M

def holes_each(name):
    """Holes to a repeat in one row of holes."""
    S = st.parse(KNOWN[name][1][0]); return sum(s == 'yo' and S[i - 1] != 'yo' for i, s in enumerate(S))

def chart(name, M):
    """Where the pattern has its holes. M: from made(). -> {(stitch, row): place in the piece}, and the two steps that lead from hole to hole"""
    a, rows = KNOWN[name]; R = {}
    for l in M: R.setdefault(l[1], []).append(M[l])
    each = a / holes_each(name); r0 = min(R); gap = np.median([np.diff(sorted(p[0] for p in v)).mean() for v in R.values()]) / each; mid = {r: np.mean([p[0] for p in v]) for r, v in R.items()}; b = len(rows); many = len({r % b for r in R}); off = {r: each * int(round((mid[r0 + (r - r0) % b] - mid[r0]) / gap / each)) for r in R} if each < a else {r: a / many * min((k for k in range(-3 * many, 3 * many + 1) if (k % many == 0) == ((r - r0) % b == 0)), key=lambda k: abs((mid[r0 + (r - r0) % b] - mid[r0]) / gap / a * many - k)) for r in R}; r1 = sorted(R)[1]          # told from the first repeat: over many rows the columns lean. Rows of holes share the repeat out evenly, by halves of a stitch if need be; they are names of places, how far over the holes really sit is in the piece
    return {(each * k + off[r], r): p for r, v in R.items() for k, p in enumerate(sorted(v, key=lambda p: p[0]))}, np.array([[each, 0], [off[r1], r1 - r0]])

def ways(B, t, u):
    """The ways the grid seen (steps t, u) can be the pattern's (steps B): rows run across the photo, columns up, roughly square to each other. -> [(leaning, 2x2: grid place -> stitch, row)], straightest first"""
    out = []
    for q in np.ndindex(5, 5, 5, 5):
        q = np.array(q).reshape(2, 2) - 2
        if abs(q[0, 0] * q[1, 1] - q[0, 1] * q[1, 0]) != 1: continue
        G = q @ B; A = np.linalg.inv(G) @ np.stack([t, u]); x, y = A; nx, ny = np.hypot(*x), np.hypot(*y)          # photo steps of one stitch and one row
        if x[0] > .7 * nx and y[1] < -.7 * ny and .35 < ny / nx < 1.7 and abs(x @ y) < .5 * nx * ny: out.append((abs(x @ y) / nx / ny + abs(np.log(ny / nx / .8)), G))
    return sorted(out, key=lambda g: g[0])

def fit(im, F, sure, H, at, name, thick=.3, D=.6, spread=.17, ang=np.radians(20), G=None, over=OVERS[0], tile=None):
    """Lays the pattern over the holes at grid places `at`. G: from ways(). tile: from taut.tile(), in place of the kept ones. -> dict(score, X in the photo, T, f, ...). Score: nats by which the legs seen speak for it."""
    from follow import spots
    a, rows = KNOWN[name]; b = len(rows); ij = np.array(list(at.values())) @ G; w, h = np.ptp(ij, 0); size = int(-(-w // a)) + 4, int(-(-h // b)) + 3; f, X, T, M = lay(name, *size, *tile) if tile else tiled(name, *size, over); S = np.zeros(len(X)); W = b3.seen(X, T, S, thick, longest=1.); Y, B = chart(name, M); each = B[0, 0]; K = {k: v * [1, -1] for k, v in Y.items()}; ok = []
    for m in range(-60, 60):                                     # slide the holes onto the piece, away from its edges
        for n in range(-60, 60):
            q = ij - ij[0] + np.array(min(K)) + [m, n] @ B
            if all(tuple(p) in K for p in q[[q[:, 0].argmin(), q[:, 0].argmax(), q[:, 1].argmin(), q[:, 1].argmax()]]) and all(tuple(p) in K for p in q): ok.append((np.abs(q.mean(0) - np.mean(list(K), 0)).sum(), m, n, (int(q[0, 1]) % b, int(round(q[0, 0] / each)) % holes_each(name))))
    if not ok: return None
    C = H[list(at), :2]; tries = []
    for part in {o[3] for o in ok}:                              # rows of holes that take turns sit unevenly (about a third and two thirds over), so which row is which shows in how well they fit
        _, m, n, _ = min(o for o in ok if o[3] == part); P = np.array([K[tuple(q)] for q in ij - ij[0] + np.array(min(K)) + [m, n] @ B]); A, *_ = np.linalg.lstsq(np.c_[P, np.ones(len(P))], C, rcond=None); res = C - np.c_[P, np.ones(len(P))] @ A; tries.append((float((res ** 2).sum()), part, P, A, res))
    miss, _, P, A, res = min(tries, key=lambda t: t[0]); b = abs(np.linalg.det(B)) / each; step = 1 / np.array([each, b3.RHO * b])
    def warp(q): q = q * [1, -1]; e, _ = spots(P, res, q, np.full(len(q), -1), k=8, step=step); return np.c_[q, np.ones(len(q))] @ A + e
    unit = np.sqrt(abs(np.linalg.det(A[:2]))); c = np.array([(x[0] + x[-1]) / 2 for x in F]); v = np.array([x[-1] - x[0] for x in F]); an = np.arctan2(v[:, 1], v[:, 0]); mid = warp(np.array([(p[0] + p[-1])[:2] / 2 for p, _, _ in W])); e0, e1 = warp(np.array([p[0][:2] for p, _, _ in W])), warp(np.array([p[-1][:2] for p, _, _ in W])); d = e1 - e0; pa = np.arctan2(d[:, 1], d[:, 0]); area = im.shape[0] * im.shape[1]
    _, far = spots(P, res, np.array([(p[0] + p[-1])[:2] / 2 for p, _, _ in W]) * [1, -1], np.full(len(W), -1), k=1, step=step); inside = (far < .75) & (mid > 0).all(1) & (mid < im.shape[1::-1]).all(1); near = cKDTree(C).query(c)[0] < .75 * np.sqrt(abs(np.linalg.det(A[:2])) * each * b * b3.RHO)
    w = np.clip(np.hypot(*d.T) / unit / .8, .3, 1) * inside; r2 = ((c[:, None] - mid[None]) ** 2).sum(-1) / unit ** 2; t = (an[:, None] - pa[None] + np.pi / 2) % np.pi - np.pi / 2; G = (D * w * np.exp(-r2 / 2 / spread ** 2 - t * t / 2 / ang ** 2) / (2 * np.pi * spread ** 2 * unit ** 2) * np.pi / ang / np.sqrt(2 * np.pi)).sum(1)
    base = sure.sum() / area; s = sure[near] * np.log((.35 * base + G[near]) / base); slots = D * w.sum() * np.median(sure[sure > np.median(sure)]); return dict(score=float(s.sum()), slots=float(slots), legs=int(near.sum()), miss=float(np.sqrt(miss / len(C)) / unit), f=f, X=np.c_[warp(X[:, :2]), X[:, 2] * unit], T=T, inside=spots(P, res, X[:, :2] * [1, -1], np.full(len(X), -1), k=1, step=step)[1] < .75, unit=unit, name=name, pieces=[(warp(p[:, :2]), l, k) for (p, l, k), o in zip(W, inside) if o])

def draw(im, R, size=1000):
    """The string over the photo: blue where it starts, red where it ends, thick in front, thin behind. Only where holes pin it down."""
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); v = cv2.addWeighted(v, .7, v * 0, 0, 0); X, ok = R['X'], R['inside']; lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_TURBO)[0]; q = np.round(X[:, :2] * z * 8).astype(int); t = max(2, int(.08 * R['unit'] * z)); I = np.flatnonzero(ok[:-1] & ok[1:]); lo, hi = I.min(), I.max()
    J = I[::4]; N = {i: q[i:i + 6][ok[i:i + 6]] for i in J}     # short overlapping stretches, furthest first
    for i in sorted(J, key=lambda i: X[i:i + 6, 2].mean()):
        front = X[i:i + 6, 2].mean() > 0; w = t if front else max(2, int(.65 * t)); cv2.polylines(v, [N[i]], False, (0, 0, 0), w + 2, cv2.LINE_AA, 3)
        for k in (i - 4, i): cv2.polylines(v, [N[k]], False, tuple(int(x) for x in lut[int(20 + 215 * (k - lo) / (hi - lo + 1))]), w, cv2.LINE_AA, 3) if k in N else None
    return v

def decreases(name):
    """What sets one mesh apart from another: how it decreases, not in which order or where. (Which of a pair comes first is too close to call: small changes to a photo turn it round.)"""
    return tuple(list(sorted(s for s in st.parse(KNOWN[name][1][0]) if st.ST[s][0] > 1)) + ([str(KNOWN[name][0]), str(len(KNOWN[name][1]))] if KNOWN[name][0] > 2 else []))

def trace(net_, im, pattern=None):
    """-> the best pattern fitted (see fit), with `lead`: nats by which it beats the best pattern whose decreases lean the other way, and `sure`: may the answer be given?
    pattern: its name in KNOWN if you know what was knitted: then only its path is looked for. None if too few holes lie on a grid. A photo turned on its side fits badly all round and comes out as not sure."""
    import follow, legnet
    A = [(g, h) for g, h in grids(im) if g[0] >= .4 and len(g[1]) >= 12]
    if not A: return None
    p, known, _ = legnet.stitch(net_, im); legs = {}; T = [t for t in (on_grid(net_, im, g, h, p if known else None, legs) for g, h in A) if t]          # which grid is the pattern's is not known beforehand either: the legs decide
    if not T: return None
    R = max(T, key=lambda t: t['all'][0][1]); R = dict(R, known=known, seen=legs[R['stitch']])
    if pattern: return next((dict(R, **{**r, 'sure': True, 'given': True, 'pulled': [(pattern, round(r['net'], 1), r['ratio'], r['astray'])]}) for r in sorted(pulled(im, *legs[R['stitch']], R['holes'], *R['grid'][1:], [pattern]), key=lambda r: sum(r['astray']))), None)
    return pull(net_, im, R, legs)

def together(net_, ims, names=None):
    """Several photos of one piece of lace. One spot is often too close to call, and all of them were knitted the same way, so their nats add up. names: patterns to weigh. -> ([(name, nats)], best first; lead over the best whose decreases lean the other way; how many photos count)"""
    import collections
    T = [(im, R) for im in ims if (R := trace(net_, im))]; names = names or [m for m, _ in collections.Counter(a for _, R in T for a, _ in R['all'][:4]).most_common(5)]; S = []
    for im, R in T:
        b = {m: max((r['net'] for r in P if r['name'] == m and r['ratio']), default=None) for P in [pulled(im, *R['seen'], R['holes'], *R['grid'][1:], names)] for m in names}
        if None not in b.values(): S.append(b)              # a pattern that can't be laid over one of them would drop out of the sum there
    A = sorted(((m, sum(b[m] for b in S)) for m in names), key=lambda a: -a[1]) if S else []; return A, min((A[0][1] - s for m, s in A if decreases(m) != decreases(A[0][0])), default=0.) if A else 0., len(S)

def on_grid(net_, im, grid, H, p, legs):
    """The best pattern on one grid of holes. p: stitch size if known. legs: found so far, by stitch size."""
    import follow
    at, t, u = grid[1:]; kind = lambda r: decreases(r['name']); net_score = lambda r: r['score'] - r['slots']; W = {m: ways(chart(m, tiled(m, 3, 3)[3])[1], t, u) for m in KNOWN}; W = {m: w[0] for m, w in W.items() if w}
    if not W: return None
    low = min(w[0] for w in W.values()); W = {m: w[1] for m, w in W.items() if w[0] < low + .5}; size = {m: np.hypot(*(np.linalg.inv(g) @ np.stack([t, u]))[0]) for m, g in W.items()}
    if p and any(abs(np.log(s / p)) < .3 for s in size.values()): W = {m: W[m] for m, s in size.items() if abs(np.log(s / p)) < .3}          # the same holes can be a mesh of small stitches or of big ones: the legs seen tell their size
    else: p = float(np.median(list(size.values())))
    if p not in legs: legs[p] = follow.pool(net_, im, [p])
    F, sure = legs[p]; R = [max(r, key=net_score) for r in ([r for r in (fit(im, F, sure, H, at, m, G=g, over=o) for o in OVERS) if r] for m, g in W.items()) if r]; R.sort(key=net_score, reverse=True)
    if not R: return None
    other = max((net_score(r) for r in R if kind(r) != kind(R[0])), default=None); lead = 0. if other is None else net_score(R[0]) - other          # nothing to weigh it against: no answer
    return dict(R[0], lead=lead, sure=lead >= 5 and net_score(R[0]) > -12, grid=grid, holes=H, stitch=p, all=[(r['name'], round(net_score(r), 1)) for r in R])

def pull(net_, im, R, legs, most=4):
    """R with its string pulled tight and moved onto the yarn in the photo. The pattern is named before the string is moved: bent onto the yarn, a wrong one fits nearly as well. A string pulled tight is a second opinion: if it names the same decreases by a clear lead, that makes a doubtful name sure.
    Whether this lace is pulled tight or has loops with a length of their own, the yarn tells: the string that leaves least of it uncovered, and least lies over open holes."""
    n = lambda r: r['net']; kind = lambda r: decreases(r['name']); P = pulled(im, *legs[R['stitch']], R['holes'], *R['grid'][1:], list(dict.fromkeys(a for a, _ in R['all']))[:most]); same = [r for r in P if r['name'] == R['name']]
    if not same: return R
    A = sorted((r for r in P if r['ratio']), key=n, reverse=True); lead = min((n(A[0]) - n(r) for r in A if kind(r) != kind(A[0])), default=0.) if A and A[0]['name'] == R['name'] else 0.; Q = min(same, key=lambda r: sum(r['astray']))
    return dict(R, **{k: Q[k] for k in ('X', 'T', 'inside', 'unit', 'pieces', 'ratio', 'astray')}, lead=max(lead, R['lead']), sure=(R['sure'] or lead >= 5 and n(A[0]) > -12) and Q['astray'][1] < .25, pulled=[(r['name'], round(n(r), 1), r['ratio'], r['astray']) for r in P])

RATIOS = None, 3.4, 4.2                                          # how many times as thick as the yarn a stitch is, in stretched lace; None: loops with a length of their own, as in lace that isn't pulled tight

def pulled(im, F, sure, H, at, t, u, names):
    """The patterns `names` laid as knitted and as yarn pulled tight between the holes as the photo has them (taut.py), then moved onto the yarn seen. -> as fit(), best first. [] if yarn and ground can't be told apart."""
    import taut
    from texture import several
    M = taut.yarn(im, H[list(at)]); flip = np.array([1, -1])
    if M is None: return []
    def one(j):
        m, q = j; a, rows = KNOWN[m]; w = ways(chart(m, tiled(m, 3, 3)[3])[1], t, u)
        if not w: return None
        G = w[0][1]; x, y = np.linalg.inv(G) @ np.stack([t, u]); r = max((r for r in (fit(im, F, sure, H, at, m, G=G, over=o) for o in OVERS) if r), key=lambda r: r['score'] - r['slots'], default=None) if q is None else fit(im, F, sure, H, at, m, G=G, tile=taut.tile(m, a, rows, a * x * flip, len(rows) * y * flip, q * np.sqrt(a * len(rows))))
        if r is None: return None
        X = taut.settle(r['X'], r['inside'], *M, r['unit']); return dict(r, X=X, net=r['score'] - r['slots'], ratio=q, moved=float(np.linalg.norm((X - r['X'])[r['inside'], :2], axis=1).mean() / r['unit']), astray=taut.astray(X, r['inside'], *M, r['unit']), **weigh(X, r['T'], r['inside'], r['unit'], F, sure, im.shape))
    R = [r for r in several(one, [(m, q) for m in names for q in RATIOS]) if r]; return sorted(R, key=lambda r: -r['net'])

def weigh(X, T, ok, unit, F, sure, shape, thick=.26, D=.6, spread=.17, ang=np.radians(20)):
    """How well the string explains the legs seen, where it lies now: as in fit()."""
    flip = np.array([unit, -unit]); U = np.c_[X[:, :2] / flip, X[:, 2] / unit]; W = b3.seen(U, T, np.zeros(len(U)), thick, longest=1.); a, b = (np.array([p[k][:2] for p, _, _ in W]) * flip for k in (0, -1)); mid, d = (a + b) / 2, b - a; on = cKDTree(X[ok, :2]); inside = (on.query(mid)[0] < .1 * unit) & (mid > 0).all(1) & (mid < shape[1::-1]).all(1); c = np.array([(x[0] + x[-1]) / 2 for x in F]); v = np.array([x[-1] - x[0] for x in F]); near = on.query(c)[0] < .5 * unit
    w = np.clip(np.hypot(*d.T) / unit / .8, .3, 1) * inside; r2 = ((c[:, None] - mid[None]) ** 2).sum(-1) / unit ** 2; t = (np.arctan2(v[:, 1], v[:, 0])[:, None] - np.arctan2(d[:, 1], d[:, 0])[None] + np.pi / 2) % np.pi - np.pi / 2; G = (D * w * np.exp(-r2 / 2 / spread ** 2 - t * t / 2 / ang ** 2) / (2 * np.pi * spread ** 2 * unit ** 2) * np.pi / ang / np.sqrt(2 * np.pi)).sum(1); base = sure.sum() / shape[0] / shape[1]
    return dict(score=float((sure[near] * np.log((.35 * base + G[near]) / base)).sum()), slots=float(D * w.sum() * np.median(sure[sure > np.median(sure)])), legs=int(near.sum()), pieces=[(p[:, :2] * flip, l, k) for (p, l, k), o in zip(W, inside) if o])

def places(at, c, b):
    """Where the holes round about say grid place b is. -> (x, y), how many of its eight neighbours are holes that were seen"""
    N = [(q, i) for i, q in at.items() if max(abs(q[0] - b[0]), abs(q[1] - b[1])) <= 2 and q != b]
    if len(N) < 3: return c.mean(0), 0
    q = np.array([k for k, _ in N], float) - b; w = np.exp(-(q ** 2).sum(1) / 3); o = (-1.) ** np.abs(q); X = np.c_[np.ones(len(q)), q, 1 - o, 1 - o.prod(1)] * w[:, None]          # rows that take turns may sit unevenly
    return np.linalg.solve(X.T @ X + np.diag([1e-6, 1e-6, 1e-6, .3, .3, .3]), X.T @ (c[[i for _, i in N]] * w[:, None]))[0], sum(max(abs(k[0]), abs(k[1])) == 1 for k in q)

def faults(im):
    """What doesn't fit the grid of holes, whatever the pattern: every hole is a yarn over, so a place without one or a hole in between is a departure. -> [dict(at, size, name)], or None if the holes don't lie on a grid.
    Judged only where at least six of the eight places round about are as they should be."""
    A = grids(im); full = [h for g, h in A if g[0] >= .6 and not any(len(h) < len(k) and np.isin(h[:, 0], k[:, 0]).all() for _, k in A)]; A = [a for a in A if a[0][0] >= .4]             # a finder that sees no grid sees no holes
    if not A: return None
    G, H = A[0]
    if len(G[1]) < 12: return None
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(float); at, c = G[1], H[:, :2]; t, u = G[2:]; near = min(np.hypot(*t), np.hypot(*u), np.hypot(*(t + u)), np.hypot(*(t - u))); usual = np.median(H[list(at), 2]); have = {q: i for i, q in at.items()}; out = []; lo, hi = np.min(list(have), 0), np.max(list(have), 0); every = np.concatenate([H, *full])
    off = {q: np.hypot(*(places(at, c, q)[0] - c[i])) / near for i, q in at.items()}; calm = lambda b: np.median([d for q, d in off.items() if max(abs(q[0] - b[0]), abs(q[1] - b[1])) < 2]) < .13          # where the grid itself is crooked nothing is concluded
    if sum(H[i, 2] > .6 * usual for i in range(len(H)) if i not in at) > .25 * len(at): return None          # too many holes left over: not the pattern's grid
    for b in ((x, y) for x in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1)):
        if b in have: continue
        p, n = places(at, c, b)
        if n < 6 or not calm(b) or not (.25 * near < p).all() or not (p < np.array(im.shape[1::-1]) - .25 * near).all(): continue
        d = np.hypot(*(every[:, :2] - p).T); r = max(2, int(.4 * usual)); see = lambda x, y: np.median(lab[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1].reshape(-1, 3), 0); bare = [see(*c[have[k]]) for k in have if max(abs(k[0] - b[0]), abs(k[1] - b[1])) == 1]; yarn = [see(*((c[have[k]] + c[have[m]]) / 2)) for k in have for m in have if k < m and max(abs(k[0] - b[0]), abs(k[1] - b[1]), abs(m[0] - b[0]), abs(m[1] - b[1])) == 1 and max(abs(k[0] - m[0]), abs(k[1] - m[1])) == 1]; here = see(*p)
        if np.linalg.norm(here - np.median(bare, 0)) < np.linalg.norm(here - np.median(yarn, 0)): continue          # bare ground, though no hole was made out
        if (d < np.maximum(.35 * near, every[:, 2])).any(): continue                       # a hole is there, only smaller or not quite in place
        out.append(dict(at=p, size=near / 2, name='no hole where the pattern has one: a yarn over was missed or closed up'))
    for i in range(len(H)):
        if i in at or H[i, 2] < .6 * usual: continue
        q = np.array([a for a in at.values()]); k = np.argsort(np.hypot(*(c[list(at)] - c[i]).T))[0]; b = tuple(q[k]); _, n = places(at, c, b)
        if n < 8 or not calm(b) or min(np.hypot(*(c[j] - c[i])) for j in at) < 1.1 * (usual + H[i, 2]) / 2: continue
        out.append(dict(at=c[i], size=H[i, 2] * 1.3, name='a hole the pattern does not have: an accidental yarn over or a dropped stitch'))
    return out

def tile(a): tiled(a[0], 1, 1, a[1]); return _tile[a]

if __name__ == '__main__':                                       # python3 lace.py weights.pth in.jpg out.jpg
    import sys, eval_legs
    if sys.argv[1:] == ['tiles']:
        TILES.unlink(missing_ok=True); from concurrent.futures import ProcessPoolExecutor as Pool; J = [(n, o) for n in KNOWN for o in OVERS]; _tile.update(zip(J, Pool().map(tile, J)))
        TILES.write_text(json.dumps({f'{n} @{o}': dict(wide=KNOWN[n][0], rows=KNOWN[n][1], loops=[(r, s, k, P.round(3).tolist(), None if m is None else np.round(m, 3).tolist()) for (r, s), (k, P, m) in C.items()], across=dx.tolist(), up=dy.tolist(), at=[kx, ky]) for (n, o), (C, dx, dy, kx, ky) in _tile.items()})); sys.exit()
    im = cv2.imread(sys.argv[2]); R = trace(eval_legs.load(sys.argv[1]), im)
    if R is None: sys.exit("can't tell: the holes don't lie on a grid, or there are fewer than 12")
    cv2.imwrite(sys.argv[3], draw(im, R)); print(len(R['grid'][1]), 'holes on the grid;', 'pattern: ' + R['name'] + (' (or the pair the other way round)' if 'k2tog' in R['name'] and 'ssk' in R['name'] else '') if R['sure'] else "can't tell which way the decreases lean", R['all'])
