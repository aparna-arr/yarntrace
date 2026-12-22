"""Reads knit and purl stitches from a photo, stitch by stitch, and gives the fabric back as one string.

A knit stitch shows its two legs. A purl stitch shows two arcs across the row: its head, and the strand between it and the next stitch, half a stitch over (TECHknitting's "heads and arms";
build3d.seen gives the same places). So the known fabric says what marks to expect at every place of the stitch grid, and the marks the network finds say which of the two each stitch is.
"""
import numpy as np, cv2
import build3d as b3, stitches as st

RHO = b3.RHO; NX, NY, NA = 24, 18, 18                            # table of what is expected where: across a stitch, up a row, direction
SPREAD, TURN, REST = .1, np.radians(16), .35                       # REST: marks that belong to nothing, per stitch

def piece(faces):
    """faces: rows from the bottom up, 1 = purl as seen from the front. -> the fabric as stitches.knit gives it"""
    return st.knit(faces.shape[1], [['kp'[int(x) ^ r % 2] for x in (row if r % 2 else row[::-1])] for r, row in enumerate(faces)])

def shows(face):
    """What the build shows of one stitch: [(across, up, direction, length)], in stitch widths and rows, for knit (0) or purl (1)."""
    f = piece(np.full((8, 8), face)); X, T, S = b3.string(f); out = []; lo = b3.layout(f)[8]; kinds = {}
    for p, l, k in b3.seen(X, T, S, .3):
        if f['path'][l][1] == 4 and 2 < abs((p[0] + p[-1])[0] / 2 - lo[0]) < 5: kinds.setdefault(k, []).append(p)
    M = [(p[0, :2] + p[-1, :2]) / 2 - lo for v in kinds.values() for p in v]; D = [p[-1, :2] - p[0, :2] for v in kinds.values() for p in v]
    for m, d in zip(M, D): out.append(((m[0] + .5) % 1, m[1] / RHO % 1, np.arctan2(d[1], d[0]) % np.pi, np.hypot(*d)))
    seen = []
    for o in out:
        if all(max(abs(o[0] - q[0]), abs(o[1] - q[1])) > .03 for q in seen): seen.append(o)
    return seen

def tables():
    """-> (3, NA, NY, NX): how many marks to expect per stitch, spread over place and direction. 0 knit among knit: a leg shows from one crossing to the next. 1 purl. 2 a knit row between purl rows: its legs show only about the crossing itself. The legs lean as photos show them, 10 to 35 degrees; an arc is seen whole or as two halves."""
    G = np.zeros((3, NA, NY, NX)); a, y, x = np.meshgrid((np.arange(NA) + .5) * np.pi / NA, (np.arange(NY) + .5) / NY, (np.arange(NX) + .5) / NX, indexing='ij')
    def add(f, w, px, py, pa, s=SPREAD, t=TURN): dx, dy, da = (x - px + .5) % 1 - .5, ((y - py + .5) % 1 - .5) * RHO, (a - pa + np.pi / 2) % np.pi - np.pi / 2; g = np.exp(-(dx ** 2 + dy ** 2) / 2 / s ** 2 - da ** 2 / 2 / t ** 2); G[f] += w * g / g.sum()
    for o in shows(0):
        for f, y0 in ((0, o[1]), (2, .5)): add(f, .8, o[0], y0, np.pi / 2 + np.sign(o[2] - np.pi / 2) * np.radians(22))
    head, foot = max(shows(1), key=lambda o: o[1]), min(shows(1), key=lambda o: o[1]); low = np.mean([o[1] for o in shows(1) if o is not head])
    for px, py, bow in ((head[0], head[1], -1), (foot[0], low, 1)):          # an arch bows up, the strand between two stitches hangs down
        add(1, .45, px, py, 0.)
        for d in (-1, 1): add(1, .2, px + .22 * d, py - .1, (bow * d * np.radians(35)) % np.pi) if bow < 0 else add(1, .2, px + .22 * d, py + .1, (d * np.radians(35)) % np.pi)
    return G * NA * NY * NX                                      # times the area of a stitch in (stitches x rows x half turns) = density

TAB = tables()

COST = float(TAB.mean((1, 2, 3)).mean()) + REST; LOG = np.log((TAB + REST) / COST)                                          # marks expected per stitch

def look(G, c, a):
    """G: (3, 2) lower left corner of stitch (0, 0), step to the next stitch, step to the next row. A stitch is a place where a loop is pulled through the one below: its lower edge is the middle of that one, its upper edge its own middle.
    There and nowhere else knit differs from purl. -> for each mark: (column, row), and nats for knit, purl, lone knit row"""
    uv = (c - G[0]) @ np.linalg.inv(G[1:]); k = np.floor(uv).astype(int); f = uv - k; ang = (a - np.arctan2(G[1, 1], G[1, 0])) % np.pi
    return k, LOG[:, np.minimum((ang / np.pi * NA).astype(int), NA - 1), np.minimum((f[:, 1] * NY).astype(int), NY - 1), np.minimum((f[:, 0] * NX).astype(int), NX - 1)]

def chain(E):
    """E: (3, rows, columns) nats. Sum over all ways to knit and purl each column, each stitch either way with even odds: a lone knit has purl above and below, others come at least in twos. -> nats per column"""
    K, P, I = E; n = P.shape[1]; h = np.log(2); no = np.full(n, -1e9); p, i, a, b = P[0] - h, I[0] - h, K[0] - h, K[0] - h; add = np.logaddexp       # states: purl, lone knit, first of several knits, a later one (or cut by the edge)
    for r in range(1, len(P)): p, i, a, b = add(add(p, i), b) + P[r] - h, p + I[r] - h, p + K[r] - h, add(a, b) + K[r] - h
    return add(add(p, i), add(a, b))

def score(G, c, a, w, size, p=None):
    """Nats by which stitches on grid G explain marks (places c, directions a, both y up, weights w) from a patch of the given area better than marks strewn at random.
    The stitches may be all alike, alike along each column (ribbing), alike along each row (garter, welts), or each for itself (seed, basketweave); the last is a lot to believe and has to earn it. p: stitch size, if the network was sure of it."""
    area = abs(np.linalg.det(G[1:]))
    if area < 1 or np.linalg.det(G[1:]) < 0: return -1e9
    k, L = look(G, c, a); k = k - k.min(0); m = k.max(0) + 1; E = np.stack([np.bincount(k @ [1, m[0]], w * l, m.prod()).reshape(m[1], m[0]) for l in L]); n = w.sum(); two = lambda e: (np.logaddexp(e[0], e[1]) - np.log(2)).sum()
    said = np.logaddexp.reduce([two(E.sum((1, 2))), two(E.sum(1)), chain(E.sum(2, keepdims=True)).sum(), chain(E).sum()]) - np.log(4)
    u, v = G[1:]; r = np.log(np.hypot(*v) / np.hypot(*u) / .68) / .22; x = u @ v / area / .12; t = np.arctan2(u[1], u[0]) / np.radians(15); z = 0 if p is None else np.log(np.hypot(*u) / p) / .2
    return float(said - n * np.log(area * n / size / COST) - (size / area * COST - n) - (r * r + x * x + t * t + z * z) / 2)

def climb(G, c, a, w, size, p, start=.12, stop=.015, keep=None):
    """Small moves of the grid that explain the marks better. keep: how strongly it holds to where it starts."""
    G0 = G.copy(); far = lambda H: 0. if keep is None else keep * (((H - G0) / p) ** 2 * np.array([[1], [30], [30]])).sum(); best = score(G, c, a, w, size, p); s = start; mid = (c.mean(0) - G[0]) @ np.linalg.inv(G[1:])
    while s > stop:
        moved = False
        for r, col in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)):
            for d in (-s, s):
                H = G.copy(); e = d * p * (1 if r == 0 else .4); H[r, col] += e
                if r: H[0, col] -= e * mid[r - 1]                # turn and stretch about the middle of the patch
                v = score(H, c, a, w, size, p) - far(H)
                if v > best: best, G, moved = v, H, True
        if not moved: s /= 2
    return best, G

def begin(c, a, w, p, size, turns=np.radians(np.arange(-32, 33, 8)), wide=(.7, .8, .9, 1., 1.12, 1.25, 1.4), high=(.42, .5, .6, .72, .86)):
    """The best grid for one patch, from nothing but the stitch size p the network found (which may be up to 40 percent off)."""
    R = []
    for h in turns:
        u = np.array([np.cos(h), np.sin(h)]); v = np.array([-u[1], u[0]])
        for P in wide:
            for q in high:
                B = np.stack([u * p * P, v * p * P * q])
                for x in range(6):
                    for y in range(6): G = np.r_[(c.mean(0) - np.array([x, y]) / 6 @ B)[None], B]; R.append((score(G, c, a, w, size, p), G))
    R.sort(key=lambda r: -r[0]); return sorted((climb(G, c, a, w, size, p) for _, G in R[:12]), key=lambda r: -r[0])

def marks(net, im, p=None):
    """-> (c, a, w, stitch size): where the network sees pieces of yarn (y up), which way they run, how sure it is. Legs and bars are not told apart: that is what the grid is for."""
    import follow, legnet
    if p is None: p = legnet.stitch(net, im)[0]
    F, s = follow.pool(net, im, [p]); F = np.array([(f[0], f[-1]) for f in F]).reshape(-1, 2, 2) * [1, -1]; v = F[:, 1] - F[:, 0]; ok = s > .15; return F.mean(1)[ok], np.arctan2(v[:, 1], v[:, 0])[ok], np.minimum(s[ok] / np.median(s[ok]), 1.5) if ok.any() else s[ok], p

def cover(c, a, w, p, H, W):
    """Grids for the whole photo (H x W) from its marks. Starts where they are clearest and carries the grid on from patch to patch, letting it bend. -> dict(patches: [(centre, grid, nats per mark)], ...) or None if no patch looks like knit and purl stitches"""
    if len(c) < 12: return None
    def patch(m, r): I = (np.abs(c - m) < r).all(1); lo, hi = np.maximum(m * [1, -1] - r, 0), np.minimum(m * [1, -1] + r, [W, H]); return I, float(np.prod(np.maximum(hi - lo, 0)))
    S = []; r = min(4 * p, min(H, W) / 2); X, Y = (np.unique(np.clip(np.linspace(0, n, max(1, min(4, int(n / r))) + 2)[1:-1], r, n - r)) for n in (W, H))
    for x in X:
        for y in Y:
            m = np.array([x, -y]); I, size = patch(m, r)
            if I.sum() >= 12: v, G = begin(c[I], a[I], w[I], p, size)[0]; S.append((v, m, G))
    if not S: return None
    v, m, G = max(S, key=lambda q: q[0]); P = np.hypot(*G[1]); r = min(3 * P, min(H, W) / 2); step = 1.5 * P; I, size = patch(m, r); first = climb(G, c[I], a[I], w[I], size, P); done = {(0, 0): (m, first[1], first[0] / max(w[I].sum(), 1))}; todo = [(0, 0)]
    while todo:                                                  # best explained patches first
        k = max(todo, key=lambda q: done[q][2]); todo.remove(k); _, G, g = done[k]
        if g < .1: continue
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = k[0] + d[0], k[1] + d[1]; n = m + np.array(q) * step
            if q in done or not (0 <= n[0] <= W and 0 <= -n[1] <= H): continue
            I, size = patch(n, r)
            if w[I].sum() < 8: continue
            u, B = climb(G, c[I], a[I], w[I], size, P, start=.06, keep=25.); done[q] = n, B, u / w[I].sum(); todo.append(q)
    return dict(c=c, a=a, w=w, P=P, patches=list(done.values()), nats=v)

def stitches(R):
    """Every stitch in the photo: where it lies and how much speaks for purl over knit. -> {(column, row): (corners' grid, nats)}"""
    from scipy.spatial import cKDTree
    M = np.array([m for m, _, _ in R['patches']]); G = np.array([g for _, g, _ in R['patches']]); g = np.array([x for *_, x in R['patches']]); near = cKDTree(M[g > .1] if (g > .1).any() else M); G = G[g > .1] if (g > .1).any() else G; M = near.data
    def place(ij):                                               # where a point of the grid lies: the patches round about, blended
        ij = np.atleast_2d(np.asarray(ij, float)); x = G[0, 0] + ij @ G[0, 1:]
        for _ in range(6): d, i = near.query(x, k=min(4, len(M))); d, i = d.reshape(len(x), -1), i.reshape(len(x), -1); t = np.exp(-(d / R['P'] / 1.2) ** 2 / 2) + 1e-9; x = (((G[i, 0] + ij[:, :1, None] * G[i, 1] + ij[:, 1:, None] * G[i, 2])) * t[..., None]).sum(1) / t.sum(1)[:, None]
        return x, d[:, 0]
    E = {}; _, i = near.query(R['c'])
    for n, j in enumerate(i):
        k, L = look(G[j], R['c'][n:n + 1], R['a'][n:n + 1]); k = tuple(k[0].tolist()); E.setdefault(k, np.zeros(3)); E[k] += R['w'][n] * L[:, 0]
    Q = np.array(list(E)); _, far = place(Q + .5); E = {k: np.array([np.logaddexp(e[0], e[2]) - np.log(2), e[1]]) for (k, e), d in zip(E.items(), far) if d < 1.1 * R['P']}
    return E, place

def pattern(E, most=8, trust=.6):
    """Knitting repeats. -> [(nats, columns, rows of the repeat, {(column, row): (nats for purl over knit, most of it because the column is sunk?)})], best first. Every stitch of a repeat costs a guess, so a short repeat is believed before a long one.
    0 columns: every column for itself, all its rows alike (ribbing of any kind); 0 rows: every row for itself. Purl columns between knit ones sink in, and then show little or nothing. trust: marks are not independent of each other."""
    K = np.array(list(E)); V = np.array(list(E.values())) * trust; out = []
    for m, n in [(m, n) for m in range(1, most + 1) for n in range(1, most + 1)] + [(0, 1), (1, 0)]:
        k = np.stack([K[:, 0] % m if m else K[:, 0], K[:, 1] % n if n else K[:, 1]], 1); u, i = np.unique(k, axis=0, return_inverse=True); e = np.stack([np.bincount(i.ravel(), V[:, g]) for g in (0, 1)]); sunk = np.zeros(len(u), bool)
        if n == 1 and m > 1: sunk = e[1] < 0; e[1] = np.logaddexp(e[1], 0) - np.log(2)          # 0: marks strewn at random
        out.append((float((np.logaddexp(e[0], e[1]) - np.log(2)).sum()) - len(u) - np.log(max(m, 1) * max(n, 1) + (m * n == 0) * most), m, n, {tuple(q.tolist()): (float(d), bool(s)) for q, d, s in zip(u, e[1] - e[0], sunk)}))
    out = [o for o in out if not any(s for _, s in o[3].values()) or any(d < 0 for d, _ in o[3].values())]          # sunk between what?
    return sorted(out, key=lambda o: -o[0])

def at(o, i, j): return o[3].get((i % o[1] if o[1] else i, j % o[2] if o[2] else j), (0., False))

def faces(o, E):
    """-> knit 0 / purl 1 for every stitch of the piece in the photo, bottom row first, and the column and row it starts at"""
    K = np.array(list(E)); lo, hi = K.min(0), K.max(0); return np.array([[at(o, i, j)[0] > 0 for i in range(lo[0], hi[0] + 1)] for j in range(lo[1], hi[1] + 1)], int), lo

def name(o, rho):
    """In a knitter's words."""
    F = {k: d > 0 for k, (d, _) in o[3].items()}; P = [F[k] for k in sorted(F)]; runs = lambda v: ', '.join(f"{'kp'[a]}{n}" for a, n in turned(v))
    if not any(P): return 'knit stitches only; purl columns sunk between them would not show'
    if all(P): return 'purl side of plain fabric' if rho < .64 else 'garter stitch, pulled together' if rho > .95 else "purl bumps all over: purl side or garter stitch, can't tell which"
    if o[2] == 1: return 'ribbing: ' + runs(P)
    if o[1] == 1: return 'garter stitch, stretched' if o[2] == 2 else 'rows, from the bottom up, as seen from this side: ' + runs(P)
    if o[1] == o[2] == 2 and P[0] == P[3] != P[1] == P[2]: return 'seed stitch'
    return f'repeat of {o[1]} stitches and {o[2]} rows'

def turned(v):
    """Runs of a repeat, starting where a run starts."""
    s = next((i for i in range(len(v)) if v[i] != v[i - 1] and not v[i]), 0); v = v[s:] + v[:s]; out = []
    for x in v:
        if out and out[-1][0] == x: out[-1][1] += 1
        else: out.append([x, 1])
    return out

def trace(net, im, p=None):
    """-> dict: name, sure (may it be believed), X, T, f: the yarn as one string (x, y in the photo, z towards the viewer, in stitches), faces, odd: stitches that look the other way round than the repeat says. None if nothing fits, or for lace."""
    import lace
    if any(g[0] >= .5 and len(g[1]) >= 12 for g, _ in lace.grids(im)): return None          # holes in a grid are yarn overs: lace.py
    return read(*marks(net, im, p), *im.shape[:2])

def read(c, a, w, p, H, W):
    """trace() from the marks on. Knit columns look the same upside down, only half a stitch over; next to purl columns or rows it shows which way up the photo is, so there both are tried. down: is it upside down? None: can't tell"""
    A = upright(c, a, w, p, H, W)
    if A is None or not 0 < A['faces'].mean() < 1: return A and dict(A, down=None)
    B = upright(np.array([W, -H]) - c, a, w, p, H, W)
    gain = -np.inf if B is None else B['score'] - A['score']; down = None if abs(gain) < 5 else bool(gain > 0)
    if gain <= 0 or B['nats'] < 0: return dict(A, down=down)
    X = B['X'].copy(); X[:, :2] = np.array([W, H]) - X[:, :2]; turn = B['place']; return dict(B, X=X, place=lambda ij: (np.array([W, -H]) - turn(ij)[0], turn(ij)[1]), down=down)

def upright(c, a, w, p, H, W):
    R = cover(c, a, w, p, H, W)
    if R is None: return None
    E, place = stitches(R)
    if len(E) < 6: return None
    O = pattern(E); o = O[0]; G = [g for _, g, x in R['patches'] if x > .1] or [R['patches'][0][1]]; rho = float(np.median([np.hypot(*g[2]) / np.hypot(*g[1]) for g in G])); F, lo = faces(o, E); same = lambda q: (faces(q, E)[0] != F).mean() < .1
    other = [q for q in O[1:] if not same(q)]; lead = o[0] - other[0][0] if other else np.inf; f = piece(F); X, T, S = b3.string(f); N = b3.layout(f); uv = np.c_[X[:, 0] - N[:, 0].min() + .5 + lo[0], X[:, 1] / RHO + lo[1]]; xy, far = place(uv)
    odd = [k for k, e in E.items() if (e[1] - e[0]) * (1 if at(o, *k)[0] < 0 else -1) > 9 and not at(o, *k)[1]]
    return dict(name=name(o, rho), sure=bool(R['nats'] > 15 and o[0] > 10 and lead > 3 and .45 < rho < 1.1), nats=R['nats'], lead=lead, score=o[0], repeat=o, rho=rho, other=[(round(o[0] - q[0], 1), name(q, rho)) for q in other[:4]], P=R['P'], X=np.c_[xy * [1, -1], X[:, 2] * R['P']], T=T, S=S, f=f, inside=far < 1.1 * R['P'], faces=F, start=lo, E=E, place=place, odd=odd, unit=R['P'])

def draw(im, R, size=1000):
    """The string over the photo, blue where it starts, red where it ends; pieces behind are thin."""
    import lace
    return lace.draw(im, R, size)

if __name__ == '__main__':                                       # python3 texture.py weights.pth in.jpg out.jpg
    import sys, eval_legs, fabric3d
    im = cv2.imread(sys.argv[2]); R = trace(eval_legs.load(sys.argv[1]), im)
    if R is None: sys.exit("can't tell: no knit or purl stitches found")
    cv2.imwrite(sys.argv[3], draw(im, R)); print(R['name'] if R['sure'] else f"can't tell; closest: {R['name']}", f"({R['nats']:.0f} nats, ahead by {R['lead']:.0f}){' photo upside down' if R['down'] else ''};", R['faces'].size, 'stitches on one string; stitches that look the other way round:', [tuple(np.round(R['place'](np.array(k) + .5)[0][0] * [1, -1]).astype(int).tolist()) for k in R['odd']] or 'none')
