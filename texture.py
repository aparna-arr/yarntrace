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

def pieces():
    """[(weight, across, up, direction)] for each of the three looks: the marks one stitch leaves, see tables()"""
    L = [[], [], []]
    for o in shows(0):
        for f, y0 in ((0, o[1]), (2, .5)): L[f].append((.8, o[0], y0, np.pi / 2 + np.sign(o[2] - np.pi / 2) * np.radians(22)))
    head, foot = max(shows(1), key=lambda o: o[1]), min(shows(1), key=lambda o: o[1]); low = np.mean([o[1] for o in shows(1) if o is not head])
    for px, py, bow in ((head[0], head[1], -1), (foot[0], low, 1)):          # an arch bows up, the strand between two stitches hangs down
        L[1].append((.45, px, py, 0.))
        for d in (-1, 1): L[1].append((.2, px + .22 * d, py - .1, (bow * d * np.radians(35)) % np.pi) if bow < 0 else (.2, px + .22 * d, py + .1, (d * np.radians(35)) % np.pi))
    return L

MARKS = pieces()

def tables():
    """-> (3, NA, NY, NX): how many marks to expect per stitch, spread over place and direction. 0 knit among knit: a leg shows from one crossing to the next. 1 purl. 2 a knit row between purl rows: its legs show only about the crossing itself. The legs lean as photos show them, 10 to 35 degrees; an arc is seen whole or as two halves."""
    G = np.zeros((3, NA, NY, NX)); a, y, x = np.meshgrid((np.arange(NA) + .5) * np.pi / NA, (np.arange(NY) + .5) / NY, (np.arange(NX) + .5) / NX, indexing='ij')
    def add(f, w, px, py, pa, s=SPREAD, t=TURN): dx, dy, da = (x - px + .5) % 1 - .5, ((y - py + .5) % 1 - .5) * RHO, (a - pa + np.pi / 2) % np.pi - np.pi / 2; g = np.exp(-(dx ** 2 + dy ** 2) / 2 / s ** 2 - da ** 2 / 2 / t ** 2); G[f] += w * g / g.sum()
    for f, L in enumerate(MARKS):
        for m in L: add(f, *m)
    return G * NA * NY * NX                                      # times the area of a stitch in (stitches x rows x half turns) = density

TAB = tables()

COST = float(TAB.mean((1, 2, 3)).mean()) + REST; LOG = np.log((TAB + REST) / COST)                                          # marks expected per stitch

def ruler(W):
    """W: for the columns of one repeat (width, from, to), widths 1 on average: how wide each looks and which part of it, 0 to 1 across, is in sight. None: all alike, all in sight.
    Ribbing draws together until its purl columns lie partly behind the knit ones. -> (column number -> place along the row, the way back)"""
    if W is None: return (lambda i: i), (lambda u: u)
    m = len(W); e = np.r_[0, np.cumsum(W[:, 0])]; e *= m / e[-1]
    def there(i): r = np.floor(i / m); i = i - r * m; j = np.minimum(i.astype(int), m - 1); f, a, b = i - j, W[j, 1], W[j, 2]; tuck = np.maximum(np.minimum(f - b, 1 - f), 0) - np.maximum(np.minimum(a - f, f), 0); return r * m + e[j] + (np.clip(f - a, 0, b - a) + tuck) / (b - a) * W[j, 0]          # what is out of sight goes in behind the knit column and comes back
    def back(u): r = np.floor(u / m); u = u - r * m; j = np.clip(np.searchsorted(e, u, 'right') - 1, 0, m - 1); return r * m + j + W[j, 1] + np.clip((u - e[j]) / W[j, 0], 0, 1 - 1e-9) * (W[j, 2] - W[j, 1])
    return there, back

def behind(W, i):
    """Is this place along a row out of sight behind a knit column?"""
    if W is None: return np.zeros(np.shape(i), bool)
    j = np.floor(i).astype(int); return (i - j < W[j % len(W), 1]) | (i - j > W[j % len(W), 2])

def scale(W): return 1. if W is None else float((W[:, 2] - W[:, 1]).mean())      # share of the fabric in sight

def look(G, c, a, W=None):
    """G: (3, 2) lower left corner of stitch (0, 0), step to the next stitch, step to the next row. A stitch is a place where a loop is pulled through the one below: its lower edge is the middle of that one, its upper edge its own middle.
    There and nowhere else knit differs from purl. -> for each mark: (column, row), and nats for knit, purl, lone knit row"""
    uv = (c - G[0]) @ np.linalg.inv(G[1:]); uv[:, 0] = ruler(W)[1](uv[:, 0]); k = np.floor(uv).astype(int); f = uv - k; ang = (a - np.arctan2(G[1, 1], G[1, 0])) % np.pi
    return k, LOG[:, np.minimum((ang / np.pi * NA).astype(int), NA - 1), np.minimum((f[:, 1] * NY).astype(int), NY - 1), np.minimum((f[:, 0] * NX).astype(int), NX - 1)] + np.log(scale(W))

def chain(E):
    """E: (3, rows, columns) nats. Sum over all ways to knit and purl each column, each stitch either way with even odds: a lone knit has purl above and below, others come at least in twos. -> nats per column"""
    K, P, I = E; n = P.shape[1]; h = np.log(2); no = np.full(n, -1e9); p, i, a, b = P[0] - h, I[0] - h, K[0] - h, K[0] - h; add = np.logaddexp       # states: purl, lone knit, first of several knits, a later one (or cut by the edge)
    for r in range(1, len(P)): p, i, a, b = add(add(p, i), b) + P[r] - h, p + I[r] - h, p + K[r] - h, add(a, b) + K[r] - h
    return add(add(p, i), add(a, b))

def score(G, c, a, w, size, p=None, W=None):
    """Nats by which stitches on grid G explain marks (places c, directions a, both y up, weights w) from a patch of the given area better than marks strewn at random.
    The stitches may be all alike, alike along each column (ribbing), alike along each row (garter, welts), or each for itself (seed, basketweave); the last is a lot to believe and has to earn it. p: stitch size, if the network was sure of it."""
    area = abs(np.linalg.det(G[1:]))
    if area < 1 or np.linalg.det(G[1:]) < 0: return -1e9
    k, L = look(G, c, a, W); k = k - k.min(0); m = k.max(0) + 1; E = np.stack([np.bincount(k @ [1, m[0]], w * l, m.prod()).reshape(m[1], m[0]) for l in L]); n = w.sum(); two = lambda e: (np.logaddexp(e[0], e[1]) - np.log(2)).sum()
    said = np.logaddexp.reduce([two(E.sum((1, 2))), two(E.sum(1)), chain(E.sum(2, keepdims=True)).sum(), chain(E).sum()]) - np.log(4)
    u, v = G[1:]; wide = np.hypot(*u) * (1 if W is None else W[:, 0].max()); r = np.log(np.hypot(*v) / wide / .68) / .22; x = u @ v / area / .12; t = np.arctan2(u[1], u[0]) / np.radians(15); z = 0 if p is None else np.log(wide / p) / .2
    return float(said - n * np.log(area * n / size / COST) - (size / area * COST * scale(W) - n) - (r * r + x * x + t * t + z * z) / 2)

def scores(B, F, c, a, w, size, p):
    """score() for the same grid B (step to the next stitch, to the next row) laid at many places: F (n, 2) says where the middle of the marks lies on it."""
    area = abs(np.linalg.det(B)); N = len(F)
    if area < 1 or np.linalg.det(B) < 0: return np.full(N, -1e9)
    uv = ((c - c.mean(0)) @ np.linalg.inv(B))[None] + F[:, None]; k = np.floor(uv).astype(int); f = uv - k; k = k - k.min(1, keepdims=True); top = k.max(1) + 1; nx, ny = top.max(0); ang = np.minimum((((a - np.arctan2(B[0, 1], B[0, 0])) % np.pi) / np.pi * NA).astype(int), NA - 1); at = (np.arange(N)[:, None] * ny + k[..., 1]) * nx + k[..., 0]
    L = LOG[:, ang[None], np.minimum((f[..., 1] * NY).astype(int), NY - 1), np.minimum((f[..., 0] * NX).astype(int), NX - 1)]; E = np.stack([np.bincount(at.ravel(), (w * l).ravel(), N * ny * nx).reshape(N, ny, nx) for l in L]); h = np.log(2); add = np.logaddexp; two = lambda e: add(e[0], e[1]) - h
    def ways(E):                                                 # chain() for each place, over the rows it has
        K, P, I = E; p, i, x, y = P[:, 0] - h, I[:, 0] - h, K[:, 0] - h, K[:, 0] - h; out = add(add(p, i), add(x, y))
        for r in range(1, P.shape[1]): p, i, x, y = add(add(p, i), y) + P[:, r] - h, p + I[:, r] - h, p + K[:, r] - h, add(x, y) + K[:, r] - h; out = np.where((top[:, 1] > r)[:, None], add(add(p, i), add(x, y)), out)
        return out
    said = np.logaddexp.reduce([two(E.sum((2, 3))), two(E.sum(2)).sum(1), ways(E.sum(3, keepdims=True))[:, 0], (ways(E) * (np.arange(nx) < top[:, :1])).sum(1)]) - np.log(4); n = w.sum()
    u, v = B; wide = np.hypot(*u); r = np.log(np.hypot(*v) / wide / .68) / .22; x = u @ v / area / .12; t = np.arctan2(u[1], u[0]) / np.radians(15); z = 0 if p is None else np.log(wide / p) / .2
    return said - n * np.log(area * n / size / COST) - (size / area * COST - n) - (r * r + x * x + t * t + z * z) / 2

def climb(G, c, a, w, size, p, start=.12, stop=.015, keep=None, W=None, by=None):
    """Small moves of the grid that explain the marks better. keep: how strongly it holds to where it starts. by: what to go by instead of score()."""
    score = by or globals()['score']
    G0 = G.copy(); far = lambda H: 0. if keep is None else keep * (((H - G0) / p) ** 2 * np.array([[1], [30], [30]])).sum(); best = score(G, c, a, w, size, p, W); s = start; mid = (c.mean(0) - G[0]) @ np.linalg.inv(G[1:])
    while s > stop:
        moved = False
        for r, col in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)):
            for d in (-s, s):
                H = G.copy(); e = d * p * (1 if r == 0 else .4); H[r, col] += e
                if r: H[0, col] -= e * mid[r - 1]                # turn and stretch about the middle of the patch
                v = score(H, c, a, w, size, p, W) - far(H)
                if v > best: best, G, moved = v, H, True
        if not moved: s /= 2
    return best, G

def begin(c, a, w, p, size, turns=np.radians(np.arange(-32, 33, 8)), wide=(.7, .8, .9, 1., 1.12, 1.25, 1.4), high=(.42, .5, .6, .72, .86), tries=12):
    """The best grid for one patch, from nothing but the stitch size p the network found (which may be up to 40 percent off)."""
    R = []; F = np.stack(np.divmod(np.arange(36), 6), 1) / 6
    for h in turns:
        u = np.array([np.cos(h), np.sin(h)]); v = np.array([-u[1], u[0]])
        for P in wide:
            for q in high:
                B = np.stack([u * p * P, v * p * P * q])
                R += [(float(s), np.r_[(c.mean(0) - f @ B)[None], B]) for s, f in zip(scores(B, F, c, a, w, size, p), F)]
    R.sort(key=lambda r: -r[0]); return sorted((climb(G, c, a, w, size, p) for _, G in R[:tries]), key=lambda r: -r[0])

FINE = 12                                                          # places along the row per stitch

def ribs(c, a, w, p, lo, hi, turns=np.radians(np.arange(-28, 29, 4)), wide=(.7, .8, .9, 1., 1.12, 1.25), high=(.42, .5, .6, .72, .86)):
    """The best ribbing for one patch (from lo to hi, y up): knit columns seen whole, and between them as much of the purl side as is in sight, wherever the knit columns cut it off. For each slant and size the best row of columns is worked out from left to right. -> [(nats, grid, columns as for ruler)]"""
    size = float(np.prod(hi - lo)); mid = (lo + hi) / 2; half = (hi - lo) / 2; n = w.sum(); R = []; high, phase = (x.ravel() for x in np.meshgrid(high, np.arange(6) / 6, indexing='ij')); nf = len(phase); two = np.log(2); cut = np.log(2 * FINE); X = np.arange(FINE) * NX // FINE + NX // FINE // 2
    for h in turns:
        u = np.array([np.cos(h), np.sin(h)]); v = np.array([-u[1], u[0]]); x, y = (c - mid) @ u, (c - mid) @ v; A = np.minimum(((a - h) % np.pi / np.pi * NA).astype(int), NA - 1); reach = half @ np.abs(u); tall = size / (2 * reach)
        for P in wide:
            B = int(np.ceil(2 * reach / (p * P) * FINE)); o = FINE; N = B + 2 * o; b = np.clip(((x + reach) / (p * P) * FINE + o).astype(int), 0, N - 1); inside = (np.arange(N) >= o) & (np.arange(N) < o + B)
            Q = p * P * high; Y = np.minimum(((y / Q[:, None] - phase[:, None]) % 1 * NY).astype(int), NY - 1); V = LOG[:2, A[None, :, None], Y[:, :, None], X[None, None]] * w[None, None, :, None]          # face, phase, mark, place across
            S = np.zeros((2, nf, FINE, N)); np.add.at(S.transpose(3, 0, 1, 2), b, V.transpose(2, 0, 1, 3)); S -= (tall / Q * COST / FINE)[None, :, None, None] * inside
            K = sum(S[0][:, z, z:N - FINE + z] for z in range(FINE)) - two                                                  # a whole knit column starting at each place
            D = np.zeros((nf, N + 1)); U = np.full((nf, N + 1, FINE), -1e9); U[:, 0] = 0; fromp = np.zeros((nf, N + 1), int) - 2; fromk = np.zeros((nf, N + 1, FINE), bool); D[:, 1:] = -1e9; D[:, :o + 1] = 0
            for e in range(N):                               # D: a knit column ends here. U: on the purl side here, so far across a stitch
                if e >= FINE: k = U[:, e - FINE].max(1); t = np.maximum(D[:, e - FINE], k) + K[:, e - FINE]; g = t > D[:, e]; D[g, e] = t[g]; fromp[g, e] = np.where(k > D[:, e - FINE], U[:, e - FINE].argmax(1), -1)[g]
                t = np.maximum(U[:, e], (D[:, e] - cut)[:, None]); fromk[:, e + 1] = np.roll(D[:, e, None] - cut > U[:, e], 1, 1); t = t + S[1, :, :, e]; t[:, -1] -= two; U[:, e + 1] = np.roll(t, 1, 1)
            e = o + B; last = np.maximum(D[:, e:N], U[:, e:N].max(2)); far = last.argmax(1); every = last.max(1) - n * np.log(n / size) - n * np.log(P * p * Q) + n * np.log(COST) + n - (np.log(high / .68) / .22) ** 2 / 2 - (np.log(P) / .2) ** 2 / 2 - (h / np.radians(15)) ** 2 / 2
            R += [(float(every[r]), h, P, high[r], phase[r], e + far[r], D[r].copy(), U[r].copy(), fromp[r].copy(), fromk[r].copy(), reach, o) for r in np.argsort(-every)[:6]]
    R.sort(key=lambda r: -r[0]); out = []
    for _, h, P, q, f, e, D, U, fromp, fromk, reach, o in R[:6]:
        g = -1 if D[e] >= U[e].max() else int(U[e].argmax()); seq = []; end = e                  # back along the best way: g -1 knit, else how far across a purl stitch
        while e > 0:
            if g < 0:
                if fromp[e] == -2: break
                g = int(fromp[e]); e -= FINE; seq.append((0, 0., 1., e)); end = e
            elif fromk[e, g]: seq.append((1, (g - 1) % FINE / FINE, (g - 1) % FINE / FINE + (end - e + 1) / FINE, e - 1)); g = -1; e -= 1; end = e
            else: g = (g - 1) % FINE; e -= 1
        u = np.array([np.cos(h), np.sin(h)]); v = np.array([-u[1], u[0]]); t = repeat(seq[::-1])
        if t: W, x0 = t; m = scale(W); W[:, 0] /= W[:, 0].mean(); out.append((np.stack([mid + ((x0 - o) / FINE * p * P - reach) * u + f * p * P * q * v, u * p * P * m, v * p * P * q]), W))
    good = []
    for G, W in out: s, G = climb(G, c, a, w, size, p, W=W); good.append((s - 4 - len(W), G, W))
    return sorted(good, key=lambda r: -r[0])

def repeat(seq):
    """What repeat a row of columns suggests. seq: [(0, 0, 1, start) a knit column | (1, from, to, start) the purl side between two, in stitches]. -> (columns as for ruler, where a repeat starts) or None"""
    runs = []
    for q in seq:
        if runs and not q[0] and not runs[-1][0][0]: runs[-1].append(q)
        else: runs.append([q])
    K, U = [r for r in runs[1:-1] if not r[0][0]], [r[0] for r in runs[1:-1] if r[0][0]]
    if not K or not U: return None
    k = max(set(map(len, K)), key=[len(r) for r in K].count); long = float(np.median([b - a for _, a, b, _ in U])); m = [(a + b) / 2 for _, a, b, _ in U]; mid = float(np.angle(np.mean(np.exp(2j * np.pi * np.array(m)))) / 2 / np.pi % 1)
    a = mid - long / 2; i = np.arange(np.floor(a + .1), np.ceil(a + long - .1)); f, t = np.maximum(a - i, 0), np.minimum(a + long - i, 1)
    if not len(i) or long < .3: return None
    return np.r_[np.tile([1., 0., 1.], (k, 1)), np.c_[t - f, f, t]], next(r for r in K if len(r) == k)[0][3]

def marks(net, im, p=None):
    """-> (c, a, w, stitch size): where the network sees pieces of yarn (y up), which way they run, how sure it is. Legs and bars are not told apart: that is what the grid is for."""
    import follow, legnet
    if p is None: p = legnet.stitch(net, im)[0]
    F, s = follow.pool(net, im, [p]); F = np.array([(f[0], f[-1]) for f in F]).reshape(-1, 2, 2) * [1, -1]; v = F[:, 1] - F[:, 0]; ok = s > .15; return F.mean(1)[ok], np.arctan2(v[:, 1], v[:, 0])[ok], np.minimum(s[ok] / np.median(s[ok]), 1.5) if ok.any() else s[ok], p

def patch(c, m, r, H, W): I = (np.abs(c - m) < r).all(1); lo, hi = np.maximum(m * [1, -1] - r, 0), np.minimum(m * [1, -1] + r, [W, H]); return I, float(np.prod(np.maximum(hi - lo, 0)))

def starts(c, a, w, p, H, W, near=30):
    """Readings of the clearest patches that are worth carrying on: columns all alike, and each kind of ribbing with sunk purl columns, unless another says `near` nats more. -> [(nats, centre, grid, widths)], best first"""
    if len(c) < 12: return []
    S = []; r = min(4 * p, min(H, W) / 2); X, Y = (np.unique(np.clip(np.linspace(0, n, max(1, min(4, int(n / r))) + 2)[1:-1], r, n - r)) for n in (W, H))
    for m in sorted((np.array([x, -y]) for x in X for y in Y), key=lambda m: -np.where((np.abs(c - m) < r).all(1), w, 0).sum())[:5]:          # the five patches with most to go by
        I, size = patch(c, m, r, H, W)
        if I.sum() >= 12:
            v, G = begin(c[I], a[I], w[I], p, size)[0]; S.append((v, m, G, None)); lo, hi = np.maximum(m - r, [0, -H]), np.minimum(m + r, [W, 0]); S += [(v, m, G, D) for v, G, D in ribs(c[I], a[I], w[I], p, lo, hi)]
    best = {}
    for q in sorted(S, key=lambda q: -q[0]): best.setdefault(None if q[3] is None else (len(q[3]), int((q[3][:, 1:] == [0, 1]).all(1).sum())), q)
    S = list(best.values()); return [q for q in S if q[0] > S[0][0] - near][:3]

def cover(c, a, w, H, W, start, more=(), by=None):
    """Grids for the whole photo (H x W) from its marks: carries a start on from patch to patch, letting it bend. more: further places to go on from, [(centre, grid)], on the same grid lines. by: as for climb(). -> dict(patches: [(centre, grid, nats per mark)], ...)"""
    v, m, G, D = start; P = np.hypot(*G[1]); r = min(3 * P, min(H, W) / 2); step = 1.5 * P; I, size = patch(c, m, r, H, W)
    if I.sum() < 6: return None                                  # the stitches came out so small that next to nothing is left round the start
    tight = 1 if D is None else D[:, 0].max(); first = climb(G, c[I], a[I], w[I], size, P * tight, W=D, by=by); done = {(0, 0): (m, first[1], first[0] / max(w[I].sum(), 1))}
    for n, B in more:
        q = tuple(np.round((n - m) / step).astype(int).tolist()); I, size = patch(c, n, r, H, W)
        if q not in done and w[I].sum() >= 8: u, B = climb(B, c[I], a[I], w[I], size, P * tight, start=.06, keep=25., W=D, by=by); done[q] = n, B, u / w[I].sum()
    todo = list(done)
    while todo:                                                  # best explained patches first
        k = max(todo, key=lambda q: done[q][2]); todo.remove(k); _, G, g = done[k]
        if g < .1: continue
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = k[0] + d[0], k[1] + d[1]; n = m + np.array(q) * step
            if q in done or not (0 <= n[0] <= W and 0 <= -n[1] <= H): continue
            I, size = patch(c, n, r, H, W)
            if w[I].sum() < 8: continue
            u, B = climb(G, c[I], a[I], w[I], size, P * tight, start=.06, keep=25., W=D, by=by); done[q] = n, B, u / w[I].sum(); todo.append(q)
    return dict(c=c, a=a, w=w, P=P, patches=list(done.values()), nats=v, W=D)

def stitches(R):
    """Every stitch in the photo: where it lies and how much speaks for purl over knit. -> {(column, row): (corners' grid, nats)}"""
    from scipy.spatial import cKDTree
    M = np.array([m for m, _, _ in R['patches']]); G = np.array([g for _, g, _ in R['patches']]); g = np.array([x for *_, x in R['patches']]); near = cKDTree(M[g > .1] if (g > .1).any() else M); G = G[g > .1] if (g > .1).any() else G; M = near.data
    def place(ij):                                               # where a point of the grid lies: the patches round about, blended
        ij = np.atleast_2d(np.asarray(ij, float)); ij = np.c_[ruler(R['W'])[0](ij[:, 0]), ij[:, 1]]; x = G[0, 0] + ij @ G[0, 1:]
        for _ in range(6): d, i = near.query(x, k=min(4, len(M))); d, i = d.reshape(len(x), -1), i.reshape(len(x), -1); t = np.exp(-(d / R['P'] / 1.2) ** 2 / 2) + 1e-9; x = (((G[i, 0] + ij[:, :1, None] * G[i, 1] + ij[:, 1:, None] * G[i, 2])) * t[..., None]).sum(1) / t.sum(1)[:, None]
        return x, d[:, 0]
    E = {}; _, i = near.query(R['c'])
    for n, j in enumerate(i):
        k, L = look(G[j], R['c'][n:n + 1], R['a'][n:n + 1], R['W']); k = tuple(k[0].tolist()); E.setdefault(k, np.zeros(3)); E[k] += R['w'][n] * L[:, 0]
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

def mixed(o, E, least=6, most=4., trust=.6):
    """Are columns taken for sunk purl columns that show knit stitches over a stretch? A sunk column shows nothing much, all the way up. Knit here and purl there also comes out as neither, but that is two textures in one photo, and no repeat."""
    C = {}
    for (i, j), e in E.items():
        d, s = at(o, i, j)
        if s and d > 0: C.setdefault(i, {})[j] = e[0] * trust
    runs = []
    for c in C.values():
        if len(c) >= least:
            t = m = 0.
            for j in sorted(c): t = max(0., t + c[j]); m = max(m, t)
            runs.append(m)
    return bool(runs) and float(np.median(runs)) > most

def patch_of_other(o, E, least=8., trust=.6):
    """Where plain fabric isn't plain: the block of stitches, 3 x 3 or more, that speaks most for the other face. -> (columns from, to, rows from, to) or None. Sound plain photos got up to 5 nats, photos with purl fabric or a turned edge beside the knit columns 12 to 42."""
    if o[1] * o[2] != 1: return None
    s = 1 if at(o, 0, 0)[0] < 0 else -1; K = np.array(list(E)); lo = K.min(0); K -= lo; M = np.zeros(K.max(0) + 1); M[tuple(K.T)] = [s * (e[1] - e[0]) * trust for e in E.values()]; S = np.pad(M.cumsum(0).cumsum(1), ((1, 0), (1, 0))); best = (least, None)
    for i in range(M.shape[0] - 2):
        for n in range(i + 3, M.shape[0] + 1):
            d = S[n] - S[i]; V = np.triu(d[None] - d[:, None], 3); j, m = np.unravel_index(V.argmax(), V.shape)
            if V[j, m] > best[0]: best = float(V[j, m]), tuple(int(v) for v in (i + lo[0], n + lo[0], j + lo[1], m + lo[1]))
    return best[1]

def at(o, i, j): return o[3].get((i % o[1] if o[1] else i, j % o[2] if o[2] else j), (0., False))

def faces(o, E):
    """-> knit 0 / purl 1 for every stitch of the piece in the photo, bottom row first, and the column and row it starts at"""
    K = np.array(list(E)); lo, hi = K.min(0), K.max(0); return np.array([[at(o, i, j)[0] > 0 for i in range(lo[0], hi[0] + 1)] for j in range(lo[1], hi[1] + 1)], int), lo

HIDE = 1.5                                                         # at most so much of the purl side, in stitches, is behind the knit columns of ribbing that is drawn together

def name(o, rho, W=None):
    """In a knitter's words. W: columns as for ruler; purl columns that are fully behind the knit ones can't be counted, but they may be there."""
    F = {k: d > 0 for k, (d, _) in o[3].items()}; P = [F[k] for k in sorted(F)]; runs = lambda v: ', '.join(f"{'kp'[a]}{n}" for a, n in turned(v))
    if o[2] == 1: P = P[:next(n for n in range(1, len(P) + 1) if len(P) % n == 0 and P == P[:n] * (len(P) // n))]
    if not any(P): return 'knit stitches only; purl columns sunk between them would not show'
    if all(P): return 'purl side of plain fabric' if rho < .64 else 'garter stitch, pulled together' if rho > .95 else "purl bumps all over: purl side or garter stitch, can't tell which"
    if o[2] == 1:
        T = turned(P); most = 0 if len(T) != 2 or W is not None and len(W) != T[0][1] + T[1][1] else int((T[1][1] if W is None else (W[:, 2] - W[:, 1]).sum() - T[0][1]) + HIDE)
        return 'ribbing: ' + runs(P) + (f' to {most}' if most > T[1][1] else '')
    if o[1] == 1: return 'garter stitch, stretched' if o[2] == 2 else 'rows, from the bottom up, as seen from this side: ' + runs(P)
    if o[1] == o[2] == 2 and P in ([False, True, True, False], [True, False, False, True]): return 'seed stitch'
    return f'repeat of {o[1]} stitches and {o[2]} rows'

def turned(v):
    """Runs of a repeat, starting where a run starts."""
    s = next((i for i in range(len(v)) if v[i] != v[i - 1] and not v[i]), 0); v = v[s:] + v[:s]; out = []
    for x in v:
        if out and out[-1][0] == x: out[-1][1] += 1
        else: out.append([x, 1])
    return out

TWIST = np.radians(20)                                            # knitting yarn is plied to the left as a rule: along a yarn standing upright its strands slant like a backslash, 15 to 30 degrees off its path

def trace(net, im, p=None):
    """level() for a photo turned any way: read each way up that isn't ruled out. -> its dict and about: degrees the photo had to be turned to the left first. Not sure if it can be read as something else from another side: plain knitting on its side looks much like purl."""
    import functools, legnet, turned
    see = functools.lru_cache(None)(lambda z: marks(net, im, z)); Z = legnet.sizes(net, im) if p is None else None; M = see(p or Z[0][0]); T = turned.ways(*M, *im.shape[:2]) if M[3] > 12 and len(M[0]) >= 12 else [(0, 0.)]; A = []
    for deg, nats in T:
        up, home, core = turned.upright(im, deg) if deg else (im, lambda x: x, None); sees = functools.lru_cache(None)(lambda z, up=up, home=home: turned.inside(marks(net, up, z), home, *im.shape[:2])) if deg else see; z = legnet.sizes(net, up) if deg and p is None else Z
        A.append(dict(deg=deg, nats=nats, home=home, im=up, core=core, see=sees, Z=z, first=whole([sees(q) for q in ([p] if p else legnet.span(*z[::2]))], *up.shape[:2])))
    A.sort(key=lambda a: -(a['first']['share'] if a['first'] else 0))
    if len(A) > 1 and A[0]['first'] and A[0]['first']['sure'] and A[0]['first']['share'] > AHEAD + (A[1]['first']['share'] if A[1]['first'] else 0): A = A[:1]          # the whole photo settles what a few patches left open
    for a in A:
        a['R'] = R = level(net, a['im'], p, a['see'], a['Z'], a['home'], a['first'], a['core'])
        if R: R.update(about=a['deg'], clear=a['nats']); turned.back(R, a['home']) if a['deg'] else None
    A = [a['R'] for a in A if a['R']]
    if not A: return None
    S = sorted((R for R in A if R['sure']), key=lambda R: -R['share'])
    if S: rest = [R['share'] for R in S[1:] if R['name'].split(' to ')[0] != S[0]['name'].split(' to ')[0] or 45 < (R['about'] - S[0]['about']) % 180 < 135]; S[0]['sure'] = bool(S[0]['share'] > max(rest, default=-1) + AHEAD)          # the same said from 30 degrees further round is no other answer
    R = (S or A)[0]
    if M[3] > 12 and len(M[0]) >= 50 and ('knit stitches only' in R['name'] and R['share'] <= .9 or not R['sure'] or 'purl bumps all over' in R['name'] or 'purl side or' in R['name']):          # what garter and seed stitch look like is measured, not built: areas.py
        import areas
        Q = areas.alone(*M, *im.shape[:2])
        if Q and Q['sure'] and (not R['sure'] or "can't tell" in R['name'] or 'seam' not in R and Q['share'] > R['share'] + AHEAD): return Q
        if Q and 'knit stitches only' in R['name'] and Q['share'] > R['share'] + AHEAD: R['sure'] = False
    if 'knit stitches only' in R['name'] and 'P' in R: R['legs'] = legs(see(R['P'])[0], *im.shape[:2], R['P']); R['sure'] = bool(R['sure'] and R['legs'] >= LEGS)
    return R

LEGS = 1.7                                                         # a knit stitch shows two legs. With fewer pieces of yarn found than this for every stitch the photo has room for, parts of it weren't read, and they may be purl

def legs(c, H, W, p): return len(c) * .75 * p * p / (H * W)       # a row is about .75 of a stitch high

AHEAD = .15                                                        # nats per mark by which one way up has to explain the photo better than another

def level(net, im, p=None, see=None, Z=None, home=lambda x: x, R=None, core=None):
    """One way up. home: places in im -> places in the photo it was cut from; R: whole() if that is known; core: the part of a turned photo without empty corners. -> dict: name, sure (may it be believed), X, T, f: the yarn as one string (x, y in the photo, z towards the viewer, in stitches), faces, odd: stitches that look the other way round than the repeat says. None if nothing fits, or for lace."""
    import lace, legnet, functools
    see = see or functools.lru_cache(None)(lambda z: marks(net, im, z))          # the network is slow on small stitches
    Z = Z or (legnet.sizes(net, im) if p is None else None); R = R or whole([see(z) for z in ([p] if p else legnet.span(*Z[::2]))], *im.shape[:2]); partly = lambda R: R and 'repeat' in R and 'step' not in R and (not R['sure'] or uneven(R))
    J = joined(*see(p or Z[0][0]), *im.shape[:2], R['P']) if partly(R) or R and 'knit stitches only' in R['name'] else None          # ribbing above or below plain knitting; k1 ribs pass for wide knit stitches. First, because ribbing alone can be made to fit the plain part too, out of step
    if J:                                                        # blocks of seed stitch between knit columns were taken for ribbing: the seam has to explain the photo about as well as areas would
        Q = patchwork(*see(p or Z[0][0]), *im.shape[:2], home); return Q if Q and Q['share'] > J['share'] + AHEAD else J
    if not (R and R['sure'] and (R['share'] > .9 or 'ribbing' not in R['name'] and 'knit stitches only' not in R['name'])): R = stepped([see(z) for z in sorted({q * f for q in ([p] if p else Z[0]) for f in (1, .85)}) if z > 12], *im.shape[:2]) or R          # ribbing out of step; a grid that fits all over, or rows of purl, leave no room for that. Short bands need the right size, and the likely one is often too large for drawn-in ribbing, so smaller ones are tried too
    q = patch_of_other(R['repeat'], R['E']) if R and R['sure'] and 'step' not in R else None
    if not (R and R['sure']) or q or R['share'] <= .9 and 'knit stitches only' in R['name']: R2 = beside(*see(p or Z[0][0]), *im.shape[:2]); R, q = (R2, None) if R2 else (R, q)          # two textures, each read for itself
    if q: x = np.array(home(R['place']([[(q[0] + q[1]) / 2, (q[2] + q[3]) / 2]])[0] * [1, -1])[0]); R['part'] = x; R['name'] += f"; another texture about ({x[0]:.0f}, {x[1]:.0f}) in the photo"
    if partly(R): R = matched(*see(p or Z[0][0]), *im.shape[:2], R['P']) or R
    if not (R and R['sure']) or 'part' in R or R['share'] <= .9 and 'knit stitches only' in R['name'] and 'seam' not in R: R = patchwork(*see(p or Z[0][0]), *im.shape[:2], home) or R          # garter, seed or purl fabric beside plain knitting, on any side
    holes = max((g[0] for g, _ in lace.grids(im[core] if core else im) if len(g[1]) >= 12), default=0.)
    if core and R and np.ptp(R['faces']) == 0 and holes >= .4: return None          # a mesh whose columns slant looks like plain knitting that was turned, up to its holes: .5 on two photos of one; plain knitting that was turned had .34 at most
    if holes < .5 or R and R['sure'] and R['share'] > .9 and np.ptp(R['faces']) == 0 or R and 'seam' in R: return R
    return None                                                  # holes in a grid are yarn overs: lace.py. In plain fabric the dark gaps between stitches can look the same, but there the stitches fit all over; ladders of holes between knit columns pass for ribbing, so ribbing isn't let through, unless its columns are counted on plain knitting it is joined to

def uneven(R, most=.6):
    """Does the reading fit the top of the photo much worse than the bottom, or the other way round? Nats per stitch, thirds of the photo."""
    K = list(R['E']); y = R['place'](np.array(K) + .5)[0][:, 1]; e = np.array([R['E'][k].max() for k in K]); q = np.quantile(y, [1 / 3, 2 / 3]); a, b = e[y <= q[0]].mean(), e[y >= q[1]].mean(); return min(a, b) < most * max(a, b)

def joined(c, a, w, p, H, W, P):
    """Ribbing with plain knitting above or below it, by the columns of the plain part: seam.py. P: the stitch width of the reading so far."""
    import seam
    s = seam.counted(c, a, w, P, H, W) if P > 12 else None; return seam.read(c, a - s['turn'], w, P, H, W, s) if s else None

def matched(c, a, w, p, H, W, P):
    """The same without counting, each part read for itself: k1, p1 whose plain part is less clear."""
    import seam
    S = [(s['proof'], t, s) for t, s in zip((0., TWIST), several(lambda t: seam.find(c, a - t, w, P, H, W), (0., TWIST))) if s] if P > 12 else []
    if not S: return None
    _, t, s = max(S, key=lambda s: s[0]); return seam.read(c, a - t, w, P, H, W, s)

def beside(c, a, w, p, H, W):
    """Knit columns beside another texture: two.py."""
    import two
    return next((R for t in (0., TWIST) for R in [two.read(c, a - t, w, p, H, W)] if R), None) if p > 12 else None

def patchwork(c, a, w, p, H, W, home=lambda x: x):
    """Plain knitting, garter, seed stitch and purl fabric next to each other: areas.py."""
    import areas
    R = areas.best(c, a, w, p, H, W) if p > 12 and len(c) >= 50 else None
    return areas.told(R, home) if R else None

def several(work, jobs):
    """work(job) for every job, side by side on the cores there are, in order. Inside such a job, or with YARN_CORES=1, one after the other."""
    import multiprocessing as mp, os
    n = min(int(os.environ.get('YARN_CORES', os.cpu_count() or 1)), len(jobs))
    if n < 2 or mp.parent_process() is not None or 'fork' not in mp.get_all_start_methods(): return [work(j) for j in jobs]
    global _work; _work = work                                   # handed on by the fork: nothing but the jobs and the results has to be copied
    with mp.get_context('fork').Pool(n) as pool: return pool.map(_run, jobs, chunksize=1)

def _run(job): return _work(job)

def stepped(M, H, W):
    """Ribbing that changes step at some row: step.py. The clearest of the sizes and twists."""
    import step
    jobs = [(n, t) for n in range(len(M)) for t in (0., TWIST)]; A = [(q['proof'], *j) for j, q in zip(jobs, several(lambda j: step.find(M[j[0]][0], M[j[0]][1] - j[1], *M[j[0]][2:], H, W), jobs)) if q]
    if not A: return None
    _, n, t = max(A); c, a, w, z = M[n]; return step.read(c, a - t, w, z, H, W)

def whole(M, H, W):
    """The reading of the photo at the size and twist that fit, from its marks at each size: trace() without the check for lace and for a step."""
    best = {}; weak = None; jobs = [(twist, n, d) for twist in (0., TWIST) for n in range(len(M)) for d in (False, True)]; turn = np.array([W, -H]); first = dict(zip(jobs, several(lambda j: starts(turn - M[j[1]][0] if j[2] else M[j[1]][0], M[j[1]][1] - j[0], *M[j[1]][2:], H, W) if len(M[j[1]][0]) else [], jobs)))
    for twist in (0., TWIST):                                    # close up, the marks are strands of the yarn rather than the yarn
        for n, (c, a, w, z) in enumerate(M):
            R = read(c, a - twist, w, z, H, W, [first[twist, n, d] for d in (False, True)]) if len(c) else None
            if R and R['sure'] and (n not in best or R['nats'] > best[n]['nats']) and weak in (None, R['name'].split(' to ')[0]):
                if n == len(M) - 1 or R['share'] > .55: return R    # there are fewer stray marks at the larger size, so more is asked of it
                weak = R['name'].split(' to ')[0]                # not enough to believe by itself, but enough to doubt a reading that says something else
            if R and n not in best: best[n] = dict(R, sure=False)
    return max(best.values(), key=lambda R: R['share'], default=None)

def read(c, a, w, p, H, W, first=None):
    """trace() from the marks on. first: starts() for the photo as it is and turned, if known. Knit columns look the same upside down, only half a stitch over; next to purl columns or rows it shows which way up the photo is, so there both are tried. down: is it upside down? None: can't tell"""
    turn = np.array([W, -H]); first = first or [starts(x, a, w, p, H, W) for x in (c, turn - c)]; L = [(q, d) for d in (False, True) for q in first[d]]; top = max((q[0] for q, _ in L), default=0)
    A = [x for q, d in L if q[0] > top - 30 for x in [upright(turn - c if d else c, a, w, H, W, q, d)] if x]
    if not A: return None
    A.sort(key=lambda x: -x['nats']); b = A[0]; plain = lambda x: x['name'].split(' to ')[0]; rest = [x for x in A[1:] if plain(x) != plain(b)]; b['name'] = next((x['name'] for x in A if plain(x) == plain(b) and ' to ' in x['name']), b['name']); ahead = b['nats'] - rest[0]['nats'] if rest else np.inf; b['other'] = [(round(b['nats'] - x['nats'], 1), x['name']) for x in rest] + b['other']          # by the clearest patch: over the whole photo small stitches always find something to explain
    mixed = 0 < b['faces'].mean() < 1; o = [x['nats'] for x in A if x['turn'] != b['turn'] and plain(x) == plain(b)]; b['down'] = b['turn'] if mixed and (not o or b['nats'] - max(o) > 5) else None; b['ahead'] = ahead; b['sure'] = b['sure'] and ahead > 5
    b.update(string(b))
    if b['turn']: b['X'][:, :2] = np.array([W, H]) - b['X'][:, :2]; to = b['place']; b['place'] = lambda ij: (turn - to(ij)[0], to(ij)[1])
    return b

def drawn_in(o, W, least=.3):
    """Do the purl columns of ribbing lie where the columns were found to be drawn together, and is anything of them in sight? A gap of less than that is there between any two knit columns."""
    if W is None or o[2] != 1 or o[1] < 2: return True
    m = len(W); P = [at(o, i, 0)[0] > 0 for i in range(o[1])]
    if o[1] % m: return False                                    # repeats that have nothing to do with each other
    s = next((i for i in range(o[1]) if P[i] and not P[i - 1]), None); runs = []
    if s is None: return True
    for i in range(s, s + o[1]):
        if P[i % o[1]]: runs = runs + [0.] if not P[i % o[1] - 1] else runs; runs[-1] += W[i % m, 2] - W[i % m, 1]
    return min(runs) >= least

ODD = 6.                                                           # nats against a stitch: on sharp photos of sound fabric no stitch away from the edge got more than 4.1 (1700 stitches), a wrong purl in a knit rib 8.1

TILT = 30                                                          # degrees the columns may lean: beyond that the row direction is a guess, and a turned mesh and turned ribbing have passed for plain knitting

def upright(c, a, w, H, W, start, turn):
    """One reading of the whole photo from one start. told: nats it explains, all patches taken together. Sure only if it repeats: rows or columns each for themselves describe two textures in one photo just as well"""
    R = cover(c, a, w, H, W, start)
    if R is None: return None
    told = float(np.mean([x for *_, x in R['patches']]) * w.sum())
    E, place = stitches(R)
    if len(E) < 6: return None
    O = pattern(E); o = O[0]; G = [g for _, g, x in R['patches'] if x > .1] or [R['patches'][0][1]]; rho = float(np.median([np.hypot(*g[2]) / np.hypot(*g[1]) for g in G])) / (1 if R['W'] is None else R['W'][:, 0].max()); lean = float(np.degrees(np.median([np.arctan2(-g[2][0], g[2][1]) for g in G]))); F, lo = faces(o, E); same = lambda q: (faces(q, E)[0] != F).mean() < .1
    other = [q for q in O[1:] if not same(q)]; lead = o[0] - other[0][0] if other else np.inf; 
    share = told / w.sum(); against = lambda k: (E[k][1] - E[k][0]) * (1 if at(o, *k)[0] < 0 else -1); odd = [k for k in E if share > .9 and against(k) > ODD and not (at(o, *k)[1] and at(o, *k)[0] > 0) and all((k[0] + i, k[1] + j) in E for i in (-1, 0, 1) for j in (-1, 0, 1))]
    return dict(told=told, share=share, turn=turn, name=name(o, rho, R['W']), sure=bool(o[1] * o[2] > 0 and drawn_in(o, R['W']) and not mixed(o, E) and R['nats'] > 15 and o[0] > 10 and lead > 3 and .4 < rho < 1.1 and abs(lean) < TILT and share > .4 and F.shape[1] >= 1.5 * o[1] and F.shape[0] >= 1.5 * o[2]), nats=R['nats'] - 2 * turn, lead=lead, score=o[0], repeat=o, rho=rho, other=[(round(o[0] - q[0], 1), name(q, rho, R['W'])) for q in other[:4]], P=R['P'], widths=R['W'], faces=F, start=lo, E=E, place=place, odd=odd, unit=R['P'])

def string(R):
    """The stitches of R as one string laid over the photo."""
    f = piece(R['faces']); X, T, S = b3.string(f); N = b3.layout(f); i = X[:, 0] - N[:, 0].min() + .5 + R['start'][0]; xy, far = R['place'](np.c_[i, X[:, 1] / RHO + R['start'][1]]); return dict(X=np.c_[xy * [1, -1], (X[:, 2] - behind(R['widths'], i)) * R['P']], T=T, S=S, f=f, inside=far < 1.1 * R['P'])

def draw(im, R, size=1000):
    """The string over the photo, blue where it starts, red where it ends; pieces behind are thin."""
    import lace
    return lace.draw(im, R, size)

if __name__ == '__main__':                                       # python3 texture.py weights.pth in.jpg out.jpg
    import sys, eval_legs, fabric3d
    im = cv2.imread(sys.argv[2]); R = trace(eval_legs.load(sys.argv[1]), im)
    if R is None: sys.exit("can't tell: no knit or purl stitches found")
    cv2.imwrite(sys.argv[3], draw(im, R)); print(R['name'] if R['sure'] else f"can't tell; closest: {R['name']}", f"({R['nats']:.0f} nats, ahead by {R['lead']:.0f}){' photo upside down' if R['down'] else ''};", R['faces'].size, 'stitches on one string; stitches that look the other way round:', [tuple(np.round(R['place'](np.array(k) + .5)[0][0] * [1, -1]).astype(int).tolist()) for k in R['odd']] or 'none')
