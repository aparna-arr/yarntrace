"""Cables and slipped stitches from their written rows, laid on a photo: which stitches change places, and which of them pass in front.

A cable is knit with some loops taken out of turn, nothing else: the same loops through the same loops, one group passing before the other. The columns do not break off, they slant over some rows to their new places, and the group in front hides the one behind.
So the rows say where every stitch goes and which way each group slants; the photo says where the pattern lies, and whether the crossing in sight is the one written.

A slipped stitch is moved over without being worked: its loop reaches on up over the rows it is slipped in, and the yarn goes past, behind it or as a bar in front.
"""
import numpy as np
import stitches as st, texture as tx

RHO = tx.RHO; NX, NY, NA = 10, 8, tx.NA                          # table: places per stitch across, per row up, directions
EASE = (1.3, 2.)                                                # over how many rows a column spreads its step to the side: yarns differ
TIGHT = (.6, .3)                                             # how far apart stitches are whose columns part at a crossing nearby: cables draw the fabric in, the purls beside them sink behind
SINK = .3                                                        # how high rows look that fall back behind ridges
SQUASH = .6                                                      # how much lower rows come out, by the share of slipped stitches
NEAR = 6                                                         # rows before and after a crossing that may show it
SPREAD, TURN = .25, np.radians(20)                                # stitches in a cable lie less evenly than in plain fabric: how far off its place, how far turned a mark may be
TOLD, CLEAR, WRONG = 100., 30., 5.                               # nats: for the pattern over marks strewn at random; by which it, or its place, has to lead the next; by which a crossing has to look the other way round (74 sound ones on four photos: the worst had 1.8)
PLAIN = (['k2', 'p2'], ['p2', 'k2'])
SHAPE = .4                                                       # rows may look higher or lower than the build has them by this much (log): one mesh of slipped stitches laid as another needs stitches of a shape no yarn makes. Not asked of cables, which draw in
FIT, COVER = 1.2, .9                                             # how well the marks fit, against what the build itself would give, and in how much of the photo they fit at all: right cables had 1.25 to 1.93 and .94 to 1; wrong ones that seemed to lie in one place only had up to 1.3 but there .75, or up to 1.18
ROLL = .8                                                        # how much of a column's slant its stitches turn with

def chart(rows):
    """rows: one repeat, right side row first; knits, purls, slipped stitches (sl1, sl1 wyif) and crosses (stitches.cross), '2| ...' as in chart.moved. -> face (rows, columns): 1 = purl as seen from the front, columns left to right; step: how many columns each stitch lies right of the one it is worked into; arm: 1 in front, -1 behind, 0 not crossed there; slip: 1 slipped with the yarn behind, 2 with the yarn in front; crossed: [(row, leftmost column, stitches, 'r' or 'l': where the front group goes)]"""
    from chart import moved
    P = [moved(r) for r in rows]; W = [sum(st.uses(s) for s in st.parse(t)) for _, t in P]; a, b = W[0], len(P); assert len(set(W)) == 1 and b % 2 == 0, f'rows of one length, an even number of them: {W}'
    face, step, arm, slip = (np.zeros((b, a), int) for _ in range(4)); crossed = []
    for r, (m, t) in enumerate(P):
        i = m; put = (lambda q: q % a) if r % 2 else (lambda q: (a - 1 - q) % a); way = 1 if r % 2 else -1
        for s in st.parse(t):
            if x := st.cross(s):
                first, second, front, faces = x; n = first + second          # the first group taken aside, the second worked before it
                for q in range(n): k = r, put(i + q); own = q >= second; face[k] = (faces[q] == 'p') != (r % 2 == 1); step[k] = way * (second if own else -first); arm[k] = 1 if own == front else -1
                crossed.append((r, min(i, i + n - 1) % a if r % 2 else put(i + n - 1), n, 'l' if (front == (r % 2 == 0)) else 'r'))
            elif s in ('sl', 'slf', 'slb'): slip[r, put(i)] = 1 if s == 'sl' or (s == 'slf') != (r % 2 == 0) else 2
            else: assert s in ('k', 'p'), f'only knits, purls, slipped stitches and crosses: {s}'; face[r, put(i)] = (s == 'p') != (r % 2 == 1)
            i += st.uses(s)
    assert (slip == 0).any(0).all(), 'a column that is never worked'
    for r, c in zip(*np.nonzero(slip)): face[r, c] = face[next(q % b for q in range(r, r - b, -1) if not slip[q % b, c]), c]          # it goes on showing the loop it was
    return dict(face=face, step=step, arm=arm, crossed=crossed, slip=slip)

def layout(K, ease=1., tight=.6):
    """Where the middle of every loop lies when each column spreads its steps to the side over the rows about them. -> x (rows, columns), width of the repeat, in stitches; depth (rows, columns): how much in front"""
    step, arm = K['step'], K['arm']; b, a = step.shape; up = {((r - 1) % b, (c - step[r, c]) % a): step[r, c] for r, c in np.ndindex(b, a)}; X, z = np.zeros((b, a)), np.zeros((b, a)); n = np.arange(-NEAR, NEAR + 1); g = np.exp(-n ** 2 / 2 / ease ** 2); g /= g.sum(); way = {}
    for r, c in np.ndindex(b, a):                                # along the column, up and down from here
        at = way[r, c] = np.zeros(2 * NEAR + 1, int)
        for i in range(NEAR): at[NEAR + i + 1] = at[NEAR + i] + up[(r + i) % b, (c + at[NEAR + i]) % a]; at[NEAR - i - 1] = at[NEAR - i] - step[(r - i) % b, (c + at[NEAR - i]) % a]
    gap = np.array([[tight if (way[r, c] != way[r, (c + 1) % a]).any() else 1. for c in range(a)] for r in range(b)]); wide = float(gap.sum(1).mean()); gap += (wide - gap.sum(1, keepdims=True)) / a
    even = np.c_[np.zeros(b), np.cumsum(gap, 1)[:, :-1]]; even -= (even - np.arange(a) * wide / a).mean(1, keepdims=True)
    for r, c in np.ndindex(b, a):
        for i, w, d in zip(n, g, way[r, c]): q, m = divmod(c + d, a); X[r, c] += w * (even[(r + i) % b, m] + q * wide); z[r, c] += arm[(r + i) % b, m] * np.exp(-abs(i - (i > 0) * .5) / 1.2)
    return X, wide, z - .3 * (K['face'] == 1)

def rows_high(K, sink=1.):
    """How high each row looks, 1 = like plain fabric. sink: for rows that show knit all along while others show purl all along: they fall back behind the purl ridges (a welt), all the more where slipped stitches hold the fabric together"""
    knit, purl = (((K['face'] == f) | (K['slip'] > 0)).all(1) for f in (0, 1)); return np.where(knit & (knit | purl).all() & purl.any(), sink, 1.) * (1 - SQUASH * float((K['slip'] > 0).mean()))

def shown(K, r, c, high=RHO):
    """The marks one place of the repeat leaves, as texture.MARKS. A slipped stitch makes no new loop there: the one below reaches on up, its legs opening over all the rows it spans, and the yarn goes past behind it, or in front as a bar."""
    slip, face = K['slip'], K['face']; b = len(slip); f = int(face[r, c]); at = down = 0
    while slip[(r - at) % b, c]: at += 1                         # rows up from where the loop was made
    while slip[(r + down + 1) % b, c]: down += 1                 # and on to where it is worked
    n = at + down + 1; out = []
    if n == 1: return tx.MARKS[f]
    if at == 0 and f == 1: out += tx.MARKS[1]                    # its own bump
    t = (at + .5) / n
    if at or f == 0: out += [(w * (.3 if slip[r, c] == 2 else 1.), .5 + np.sign(px - .5) * (abs(px - .5) + (t - .5) * .3), py, np.pi / 2 + np.sign(pa - np.pi / 2) * np.arctan2(.29, n * high)) for w, px, py, pa in tx.MARKS[0]]
    if slip[r, c] == 2: out += [(.6, px, .45, 0.) for px in (.3, .7)]
    return out

def looks(K, ease=1., tight=.6, sink=1.):
    """What the fabric shows: [(across, up, direction, weight)] over one repeat, in stitches and rows, And the repeat's width. What lies behind a crossing is out of sight."""
    X, wide, z = layout(K, ease, tight); b, a = K['face'].shape; tall = rows_high(K, sink); high = RHO * tall.mean(); up = np.r_[0, np.cumsum(tall)] / tall.mean(); Q = []
    for r, c in np.ndindex(b, a):
        s = K['step'][r, c]; q = c - s; low = X[(r - 1) % b, q % a] + (q // a) * wide; d = X[r, c] - low; t = -ROLL * np.arctan2(d, high); Q.append((low, r, d, np.cos(t), np.sin(t) / high, z[r, c], K['face'][r, c]))
    Q = np.array(Q); out = []; all_ = np.concatenate([Q + [i * wide, j * b, 0, 0, 0, 0, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    for i, (low, r, d, ux, uy, h, f) in enumerate(Q):
        for w, px, py, pa in shown(K, int(r), i % a, high):
            x, y = low + py * d + (px - .5) * ux, r + py + (px - .5) * uy; v = np.cos(pa) * np.array([ux, uy * high]) + np.sin(pa) * np.array([d, high]) / high
            o = all_[(all_[:, 5] > h + .15) & (h < 0) & (all_[:, 5] > 0)]; fy = y - o[:, 1]; fx = (x - o[:, 0] - fy * o[:, 2]) / o[:, 3]; hid = ((np.abs(fx) < .5) & (fy - fx * o[:, 4] > 0) & (fy - fx * o[:, 4] < 1)).any()
            if sink < 1: y = np.interp(y % b, np.arange(b + 1), up); w = w if any(K['slip'][(int(r) + n) % b, i % a] for n in (-1, 0, 1)) else w * tall[int(r)] / tall.max()          # the slipped stitch itself lies in front
            out.append((x % wide, y % b, np.arctan2(v[1], v[0]) % np.pi, w * (.1 if hid else 1.)))
    return np.array(out), wide

def table(K, ease=1., tight=.6, sink=1.):
    """-> dict(log: nats for a mark at each place and direction of the repeat (NA, up, across), wide, high, cost: marks expected per stitch)"""
    M, wide = looks(K, ease, tight, sink); b, a = K['face'].shape; high = RHO * rows_high(K, sink).mean(); nx, ny = round(wide * NX), b * NY; y, x = np.meshgrid((np.arange(ny) + .5) / NY, (np.arange(nx) + .5) * wide / nx, indexing='ij'); ang = (np.arange(NA) + .5) * np.pi / NA; T = np.zeros((NA, ny, nx))
    for px, py, pa, w in M: dx, dy, da = (x - px + wide / 2) % wide - wide / 2, ((y - py + b / 2) % b - b / 2) * high, (ang - pa + np.pi / 2) % np.pi - np.pi / 2; g = np.exp(-(dx ** 2 + dy ** 2) / 2 / SPREAD ** 2); h = np.exp(-da ** 2 / 2 / TURN ** 2); T += w * h[:, None, None] / h.sum() * g / g.sum()
    T *= T.size / (wide * b); cost = float(T.mean()) + tx.REST; return dict(log=np.log((T + tx.REST) / cost), wide=wide, high=b, cost=cost, rho=high)

def told(T, G, c, a):
    """Nats of each mark on grids G (..., 3, 2): lower left corner, step to the next stitch, to the next row"""
    uv = (c - G[..., :1, :]) @ np.linalg.inv(G[..., 1:, :]); ang = (a - np.arctan2(G[..., 1, 1], G[..., 1, 0])[..., None]) % np.pi; _, ny, nx = T['log'].shape
    return T['log'][np.minimum((ang / np.pi * NA).astype(int), NA - 1), np.minimum((uv[..., 1] % T['high'] / T['high'] * ny).astype(int), ny - 1), np.minimum((uv[..., 0] % T['wide'] / T['wide'] * nx).astype(int), nx - 1)]

def by(T):
    """For texture.climb: how well a grid explains the marks when the repeat starts at its corner"""
    def score(G, c, a, w, size, p=None, W=None):
        area = np.linalg.det(G[1:])
        if area < 1: return -1e9
        u, v = G[1:]; n = w.sum(); wide = np.hypot(*u); r = np.log(np.hypot(*v) / wide / T['rho']) / .22
        if abs(r) > SHAPE / .22 and T['rho'] < RHO: return -1e9
        x = u @ v / area / .15; t = np.arctan2(u[1], u[0]) / np.radians(15); z = 0 if p is None else np.log(wide / p) / .25
        return float((w * told(T, G, c, a)).sum() - n * np.log(area * n / size / T['cost']) - (size / area * T['cost'] - n) - (r * r + x * x + t * t + z * z) / 2)
    return score

def begin(tables, M, H, W, sizes=(.7, .8, .9, 1., 1.12, 1.25), high=(.86, 1., 1.17), turns=np.radians((-12, -6, 0, 6, 12)), most=3):
    """The repeat laid every way on the clearest patches, about a repeat large. -> [(nats per mark, table, centre, grid)], best first"""
    c, a, w, p = M; out = []; T = tables[0]; high = high if T['rho'] == RHO else (.72, *high); r = min(max(4., .5 * T['wide'], .4 * T['high']) * p, min(H, W) / 2); X, Y = (np.unique(np.clip(np.linspace(0, n, max(1, min(4, int(n / r))) + 2)[1:-1], r, n - r)) for n in (W, H))
    for m in sorted((np.array([x, -y]) for x in X for y in Y), key=lambda m: -np.where((np.abs(c - m) < r).all(1), w, 0).sum())[:2]:
        I, size = tx.patch(c, m, r, H, W); got = []
        if I.sum() < 12: continue
        n = w[I].sum()
        for k, T in enumerate(tables):
            _, ny, nx = T['log'].shape; F = np.fft.rfft2(T['log'])          # all places at once: the marks, folded into one repeat, against the table
            for t in turns:
                ang = np.minimum(((a[I] - t) % np.pi / np.pi * NA).astype(int), NA - 1) * ny * nx
                for s in sizes:
                    for h in np.array(high) * T['rho']:
                        B = np.array([[np.cos(t), np.sin(t)], [-h * np.sin(t), h * np.cos(t)]]) * s * p; uv = (c[I] - m) @ np.linalg.inv(B) / [T['wide'], T['high']] * [nx, ny]; uv = np.floor(uv); i, j = uv[:, 0].astype(int) % nx, uv[:, 1].astype(int) % ny; D = np.bincount(ang + j * nx + i, w[I], NA * ny * nx).reshape(NA, ny, nx); v = np.fft.irfft2((F * np.conj(np.fft.rfft2(D))).sum(0), (ny, nx)); area = np.linalg.det(B); q = np.unravel_index(v.argmax(), v.shape); got.append((float(v[q]) - n * np.log(area * n / size / T['cost']) - (size / area * T['cost'] - n), k, np.r_[(m - np.array([q[1] / nx * T['wide'], q[0] / ny * T['high']]) @ B)[None], B]))
        for v, k, G in sorted(got, key=lambda g: -g[0])[:6]: v, G = tx.climb(G, c[I], a[I], w[I], size, p, by=by(tables[k])); out.append((v / max(n, 1), k, m, G))
    return sorted(out, key=lambda o: -o[0])[:most]

def lay(K, M, H, W, most=3):
    """-> dict(share: nats per mark, told: nats in all, patches, ...) or None"""
    best = None; c, a, w, p = M; build = [(e, t) for e in EASE for t in TIGHT] if K['crossed'] else [(EASE[0], TIGHT[0]), (EASE[0], TIGHT[0], SINK)][:1 + bool(K['slip'].any() and len(set(rows_high(K, SINK))) > 1)]; tables = [table(K, *q) for q in build]
    for v, k, m, G in begin(tables, M, H, W, most=most):
        R = tx.cover(c, a, w, H, W, (v, m, G, None), by=by(tables[k]))
        if R:
            g = float(np.mean([x for *_, x in R['patches']]))
            if best is None or g > best['share']: best = dict(R, share=g, told=g * w.sum(), table=tables[k], build=build[k], chart=K, begun=v)
    return best

def flip(K, n):
    """The same stitches with crossing n of the repeat the wrong way: the other group in front"""
    r, c, m, to = K['crossed'][n]; arm = K['arm'].copy(); i = np.arange(c, c + m) % arm.shape[1]; arm[r, i] *= -1; X = list(K['crossed']); X[n] = r, c, m, 'l' if to == 'r' else 'r'; return dict(K, arm=arm, crossed=X)

def _marks(R):
    """The grid each mark is read by: the nearest patch that explains its marks"""
    from scipy.spatial import cKDTree
    P = [q for q in R['patches'] if q[2] > .1] or R['patches']; i = cKDTree(np.array([m for m, *_ in P])).query(R['c'])[1]; return np.array([G for _, G, _ in P])[i]

def _each(T, G, c, a):
    B = np.linalg.inv(G[:, 1:]); uv = np.einsum('ni,nij->nj', c - G[:, 0], B); ang = (a - np.arctan2(G[:, 1, 1], G[:, 1, 0])) % np.pi; _, ny, nx = T['log'].shape; at = lambda di=0, dj=0: T['log'][np.minimum((ang / np.pi * NA).astype(int), NA - 1), ((uv[:, 1] % T['high'] / T['high'] * ny).astype(int) + dj) % ny, ((uv[:, 0] % T['wide'] / T['wide'] * nx).astype(int) + di) % nx]; return uv, at

def lead(R):
    """Nats by which the place the pattern lies in leads every other: the repeat moved by whole stitches or rows on the same grid. inf: moved, it is the same fabric"""
    T = R['table']; _, at = _each(T, _marks(R), R['c'], R['a']); _, ny, nx = T['log'].shape; own = R['w'] @ at(); best = -np.inf
    for i in range(0, nx, NX // 2):
        for j in range(0, ny, NY // 2):
            if min(i, nx - i) < NX and min(j, ny - j) < NY or np.abs(np.roll(T['log'], (-j, -i), (1, 2)) - T['log']).mean() < .1: continue
            best = max(best, R['w'] @ at(i, j))
    return float(own - best)

def crossings(R):
    """Every crossing in the photo: which group is in front? The same grid, the same stitches, once as written and once the other way. -> [dict(at (x, y), nats for as written, goes ('r': the front group goes right, going up), row, first (column), size, n (which of the repeat))]"""
    K, T = R['chart'], R['table']; G = _marks(R); uv, at = _each(T, G, R['c'], R['a']); own = at(); a = K['face'].shape[1]; wide, b = T['wide'], T['high']; place = where(R); X, _, _ = layout(K, *R['build'][:2]); out = []; seen = [m for m, _, g in R['patches'] if g > .1]
    for n, (r, c, m, to) in enumerate(K['crossed']):
        d = (own - _each(table(flip(K, n), *R['build']), G, R['c'], R['a'])[1]()) * R['w']; low = [X[(r - 1) % b, (c + i) % a] + (c + i) // a * wide for i in (0, m - 1)]; x = np.mean(low); half = np.ptp(low) / 2 + .8
        i, j = np.round((uv[:, 0] - x) / wide), np.round((uv[:, 1] - r - .5) / b); near = (np.abs(uv[:, 0] - x - i * wide) < half) & (np.abs(uv[:, 1] - r - .5 - j * b) < NEAR / 2)
        for q in sorted(set(zip(i[near].astype(int).tolist(), j[near].astype(int).tolist()))):
            k = near & (i == q[0]) & (j == q[1]); p = place([[x + q[0] * wide, r + .5 + q[1] * b]])[0][0]
            if k.sum() >= m and seen and min(np.abs(p - s).max() for s in seen) < 1.5 * R['P']: out.append(dict(at=p * [1, -1], nats=float(d[k].sum()), goes=to, row=r + 1, first=c, size=m, n=n))
    return out

def runs(K):
    """Slipped stitches of one repeat: [(first row, column, rows slipped)]"""
    slip = K['slip']; b, a = slip.shape; return [(r, c, next(n for n in range(1, b + 1) if not slip[(r + n) % b, c])) for r in range(b) for c in range(a) if slip[r, c] and not slip[r - 1, c]]

def instead(K, r, c, n, what):
    """The same rows but for one slipped stitch. what: 'worked' instead of slipped, or 'yarn' on its other side"""
    slip = K['slip'].copy(); i = np.arange(r, r + n) % len(slip); slip[i, c] = 0 if what == 'worked' else 3 - slip[i, c]; face = K['face'].copy()
    if what == 'worked':                                         # as the stitches beside it
        for q in i: near = [face[q, d % slip.shape[1]] for d in (c - 1, c + 1) if not K['slip'][q, d % slip.shape[1]]]; face[q, c] = round(np.mean(near)) if near else 0
    return dict(K, slip=slip, face=face)

def slipped(R):
    """Every slipped stitch in the photo: was it slipped, and on which side does the yarn pass it? The same grid, once as written, once worked, once with the yarn on the other side. -> [dict(at (x, y), row, column, rows, worked, yarn: nats for as written over each)]"""
    K, T = R['chart'], R['table']; G = _marks(R); uv, at = _each(T, G, R['c'], R['a']); own = at(); wide, b = T['wide'], T['high']; tall = rows_high(K, *R['build'][2:]); up = np.r_[0, np.cumsum(np.tile(tall, 3))] / tall.mean(); place = where(R); out = []; seen = [m for m, _, g in R['patches'] if g > .1]
    for r, c, n in runs(K):
        d = {what: (own - _each(table(instead(K, r, c, n, what), *R['build']), G, R['c'], R['a'])[1]()) * R['w'] for what in ('worked', 'yarn')}; lo, hi = up[r], up[r + n]; x, y = layout(K, *R['build'][:2])[0][r, c], (lo + hi) / 2
        i, j = np.round((uv[:, 0] - x) / wide), np.round((uv[:, 1] - y) / b); near = (np.abs(uv[:, 0] - x - i * wide) < 1) & (np.abs(uv[:, 1] - y - j * b) < (hi - lo) / 2 + 1)
        for q in sorted(set(zip(i[near].astype(int).tolist(), j[near].astype(int).tolist()))):
            k = near & (i == q[0]) & (j == q[1]); p = place([[x + q[0] * wide, y + q[1] * b]])[0][0]
            if k.sum() > 1 and seen and min(np.abs(p - s).max() for s in seen) < 1.5 * R['P']: out.append(dict(at=p * [1, -1], row=r + 1, column=c, rows=n, **{w: float(v[k].sum()) for w, v in d.items()}))
    return out

def where(R):
    """-> function: place of the grid (stitches across, rows up) -> point of the photo (y up); the patches round about, blended"""
    return tx.stitches(dict(R, c=R['c'][:1], a=R['a'][:1], w=R['w'][:1]))[1]

def among(sizes, H, W, patterns):
    """which() from the marks on (texture.marks), found at each likely stitch size"""
    out = []
    for n, rows in patterns.items():
        K = rows if isinstance(rows, dict) else chart(rows); R = max((r for M in sizes if len(M[0]) >= 12 and (r := lay(K, M, H, W))), key=lambda r: r['told'], default=None)
        if R: out.append((n, R['told'], R))
    out.sort(key=lambda o: -o[1])
    for n, v, R in out[:1]:
        R['cross'] = crossings(R); R['slip'] = slipped(R); R['lead'] = lead(R); told_by = [q for q in ([x['nats'] > 0 for x in R['cross']], [x['worked'] > 0 for x in R['slip']], [x['yarn'] > 0 for x in R['slip']]) if q]
        bare = max((r['told'] for M in sizes if len(M[0]) >= 12 for p in PLAIN if (r := lay(chart(p), M, H, W))), default=0.) if R['chart']['slip'].any() else -np.inf          # nothing slipped at all: that must explain the photo clearly less well
        R['named'] = bool(v >= TOLD and (len(out) < 2 or v - out[1][1] >= CLEAR)); T = R['table']['log']; R['fit'] = R['share'] / float((np.exp(T) * T).mean()); R['sure'] = bool(v >= max(TOLD, bare + CLEAR) and R['fit'] >= FIT and np.mean([g > .1 for *_, g in R['patches']]) >= COVER and R['lead'] >= CLEAR and all(np.mean(q) > .6 for q in told_by) and len(told_by))          # a pattern that lies wrong has crossings and slipped stitches that say this and that
    return out

def which(net, im, patterns, p=None):
    """patterns: {name: rows as in chart()}. -> [(name, nats, lay()'s dict)], best first. For the first one also named: does it fit, and better than the next; sure: is there only one place it can lie; cross: from crossings()"""
    import legnet
    Z = None if p else legnet.sizes(net, im); return among([tx.marks(net, im, z) for z in ([p] if p else legnet.span(*Z[::2]))], *im.shape[:2], patterns)

def mistakes(R):
    """Cables crossed the wrong way: the group that should pass in front lies behind. -> [dict of crossings()], None if the place isn't sure"""
    return sorted((x for x in R['cross'] if x['nats'] < -WRONG), key=lambda x: x['nats']) if R['sure'] else None

def piece(rows, u, v):
    """u x v repeats as stitches.knit gives them, for rows as in chart(); a repeat that starts later leaves plain stitches at the edges"""
    from chart import moved
    K = chart(rows); b, a = K['face'].shape; R = []
    for r in range(b * v):
        m, t = moved(rows[r % b]); m %= a; plain = ['kp'[int(K['face'][r % b, i % a if r % 2 else (a - 1 - i) % a]) ^ r % 2] for i in range(a)]; R.append(plain[:m] + st.parse(t) * (u - (m > 0)) + (plain[m:] if m else []))
    return st.knit(a * u, R), K

def columns(f, K, u):
    """Row and column (left to right) of every loop of a piece u repeats wide; a slipped stitch makes no loop"""
    b, a = K['face'].shape; free = {r: [c for c in (range(a * u) if r % 2 else range(a * u - 1, -1, -1)) if r < 0 or not K['slip'][r % b, c % a]] for r in {l[1] for l in f['path']}}; return [(r, free[r][n]) for _, r, n in f['path']]

def slanted(f, K, X, T, S, build=(2., .3), sink=1.):
    """The string of a piece (build3d.string's points, loops, places along the loop) with its columns slanting as layout() has them, for laying it on a photo: the build steps each loop aside all at once, here the way is spread along the columns and the stitches turn with it. -> points: across in stitches, up in rows, towards the viewer"""
    import build3d as b3
    b, a = K['face'].shape; Y, wide, z = layout(K, *build); u = sum(l[1] == -1 for l in f['path']) // a; L = f['path']; C = columns(f, K, u); N = b3.ranks(f)[0]; M = np.array([Y[r % b, c % a] + c // a * wide for r, c in C]); h = np.array([z[r % b, c % a] for r, c in C]); no = {l: i for i, l in enumerate(L)}; n = np.arange(len(L)); kid, low = n.copy(), n.copy()
    for l, A in f['through'].items():
        for q in A: kid[no[q]] = no[l]; low[no[l]] = no[q]
    y = X[:, 1] - N[T, 1]; r = np.clip((y + .1) / .22, 0, 1); r = r * r * (3 - 2 * r); side = X[:, 0] - N[T, 0] - r * (N[kid[T], 0] - N[T, 0]); q = np.clip(y / RHO, -1, 1); go = np.where(q > 0, M[kid[T]] - M[T], M[T] - M[low[T]]); t = -ROLL * np.arctan2(go, RHO); D = np.c_[M[T] + q * go + side * np.cos(t), (X[:, 1] + side * np.sin(t)) / RHO, X[:, 2] + h[T]] - X; tall = np.tile(rows_high(K, sink), max(l[1] for l in L) // b + 3); up = np.r_[0, np.cumsum(tall)] / tall[:b].mean(); D[:, 1] += np.interp(X[:, 1] / RHO, np.arange(len(up)), up) - X[:, 1] / RHO; at = np.arange(len(X)); own = S >= 0; return X + np.stack([np.interp(at, at[own], D[own, k]) for k in range(3)], 1)          # the strands between go with the loops at both ends

def draw(im, R, rows, size=1000):
    """The yarn over the photo: each row its own colour, what lies behind drawn first; crossings marked: green as written, red the other way, grey too close to call; slipped stitches a white dot"""
    import cv2, build3d as b3
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); K, T = R['chart'], R['table']; uv = _each(T, _marks(R), R['c'], R['a'])[0]; lo = np.floor(uv.min(0) / [T['wide'], T['high']]).astype(int) - 1; hi = np.ceil(uv.max(0) / [T['wide'], T['high']]).astype(int) + 1; u, w = hi - lo
    f, _ = piece(rows, u, w); X, L, S = b3.string(f); X = slanted(f, K, X, L, S, R['build'][:2], *R['build'][2:]); row = np.array([l[1] for l in f['path']])[L]; P = where(R)(X[:, :2] + lo * [T['wide'], T['high']])[0] * [1, -1] * z; ok = ((P > 0) & (P < v.shape[1::-1])).all(1); Q = (P * 8).round().astype(int)
    for i in np.argsort(X[:-1, 2], kind='stable'):
        if ok[i] and ok[i + 1]: h = int(row[i] * 47 % 180); c = cv2.cvtColor(np.uint8([[[h, 230, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist(); cv2.line(v, Q[i].tolist(), Q[i + 1].tolist(), (0, 0, 0), 4, cv2.LINE_AA, 3); cv2.line(v, Q[i].tolist(), Q[i + 1].tolist(), c, 2, cv2.LINE_AA, 3)
    for x in R.get('slip', []): cv2.circle(v, tuple((x['at'] * z).astype(int).tolist()), max(3, int(.12 * R['P'] * z)), (0, 0, 255) if min(x['worked'], x['yarn']) < -WRONG else (255, 255, 255), -1, cv2.LINE_AA)
    for x in R.get('cross', []): cv2.circle(v, tuple((x['at'] * z).astype(int).tolist()), int(.7 * R['P'] * z), (0, 200, 0) if x['nats'] > WRONG else (0, 0, 255) if x['nats'] < -WRONG else (200, 200, 200), 2, cv2.LINE_AA)
    return v

if __name__ == '__main__':                                       # python3 cables.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."      one repeat, right side row first; knits, purls, sl1, sl1 wyif, c4f, 2/1 rpc ...
    import sys, cv2, eval_legs
    im = cv2.imread(sys.argv[2]); rows = [r.strip() for r in sys.argv[4].split('/')]; O = which(eval_legs.load(sys.argv[1]), im, {'yours': rows})
    if not O: sys.exit("can't tell: too few stitches found")
    R = O[0][2]; D = mistakes(R); print('laid;', 'sure' if R['sure'] else 'not sure: it fits badly, or it could lie elsewhere as well')
    for x in R['cross']: print(x['at'].round().astype(int).tolist(), f"row {x['row']}: written with the front group going {'right' if x['goes'] == 'r' else 'left'};", 'so it looks' if x['nats'] > WRONG else 'looks the other way round' if x['nats'] < -WRONG else 'too close to call')
    if R['slip']: print(len(R['slip']), 'slipped stitches;', ', '.join(f"{sum(x[q] < -WRONG for x in R['slip'])} look {t}" for q, t in (('worked', 'worked instead'), ('yarn', 'as if the yarn passed on the other side'))))
    print("mistakes: can't tell" if D is None else f'{len(D)} crossed the wrong way'); cv2.imwrite(sys.argv[3], draw(im, R, rows))
