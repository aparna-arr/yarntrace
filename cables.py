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
MISPLACED, FORGOTTEN = 8., 12.                                                   # nats for a crossing to be wrong, forgotten, early or late: sound ones reached 6.6 (9 for forgotten), real wrong ones 18 to 23
THERE = 1.                                                      # how well each cable has to fit, 1 as the build itself would: right ones 1.1 to 2.3, ones that aren't there -.1 to .9
LOOK = 4.                                                        # nats for a crossing to be worth a look where the pattern isn't sure
TOLD, CLEAR, WRONG = 100., 30., 5.                               # nats: for the pattern over marks strewn at random; by which it, or its place, has to lead the next; by which a crossing has to look the other way round (74 sound ones on four photos: the worst had 1.8)
PLAIN = (['k2', 'p2'], ['p2', 'k2'])
SHAPE = .4                                                       # rows may look higher or lower than the build has them by this much (log): one mesh of slipped stitches laid as another needs stitches of a shape no yarn makes. Not asked of cables, which draw in
FIT, COVER = 1.2, .9                                             # how well the marks fit, against what the build itself would give, and in how much of the photo they fit at all: right cables had 1.25 to 1.93 and .94 to 1; wrong ones that seemed to lie in one place only had up to 1.3 but there .75, or up to 1.18
BEHIND = .4                                                      # how much is seen of a loop behind another one in a decrease
EDGE = 1.5                                                       # nothing is said about holes closer to the edge of the photo, in stitches
DARK, AGAINST = .1, 30.                                             # share of places in the fabric with a gap as dark; nats of marks one yarn over without its hole weighs
SEEN, SHUT, LOOSE = .5, .25, .1                                  # share of the yarn overs that must show a hole, else the ground is taken another way; share of them without one, and of holes without a yarn over, above which a single one more isn't a mistake (sound photos .04 to .17 and 0 to .04; where cables pull the lace shut .38 to .59 and .19 to .47)
OFF = 1.                                                        # stitches from a yarn over to the nearest hole, for its own to be missing
OPEN = .5                                                        # a yarn over is a loop too, only wide open: how much of a stitch's marks it leaves about its hole
HOLE, NEAR_HOLE, STRAY = .7, .5, .2; HANG, CLOSE = np.linspace(-.8, .8, 9), .3                              # share of yarn overs that show as a hole; how far from its place, in stitches; share of the holes seen that are something else; see hangs()
ROLL = .8                                                        # how much of a column's slant its stitches turn with

# where in its row a loop shows, going by the build: a knit loop's legs in the middle of it (half a row up), a purl loop's head above that, its foot below. texture.MARKS gives places only up to whole rows, which is enough where nothing leans and nothing is open; there they are kept, sheet.py counts its rows by them, and brick stitch lies more clearly
LOOKS = [[(w, px, (py + .5) % 1 if f == 0 else py + (.5 if py > .6 else -.5), pa) for w, px, py, pa in tx.MARKS[f]] for f in (0, 1)]

def chart(rows):
    """rows: one repeat, right side row first; knits, purls, slipped stitches (sl1, sl1 wyif), crosses (stitches.cross), and yarn overs with as many decreases in the same row, '2| ...' as in chart.moved. -> face (rows, columns): 1 = purl as seen from the front, columns left to right; step: how many columns each stitch lies right of the one it is worked into; arm: 1 in front, -1 behind, -2 or 2 the middle of three parts, behind or in front of both, 0 not crossed there; slip: 1 slipped with the yarn behind, 2 with the yarn in front; crossed: [(row, leftmost column, stitches, 'r' or 'l': where the front group goes)]; over: 1 at a yarn over; behind: {(row, column): steps of the loops behind the front one in a decrease}"""
    from chart import moved
    P = [moved(r) for r in rows]; W = [sum(st.uses(s) for s in st.parse(t)) for _, t in P]; a, b = W[0], len(P); assert len(set(W)) == 1 and b % 2 == 0, f'rows of one length, an even number of them: {W}'
    assert all(sum(st.uses(s) if st.cross(s) or s[:2] == 'sl' else st.ST[s][1] for s in st.parse(t)) == a for _, t in P), 'as many yarn overs as decreases in every row'
    face, step, arm, slip, over = (np.zeros((b, a), int) for _ in range(5)); crossed, behind = [], {}
    for r, (m, t) in enumerate(P):
        lacy = any(not st.cross(s) and st.ST[s][:2] != (1, 1) and s[:2] != 'sl' for s in st.parse(t)); i = m; o = 0 if lacy else m          # a decrease that takes stitches of the next repeat leaves its loop in this one
        put = (lambda q: q % a) if r % 2 else (lambda q: (a - 1 - q) % a); way = 1 if r % 2 else -1
        for s in st.parse(t):
            if x := st.cross(s):
                first, second, front, faces, mid, over_ = x; assert not mid or r % 2 == 0, 'three parts only on right side rows'; front = front == (r % 2 == 0); n = first + mid + second          # the first group taken aside, the second worked before it
                for q in range(n): k = r, put(i + q); own = q >= second + mid; face[k] = (faces[q] == 'p') != (r % 2 == 1); still = second <= q < second + mid; step[k] = way * (second - first if still else second + mid if own else -first - mid); arm[k] = (2 if over_ else -2) if still else 1 if own == front else -1
                crossed.append((r, min(i, i + n - 1) % a if r % 2 else put(i + n - 1), n, 'l' if (front == (r % 2 == 0)) else 'r'))
            elif s in ('sl', 'slf', 'slb'): slip[r, put(i)] = 1 if s == 'sl' or (s == 'slf') != (r % 2 == 0) else 2
            else:
                use, new, stack = st.ST[s]; assert (use, new) in ((1, 1), (0, 1), (2, 1), (3, 1)), f'not in a photo with cables yet: {s}'
                k = r, put(o); over[k] = use == 0; face[k] = use > 0 and (s in st.PURLS) != (r % 2 == 1); S = [way * (o - i - q) for q in (stack if r % 2 == 0 else stack[::-1])]          # from the back the order of the loops is the other way round
                if S: step[k] = S[0]; behind |= {k: S[1:]} if S[1:] else {}
            i += st.uses(s); o += st.uses(s) if st.cross(s) or s[:2] == 'sl' else st.ST[s][1]
    for r, c in zip(*np.nonzero(over)): face[r, c] = face[r, next(q % a for d in range(1, a) for q in (c - d, c + d) if not over[r, q % a])]          # looks like the stitches beside it
    assert (slip == 0).any(0).all(), 'a column that is never worked'
    for r, c in zip(*np.nonzero(slip)): face[r, c] = face[next(q % b for q in range(r, r - b, -1) if not slip[q % b, c]), c]          # it goes on showing the loop it was
    return dict(face=face, step=step, arm=arm, crossed=crossed, slip=slip, over=over, behind=behind)

def holed(K):
    """Yarn overs (rows, columns), and the loops behind in each decrease; written.py asks for charts without either"""
    return K.get('over', np.zeros(K['face'].shape, int)), K.get('behind', {})

def layout(K, ease=1., tight=.6):
    """Where the middle of every loop lies when each column spreads its steps to the side over the rows about them. -> x (rows, columns), width of the repeat, in stitches; depth (rows, columns): how much in front"""
    step, arm = K['step'], K['arm']; b, a = step.shape; open_, behind = holed(K); up = {((r - 1) % b, (c - q) % a): q for r, c in np.ndindex(b, a) if not open_[r, c] for q in (*behind.get((r, c), ()), step[r, c])}; X, z = np.zeros((b, a)), np.zeros((b, a)); n = np.arange(-NEAR, NEAR + 1); g = np.exp(-n ** 2 / 2 / ease ** 2); g /= g.sum(); way = {}
    for r, c in np.ndindex(b, a):                                # along the column, up and down from here
        at = way[r, c] = np.zeros(2 * NEAR + 1, int)
        for i in range(NEAR): at[NEAR + i + 1] = at[NEAR + i] + up[(r + i) % b, (c + at[NEAR + i]) % a]; at[NEAR - i - 1] = at[NEAR - i] - step[(r - i) % b, (c + at[NEAR - i]) % a]
    meet = lambda r, c: any(arm[(r + i) % b, (c + d) % a] for i, d in zip(n, way[r, c]))          # columns also part at a yarn over, but nothing draws in there
    gap = np.array([[tight if (way[r, c] != way[r, (c + 1) % a]).any() and (not open_.any() or meet(r, c) or meet(r, (c + 1) % a)) else 1. for c in range(a)] for r in range(b)]); wide = float(gap.sum(1).mean()); gap += (wide - gap.sum(1, keepdims=True)) / a
    even = np.c_[np.zeros(b), np.cumsum(gap, 1)[:, :-1]]; even -= (even - np.arange(a) * wide / a).mean(1, keepdims=True)
    for r, c in np.ndindex(b, a):
        for i, w, d in zip(n, g, way[r, c]): q, m = divmod(c + d, a); X[r, c] += w * (even[(r + i) % b, m] + q * wide); z[r, c] += np.clip(arm[(r + i) % b, m], -1, 1) * np.exp(-abs(i - 1 - (i > 1) * .5) / 1.2)
    return X, wide, z - .3 * (K['face'] == 1)

def rows_high(K, sink=1.):
    """How high each row looks, 1 = like plain fabric. sink: for rows that show knit all along while others show purl all along: they fall back behind the purl ridges (a welt), all the more where slipped stitches hold the fabric together"""
    knit, purl = (((K['face'] == f) | (K['slip'] > 0)).all(1) for f in (0, 1)); return np.where(knit & (knit | purl).all() & purl.any(), sink, 1.) * (1 - SQUASH * float((K['slip'] > 0).mean()))

def shown(K, r, c, high=RHO):
    """The marks one place of the repeat leaves, as texture.MARKS. A slipped stitch makes no new loop there: the one below reaches on up, its legs opening over all the rows it spans, and the yarn goes past behind it, or in front as a bar."""
    slip, face, L = K['slip'], K['face'], LOOKS if K['step'].any() or holed(K)[0].any() else tx.MARKS; b = len(slip); f = int(face[r, c]); at = down = 0
    while slip[(r - at) % b, c]: at += 1                         # rows up from where the loop was made
    while slip[(r + down + 1) % b, c]: down += 1                 # and on to where it is worked
    n = at + down + 1; out = []
    if n == 1: return L[f]
    if at == 0 and f == 1: out += L[1]                    # its own bump
    t = (at + .5) / n
    if at or f == 0: out += [(w * (.3 if slip[r, c] == 2 else 1.), .5 + np.sign(px - .5) * (abs(px - .5) + (t - .5) * .3), py, np.pi / 2 + np.sign(pa - np.pi / 2) * np.arctan2(.29, n * high)) for w, px, py, pa in L[0]]
    if slip[r, c] == 2: out += [(.6, px, .45 if L is tx.MARKS else -.05, 0.) for px in (.3, .7)]
    return out

def looks(K, ease=1., tight=.6, sink=1.):
    """What the fabric shows: [(across, up, direction, weight)] over one repeat, in stitches and rows, And the repeat's width. What lies behind a crossing is out of sight."""
    X, wide, z = layout(K, ease, tight); b, a = K['face'].shape; tall = rows_high(K, sink); high = RHO * tall.mean(); up = np.r_[0, np.cumsum(tall)] / tall.mean(); Q = []
    open_, behind = holed(K)
    for r, c in np.ndindex(b, a):                                # each loop goes from its own place up to the stitch that is worked into it: a crossing or a decrease leans the loops of the row below
        n = (r + 1) % b; q, w0 = next(((q, w) for k in range(a) if not open_[n, k] for q, w in ((K['step'][n, k], 1.), *((q, BEHIND) for q in behind.get((n, k), ()))) if (k - q) % a == c)); m = c + q
        d = X[n, m % a] + (m // a) * wide - X[r, c]; t = -ROLL * np.arctan2(d, high); Q.append((X[r, c], r, d, np.cos(t), np.sin(t) / high, z[r, c], K['face'][r, c], c, w0 * (OPEN if open_[r, c] else 1.)))
    Q = np.array(Q); out = []; all_ = np.concatenate([Q + [i * wide, j * b, *[0] * 7] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    for low, r, d, ux, uy, h, f, c, w0 in Q:
        for w, px, py, pa in shown(K, int(r), int(c), high):
            w = w * w0
            x, y = low + py * d + (px - .5) * ux, r + py + (px - .5) * uy; v = np.cos(pa) * np.array([ux, uy * high]) + np.sin(pa) * np.array([d, high]) / high
            o = all_[(all_[:, 5] > h + .15) & (h < 0) & (all_[:, 5] > 0)]; fy = y - o[:, 1]; fx = (x - o[:, 0] - fy * o[:, 2]) / o[:, 3]; hid = ((np.abs(fx) < .5) & (fy - fx * o[:, 4] > 0) & (fy - fx * o[:, 4] < 1)).any()
            if sink < 1: y = np.interp(y % b, np.arange(b + 1), up); w = w if any(K['slip'][(int(r) + n) % b, int(c)] for n in (-1, 0, 1)) else w * tall[int(r)] / tall.max()          # the slipped stitch itself lies in front
            out.append((x % wide, y % b, np.arctan2(v[1], v[0]) % np.pi, w * (.1 if hid else 1.)))
    return np.array(out), wide

def table(K, ease=1., tight=.6, sink=1., stray=None, hang=(0., 0., NEAR_HOLE)):
    """-> dict(log: nats for a mark at each place and direction of the repeat (NA, up, across), wide, high, cost: marks expected per stitch). stray: holes seen per stitch where no yarn over is; then one more layer after the directions, nats for a hole, and holes: how many are expected per stitch. hang: from hangs()"""
    M, wide = looks(K, ease, tight, sink); b, a = K['face'].shape; high = RHO * rows_high(K, sink).mean(); nx, ny = round(wide * NX), b * NY; y, x = np.meshgrid((np.arange(ny) + .5) / NY, (np.arange(nx) + .5) * wide / nx, indexing='ij'); ang = (np.arange(NA) + .5) * np.pi / NA; T = np.zeros((NA, ny, nx))
    for px, py, pa, w in M: dx, dy, da = (x - px + wide / 2) % wide - wide / 2, ((y - py + b / 2) % b - b / 2) * high, (ang - pa + np.pi / 2) % np.pi - np.pi / 2; g = np.exp(-(dx ** 2 + dy ** 2) / 2 / SPREAD ** 2); h = np.exp(-da ** 2 / 2 / TURN ** 2); T += w * h[:, None, None] / h.sum() * g / g.sum()
    T *= T.size / (wide * b); cost = float(T.mean()) + tx.REST; out = dict(log=np.log((T + tx.REST) / cost), wide=wide, high=b, cost=cost, rho=high)
    if stray is None: return out
    X, _, _ = layout(K, ease, tight); up = np.r_[0, np.cumsum(rows_high(K, sink))] / rows_high(K, sink).mean(); return gaps(dict(out, open=[(X[r, c], up[r]) for r, c in zip(*np.nonzero(holed(K)[0]))]), stray, hang)          # in the build the hole is half a row below the middle of the open loop

def gaps(T, stray, hang):
    """Table T with the layer that says where holes are to be expected"""
    _, ny, nx = T['log'].shape; wide, b = T['wide'], T['high']; y, x = np.meshgrid((np.arange(ny) + .5) / NY, (np.arange(nx) + .5) * wide / nx, indexing='ij'); E = np.zeros((ny, nx))
    for px, py in T['open']: dx, dy = (x - px - hang[0] + wide / 2) % wide - wide / 2, ((y - py + b / 2) % b - b / 2) * T['rho'] - hang[1]; g = np.exp(-(dx ** 2 + dy ** 2) / 2 / hang[2] ** 2); E += HOLE * g / g.sum()
    E = E * E.size / (wide * b) + stray; return dict(T, log=np.concatenate([T['log'][:NA], np.log(E / E.mean())[None]]), holes=float(E.mean()))

def bins(a, turn, T):
    """Which layer of the table each mark belongs to; a hole has no direction (nan)"""
    ang = (a - turn) % np.pi; return np.where(np.isnan(ang), len(T['log']) - 1, np.minimum(np.nan_to_num(ang) / np.pi * NA, NA - 1).astype(int))

def crowd(T, w, a, area, size):
    """Nats for how many marks, and holes, there are, on stitches of this area"""
    out = 0.; hole = np.isnan(a)
    for k, cost in ((~hole, T['cost']), (hole, T.get('holes'))):
        if cost is not None: n = w[k].sum(); out += -n * np.log(area * max(n, 1e-9) / size / cost) - (size / area * cost - n)
    return out

def told(T, G, c, a):
    """Nats of each mark on grids G (..., 3, 2): lower left corner, step to the next stitch, to the next row"""
    uv = (c - G[..., :1, :]) @ np.linalg.inv(G[..., 1:, :]); ang = bins(a, np.arctan2(G[..., 1, 1], G[..., 1, 0])[..., None], T); _, ny, nx = T['log'].shape
    return T['log'][ang, np.minimum((uv[..., 1] % T['high'] / T['high'] * ny).astype(int), ny - 1), np.minimum((uv[..., 0] % T['wide'] / T['wide'] * nx).astype(int), nx - 1)]

def by(T):
    """For texture.climb: how well a grid explains the marks when the repeat starts at its corner"""
    def score(G, c, a, w, size, p=None, W=None):
        area = np.linalg.det(G[1:])
        if area < 1: return -1e9
        u, v = G[1:]; wide = np.hypot(*u); r = np.log(np.hypot(*v) / wide / T['rho']) / .22
        if abs(r) > SHAPE / .22 and T['rho'] < RHO: return -1e9
        x = u @ v / area / .15; t = np.arctan2(u[1], u[0]) / np.radians(15); z = 0 if p is None else np.log(wide / p) / .25
        return float((w * told(T, G, c, a)).sum() + crowd(T, w, a, area, size) - (r * r + x * x + t * t + z * z) / 2)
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
                ang = bins(a[I], t, T) * ny * nx
                for s in sizes:
                    for h in np.array(high) * T['rho']:
                        B = np.array([[np.cos(t), np.sin(t)], [-h * np.sin(t), h * np.cos(t)]]) * s * p; uv = (c[I] - m) @ np.linalg.inv(B) / [T['wide'], T['high']] * [nx, ny]; uv = np.floor(uv); i, j = uv[:, 0].astype(int) % nx, uv[:, 1].astype(int) % ny; D = np.bincount(ang + j * nx + i, w[I], T['log'].size).reshape(-1, ny, nx); v = np.fft.irfft2((F * np.conj(np.fft.rfft2(D))).sum(0), (ny, nx)); area = np.linalg.det(B); q = np.unravel_index(v.argmax(), v.shape); got.append((float(v[q]) + crowd(T, w[I], a[I], area, size), k, np.r_[(m - np.array([q[1] / nx * T['wide'], q[0] / ny * T['high']]) @ B)[None], B]))
        for v, k, G in sorted(got, key=lambda g: -g[0])[:6]: v, G = tx.climb(G, c[I], a[I], w[I], size, p, by=by(tables[k])); out.append((v / max(n, 1), k, m, G))
    return sorted(out, key=lambda o: -o[0])[:most]

def lay(K, M, H, W, most=3):
    """-> dict(share: nats per mark, told: nats in all, patches, ...) or None"""
    best = None; c, a, w, p = M; build = [(e, t) for e in EASE for t in TIGHT] if K['crossed'] else [(EASE[0], TIGHT[0]), (EASE[0], TIGHT[0], SINK)][:1 + bool(K['slip'].any() and len(set(rows_high(K, SINK))) > 1)]; hole = np.isnan(a); stray = max(.001, STRAY * hole.sum() * RHO * p * p / H / W) if hole.any() else None; tables = [table(K, *q, *[1.] * (3 - len(q)), stray) for q in build]
    for v, k, m, G in begin(tables, M, H, W, most=most):
        R = tx.cover(c, a, w, H, W, (v, m, G, None), by=by(tables[k]))
        if R:
            g = float(np.mean([x for *_, x in R['patches']]))
            if best is None or g > best['share']: best = dict(R, share=g, told=g * w.sum(), table=tables[k], build=build[k], stray=stray, chart=K, begun=v)
    return best and hangs(best)

def onto(K, Q, H, W):
    """Pattern K laid on the marks of Q (from lay()) starting from where Q lies"""
    c, a, w = Q['c'], Q['a'], Q['w']; Q = {k: v for k, v in Q.items() if k != 'hang'}; T = again(Q, K); patches = []
    for m, G, _ in Q['patches']: I, size = tx.patch(c, m, min(3 * Q['P'], min(H, W) / 2), H, W); v, G = tx.climb(G, c[I], a[I], w[I], size, Q['P'], start=.06, keep=25., by=by(T)); patches.append((m, G, v / w[I].sum()))
    g = float(np.mean([x for *_, x in patches])); return hangs(dict(Q, patches=patches, share=g, told=g * w.sum(), table=T, chart=K))

def hangs(R):
    """How a yarn over hangs depends on the yarn and the hand, but is the same all over the fabric: the holes may all lie off to the same side of where the build has them, and then each lies closer to that. -> R with hang (stitches across, up, spread), and told with what that gains"""
    hole = np.isnan(R['a']); K = R['chart']
    if not hole.any() or not holed(K)[0].any() or 'hang' in R: return R
    G, c, a = _marks(R)[hole], R['c'][hole], R['a'][hole]; w = R['w'][hole]; was = w @ _each(R['table'], G, c, a)[1](); best = 0., R['table'], (0., 0., NEAR_HOLE)
    for x in HANG:
        for y in HANG: T = gaps(R['table'], R['stray'], (x, y, CLOSE)); v = w @ _each(T, G, c, a)[1]() - was - (x * x + y * y) / 2 / .5 ** 2; best = max(best, (float(v), T, (x, y, CLOSE)), key=lambda q: q[0])
    return dict(R, table=best[1], hang=best[2], told=R['told'] + best[0])

def again(R, K):
    """The table for other rows, built as the ones that lie on the photo"""
    e = R['build']; return table(K, *e, *[1.] * (3 - len(e)), R.get('stray'), R.get('hang', (0., 0., NEAR_HOLE)))

def flip(K, n):
    """The same stitches with crossing n of the repeat the wrong way: the other group in front"""
    r, c, m, to = K['crossed'][n]; arm = K['arm'].copy(); i = np.arange(c, c + m) % arm.shape[1]; arm[r, i] *= np.where(np.abs(arm[r, i]) == 1, -1, 1); X = list(K['crossed']); X[n] = r, c, m, 'l' if to == 'r' else 'r'; return dict(K, arm=arm, crossed=X)

def _marks(R):
    """The grid each mark is read by: the nearest patch that explains its marks"""
    from scipy.spatial import cKDTree
    if 'grids' in R: return R['grids']                           # laid as one sheet, sheet.cloth()
    P = [q for q in R['patches'] if q[2] > .1] or R['patches']; i = cKDTree(np.array([m for m, *_ in P])).query(R['c'])[1]; return np.array([G for _, G, _ in P])[i]

def in_sight(R):
    """-> function: is this place of the photo (y up) on fabric that was read?"""
    from scipy.spatial import cKDTree
    P = [m for m, _, g in R['patches'] if g > .1]
    if 'grids' in R: near = cKDTree(R['c']); return lambda p: near.query(p)[0] < R['P']
    return lambda p: bool(P) and min(np.abs(p - s).max() for s in P) < 1.5 * R['P']

def _each(T, G, c, a):
    B = np.linalg.inv(G[:, 1:]); uv = np.einsum('ni,nij->nj', c - G[:, 0], B); ang = bins(a, np.arctan2(G[:, 1, 1], G[:, 1, 0]), T); _, ny, nx = T['log'].shape; at = lambda di=0, dj=0: T['log'][ang, ((uv[:, 1] % T['high'] / T['high'] * ny).astype(int) + dj) % ny, ((uv[:, 0] % T['wide'] / T['wide'] * nx).astype(int) + di) % nx]; return uv, at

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
    K, T = R['chart'], R['table']; G = _marks(R); uv, at = _each(T, G, R['c'], R['a']); own = at(); a = K['face'].shape[1]; wide, b = T['wide'], T['high']; place = where(R); X, _, _ = layout(K, *R['build'][:2]); out = []; seen = in_sight(R)
    for n, (r, c, m, to) in enumerate(K['crossed']):
        d = (own - _each(again(R, flip(K, n)), G, R['c'], R['a'])[1]()) * R['w']; low = [X[(r - 1) % b, (c + i) % a] + (c + i) // a * wide for i in (0, m - 1)]; mid = r - .5; x = np.mean(low); half = np.ptp(low) / 2 + .8
        i, j = np.round((uv[:, 0] - x) / wide), np.round((uv[:, 1] - mid) / b); near = (np.abs(uv[:, 0] - x - i * wide) < half) & (np.abs(uv[:, 1] - mid - j * b) < NEAR / 2)
        for q in sorted(set(zip(i[near].astype(int).tolist(), j[near].astype(int).tolist()))):
            k = near & (i == q[0]) & (j == q[1]); e = half - .8 if 'grids' in R else 0.; P = place([[x + q[0] * wide + d, mid + q[1] * b] for d in (0, e, -e)])[0]; p = P[0]          # on a sheet every place has a grid, but a crossing cut by the edge says little
            if k.sum() >= m and all(map(seen, P)): out.append(dict(at=p * [1, -1], nats=float(d[k].sum()), goes=to, row=r + 1, first=c, size=m, n=n))
    return out

def recrossed(K, n, rows=None):
    """The same stitches with crossing n of the repeat made some rows later (or earlier, less than 0), None: not at all. -> chart, or None where the rows about it don't allow that: other crossings of these stitches in the way, or knits and purls that change places"""
    r, c, m, to = K['crossed'][n]; b, a = K['face'].shape; i = np.arange(c, c + m) % a; near = np.arange(r - 3, r + 4) % b
    if np.ptp(K['face'][:, i][near], 1).any() or np.ptp(K['face'][:, i][near], 0).any() or K['slip'][:, i][near].any() or holed(K)[0][:, i][near].any(): return None
    step, arm = K['step'].copy(), K['arm'].copy(); own, of = step[r, i], arm[r, i]; step[r, i] = arm[r, i] = 0; X = list(K['crossed']); X.pop(n)
    if rows is not None:
        q = (r + rows) % b; between = [(r + d) % b for d in range(min(rows, 0), max(rows, 0) + 1)]
        if step[between][:, i].any(): return None
        step[q, i], arm[q, i] = own, of; X.insert(n, (q, c, m, to))
    return dict(K, step=step, arm=arm, crossed=X)

def misplaced(R):
    """Every crossing in the photo: was it made at all, or two rows early or late (cables are crossed on right side rows)? The same grid, the stitches about it once as written, once so. -> [dict(at (x, y), row, first, size, nats {'forgotten', 'early', 'late'}: for as written over each)]"""
    K, T = R['chart'], R['table']; G = _marks(R); uv, at = _each(T, G, R['c'], R['a']); own = at(); a = K['face'].shape[1]; wide, b = T['wide'], T['high']; place = where(R); X, _, _ = layout(K, *R['build'][:2]); out = []; seen = in_sight(R)
    over = lambda V: _each(V, np.stack([G[:, 0], G[:, 1] * wide / V['wide'], G[:, 2]], 1), R['c'], R['a'])[1]()          # a repeat without its crossing doesn't draw in and is wider
    for n, (r, c, m, to) in enumerate(K['crossed']):
        ways = {w: q for w, d in (('forgotten', None), ('early', -2), ('late', 2)) if (q := recrossed(K, n, d))}; ways = {w: (own - over(again(R, q))) * R['w'] for w, q in ways.items()}
        low = [X[(r - 1) % b, (c + i) % a] + (c + i) // a * wide for i in (0, m - 1)]; mid = r - .5; x = np.mean(low); half = np.ptp(low) / 2 + .8; tall = min(NEAR / 2 + 2, b / 2)
        i, j = np.round((uv[:, 0] - x) / wide), np.round((uv[:, 1] - mid) / b); near = (np.abs(uv[:, 0] - x - i * wide) < half) & (np.abs(uv[:, 1] - mid - j * b) < tall)
        for q in sorted(set(zip(i[near].astype(int).tolist(), j[near].astype(int).tolist()))) if ways else ():
            k = near & (i == q[0]) & (j == q[1]); p = place([[x + q[0] * wide + d, mid + q[1] * b + e] for d, e in ((0, 0), (half, 0), (-half, 0), (0, 3), (0, -3))])[0]
            if k.sum() >= m and all(map(seen, p)): out.append(dict(at=p[0] * [1, -1], row=r + 1, first=c, size=m, nats={w: float(v[k].sum()) for w, v in ways.items()}))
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
    K, T = R['chart'], R['table']; G = _marks(R); uv, at = _each(T, G, R['c'], R['a']); own = at(); wide, b = T['wide'], T['high']; tall = rows_high(K, *R['build'][2:]); up = np.r_[0, np.cumsum(np.tile(tall, 3))] / tall.mean(); place = where(R); out = []; seen = in_sight(R)
    for r, c, n in runs(K):
        d = {what: (own - _each(again(R, instead(K, r, c, n, what)), G, R['c'], R['a'])[1]()) * R['w'] for what in ('worked', 'yarn')}; lo, hi = up[r], up[r + n]; x, y = layout(K, *R['build'][:2])[0][r, c], (lo + hi) / 2
        i, j = np.round((uv[:, 0] - x) / wide), np.round((uv[:, 1] - y) / b); near = (np.abs(uv[:, 0] - x - i * wide) < 1) & (np.abs(uv[:, 1] - y - j * b) < (hi - lo) / 2 + 1)
        for q in sorted(set(zip(i[near].astype(int).tolist(), j[near].astype(int).tolist()))):
            k = near & (i == q[0]) & (j == q[1]); p = place([[x + q[0] * wide, y + q[1] * b]])[0][0]
            if k.sum() > 1 and seen(p): out.append(dict(at=p * [1, -1], row=r + 1, column=c, rows=n, **{w: float(v[k].sum()) for w, v in d.items()}))
    return out

def where(R):
    """-> function: place of the grid (stitches across, rows up) -> point of the photo (y up); the patches round about, blended, or the sheet's"""
    if 'place' in R: return R['place']
    return tx.stitches(dict(R, c=R['c'][:1], a=R['a'][:1], w=R['w'][:1]))[1]

def holey(M, holes):
    """Marks (texture.marks) with the holes seen in the photo, [(x, y, radius)], added as marks without a direction. What is marked inside a hole is seen through it"""
    c, a, w, p = M; q = np.reshape(holes, (-1, 3)); h = q[:, :2] * [1, -1]; k = (np.hypot(*(c[:, None] - h[None]).transpose(2, 0, 1)) > q[None, :, 2]).all(1); c, a, w = c[k], a[k], w[k]; return np.r_[c, h], np.r_[a, np.full(len(h), np.nan)], np.r_[w, np.ones(len(h))], p

def among(sizes, H, W, patterns, holes=()):
    """which() from the marks on (texture.marks), found at each likely stitch size. holes: [(x, y, radius)] seen in the photo, asked for where some pattern has yarn overs"""
    out = []; patterns = {n: rows if isinstance(rows, dict) else chart(rows) for n, rows in patterns.items()}
    if len(holes) and any(holed(K)[0].any() for K in patterns.values()): sizes = [holey(M, holes) for M in sizes if len(M[0])]
    for n, K in patterns.items():
        R = max((r for M in sizes if len(M[0]) >= 12 and (r := lay(K, M, H, W))), key=lambda r: r['told'], default=None)
        if R: out.append((n, R['told'], R))
    out.sort(key=lambda o: -o[1])
    for i, (n, v, R) in enumerate(out):                          # each pattern also gets the grids of the others with a repeat as large, so that none leads only because it happened to be placed better
        for _, _, Q in out[:3]:
            if Q is not R and Q['chart']['face'].shape == R['chart']['face'].shape and v > out[0][1] - 3 * CLEAR and (new := onto(R['chart'], Q, H, W)) and new['told'] > out[i][1]: out[i] = n, new['told'], new
    out.sort(key=lambda o: -o[1])
    for n, v, R in out[:1]:
        R['cross'] = crossings(R); R['slip'] = slipped(R); R['lead'] = lead(spread(R, H, W)); told_by = [q for q in ([x['nats'] > 0 for x in R['cross']], [x['worked'] > 0 for x in R['slip']], [x['yarn'] > 0 for x in R['slip']]) if q]
        bare = max((r['told'] for M in sizes if len(M[0]) >= 12 for p in PLAIN if (r := lay(chart(p), M, H, W))), default=0.) if R['chart']['slip'].any() else -np.inf          # nothing slipped at all: that must explain the photo clearly less well
        R['named'] = bool(v >= TOLD and (len(out) < 2 or v - out[1][1] >= CLEAR)); T = R['table']['log'][:NA]; R['fit'] = R['share'] / float((np.exp(T) * T).mean()); R['sure'] = bool(v >= max(TOLD, bare + CLEAR) and R['fit'] >= FIT and np.mean([g > .1 for *_, g in R['patches']]) >= COVER and R['lead'] >= CLEAR and all(np.mean(q) > .6 for q in told_by) and len(told_by))          # a pattern that lies wrong has crossings and slipped stitches that say this and that
    return out

def which(net, im, patterns, p=None):
    """patterns: {name: rows as in chart()}. -> [(name, nats, lay()'s dict)], best first. For the first one also named: does it fit, and better than the next; sure: is there only one place it can lie; cross: from crossings()"""
    import legnet, lace
    Z = None if p else legnet.sizes(net, im); M = [tx.marks(net, im, z) for z in ([p] if p else legnet.span(*Z[::2]))]; H, W = im.shape[:2]; P = {n: chart(r) for n, r in patterns.items()}; G = lace.by_colour(im); O = among(M, H, W, P, G)
    R = next((r for *_, r in O if holed(r['chart'])[0].any()), None)
    if R and (~np.isnan(R['a'])).any() and len(G) < SEEN * H * W / RHO / R['P'] ** 2 * holed(R['chart'])[0].mean():          # paper round the swatch, or shadow, taken for the ground: the real holes are missed
        for k in (0, 2):
            h = lace.by_colour(im, kinds=3, which=k); Q = among(M, H, W, P, h) if len(h) > max(5, len(G)) else []
            if Q and Q[0][1] >= O[0][1] + CLEAR: O = Q
    return O

def mistakes(R):
    """Cables crossed the wrong way: the group that should pass in front lies behind. -> [dict of crossings()], None if the place isn't sure"""
    return sorted((x for x in R['cross'] if x['nats'] < -WRONG), key=lambda x: x['nats']) if R['sure'] else None

def gap(im, P, holes, n=400):
    """-> function: is there a dark gap at (x, y), as only DARK of the places in the fabric have one?"""
    import cv2
    L = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32), (0, 0), .08 * P); H, W = L.shape; r = .7 * P
    def dark(p): (x0, y0), (x1, y1) = np.maximum(np.asarray(p) - r, 0).astype(int), (np.asarray(p) + r).astype(int) + 1; q = L[y0:y1, x0:x1]; y, x = np.mgrid[y0:y0 + q.shape[0], x0:x0 + q.shape[1]]; return q[np.hypot(x - p[0], y - p[1]) < r].min()
    g = np.random.default_rng(0).random((4 * n, 2)) * [W - 2 * P, H - 2 * P] + P; g = g[np.hypot(*(g[:, None] - holes[None]).transpose(2, 0, 1)).min(1) > 1.5 * P][:n]
    if len(g) < 20: return lambda p: True
    lim = np.quantile([dark(p) for p in g], DARK); return lambda p: bool(dark(p) <= lim)

def spread(R, H, W):
    """R laid as one sheet. With yarn overs also hole by hole, see sheet.threaded(). The one with the fewest yarn overs left without a hole and holes without a yarn over is right, unless the marks speak much against it"""
    import sheet
    S = sheet.cloth(R, H, W); T = R['table']
    if not T.get('open') or np.isnan(R['a']).sum() < 5: return S
    dx, dy, _ = R.get('hang', (0., 0., 0.)); A, C = S['sheet_at']; Q = [S] + [sheet.cloth(R, H, W, q) for q in A.threaded(C, [(x + dx, y + dy / T['rho']) for x, y in T['open']])]; top = max(q['sheet'] for q in Q)
    return min(Q, key=lambda X: (len(eyelets(X, H, W, True) or []) + (top - X['sheet']) / AGAINST, -X['sheet']))

def eyelets(R, H, W, any_place=False, im=None):
    """Yarn overs without a hole and holes without a yarn over. Judged only where the pattern surely lies (any_place: also where not) and the holes round about are in their places: loops shift, so a hole may lie up to a stitch off. A hole that isn't there may also just be closed up. -> [dict(what 'missing', 'extra', or with the photo im 'closed': as missing, but there is a gap as dark as few in the fabric, so it may be drawn shut or lie in shadow, at (x, y), row (0 for extra), off: stitches to the nearest partner)], None if the place isn't sure"""
    from scipy.optimize import linear_sum_assignment
    hole = np.isnan(R['a'])
    if not hole.any() or not R['table'].get('open') or not (R.get('sure') or any_place): return None
    T, P, h = R['table'], R['P'], R['c'][hole]; dx, dy, _ = R.get('hang', (0., 0., 0.)); uv = _each(T, _marks(R), R['c'], R['a'])[0] / [T['wide'], T['high']]; lo, hi = np.floor(uv.min(0)).astype(int) - 1, np.ceil(uv.max(0)).astype(int) + 1; rows = np.argwhere(holed(R['chart'])[0])[:, 0]
    Q = [(x + dx + i * T['wide'], y + dy / T['rho'] + j * T['high'], r) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1) for (x, y), r in zip(T['open'], rows)]; at = where(R)(np.array(Q)[:, :2])[0]; row = np.array([q[2] for q in Q]) + 1
    k = ((at * [1, -1] > EDGE * P) & (at * [1, -1] < np.array([W, H]) - EDGE * P)).all(1); at, row = at[k], row[k]
    if len(at) < 5: return []
    D = np.hypot(*(at[:, None] - h[None]).transpose(2, 0, 1)) / P; i, j = linear_sum_assignment(np.minimum(D, OFF) ** 2); near = D.min(1); near[i] = np.maximum(near[i], np.where(D[i, j] < OFF, D[i, j], OFF + 1e-3)); far = lambda p: np.argsort(np.hypot(*(at - p).T)); good = lambda i: (near[i] < .8).sum() >= 3 and (np.hypot(*(at[i] - at[i].mean(0)).T) < 6 * P).all()          # of the four nearest yarn overs three have their holes: one shut hole doesn't hide the next
    move = np.zeros_like(at); move[i] = h[j] - at[i]; there = at + np.array([np.mean([move[q] for q in far(p)[1:5] if near[q] < .8] or [[0., 0.]], 0) for p in at])          # where its hole should be: as the holes round about lie
    shut = gap(im, P, h * [1, -1]) if im is not None else lambda p: False
    out = [dict(what='closed' if shut(there[i] * [1, -1]) else 'missing', at=there[i] * [1, -1], row=int(row[i]), off=float(near[i])) for i in np.flatnonzero(near > OFF) if good(far(at[i])[1:5])]
    many = False
    if im is not None:                                           # where many yarn overs are drawn shut, as beside a cable that pulls, or many gaps are none, one more says nothing
        if (near > OFF).sum() - 1 > SHUT * len(near): out = [dict(x, what='closed') for x in out]
        p = h * [1, -1]; own = ((p > 1.5 * P) & (p < np.array([W, H]) - 1.5 * P)).all(1); stray = D.min(0)[own] > OFF; many = stray.sum() - 1 > LOOSE * len(stray)
    inside = lambda p: len(set(np.sign((at - p)[far(p)[:6]]).astype(int).ravel().tolist()) - {0}) == 2 and all(np.ptp(np.sign((at - p)[far(p)[:6], n])) > 0 for n in (0, 1))
    return out + [dict(what='extra', at=h[j] * [1, -1], row=0, off=float(D[:, j].min())) for j in np.flatnonzero(D.min(0) > 1.5) if not many and good(far(h[j])[:4]) and inside(h[j])]

def ropes(S):
    """Is every cable of the pattern there? How well the marks about each fit, 1 as the build itself would. Cables that touch count as one. -> [(first column, last column, fit)]"""
    K, T = S['chart'], S['table']; a = K['face'].shape[1]; C = np.flatnonzero(K['arm'].any(0)); groups = np.split(C, np.flatnonzero(np.diff(C) > 1) + 1) if len(C) else []; X, wide, _ = layout(K, *S['build'][:2]); L = T['log'][:NA]; _, ny, nx = L.shape
    rows = np.arange(ny) * len(X) // ny; near = np.abs(((np.arange(nx) + .5) * wide / nx - X[rows][:, :, None] + wide / 2) % wide - wide / 2).argmin(1); uv, at = _each(T, _marks(S), S['c'], S['a']); on = ~np.isnan(S['a']); v = at(); mine = near[(uv[:, 1] % T['high'] / T['high'] * ny).astype(int) % ny, (uv[:, 0] % wide / wide * nx).astype(int) % nx]; out = []
    for g in groups:
        k, q = on & np.isin(mine, g), np.isin(near, g); p = np.exp(L[:, q]); out.append((int(g[0]), int(g[-1]), float((v * S['w'])[k].sum() / max(S['w'][k].sum(), 1e-9) / ((p * L[:, q]).sum() / p.sum()))))
    return out

def faults(R, H, W, im=None):
    """All mistakes that are looked for, R from among(), laid as one sheet first (sheet.cloth). -> (R on the sheet, [dict(at (x, y), row, name, nats)] clearest first); None in place of the list if the place isn't sure"""
    S = spread(R, H, W)
    if not R['sure'] or any(f < THERE for *_, f in ropes(S)): S['sure'] = False; return S, None          # one cable that lies well can carry another that isn't there
    X = crossings(S); each = [[x for x in X if x['n'] == n] for n in range(len(S['chart']['crossed']))]; other = [q for q in each if len(q) >= 3 and sum(x['nats'] for x in q) < -FORGOTTEN and np.mean([x['nats'] < 0 for x in q]) > .7]          # small crossings are worth 2 to 6 nats each: one alone can't be told, the same one wrong in every repeat can
    out = [dict(at=x['at'], row=x['row'], first=x['first'], name='crossed the wrong way', nats=-x['nats']) for x in X if x['nats'] < -MISPLACED or any(x is y and x['nats'] < 0 for q in other for y in q)]; taken = [x['at'] for x in out]
    for x in misplaced(S):
        w = min(x['nats'], key=x['nats'].get); v = -x['nats'][w]
        if v > (FORGOTTEN if w == 'forgotten' else MISPLACED) and all(np.hypot(*(x['at'] - t)) > R['P'] for t in taken): out.append(dict(at=x['at'], row=x['row'], first=x['first'], name={'forgotten': 'not crossed here', 'early': 'crossed two rows too early', 'late': 'crossed two rows too late'}[w], nats=v))
    for x in slipped(S):
        w = min(('worked', 'yarn'), key=x.get)
        if x[w] < -WRONG: out.append(dict(at=x['at'], row=x['row'], column=x['column'], name='worked instead of slipped' if w == 'worked' else 'the yarn passes on the other side', nats=-x[w]))
    out.sort(key=lambda x: -x['nats']); return S, out + [dict(at=x['at'], row=x['row'], name='no hole at a yarn over' if x['what'] == 'missing' else 'a hole without a yarn over', nats=0.) for x in eyelets(dict(S, sure=True), H, W, im=im) or [] if x['what'] != 'closed']

def doubtful(S, named=()):
    """Crossings that look the wrong way round rather than as written, without being sure, for a sheet from faults(): places to look at, not mistakes. named: the mistakes found, left out"""
    return sorted((x for x in crossings(S) if x['nats'] < -LOOK and all(np.hypot(*(x['at'] - d['at'])) > S['P'] for d in named)), key=lambda x: x['nats'])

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
    y = X[:, 1] - N[T, 1]; r = np.clip((y + .1) / .22, 0, 1); r = r * r * (3 - 2 * r); side = X[:, 0] - N[T, 0] - r * (N[kid[T], 0] - N[T, 0]); q = np.clip(y / RHO, -1, 1); go = np.where(q > 0, M[kid[T]] - M[T], M[T] - M[low[T]]); t = -ROLL * np.arctan2(go, RHO); D = np.c_[M[T] + q * go + side * np.cos(t), (X[:, 1] + side * np.sin(t)) / RHO - .5, X[:, 2] + h[T]] - X; tall = np.tile(rows_high(K, sink), max(l[1] for l in L) // b + 3); up = np.r_[0, np.cumsum(tall)] / tall[:b].mean(); D[:, 1] += np.interp(X[:, 1] / RHO, np.arange(len(up)), up) - X[:, 1] / RHO; at = np.arange(len(X)); own = S >= 0; return X + np.stack([np.interp(at, at[own], D[own, k]) for k in range(3)], 1)          # the strands between go with the loops at both ends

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

if __name__ == '__main__':                                       # python3 cables.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."      one repeat, right side row first; knits, purls, sl1, sl1 wyif, c4f, 2/1 rpc, yo, k2tog, ssk ...; 'round: round 1 / round 2 ...' for a piece worked in the round
    import sys, cv2, eval_legs, fixes
    im = cv2.imread(sys.argv[2]); t = sys.argv[4]; rows = [r.strip() for r in t.removeprefix('round:').split('/')]; rows = st.flat(rows) if t.startswith('round:') else rows; O = which(eval_legs.load(sys.argv[1]), im, {'yours': rows})
    if not O: sys.exit("can't tell: too few stitches found")
    R, D = faults(O[0][2], *im.shape[:2], im); R['cross'], R['slip'] = crossings(R), []; print('laid;', 'sure' if R['sure'] else 'not sure: it fits badly, or it could lie elsewhere as well')
    for q in ropes(R):
        if q[2] < THERE: print(f'the cable in columns {q[0] + 1} to {q[1] + 1} of the repeat, from the left, is not seen')
    if R['cross']: print(len(R['cross']), 'crossings,', sum(x['nats'] > WRONG for x in R['cross']), 'surely as written,', sum(abs(x['nats']) <= WRONG for x in R['cross']), 'too close to call which group is in front')
    v = draw(im, R, rows); z = v.shape[0] / im.shape[0]
    for x in D or []: print(x['at'].round().astype(int).tolist(), f"row {x['row']}:", x['name'], f"({x['nats']:.0f} nats)" if x['nats'] else '', '\n   mend:', fixes.fix(x, R['chart'])); cv2.circle(v, tuple((x['at'] * z).astype(int).tolist()), int(.9 * R['P'] * z), (0, 0, 255), 3, cv2.LINE_AA)
    for x in doubtful(R, D or []): print(x['at'].round().astype(int).tolist(), f"row {x['row']}: worth a look, it leans towards the wrong crossing ({-x['nats']:.0f} nats)")
    print("mistakes: can't tell" if D is None else f'{len(D)} mistakes')
    cv2.imwrite(sys.argv[3], v)
