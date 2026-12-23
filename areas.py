"""Plain knitting, purl fabric, garter and seed stitch next to each other, on any side, as one string.

Fabric is one net: a column goes straight on from one texture into the next, because each loop comes through the one below it, and so does a row, because it is one run of yarn. What changes is the height of the rows
(garter and seed pull together) and which stitches are purled. So small windows are asked which texture they show, neighbours that agree make an area, and one net of stitches is carried over all areas from the clearest place.
What each texture looks like to the network is not taken from the built model, which shows garter and seed too open, but measured on one real swatch each (learn(), textures.npz)."""
import os
import numpy as np
import texture as tx

NAMES = ['knit', 'purl', 'garter', 'seed']; ROWS = {'knit': 1, 'purl': 1, 'garter': 2, 'seed': 2}          # rows to a repeat; in seed stitch every other column is a row further on
HIGH = {'knit': .65, 'purl': .66, 'garter': .5, 'seed': .5}        # height of a row, in stitch widths
HALF, STEP = 1.6, .95                                              # windows: half their side, how far apart, in stitch widths
FLAT = .25                                                         # marks that belong to nothing, as a share
NEXT, LEAST = .8, 12.                                              # nats a window has to gain to be unlike its neighbour; nats an area must be ahead of being anything else
EDGE, SMALL, TEXTURE = 2., 9, 60.                                               # stitchwise: nats a seam costs for each stitch along it; an area has at least this many stitches; nats a texture has to add

def tables(): z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'textures.npz')); return {n: z[n].astype(float) for n in NAMES}          # (direction, height, across): log of marks there over marks strewn at random

def at(D, name, k, f, ang, shift=0):
    """Nats of marks with direction bin ang at place f in stitch k."""
    r = ROWS[name]; row = 0 if r == 1 else (k[..., 1] + shift + (k[..., 0] if name == 'seed' else 0)) % 2; T = D[name]
    return T[ang, np.minimum(((row + f[..., 1]) * tx.NY).astype(int), r * tx.NY - 1), np.minimum((f[..., 0] * tx.NX).astype(int), tx.NX - 1)]

def bins(a, lean): return np.minimum(((a - lean) % np.pi / np.pi * tx.NA).astype(int), tx.NA - 1)

def fit(D, name, c, a, w, m, P, lean, turns=np.radians([-14, -7, 0, 7, 14]), wides=(.92, 1., 1.08), highs=(.85, .93, 1., 1.08, 1.18)):
    """One small window as one texture. -> (nats over marks strewn at random, grid as in texture.score)"""
    r = ROWS[name]; F = np.stack(np.meshgrid(np.arange(6 * (2 if name == 'seed' else 1)) / 6, np.arange(6 * r) / 6, indexing='ij'), -1).reshape(-1, 2); best = None
    for t in turns:
        u = np.array([np.cos(lean + t), np.sin(lean + t)]); v = np.array([-u[1], u[0]]); b = bins(a, lean + t); d = np.c_[(c - m) @ u, (c - m) @ v]
        for x in wides:
            for y in highs:
                x_, y_ = x * P, y * HIGH[name] * P; q = d / [x_, y_] + F[:, None]; k = np.floor(q).astype(int); s = (w * at(D, name, k, q - k, b[None])).sum(1) - (t / np.radians(12)) ** 2 / 2; z = int(s.argmax())
                if best is None or s[z] > best[0]: best = float(s[z]), np.stack([m - F[z] @ np.stack([u * x_, v * y_]), u * x_, v * y_])
    return best

def survey(D, c, a, w, H, W, P, lean):
    """-> middles (rows, columns, 2), nats for each texture (rows, columns, textures), grids. Windows with few marks in them stay 0."""
    r = HALF * P; X, Y = (np.linspace(.7 * r, n - .7 * r, max(2, int(np.ceil((n - 1.4 * r) / STEP / P)) + 1)) for n in (W, H)); dense = np.median([w[(np.abs(c - [x, -y]) < r).all(1)].sum() for x in X for y in Y])
    def one(m):
        I = (np.abs(c - m) < r).all(1); return [fit(D, n, c[I], a[I], w[I], m, P, lean) for n in NAMES] if I.sum() >= 8 and w[I].sum() > .4 * dense else None
    M = np.array([[x, -y] for y in Y for x in X]); Q = tx.several(one, list(M)); return M.reshape(len(Y), len(X), 2), np.array([[q[0] for q in f] if f else [0.] * 4 for f in Q]).reshape(len(Y), len(X), 4), Q

def areas(S):
    """Which texture each window shows, if neighbours tend to show the same. S: nats (rows, columns, textures); windows overlap, so each counts for the share of the photo it stands for. -> labels, -1 where there is nothing"""
    from scipy.ndimage import label
    U = S * (STEP / 2 / HALF) ** 2 * 4; none = S.max(2) <= 0; L = np.where(none, -1, S.argmax(2)); E = np.eye(4)      # marks are not independent of each other, but a window sees its neighbours' marks too: 4 is between
    def around(L): Z = np.zeros((*L.shape, 4)); O = np.pad(np.where((L < 0)[..., None], 0, E[L]), ((1, 1), (1, 1), (0, 0))); return O[2:, 1:-1] + O[:-2, 1:-1] + O[1:-1, 2:] + O[1:-1, :-2] + .5 * (O[2:, 2:] + O[2:, :-2] + O[:-2, 2:] + O[:-2, :-2])
    for _ in range(30):
        N = np.where(none, -1, (U + NEXT * around(L)).argmax(2))
        if (N == L).all(): break
        L = N
    while True:                                                  # areas that say too little go to a neighbour, the weakest first
        best = None
        for t in range(4):
            R, n = label(L == t)
            for i in range(1, n + 1):
                I = R == i; s = U[I].sum(0); ring = np.zeros_like(I); ring[1:] |= I[:-1]; ring[:-1] |= I[1:]; ring[:, 1:] |= I[:, :-1]; ring[:, :-1] |= I[:, 1:]; o = set(L[ring & ~I]) - {-1, t}
                if o: g = float(s[t] - max(s[list(o)])); best = min(best, (g, t, i, max(o, key=lambda q: s[q])), key=lambda q: q[0]) if best else (g, t, i, max(o, key=lambda q: s[q]))
        if best is None or best[0] >= LEAST: return L
        L[label(L == best[1])[0] == best[2]] = best[3]

def explain(D, G, c, a, w, lab):
    """Nats of a patch on one grid, each mark by the texture (lab) it lies in. Which rows of garter are the purled ones is left open."""
    B = np.linalg.det(G[1:])
    if B <= 1: return -1e9
    uv = (c - G[0]) @ np.linalg.inv(G[1:]); k = np.floor(uv).astype(int); f = uv - k; b = bins(a, np.arctan2(G[1, 1], G[1, 0])); s = 0.
    for t in np.unique(lab):
        if t >= 0: I = lab == t; s += max((w[I] * at(D, NAMES[t], k[I], f[I], b[I], h)).sum() for h in range(ROWS[NAMES[t]]))
    return float(s)

def settle(D, G, c, a, w, lab, P, high, keep=None, start=.06, stop=.015):
    """Small moves of the grid that explain the marks better. high: how high its rows should be."""
    G0 = G.copy(); mid = (c.mean(0) - G[0]) @ np.linalg.inv(G[1:])
    def value(H): u, v = H[1:]; wide = np.hypot(*u); far = 0. if keep is None else keep * (((H[:2] - G0[:2]) / P) ** 2 * [[1], [30]]).sum(); return explain(D, H, c, a, w, lab) - (np.log(np.linalg.det(H[1:]) / wide / high) / .15) ** 2 / 2 - (np.log(wide / P) / .1) ** 2 / 2 - (u @ v / wide / np.hypot(*v) / .15) ** 2 / 2 - far
    best = value(G); s = start
    while s > stop:
        moved = False
        for r, q in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)):
            for d in (-s, s):
                H = G.copy(); e = d * P * (1 if r == 0 else .4); H[r, q] += e
                if r: H[0, q] -= e * mid[r - 1]
                z = value(H)
                if z > best: best, G, moved = z, H, True
        if not moved: s /= 2
    return best, G

STATES = [('knit', 0), ('purl', 0), ('garter', 0), ('garter', 1), ('seed', 0), ('seed', 1)]          # and which of garter's rows, or of seed's stitches, are the purled ones

def places(R):
    """Each mark by the grid of the nearest patch. -> stitch, place in it, direction bin, and the patches' grids. Patches number the stitches alike, because each was carried over from its neighbour."""
    from scipy.spatial import cKDTree
    c, a = R['c'], R['a']; i = cKDTree(np.array([m for m, *_ in R['patches']])).query(c)[1]; G = np.array([g for _, g, _ in R['patches']])[i]; uv = np.einsum('ni,nij->nj', c - G[:, 0], np.linalg.inv(G[:, 1:])); k = np.floor(uv).astype(int)
    return k, uv - k, np.minimum(((a - np.arctan2(G[:, 1, 1], G[:, 1, 0])) % np.pi / np.pi * tx.NA).astype(int), tx.NA - 1)

def faces(state, j, q): return {0: 0 * j, 1: 0 * j + 1, 2: (j + 1) % 2, 3: j % 2, 4: (j + q + 1) % 2, 5: (j + q) % 2}[state]

def stitchwise(D, R, lo, hi, one=None):
    """The texture of each stitch of the net: neighbours in a column or a row are alike unless the marks say more than EDGE nats a stitch along the seam. -> states (rows, columns) or -1, nats (rows, columns, states)"""
    from scipy.ndimage import label, uniform_filter
    k, f, b = places(R); I = ((k >= lo) & (k <= hi)).all(1); n = hi - lo + 1; Z = np.zeros((n[1], n[0], 6)); W = np.zeros((n[1], n[0])); at_ = k[I, 1] - lo[1], k[I, 0] - lo[0]; np.add.at(W, at_, R['w'][I])
    for s, (t, h) in enumerate(STATES): np.add.at(Z[..., s], at_, R['w'][I] * at(D, t, k[I], f[I], b[I], h))
    none = uniform_filter(W, 3) < .35 * np.median(W[W > 0]); Z[none] = 0
    def around(L):
        O = np.pad(np.where((L < 0)[..., None], 0, np.eye(6)[L]), ((1, 1), (1, 1), (0, 0))); return O[2:, 1:-1] + O[:-2, 1:-1] + O[1:-1, 2:] + O[1:-1, :-2]
    if one: s = max((s for s in range(6) if STATES[s][0] == one), key=lambda s: Z[..., s].sum()); return np.where(none, -1, s), Z
    J, Q = np.indices(W.shape); board = (J + Q) % 2; allowed = np.ones(6, bool)
    L = np.where(none, -1, np.stack([uniform_filter(Z[..., s], 5, mode='constant') for s in range(6)], -1).argmax(2))
    def rest(L):
        for _ in range(400):
            old = L.copy()
            for odd in (0, 1): N = np.where(allowed, Z + EDGE * around(L), -1e9).argmax(2); I = (board == odd) & ~none; L[I] = N[I]          # one colour of the chess board at a time, or neighbours swap for ever
            best = 0., 0, None
            for s in np.unique(L[L >= 0]):                       # a whole area taken by a neighbour, if that costs less than the seam, or if it is too small to say
                B, m = label(L == s)
                for i in range(1, m + 1):
                    I = B == i; e = around(np.where(I, -1, L))[I].sum(0); new = [q for q in range(6) if q != s and e[q] > 0 and allowed[q]]
                    if new: best = max(best, max((float((Z[I][:, q] - Z[I][:, s]).sum() + EDGE * e[q] + 1e6 * (I.sum() < SMALL)), q, I) for q in new), key=lambda x: x[0])
            if best[0] > 0: L[best[2]] = best[1]
            elif (L == old).all(): break
        return L
    L = rest(L)
    while True:                                                  # a texture more has to be worth it: most photos show two
        loss = {t: instead(Z, L, t, [q for q in range(6) if (L == q).any() and STATES[q][0] != t]) for t in {STATES[s][0] for s in np.unique(L[L >= 0])}}; t = min(loss, key=loss.get)
        if loss[t] >= TEXTURE or len(loss) < 2: return L, Z
        for s in range(6): allowed[s] &= STATES[s][0] != t
        L = rest(L)

def instead(Z, L, t, others):
    """Nats lost if each area of texture t were one of the others."""
    from scipy.ndimage import label
    n = 0.
    for s in range(6):
        if STATES[s][0] == t:
            B, m = label(L == s)
            for i in range(1, m + 1): z = Z[B == i].sum(0); n += z[s] - max(z[others], default=-1e9)
    return float(n)

def net(D, c, a, w, H, W, P, M, S, Q, L, lab=None):
    """One grid carried over all areas, from the window that says most. -> as texture.cover"""
    from scipy.spatial import cKDTree
    T = cKDTree(M.reshape(-1, 2)); lab = L.ravel()[T.query(c)[1]] if lab is None else lab; own = np.where(L >= 0, np.take_along_axis(S, np.maximum(L, 0)[..., None], 2)[..., 0], -1); o = int(own.argmax()); m = M.reshape(-1, 2)[o]; G = Q[o][L.ravel()[o]][1]; r, step = 2.2 * P, 1.2 * P; heights = np.array([HIGH[NAMES[t]] for t in np.maximum(L.ravel(), 0)]) * P
    unit = np.median([abs(np.linalg.det(Q[i][L.ravel()[i]][1][1:])) / np.hypot(*Q[i][L.ravel()[i]][1][1]) / heights[i] for i in np.flatnonzero(own.ravel() > .5 * own.max())])          # this knitter's rows next to the usual ones
    def high(x): d, i = T.query(x, k=4); return float(heights[i].mean() * unit)
    def here(x): I = (np.abs(c - x) < r).all(1); return I & (lab >= 0)
    I = here(m); s, G = settle(D, G, c[I], a[I], w[I], lab[I], P, high(m), start=.12); done = {(0, 0): (m, G, s / w[I].sum())}; todo = [(0, 0)]
    while todo:
        k = max(todo, key=lambda q: done[q][2]); todo.remove(k); n0, G, g = done[k]
        if g < .1: continue
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = k[0] + d[0], k[1] + d[1]; n = m + np.array(q) * step
            if q in done or not (0 <= n[0] <= W and 0 <= -n[1] <= H): continue
            I = here(n)
            if w[I].sum() < 8: continue
            B = G.copy(); mid = (n0 + n) / 2; u = (mid - G[0]) @ np.linalg.inv(G[1:]); B[2] *= high(n) / high(n0); B[0] = mid - u @ B[1:]; s, B = settle(D, B, c[I], a[I], w[I], lab[I], P, high(n), keep=12.); done[q] = n, B, s / w[I].sum(); todo.append(q)
    return dict(c=c, a=a, w=w, P=P, patches=list(done.values()), nats=float(own.max()), W=None)

def read(c, a, w, p, H, W, D=None, one=None):
    """-> as texture.read, with areas: [(texture, stitches, nats ahead of the next best, middle)], or None if there aren't two areas next to each other. one: the texture the whole photo is known to have"""
    from scipy.ndimage import label
    D = D or tables(); best = None
    for P in p * np.array([.85, 1.]):                            # the network's stitch size may be a little off
        for lean in np.radians([-20, 0, 20]):
            r = HALF * P; s = 0.
            for m in (np.array([x, -y]) for x in np.linspace(r, W - r, 4) for y in np.linspace(r, H - r, 4)): I = (np.abs(c - m) < r).all(1); s += max(fit(D, n, c[I], a[I], w[I], m, P, lean, highs=(.93, 1.08))[0] for n in NAMES) / max(w[I].sum(), 1) if I.sum() >= 8 else 0
            if best is None or s > best[0]: best = s, P, lean
    _, P, lean = best; M, S, Q = survey(D, c, a, w, H, W, P, lean); L = areas(S) if one is None else np.where(S.max(2) <= 0, -1, NAMES.index(one))
    if len(set(L[L >= 0])) < 2 and one is None or (L < 0).all(): return None
    R = net(D, c, a, w, H, W, P, M, S, Q, L)
    for again in (0, 1):                                         # which stitch is which texture is told better on the net than by windows, and the net is laid better once that is known
        E, place = tx.stitches(R); K = np.array(list(E)); lo, hi = K.min(0), K.max(0); X, Z = stitchwise(D, R, lo, hi, one)
        if again: break
        k = places(R)[0]; ok = ((k >= lo) & (k <= hi)).all(1); s = np.where(ok, X[np.clip(k[:, 1] - lo[1], 0, hi[1] - lo[1]), np.clip(k[:, 0] - lo[0], 0, hi[0] - lo[0])], -1); R = net(D, c, a, w, H, W, P, M, S, Q, L, np.array([0, 1, 2, 2, 3, 3, -1])[s])
    ij = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)), -1); x = place(ij.reshape(-1, 2) + .5)[0].reshape(ij.shape); F = np.zeros(X.shape, int); out = []; told = 0.
    for s in range(6):
        F = np.where(X == s, faces(s, ij[..., 1], ij[..., 0]), F); B, m = label(X == s)
        for i in range(1, m + 1): I = B == i; z = Z[I].sum(0); told += z[s]; out.append(dict(texture=STATES[s][0], stitches=int(I.sum()), ahead=float(z[s] - max(z[q] for q in range(6) if STATES[q][0] != STATES[s][0])), nats=float(z[s] - z[0]), middle=x[I].mean(0) * [1, -1]))
    if len(out) < 2 and one is None or not out: return None
    ahead = {t: min(instead(Z, X, t, [q for q in range(6) if STATES[q][0] == o]) for o in NAMES if o != t) for t in {o['texture'] for o in out}}; bumps = float(sum(o['nats'] for o in out if o['texture'] != 'knit')); R.update(ahead=ahead, bumps=bumps, faces=F, start=lo, E=E, place=place, areas=out, share=float(told / w.sum()), unit=P, widths=None, odd=[], down=None, states=X, nats_each=Z, name=' and '.join(sorted({o['texture'] for o in out})), sure=True); R.update(tx.string(R)); return R

def best(c, a, w, p, H, W, D=None):
    """The clearer of the two directions the marks may have: along the yarn, or along the strands of plied yarn."""
    D = D or tables(); return max((R for R in tx.several(lambda t: read(c, a - t, w, p, H, W, D), (0., tx.TWIST)) if R), key=lambda R: R['share'], default=None)

SURE, SHARE = 40., .4                                              # nats a texture must be ahead of any other for its name; nats a mark over the whole photo
WORDS = {'knit': 'plain knitting', 'purl': 'purl fabric', 'garter': 'garter stitch', 'seed': 'seed stitch'}

def told(R, home=lambda x: x):
    """bumps: nats by which all that isn't knit is ahead of being knit. R with its name in words, or None if it isn't clear enough. home: places in the picture that was read -> places in the photo. Which stitches are knit is told first; bumps whose pattern isn't clear are called that."""
    A = R['ahead']
    if R['share'] < SHARE or max(A.values()) < SURE or A.get('knit', SURE) < SURE: return None
    clear = [t for t in NAMES if A.get(t, 0) >= SURE]; vague = [t for t in A if t not in clear]
    if vague and (clear != ['knit'] or R['bumps'] < SURE): return None
    big = lambda t: max((o for o in R['areas'] if o['texture'] in t), key=lambda o: o['stitches']); spot = lambda t: '({:.0f}, {:.0f})'.format(*np.asarray(home(np.array([big(t)['middle']], float)))[0])
    if len(clear) == 1 and not vague: R['name'] = WORDS[clear[0]]; return R
    R['name'] = 'textures side by side: ' + ', '.join([f"{WORDS[t]} about {spot([t])}" for t in clear] + ([f"purl bumps, can't tell which pattern, about {spot(vague)}"] if vague else [])); return R

ALONE, LEAD, SIZES = .4, .15, (.85, 1., 1.15)                      # single: nats a mark of a texture, and how far ahead of the others, for its name; stitch sizes tried

def quarter(c, a, H, W, n):
    """The marks with the photo turned n quarters to the left, and the way back: places there -> places in the photo."""
    home = lambda x: x
    for _ in range(n % 4): c = np.c_[-c[:, 1], c[:, 0] - W]; a = (a + np.pi / 2) % np.pi; home = (lambda x, W=W, to=home: to(np.c_[W - np.asarray(x)[:, 1], np.asarray(x)[:, 0]])); H, W = W, H
    return c, a, H, W, home

def single(c, a, w, p, H, W, D=None):
    """How well each texture alone explains the photo, any way up. -> {(texture, quarters to the left): (nats a mark, stitch size, twist)}. Knit columns on their side look much like purl bumps and seed stitch on its side like knit columns, so the ways up have to be compared by tables that know both."""
    D = D or tables(); jobs = [(n, x * p, t) for n in range(4) for x in SIZES for t in (0., tx.TWIST)]
    def one(j):
        n, P, t = j; c2, a2, H2, W2, _ = quarter(c, a, H, W, n); r = 1.7 * P; S, k = np.zeros(4), 0.
        if min(H2, W2) < 2 * r: return None
        for m in (np.array([x, -y]) for x in np.linspace(r, W2 - r, 4) for y in np.linspace(r, H2 - r, 4)):
            I = (np.abs(c2 - m) < r).all(1)
            if I.sum() >= 8: S += [fit(D, x, c2[I], a2[I] - t, w[I], m, P, 0., highs=(.93, 1.08))[0] for x in NAMES]; k += w[I].sum()
        return S / max(k, 1)
    out = {}
    for (n, P, t), S in zip(jobs, tx.several(one, jobs)):
        for x, s in zip(NAMES, S if S is not None else []): out[x, n] = max(out.get((x, n), (-9., P, t)), (float(s), P, t))
    return out

def alone(c, a, w, p, H, W, D=None):
    """The whole photo as one texture of purl bumps, whichever way up. -> as read(), in the photo as it is, with about: quarter turns to the left in degrees; sure: is it clearly garter or seed stitch. None if it is knit columns or nothing clear"""
    D = D or tables(); V = single(c, a, w, p, H, W, D)
    if not V: return None
    top = {t: max((V[t, n][0], n) for n in range(4) if (t, n) in V) for t in NAMES}; t = max(top, key=lambda t: top[t][0]); s, n = top[t]; n -= 2 * (n > 1 and V.get((t, n - 2), (-9.,))[0] > s - LEAD); near = [o for o in NAMES if o != t and top[o][0] > s - LEAD]
    if t == 'knit' or 'knit' in near or s < ALONE: return None
    c2, a2, H2, W2, home = quarter(c, a, H, W, n); _, P, twist = V[t, n]; R = read(c2, a2 - twist, w, P, H2, W2, D, one=t)
    if R is None: return None
    R['sure'] = t != 'purl' and not near; R['name'] = {'garter': 'garter stitch', 'seed': 'seed stitch'}[t] if R['sure'] else "purl bumps all over, can't tell which pattern"          # purl: small knit columns seen from the side pass for it, and garter whose rows are drawn apart does too
    import turned
    R.update(about=[0, 90, 180, -90][n], share=s, lead=s - max(top[o][0] for o in NAMES if o != t), told=top); return turned.back(R, home) if n else R
