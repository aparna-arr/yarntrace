"""Finds ribbing that is out of step from some row on: knit and purl swapped, usually because a row was begun with the wrong stitch.

A loop is pulled through the loop below it, so a column of stitches can't move sideways at a row. Where the knit columns above a row stand over the gaps between those below, the columns go on and what changed is
knit and purl. That also shows purl columns that are sunk out of sight. One grid can't follow this: it slides over. So short bands of rows are fitted each for itself, and compared."""
import numpy as np
import texture as tx, build3d as b3

HIGH, WIDE, STEP = 3., 7., .75                                   # a band: rows of stitches of the photo it takes in, in stitch sizes; bands start STEP apart
TURNS, WIDTHS = np.radians(np.arange(-24, 25, 6)), (.8, .95, 1.12)
OFF, LEAST, PROOF = .25, 18., 50.                                # offset in repeats (.3 in the middle of the photo's width: only half a repeat is looked for, k2, p2 one stitch over is not); nats for each of the two bands; nats by which bands clear of the row beat those across it, all windows together. The known cuff got 66; of 117 photos without a step the next got 44 (garter)

def knits(G, D, y):
    """Where the middle of a group of knit columns is at height y, how wide a repeat is, how many knit columns."""
    k = int((D[:, 1:] == [0, 1]).all(1).sum()); b = G[0] + tx.ruler(D)[0](np.array([k / 2.]))[0] * G[1]; return (b + (y - b[1]) / G[2][1] * G[2])[0], len(D) * G[1][0], k

def bands(c, a, w, p, H, x0, x1):
    """Ribbing fitted to bands of rows between x0 and x1. -> [(top, (nats, grid, columns), centre)]"""
    out = []
    for y in np.arange(0, H - HIGH * p * .9, STEP * p):
        lo, hi = np.array([x0, -min(H, y + HIGH * p)]), np.array([x1, -y]); I = ((c >= lo) & (c < hi)).all(1); q = tx.ribs(c[I], a[I], w[I], p, lo, hi, turns=TURNS, wide=WIDTHS) if I.sum() >= 20 else []
        if q: out.append((y, q[0], (lo + hi) / 2))
    return out

def pairs(B, p):
    """Two bands, one above the other, that both show ribbing with the same repeat -> [(height between them, nats of the poorer, nats of the poorest band across that height, offset in repeats, upper, lower)]"""
    out = []
    for y1, (s1, G1, D1), m1 in B:
        for y2, (s2, G2, D2), m2 in B:
            if not HIGH - .01 <= (y2 - y1) / p <= HIGH + 1.6 or min(s1, s2) < LEAST: continue
            y = (y1 + HIGH * p + y2) / 2; (x1, T1, k1), (x2, T2, k2) = knits(G1, D1, -y), knits(G2, D2, -y)
            if k1 == k2 and abs(np.log(T1 / T2)) < .2: out.append((y, min(s1, s2), max(min([q[0] for y3, q, _ in B if y1 < y3 < y2], default=1e9), 0), ((x1 - x2) / (T1 + T2) * 2 + .5) % 1 - .5, (s1, m1, G1, D1), (s2, m2, G2, D2), k1))
    return out

def height(V, c, a, w, p):
    """At which height the marks go over from the ribbing below to that above, all windows together. V: [(upper, lower)]"""
    T = []
    for q in V:
        I = np.abs(c[:, 0] - q[0][1][0]) < WIDE * p / 2; e = []
        for _, _, G, D in q: k, L = tx.look(G, c[I], a[I], D); purl = (D[:, 1:] != [0, 1]).any(1) | (np.arange(len(D)) >= (D[:, 1:] == [0, 1]).all(1).sum()); e.append(np.where(purl[k[:, 0] % len(D)], L[1], L[0]))
        T.append((-c[I, 1], w[I] * (e[0] - e[1]), -q[0][1][1], -q[1][1][1]))
    Y = np.arange(max(t[2] for t in T), min(t[3] for t in T), p / 12); return float(Y[np.argmax([sum(d[y < h].sum() for y, d, *_ in T) for h in Y])]) if len(Y) else None          # above the height the upper one counts, below it the lower

def find(c, a, w, p, H, W):
    """-> dict(y: height of the step, proof: nats, windows: how many of how many agree, off, up, low) or None"""
    if len(c) < 40 or H < 2 * HIGH * p * .9 or W < 5 * p: return None
    wide = min(W, WIDE * p); n = min(6, max(1, int(np.ceil((W - wide) / wide * 2)) + 1)); C = []; best = None; need = max(2, n / 2)
    for i, x in enumerate(np.linspace(0, W - wide, n)):
        C += [(i, *q) for q in pairs(bands(c, a, w, p, H, x, x + wide), p)]
        if len({q[0] for q in C if abs(q[4]) > OFF - .2}) + n - 1 - i < need: return None          # too few strips left to agree
    for q in C:
        if abs(q[4]) < OFF: continue
        V = {}
        for d in C:                                              # the step runs along a row, right across, and is the same all the way
            if abs(d[1] - q[1]) <= .8 * p and d[7] == q[7] and abs((d[4] - q[4] + .5) % 1 - .5) < .2 and (d[0] not in V or d[2] - d[3] > V[d[0]][2] - V[d[0]][3]): V[d[0]] = d
        proof = sum(d[2] - d[3] for d in V.values())
        if best is None or proof > best['proof']: best = dict(y=float(np.median([d[1] for d in V.values()])), proof=proof, windows=(len(V), n), off=(float(np.median([(d[4] - q[4] + .5) % 1 - .5 for d in V.values()])) + q[4] + .5) % 1 - .5, up=[d[5] for d in V.values()], low=[d[6] for d in V.values()], both=[(d[5], d[6]) for d in V.values()])
    if not (best and best['proof'] > PROOF and abs(best['off']) > .3 and best['windows'][0] >= need): return None
    y = height(best['both'], c, a, w, p); return dict(best, y=best['y'] if y is None else y)

def read(c, a, w, p, H, W):
    """The ribbing on both sides of a step as one string, or None if there is no step. As texture.read, with step: dict(row: first row out of step, y: height in the photo)"""
    S = find(c, a, w, p, H, W)
    if S is None: return None
    D = max(S['up'] + S['low'], key=lambda s: s[0])[3]; m = len(D); k = int((D[:, 1:] == [0, 1]).all(1).sum()); there, back = tx.ruler(D); slope = max(S['low'], key=lambda s: s[0])[2][1]; slope = slope[1] / slope[0]          # the same yarn on both sides, so the same columns
    line = lambda x: -S['y'] + slope * (x - W / 2); told = lambda R: float(np.mean([x for *_, x in R['patches']]) * R['w'].sum()); below = c[:, 1] < line(c[:, 0]); T = []
    for s, o, G, d in S['low']:                                  # carried on from each of the bands: from a poor one the columns can slip
        if len(d) != m: x = knits(G, d, o[1])[0]; G = np.stack([o, G[1] * len(d) / m, G[2]]); G[0, 0] += x - knits(G, D, o[1])[0]
        R = tx.cover(c[below], a[below], w[below], H, W, (s, o, G, D)); T += [(R, G)] if R else []
    if not T: return None
    L, GL = max(T, key=lambda t: told(t[0])); EL, pl = tx.stitches(L)
    if len(EL) < 6: return None
    def number(x):                                               # the column (as it looks) and row of a place in the photo
        u = (x - GL[0]) @ np.linalg.inv(GL[1:])
        for _ in range(12): u = u + np.clip((x - pl([back(u[:1])[0], u[1]])[0][0]) @ np.linalg.inv(GL[1:]), -1, 1) * .7
        return u
    spots = [number(np.array([x, line(x)])) for x in np.linspace(0, W, 7)[1:-1]]; J = int(np.round(np.median([u[1] for u in spots]))); knit = there(np.array([k / 2.]))[0]; over = float(D[:k, 0].sum() + D[k:, 0].sum() / 2) - (m if S['off'] < 0 else 0); di = int(np.floor(back(np.array([knit]))[0]) - np.floor(back(np.array([over]))[0]))          # over: the knit columns above stand on the purl ones below
    if di % m == 0: return None
    # each repeat above stands on the one below: the columns go straight on through the step
    tall = np.median([s[2][2] for s in S['up']], axis=0); I = ~below; best = None; at = sorted({int(np.floor(u[0] / m)) for u in spots}); up = max(s[0] for s in S['up'])
    for phase in (-.5, -.25, 0., .25):
        seeds = []
        for q in at:
            x, y = (pl([[back(np.array([over + (q + e) * m]))[0], J]])[0][0] for e in (0, 1)); v = []; o = x + tall * 2
            K, size = tx.patch(c[I], o, 3 * L['P'], H, W)
            for lean in np.arange(-.5, .51, .125):              # the columns may lean another way above the step, but they start from the same places
                G = np.stack([x, (y - x) / m, tall + [lean * tall[1], 0]]); G[0] -= (knit + q * m) * G[1] + (J + phase) * G[2]; v.append((tx.score(G, c[I][K], a[I][K], w[I][K], size, None, D), -abs(lean), o, G))
            v = max(v, key=lambda v: v[:2]); seeds.append((v[0] / max(w[I][K].sum(), 1), *v[2:]))
        seeds.sort(key=lambda s: -s[0]); seeds = [s[1:] for s in seeds]
        R = tx.cover(c[I], a[I], w[I], H, W, (up, *seeds[0], D), seeds[1:])
        if R and (best is None or told(R) > told(best)): best = R
    if best is None: return None
    U = best; EU, pu = tx.stitches(U); face = np.arange(m) >= k
    if len(EU) < 6: return None
    i = np.arange(min(q[0] for q in EL), max(q[0] for q in EL) + 1) + .5; x, y = pl(np.c_[i, 0 * i + J])[0], pu(np.c_[i + di, 0 * i + J])[0]; ok = (x[:, 0] > 0) & (x[:, 0] < W); apart = np.abs((x - y) @ GL[1]) / np.hypot(*GL[1]) / L['P']; loose = {int(np.floor(q)) for q, d in zip(i, apart) if d > .6}; gap = float((apart[ok] > .6).mean()) if ok.any() else 1.          # loose: columns whose two halves don't meet
    def place(ij):
        ij = np.atleast_2d(np.asarray(ij, float)); (x, f), (y, g) = pl(ij), pu(ij + [di, 0]); t = np.clip(ij[:, 1] - J + .5, 0, 1); return x * (1 - t)[:, None] + y * t[:, None], np.where(t < .5, f, g)
    K = np.array([q for q in EL if q[1] < J] + [(i - di, j) for i, j in EU if j >= J]); lo, hi = K.min(0), K.max(0)
    if not lo[1] < J <= hi[1]: return None
    F = np.array([[int(face[(i + (di if j >= J else 0)) % m]) for i in range(lo[0], hi[0] + 1)] for j in range(lo[1], hi[1] + 1)]); f = tx.piece(F); X, T, St = b3.string(f); N = b3.layout(f); i = X[:, 0] - N[:, 0].min() + .5 + lo[0]; r = X[:, 1] / b3.RHO + lo[1]; xy, far = place(np.c_[i, r]); hid = np.where(r < J, tx.behind(D, i), tx.behind(D, i + di))
    total = told(L) + told(U); rho = float(np.median([np.hypot(*g[2]) / np.hypot(*g[1]) for R in (L, U) for _, g, _ in R['patches']])) / D[:, 0].max()
    rep = (0., m, 1, {(q, 0): (1. if face[q] else -1., False) for q in range(m)}); most = int((D[:, 2] - D[:, 1]).sum() - k + tx.HIDE); by = 'one stitch' if k == 1 and m == 2 else 'half a repeat'
    return dict(name=tx.name(rep, rho, D) + f", out of step by {by} from about row {J - lo[1] + 1} of the photo up", step=dict(row=J - lo[1], y=S['y'], proof=S['proof'], windows=S['windows'], off=S['off'], gap=gap), sure=True, share=total / w.sum(), told=total, nats=min(max(s[0] for s in S[k]) for k in ('up', 'low')), ahead=S['proof'], lead=S['proof'], score=S['proof'], turn=False, down=None, repeat=rep, rho=rho, other=[], P=L['P'], unit=L['P'], widths=D, faces=F, start=lo, E={**{q: e for q, e in EL.items() if q[1] < J}, **{(i - di, j): e for (i, j), e in EU.items() if j >= J}}, place=place, odd=[], X=np.c_[xy * [1, -1], (X[:, 2] - hid) * L['P']], T=T, S=St, f=f, inside=(far < 1.1 * L['P']) & ~((r > J - .5) & np.isin(np.floor(i).astype(int), list(loose))))
