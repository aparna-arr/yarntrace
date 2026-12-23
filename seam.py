"""Ribbing with plain knitting above or below it, as at a hem or cuff, as one string.

Every column goes straight on through the seam, because each loop comes through the one below it. So the plain part counts the columns for the ribbing: a repeat of the ribbing is as wide as so many plain columns next to
the seam, and its knit columns stand on (or carry) plain ones. Short bands of rows are fitted both ways, as plain knitting and as ribbing; where there is a seam, one side of it is clearly plain and the other clearly ribbing."""
import numpy as np
import texture as tx, step, build3d as b3

HIGH, WIDE, STEP = 3., 7., .6                                     # bands: rows they take in, width, distance, in stitches
PLAIN, RIB, SURE = 20., 4., 20.                                   # nats, middle band of each side: plain over ribbing on the plain side, ribbing over plain on the other, ribbing over marks at random
AT = .28                                                          # how far, in columns, the knit columns of both sides may miss each other

better = lambda b: (b['ribs'][0][0] if b['ribs'] else 0.) - b['plain'][0]          # ribbing over plain

def bands(c, a, w, p, H, x0, x1):
    """-> [dict(y: top, plain: (nats, grid), ribs: [(nats, grid, columns)])], none if there is no ribbing at the top or bottom, or no plain knitting at the other end"""
    out = []; Y = np.arange(0, H - HIGH * p * .9, STEP * p); n = len(Y)
    if n < 6: return out
    for i in [0, 1, n - 2, n - 1, *range(2, n - 2)]:             # the ends first: they settle most photos
        if i == 2:
            e = [[better(b) for b in out if (b['y'] < H / 3) == up] for up in (True, False)]
            if not all(e) or not any(max(q) >= RIB and min(r) <= -PLAIN for q, r in (e, e[::-1])): return []
        y = Y[i]
        lo, hi = np.array([x0, -min(H, y + HIGH * p)]), np.array([x1, -y]); I = ((c >= lo) & (c < hi)).all(1)
        if I.sum() < 15: continue
        out.append(dict(y=y, m=(lo + hi) / 2, plain=tx.begin(c[I], a[I], w[I], p, float(np.prod(hi - lo)), turns=np.radians([-16, -8, 0, 8, 16]))[0], ribs=tx.ribs(c[I], a[I], w[I], p, lo, hi, turns=step.TURNS, wide=step.WIDTHS)))
    return sorted(out, key=lambda b: b['y'])

def split(B, p):
    """Where one strip of the photo goes over from plain to ribbing. -> dict(L: height, below: is the ribbing below, rib: (nats, grid, columns, middle), m: stitches of a repeat, k: knit ones, G: plain grid, proof) or None"""
    best = None
    for L in np.arange(B[0]['y'] + HIGH * p, B[-1]['y'] + .1, STEP * p / 2) if B else ():
        up, low = [b for b in B if b['y'] + HIGH * p <= L + .5 * p], [b for b in B if b['y'] >= L - .5 * p]
        if len(up) < 3 or len(low) < 3: continue
        for below, R, F in ((True, low, up), (False, up, low)):
            r, f = [better(b) for b in R], [-better(b) for b in F]
            if np.median(r) < RIB or np.median(f) < PLAIN or np.median([b['ribs'][0][0] if b['ribs'] else 0 for b in R]) < SURE: continue
            near = sorted(F, key=lambda b: abs(b['y'] - L)); G = max(near[:4], key=lambda b: b['plain'][0])['plain'][1]; P = np.hypot(*G[1]); say = []
            for b in R:                                          # all bands of the ribbing should tell the same
                for s, g, D in b['ribs'][:1]:
                    x, T, k = step.knits(g, D, -L); say.append((k, abs(T) / P, x, s, g, D, b))
            k = max({s[0] for s in say}, key=[s[0] for s in say].count); say = [s for s in say if s[0] == k]; T = float(np.median([s[1] for s in say])); m = int(np.round(T + .08))          # drawn in, if anything
            if len(say) < .7 * len(R) or m <= k or not -.3 < T - m < .15 or np.std([s[1] for s in say]) > .15: continue
            off = []
            for s in say: v = (np.array([s[2], -L]) - G[0]) @ np.linalg.inv(G[1:]); off.append((v[0] - k / 2 + .5) % 1 - .5)          # the middle of k knit columns, in plain columns
            off = float(np.angle(np.mean(np.exp(2j * np.pi * np.array(off)))) / 2 / np.pi)
            if abs(off) > AT: continue
            proof = (sum(r) + sum(np.minimum(f, 60))) * STEP / HIGH; s = max(say, key=lambda s: s[3] - 2 * abs(s[6]['y'] + (0 if below else HIGH * p) - L) / p)
            if best is None or proof > best['proof']: best = dict(L=float(L), below=below, rib=(s[3], s[4], s[5], s[6]['m']), m=m, k=k, T=T, off=off, G=G, plain=(max(b['plain'][0] for b in F), max(F, key=lambda b: b['plain'][0])['m'], max(F, key=lambda b: b['plain'][0])['plain'][1]), proof=float(proof), nats=(float(np.median(r)), float(np.median(f))))
    return best

def find(c, a, w, p, H, W):
    """-> the clearest strip, if at least half of the strips say the same (same repeat, ribbing on the same side)"""
    if len(c) < 40 or H < 2 * HIGH * p or W < 4 * p: return None
    wide = min(W, WIDE * p); n = min(4, max(1, int(np.ceil((W - wide) / wide)) + 1)); S = [split(bands(c, a, w, p, H, x, x + wide), p) for x in np.linspace(0, W - wide, n)]; S = [s for s in S if s]
    if not S: return None
    b = max(S, key=lambda s: s['proof']); same = [s for s in S if (s['m'], s['k'], s['below']) == (b['m'], b['k'], b['below'])]; return dict(b, strips=(len(same), n)) if len(same) >= n / 2 else None

def read(c, a, w, p, H, W, S=None):
    """As texture.read, for ribbing with plain knitting above or below it; seam: dict(row: first row above the seam, below: is the ribbing the lower part, m, k). None if there is no such seam."""
    S = S or find(c, a, w, p, H, W)
    if S is None: return None
    m, k, below = S['m'], S['k'], S['below']; mid = S['rib'][3][0]; slope = S['G'][1, 1] / S['G'][1, 0]; up = c[:, 1] > -S['L'] + slope * (c[:, 0] - mid); mine = up != below          # marks of the ribbing
    v, o, G = S['plain']; F = tx.cover(c[~mine], a[~mine], w[~mine], H, W, (v, o, G, None))
    if F is None: return None
    told = lambda R: float(np.mean([x for *_, x in R['patches']]) * R['w'].sum()); EF, pf = tx.stitches(F); P = F['P']; s, g, D, at = S['rib']
    def number(x):                                               # column and row of a place, by the plain part
        u = (x - G[0]) @ np.linalg.inv(G[1:])
        for _ in range(12): u = u + np.clip((x - pf(u)[0][0]) @ np.linalg.inv(G[1:]), -1, 1) * .7
        return u
    # the plain part counts the columns: which of them the knit columns of the ribbing are
    x = step.knits(g, D, -S['L'])[0]; mid = number(np.array([x, -S['L']])); i0 = int(np.round(mid[0] - k / 2)); J = int(np.round(mid[1]))
    wd = np.r_[np.full(k, D[:k, 0].mean()), np.full(m - k, D[k:, 0].sum() / (m - k))]; wd *= m / wd.sum(); d = np.c_[wd, np.zeros(m), np.ones(m)]          # as many columns as were counted, the purl ones as wide as they look
    # each repeat of the ribbing starts from its own plain columns at the seam and may lean another way from there
    c_, a_, w_ = c[mine], a[mine], w[mine]; tall = g[2] * (1 if g[2][1] > 0 else -1); knit = tx.ruler(d)[0](np.array([k / 2.]))[0]; n = int(np.ceil(W / P / m)) + 2; R = None
    for phase in (-.5, -.25, 0., .25):
        seeds = []
        for q in range(-n, n + 1):
            x, y = (pf([[i0 + k / 2 + (q + e) * m, J]])[0][0] for e in (0, 1)); o = x + tall * (-2 if below else 2)
            if not (0 < x[0] < W): continue
            K, size = tx.patch(c_, o, 3 * P, H, W); v = []
            if K.sum() < 6: continue
            for lean in np.arange(-.4, .41, .1):
                for narrow in (.88, .94, 1.):                    # ribbing draws in away from the seam
                    B = np.stack([x, (y - x) / m * narrow, tall + [lean * tall[1], 0]]); B[0] -= (knit + q * m) * B[1] + (J + phase) * B[2]; v.append((tx.score(B, c_[K], a_[K], w_[K], size, None, d), -abs(lean), o, B))
            v = max(v, key=lambda v: v[:2]); seeds.append((v[0] / max(w_[K].sum(), 1), *v[2:]))
        if not seeds: return None
        seeds.sort(key=lambda s: -s[0]); Q = tx.cover(c_, a_, w_, H, W, (s, *seeds[0][1:], d), [s[1:] for s in seeds[1:]])
        if Q and (R is None or told(Q) > told(R)): R = Q
    if R is None: return None
    ER, pr = tx.stitches(R); di = -i0
    if len(ER) < 6 or len(EF) < 6: return None
    face = lambda i: ((i + di) % m >= k).astype(int)
    def place(ij):
        ij = np.atleast_2d(np.asarray(ij, float)); (x, f), (y, h) = pf(ij), pr(ij + [di, 0]); t = np.clip(ij[:, 1] - J + .5, 0, 1); t = 1 - t if below else t; return x * (1 - t)[:, None] + y * t[:, None], np.where(t < .5, f, h)
    ribbed = lambda j: (j < J) == below; E = {**{q: e for q, e in EF.items() if not ribbed(q[1])}, **{(i - di, j): e for (i, j), e in ER.items() if ribbed(j)}}; K = np.array(list(E)); lo, hi = K.min(0), K.max(0)
    if not lo[1] < J <= hi[1]: return None
    I = np.arange(lo[0], hi[0] + 1); faces = np.array([face(I) if ribbed(j) else 0 * I for j in range(lo[1], hi[1] + 1)]); f = tx.piece(faces); X, T, St = b3.string(f); N = b3.layout(f); i = X[:, 0] - N[:, 0].min() + .5 + lo[0]; r = X[:, 1] / b3.RHO + lo[1]; xy, far = place(np.c_[i, r])
    e = np.c_[I + .5, 0 * I + J]; apart = np.abs((pf(e)[0] - pr(e + [di, 0])[0]) @ G[1]) / np.hypot(*G[1]) / P; loose = I[apart > .6]; far = np.where(ribbed(np.floor(r)) & np.isin(np.floor(i), loose), 9 * P, far)
    name = f"ribbing: k{k}, p{m - k} {'below' if below else 'above'} plain knitting"; total = told(F) + told(R)
    return dict(name=name, seam=dict(row=J - int(lo[1]), y=S['L'], below=below, m=m, k=k, T=S['T'], off=S['off'], nats=S['nats'], strips=S['strips'], loose=len(loose) / len(I)), sure=True, share=total / w.sum(), told=total, nats=S['proof'], ahead=S['proof'], lead=S['proof'], score=S['proof'], turn=False, down=None, faces=faces, start=lo, E=E, place=place, odd=[], P=P, unit=P, X=np.c_[xy * [1, -1], X[:, 2] * P], T=T, S=St, f=f, inside=far < 1.1 * P)
