"""Ribbing with plain knitting above or below it, as at a hem or cuff, as one string.

Every column goes straight on through the seam, because each loop comes through the one below it. So the plain part counts the columns for the ribbing: a repeat of the ribbing is as wide as so many plain columns next to
the seam, and its knit columns stand on (or carry) plain ones. Short bands of rows are fitted both ways, as plain knitting and as ribbing; where there is a seam, one side of it is clearly plain and the other clearly ribbing."""
import numpy as np
import texture as tx, step, build3d as b3

HIGH, WIDE, STEP = 3., 7., .6                                     # bands: rows they take in, width, distance, in stitches
PLAIN, RIB, SURE = 20., 4., 20.                                   # nats, middle band of each side: plain over ribbing on the plain side, ribbing over plain on the other, ribbing over marks at random
CLEAR = 12.                                                       # nats by which the three rows before the seam are plain rather than anything else
SPLIT = .25                                                       # both together, as a share of what the two sides explain. The photos with a seam: .28 or more; k1, p1 all over, whose top passed for plain: .15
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

# ---- wider ribbing: the plain part's columns are given, only the repeat is left to find
REPEATS = [(1, 0), (1, -1), (1, -2)] + [(m, m) for m in range(1, 7)] + [(2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (5, 2), (5, 3), (6, 3), (6, 4), (8, 6)]          # stitches of a repeat, knit ones among them; (1, 0) purl fabric, (1, -1) and (1, -2) garter, purl rows first or second, (m, m) plain
SIGHT, NARROW, LEAN, PHASE = (.1, .3, .6, 1.), (.85, .95, 1.05), np.arange(-.45, .46, .15), (-.4, -.15, .1, .35)          # how much of the purl columns is in sight; how much the repeat draws in; how it leans away from the seam, in rows; how far off the rows are
GAIN, LEAD, FULL, ODD = 5., 10., 60., 1.5                          # nats: over plain, over the next repeat, plain part, one repeat being unlike the others by one step of the above
BROAD = 1.6                                                        # how much wider than a stitch a k1 rib is
MOST = 24                                                          # columns looked at

def drawn(m, k, sight):
    """Columns (width, from, to) of a repeat of m whose purl columns lie partly behind the k knit ones, which spread to fill the place."""
    n = m - k
    if not 0 < k < m: return np.tile([1., 0., 1.], (m, 1))
    a = min(n * (1 - sight), tx.HIDE) / 2; i = np.arange(n); f = np.clip(a - i, 0, .95); t = np.maximum(np.clip(n - a - i, .05, 1), f + .05); return np.r_[np.tile([min((m - (t - f).sum()) / k, 1.5), 0., 1.], (k, 1)), np.c_[t - f, f, t]]

def soft(S):
    """S: nats for each (sight, narrowing, phase). One repeat may differ from the rest, at a price for each step."""
    for ax in range(3): d = np.abs(np.arange(S.shape[ax])[:, None] - np.arange(S.shape[ax])) * ODD; S = np.moveaxis((np.moveaxis(S, ax, -1)[..., None, :] - d).max(-1), -1, ax)
    return S

def box(c, a, w, x, y, v, m, k, sights, narrows, leans, phases, away, deep, strewn, P, H, W, on=None):
    """One repeat (k knit columns first) in all the ways given. x, y: its two corners at the row line it starts from, on: the middle of its knit columns there (on which they stay when they spread), v: a row further from there. -> choices (sight, narrowing, lean, phase), nats of each over marks strewn at random, how much of each is in the photo, corner, across, a row"""
    C = np.stack([drawn(m, k, s) for s in sights]); g = np.stack(np.meshgrid(np.arange(len(C)), narrows, leans, phases, indexing='ij'), -1).reshape(-1, 4); D = C[g[:, 0].astype(int)]; ends = np.c_[0 * g[:, 0], np.cumsum(D[:, :, 0], 1)]; row = np.arange(len(g))[:, None]
    face = (np.arange(m) >= k).astype(int); seen = (D[:, :, 2] - D[:, :, 1]).sum(1); gx, gy = (q.ravel() for q in np.meshgrid((np.arange(2 * m) + .5) / 2 / m, (np.arange(8) + .5) / 8 * deep))
    kn = k if 0 < k else m; mid = (x + y) / 2; K = (np.abs(c - mid - v * deep / 2) < [P * (m / 2 + 2), P * deep * .75]).all(1); q, t, h = c[K], a[K], w[K]
    u = (y - x) * g[:, 1:2]; v = v + np.c_[g[:, 2] * abs(v[1]), 0 * g[:, 2]]; o = (x + (y - x) * kn / m / 2 if on is None else on) - u * (ends[:, kn] / ends[:, -1] / 2)[:, None] + g[:, 3:] * v; det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    s = o[:, None] + gx[None, :, None] * u[:, None] + gy[None, :, None] * v[:, None]; part = ((s[..., 0] > 0) & (s[..., 0] < W) & (s[..., 1] < 0) & (s[..., 1] > -H)).mean(1)
    d = q[None] - o[:, None]; across = (d[..., 0] * v[:, None, 1] - d[..., 1] * v[:, None, 0]) / det[:, None]; up = (u[:, None, 0] * d[..., 1] - u[:, None, 1] * d[..., 0]) / det[:, None]; mine = (across >= 0) & (across < 1) & (up > 0) & (up < deep)
    s = np.clip(across, 0, .99999) * ends[:, -1:]; j = np.clip((s[:, :, None] >= ends[:, None, 1:]).sum(2), 0, m - 1); wide, lo, hi = np.moveaxis(D[row, j], -1, 0); f = np.clip(lo + (s - ends[row, j]) / wide * (hi - lo), 0, .9999); turn = (t[None] - np.arctan2(u[:, 1], u[:, 0])[:, None]) % np.pi
    side = face[j] if k >= 0 else np.where(np.floor(up).astype(int) % 2 == -1 - k, 1, 2)          # garter: every other row, and between purl rows a knit one looks different
    L = tx.LOG[side, np.minimum((turn / np.pi * tx.NA).astype(int), tx.NA - 1), np.minimum((up * away % 1 * tx.NY).astype(int), tx.NY - 1), np.minimum((f * tx.NX).astype(int), tx.NX - 1)]; area = np.abs(det)[:, None] * wide / ends[:, -1:] / (hi - lo)
    return g, (mine * h * (L + np.log(tx.COST / area / strewn))).sum(1) - part * (tx.COST * seen - strewn * np.abs(det)) * deep, part, o, u, v

def fits(c, a, w, place, J, I, away, P, H, W, deep):
    """How well each repeat, begun at each plain column in I, explains the marks of the `deep` rows beyond row line J, over marks strewn at random. away: 1 if those rows are above the line, else -1. -> {(m, k, column): nats (sight, narrowing, phase)}"""
    out = {}; i = np.arange(I[0], I[-1] + 10); edge, inner = place(np.c_[i, 0 * i + J])[0], place(np.c_[i, 0 * i + J - away])[0]; strewn = w.sum() / H / W
    for m, k in REPEATS:
        rib = 0 < k < m; sights, narrows = (SIGHT, NARROW) if rib else ((1.,), (.9, 1., 1.1))
        for z, first in enumerate(I):
            x, y = edge[z], edge[z + m]; g, S, part, *_ = box(c, a, w, x, y, (x - inner[z] + y - inner[z + m]) / 2, m, k, sights, narrows, LEAN, PHASE, away, deep, strewn, P, H, W)
            out[m, k, first] = soft(np.where(part < .03, 0, S - part * ODD - g[:, 2] ** 2 * 8).reshape(len(sights), 3, len(LEAN), len(PHASE)).max(2))
    return out

def follow(c, a, w, x, y, v, m, k, sight, away, P, H, W, rows):
    """Follows one repeat of the ribbing away from the seam, two rows at a time: the next rows lean and spread much as the last did. -> (row lines, left and right edge of its knit columns there, nats of the rows between)"""
    R, L, N = [0.], [(x, x + (y - x) * k / m)], []; strewn = w.sum() / H / W; D = drawn(m, k, sight); part_k = D[:k, 0].sum() / D[:, 0].sum(); r = 0.; start = y - x; v0 = v; on = None
    while r < rows:
        g, S, part, o, u, V = box(c, a, w, x, y, v, m, k, (sight,), (.9, 1., 1.1), np.arange(-.3, .31, .1), (-.25, 0., .25) if r else PHASE, away, 3., strewn, P, H, W, on); b = -1
        size = np.hypot(*(u / np.hypot(*start)).T); cost = 8 * g[:, 2] ** 2 + 4 * g[:, 3] ** 2 + ((size - .95) / .1) ** 2 / 2 + 2 * ((V - v0)[:, 0] / abs(v0[1])) ** 2; b = int(np.argmax(np.where(part < .03, 0, S) - cost)); v = V[b]
        for h in (1., 2.): e = o[b] + v * h; R.append(r + h); L.append((e, e + u[b] * part_k)); N.append(float(S[b]) if part[b] > .3 else 0.)
        x, y, r = o[b] + v * 2, o[b] + v * 2 + u[b], r + 2; on = x + u[b] * part_k / 2
    return np.array(R), np.array(L), np.array(N)

def whole(T, I, m, k, i0):
    """Nats of a repeat all across, knit columns from plain column i0 on, and its (sight, narrowing, phase)."""
    S = sum(T[m, k, i] for i in I if (i - i0) % m == 0) - np.array([.5, 0, .5])[None, :, None]; z = np.unravel_index(S.argmax(), S.shape); return float(S[z]), z

def repeats(T, I):
    """-> nats of each ribbing {(m, k, i0): nats}, of plain knitting, of purl and garter"""
    R = {(m, k, i0): whole(T, I, m, k, i0)[0] for m, k in REPEATS for i0 in range(m)}; return {q: s for q, s in R.items() if 0 < q[1] < q[0]}, max(s for q, s in R.items() if q[1] == q[0]), max(s for q, s in R.items() if q[1] <= 0)

def plain_ends(c, a, w, p, H, W):
    """Plain knitting fitted to the top and to the bottom of the photo -> [(nats, away, middle, grid)]"""
    out = []; x0, x1 = max(0, W / 2 - 3.5 * p), min(W, W / 2 + 3.5 * p)
    for away, lo in ((-1, 0), (1, H - 3.2 * p)):
        K = (np.abs(-c[:, 1] - lo - 1.6 * p) < 1.6 * p) & (c[:, 0] >= x0) & (c[:, 0] < x1)
        if K.sum() >= 12: s, G = tx.begin(c[K], a[K], w[K], p, 3.2 * p * (x1 - x0))[0]; out.append((s, away, np.array([(x0 + x1) / 2, -lo - 1.6 * p]), G))
    return out

def number(x, G, place):
    """Column and row of a place in the photo, on grid G bent as `place` says."""
    u = (x - G[0]) @ np.linalg.inv(G[1:])
    for _ in range(12): u = u + np.clip((x - place(u)[0][0]) @ np.linalg.inv(G[1:]), -1, 1) * .7
    return u

def narrower(c, a, w, p, H, W, turns):
    """The stitch size to begin with. In k1, p1 the knit columns alone pass for plain knitting with stitches half again to twice as wide. But it is one yarn: if the other end of the photo reads as plain with stitches that much narrower, those are the stitches."""
    E = [(s, away, np.hypot(*G[1])) for q in (p, p / BROAD) if q > 12 for t in turns for s, away, _, G in plain_ends(c, a - t, w, q, H, W) if s >= FULL]
    pairs = [(n[0] + b[0], n[2]) for n in E for b in E if n[1] != b[1] and 1.35 < b[2] / n[2] < 2.2]; return max(pairs)[1] if pairs else p

def counted(c, a, w, p, H, W, turns=(0., tx.TWIST)):
    """Follows the plain columns to where they stop being plain, and asks which repeat of knit and purl goes on from them. -> dict or None"""
    if len(c) < 40: return None
    p = narrower(c, a, w, p, H, W, turns)
    if H < 6 * p or W < 5 * p: return None
    E = [(*e, t) for t in turns for e in plain_ends(c, a - t, w, p, H, W)]          # the slant of the strands is the same all over: the plain part tells it
    if not E: return None
    s, away, mid, G, t = max(E, key=lambda e: e[0]); a = a - t          # only the clearer end: trying the other as well took garter and k2, p2 all over for a seam
    if s < FULL: return None
    F = tx.cover(c, a, w, H, W, (s, mid, G, None))
    if F is None: return None
    P = F['P']
    for y in np.arange(3 * p, H - 2.5 * p, .68 * P):
        L = -y if away < 0 else y - H; near = [q for q in F['patches'] if (q[0][1] - L) * away < -P]
        if len(near) < 3: continue
        place = tx.stitches(dict(F, patches=near))[1]
        J = int(np.round(number(np.array([W / 2, L]), G, place)[1])); l, r = (number(np.array([x, L]), G, place)[0] for x in (0, W)); n = (l + r) / 2; l, r = max(l, n - MOST / 2), min(r, n + MOST / 2); I = np.arange(int(np.ceil(l)) - 8, int(np.floor(r)) + 2); T = fits(c, a, w, place, J, I, away, P, H, W, 3.); R, plain, bumps = repeats(T, I); rest = max(plain, bumps)
        if max(R.values()) - rest < GAIN: continue
        B, still, bumps = repeats(fits(c, a, w, place, J, I, -away, P, H, W, 3.), I); before = still - max(bumps, *B.values())          # the three rows this side of the line have to be plain
        if before < CLEAR or before + max(R.values()) - rest < SPLIT * (still + max(R.values())): return None
        T2 = fits(c, a, w, place, J, I, away, P, H, W, 6.); R2 = repeats(T2, I)[0]; S = {q: R[q] + R2[q] for q in R}; best, second = sorted(S, key=lambda q: -S[q])[:2]; lead = S[best] - S[second]          # near the line it shows whether, further on which
        if lead < LEAD: return None
        gain = R[best] - rest; m, k, i0 = best; x = place([[n, J]])[0][0]; return dict(L=float(-x[1]), mid=float(x[0]), below=away < 0, m=m, k=k, i0=i0, J=J, how=whole(T, I, *best)[1], G=G, plain=(s, mid, G), turn=t, lead=lead, second=second, split=(gain + before) / (still + R[best]), nats=(gain, before), proof=gain + before)
    return None

def read(c, a, w, p, H, W, S=None):
    """As texture.read, for ribbing with plain knitting above or below it; seam: dict(row: first row above the seam, below: is the ribbing the lower part, m, k). None if there is no such seam."""
    S = S or find(c, a, w, p, H, W)
    if S is None: return None
    m, k, below = S['m'], S['k'], S['below']; mid = S['mid'] if 'i0' in S else S['rib'][3][0]; slope = S['G'][1, 1] / S['G'][1, 0]; up = c[:, 1] > -S['L'] + slope * (c[:, 0] - mid); mine = up != below          # marks of the ribbing
    v, o, G = S['plain']; F = tx.cover(c[~mine], a[~mine], w[~mine], H, W, (v, o, G, None))
    if F is None: return None
    told = lambda R: float(np.mean([x for *_, x in R['patches']]) * R['w'].sum()); EF, pf = tx.stitches(F); P = F['P']
    # the plain part counts the columns: which of them the knit columns of the ribbing are
    if 'i0' in S: i0, J, sight = S['i0'], S['J'], SIGHT[S['how'][0]]
    else: _, g, D, _ = S['rib']; x = step.knits(g, D, -S['L'])[0]; x = number(np.array([x, -S['L']]), G, pf); i0 = int(np.round(x[0] - k / 2)); J = int(np.round(x[1])); sight = float(np.clip((D[k:, 2] - D[k:, 1]).sum() / (m - k), .1, 1))
    # each repeat of the ribbing starts from its own plain columns at the seam and goes its own way from there: ribs spread apart and lean, one grid can't follow that
    away = -1 if below else 1; i = np.array([0, W]); y = -S['L'] + slope * (i - mid); ends = [number(np.array(q, float), G, pf)[0] for q in zip(i, y)]; Q = np.arange(int(np.floor((ends[0] - i0) / m)) - 1, int(np.ceil((ends[1] - i0) / m)) + 2); rows = 2 * int(np.ceil((H - S['L'] if below else S['L']) / P / .6 / 2)) + 2; c_, a_, w_ = c[mine], a[mine], w[mine]; best = None
    for i in (i0, i0 - 1, i0 + 1):                               # one column to the side can fit as well further on; then the columns bend at the seam
        T = []
        for q in Q: e = pf([[i + q * m, J], [i + q * m + m, J], [i + q * m, J - away], [i + q * m + m, J - away]])[0]; v = (e[0] + e[1] - e[2] - e[3]) / 2; T.append(follow(c_, a_, w_, e[0], e[1], v, m, k, sight, away, P, H, W, rows))
        fit = sum(z[2][::2].sum() for z in T) * 2 / 3
        if best is None or fit > best[0]: best = fit, i, T
    _, i0, T = best
    line = T[0][0]; edges = np.stack([t[1] for t in T]); nats = np.stack([t[2] for t in T]); EF = {q: e for q, e in EF.items() if (q[1] < J) != below}
    if len(EF) < 6: return None
    def ribs(ij):                                                # knit columns lie between the edges found, the purl ones between those of two ribs
        z, f = np.divmod(ij[:, 0] - i0, m); z = np.clip(z.astype(int) - Q[0], 0, len(Q) - 1); r = np.clip((ij[:, 1] - J) * away, 0, line[-1]); n = np.minimum(r.astype(int), len(line) - 2); t = (r - n)[:, None]; at = lambda z, side: edges[z, n, side] * (1 - t) + edges[z, n + 1, side] * t
        l, g, e = at(z, 0), at(z, 1), at(np.minimum(z + 1, len(Q) - 1), 0); return np.where((f < k)[:, None], l + (g - l) * (f / k)[:, None], g + (e - g) * ((f - k) / (m - k))[:, None]), np.where(nats[z, n] > 0, 0., 9 * P)
    def place(ij):
        ij = np.atleast_2d(np.asarray(ij, float)); (x, f), (y, h) = pf(ij), ribs(ij); t = ((ij[:, 1] - J) * away > 0); return np.where(t[:, None], y, x), np.where(t, h, f)
    face = lambda i: ((i - i0) % m >= k).astype(int); ribbed = lambda j: (j < J) == below; E = dict(EF); lo, hi = np.array(list(EF)).min(0), np.array(list(EF)).max(0)
    for i in range(lo[0], hi[0] + 1):
        for j in (range(J - rows, J) if below else range(J, J + rows)):
            (x,), _ = ribs(np.array([[i + .5, j + .5]]))
            if 0 < x[0] < W and 0 < -x[1] < H: E[i, j] = np.array([nats[(i - i0) // m - Q[0], min(int(abs(j + .5 - J)), nats.shape[1] - 1)] / m / 3])
    K = np.array(list(E)); lo, hi = K.min(0), K.max(0)
    if not lo[1] < J <= hi[1]: return None
    I = np.arange(lo[0], hi[0] + 1); faces = np.array([face(I) if ribbed(j) else 0 * I for j in range(lo[1], hi[1] + 1)]); f = tx.piece(faces); X, T, St = b3.string(f); N = b3.layout(f); i = X[:, 0] - N[:, 0].min() + .5 + lo[0]; r = X[:, 1] / b3.RHO + lo[1]; xy, far = place(np.c_[i, r])
    name = f"ribbing: k{k}, p{m - k} {'below' if below else 'above'} plain knitting"; total = told(F) + float(nats[:, ::2].sum()) * 2 / 3
    return dict(name=name, seam=dict(row=J - int(lo[1]), y=S['L'], below=below, m=m, k=k, T=S.get('T'), off=S.get('off'), nats=S['nats'], strips=S.get('strips'), followed=float((nats > 0).mean())), sure=True, share=total / w.sum(), told=total, nats=S['proof'], ahead=S['proof'], lead=S['proof'], score=S['proof'], turn=False, down=None, faces=faces, start=lo, E=E, place=place, odd=[], P=P, unit=P, X=np.c_[xy * [1, -1], X[:, 2] * P], T=T, S=St, f=f, inside=far < 1.1 * P)
