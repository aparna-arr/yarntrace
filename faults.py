"""Finds what went wrong at a hole the way knitters do: count the stitches below it and above it.

Every column of sound knitting can be followed upwards, so two columns, one on each side of a spot, have as many stitches between them above the spot as below.
A stitch lost on the way up (dropped, or a decrease) leaves the count one short above; an accidental yarn over leaves it one long.
Those counts can't be hidden by stretching the fabric, so they hold where the picture is unclear.
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import fabric3d as f3, follow

HOLE = .3                                             # radius in stitches from which a lone spot of ground is a hole even if it can't be explained

def legs(R, h):
    """The legs in stitches and rows from h: where, which way (foot minus head), how strongly seen. Rows count downwards."""
    E = np.stack([R['across'], R['down']]); A = np.array([[f[0], f[-1]] for f in R['F']]) @ E.T; A = np.where((A[:, 0, 1] > A[:, 1, 1])[:, None, None], A[:, ::-1], A); return (A.mean(1) - E @ np.asarray(h, float)) / [R['P'], R['Q']], (A[:, 1] - A[:, 0]) / [R['P'], R['Q']], np.asarray(R['strength'])

def tilt(c, v, s, x, y):
    """How far a column moves sideways a row at x, y: the legs of a stitch lean equally far to both sides of it. Beside a hole whole columns tilt."""
    w = s * np.exp(-((c - [x, y]) ** 2 / [1.44, 2.25]).sum(1) / 2) * (np.abs(v[:, 0]) < 1.8 * np.abs(v[:, 1])); k = v[:, 0] / np.maximum(v[:, 1], .3)
    if w.sum() < .3: return 0.
    o = np.argsort(k); q = np.cumsum(w[o]) / w.sum(); return float((k[o][np.searchsorted(q, .25)] + k[o][np.searchsorted(q, .75)]) / 2)

def strip(c, v, s, y, wide=4.5, bins=20):
    """Reads one row's height across: left leg, right leg, left leg ... at the spacing stitches have, the way that fits the marks there best. -> [(place, 0 left or 1 right, how well seen)], places x, tilt at x"""
    X = np.arange(-wide, wide + 1e-9, 1 / bins); T = np.interp(X, X[::5], [tilt(c, v, s, x, y) for x in X[::5]]); J = np.flatnonzero((np.abs(c[:, 1] - y) < .8) & (np.abs(c[:, 0]) < wide + 1) & (np.abs(v[:, 1]) > .35)); t = np.interp(c[J, 0], X, T)
    g = np.exp(-((X - (c[J, 0] - t * (c[J, 1] - y))[:, None]) / .13) ** 2 / 2) * (np.minimum(s[J] / np.median(s), 1.5) * (1 - ((c[J, 1] - y) / .8) ** 2 / 2))[:, None]; m = np.tanh((v[J, 0] / v[J, 1] - t) / .15)[:, None]
    S = np.stack([(g * (.35 + .65 * m)).sum(0), (g * (.35 - .65 * m)).sum(0)]) - .45; D = S.copy(); B = np.full(D.shape, -1); G = np.arange(int(.26 * bins), int(.95 * bins) + 1); pen = (np.log(G / bins / .5) / .3) ** 2 / 4
    for i in range(G[0], len(X)):
        j = i - G[G <= i]
        for l in (0, 1):
            z = D[1 - l, j] - pen[:len(j)]; k = z.argmax()
            if z[k] > 0: D[l, i] += z[k]; B[l, i] = j[k]
    l, i = np.unravel_index(D[:, -bins:].argmax(), (2, bins)); i += len(X) - bins; out = []
    while i >= 0: out.append((X[i], int(l), S[l, i])); i, l = B[l, i], 1 - l
    return out[::-1], X, T

def count(R, h, near=1.4, far=4.):
    """Follows every column from below the hole to above it, on its left and on its right, and counts the stitches between them down there and up there. -> (stitches gained on the way up, share of the pairs of columns that agree, how many pairs)"""
    c, v, s = legs(R, h); Y = np.arange(-2 * far, 2 * far + 1).astype(int); S = {y: strip(c, v, s, y / 2) for y in Y}; V = {}
    def follow(i, y, to):                                        # half a row at a time to the nearest leg of the same hand
        x, l, _ = S[y][0][i]; lost = 0
        while y != to:
            x -= np.interp(x, *S[y][1:]) / 2; y -= 1; n = min((p for p in S[y][0] if p[1] == l), key=lambda p: abs(p[0] - x), default=None)
            if n is None or abs(n[0] - x) > .45: return None
            lost += n[2] < 0; x += .6 * (n[0] - x)
        return min((j for j, p in enumerate(S[y][0]) if p[1] == l), key=lambda j: abs(S[y][0][j][0] - x)), lost
    for low in Y[Y >= 2 * near]:
        for up in -Y[Y >= 2 * near]:
            W = [[(i, f) for i, p in enumerate(S[low][0]) if 1 < p[0] * side < 3.6 for f in [follow(i, low, up)] if f] for side in (-1, 1)]
            for i, (a, p) in W[0]:
                for j, (b, q) in W[1]: V[(b - a - j + i) // 2] = V.get((b - a - j + i) // 2, 0) + np.exp(-(p + q) / 2) if (b - a - j + i) % 2 == 0 else V.get((b - a - j + i) // 2, 0)
    if not sum(V.values()): return 0, 0., 0.
    b = max(V, key=V.get); return b, float(V[b] / sum(V.values())), float(sum(V.values()))

def ends(R, taken=(), agree=.9, enough=400, spots=5):
    """Places where a column ends though no hole shows: above them there is one column fewer than below. A dropped loop that closed up does that, and nothing else about it need show. Sound knitting has the same columns all the way up.
    Counts round every stitch; those near each other that say the same, with hardly a pair of columns against it, are one place, right to about a stitch and a half. taken: places already named. -> [dict(at, count)], surest first"""
    P, Q = R['P'], R['Q']; E = np.stack([R['across'], R['down']]); c = np.array([(f[0] + f[-1]) / 2 for f in R['F']]) @ E.T; lo, hi = np.percentile(c, 2, 0) + 2 * np.array([P, Q]), np.percentile(c, 98, 0) - 2 * np.array([P, Q]); done = {}
    def at(i, j):                                                # in half stitches and half rows
        if (i, j) not in done: h = lo + np.array([i * P, j * Q]) / 2; done[i, j] = (*count(R, h @ E), h) if (h < hi).all() and (h >= lo).all() else (0, 0., 0., h)
        return done[i, j]
    for i in range(0, int(2 * (hi - lo)[0] / P) + 1, 2):
        for j in range(0, int(2 * (hi - lo)[1] / Q) + 1, 2):
            n, a, w, _ = at(i, j)
            if n == -1 and a >= .6 and w > 20: [at(i + p, j + q) for p in (-1, 0, 1) for q in (-1, 0, 1)]          # a closer look
    H = [(h[0] / P, h[1] / Q, a * w / 4, h @ E) for n, a, w, h in done.values() if n == -1 and a >= agree]
    out = []
    while H:
        G, new = [], [max(H, key=lambda q: q[2])]
        while new: G += new; H = [q for q in H if not any(q is g for g in G)]; new = [q for q in H if any(abs(q[0] - g[0]) < 2.1 and abs(q[1] - g[1]) < 2.1 for g in G)]
        w = np.array([g[2] for g in G]); m = w @ np.array([g[3] for g in G]) / w.sum()
        if len(G) >= spots and w.sum() >= enough and not any(np.hypot(*(m - t)) < 2.5 * P for t in taken): out.append(dict(at=m, count=(-1, float(w.sum()), len(G))))
    return sorted(out, key=lambda o: -o['count'][1])

def ground(im, P, lo=.2, hi=.9):
    """Patches where the ground shows through, for stitches P wide: no yarn texture, and another colour or shade than the knitting around. -> [(x, y, radius in stitches, how much more of that colour there is close by, in patches)]"""
    z = 48 / P; g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); L = cv2.GaussianBlur(cv2.cvtColor(g, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 3.); r = 48
    m = cv2.blur(L, (4 * r + 1, 4 * r + 1)); s = np.sqrt(np.maximum(cv2.blur(L * L, (4 * r + 1, 4 * r + 1)) - m * m, 4)); d = np.sqrt((((L - m) / s) ** 2).sum(-1)); dark = L[..., 0] < m[..., 0]
    out = []
    for i, lab, S, C in ((i, *q[1:]) for side in (dark, ~dark) for q in [cv2.connectedComponentsWithStats(cv2.morphologyEx(((d > 3.) & side).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))] for i in range(1, q[0])):          # the table may be darker than the yarn or lighter
        r = np.sqrt(S[i, 4] / np.pi) / 48
        if not lo < r < hi or max(S[i, 2], S[i, 3]) > 2 * 48: continue                  # a stripe is not a hole
        x, y = C[i].astype(int); w = slice(max(0, y - 96), y + 97), slice(max(0, x - 96), x + 97); own = lab[w] == i; mu = L[w][own].mean(0); like = np.sqrt(((L[w] - mu) ** 2).sum(-1)) < .4 * np.sqrt(((m[y, x] - mu) ** 2).sum()); out.append((*(C[i] / z), r, float((like & ~cv2.dilate(own.astype(np.uint8), np.ones((9, 9))).astype(bool)).sum() / own.sum())))
    return out

def ladders(R, least=3, enough=1.7):
    """A run: on the knit side sound knitting shows no strands lying across, but a dropped column leaves one behind for every row it came down.
    They count for as much as the network was sure of them, for as much as they are long enough to reach from column to column, less what it saw of legs in the same place, and only between two columns that are still knitted: strands in a ball of yarn are no run.
    -> [[strand, ...]], each a stack of strands one above the other, a row apart"""
    E = np.stack([R['across'], R['down']]); P, Q = R['P'], R['Q']; F = R['F']; S = np.asarray(R['strength']); A = np.array([[f[0], f[-1]] for f in F]) @ E.T; c = A.mean(1); v = A[:, 1] - A[:, 0]; n = np.hypot(*v.T)
    flat = (np.abs(v[:, 1]) < .55 * n) & (n > .4 * P) & (S > .12); g = np.zeros(len(F), bool); g[[i for l in R['loops'] for i in l['seen'] if i is not None and i >= 0]] = True; leg = g & ~flat; up = ~flat & (S > .3); B = []
    beside = lambda m, y, lo, hi: sorted((m & (np.abs(c[:, 1] - y) < 1.2 * Q) & (d > -.3 * P) & (d < 1.8 * P)).sum() for d in (lo - c[:, 0], c[:, 0] - hi))[::-1]
    for i in np.flatnonzero(flat):
        x, y = c[i]; lo, hi = x - n[i] / 2, x + n[i] / 2; row = np.flatnonzero(flat & (np.abs(c[:, 1] - y) < .5 * Q))
        for _ in range(4):                                       # a long strand is often seen in pieces
            m = row[(c[row, 0] - n[row] / 2 < hi + .4 * P) & (c[row, 0] + n[row] / 2 > lo - .4 * P)]; lo, hi = min(lo, (c[m, 0] - n[m] / 2).min()), max(hi, (c[m, 0] + n[m] / 2).max())
        if hi - lo < 5 * P and beside(leg, y, lo, hi)[1] and beside(up, y, lo, hi)[1] > 1: B.append((y, i, S[i] * min(n[i] / .6 / P, 1.5) ** 2 - S[leg][(np.abs((c[leg] - c[i]) / [P, Q]) < [.3, .45]).all(1)].sum()))
    best = {}
    for y, i, w in sorted(B):                                    # surest stack ending at each strand
        t, j = max(((best[j][0], j) for j in best if abs(c[j, 0] - c[i, 0]) < .6 * P and .5 * Q < y - c[j, 1] < 1.6 * Q), default=(0, None)); best[i] = (w + max(t, 0), j if t > 0 else None, w)
    out, used = [], set()
    for i in sorted(best, key=lambda i: -best[i][0]):
        k, w = i, []
        while k is not None and k not in used: w.append(k); k = best[k][1]
        used |= set(w)
        if len(w) >= least and sum(best[k][2] for k in w) > enough and not any(abs(c[w, 0].mean() - x) < P and y0 - Q < c[w, 1].mean() < y1 + Q for x, y0, y1, _ in out): out.append((c[w, 0].mean(), c[w, 1].min(), c[w, 1].max(), [F[k] for k in w]))
    return [w for *_, w in out]

def name(s, agree, weight, big):
    """What a knitter would call it, from the count; big: surely a hole, whatever the count. TECHknitting, 'Hole in my knitting', gives the counts; see KNITTING.md."""
    if agree < .6 or weight < 10: return "hole; the stitches round it can't be counted safely, so not why" if big else None                # no name: a dark spot whose surroundings can't be counted safely
    if s == -1: return 'dropped stitch: one stitch fewer above the hole than below'
    if s == 1: return 'accidental yarn over: one stitch more above the hole than below'
    if s == 0: return 'hole with as many stitches above as below: an enlarged stitch, a dropped stitch with a yarn over above it, a stitch that ran down, or a turn in the middle of a row' if big else None
    return "a hole whose count doesn't fit a single mistake"

def look(im, R):
    """Every hole and run in the photo with its name. R: from follow.trace. -> [dict(at, size, count, name)]. Empty when the photo isn't followed surely enough to judge."""
    if not R['loops'] or R['sure'] < follow.SURE: return []
    P, Q = R['P'], R['Q']; M = np.array([(f[0] + f[-1]) / 2 for f, s in zip(R['F'], R['strength']) if s > .3]); out = []
    for w in ladders(R):
        m = np.array([(f[0] + f[-1]) / 2 for f in w])
        if not P / 2 < m[:, 0].mean() < im.shape[1] - P / 2: continue
        out.append(dict(at=m.mean(0), size=0, strands=w, count=None, name=f'{len(w)} strands lying across, one above the other: a run from a dropped stitch, unless this is a purl column'))
    for x, y, r, more in ground(im, P):
        if more > 2.6: continue                                  # one spot among many of its colour: dark yarn
        if not (P < x < im.shape[1] - P and 1.5 * Q < y < im.shape[0] - 1.5 * Q): continue
        if len(M) and np.hypot(*(M - [x, y]).T).min() < max(.6 * r, .25) * P: continue                    # yarn runs over it: dark yarn, not ground
        if any(np.abs(np.array([(f[0] + f[-1]) / 2 for f in w['strands']]) - [x, y]).min(0).max() < P for w in out if 'strands' in w): continue           # gaps of a run
        n = count(R, (x, y)); out.append(dict(at=np.array([x, y]), size=float(r), count=n, name=name(*n, r > HOLE and more < 1)))
    if any('strands' in o for o in out): return out          # the loose strands of a run upset the count far around
    for e in ends(R, [o['at'] for o in out]): out.append(dict(e, size=1.2, name='no hole, but a column ends here: a dropped stitch that closed up, or two stitches worked together'))
    return out

def draw(im, D, P, size=1000):
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
    for n, d in enumerate([d for d in D if d['name']], 1):
        c = tuple(int(q) for q in d['at'] * z)
        if 'strands' in d: [cv2.polylines(v, [np.round(np.asarray(f) * z).astype(int)], False, (0, 0, 255), 4, cv2.LINE_AA) for f in d['strands']]
        else: cv2.circle(v, c, int(P * z * max(.6, d['size'] * 1.3)), (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(v, str(n), (c[0] + int(.6 * P * z), c[1]), 0, 1, (255, 255, 255), 5, cv2.LINE_AA); cv2.putText(v, str(n), (c[0] + int(.6 * P * z), c[1]), 0, 1, (0, 0, 0), 2, cv2.LINE_AA)
    return v

if __name__ == '__main__':                                       # python3 faults.py weights.pth in.jpg out.jpg
    import sys, eval_legs, fixes
    im = cv2.imread(sys.argv[2]); R = follow.trace(eval_legs.load(sys.argv[1]), im); D = look(im, R); cv2.imwrite(sys.argv[3], draw(im, D, R.get('P', 1)))
    if R.get('sure', 0) < follow.SURE: print("can't tell: the knitting in this photo isn't followed surely enough")
    N = [d for d in D if d['name']]
    for n, d in enumerate(N, 1): print(n, d['at'].round().astype(int).tolist(), d['name'], '\n   mend: ' + t if (t := fixes.fix(d)) else '')
    if R.get('sure', 0) >= follow.SURE: print('' if N else 'nothing wrong found;', len(D) - len(N), "dark spots where the stitches can't be counted safely")
