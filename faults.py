"""Finds what went wrong at a hole the way knitters do: count the stitches and rows on the way round it.

In sound knitting a walk round any spot comes back to the stitch it left: as many stitches above as below, as many rows on the left as on the right.
A stitch lost on the way up (dropped, or a decrease) leaves the count one short above; an accidental yarn over leaves it one long;
turning back in the middle of a row leaves two rows more on one side. Those counts can't be hidden by stretching the fabric, so they hold where the picture is unclear.
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import fabric3d as f3, follow

STEEP = 0.; HOLE = .3                                             # radius in stitches from which a lone spot of ground is a hole even if it can't be explained

def crosses(a, b, h, side):
    """Does the straight way from a to b pass over the cut, which runs from the hole h out to one side (1 right, -1 left)?"""
    ya, yb = a[..., 1] - h[1], b[..., 1] - h[1]; t = np.where(ya * yb < 0, ya / np.where(ya == yb, 1, ya - yb), 0); return (ya * yb < 0) & (((a[..., 0] + t * (b[..., 0] - a[..., 0])) - h[0]) * side > 0)

def expect(q, idx, val, w, step=(1., .5), k=14):
    """Offset of the lattice at places q from the legs already placed (weights w switch some off): follow.spots with a cut. -> offset, distance to the nearest leg used"""
    D = np.sqrt((((idx[None] - q[:, None]) * step) ** 2).sum(-1)); D[~w] = 1e9; k = min(k, D.shape[1]); i = np.argpartition(D, k - 1, 1)[:, :k]; d = np.take_along_axis(D, i, 1); W = np.where(d > 1e8, 0, np.exp(-(d / 2.) ** 2) + 1e-3)
    X = np.concatenate([np.ones((*i.shape, 1)), (idx[i] - q[:, None]) * step], -1); Y = X * W[..., None]; return np.linalg.solve(np.einsum('nki,nkj->nij', Y, X) + np.diag([1e-6, .02, .02]), np.einsum('nki,nkj->nij', Y, val[i]))[:, 0], d.min(1)

def leans(A, c, near):
    """Which way each leg leans, judged against the legs around it: beside a hole whole columns tilt, and there a leg that hangs straight is still a left or a right one."""
    v = A[:, 1] - A[:, 0]; a = np.arctan2(v[:, 0], v[:, 1]); out = np.zeros(len(a))
    for i, N in enumerate(cKDTree(c).query_ball_point(c, 2.5 * near)):
        x = np.sort(a[N]); n = len(x)
        if n < 6: out[i] = np.sign(a[i]); continue
        k = np.arange(1, n); S = np.cumsum(x); m1, m2 = S[:-1] / k, (S[-1] - S[:-1]) / (n - k); b = (k * m1 ** 2 + (n - k) * m2 ** 2).argmax(); out[i] = np.sign(a[i] - (m1[b] + m2[b]) / 2)          # best split into two bundles
    return out

def grow(c, lean, at, P, Q, h, side, s0, steep, rounds=25):
    """follow.settle, but nothing is concluded across the cut: the far side is only reached by going round the hole."""
    N = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]); C = crosses(c[:, None], c[None], h, side)
    for _ in range(rounds):
        I = np.array([i for i, q in enumerate(at) if q is not None], int)
        if len(I) < 6: return at
        idx = np.array([at[i] for i in I], float); val = c[I] - idx[:, ::-1] * [P / 2, Q]; D = np.hypot(*(c[:, None] - c[I][None]).transpose(2, 0, 1)); D[C[:, I]] = 1e9; k = np.argsort(D, 1)[:, :4]; good = np.take_along_axis(D, k, 1) < 1.6 * max(P, Q)
        a = (idx[k][:, :, None] + N).reshape(len(c), -1, 2); g = np.repeat(good, 9, 1).ravel(); who = np.repeat(np.arange(len(c)), a.shape[1]); a = a.reshape(-1, 2); like = (a[:, 1] % 2 == s0) == (lean[who] > 0); ok = g & (like | steep[who])
        if not ok.any(): return at
        M = np.unique(np.c_[who[ok], a[ok], ~like[ok]], axis=0).astype(int); who, a, odd = M[:, 0], M[:, 1:3], M[:, 3]; w = ~C[who][:, I] & (who[:, None] != I[None]); e, far = expect(a.astype(float), idx, val, w)
        r = c[who] - e - a[:, ::-1] * [P / 2, Q]; m = np.hypot(r[:, 0] / P, r[:, 1] / Q) + .08 * odd; m[far > 1.6] = 9; new, done, taken = [None] * len(c), set(), []
        for x in np.lexsort((m, who)):
            if who[x] not in done: done.add(who[x]); taken += [(m[x], who[x], tuple(a[x].tolist()))] if m[x] < .3 else []
        full = {}
        for _, i, p in sorted(taken):                            # one leg to a place, but the two ends of the walk may both claim it
            if not any(not C[i, j] for j in full.get(p, [])): full.setdefault(p, []).append(i); new[i] = p
        if new == at: break
        at = new
    return at

def walk(R, h, votes=None):
    """R: a fit from follow.trace. h: the spot, x, y in the photo. Walks round it four ways. -> (stitches gained from below to above, rows gained from left to right, how well the walks agree 0..1)"""
    E = np.stack([R['across'], R['down']]); P, Q = R['P'], R['Q']; F = R['F']; A = np.array([[f[0], f[-1]] for f in F]) @ E.T; A = np.where((A[:, 0, 1] > A[:, 1, 1])[:, None, None], A[:, ::-1], A); c = A.mean(1); near = (np.abs(c - E @ np.asarray(h, float)) < [7 * P, 8 * Q]).all(1); lean = np.zeros(len(c)); lean[near] = leans(A[near], c[near], max(P, Q)); h = E @ np.asarray(h, float); at0 = [None] * len(F)
    for l in R['loops']:
        for g, i in enumerate(l['seen']):
            if i is not None and i >= 0: at0[i] = (l['row'], 2 * l['col'] + g)
    v = A[:, 1] - A[:, 0]; steep = np.abs(v[:, 0]) < STEEP * np.abs(v[:, 1])                 # beside a hole a leg can hang straight down, so its lean says little
    keep = np.flatnonzero((np.abs(c - h) < [4.5 * P, 5.5 * Q]).all(1) & ((R['strength'] > .2) | np.array([q is not None for q in at0]))); c, lean, steep, at0 = c[keep], lean[keep], steep[keep], [at0[i] for i in keep]; sure = R['strength'][keep]; V = votes if votes is not None else []
    for side in (1, -1):
        for start in (1, -1):                                    # begin below, or above
            at = [None] * len(c); d = (c[:, 1] - h[1]) * start / Q
            for deep, wide in ((3, 2.5), (4, 3.5)):              # the first patch is numbered on its own: the whole fit may already have forced the fault away
                J = np.flatnonzero((d > .9) & (d < deep) & (abs(c[:, 0] - h[0]) < wide * P) & (sure > .3))
                if len(J) > 5: G = follow.place(c[J], lean[J], P, Q); at = [None] * len(c); [at.__setitem__(i, q) for i, q in zip(J, G)]
                if sum(q is not None for q in at) > 7: break
            if sum(q is not None for q in at) < 6: continue
            at = grow(c, lean, at, P, Q, h, side, next((q[1] % 2 for q, l in zip(at, lean) if q is not None and l > 0), 0), steep); I = np.array([i for i, q in enumerate(at) if q is not None], int)
            if len(I) < 6: continue
            idx = np.array([at[i] for i in I], float); val = c[I] - idx[:, ::-1] * [P / 2, Q]; y = (c[I, 1] - h[1]) / Q; x = (c[I, 0] - h[0]) / P * side; S = {}
            U, D = np.flatnonzero((y < 0) & (y > -1.8) & (x > .6) & (x < 4)), np.flatnonzero((y > 0) & (y < 1.8) & (x > .6) & (x < 4))
            for i in U:                                          # does the leg above follow on from those below, by the usual spacing?
                for j in D:
                    d = c[I[i]] - c[I[j]]; k = idx[i] - idx[j]
                    if abs(d[0]) > .8 * P or abs(d[1]) > 2.2 * Q: continue
                    n = np.array([k[0] - d[1] / Q, (k[1] - d[0] / P * 2) / 2]); b = np.round(n); b = (int(b[0]), int(b[1])); S[b] = S.get(b, 0) + sure[I[i]] * sure[I[j]] * np.exp(-((n - b) ** 2).sum() / .08)
            if S: b = max(S, key=S.get); V.append((b[1] * side, b[0] * side, S[b] / sum(S.values()), sum(S.values()), side, start))
    T = {}
    for s, r, a, w, *_ in V: T[s, r] = T.get((s, r), 0) + a * min(w, 3)
    if not T: return 0, 0, 0.
    b = max(T, key=T.get); return (*b, T[b] / sum(min(v[3], 3) for v in V))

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

def count(R, h):
    """walk() from a few places around the same spot, since the count must not depend on where exactly the middle of the hole is. -> (stitches, rows, share of the walks that agree, how much they rest on)"""
    T = {}
    for dx, dy in ((0, 0), (.5, 0), (-.5, 0), (0, .8), (0, -.8)):
        V = []; walk(R, np.asarray(h) + dx * R['P'] * R['across'] + dy * R['Q'] * R['down'], V)
        for s, r, a, w, *_ in V: T[s, r] = T.get((s, r), 0) + a * min(w, 3)
    if not T: return 0, 0, 0., 0.
    b = max(T, key=T.get); return (*b, float(T[b] / sum(T.values())), float(sum(T.values())))

def name(s, r, agree, weight, size):
    """What a knitter would call it, from the count and the size of the hole in stitches. TECHknitting, 'Hole in my knitting', gives the counts; see KNITTING.md."""
    if agree < .8 or weight < 10: return None
    if s == -1 and r == 0: return 'dropped stitch: one stitch fewer above the hole than below'
    if s == 1 and r == 0: return 'accidental yarn over: one stitch more above the hole than below'
    if s == 0 and r: return f"short row: the knitting was turned in the middle of a row, so the {'left' if r < 0 else 'right'} side has more rows"
    if s == 0: return 'the count is the same all round: ' + ('dropped stitch with a yarn over above it, or an enlarged stitch if no free loop sits under the hole' if size > .45 else 'enlarged stitch')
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
        n = count(R, (x, y)); out.append(dict(at=np.array([x, y]), size=float(r), count=n, name=name(*n, r) or ("hole; the stitches round it can't be counted safely, so not why" if r > HOLE and more < 1 else None)))     # no name: a dark spot whose surroundings can't be counted safely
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
    import sys, eval_legs
    im = cv2.imread(sys.argv[2]); R = follow.trace(eval_legs.load(sys.argv[1]), im); D = look(im, R); cv2.imwrite(sys.argv[3], draw(im, D, R.get('P', 1)))
    if R.get('sure', 0) < follow.SURE: print("can't tell: the knitting in this photo isn't followed surely enough")
    N = [d for d in D if d['name']]
    for n, d in enumerate(N, 1): print(n, d['at'].round().astype(int).tolist(), d['name'])
    if R.get('sure', 0) >= follow.SURE: print('' if N else 'nothing wrong found;', len(D) - len(N), "dark spots where the stitches can't be counted safely")
