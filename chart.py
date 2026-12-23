"""Follows lace from its written rows. You know what you knit: the pattern says which loop goes through which, the photo only has to say where.

The string is built from the rows and pulled into shape (build3d.py, relax.py). Where that opens its holes is laid on the holes in the photo, and the string goes with them. Works for any pattern with yarn overs, also with plain knitting between them, where the holes lie on no simple grid.
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import stitches as st, build3d as b3, lace

NEAR = .75                                                       # stitches a hole may lie from where the pattern has it

def tile(wide, rows, u=3, v=None, rounds=500):
    """One repeat from the middle of a pulled piece, as in lace.tiled(). -> {(row, place): (stitch, points, hole or None)}, step across, step up"""
    from relax import relax
    b = len(rows); v = v or max(2, -(-14 // b)); v += v * b < 14; f = st.knit(wide * u + 4, [f"{'kp'[r % 2]}2, ({rows[r % b]}) x{u}, {'kp'[r % 2]}2" for r in range(b * v)]); X, T, _ = b3.string(f); X, T = relax(f, X, T, 1., 1.2, rounds=rounds, over=lace.OVERS[0]); M = lace.middle(f, X, T); at = {}
    for i, l in enumerate(f['path']):
        if l[1] < 0 or not 2 <= l[2] < 2 + wide * u: continue
        q, s = divmod(l[2] - 2, wide); at[u - 1 - q if l[1] % 2 == 0 else q, l[1] // b, l[1] % b, s] = i                    # right side rows run right to left
    assert len({k[2:] for k in at}) == b * wide, 'every row must leave as many stitches as the repeat is wide'
    mean = {k: X[T == i].mean(0) for k, i in at.items()}; step = lambda i, j: np.median([mean[k[0] + i, k[1] + j, *k[2:]] - mean[k] for k in mean if (k[0] + i, k[1] + j, *k[2:]) in mean and 1 < k[1] * b + k[2]], 0); dx, dy = step(1, 0) * [1, 1, 0] if u > 1 else np.array([np.median([np.ptp([mean[k[:3] + (s,)][0] for s in (0, wide - 1)]) for k in mean]) + 1, 0, 0]), step(0, 1) * [1, 1, 0]; C = {}          # a pattern worked once across has no step to the next: it is as wide as it is
    for r in range(b):                                           # each row from the set of rows furthest from the edges
        ky = min(range(v), key=lambda y: abs(y * b + r - (b * v - 1) / 2)); d = u // 2 * dx + ky * dy
        for s in range(wide): i = at[u // 2, ky, r, s]; m = M.get(f['path'][i]); C[r, s] = f['path'][i][0], X[T == i] - d, None if m is None else m - d[:2]
    return C, dx, dy

def laid(C, dx, dy, x, y):
    """The repeats x[0]..x[1] across and y[0]..y[1] up, in yarn order. -> path (stitch, row, repeat, place), points, loop of each point"""
    b, a = np.array(list(C)).max(0) + 1; L, X, T = [], [], []
    for r in range(b * y[0], b * (y[1] + 1)):
        for q in (range(x[0], x[1] + 1) if r % b % 2 else range(x[1], x[0] - 1, -1)):
            for s in range(a): k, P, _ = C[r % b, s]; X.append(P + q * dx + r // b * dy); T += [len(L)] * len(P); L.append((k, r, q, s))
    return L, np.concatenate(X), np.array(T)

def match(C, dx, dy, H, shape, p=None, keep=1, tilt=35):
    """Lays the pattern's holes on the photo's. H: (x, y, radius). p: stitch width if known. Three holes near each other are taken for three of the pattern; what puts most of the others in their place wins. Every hole the pattern has must be there, and every hole seen must be one of the pattern's; big ones count more.
    -> [(share explained, 3x2 map from the piece (y up) to the photo, [(hole, (repeat across, repeat up, row, place))])]"""
    K = [k for k in C if C[k][2] is not None]; m0 = np.array([C[k][2] for k in K]); n = len(K); R = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]; near = np.concatenate([m0 + i * dx[:2] + j * dy[:2] for i, j in R]); near = near * [1, -1]; m0 = m0 * [1, -1]; D = np.stack([dx[:2], dy[:2]]) * [1, -1]
    c, g = H[:, :2], np.minimum(H[:, 2] / np.median(np.sort(H[:, 2])[-max(6, len(H) // 2):]), 1.) ** 2; tree = cKDTree(c); big = np.argsort(-H[:, 2])[:30]; h, w = shape[:2]; tries = []
    pairs = [(a, *(t[k] - m0[a] for k in ab)) for a in range(n) for d in [np.hypot(*(near - m0[a]).T)] for t in [near[np.argsort(d)[1:7]]] for ab in np.ndindex(6, 6) if ab[0] < ab[1]]; M = np.array([[x, y] for _, x, y in pairs]); ok = np.abs(np.linalg.det(M)) > .3 * np.linalg.norm(M[:, 0], axis=1) * np.linalg.norm(M[:, 1], axis=1); A0 = np.array([a for a, *_ in pairs])[ok]; M = np.linalg.inv(M[ok])
    for i in big:
        o = tree.query(c[i], min(9, len(c)))[1][1:]
        for a, b in np.ndindex(len(o), len(o)):
            if a == b: continue
            A = M @ np.stack([c[o[a]] - c[i], c[o[b]] - c[i]]); sx, sy = np.linalg.norm(A[:, 0], axis=1), np.linalg.norm(A[:, 1], axis=1); t = np.degrees(np.arctan2(A[:, 0, 1], A[:, 0, 0])); q = (np.linalg.det(A) > 0) & (np.abs(t) < tilt) & (sy / sx > .5) & (sy / sx < 1.6) & (np.abs((A[:, 0] * A[:, 1]).sum(1)) < .4 * sx * sy) & (sx > w / 90) & (sx < w / 5)
            if p: q &= np.abs(np.log(sx / p)) < .3
            tries += [(A[k], c[i] - m0[A0[k]] @ A[k]) for k in np.flatnonzero(q)]
    from follow import spots
    Di = np.linalg.inv(D); out = []
    def places(B, o):
        """-> photo hole for each of the pattern's in the picture, or -1; what they are; where"""
        q = np.array([[0, 0], [w, 0], [0, h], [w, h]]); q = (q - o) @ np.linalg.inv(B); lo, hi = np.floor((q @ Di).min(0)).astype(int) - 2, np.ceil((q @ Di).max(0)).astype(int) + 2
        if ((hi - lo) > 40).any(): return None
        I = np.array([(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)]); z = (m0[None] + (I @ D)[:, None]).reshape(-1, 2); W = [(*i, *k) for i in I.tolist() for k in K]; x = z @ B + o; s = np.linalg.norm(B[0]); v = (x > .3 * s).all(1) & (x < [w - .3 * s, h - .3 * s]).all(1); return z[v], [W[k] for k in np.flatnonzero(v)], x[v], s
    def score(B, o, e=0):
        P = places(B, o)
        if P is None or len(P[0]) < 5: return (0., None)
        z, W, x, s = P; d, j = tree.query(x + e); order = np.argsort(d); used, on = set(), []
        for k in order:
            if d[k] > NEAR * s: break
            if j[k] not in used: used.add(j[k]); on.append((j[k], k))
        if len(on) < 5: return (0., None)
        J, k = np.array(on).T; got = (g[J] * (1 - (d[k] / NEAR / s) ** 2)).sum(); return got / max(g.sum(), .1) * got / (g[J].sum() + .5 * (len(x) - len(on)) + 1e-9), (J, k, z, W)
    if len(tries) > 6000: tries = [tries[i] for i in np.random.default_rng(0).permutation(len(tries))[:6000]]
    S = sorted(((score(*t)[0], i) for i, t in enumerate(tries)), reverse=True)[:40]; seen = []
    for s0, i in S:
        B, o = tries[i]; best = score(B, o)
        for _ in range(12):
            if best[1] is None: break
            J, k, z, W = best[1]; A, *_ = np.linalg.lstsq(np.c_[z[k], np.ones(len(k))], c[J], rcond=None); new = score(A[:2], A[2])
            if new[0] <= best[0] + 1e-6: break
            best, B, o = new, A[:2], A[2]
        if best[1] is not None and not any(np.abs(np.r_[B, o[None]] - q).max() < 1 for q in seen): seen.append(np.r_[B, o[None]]); out.append((best[0], B, o, best[1]))
    out = sorted(out, key=lambda t: -t[0])[:max(8, keep)]; end = []
    for v, B, o, (J, k, z, W) in out:                            # fabric bends and the build isn't quite this yarn: each hole is expected where the ones round about say, itself left out
        for _ in range(4):
            res = c[J] - z[k] @ B - o; own = np.full(len(z), -1); own[k] = np.arange(len(k)); e, _ = spots(z[k], res, z, own, k=8, step=(.5, .5)); new = score(B, o, e)
            if new[1] is None or new[0] <= v + 1e-6: break
            v, (J, k, z, W) = new
        end.append((v, np.r_[B, o[None]], [(int(a), W[b]) for a, b in zip(J, k)]))
    return sorted(end, key=lambda t: -t[0])[:keep]

def follow_chart(im, wide, rows, H=None, p=None, piece=None):
    """The whole of it. wide, rows: one repeat, as written, right side row first. -> dict: share (of the holes explained), lead (by how much, over the best way to lay it on other stitches of the pattern), X (x, y in the photo, towards you), T, path, inside (points the holes round about pin down), unit (stitch width), at"""
    from follow import spots
    C, dx, dy = piece or tile(wide, rows); H = lace.by_colour(im) if H is None else H; m = match(C, dx, dy, H, im.shape, p, keep=8) if len(H) > 5 else None
    if not m: return None
    share, A, at = m[0]; mine = {j: k[2:] for j, k in at}; lead = share - max((v for v, _, a in m[1:] if np.mean([mine.get(j) != k[2:] for j, k in a]) > .5), default=0.); P = np.array([C[k[2], k[3]][2] + k[0] * dx[:2] + k[1] * dy[:2] for _, k in at]) * [1, -1]; c = H[[j for j, _ in at], :2]; res = c - np.c_[P, np.ones(len(P))] @ A; q = np.array([k[:2] for _, k in at]); (x0, y0), (x1, y1) = q.min(0) - 1, q.max(0) + 1; L, X, T = laid(C, dx, dy, (x0, x1), (y0, y1)); z = X[:, :2] * [1, -1]
    e, _ = spots(P, res, z, np.full(len(z), -1), k=8, step=(.5, .5)); xy = np.c_[z, np.ones(len(z))] @ A + e; unit = float(np.sqrt(abs(np.linalg.det(A[:2])))); d = cKDTree(P).query(z)[0]; h, w = im.shape[:2]
    hull = cv2.convexHull(P.astype(np.float32)); near = np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), True) for a, b in z[::5]]).repeat(5)[:len(z)]; return dict(share=share, lead=lead, X=np.c_[xy, X[:, 2] * unit], T=T, path=L, inside=(near > -1.5) & (xy >= 0).all(1) & (xy < [w, h]).all(1), unit=unit, at=at, holes=H, A=A)

def nestle(X, T, ok, unit, F, sure, shape, rounds=8, wide=(2.5, .9)):
    """Moves the string onto the legs seen in the photo (F, sure: from follow.pool), neighbours together: the holes say where the pattern lies to about half a stitch, the legs say the rest. Only bends, so every crossing stays. wide: how far around a leg pulls, first and last, in stitch widths."""
    X = X.copy(); c = np.array([(f[0] + f[-1]) / 2 for f in F]); v = np.array([f[-1] - f[0] for f in F]); a = np.arctan2(v[:, 1], v[:, 0]); tree = cKDTree(c)
    for r in range(rounds):
        P = lace.weigh(X, T, ok, unit, F, sure, shape)['pieces']
        if len(P) < 20: break
        e = np.array([[p[0], p[-1]] for p, *_ in P]); m, d = e.mean(1), e[:, 1] - e[:, 0]; keep = np.hypot(*d.T) > .35 * unit; m, d = m[keep], d[keep]; t = np.arctan2(d[:, 1], d[:, 0]); D, J = tree.query(m, 6); J = np.minimum(J, len(c) - 1); turn = (a[J] - t[:, None] + np.pi / 2) % np.pi - np.pi / 2; w = np.where(D < .5 * unit, sure[J] * np.exp(-(D / unit / .3) ** 2 / 2 - (turn / .35) ** 2 / 2), 0); k = w.argmax(1); n = np.arange(len(m)); w = w[n, k]; go = c[J[n, k]] - m; s = np.geomspace(*wide, rounds)[r] * unit; near = cKDTree(m)
        q = X[::6, :2]; dd, jj = near.query(q, min(60, len(m))); g = np.exp(-(dd / s) ** 2 / 2) * w[jj]; step = (g[..., None] * go[jj]).sum(1) / (g.sum(1) + .3 * np.median(w[w > 0]))[:, None]; X[:, :2] += .7 * np.stack([np.interp(np.arange(len(X)), np.arange(len(q)) * 6, step[:, i]) for i in (0, 1)], 1)
    return X

def which(net, im, patterns, p=None, H=None):
    """patterns: {name: (wide, rows)} or {name: (wide, rows, tile)}. Lays each, then lets the legs, which had no say in that, tell which was knitted: only those that place at least half as many holes as the best one count. -> [(name, nats, result of follow_chart, with `sure`: does it lie in one place only?)], best first; the best one's string is moved onto the legs"""
    import follow, legnet
    p = p or legnet.stitch(net, im)[0]; H = lace.by_colour(im) if H is None else H; R = {n: r for n, q in patterns.items() if (r := follow_chart(im, *q[:2], H=H, p=p, piece=q[2] if len(q) > 2 else None))}
    if not R: return []
    F, sure = follow.pool(net, im, [p]); top = max(r['share'] for r in R.values()); out = []
    for n, r in R.items():
        if r['share'] >= .5 * top: w = lace.weigh(r['X'], r['T'], r['inside'], r['unit'], F, sure, im.shape); out.append((n, w['score'] - w['slots'], dict(r, sure=r['share'] >= .4 and r['lead'] >= .2)))
    out.sort(key=lambda o: -o[1]); n, v, r = out[0]; out[0] = n, v, dict(r, X=nestle(r['X'], r['T'], r['inside'], r['unit'], F, sure, im.shape), laid=r['X']); return out

def draw(im, R, size=1000):
    """The string over the photo, right side rows red, wrong side rows yellow."""
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); x = (R['X'][:, :2] * z).round().astype(int); ok = R['inside']; cut = np.r_[0, np.flatnonzero((np.diff(R['T']) != 0) | (np.diff(ok.astype(int)) != 0)) + 1, len(x)]
    for a, b in zip(cut[:-1], cut[1:]):
        if ok[a]: cv2.polylines(v, [x[a:b + 1] if b < len(x) and ok[b] else x[a:b]], False, (0, 0, 255) if R['path'][R['T'][a]][1] % 2 == 0 else (0, 230, 255), 2, cv2.LINE_AA)
    return v

if __name__ == '__main__':                                       # python3 chart.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."      one repeat, right side row first, each row leaving as many stitches as the repeat is wide
    import sys, eval_legs
    im = cv2.imread(sys.argv[2]); rows = [r.strip() for r in sys.argv[4].split('/')]; wide = sum(st.ST[s][0] for s in st.parse(rows[0])); W = which(eval_legs.load(sys.argv[1]), im, {'yours': (wide, rows)})
    if not W: sys.exit("can't tell: too few holes found")
    R = W[0][2]; cv2.imwrite(sys.argv[3], draw(im, R)); print(len(R['at']), 'of', len(R['holes']), 'holes laid on the pattern;', 'sure' if R['sure'] else "not sure: it could lie on other stitches of the pattern as well")
