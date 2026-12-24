"""Follows lace from its written rows. You know what you knit: the pattern says which loop goes through which, the photo only has to say where.

The string is built from the rows and pulled into shape (build3d.py, relax.py). Where that opens its holes is laid on the holes in the photo, and the string goes with them. Works for any pattern with yarn overs, also with plain knitting between them, where the holes lie on no simple grid.
"""
import numpy as np, cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import stitches as st, build3d as b3, lace

NEAR = .75                                                       # stitches a hole may lie from where the pattern has it

def moved(row):
    """'1| k3, yo, k1, yo, k3, sk2p': this row's repeat starts 1 stitch later than the others, as its last decrease takes 1 stitch of the next repeat; -1|: 1 earlier, its first decrease takes the last stitch of the one before. -> how many, the row"""
    n, _, t = row.rpartition('|'); return int(n or 0), t

def tile(wide, rows, u=3, v=None, rounds=500):
    """One repeat from the middle of a pulled piece, as in lace.tiled(). -> {(row, place): (stitch, points, hole or None)}, step across, step up"""
    from relax import relax
    b = len(rows); v = v or max(2, -(-14 // b)); v += v * b < 14; R = [moved(r) for r in rows]; e = 3 if any(n for n, _ in R) else 2

    def whole(r):
        """A row over all repeats with e plain stitches at each edge. A moved repeat takes stitches of the edge at one end and leaves as many at the other: the edge makes up for both."""
        (n, t), k = R[r % b], 'kp'[r % 2]; less = lambda n: [k] * (e - 1) + [f'{k}{n + 1}tog'] if n else [k] * e; more = lambda n: [k] * (e - n) + ['yo'] * n; return (less(n) if n > 0 else more(-n)) + st.parse(t) * u + (more(n) if n > 0 else less(-n))[::-1]
    f = st.knit(wide * u + 2 * e, [whole(r) for r in range(b * v)]); X, T, _ = b3.string(f, even=True); X, T = relax(f, X, T, 1., 1.2, rounds=rounds, over=lace.OVERS[0]); M = lace.middle(f, X, T); at = {}; a = [sum(st.ST[s][1] for s in st.parse(t)) for _, t in R]          # stitches each row leaves: rows may add some and later rows take them off again
    for i, l in enumerate(f['path']):
        if l[1] < 0 or not e <= l[2] < e + a[l[1] % b] * u: continue
        q, s = divmod(l[2] - e, a[l[1] % b]); at[u - 1 - q if l[1] % 2 == 0 else q, l[1] // b, l[1] % b, s] = i                    # right side rows run right to left
    assert a[-1] == wide and len({k[2:] for k in at}) == sum(a), 'the last row must leave as many stitches as the first one starts with'
    mean = {k: X[T == i].mean(0) for k, i in at.items()}; step = lambda i, j: np.median([mean[k[0] + i, k[1] + j, *k[2:]] - mean[k] for k in mean if (k[0] + i, k[1] + j, *k[2:]) in mean and 1 < k[1] * b + k[2]], 0); dx, dy = step(1, 0) * [1, 1, 0] if u > 1 else np.array([np.median([np.ptp([mean[k[:3] + (s,)][0] for s in (0, a[k[2]] - 1)]) for k in mean]) + 1, 0, 0]), step(0, 1) * [1, 1, 0]; C = {}          # a pattern worked once across has no step to the next: it is as wide as it is
    for r in range(b):                                           # each row from the set of rows furthest from the edges
        ky = min(range(v), key=lambda y: abs(y * b + r - (b * v - 1) / 2)); d = u // 2 * dx + ky * dy
        for s in range(a[r]): i = at[u // 2, ky, r, s]; m = M.get(f['path'][i]); C[r, s] = f['path'][i][0], X[T == i] - d, None if m is None else m - d[:2]
    return C, dx, dy

def laid(C, dx, dy, x, y):
    """The repeats x[0]..x[1] across and y[0]..y[1] up, in yarn order. -> path (stitch, row, repeat, place), points, loop of each point"""
    b = max(C)[0] + 1; a = [sum(k[0] == r for k in C) for r in range(b)]; L, X, T = [], [], []
    for r in range(b * y[0], b * (y[1] + 1)):
        for q in (range(x[0], x[1] + 1) if r % b % 2 else range(x[1], x[0] - 1, -1)):
            for s in range(a[r % b]): k, P, _ = C[r % b, s]; X.append(P + q * dx + r // b * dy); T += [len(L)] * len(P); L.append((k, r, q, s))
    return L, np.concatenate(X), np.array(T)

def match(C, dx, dy, H, shape, p=None, keep=1, tilt=35, im=None):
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
    Di = np.linalg.inv(D); out = []; nth = {k: i for i, k in enumerate(K)}
    def places(B, o):
        """-> photo hole for each of the pattern's in the picture, or -1; what they are; where"""
        q = np.array([[0, 0], [w, 0], [0, h], [w, h]]); q = (q - o) @ np.linalg.inv(B); lo, hi = np.floor((q @ Di).min(0)).astype(int) - 2, np.ceil((q @ Di).max(0)).astype(int) + 2
        if ((hi - lo) > 40).any(): return None
        I = np.array([(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)]); z = (m0[None] + (I @ D)[:, None]).reshape(-1, 2); W = [(*i, *k) for i in I.tolist() for k in K]; x = z @ B + o; s = np.linalg.norm(B[0]); v = (x > .3 * s).all(1) & (x < [w - .3 * s, h - .3 * s]).all(1); return z[v], [W[k] for k in np.flatnonzero(v)], x[v], s
    def score(B, o, e=0, near=NEAR, best=False):
        P = places(B, o)
        if P is None or len(P[0]) < 5: return (0., None)
        z, W, x, s = P; e = e[[nth[q[2:]] for q in W]] if np.shape(e) == (n, 2) else e; on = []
        if near > NEAR or best:                                  # give and take: together the pairs should lie as close as can be
            far = np.minimum(cdist(x + e, c), near * s) ** 2; k, j = linear_sum_assignment(far); d = np.full(len(x), 9e9); d[k] = np.sqrt(far[k, j]); on = [(b, a) for a, b in zip(k, j) if far[a, b] < (near * s) ** 2 * .999]
        else:
            d, j = tree.query(x + e); used = set()
            for k in np.argsort(d):
                if d[k] > near * s: break
                if j[k] not in used: used.add(j[k]); on.append((j[k], k))
        if len(on) < 5: return (0., None)
        J, k = np.array(on).T; got = (g[J] * (1 - (d[k] / near / s) ** 2)).sum(); return got / max(g.sum(), .1) * got / (g[J].sum() + .5 * (len(x) - len(on)) + 1e-9), (J, k, z, W)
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
    end.sort(key=lambda t: -t[0])
    if not end or end[0][0] < .4:
        if im is not None and p:                                 # and wherever the photo's own repeat allows, whatever the holes say
            for (u, _), (v, _) in ((u, v) for u in period(im, p * abs(dx[0]), False) for v in period(im, p * RATIO * abs(dy[1]), True)): B = np.linalg.solve(D, np.stack([u, v * [1, 1]])); n1, n2 = (max(2, int(np.hypot(*t) / p * 2)) for t in (u, v)); tries = tries + [(B, a / n1 * u + b / n2 * v) for a in range(n1) for b in range(n2)]
        end = sorted(end + yielding(tries, score, c, K), key=lambda t: -t[0])
    return end[:keep]

def twins(piece, near=.6):
    """Patterns that are the same fabric again when shifted, as leaves set half a repeat over: laid that way they are laid the same. Holes must fall on holes and decreases on decreases of the same name. -> [{(row, place) of a hole: the hole it falls on}], the pattern itself first"""
    C, dx, dy = piece; b = max(C)[0] + 1; D = np.stack([dx[:2], dy[:2]]); I = np.linalg.inv(D); K = [k for k in C if C[k][2] is not None]; m = np.array([C[k][2] for k in K]); S = [k for k in C if C[k][0] not in ('k', 'p', 'yo', 'wrap')]; q = np.array([C[k][1][:, :2].mean(0) for k in S]).reshape(-1, 2); out = []
    off = lambda d: np.hypot(*np.moveaxis((d @ I - np.round(d @ I)) @ D, -1, 0))
    for n, k in enumerate(K):
        if (k[0] - K[0][0]) % 2: continue                        # right side rows stay right side rows
        t = m[n] - m[0]; d = off(m[:, None] + t - m[None]); to = d.argmin(1); e = off(q[:, None] + t - q[None])
        if (d.min(1) < near).all() and len(set(to)) == len(K) and all(C[S[j]][0] == C[S[i]][0] and e[i, j] < near for i, j in enumerate(e.argmin(1) if len(S) else [])): out.append({K[i]: K[j] for i, j in enumerate(to)})
    return out

def alike(a, c, T):
    """Do two lays, as from match(), say the same of most holes? T: from twins(). The same stitch of the repeat is not enough: holes in an even grid can be laid with the rows slanting up a row at every repeat, then the repeats don't agree"""
    m = dict(a)
    for t in T:
        far = {}
        for j, k in c:
            if j in m and t[m[j][2:]] == k[2:]: far.setdefault(k[2:], []).append((k[0] - m[j][0], k[1] - m[j][1]))
        if sum(max(v.count(q) for q in set(v)) for v in far.values()) >= .5 * len(c): return True
    return False

LOOSE, RATIO = 1.3, .9                                           # RATIO: height to width of a stitch in the photo, against the build's

def period(im, want, up, tilt=20, most=2):
    """Where the photo looks like itself again: steps near the wanted length (pixels, within a third), across or up. -> [(x, y)], clearest first"""
    f = 400 / max(im.shape[:2]); g = cv2.cvtColor(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), 1.5) - cv2.GaussianBlur(g, (0, 0), 25); h, w = g.shape
    F = lambda a: np.fft.rfft2(a, (2 * h, 2 * w)); S = lambda a, b: np.fft.fftshift(np.fft.irfft2(F(a) * np.conj(F(b)), (2 * h, 2 * w))); o = np.ones_like(g); n = np.maximum(S(o, o), 1); q = S(g * g, o); c = S(g, g) / np.sqrt(np.maximum(q * q[::-1, ::-1], 1e-9)); c[n < .15 * h * w] = -1        # like with like, over what overlaps
    y, x = np.mgrid[-h:h, -w:w]; d = np.hypot(x, y) / f; a = np.degrees(np.arctan2(x, -y) if up else np.arctan2(y, x)); c = np.where((d > want / 1.35) & (d < want * 1.35) & (np.abs(a) < tilt), c, -1); out = []
    for _ in range(most):
        k = np.unravel_index(c.argmax(), c.shape)
        if c[k] < .1: break
        out.append((np.array([x[k], y[k]]) / f, float(c[k]))); c[np.hypot(x - x[k], y - y[k]) / f < .12 * want] = -1
    return out

def yielding(tries, score, c, K, most=24):
    """For match(), where the build isn't this yarn's shape: every hole of the pattern may lie off its place, but by the same step in every repeat, as the yarn is the same all over. Starts from the best loose fits and tightens. A step is believed the more, the more repeats show it."""
    from follow import spots
    order = {k: n for n, k in enumerate(K)}; S = sorted(((score(*t, near=LOOSE)[0], i) for i, t in enumerate(tries)), reverse=True)[:most]; end = []
    for _, i in S:
        B, o = tries[i]; step = np.zeros((len(K), 2)); best = None
        for near in np.r_[np.full(6, LOOSE), np.linspace(LOOSE, NEAR, 6), np.full(4, NEAR)]:
            v, at = score(B, o, step, near, True)
            if at is None: break
            J, k, z, W = at; key = np.array([order[W[b][2:]] for b in k]); A, *_ = np.linalg.lstsq(np.c_[z[k], np.ones(len(k))], c[J] - step[key], rcond=None); B, o = A[:2], A[2]; s = np.linalg.norm(B[0]); res = c[J] - z[k] @ B - o; n = np.bincount(key, minlength=len(K))
            step = np.stack([np.bincount(key, res[:, q], len(K)) for q in (0, 1)], 1) / (n + 2)[:, None]; step *= np.minimum(1, LOOSE * s / np.maximum(np.hypot(*step.T), 1e-9))[:, None]
            if near == NEAR and (best is None or v > best[0]): best = v, np.r_[B, o[None]], [(int(a), W[b]) for a, b in zip(J, k)]
        if best and not any(np.abs(best[1] - e[1]).max() < 2 for e in end): end.append(best)
    return end

POOR = .6                                                        # holes explained less than this: the ground may have been told from the yarn badly

def follow_chart(im, wide, rows, H=None, p=None, piece=None):
    """The whole of it. wide, rows: one repeat, as written, right side row first. -> dict: share (of the holes explained), lead (by how much, over the best way to lay it on other stitches of the pattern), X (x, y in the photo, towards you), T, path, inside (points the holes round about pin down), unit (stitch width), at"""
    piece = piece or tile(wide, rows); C, dx, dy = piece
    if H is None: r = follow_chart(im, wide, rows, lace.grounds(im), p, piece); q = None if r and r['share'] >= POOR else follow_chart(im, wide, rows, lace.grounds(im, True), p, piece); return max(filter(None, (r, q)), key=lambda r: r['share'], default=None)
    if isinstance(H, list): return max((r for h in H if (r := follow_chart(im, wide, rows, h, p, piece))), key=lambda r: r['share'], default=None)          # whichever way of telling ground from yarn fits the pattern best
    m = match(C, dx, dy, H, im.shape, p, keep=8, im=im) if len(H) > 5 else None
    if not m: return None
    share, A, at = m[0]; same = twins(piece); other = [t for t in m[1:] if not alike(at, t[2], same)]; return dict(carry(piece, H, im.shape, A, at), share=share, lead=share - max((t[0] for t in other), default=0.), others=other)

def carry(piece, H, shape, A, at):
    """The string over the photo once the pattern's holes are laid on the photo's."""
    from follow import spots
    C, dx, dy = piece; P = np.array([C[k[2], k[3]][2] + k[0] * dx[:2] + k[1] * dy[:2] for _, k in at]) * [1, -1]; c = H[[j for j, _ in at], :2]; res = c - np.c_[P, np.ones(len(P))] @ A; q = np.array([k[:2] for _, k in at]); (x0, y0), (x1, y1) = q.min(0) - 1, q.max(0) + 1; L, X, T = laid(C, dx, dy, (x0, x1), (y0, y1)); z = X[:, :2] * [1, -1]
    e, _ = spots(P, res, z, np.full(len(z), -1), k=8, step=(.5, .5)); xy = np.c_[z, np.ones(len(z))] @ A + e; unit = float(np.sqrt(abs(np.linalg.det(A[:2])))); d = cKDTree(P).query(z)[0]; h, w = shape[:2]
    hull = cv2.convexHull(P.astype(np.float32)); near = np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), True) for a, b in z[::5]]).repeat(5)[:len(z)]; return dict(X=np.c_[xy, X[:, 2] * unit], T=T, path=L, inside=(near > -1.5) & (xy >= 0).all(1) & (xy < [w, h]).all(1), unit=unit, at=at, holes=H, A=A)

def sure_of(R): return R['share'] >= .4 and R['lead'] >= .2 or 100 <= R.get('ahead', 0) < np.inf          # does it lie in one place only? By the holes, or by the legs

def nestle(X, T, ok, unit, F, sure, shape, rounds=8, wide=(2.5, .9)):
    """Moves the string onto the legs seen in the photo (F, sure: from follow.pool), neighbours together: the holes say where the pattern lies to about half a stitch, the legs say the rest. Only bends, so every crossing stays. wide: how far around a leg pulls, first and last, in stitch widths."""
    X = X.copy(); c = np.array([(f[0] + f[-1]) / 2 for f in F]); v = np.array([f[-1] - f[0] for f in F]); a = np.arctan2(v[:, 1], v[:, 0]); tree = cKDTree(c)
    for r in range(rounds):
        P = lace.weigh(X, T, ok, unit, F, sure, shape)['pieces']
        if len(P) < 20: break
        e = np.array([[p[0], p[-1]] for p, *_ in P]); m, d = e.mean(1), e[:, 1] - e[:, 0]; keep = np.hypot(*d.T) > .35 * unit; m, d = m[keep], d[keep]; t = np.arctan2(d[:, 1], d[:, 0]); D, J = tree.query(m, 6); J = np.minimum(J, len(c) - 1); turn = (a[J] - t[:, None] + np.pi / 2) % np.pi - np.pi / 2; w = np.where(D < .5 * unit, sure[J] * np.exp(-(D / unit / .3) ** 2 / 2 - (turn / .35) ** 2 / 2), 0); k = w.argmax(1); n = np.arange(len(m)); w = w[n, k]; go = c[J[n, k]] - m; s = np.geomspace(*wide, rounds)[r] * unit; near = cKDTree(m)
        q = X[::6, :2]; dd, jj = near.query(q, min(60, len(m))); g = np.exp(-(dd / s) ** 2 / 2) * w[jj]; step = (g[..., None] * go[jj]).sum(1) / (g.sum(1) + .3 * np.median(w[w > 0]))[:, None]; X[:, :2] += .7 * np.stack([np.interp(np.arange(len(X)), np.arange(len(q)) * 6, step[:, i]) for i in (0, 1)], 1)
    return X

def lays(r, piece, F, sure, shape, most=5):
    """The holes alone often fit several places of the pattern. Each is asked of the legs, which had no say in it. r: from follow_chart(). -> r of the best place, with nats, and ahead: how many nats it leads any other place by. Places that explain far fewer holes aren't asked for"""
    C = [r]; same = twins(piece)
    for v, A, at in r['others']:
        if v >= .75 * r['share'] and len(C) < most and not any(alike(c['at'], at, same) for c in C): C.append(dict(r, **carry(piece, r['holes'], shape, A, at), share=v))
    for c in C: w = lace.weigh(c['X'], c['T'], c['inside'], c['unit'], F, sure, shape); c['nats'] = w['score'] - w['slots']
    C.sort(key=lambda c: -c['nats']); return dict(C[0], lead=r['lead'] if C[0]['share'] == r['share'] else 0., ahead=C[0]['nats'] - C[1]['nats'] if len(C) > 1 else np.inf)

CLEAR = 30                                                       # nats by which a pattern must lead the next: photos of the wrong one led by up to 25

def which(net, im, patterns, p=None, H=None):
    """Which of these written patterns is this, and where does it lie? patterns: {name: (stitches, rows)}, or with a tile() as third. The holes only lay each pattern, the legs seen then say which one it is. -> [(name, how much better it explains the legs than no knitting at all, in nats, follow_chart()'s result with sure: is there only one place it can lie)], best first; named: does the best one lead clearly; its string then moved onto the legs, laid: where the holes had it"""
    import legnet, follow
    q, _, V = legnet.stitch(net, im) if H is None or not p else (p, 0, {}); p = p or q; P = {n: q[2] if len(q) > 2 else tile(*q) for n, q in patterns.items()}; R = {}
    def lay(H, p):
        for n, q in P.items():
            r = follow_chart(im, None, None, H=H, p=p, piece=q)
            if r and (n not in R or r['share'] > R[n]['share']): R[n] = dict(r, asked=p)
    lay(lace.grounds(im) if H is None else H, p); poor = lambda: max((r['share'] for r in R.values()), default=0) < POOR
    if H is None and poor(): lay(lace.grounds(im, True), p)
    if H is None and poor():                                     # the stitch size read wrong: thick yarn with purls sunk between knits looks like stitches twice as large
        for t in (p / 1.8, p * 1.8):
            if max([v for s, v in V.items() if abs(np.log(s / t)) < .3], default=0) >= .5 * max(V.values()): lay(lace.grounds(im), t)
    if not R: return []
    size = sorted({r['asked'] for r in R.values()}); F, sure = follow.pool(net, im, size); top = max(r['share'] for r in R.values()); out = []
    for n, r in R.items():
        if r['share'] >= .5 * top: r = lays(r, P[n], F, sure, im.shape, 1 if sure_of(r) else 5); out.append((n, r['nats'], dict(r, sure=sure_of(r))))
    out.sort(key=lambda o: -o[1]); n, v, r = out[0]; out[0] = n, v, dict(r, named=len(out) < 2 or v - out[1][1] >= CLEAR, X=nestle(r['X'], r['T'], r['inside'], r['unit'], F, sure, im.shape), laid=r['X']); return out

LEANS = {'ssk': -1, 'skp': -1, 'k2tog': 1}

def leans(R, F, sure):
    """Which way each decrease of the pattern leans in the photo: the loop on top runs over the other one, and is the one seen. -> [(loop number, the way it should lean: 1 right, -1 left; how far it leans that way, how much was seen there)]. R: from which(), its string moved onto the legs"""
    u = R['unit']; c = np.array([(f[0] + f[-1]) / 2 for f in F]); v = np.array([f[-1] - f[0] for f in F]); v = v * np.where(v[:, 1:2] > 0, -1, 1); t = np.clip(v[:, 0] / np.maximum(-v[:, 1], .2 * u), -1.5, 1.5); long = np.hypot(*v.T) / u; down = R['A'][1] / np.linalg.norm(R['A'][1]) * .3 * u; out = []; tilt = R['A'][1][0] / R['A'][1][1]
    for i, l in enumerate(R['path']):
        if l[0] in LEANS and R['inside'][m := R['T'] == i].all():
            V = []
            for far in (0, 1, 2.5):                              # the row is only known to about half a one: the clearest of three heights counts for the pattern
                x = R['X'][m, :2].mean(0) + far * down; w = sure * long * np.exp(-((c - x) ** 2).sum(1) / 2 / (.5 * u) ** 2)
                if w.sum() > .05: V.append((LEANS[l[0]] * float((w * (t + tilt)).sum() / w.sum()), float(w.sum())))
            if len(V) == 3: out.append((i, LEANS[l[0]], *max(V)))
    return out

def mistakes(im, R, piece, F=None, sure=None):
    """Where the knitting isn't what the rows say. R: from which(), sure of its place. A yarn over opens a hole, plain stitches don't, and a decrease leans the way of the loop on top.
    -> [dict(at, name, row, stitch)] with row and stitch of the repeat, counted from 1 as they are worked; None if the photo can't tell: the string could lie elsewhere, or the holes of this yarn are too closed"""
    import taut
    from follow import spots
    if not sure_of(R): return None
    C, dx, dy = piece; A, H, u = R['A'], R['holes'], R['unit']; h, w = im.shape[:2]; J = [j for j, _ in R['at']]; got = {k: n for n, (_, k) in enumerate(R['at'])}; put = lambda k: ((C[k[2:]][2] if C[k[2:]][2] is not None else C[k[2:]][1][:, :2].mean(0)) + k[0] * dx[:2] + k[1] * dy[:2]) * [1, -1]
    M = taut.yarn(im, H[J])
    if M is None: return None
    P = np.array([put(k) for k in got]); res = H[J, :2] - np.c_[P, np.ones(len(P))] @ A; hull = cv2.convexHull(P.astype(np.float32)); q = np.array([k[:2] for k in got]); lo, hi = q.min(0) - 1, q.max(0) + 1; r = max(2, int(.6 * u)); disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32); share = cv2.filter2D((~M[0]).astype(np.float32), -1, disc / disc.sum(), borderType=cv2.BORDER_REPLICATE); look = lambda x: float(share[int(np.clip(x[1], 0, h - 1)), int(np.clip(x[0], 0, w - 1))])
    K = [(i, j, *k) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1) for k in C if C[k][2] is not None]; z = np.array([put(k) for k in K]); x = np.c_[z, np.ones(len(z))] @ A + spots(P, res, z, np.array([got.get(k, -1) for k in K]), k=8, step=(.5, .5))[0]
    keep = [n for n in range(len(K)) if cv2.pointPolygonTest(hull, (float(z[n][0]), float(z[n][1])), True) > -.1 and (x[n] > .7 * u).all() and (x[n] < [w - .7 * u, h - .7 * u]).all()]; o = {n: look(H[J[got[K[n]]], :2]) if K[n] in got else look(x[n]) for n in keep}
    if len(keep) < 8 or np.mean([v > .08 for v in o.values()]) < .8: return None
    say = lambda k: dict(row=k[2] + 1, stitch=k[3] + 1); out = [dict(at=x[n], name='yarn over missing: the pattern has a hole here', **say(K[n])) for n, v in o.items() if v < .03 and K[n] not in got]
    rise = np.median([C[k][2][1] - np.mean([C[q][1][:, 1].mean() for q in C if q[0] == k[0]]) for k in C if C[k][2] is not None])          # how far above its row a hole opens
    made_in = {k[0] for k in C if C[k][2] is not None}; all_ = np.array([(i, j, *k) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1) for k in C if k[0] % 2 in {r % 2 for r in made_in}]); mid = np.array([(C[k[2], k[3]][1][:, :2].mean(0) + [0, rise] + k[0] * dx[:2] + k[1] * dy[:2]) * [1, -1] for k in all_.tolist()]); near = np.c_[mid, np.ones(len(mid))] @ A + spots(P, res, mid, np.full(len(mid), -1), k=8, step=(.5, .5))[0]
    least = np.percentile(H[J, 2], 5)          # a yarn over opens as wide as those of the pattern; the gap a pulled decrease leaves beside one is half that
    for j in set(range(len(H))) - set(J):
        y = H[j, :2]; d = np.hypot(*(near - y).T); n = d.argmin()
        g = np.hypot(*(H[J, :2] - y).T); part = g.min() < 1.25 * u and H[j, 2] < H[J[g.argmin()], 2]          # the strand of a yarn over can part its hole in two
        if not part and look(y) > .25 and H[j, 2] >= least and np.hypot(*(x - y).T).min() > NEAR * u and cv2.pointPolygonTest(hull, (float(mid[n][0]), float(mid[n][1])), True) > -.3: out.append(dict(at=y, name='hole where the pattern has none: a yarn over too many, or a dropped stitch', **say(all_[n].tolist())))
    if len(out) > .2 * len(keep): return None          # mistakes are few: with this many holes elsewhere it is another pattern, or laid in the wrong place
    if F is not None:
        held = cv2.convexHull(H[J, :2].astype(np.float32))
        for i, _, t, _ in leans(R, F, sure):                     # judged only between the holes: further out nothing holds the string, it can lie a stitch off
            y = R['X'][R['T'] == i, :2].mean(0); k = R['path'][i]; b = max(q[0] for q in C) + 1
            if t < -.3 and cv2.pointPolygonTest(held, (float(y[0]), float(y[1])), True) > -.5 * u: out.append(dict(at=y, name=f'decrease leans the wrong way: the pattern says {k[0]}', row=k[1] % b + 1, stitch=k[3] + 1))
    return out

def draw(im, R, size=1000):
    """The string over the photo, right side rows red, wrong side rows yellow."""
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); x = (R['X'][:, :2] * z).round().astype(int); ok = R['inside']; cut = np.r_[0, np.flatnonzero((np.diff(R['T']) != 0) | (np.diff(ok.astype(int)) != 0)) + 1, len(x)]
    for a, b in zip(cut[:-1], cut[1:]):
        if ok[a]: cv2.polylines(v, [x[a:b + 1] if b < len(x) and ok[b] else x[a:b]], False, (0, 0, 255) if R['path'][R['T'][a]][1] % 2 == 0 else (0, 230, 255), 2, cv2.LINE_AA)
    return v

if __name__ == '__main__':                                       # python3 chart.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."      one repeat, right side row first, the last row leaving as many stitches as the first starts with; '1| ...': the row's repeat starts 1 stitch later, see moved()
    import sys, eval_legs
    import fixes, follow, legnet
    im = cv2.imread(sys.argv[2]); rows = [r.strip() for r in sys.argv[4].split('/')]; wide = sum(st.ST[s][0] for s in st.parse(moved(rows[0])[1])); net = eval_legs.load(sys.argv[1]); p = legnet.stitch(net, im)[0]; piece = tile(wide, rows); W = which(net, im, {'yours': (wide, rows, piece)}, p)
    if not W: sys.exit("can't tell: too few holes found")
    R = W[0][2]; v = draw(im, R); D = mistakes(im, R, piece, *follow.pool(net, im, [p])); z = v.shape[0] / im.shape[0]; print(len(R['at']), 'of', len(R['holes']), 'holes laid on the pattern;', 'sure' if R['sure'] else "not sure: it could lie on other stitches of the pattern as well")
    for t in twins(piece)[1:]: k = next(iter(t)); print(f'the same fabric again {(t[k][0] - k[0]) % len(rows)} rows on: rows may be counted from there as well')
    for n, d in enumerate(D or [], 1): c = tuple(int(q * z) for q in d['at']); cv2.circle(v, c, int(.8 * R['unit'] * z), (255, 0, 255), 3, cv2.LINE_AA); cv2.putText(v, str(n), (c[0] + 12, c[1]), 0, 1, (255, 0, 255), 2, cv2.LINE_AA); print(n, d['at'].round().astype(int).tolist(), f"row {d['row']}, stitch {d['stitch']}:", d['name'], '\n   mend:', fixes.fix(d))
    print("mistakes: can't tell" if D is None else '' if D else 'no mistake found'); cv2.imwrite(sys.argv[3], v)
