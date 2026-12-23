"""Two textures in one photo, knit columns and purl fabric, as one string.

Fabric is one sheet of one yarn: its rows run on from one texture into the other, and so do its columns, because each loop comes through the one below it. So the two parts, read each for itself, must agree on the height of a row.
That tells what neither part shows: where the rows are as high but a knit column takes the room of one and a half stitches of the plain part, a purl column is hidden behind every knit one (k1, p1). Where the seam runs across, counting columns says the same."""
import numpy as np
import texture as tx, build3d as b3

HALF, STEP, MOST = 2.6, 1.6, 70                                  # windows: half their side and how far apart, in stitch sizes; at most so many in a photo
CLEAR, FAIR, NEED = .5, .35, 3                                   # nats per mark of a clear and of a fair window; clear ones that must hang together in each part

def windows(c, a, w, p, H, W, turns=np.radians(np.arange(-24, 25, 8))):
    """What small windows show, each for itself, if all its stitches are alike. -> ([(middle, nats per mark, purl?, grid)], how far apart)"""
    r, s = HALF * p, STEP * p; s *= max(1, np.sqrt((W / s) * (H / s) / MOST)); out = []
    for y in np.arange(.6 * r, H - .6 * r + 1, s):
        for x in np.arange(.6 * r, W - .6 * r + 1, s):
            m = np.array([x, -y]); I, size = tx.patch(c, m, r, H, W)
            if I.sum() < 14: continue
            v, G = tx.begin(c[I], a[I], w[I], p, size, turns=turns)[0]; s_ = (tx.look(G, c[I], a[I])[1] * w[I]).sum(1); out.append((m, v / w[I].sum(), bool(s_[1] > max(s_[0], s_[2])), G))
    return out, s

wide = lambda q: np.hypot(*q[3][1])
high = lambda q: abs(np.linalg.det(q[3][1:])) / wide(q)

like = lambda o, q: abs(np.log(wide(o) / wide(q))) < .15 and abs(np.log(high(o) / high(q))) < .15

def tidy(K, P, s):
    """How many of all neighbouring windows are of the same part: near 1 for two areas with one seam, about a half where they are strewn, as over wide ribbing."""
    A = [(q[0], f) for f, g in enumerate((K, P)) for q in g]; n = [f == h for i, (m, f) in enumerate(A) for o, h in A[:i] if np.abs(o - m).max() < 1.1 * s]; return float(np.mean(n)) if n else 0.

def group(Q, s):
    """The largest group of clear windows side by side with stitches of one width, and the fair ones that go with it."""
    C = [q for q in Q if q[1] >= CLEAR]; best = []
    for q in C:
        g, todo = [q], [q]
        while todo:
            t = todo.pop()
            for o in C:
                if not any(o is x for x in g) and np.abs(o[0] - t[0]).max() < 1.1 * s and like(o, q): g.append(o); todo.append(o)
        if sum(x[1] for x in g) > sum(x[1] for x in best): best = g
    if len(best) < NEED: return []
    P, V = (np.median([f(q) for q in best]) for f in (wide, high)); return [q for q in Q if q[1] >= FAIR and abs(np.log(wide(q) / P)) < .15 and abs(np.log(high(q) / V)) < .15]

def choose(Q, s):
    """The two parts among the windows. -> dict(K: windows on knit columns, P: on the other part, bumps: is that purl fabric, n: stitches to a knit column of K, apart) or None"""
    purl = group([q for q in Q if q[2]], s); first = group([q for q in Q if not q[2]], s); out = []
    if not first: return None
    size = lambda g: np.median([wide(q) for q in g]); second = group([q for q in Q if not q[2] and abs(np.log(wide(q) / size(first))) > .22], s); pairs = [(first, purl, True)] if purl else []
    if second: pairs.append((*sorted((first, second), key=lambda g: -size(g)), False))
    if second and purl: pairs.append((second, purl, True))
    for K, P, bumps in pairs:
        k, rows = size(K) / size(P), np.log(np.median([high(q) for q in K]) / np.median([high(q) for q in P]))
        n = 2 if 1.3 < k < 2.1 else 1 if bumps and .85 < k < 1.2 else 0          # ribbing draws in: k1, p1 takes less room than two stitches
        t = tidy(K, P, s)
        if not bumps:                                            # two sorts of knit columns, told apart by nothing but their width. A bend or a blur makes some look wide too, but then in few windows (4 and 6 in the photos misread, 18 in a real one), or with widths in between (10 of 48, 2 of 50)
            z = [np.log(wide(q) / size(P)) / np.log(k) for q in Q if not q[2] and q[1] >= FAIR]
            if min(len(K), len(P)) < 8 or np.mean([.3 < x < .7 for x in z]) > .1: continue
        if n and abs(rows) < .15 and t > .75: out.append(dict(K=K, P=P, bumps=bumps, n=n, ratio=float(k), rows=float(rows), tidy=t, apart=s, nats=float(sum(q[1] for q in K + P))))          # other rows: not one fabric, or one part misread
    return max(out, key=lambda o: o['nats'], default=None)

def parts(c, a, w, p, H, W): return choose(*windows(c, a, w, p, H, W))

def read(c, a, w, p, H, W, S=None):
    """As texture.read, for knit columns and purl fabric side by side. None if there aren't two such parts."""
    from scipy.sparse import coo_matrix; from scipy.sparse.linalg import lsqr; from scipy.ndimage import map_coordinates
    S = S or parts(c, a, w, p, H, W)
    if S is None: return None
    n, s = S['n'], S['apart']; near = lambda g, x: sum(q[1] * np.exp(-((x - q[0]) ** 2).sum(-1) / 2 / s ** 2) for q in g); knit = lambda x: near(S['K'], x) > near(S['P'], x); seen = lambda x: np.maximum(near(S['K'], x), near(S['P'], x)) > .25; mine = knit(c)
    def carry(g, I):                                             # each part from its clearest window, and from others it doesn't reach
        out = []; left = sorted(g, key=lambda q: -q[1])
        while left:
            q = left[0]; R = tx.cover(c[I], a[I], w[I], H, W, (q[1] * 50, q[0], q[3], None)); left = left[1:]
            if R: R['patches'] = [t for t in R['patches'] if t[2] > .2] or R['patches'][:1]; out.append(R); left = [o for o in left if min(np.hypot(*(o[0] - m)) for m, *_ in R['patches']) > 1.6 * s]
        return out
    A, B = carry(S['K'], mine)[:1], carry(S['P'], ~mine)
    if not A or not B: return None
    A = A[0]; pa = tx.stitches(A)[1]; BP = [(m, G, b) for b, R in enumerate(B) for m, G, _ in R['patches']]; BM = np.array([m for m, *_ in BP]); BG = np.array([G for _, G, _ in BP]); AM = np.array([m for m, *_ in A['patches']]); AG = np.array([G for _, G, _ in A['patches']])
    at = lambda M, x: np.argmin(((x[:, None] - M[None]) ** 2).sum(-1), 1)
    # one net of stitches over the whole photo: columns i (n to each knit column), rows j
    corner = np.array([[x, -y] for x in (0, W) for y in (0, H)], float); g = np.median(AG, 0); g[0] = pa([0, 0])[0][0]; uv = (corner - g[0]) @ np.linalg.inv(g[1:]); lo, hi = np.floor(uv.min(0)).astype(int) - 1, np.ceil(uv.max(0)).astype(int) + 1; I, J = np.arange(n * lo[0], n * hi[0]), np.arange(lo[1], hi[1]); ni, nj = len(I), len(J)
    gi, gj = np.meshgrid(I, J, indexing='ij'); own = np.c_[np.where(gi.ravel() % n == 0, np.floor(gi.ravel() / n) + .5, np.floor(gi.ravel() / n) + 1.), gj.ravel() + .5]; X = g[0] + own @ g[1:]; home, far = pa(own); near_a = far < 1.5 * A['P']; X[near_a] = home[near_a]
    N = np.arange(ni * nj).reshape(ni, nj); e1, e2 = np.c_[N[:-1].ravel(), N[1:].ravel()], np.c_[N[:, :-1].ravel(), N[:, 1:].ravel()]
    for t in range(14):
        k = knit(X); sa, sb = AG[at(AM, X)], BG[at(BM, X)]; du = np.where(k[:, None], sa[:, 1] / n, sb[:, 1]); dv = np.where(k[:, None], sa[:, 2], sb[:, 2]); rows, cols, val, rhs, r = [], [], [], [], 0
        def put(idx, coef, y, wt):
            nonlocal r
            m = len(y); wt = np.broadcast_to(wt, m)
            for q, z in zip(idx, coef): rows.append(np.arange(r, r + m)); cols.append(q); val.append(z * wt)
            rhs.append(y * wt[:, None]); r += m
        for e, d in ((e1, du), (e2, dv)): put((e[:, 1], e[:, 0]), (1., -1.), (d[e[:, 0]] + d[e[:, 1]]) / 2, 1.)
        q = np.flatnonzero(k & near_a & (np.hypot(*(home - X).T) < 2 * A['P'])); put((q,), (1.,), home[q], 2.)
        if t > 3:                                                # the purl part has the same net, but which stitch is which only follows from the seam: each goes to the nearest place a stitch is seen
            q = np.flatnonzero(~k & seen(X)); G = BG[at(BM, X[q])]; inv = np.linalg.inv(G[:, 1:]); u = np.einsum('ni,nij->nj', X[q] - G[:, 0], inv); y = G[:, 0] + np.einsum('ni,nij->nj', np.floor(u) + .5, G[:, 1:]); put((q,), (1.,), y, min(.08 * (t - 3), .6))
        M = coo_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), (r, ni * nj)).tocsr(); y = np.concatenate(rhs); X = np.stack([lsqr(M, y[:, d], x0=X[:, d], atol=1e-6, btol=1e-6, iter_lim=300)[0] for d in (0, 1)], 1)
    k = knit(X); PB = float(np.median([wide(q) for q in S['P']])); strain = np.zeros(len(X))
    for e, d in ((e1, du), (e2, dv)): z = np.hypot(*(X[e[:, 1]] - X[e[:, 0]] - (d[e[:, 0]] + d[e[:, 1]]) / 2).T) / PB; np.maximum.at(strain, e[:, 0], z); np.maximum.at(strain, e[:, 1], z)
    ok = seen(X) & (strain < .5) & (X[:, 0] > 0) & (X[:, 0] < W) & (-X[:, 1] > 0) & (-X[:, 1] < H); show = seen(X) & (X[:, 0] > 0) & (X[:, 0] < W) & (-X[:, 1] > 0) & (-X[:, 1] < H)
    if not ok.any(): return None
    F = np.where(k, gi.ravel() % n != 0, S['bumps']).astype(int).reshape(ni, nj); O = ok.reshape(ni, nj); i, j = np.flatnonzero(show.reshape(ni, nj).any(1)), np.flatnonzero(show.reshape(ni, nj).any(0)); i, j = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1); F, O, X2, K = F[i, j], O[i, j], X.reshape(ni, nj, 2)[i, j], k.reshape(ni, nj)[i, j]
    f = tx.piece(F.T); Y, T, St = b3.string(f); L = b3.layout(f); q = np.stack([Y[:, 0] - L[:, 0].min(), Y[:, 1] / b3.RHO - .5]); xy = np.stack([map_coordinates(X2[..., d], q, order=1, mode='nearest') for d in (0, 1)], 1); z = np.clip(np.round(q).astype(int), 0, np.array(F.shape)[:, None] - 1); hid = K[z[0], z[1]] & (F[z[0], z[1]] == 1)
    name = ('ribbing: k1, p1 (purl columns hidden: a knit column takes the room of more than one stitch)' if n == 2 else 'knit stitches') + (' and purl bumps (purl side or garter stitch)' if S['bumps'] else ' and knit stitches') + ' side by side'; middle = lambda g: [round(float(v)) for v in np.average([q[0] * [1, -1] for q in g], axis=0, weights=[q[1] for q in g])]
    return dict(name=name, two=dict(n=n, ratio=S['ratio'], rows=S['rows'], knit=middle(S['K']), other=middle(S['P']), windows=(len(S['K']), len(S['P'])), traced=float(ok.sum() / max(show.sum(), 1))), sure=True, X=np.c_[xy * [1, -1], (Y[:, 2] - hid) * PB], T=T, S=St, f=f, faces=F.T, inside=O[z[0], z[1]], P=PB, unit=PB, odd=[], down=None, share=float(np.mean([q[1] for q in S['K'] + S['P']])), nats=S['nats'], net=X2, at=np.c_[X2.reshape(-1, 2), F.ravel(), O.ravel()])
