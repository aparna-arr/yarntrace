"""A column that has come undone from the needle down: how many rows, and what is left.

Each row of a dropped column gives its yarn back as one loose strand from the column on one side to the column on the other, so the loose strands are the rows undone. They lie between knitted fabric and
the open space at the needle: every way out crosses each of them once. Strands may lie on each other, so the width counts too, and many ways are tried."""
import numpy as np, cv2
from collections import Counter
from scipy.ndimage import distance_transform_edt as edt, label
from scipy.spatial import cKDTree

KNIT = 2.3                                                       # half-thicknesses: yarn deeper than this is knitted, not two strands side by side
LONG = 17                                                        # half-thicknesses: a loose strand at least this long, else no column is taken for undone
SHARE, FALL = .4, .5                                             # a number of strands counts if this share of the commonest number of ways has it; and one more strand must be this much rarer

def coloured(im):
    """Yarn with a colour on ground without one, all over a photo. -> mask"""
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1:] - 128; c = np.hypot(lab[..., 0], lab[..., 1]); t, _ = cv2.threshold(np.clip(c * 3, 0, 255).astype(np.uint8), 0, 1, cv2.THRESH_OTSU); m = c * 3 > t
    if not m.any(): return m
    way = lab[m].mean(0); m &= lab @ (way / (np.linalg.norm(way) + 1e-9)) > .8 * c; k = np.ones((5, 5), np.uint8); return cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k) > 0

def single(m):
    """Stretches where the yarn is one strand wide, and half its thickness. -> [points], half"""
    from skimage.morphology import skeletonize
    d = edt(m); s = skeletonize(m)
    if not (s & (d > 3)).any(): return [], 0.
    n = cv2.filter2D(s.astype(np.uint8), -1, np.ones((3, 3), np.uint8)) * s; s &= cv2.dilate((n > 3).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0; half = np.percentile(d[s & (d > 3)], 25)
    for _ in range(2):
        L, k = label(s & (d < 1.35 * half) & (d > .4 * half), np.ones((3, 3))); n = np.bincount(L.ravel()); n[0] = 0; S = [np.argwhere(L == i)[:, ::-1] for i in np.argsort(-n)[:40] if n[i] > 3 * half]
        if not S: return [], half
        half = float(np.median(np.concatenate([d[q[:, 1], q[:, 0]] for q in S[:3]])))          # the longest are single strands for certain
    return S, half

def ladder(im, m=None, most=60000):
    """-> dict(rows: strands on the way out, ways: {number of strands: ways}, strands, half) or None if no column hangs open at the needle"""
    z = min(1., (900 * 900 / im.shape[0] / im.shape[1]) ** .5); im = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else im; m = coloured(im) if m is None else cv2.resize(m.astype(np.uint8), im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    S, half = single(m)
    if not S: return None
    h, w = m.shape; d = edt(m); G, n = label(~m); A = np.bincount(G.ravel(), minlength=n + 1); rim = set(np.r_[G[0], G[-1], G[:, 0], G[:, -1]].tolist()) - {0}
    if not rim: return None
    out = max(rim, key=lambda k: A[k]); knit = cv2.dilate((d > KNIT * half).astype(np.uint8), np.ones((int(3 * half) | 1,) * 2, np.uint8)) > 0; ways = Counter(); way = np.arange(0, 90 * half)[:, None]
    for k in range(1, n + 1):
        if k in rim or A[k] < (6 * half) ** 2: continue
        y, x = np.nonzero((cv2.dilate((G == k).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & m & knit)
        for i in range(0, len(x), max(1, len(x) // 25)):
            for a in np.radians(np.arange(0, 360, 6)):
                q = (np.array([x[i], y[i]]) + way * [np.cos(a), np.sin(a)]).round().astype(int); ok = ((q >= 0) & (q < [w, h])).all(1); q = q[:len(q) if ok.all() else ok.argmin()]; g, e = G[q[:, 1], q[:, 0]], d[q[:, 1], q[:, 0]]; far, near = np.flatnonzero(g == out), np.flatnonzero(g == k)
                if not len(far) or not len(near) or near[0] > min(far[0], 5 * half): continue
                on = np.r_[False, g[near[0]:far[0]] == 0, False].astype(int); a0, a1 = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1); e = e[near[0]:far[0]]; W = [e[i0:i1].max() for i0, i1 in zip(a0, a1)]
                if W and max(W) < KNIT * half and (a1 - a0).max() < 7 * half: ways[sum(max(1, round(.9 * v / half)) for v in W)] += 1
    if not ways or len(S[0]) < LONG * half: return None
    top = max(ways.values()); rows = max((c for c in ways if ways[c] >= SHARE * top and ways[c + 1] < FALL * ways[c]), default=None); return dict(rows=rows, ways=dict(sorted(ways.items())), strands=[q / z for q in S], half=half / z)

WIDE, OPEN, EVEN = 2.4, (3., 12.), .65                           # a loose strand spans this many hole widths; the opening beside it is this many holes big; share of the holes that must be about one size

def find(im, side=1100, single_=1.4):
    """Has a column come undone in this lace? In a sound mesh two holes are parted by a bar one hole wide, or by a column. Where a column is gone, the yarn of its rows hangs as single strands from the column on one side to the column on the other: over two holes and the place of the column, so an opening
    as big as several holes lies beside a single strand more than twice as long as a hole is wide. A yarn tail parts nothing, and the loops on a needle lie at the outside.
    -> dict(at: (x, y), span: hole widths, opening: hole areas, half) or None if there is none; False if it can't be told: too few holes, holes of all sizes, or yarn whose colour doesn't stand out from the ground"""
    from scipy.sparse.csgraph import connected_components, dijkstra
    z = min(1., side / max(im.shape[:2])); im = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else im; m = coloured(im); S, half = single(m)
    if not S or half < 1.5: return False
    G, n = label(~m); a = np.bincount(G.ravel(), minlength=n + 1).astype(float); a[0] = 0; rim = np.unique(np.r_[G[0], G[-1], G[:, 0], G[:, -1]]); inner = np.setdiff1d(np.flatnonzero(a > (3 * half) ** 2), rim)
    if len(inner) < 12: return False
    A = np.median(a[inner]); D = np.sqrt(A); lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32); c = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128); d = edt(m); hole = np.isin(G, inner) & (edt(~m) > 2); yarn = m & (d > 3)
    if (np.abs(np.log(a[inner] / A)) < np.log(2.2)).mean() < EVEN or not hole.any() or not yarn.any() or np.median(c[yarn]) < 20 or np.median(c[hole]) > .5 * np.median(c[yarn]) or lab[hole, 0].std() > 60: return False          # one ground behind all holes, not shadows
    small = a < .15 * A; small[0] = False; ground = ~m & ~small[G]; far, (iy, ix) = edt(~ground, return_indices=True); L = G[iy, ix]; P = {}          # every point of the yarn goes to the opening nearest to it: where two meet runs the middle of what parts them
    for p, q, e in ((L[:, :-1], L[:, 1:], far[:, :-1]), (L[:-1], L[1:], far[:-1])):
        for i, j, r, y, x in zip(p[k := np.nonzero(p != q)], q[k], e[k], *k):
            if r < single_ * half and i not in rim and j not in rim: P.setdefault((min(i, j), max(i, j)), []).append((x, y))
    out = []
    for (i, j), p in P.items():
        big = max(a[k] / A if OPEN[0] <= a[k] / A <= OPEN[1] else 0 for k in (i, j)); p = np.array(p, float)
        if not big or len(p) < WIDE * D: continue
        K = cKDTree(p); K = K.sparse_distance_matrix(K, 3.1, output_type='coo_matrix').tocsr(); _, l = connected_components(K, False); u = np.flatnonzero(l == np.bincount(l).argmax()); go = lambda s: np.where(np.isfinite(t := dijkstra(K, indices=s)), t, -1); e = go(u[0]).argmax(); t = go(e); f = t.argmax(); span = np.linalg.norm(p[e] - p[f]) / D          # its two ends, along the strand
        if span >= WIDE and t[f] < 12 * D: out.append(dict(at=tuple(float(v) for v in p[u].mean(0) / z), span=float(span), opening=float(big), half=float(half / z), hole=float(D / z)))
    return max(out, key=lambda o: o['span']) if out else None

def together(R):
    """Several photos of the same dropped column: a strand hidden in one shows in another, so the number most of them give. R: results of ladder(). -> (rows or None, photos that say so, photos that say anything)"""
    n = Counter(r['rows'] for r in R if r and r['rows']); q = n.most_common(1); return (q[0][0] if q and 2 * q[0][1] > sum(n.values()) else None), q[0][1] if q else 0, sum(n.values())

def undone(pattern, rows, top):
    """What the undone rows were, from the pattern. pattern: rows of one repeat as in lace.KNOWN, the first on the right side; rows: how many came undone; top: number of the last row worked (odd: right side). -> [(row, stitches of the column in it)], last first, and what the free loop is. A decrease that comes undone lets go of both loops, a yarn over is only yarn then."""
    import stitches as st
    b = len(pattern); at = lambda r: [s for s in st.parse(pattern[(r - 1) % b])]; return [(r, at(r)) for r in range(top, top - rows, -1)], [s for s in at(top - rows) if s != 'yo']

def look(ims):
    """Photos of one piece: is a column undone, where, and how many rows. -> dict(found: [(photo, what find() says)], rows: by vote or None, judged: photos that could be judged)"""
    F = [(k, find(im)) for k, im in enumerate(ims)]; got = [(k, r) for k, r in F if r]; R = []
    for k, r in got:
        h, w = ims[k].shape[:2]; x, y = r['at']; s = 7 * r['hole']; R.append(ladder(ims[k][int(max(0, y - s)):int(min(h, y + s)), int(max(0, x - s)):int(min(w, x + s))]))
    return dict(found=got, rows=together(R)[0], counts=[q and q['rows'] for q in R], judged=sum(r is not False for _, r in F))

if __name__ == '__main__':                                       # python3 dropped.py photo.jpg ...
    import sys
    R = look([cv2.imread(p) for p in sys.argv[1:]]); print(f"{R['judged']} of {len(sys.argv) - 1} photos could be judged")
    for k, r in R['found']: print(sys.argv[k + 1], 'a column has come undone about ({:.0f}, {:.0f})'.format(*r['at']))
    if R['found']: print('rows undone:', R['rows'] or "can't tell", R['counts'])
