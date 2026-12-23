"""A column that has come undone from the needle down: how many rows, and what is left.

Each row of a dropped column gives its yarn back as one loose strand from the column on one side to the column on the other, so the loose strands are the rows undone. They lie between knitted fabric and
the open space at the needle: every way out crosses each of them once. Strands may lie on each other, so the width counts too, and many ways are tried."""
import numpy as np, cv2
from collections import Counter
from scipy.ndimage import distance_transform_edt as edt, label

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

def together(R):
    """Several photos of the same dropped column: a strand hidden in one shows in another, so the number most of them give. R: results of ladder(). -> (rows or None, photos that say so, photos that say anything)"""
    n = Counter(r['rows'] for r in R if r and r['rows']); q = n.most_common(1); return (q[0][0] if q and 2 * q[0][1] > sum(n.values()) else None), q[0][1] if q else 0, sum(n.values())

def undone(pattern, rows, top):
    """What the undone rows were, from the pattern. pattern: rows of one repeat as in lace.KNOWN, the first on the right side; rows: how many came undone; top: number of the last row worked (odd: right side). -> [(row, stitches of the column in it)], last first, and what the free loop is. A decrease that comes undone lets go of both loops, a yarn over is only yarn then."""
    import stitches as st
    b = len(pattern); at = lambda r: [s for s in st.parse(pattern[(r - 1) % b])]; return [(r, at(r)) for r in range(top, top - rows, -1)], [s for s in at(top - rows) if s != 'yo']
