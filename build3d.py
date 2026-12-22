"""Any knitted piece from stitches.knit as one 3D string: purls, yarn overs and decreases as well as knits.

Each loop is the same known curve (fabric3d.loop). What differs is where its foot, middle and head sit:
- its foot goes through the loops it is pulled through, so it stands on them; a yarn over stands on nothing, its feet run straight to the neighbours;
- its head is held by the loop pulled through it, so two loops held together lean into each other, one in front of the other;
- a purl is a knit seen from behind, but only where the two loops cross (KNITTING.md): the lower half of a loop follows its own face, the upper half that of the loop above.
Units: stitch width across, z also in stitch widths, up in stitch widths too (row height RHO). View from the right side.
"""
import numpy as np
from fabric3d import LEAN, TALL, DEEP
from stitches import PURLS

RHO = .72
RISE = .2                                                        # how far along a decrease comes through to its own face; a plain loop does so at .125
HEAD, START = .45, .4                                            # how far apart in depth loops held together lie, and how far below the middle that begins
TURN = .3                                                        # how far the yarn swings out where the work is turned
CLOSE, FOOT, LOW = (.95, .95), (.8, 1.), (.2, .1)                                           # how far loops held together close up, how much wider the foot gets; chosen so that every crossing comes out as the rules say

def layout(f, side=1.):
    """Middle of every loop, by springs: a loop sits one row above what it is pulled through and one stitch from its neighbours in the row. -> (n, 2)"""
    L = f['path']; no = {l: i for i, l in enumerate(L)}; rows = []; V = []; n = len(L)
    for i, l in enumerate(L):
        S = f['through'][l]
        for a in S: rows.append((i, no[a], 0., RHO, 1.))
        if i and L[i - 1][1] == l[1]: rows.append((i, i - 1, 1. if l[1] % 2 else -1., 0., side))         # right side rows run right to left
        if l[1] == -1 and i == 0: rows.append((i, None, 0., 0., 1.))
    A, b = np.zeros((len(rows), n)), np.zeros((len(rows), 2))
    for k, (i, j, x, y, w) in enumerate(rows):
        A[k, i] = w; b[k] = w * x, w * y
        if j is not None: A[k, j] = -w
    return np.linalg.lstsq(A, b, rcond=None)[0]

def string(f, N=None, n=24):
    """-> X (points in yarn order: across, up, towards the viewer), T (loop number of each point), S (place along the loop, 0 to 1)"""
    L = f['path']; no = {l: i for i, l in enumerate(L)}; N = layout(f) if N is None else N; kid = {}; order = {}; up = np.array([0, RHO])
    for l in L:
        S = f['through'][l]; S = S if l[1] % 2 == 0 else S[::-1]             # front to back as seen from the right side
        for d, a in enumerate(S): kid[a] = l; order[a] = (len(S) - 1) / 2 - d
    s = np.linspace(.07, .93, n); u, y = s + LEAN * np.sin(4 * np.pi * s) - .5, -TALL / 2 * np.cos(2 * np.pi * s); d = -np.cos(4 * np.pi * s); body = []
    for i, l in enumerate(L):
        S = f['through'][l]; low = N[i] - np.mean([N[no[a]] for a in S], 0) if S else .8 * up; high = N[no[kid[l]]] - N[i] if l in kid else up
        q = np.maximum(y, 0)
        if l in order and len(f['through'][kid[l]]) > 1: q = np.clip((y + LOW[len(f['through'][kid[l]]) > 2]) / .5, 0, 1); q = CLOSE[len(f['through'][kid[l]]) > 2] * q * q * (3 - 2 * q)          # heads held together close up below the place where they are held
        c = N[i] + np.where(y[:, None] < 0, y[:, None] * low, np.c_[q * high[0], y * high[1]]); g = 1 if f['face'].get(l, 'knit') != 'purl' else -1; h = 1 if l not in kid or f['face'][kid[l]] != 'purl' else -1
        w = np.minimum(s, 1 - s); t = np.clip((w - .19) / .12, 0, 1); t = t * t * (3 - 2 * t); e = d if len(S) < 2 else -np.cos(4 * np.pi * np.interp(w, (0, RISE, .25, .5), (0, .125, .25, .5))); z = DEEP * e * (g * (1 - t) + h * t)       # a decrease must stay behind all the loops it goes through until it is inside every one of them
        if l in order: z = z + HEAD * DEEP * order[l] * np.clip((y + START) / .4, 0, 1)
        wide = 1 + (0, 0, *FOOT)[min(len(S), 3)] * np.clip((-y - .2) / .5, 0, 1)                                                # the foot reaches round all the loops it goes through
        P = np.c_[c[:, 0] + u * wide, c[:, 1], z]; body.append(P if l[1] % 2 else P[::-1])
    X, T, S = [], [], []
    for i, P in enumerate(body):                                 # the strand to the next loop: a smooth curve from foot to foot
        X.append(P); T += [i] * n; S += list(s if L[i][1] % 2 else s[::-1])
        if i + 1 < len(body):
            p, q = P[-1], body[i + 1][0]; gap = np.linalg.norm(q - p); k = gap / 3 if L[i][1] == L[i + 1][1] else max(TURN, gap / 3); v, w = P[-1] - P[-2], body[i + 1][1] - q; v, w = v / np.linalg.norm(v), w / np.linalg.norm(w); t = np.linspace(0, 1, max(4, int(gap / .06)))[1:-1, None]
            B = (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * (p + v * k) + 3 * t ** 2 * (1 - t) * (q - w * k) + t ** 3 * q; X.append(B); T += [i if x < .5 else i + 1 for x in t[:, 0]]; S += [-1.] * len(t)
    for at, p, way in ((0, body[0][0], -1 if L[0][1] % 2 else 1), (len(X), body[-1][-1], 1 if L[-1][1] % 2 else -1)):                       # both ends run on past the edge
        e = p + np.array([.8 * way, 1.2 if at else -1.2, 0]) * np.linspace(0, 1, 8)[1:, None]; e = e[::-1] if at == 0 else e; X.insert(at and len(X), e); T = [0] * len(e) + T if at == 0 else T + [len(L) - 1] * len(e); S = [-1.] * len(e) + S if at == 0 else S + [-1.] * len(e)
    return np.concatenate(X), np.array(T), np.array(S)

def seen(X, T, S, thick=.4, res=24, least=.25, longest=9.):
    """What a photo would show: the string as yarn of the given thickness, cut into the stretches nothing lies over. -> [(points, loop, 'leg' | 'head' | 'bar')], each at most about a leg long"""
    lo = X[:, :2].min(0) - thick; q = (X[:, :2] - lo) * res; H, W = (q.max(0) + thick * res).astype(int)[::-1] + 2; Z = np.full((H, W), -9.); r = thick * res / 2; k = int(r) + 1; oy, ox = np.mgrid[-k:k + 1, -k:k + 1]; rr = np.hypot(ox, oy); ok = rr <= r * .8; oy, ox = oy[ok], ox[ok]; dome = thick / 2 * .5 * np.sqrt(np.maximum(0, 1 - (rr[ok] / r) ** 2))
    for (x, y), z in zip(q.round().astype(int), X[:, 2]):
        yy, xx = np.clip(y + oy, 0, H - 1), np.clip(x + ox, 0, W - 1); Z[yy, xx] = np.maximum(Z[yy, xx], z + dome)
    p = q.round().astype(int); vis = Z[p[:, 1].clip(0, H - 1), p[:, 0].clip(0, W - 1)] < X[:, 2] + thick / 4 + .06; kind = np.where(S < 0, 'bar', np.where(np.abs(S - .5) < .1, 'head', np.where(S < .5, 'leg1', 'leg2'))); out = []; i = 0
    while i < len(X):
        j = i
        while j + 1 < len(X) and vis[j + 1] == vis[i] and np.linalg.norm(X[j + 1, :2] - X[i, :2]) < longest and (kind[j + 1] == kind[i]) and (kind[i] == 'bar' or T[j + 1] == T[i]): j += 1
        if vis[i] and j > i and np.linalg.norm(X[j, :2] - X[i, :2]) > least: out.append((X[i:j + 1], int(T[(i + j) // 2]), str(kind[i])[:4].rstrip('12')))
        i = j + 1
    return out
