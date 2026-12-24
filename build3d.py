"""Any knitted piece from stitches.knit as one 3D string: purls, yarn overs and decreases as well as knits.

Each loop is the same known curve (fabric3d.loop). What differs is where its foot, middle and head sit:
- its foot goes through the loops it is pulled through, so it stands on them; a yarn over stands on nothing, its feet run straight to the neighbours;
- its head is held by the loop pulled through it, so two loops held together lean into each other, one in front of the other;
- a purl is a knit seen from behind, but only where the two loops cross (KNITTING.md): the lower half of a loop follows its own face, the upper half that of the loop above.
Units: stitch width across, z also in stitch widths, up in stitch widths too (row height RHO). View from the right side.
"""
import numpy as np
from fabric3d import LEAN, TALL, DEEP
from stitches import PURLS, MANY

RHO = .72
ARM, BAND = 2.2 * DEEP, (.17, .2)                                # how far in front of or behind the fabric half a cable passes, and over which part of its loops: any longer and a loop leaves the one it is held by, all in front of it or all behind (.24, .26 did, one_strand() can't see that)
PAST, ASIDE = .4, .6                                             # how far in front of or behind a slipped stitch the yarn passes, and how far to each side of its middle
RISE = .2                                                        # how far along a decrease comes through to its own face; a plain loop does so at .125
HEAD, START = .45, .4                                            # how far apart in depth loops held together lie, and how far below the middle that begins
MOUTH = .42                                                      # room between the legs of a loop for all that is made from it
TURN = .3                                                        # how far the yarn swings out where the work is turned
CLOSE, FOOT, LOW = (.95, .95), (.8, 1.), (.2, .1)                                           # how far loops held together close up, how much wider the foot gets; chosen so that every crossing comes out as the rules say

def layout(f, side=1.):
    """Middle of every loop, by springs: a loop sits one row above what it is pulled through and one stitch from its neighbours in the row. -> (n, 2)"""
    L = f['path']; no = {l: i for i, l in enumerate(L)}; rows = []; V = []; n = len(L)
    for i, l in enumerate(L):
        S = f['through'][l]
        for a in S: rows.append((i, no[a], 0., RHO, 1.))
        if i and L[i - 1][1] == l[1]: rows.append((i, i - 1, (1. if l[1] % 2 else -1.) * (1 + len(f.get('passed', {}).get(l, ()))), 0., side))         # right side rows run right to left
        if l[1] == -1 and i == 0: rows.append((i, None, 0., 0., 1.))
    A, b = np.zeros((len(rows), n)), np.zeros((len(rows), 2))
    for k, (i, j, x, y, w) in enumerate(rows):
        A[k, i] = w; b[k] = w * x, w * y
        if j is not None: A[k, j] = -w
    return np.linalg.lstsq(A, b, rcond=None)[0]

def ranks(f):
    """Middle of every loop with each row evenly spaced, the row as a whole above what it is worked into: for pieces that gain and lose stitches, where springs push neighbours over each other. A row with more stitches is no wider, its stitches are narrower. -> (n, 2), width of each loop"""
    L = f['path']; no = {l: i for i, l in enumerate(L)}; row = np.array([l[1] for l in L]); way = np.where(row % 2, 1., -1.); at = np.zeros(len(L))
    for i in range(1, len(L)):
        if row[i] == row[i - 1]: at[i] = at[i - 1] + way[i] * (.1 if together(f, L[i], L[i - 1]) else 1. + len(f.get('passed', {}).get(L[i], ())))
    long = {r: np.ptp(at[row == r]) + 1 for r in set(row)}; slim = np.median(list(long.values())) / np.array([long[r] for r in row]); x = at * slim
    for r in range(row.max() + 1):
        g = np.flatnonzero(row == r); x[g] += np.mean([np.mean([x[no[a]] for a in f['through'][L[i]]]) - x[i] for i in g if f['through'][L[i]]])
    return np.c_[x, (row + 1) * RHO], slim

def together(f, a, b):
    """Two neighbours made from one loop that the next row takes together again, as in a nupp: they stand in the room of one stitch"""
    kid = next((l for l, S in f['through'].items() if a in S), None); return 'wrap' in (a[0], b[0]) and kid is not None and b in f['through'][kid]

def string(f, N=None, n=24, even=False):
    """-> X (points in yarn order: across, up, towards the viewer), T (loop number of each point), S (place along the loop, 0 to 1). even: rows spaced by ranks() and every loop stepping sideways at one height, so that neighbours can't cross"""
    even = even or bool(f.get('around') or f.get('inside') or f.get('crossed') or f.get('passed')); L = f['path']; no = {l: i for i, l in enumerate(L)}; slim = np.ones(len(L))
    if even and N is None: N, slim = ranks(f)
    N = layout(f) if N is None else N; kid = {}; order = {}; up = np.array([0, RHO])
    for l in L:
        S = f['through'][l]; S = S if l[1] % 2 == 0 else S[::-1]             # front to back as seen from the right side
        for d, a in enumerate(S):
            if kid.setdefault(a, l) == l: order[a] = ((len(S) - 1) / 2 - d) * min(1, 4 / max(1, len(S) - 1))
    group = {}                                                   # loops made from one loop stand in it side by side
    for l in L:
        a = f.get('around', {}).get(l) or (f['through'][l][0] if l[0] in MANY else None)
        if a is not None: group.setdefault(a, []).append(l)
    ring = {}                                                    # loops a slipped stitch was lifted over: its head lies round all of them
    for l, a in f.get('inside', {}).items(): ring.setdefault(a, []).append(l)
    group |= ring; n = 4 * n if even else n                          # close turns there
    arm = {}                                                     # cables: loops that change places before they are worked again. The front half passes in front of the other as a whole, a middle that stays behind both
    for _, a, b, where in f.get('crossed', []):
        for l, w in [(l, 1.) for l in a] + [(l, -1.) for l in b]: arm[l] = arm.get(l, 0.) + (w if where == 'front' else -w)
    s = np.linspace(.07, .93, n); u, y = s + LEAN * np.sin(4 * np.pi * s) - .5, -TALL / 2 * np.cos(2 * np.pi * s); d = -np.cos(4 * np.pi * s); body = []
    for i, l in enumerate(L):
        S = f['through'][l]; low = N[i] - np.mean([N[no[a]] for a in S], 0) if S else .8 * up; high = np.mean([N[no[k]] for k in group.get(l, [kid[l]])], 0) - N[i] if l in kid else up; mate = next((m for m in ((a, group[a]) for a in ([f['around'][l]] if l[0] == 'wrap' else S[:1])) if len(m[1]) > 1), None) if l[0] == 'wrap' or l[0] in MANY else None
        if mate: slot = MOUTH / len(mate[1]) * slim[i]; low = N[i] - [np.mean([N[no[m]][0] for m in mate[1]]), N[no[mate[0]]][1]] - [((mate[1].index(l) - (len(mate[1]) - 1) / 2) * slot) * (1 if l[1] % 2 else -1), 0]
        q = np.maximum(y, 0)
        if l in order and len(f['through'][kid[l]]) > 1: q = np.clip((y + LOW[len(f['through'][kid[l]]) > 2]) / .5, 0, 1); q = CLOSE[len(f['through'][kid[l]]) > 2] * q * q * (3 - 2 * q)          # heads held together close up below the place where they are held
        c = N[i] + np.where(y[:, None] < 0, y[:, None] * low, np.c_[q * high[0], y * high[1]]); g = 1 if f['face'].get(l, 'knit') != 'purl' else -1; h = 1 if l not in kid or f['face'][kid[l]] != 'purl' else -1
        if l in f.get('off', ()): c[:, 1] = N[i][1] + np.where(y < 0, y * low[1], y * .1)          # a dropped loop shrinks back; else what is worked above it seems to be pulled through it
        if even: r = np.clip((y + .1) / .22, 0, 1); c[:, 0] = N[i][0] + high[0] * (1 if l not in kid or len(f['through'][kid[l]]) < 2 else .98) * r * r * (3 - 2 * r)
        tied = bool(mate) and l in kid and all(kid.get(m) == kid[l] for m in mate[1])
        if mate: r = np.clip((.12 - y) / .17, 0, 1); c[:, 0] -= low[0] * r * r * (3 - 2 * r)        # brought together before the head they come out over
        w = np.minimum(s, 1 - s); t = np.clip((w - .23) / .02 if even and l in kid and len(f['through'][kid[l]]) > 1 else (w - .19) / .12, 0, 1); t = t * t * (3 - 2 * t);          # loops held together turn to one face before they come together
        e = d if len(S) < 2 else -np.cos(4 * np.pi * np.interp(w, (0, RISE, .25, .5), (0, .125, .25, .5))); z = DEEP * e * (g * (1 - t) + h * t)       # a decrease must stay behind all the loops it goes through until it is inside every one of them
        if l in order: z = z + HEAD * DEEP * order[l] * np.clip((y + (.6 if tied else START)) / (.15 if tied else .4), 0, 1)
        if l in arm: z = z + ARM * arm[l] * np.clip(np.minimum((y + BAND[0]) / .1, (BAND[1] - y) / .1), 0, 1)
        wide = 1 + (0, 0, *FOOT)[min(len(S), 3)] * np.clip((-y - .2) / .5, 0, 1)                                                # the foot reaches round all the loops it goes through
        if l in f.get('inside', {}): wide = 1.
        if l in ring: wide = 1 + (1.5 * np.ptp([N[no[m]][0] for m in ring[l]]) / slim[i] + .3) * np.clip((y + .3) / .3, 0, 1)
        if l in f.get('bent', ()): b = np.clip((y + .5) / .3, 0, 1); b = b * b * (3 - 2 * b); wide = wide * (1 - 2 * b); z = z + .5 * DEEP * (2 * b * (1 - b)) * np.where(s > .5, 1, -1)          # the leg that starts right comes out in front
        if mate: wide = 1 + (slot / slim[i] - 1) * np.clip((.12 - y) / .17, 0, 1)
        if l[0] == 'wrap': b = -1. if f['face'][mate[1][0]] == 'knit' else 1.; z = z + (2.2 * DEEP * b - z) * np.clip((-y - .06) / .06, 0, 1)
        P = np.c_[c[:, 0] + u * wide * (slim[i] + (slim[no[kid[l]]] - slim[i] if l in kid else 0) * np.clip((y + .1) / .22, 0, 1)), c[:, 1], z]; body.append(P if l[1] % 2 else P[::-1])
    X, T, S = [], [], []
    for i, P in enumerate(body):                                 # the strand to the next loop: a smooth curve from foot to foot
        X.append(P); T += [i] * n; S += list(s if L[i][1] % 2 else s[::-1])
        if i + 1 < len(body):
            p, q = P[-1], body[i + 1][0]; gap = np.linalg.norm(q - p); k = gap / 3 if L[i][1] == L[i + 1][1] else max(TURN, gap / 3); v, w = P[-1] - P[-2], body[i + 1][1] - q; v, w = v / np.linalg.norm(v), w / np.linalg.norm(w); t = np.linspace(0, 1, max(4, int(gap / .06)))[1:-1, None]
            B = (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * (p + v * k) + 3 * t ** 2 * (1 - t) * (q - w * k) + t ** 3 * q
            for m, r, where in f.get('passed', {}).get(L[i + 1], ()):          # past a slipped stitch, in front of it or behind: well clear of it
                e = np.clip((ASIDE - np.abs(B[:, 0] - N[no[m]][0])) / .15, 0, 1); e = e * e * (3 - 2 * e); B[:, 2] += e * ((PAST if where == 'front' else -PAST) - B[:, 2])
            X.append(B); T += [i if x < .5 else i + 1 for x in t[:, 0]]; S += [-1.] * len(t)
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
